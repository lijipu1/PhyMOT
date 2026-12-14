"""Causal FlowTraj tracking with native MOTIP assignment, queue and history semantics."""
from dataclasses import replace
import torch
import einops
from scipy.optimize import linear_sum_assignment
from structures.ordered_set import OrderedSet
from .config import DET_THRESH, NEWBORN_THRESH, ID_THRESH
from .model import as_nested
from .sequence import sequence_from_tracker
from .pc_dev import sample_box_features, mahalanobis_matrix, update_bg_ema


class FlowTrajRuntimeTracker:
    def __init__(self, model, sequence_hw, use_sigmoid=False):
        self.model = model.eval()
        self.sequence_hw = tuple(sequence_hw)
        self.use_sigmoid = use_sigmoid
        self.assignment_protocol = model.config.assignment_protocol
        self.miss_tolerance = model.config.miss_tolerance
        if self.miss_tolerance > model.native.id_decoder.rel_pe_length:
            raise ValueError('History window exceeds native REL_PE_LENGTH')
        self.num_id_vocabulary = model.num_id_vocabulary
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.predmot_v3 = False
        self.det_thresh, self.newborn_thresh, self.id_thresh = DET_THRESH, NEWBORN_THRESH, ID_THRESH
        self.reset()

    def reset(self):
        self.states, self.id_label_to_id = {}, {}
        self.track_ids = self.id_label_to_id
        self.id_queue = OrderedSet()
        for label in range(self.num_id_vocabulary):
            self.id_queue.add(label)
        for name, shape, dtype in [('features', (0, 0, 256), self.dtype), ('boxes', (0, 0, 4), self.dtype),
                                    ('id_labels', (0, 0), torch.long), ('times', (0, 0), self.dtype),
                                    ('masks', (0, 0), torch.bool), ('obs', (0, 0), self.dtype)]:
            setattr(self, 'trajectory_' + name, torch.zeros(shape, dtype=dtype, device=self.device))
        self.prev_enc_rect = None
        self.bg_enc_rect = None
        self.next_id = self.frame_idx = 0
        self.tracker_json = []
        self.current_track_results = {}
        self.last_diagnostics = {}

    @torch.no_grad()
    def update(self, image):
        image = as_nested(image).to(self.device)
        if image.tensors.shape[0] != 1:
            raise ValueError('One tracker instance handles exactly one video sequence')
        self.model.eval()
        labels = list(self.states)
        confirmed = [k for k in labels if self.states[k].hit_count >= 2]
        confirmed_idx = {k: i for i, k in enumerate(confirmed)}
        mode = self.model.config.tpsft_mode
        pred = (self.model.ssm_predictor.predict_step([self.states[k] for k in confirmed], mode=mode)
                if (mode != 'off' and confirmed) else None)
        out = self.model(image, pred_tracks=pred, prev_enc_rect=self.prev_enc_rect, bg_enc_rect=self.bg_enc_rect)
        scores, categories = out['pred_logits'][0].sigmoid().max(-1)
        raw_scores = out['raw_logits'][0].sigmoid().max(-1).values
        h, w = self.sequence_hw
        raw_boxes = out['pred_boxes'][0]
        keep = (scores > DET_THRESH) & (raw_boxes[:, 2] * w * raw_boxes[:, 3] * h > 0)
        boxes, feats = raw_boxes[keep], out['outputs'][0, keep]
        deg = out['local_deg'][0, keep]
        scores, categories = scores[keep], categories[keep]
        raw_scores = raw_scores[keep]
        vocabulary = self.num_id_vocabulary
        assigned = torch.full((len(boxes),), vocabulary, dtype=torch.long, device=self.device)
        id_logits = None
        if len(boxes) and self.trajectory_features.shape[0] > 0:
            seq = sequence_from_tracker(self, feats, boxes)
            id_logits, _, _ = self.model.decode_ids(
                seq, deg[None, None, None], pred,
                torch.tensor(confirmed, device=self.device, dtype=torch.long) if confirmed else None)
            id_logits = id_logits[0, 0, 0]
            probs = id_logits.sigmoid() if self.use_sigmoid else id_logits.softmax(-1)
            if self.model.config.pcdev_mode == 'counterfactual':
                probs = probs.clone()
                d2 = mahalanobis_matrix(boxes[None], pred)[0] if pred is not None else None
                for label, state in self.states.items():
                    if state.hit_count < 2:
                        dist_sq = (boxes[:, :2] - state.box[None, :2]).square().sum(-1)
                        max_jump = self.model.config.tentative_max_jump + 0.03 * state.miss_count
                        probs[dist_sq > max_jump ** 2, label] = 0.0
                    elif label in confirmed_idx and d2 is not None:
                        probs[d2[:, confirmed_idx[label]] > self.model.config.confirmed_max_d2, label] = 0.0
            assign = getattr(self, '_' + self.assignment_protocol.replace('-', '_') + '_assignment')
            assigned = torch.tensor(assign(probs), dtype=torch.long, device=self.device)
        keep = (assigned != vocabulary) | (scores > NEWBORN_THRESH)
        boxes, feats, deg, scores, categories, assigned = (x[keep] for x in (boxes, feats, deg, scores, categories, assigned))
        raw_scores = raw_scores[keep]
        active = 0
        for label in assigned.tolist():
            if label != vocabulary:
                active += 1
                self.id_queue.add(label)
        newborn = assigned == vocabulary
        available = len(self.id_queue) - active
        if int(newborn.sum()) > available:
            keep = torch.ones_like(newborn)
            born_keep = torch.arange(int(newborn.sum()), device=self.device) < available
            keep[newborn] = born_keep
            boxes, feats, deg, scores, categories, assigned = (x[keep] for x in (boxes, feats, deg, scores, categories, assigned))
            raw_scores = raw_scores[keep]
        newborn = (assigned == vocabulary).clone()
        assigned = self._assign_newborn_id_labels(assigned)
        if len(assigned.unique()) != len(assigned):
            raise RuntimeError('Native association produced duplicate IDs')
        proto_feats = sample_box_features(out['context']['enc_rect'], boxes[None])[0]
        observed = set(assigned.tolist())
        for i, label in enumerate(assigned.tolist()):
            if label in self.states and not newborn[i]:
                ci = confirmed_idx.get(label)
                hidden = pred['hidden'][0, ci] if (pred is not None and ci is not None) else self.states[label].hidden
                state = self.model.ssm_predictor.update_step(self.states[label], boxes[i], proto_feats[i],
                                                            scores[i], deg[i], predicted_hidden=hidden)
                if self.states[label].hit_count < 2 and float(raw_scores[i]) < self.model.config.confirm_obs_thresh:
                    state = replace(state, hit_count=self.states[label].hit_count)
            else:
                state = self.model.ssm_predictor.new_state(boxes[i], proto_feats[i], scores[i], deg[i])
            self.states[label] = state.detached()
        for label in labels:
            if label not in observed:
                old = self.states[label]
                ci = confirmed_idx.get(label)
                self.states[label] = replace(
                    old,
                    box=pred['mu'][0, ci] if (pred is not None and ci is not None) else old.box,
                    hidden=pred['hidden'][0, ci] if (pred is not None and ci is not None) else old.hidden,
                    miss_count=old.miss_count + 1).detached()
        xywh = torch.cat([boxes[:, :2] - boxes[:, 2:] / 2, boxes[:, 2:]], -1) * boxes.new_tensor([w, h, w, h])
        ids = torch.tensor([self.id_label_to_id[int(i)] for i in assigned], dtype=torch.long)
        self.current_track_results = dict(score=scores, category=categories, bbox=xywh, id=ids)
        for label in assigned.tolist():
            self.id_queue.add(label)
        self._update_trajectory_infos(boxes, feats, assigned)
        self._filter_out_inactive_tracks()
        self.states = {label: self.states[label] for label in self.trajectory_id_labels[0].tolist() if label in self.states}
        self.prev_enc_rect = {k: v.detach() for k, v in out['context']['enc_rect'].items()}
        self.bg_enc_rect = update_bg_ema(self.bg_enc_rect, out['context']['enc_rect'], self.model.config.bg_ema_gamma)
        for i in range(len(ids)):
            self.tracker_json.append(dict(frame_id=self.frame_idx, track_id=int(ids[i]), score=float(scores[i]),
                                          category_id=int(categories[i]) + 1, bbox_xywh=xywh[i].tolist()))
        self.last_diagnostics = dict(active_tracks=len(self.states), detected=len(boxes),
                                     id_logits=None if id_logits is None else id_logits.detach(),
                                     transport_norm=float((out['context']['enc_trans']['memory'] - out['context']['enc_rect']['memory']).norm()))
        self.frame_idx += 1
        return self.current_track_results

    def get_track_results(self):
        return self.current_track_results

    # The following native algorithms retain upstream ordering/tie semantics.
    # Adapted from MOTIP RuntimeTracker, copyright Ruopeng Gao: only device
    # allocation is changed to the model's device (no distributed global state).

    def _assign_newborn_id_labels(self, pred_id_labels: torch.Tensor):
        # 1. how many newborn instances?
        n_newborns = (pred_id_labels == self.num_id_vocabulary).sum().item()
        if n_newborns == 0:
            return pred_id_labels
        else:
            # 2. get available id labels from id_queue:
            newborn_id_labels = torch.tensor(
                list(self.id_queue)[:n_newborns], dtype=torch.int64, device=self.device,
            )
            # 3. make sure these id labels are not in trajectory infos:
            trajectory_remove_idxs = torch.zeros(
                self.trajectory_id_labels.shape[1], dtype=torch.bool, device=self.device,
            )
            for _ in range(len(newborn_id_labels)):
                if self.trajectory_id_labels.shape[0] > 0:
                    trajectory_remove_idxs |= (self.trajectory_id_labels[0] == newborn_id_labels[_])
                if newborn_id_labels[_].item() in self.id_label_to_id:
                    self.id_label_to_id.pop(newborn_id_labels[_].item())
            # remove from trajectory infos:
            self.trajectory_features = self.trajectory_features[:, ~trajectory_remove_idxs]
            self.trajectory_boxes = self.trajectory_boxes[:, ~trajectory_remove_idxs]
            self.trajectory_id_labels = self.trajectory_id_labels[:, ~trajectory_remove_idxs]
            self.trajectory_times = self.trajectory_times[:, ~trajectory_remove_idxs]
            self.trajectory_masks = self.trajectory_masks[:, ~trajectory_remove_idxs]
            self.trajectory_obs = self.trajectory_obs[:, ~trajectory_remove_idxs]
            # 4. assign id labels to newborn instances:
            pred_id_labels[pred_id_labels == self.num_id_vocabulary] = newborn_id_labels
            # 5. update id infos:
            for _ in range(len(newborn_id_labels)):
                self.id_label_to_id[newborn_id_labels[_].item()] = self.next_id
                if self.predmot_v3:
                    self.track_created[newborn_id_labels[_].item()] = self.frame_idx
                self.next_id += 1

            return pred_id_labels

    def _update_trajectory_infos(self, boxes: torch.Tensor, output_embeds: torch.Tensor, id_labels: torch.Tensor, obs: torch.Tensor = None):
        if obs is None:
            obs = torch.ones_like(boxes[:, 0])
        self.trajectory_obs = self.trajectory_obs[-self.miss_tolerance + 2:, ...]
        # 1. cut trajectory infos:
        self.trajectory_features = self.trajectory_features[-self.miss_tolerance + 2:, ...]
        self.trajectory_boxes = self.trajectory_boxes[-self.miss_tolerance + 2:, ...]
        self.trajectory_id_labels = self.trajectory_id_labels[-self.miss_tolerance + 2:, ...]
        self.trajectory_times = self.trajectory_times[-self.miss_tolerance + 2:, ...]
        self.trajectory_masks = self.trajectory_masks[-self.miss_tolerance + 2:, ...]
        # 2. find out all new instances:
        already_id_labels = set(self.trajectory_id_labels[0].tolist() if self.trajectory_id_labels.shape[0] > 0 else [])
        _id_labels = set(id_labels.tolist())
        newborn_id_labels = _id_labels - already_id_labels
        # 3. add newborn instances to trajectory infos:
        if len(newborn_id_labels) > 0:
            newborn_id_labels = torch.tensor(list(newborn_id_labels), dtype=torch.int64, device=self.device)
            _T = self.trajectory_id_labels.shape[0]
            _N = len(newborn_id_labels)
            _id_labels = einops.repeat(newborn_id_labels, 'n -> t n', t=_T)
            _boxes = torch.zeros((_T, _N, 4), dtype=self.dtype, device=self.device)
            _times = einops.repeat(
                torch.arange(_T, dtype=torch.int64, device=self.device), 't -> t n', n=_N,
            )
            _features = torch.zeros(
                (_T, _N, 256), dtype=self.dtype, device=self.device,
            )
            _masks = torch.ones((_T, _N), dtype=torch.bool, device=self.device)
            # 3.1. padding to trajectory infos:
            self.trajectory_id_labels = torch.cat([self.trajectory_id_labels, _id_labels], dim=1)
            self.trajectory_boxes = torch.cat([self.trajectory_boxes, _boxes], dim=1)
            self.trajectory_times = torch.cat([self.trajectory_times, _times], dim=1)
            self.trajectory_features = torch.cat([self.trajectory_features, _features], dim=1)
            self.trajectory_masks = torch.cat([self.trajectory_masks, _masks], dim=1)
            self.trajectory_obs = torch.cat([self.trajectory_obs, torch.ones((_T, _N), dtype=self.dtype, device=self.device)], dim=1)
        # 4. update trajectory infos:
        _N = self.trajectory_id_labels.shape[1]
        current_id_labels = self.trajectory_id_labels[0] if self.trajectory_id_labels.shape[0] > 0 else id_labels
        current_features = torch.zeros((_N, 256), dtype=self.dtype, device=self.device)
        current_boxes = torch.zeros((_N, 4), dtype=self.dtype, device=self.device)
        current_times = self.trajectory_id_labels.shape[0] * torch.ones((_N,), dtype=torch.int64, device=self.device)
        current_masks = torch.ones((_N,), dtype=torch.bool, device=self.device)
        # 4.1. find out the same id labels (matching):
        indices = torch.eq(current_id_labels[:, None], id_labels[None, :]).nonzero(as_tuple=False)
        current_idxs = indices[:, 0]
        idxs = indices[:, 1]
        # 4.2. fill in the infos:
        current_id_labels[current_idxs] = id_labels[idxs]
        current_features[current_idxs] = output_embeds[idxs]
        current_boxes[current_idxs] = boxes[idxs]
        current_masks[current_idxs] = False
        current_obs = torch.ones((_N,), dtype=self.dtype, device=self.device)
        current_obs[current_idxs] = obs[idxs].to(self.dtype)
        # 4.3. cat to trajectory infos:
        self.trajectory_features = torch.cat([self.trajectory_features, current_features[None, ...]], dim=0).contiguous()
        self.trajectory_boxes = torch.cat([self.trajectory_boxes, current_boxes[None, ...]], dim=0).contiguous()
        self.trajectory_id_labels = torch.cat([self.trajectory_id_labels, current_id_labels[None, ...]], dim=0).contiguous()
        self.trajectory_times = torch.cat([self.trajectory_times, current_times[None, ...]], dim=0).contiguous()
        self.trajectory_masks = torch.cat([self.trajectory_masks, current_masks[None, ...]], dim=0).contiguous()
        self.trajectory_obs = torch.cat([self.trajectory_obs, current_obs[None, ...]], dim=0).contiguous()
        # 4.4. a hack implementation to fix "times":
        self.trajectory_times = einops.repeat(
            torch.arange(self.trajectory_times.shape[0], dtype=torch.int64, device=self.device),
            't -> t n', n=self.trajectory_times.shape[1],
        ).contiguous().clone()
        return

    def _filter_out_inactive_tracks(self):
        is_active = torch.sum((~self.trajectory_masks).to(torch.int64), dim=0) > 0
        self.trajectory_features = self.trajectory_features[:, is_active]
        self.trajectory_boxes = self.trajectory_boxes[:, is_active]
        self.trajectory_id_labels = self.trajectory_id_labels[:, is_active]
        self.trajectory_times = self.trajectory_times[:, is_active]
        self.trajectory_masks = self.trajectory_masks[:, is_active]
        self.trajectory_obs = self.trajectory_obs[:, is_active]
        return

    def _hungarian_assignment(self, id_scores: torch.Tensor):
        id_labels = list()  # final ID labels
        if len(id_scores) > 1:
            id_scores_newborn_repeat = id_scores[:, -1:].repeat(1, len(id_scores) - 1)
            id_scores = torch.cat((id_scores, id_scores_newborn_repeat), dim=-1)
        trajectory_id_labels_set = set(self.trajectory_id_labels[0].tolist())
        match_rows, match_cols = linear_sum_assignment(1 - id_scores.cpu())
        for _ in range(len(match_rows)):
            _id = match_cols[_]
            if _id not in trajectory_id_labels_set:
                id_labels.append(self.num_id_vocabulary)
            elif _id >= self.num_id_vocabulary:
                id_labels.append(self.num_id_vocabulary)
            elif id_scores[match_rows[_], _id] < self.id_thresh:
                id_labels.append(self.num_id_vocabulary)
            else:
                id_labels.append(_id)
        return id_labels

    def _object_max_assignment(self, id_scores: torch.Tensor):
        id_labels = list()  # final ID labels
        trajectory_id_labels_set = set(self.trajectory_id_labels[0].tolist())   # all tracked ID labels

        object_max_confs, object_max_id_labels = torch.max(id_scores, dim=-1)   # get the target ID labels and confs
        # Get the max confs of each ID label:
        id_max_confs = dict()
        for conf, id_label in zip(object_max_confs.tolist(), object_max_id_labels.tolist()):
            if id_label not in id_max_confs:
                id_max_confs[id_label] = conf
            else:
                # if conf == id_max_confs[id_label]:  # a very rare case
                #     conf = conf - 0.0001
                id_max_confs[id_label] = max(id_max_confs[id_label], conf)
        if self.num_id_vocabulary in id_max_confs:
            id_max_confs[self.num_id_vocabulary] = 0.0  # special token

        # Assign ID labels:
        for _ in range(len(object_max_id_labels)):
            if object_max_id_labels[_].item() not in trajectory_id_labels_set:         # not in tracked IDs -> newborn
                id_labels.append(self.num_id_vocabulary)
            else:
                _id_label = object_max_id_labels[_].item()
                _conf = object_max_confs[_].item()
                if _conf < self.id_thresh or _conf < id_max_confs[_id_label]:  # low conf or not the max conf -> newborn
                    id_labels.append(self.num_id_vocabulary)
                elif _id_label in id_labels:
                    id_labels.append(self.num_id_vocabulary)
                else:                                                          # normal case
                    id_labels.append(_id_label)

        return id_labels

    def _id_max_assignment(self, id_scores: torch.Tensor):
        id_labels = [self.num_id_vocabulary] * len(id_scores)  # final ID labels
        trajectory_id_labels_set = set(self.trajectory_id_labels[0].tolist())   # all tracked ID labels

        id_max_confs, id_max_obj_idxs = torch.max(id_scores, dim=0)
        # Get the max confs of each object:
        object_max_confs = dict()
        for conf, object_idx in zip(id_max_confs.tolist(), id_max_obj_idxs.tolist()):
            if object_idx not in object_max_confs:
                object_max_confs[object_idx] = conf
            else:
                if conf == object_max_confs[object_idx]:    # a very rare case
                    conf = conf - 0.0001
                object_max_confs[object_idx] = max(object_max_confs[object_idx], conf)

        # Assign ID labels:
        for _ in range(len(id_max_obj_idxs)):
            _obj_idx, _id_label, _conf = id_max_obj_idxs[_].item(), _, id_max_confs[_].item()
            if _conf < self.id_thresh or _conf < object_max_confs[_obj_idx]:
                pass
            elif _id_label not in trajectory_id_labels_set:
                pass
            else:
                id_labels[_obj_idx] = _id_label

        return id_labels
