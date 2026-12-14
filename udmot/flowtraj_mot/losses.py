"""Native detection/ID objectives plus CFM, motion and explicit ghost supervision."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from torchvision.ops import box_iou
from utils.box_ops import box_cxcywh_to_xyxy
from models.motip.id_criterion import IDCriterion
from .sequence import build_id_sequence
from .pc_dev import mahalanobis_matrix, sample_box_features, update_bg_ema
from .data_paired import step_seed


def native_detection_loss(criterion, outputs, targets):
    """Use native SetCriterion kernels, avoiding its import of the legacy train.py.

    Single-process pilot normalization matches native num_boxes clamped to one.
    Final-layer matching is retained, independently of auxiliary matching.
    """
    pure = {k: outputs[k] for k in ('pred_logits', 'pred_boxes')}
    indices = criterion.matcher(pure, targets)
    num = max(1, sum(len(t['boxes']) for t in targets))
    losses = criterion.loss_labels(pure, targets, indices, num, log=False)
    losses.update(criterion.loss_boxes(pure, targets, indices, num))
    for l, aux in enumerate(outputs.get('aux_outputs', [])):
        matched = criterion.matcher(aux, targets)
        layer = criterion.loss_labels(aux, targets, matched, num, log=False)
        layer.update(criterion.loss_boxes(aux, targets, matched, num))
        losses.update({f'{k}_{l}': v for k, v in layer.items()})
    total = sum(v * criterion.weight_dict[k] for k, v in losses.items())
    return total, indices, losses


def degradation_calibration_loss(f_lq, f_hq, maps, alpha, masks, alpha_hq=None, anchor_is_hq=True):
    """Detached feature-collapse targets; no GT labels and no teacher gradients.

    Alpha targets average valid pixels within each level, then valid levels equally.
    I10 fallback anchors receive feature-drift supervision only, never clean ranking.
    """
    map_losses, means, level_valid = [], [], []
    for lq, hq, predicted, mask in zip(f_lq, f_hq, maps, masks):
        target = (2.2 * (1 - F.cosine_similarity(lq.detach(), hq.detach(), dim=1, eps=1e-6))).clamp(0, 1)[:, None]
        valid = (~mask[:, None]).to(predicted.dtype)
        counts = valid.sum((1, 2, 3))
        map_losses.append((F.smooth_l1_loss(predicted, target, reduction='none') * valid).sum() / counts.sum().clamp_min(1))
        means.append((target * valid).sum((1, 2, 3)) / counts.clamp_min(1))
        level_valid.append(counts > 0)
    valid_levels = torch.stack(level_valid, 1)
    target_alpha = ((torch.stack(means, 1) * valid_levels).sum(1) / valid_levels.sum(1).clamp_min(1))[:, None].detach()
    valid_images = valid_levels.any(1)
    map_loss = torch.stack(map_losses).mean()
    alpha_loss = (F.smooth_l1_loss(alpha, target_alpha, reduction='none').squeeze(-1) * valid_images).sum() / valid_images.sum().clamp_min(1)
    rank = anchor = alpha.sum() * 0
    if alpha_hq is not None:
        clean = torch.as_tensor(anchor_is_hq, device=alpha.device, dtype=torch.bool).expand(alpha.shape[0]) & valid_images
        denom = clean.sum().clamp_min(1)
        rank = (F.relu(alpha_hq - alpha + .05).squeeze(-1) * clean).sum() / denom
        anchor = (alpha_hq.square().squeeze(-1) * clean).sum() / denom
    return dict(total=map_loss + alpha_loss + rank + anchor, map_loss=map_loss,
                alpha_loss=alpha_loss, rank_loss=rank, anchor_loss=anchor, target_alpha=target_alpha)


def calibrate_training_candidates(model, criterion, raw, context, pred, previous, targets, bg_enc_rect=None):
    """At most four calibration/matching rounds; dense final fallback keeps positives."""
    count = raw['pred_logits'].shape[1]
    hard = raw['pred_logits'].detach().sigmoid().amax(-1).topk(min(count, model.config.candidate_topk), dim=1).indices[0]
    selected = set(hard.tolist())
    selected.update(criterion.matcher(raw, targets)[0][0].tolist())
    limit = min(4, count + 1)
    fallback = False
    for iteration in range(limit):
        if iteration == limit - 1 and iteration > 0:
            selected = set(range(count))
            fallback = True
        indices = torch.tensor(sorted(selected), device=raw['pred_logits'].device, dtype=torch.long)
        out = model.calibrate(raw, context, pred, previous, [indices], bg_enc_rect=bg_enc_rect)
        matched = criterion.matcher(out, targets)[0][0]
        missing = set(matched.tolist()) - selected
        if not missing:
            break
        selected.update(missing)
    return out, dict(verified_candidates=len(indices), calibration_rounds=iteration + 1,
                     calibration_dense_fallback=fallback)


def motion_nll(pred, boxes):
    mu, sigma = pred['mu'], pred['sigma'].clamp_min(1e-5)
    return (.5 * ((boxes - mu) / sigma).square() + sigma.log()).mean() + F.smooth_l1_loss(mu, boxes)


def make_ghost_tracks(pred, targets, probability, generator=None):
    """Translate real historical prototypes to verified background. No fake positives.

    Rejection sampling never labels a candidate as a ghost if it overlaps any GT.
    Unsatisfiable crowded frames simply contribute no ghost for that track.
    """
    if pred is None:
        return None
    ghost = {k: v.clone() for k, v in pred.items()}
    ghost['mu'] = pred['mu'].detach().clone()
    ghost['valid'] = torch.zeros_like(pred['valid'])
    for b in range(pred['mu'].shape[0]):
        gt_xyxy = box_cxcywh_to_xyxy(targets[b]['boxes'])
        for k in range(pred['mu'].shape[1]):
            if not pred['valid'][b, k] or torch.rand((), generator=generator).item() >= probability:
                continue
            wh = pred['mu'][b, k, 2:].detach().clamp(.02, .45)
            centers = torch.rand(128, 2, generator=generator).to(wh) * (1 - wh) + wh / 2
            candidates = torch.cat([centers, wh[None].expand(128, -1)], -1)
            iou = box_iou(box_cxcywh_to_xyxy(candidates), gt_xyxy)
            good = torch.ones(128, dtype=torch.bool, device=wh.device) if len(gt_xyxy) == 0 else iou.max(-1).values < .05
            good &= ((centers - pred['mu'][b, k, :2]).square().sum(-1) > .01)
            if good.any():
                ghost['mu'][b, k] = candidates[good][0]
                ghost['valid'][b, k] = True
    return ghost if ghost['valid'].any() else None


def ghost_objective(model, context, pred_tracks, targets, prev_enc_rect=None, generator=None, bg_enc_rect=None):
    zero = context['enc_rect']['memory'].sum() * 0
    if model.config.pcdev_mode == 'off' or model.config.tpsft_mode == 'off':
        return zero, dict(count=0, transport_norm=0., max_iou=0.), zero.new_empty(0)
    ghost = make_ghost_tracks(pred_tracks, targets, model.config.counterfactual_ghost_prob, generator)
    if ghost is None:
        return zero, dict(count=0, transport_norm=0., max_iou=0.), zero.new_empty(0)
    # Ghosts train only transport/verifier parameters. Detach every route back
    # to current/past observations, the probe and learned trajectory states.
    enc = {k: v.detach() for k, v in context['enc_rect'].items()}
    maps = [value.detach() for value in context['m_deg_maps']]
    ghost = {k: v.detach() for k, v in ghost.items()}
    # Alternate real vehicle prototypes with self-consistent background clutter.
    if ghost['valid'][:, 1::2].any():
        background_proto = sample_box_features(enc, ghost['mu']).detach()
        for b in range(ghost['valid'].shape[0]):
            for k in range(1, ghost['valid'].shape[1], 2):
                if ghost['valid'][b, k]:
                    ghost['proto'][b, k] = F.normalize(background_proto[b, k], dim=-1, eps=1e-6)
    previous = None if prev_enc_rect is None else {k: v.detach() for k, v in prev_enc_rect.items()}
    bg_prev = None if bg_enc_rect is None else {k: v.detach() for k, v in bg_enc_rect.items()}
    trans = model.tp_sft(enc, maps, ghost)
    # A real decoder pass gives factual raw logits; explicit ghost-position sampling
    # prevents a detector that ignores the injected region from evading supervision.
    with torch.no_grad():
        decoded = model.detr.forward_pred(cache=trans)
    nearest = torch.cdist(ghost['mu'].detach(), decoded['pred_boxes'].detach()).argmin(-1)
    raw = decoded['pred_logits'].gather(1, nearest[..., None].expand(-1, -1, decoded['pred_logits'].shape[-1]))
    evidence = model.pc_dev(enc, trans, ghost['mu'], raw.detach(), maps, ghost, previous, bg_prev)
    valid = ghost['valid']
    ghost_max_logit = evidence['logits'][valid].amax(-1)
    # Legacy evidence without a degradation map is treated as clean background.
    local_deg = evidence.get('local_deg', ghost_max_logit.new_zeros(valid.shape))
    transport_reg = 0.20 * ((1.0 - local_deg[valid].detach()).clamp(0.0, 1.0) *
                            (evidence['z_joint'][valid] - evidence['z_obs'][valid]).norm(dim=-1)).mean()
    negative = F.softplus(ghost_max_logit + 2.).mean() + transport_reg
    # Keep the graph: ranking must train both real and fabricated evidence.
    ghost_delta = evidence['delta_cf'][valid].amax(-1)
    ious = []
    for b in range(len(targets)):
        if len(targets[b]['boxes']) and valid[b].any():
            ious.append(box_iou(box_cxcywh_to_xyxy(ghost['mu'][b, valid[b]]),
                                box_cxcywh_to_xyxy(targets[b]['boxes'])).max().item())
    stats = dict(count=int(valid.sum()), transport_norm=float((trans['memory'] - context['enc_rect']['memory']).detach().norm()),
                 evidence_difference=float((evidence['z_joint'] - evidence['z_obs']).detach().norm()),
                 max_iou=max(ious, default=0.))
    return negative, stats, ghost_delta


def symmetric_counterfactual_loss(out, qi, ti, target_labels, ghost_delta, *,
                                  pcdev_mode='counterfactual', frame_in_clip=0, born_ids=None, target_ids=None,
                                  use_bg_contrast=False):
    """Single-frame sparse calibration supervision, with no global delta bias.

    Only matched targets with spatial prior support enter rescue/ranking. All
    matched queries are excluded from background penalties, regardless of prior.
    """
    zero = out['raw_logits'].sum() * 0
    terms = dict(rescue=zero, rank=zero, background_cf=zero, background_nb=zero, drift=zero)
    counts = dict(positives=0, background_cf=0, background_nb=0, newborn_positives=0)
    if not out['evidence']:
        return zero, terms, counts
    idx, evidence = out['evidence'][0]
    if not len(idx):
        return zero, terms, counts
    cf, nb = evidence['delta_cf'][0], evidence['delta_nb'][0]
    prior = evidence['has_prior'][0] > .5
    exclusive = evidence.get('exclusive_prior', evidence['has_prior'][..., None])[0, :, 0] > .5
    # Sparse candidate order need not be sorted or coincide with Hungarian order.
    local = torch.full((out['raw_logits'].shape[1],), -1, dtype=torch.long, device=idx.device)
    local[idx] = torch.arange(len(idx), device=idx.device)
    calibrated = local[qi] >= 0
    matched_q, matched_t = qi[calibrated], ti[calibrated]
    supported = (exclusive if pcdev_mode == 'counterfactual' else prior)[local[matched_q]]
    pos_q, pos_cls = matched_q[supported], target_labels[matched_t[supported]]
    if len(pos_q):
        pos_delta = cf[local[pos_q], pos_cls]
        raw_pos = out['raw_logits'][0, pos_q, pos_cls]
        pos_deg = out['local_deg'][0, pos_q]
        weight = (pos_deg.detach() + torch.sigmoid(2. - raw_pos.detach())).clamp(.1, 1.5)
        terms['rescue'] = (weight * F.softplus(.35 - pos_delta)).mean()
        if ghost_delta.numel():
            terms['rank'] = F.softplus(.5 - (pos_delta[:, None] - ghost_delta[None, :])).mean()
        counts['positives'] = len(pos_q)
    unmatched = ~torch.isin(idx, qi)
    risky = out['raw_logits'][0, idx].detach().amax(-1) > -1.2
    background_cf = unmatched & risky & prior
    if background_cf.any():
        if use_bg_contrast and 'bg_sim' in evidence:
            w_cf = 1.0 + evidence['bg_sim'][0, background_cf].detach().clamp(0.0, 1.0)
            terms['background_cf'] = (w_cf * F.relu(cf[background_cf].amax(-1) + .1)).mean()
        else:
            terms['background_cf'] = F.relu(cf[background_cf].amax(-1) + .1).mean()
    counts['background_cf'] = int(background_cf.sum())
    nb_drift = zero
    # Clip frame zero is a history truncation, not evidence of actual birth.
    if pcdev_mode == 'counterfactual' and frame_in_clip > 0:
        nb_drift = nb.square().mean()
        positive = torch.zeros(len(matched_q), dtype=torch.bool, device=idx.device)
        if use_bg_contrast:
            # Protect all matched untracked targets (newborns + rediscovered) against recall drop.
            positive = ~prior[local[matched_q]]
        elif target_ids is not None and born_ids is not None:
            first_appearance = torch.tensor([int(obj) not in born_ids for obj in target_ids[matched_t].tolist()],
                                            device=idx.device, dtype=torch.bool)
            positive = first_appearance & ~prior[local[matched_q]]
        negative = unmatched & ~prior & (out['raw_logits'][0, idx].detach().amax(-1) > -1.5)
        if positive.any():
            q, cls = matched_q[positive], target_labels[matched_t[positive]]
            logits_pos = out['raw_logits'][0, q, cls].detach() + nb[local[q], cls]
            pos_w = .35 if use_bg_contrast else .25
            terms['background_nb'] = pos_w * F.binary_cross_entropy_with_logits(logits_pos, torch.ones_like(logits_pos))
        if negative.any():
            logits_neg = out['raw_logits'][0, idx[negative]].detach() + nb[negative]
            if use_bg_contrast and 'bg_sim' in evidence:
                # Upweight high-background-similarity static clutter (e.g., wet-road tree/pole reflections).
                w_neg = 1.0 + 1.5 * evidence['bg_sim'][0, negative].detach().clamp(0.0, 1.0)
                terms['background_nb'] = terms['background_nb'] + .30 * (w_neg * F.softplus(logits_neg.amax(-1) + 1.5)).mean()
            else:
                terms['background_nb'] = terms['background_nb'] + .25 * F.softplus(logits_neg.amax(-1) + 1.5).mean()
        counts.update(background_nb=int(negative.sum()), newborn_positives=int(positive.sum()))
    terms['drift'] = .02 * (cf.square().mean() + nb_drift)
    return sum(terms.values()), terms, counts


def training_generator(clip, generator, stream, frame=0):
    """Named streams never advance the shared ghost RNG or depend on arm work."""
    seed = generator.initial_seed() if generator is not None else clip.get('pair_seed', torch.initial_seed())
    return torch.Generator(device='cpu').manual_seed(step_seed(seed, clip.get('pair_step', 0), f'{stream}:{frame}'))


def hard_id_candidates(out, matched, limit=4):
    if not out['evidence']:
        return matched.new_empty(0)
    idx = out['evidence'][0][0]
    score = out['raw_logits'][0, idx].detach().sigmoid().amax(-1)
    valid = ~torch.isin(idx, matched) & (score > .10)
    idx, score = idx[valid], score[valid]
    return idx[score.argsort(descending=True, stable=True)[:limit]]


def decode_ambiguous_ids(model, seq, positive_count, local_deg, pred_tracks, track_labels, generator):
    """Freeze the entire appearance path; gradients reach only beta and supplied dynamics.

    Callers supply dynamics recomputed from detached historical states, so this
    auxiliary branch cannot update DETR, the probe or the native ID machinery.
    """
    detached = {key: value.detach() for key, value in seq.items()}
    features = detached['unknown_features'].clone()
    if positive_count >= 2:
        order = torch.randperm(positive_count, generator=generator).to(features.device)
        partner = torch.empty_like(order)
        partner[order] = order.roll(1)  # cyclic derangement, positives only
        features[..., :positive_count, :] = (.6 * features[..., :positive_count, :] +
                                            .4 * features[..., partner, :])
    if features.shape[-2] > positive_count and positive_count >= 1:
        anchor_pos = features[..., :positive_count, :]
        idx_pos = torch.arange(features.shape[-2] - positive_count, device=features.device) % positive_count
        features[..., positive_count:, :] = (.55 * features[..., positive_count:, :] +
                                             .45 * anchor_pos[..., idx_pos, :])
    detached['unknown_features'] = features
    with torch.no_grad():
        modeled = model.native(part='trajectory_modeling', seq_info=detached)
        logits, labels, masks = model.native(part='id_decoder', seq_info=modeled)
    shape = seq['unknown_boxes'].shape
    d2 = mahalanobis_matrix(seq['unknown_boxes'].detach().reshape(shape[0], -1, 4), pred_tracks)
    d2 = d2.reshape(*shape[:-1], -1)
    repeat = logits.shape[0] // shape[0]
    if repeat > 1:
        d2 = d2.repeat(repeat, 1, 1, 1, 1)
        local_deg = local_deg.repeat(repeat, 1, 1, 1)
    logits = model.pc_dev.fuse_id_logits(logits, local_deg.detach(), d2, track_labels)
    return logits, labels, masks


class FlowTrajTrainingObjective(nn.Module):
    """Full causal clip training; teacher/GT only enter this separate training API.

    SSM updates use matched LQ detector observations, never HQ features. GT IDs are
    used to assign training history and next-frame motion supervision only.
    """
    def __init__(self, detection_criterion, config):
        super().__init__()
        self.detection_criterion = detection_criterion
        self.config = config
        self.id_criterion = IDCriterion(config.id_weight, config.id_use_focal)

    def _initialize(self, model, clip, generator=None):
        if not model.training:
            raise RuntimeError('Training objective requires model.train()')
        if len(clip['lq']) < 2:
            raise ValueError('Temporal training requires at least two frames')
        all_ids = sorted({int(i) for t in clip['targets'] for i in t['ids'].tolist()})
        if len(all_ids) > model.num_id_vocabulary:
            raise ValueError('Clip has more identities than the native vocabulary')
        id_gen = training_generator(clip, generator, 'id-vocabulary')
        perm = torch.randperm(model.num_id_vocabulary, generator=id_gen)[:len(all_ids)].tolist()
        return dict(zip(all_ids, perm))

    def forward(self, model, clip, generator=None):
        idmap = self._initialize(model, clip, generator)
        loss, details, _ = self._forward_range(model, clip, 0, len(clip['lq']), ({}, [], None, None), idmap, generator)
        details['id_permutation'] = idmap
        return loss, details

    def forward_chunked(self, model, clip, chunk_size=4, backward=True, loss_scale=1.0, generator=None):
        if chunk_size < 1 or not math.isfinite(loss_scale) or loss_scale < 0:
            raise ValueError('chunk_size must be positive and loss_scale finite and nonnegative')
        idmap = self._initialize(model, clip, generator)
        length = len(clip['lq'])
        carry = ({}, [], None, None)
        total = next(model.parameters()).new_zeros(())
        result = dict(frames=[], ghosts=[], chunks=[], id_permutation=idmap)
        for start in range(0, length, chunk_size):
            end = min(start + chunk_size, length)
            chunk_loss, details, carry = self._forward_range(model, clip, start, end, carry, idmap, generator)
            if not torch.isfinite(chunk_loss):
                raise FloatingPointError(f'Nonfinite objective in chunk [{start}, {end})')
            weighted = chunk_loss * ((end - start) / length)
            if backward:
                (weighted * loss_scale).backward()
                total = total + weighted.detach()
            else:
                total = total + weighted
            result['frames'].extend(details['frames'])
            result['ghosts'].extend(details['ghosts'])
            states, history, prev, bg = carry
            states = {key: state.detached() for key, state in states.items()}
            history = [{key: value.detach() for key, value in row.items()} for row in history]
            prev = None if prev is None else {key: value.detach() for key, value in prev.items()}
            bg = None if bg is None else {key: value.detach() for key, value in bg.items()}
            carry = (states, history, prev, bg)
            result['chunks'].append(dict(start=start, end=end, weight=(end-start)/length,
                                         loss=float(chunk_loss.detach()), states=len(states), history_frames=len(history)))
            # Native diagnostic cache must not keep the previous segment's graph alive.
            transformer = model.detr.transformer
            if getattr(transformer, 'last_memory', None) is not None:
                transformer.last_memory = tuple(x.detach() for x in transformer.last_memory)
            del chunk_loss, weighted
        self.last_carry = carry
        return total, result

    def _id_loss(self, decoded):
        logits, labels, masks = decoded
        return self.id_criterion(torch.cat([torch.zeros_like(logits), logits], 2),
                                 torch.cat([torch.zeros_like(labels), labels], 2),
                                 torch.cat([torch.ones_like(masks), masks], 2))

    def _forward_range(self, model, clip, start, end, carry, idmap, generator):
        device = next(model.parameters()).device
        frames = clip['lq']
        targets = [{k: v.to(device) for k, v in target.items()} for target in clip['targets']]
        if len(carry) == 3:
            states, history, prev = carry
            bg = None
        else:
            states, history, prev, bg = carry
        total = next(model.parameters()).new_zeros(())
        logs, ghost_stats = [], []
        interval = float(clip.get('frame_interval', 1))
        for t in range(start, end):
            image = frames[t].to(device)
            labels = sorted(states)
            mode = model.config.tpsft_mode
            pred = model.ssm_predictor.predict_step([states[k] for k in labels], dt=interval, mode=mode) if mode != 'off' else None
            raw, context = model.detect(image[None], pred)
            out, calibration_stats = calibrate_training_candidates(
                model, self.detection_criterion, raw, context, pred, prev, [targets[t]], bg_enc_rect=bg)
            if t == 0 and model.config.pcdev_mode == 'counterfactual':
                # SetCriterion must not silently teach the newborn head that
                # every object at a truncated clip boundary has just arrived.
                calibrated_logits = out['pred_logits'].clone()
                for batch, (indices, evidence) in enumerate(out['evidence']):
                    calibrated_logits[batch, indices] = (out['raw_logits'][batch, indices] +
                        evidence['delta_cf'][0] + evidence['delta_nb'][0].detach())
                out = {**out, 'pred_logits': calibrated_logits}
            det_loss, matching, _ = native_detection_loss(self.detection_criterion, out, [targets[t]])
            qi, ti = (x.to(device) for x in matching[0])
            loss = det_loss
            terms = {'detection': float(det_loss.detach()), **calibration_stats}
            if model.config.use_hq_teacher and 'hq' in clip:
                hq_images = clip['hq'][t:t+1].to(device)
                hq = model.teacher_features(hq_images)
                flow = model.clfr.compute_cfm_loss(context['srcs'], hq, context['alpha'], context['d_code'],
                                                  context['m_deg_maps'], [targets[t]], context['masks'], context['rectified'])
                loss = loss + self.config.cfm_weight * flow['cfm'] + self.config.cosine_weight * flow['cosine']
                terms.update({k: float(v.detach()) for k, v in flow.items()})
                flags = clip.get('anchor_is_hq')
                is_clean = True if flags is None else bool(flags[t])
                alpha_hq = None
                if is_clean:
                    from .model import as_nested
                    paired = as_nested(hq_images)
                    alpha_hq, _, _ = model.degradation_probe(paired.tensors, paired.mask,
                                                             [f.shape[-2:] for f in hq])
                calib = degradation_calibration_loss(context['srcs'], hq, context['m_deg_maps'],
                                                     context['alpha'], context['masks'], alpha_hq, is_clean)
                loss = loss + self.config.deg_calib_weight * calib['total']
                terms.update(deg_calibration=float(calib['total'].detach()),
                             deg_map_loss=float(calib['map_loss'].detach()),
                             deg_alpha_loss=float(calib['alpha_loss'].detach()),
                             deg_rank_loss=float(calib['rank_loss'].detach()),
                             deg_anchor_loss=float(calib['anchor_loss'].detach()),
                             alpha_target=float(calib['target_alpha'].mean()),
                             alpha_lq=float(context['alpha'].detach().mean()),
                             alpha_hq=None if alpha_hq is None else float(alpha_hq.detach().mean()),
                             anchor_is_hq=is_clean)

            target_by_label = {idmap[int(obj)]: j for j, obj in enumerate(targets[t]['ids'].tolist())}
            if pred is not None:
                pairs = [(k, target_by_label[label]) for k, label in enumerate(labels) if label in target_by_label]
                if pairs:
                    pi, gi = zip(*pairs)
                    selected = {k: v[:, list(pi)] for k, v in pred.items()}
                    motion = motion_nll(selected, targets[t]['boxes'][list(gi)][None])
                    if t + 1 < len(frames) and mode == 'ssm_gated':
                        # Train the positive miss-rate even on fully observed clips:
                        # predict t+1 from state t-1, withholding observation t.
                        from dataclasses import replace
                        future = {idmap[int(obj)]: j for j, obj in enumerate(targets[t + 1]['ids'].tolist())}
                        gap_labels = [label for label in labels if label in future]
                        if gap_labels:
                            missed = [replace(states[label], miss_count=states[label].miss_count + 1) for label in gap_labels]
                            gap_pred = model.ssm_predictor.predict_step(missed, dt=2. * interval)
                            gap_boxes = targets[t + 1]['boxes'][[future[label] for label in gap_labels]][None]
                            gap_loss = motion_nll(gap_pred, gap_boxes)
                            terms['motion_gap'] = float(gap_loss.detach())
                            motion = (motion + gap_loss) / 2

                    loss = loss + self.config.motion_weight * motion
                    terms['motion'] = float(motion.detach())
            cf_loss, stats, ghost_delta = ghost_objective(model, context, pred, [targets[t]], prev, generator, bg_enc_rect=bg)
            terms['cf_ghost_classification'] = float(cf_loss.detach())
            ghost_stats.append(stats)
            if model.config.pcdev_mode in ('counterfactual', 'concat_score'):
                born_ids = {int(obj) for past in targets[:t] for obj in past['ids'].tolist()}
                symmetric, cf_terms, cf_counts = symmetric_counterfactual_loss(
                    out, qi, ti, targets[t]['labels'], ghost_delta, pcdev_mode=model.config.pcdev_mode,
                    frame_in_clip=t, born_ids=born_ids, target_ids=targets[t]['ids'],
                    use_bg_contrast=model.config.use_bg_contrast)
                cf_loss = cf_loss + symmetric
                terms.update({f'cf_{name}': float(value.detach()) for name, value in cf_terms.items()})
                terms.update({f'cf_n_{name}': count for name, count in cf_counts.items()})
            loss = loss + self.config.counterfactual_weight * cf_loss
            terms['counterfactual'] = float(cf_loss.detach())
            current_labels = torch.tensor([idmap[int(i)] for i in targets[t]['ids'][ti]], device=device, dtype=torch.long)
            if t and len(qi):
                born = {int(i) for row in history for i in row['labels'].tolist()}
                unknown = torch.tensor([int(i) if int(i) in born else model.num_id_vocabulary
                                        for i in current_labels], device=device)
                max_history = min(self.config.history_length, model.native.id_decoder.rel_pe_length - 1)
                seq = build_id_sequence(history, out['outputs'][0, qi], out['pred_boxes'][0, qi],
                                        model.num_id_vocabulary, max_history, unknown)
                local_deg = out['local_deg'][0, qi][None, None, None]
                track_labels = torch.tensor(labels, device=device)
                # Native ID training sees matched positives only, exactly as ctrl.
                idloss = self._id_loss(model.decode_ids(seq, local_deg, pred, track_labels))
                loss = loss + self.config.id_weight * idloss
                terms.update(id=float(idloss.detach()), id_main_positives=len(qi), id_main_hard_negatives=0,
                             id_hard_negatives=0)
                hard = hard_id_candidates(out, qi)
                if (model.config.pcdev_mode == 'counterfactual' and pred is not None
                        and len(qi) >= 1 and (len(qi) >= 2 or len(hard) > 0)):
                    queries = torch.cat([qi, hard])
                    ambiguous_labels = torch.cat([unknown, torch.full_like(hard, model.num_id_vocabulary)])
                    auxiliary_seq = build_id_sequence(history, out['outputs'][0, queries].detach(),
                                                      out['pred_boxes'][0, queries].detach(),
                                                      model.num_id_vocabulary, max_history, ambiguous_labels)
                    auxiliary_deg = out['local_deg'][0, queries].detach()[None, None, None]
                    terms['id_hard_negatives'] = len(hard)
                    independent_pred = model.ssm_predictor.predict_step(
                        [states[k].detached() for k in labels], dt=interval, mode=mode)
                    ambiguous = decode_ambiguous_ids(model, auxiliary_seq, len(qi), auxiliary_deg, independent_pred, track_labels,
                                                     training_generator(clip, generator, 'appearance', t))
                    idloss_ambig = self._id_loss(ambiguous)
                    loss = loss + .5 * self.config.id_weight * idloss_ambig
                    terms['id_ambiguous'] = float(idloss_ambig.detach())
            # Retain the within-clip graph so observation-update gates also learn.
            seen = set()
            for j, label in enumerate(current_labels.tolist()):
                q = int(qi[j])
                box, feat = out['pred_boxes'][0, q], out['outputs'][0, q]
                score, deg = out['pred_logits'][0, q].sigmoid().max(), out['local_deg'][0, q]
                # Clean prototypes live in observation-encoder space, as used by PC-DEV.
                from .pc_dev import sample_box_features
                proto_feat = sample_box_features(context['enc_rect'], box[None, None])[0, 0]
                if label in states:
                    k = labels.index(label)
                    hidden = pred['hidden'][0, k] if pred is not None else states[label].hidden
                    states[label] = model.ssm_predictor.update_step(states[label], box, proto_feat, score, deg,
                                                                    dt=interval, predicted_hidden=hidden)
                else:
                    states[label] = model.ssm_predictor.new_state(box, proto_feat, score, deg)
                seen.add(label)
            from dataclasses import replace
            for k, label in enumerate(labels):
                if label not in seen:
                    old = states[label]
                    states[label] = replace(old, box=pred['mu'][0, k] if pred is not None else old.box,
                                            hidden=pred['hidden'][0, k] if pred is not None else old.hidden,
                                            miss_count=old.miss_count + 1)
                    if states[label].miss_count >= self.config.miss_tolerance:
                        del states[label]
            history.append(dict(features=out['outputs'][0, qi], boxes=out['pred_boxes'][0, qi], labels=current_labels))
            history = history[-self.config.history_length:]
            prev = context['enc_rect']
            bg = update_bg_ema(bg, context['enc_rect'], model.config.bg_ema_gamma)
            total = total + loss
            logs.append(terms)
        return total / (end-start), dict(frames=logs, ghosts=ghost_stats), (states, history, prev, bg)
