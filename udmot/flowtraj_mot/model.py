"""Clean MOTIP wrapper. Runtime forward has no HQ/GT/supervision arguments."""
import copy
import torch
from torch import nn
import torch.nn.functional as F
from utils.nested_tensor import NestedTensor, nested_tensor_from_tensor_list
from .config import FlowTrajConfig
from .compat import install_cpu_attention
from .degradation_probe import PhysicalDegradationProbe
from .clfr import ConditionalLatentFlowRectifier
from .ssm_predictor import SelectiveKinematicSSM
from .tp_sft import TrajectoryFeatureTransporter
from .pc_dev import PredictiveCounterfactualVerifier, mahalanobis_matrix, sample_map
from .native import load_native_weights


def as_nested(frames):
    if isinstance(frames, NestedTensor):
        return frames
    if isinstance(frames, torch.Tensor) and frames.ndim == 3:
        frames = [frames]
    return nested_tensor_from_tensor_list(frames)


def extract_projected(detr, frames):
    samples = as_nested(frames)
    features, pos = detr.backbone(samples)
    srcs, masks = [], []
    for l, feat in enumerate(features):
        src, mask = feat.decompose()
        srcs.append(detr.input_proj[l](src))
        masks.append(mask)
    n = len(srcs)
    for l in range(n, detr.num_feature_levels):
        src = detr.input_proj[l](features[-1].tensors if l == n else srcs[-1])
        mask = F.interpolate(samples.mask[None].float(), size=src.shape[-2:]).bool()[0]
        pos.append(detr.backbone[1](NestedTensor(src, mask)).to(src.dtype))
        srcs.append(src)
        masks.append(mask)
    return srcs, masks, pos


class FlowTrajMOT(nn.Module):
    def __init__(self, native_motip, config=None):
        super().__init__()
        self.config = config or FlowTrajConfig()
        # Reject injected legacy modules rather than silently bypassing their weights.
        for name, module in native_motip.named_modules():
            if any(token in name.split('.') for token in ('pofg', 'vin', 'nkste', 'apcb_head', 'history_attention')):
                raise ValueError(f'FlowTraj requires a clean native MOTIP, found {name}')
            if any(getattr(module, key, False) for key in ('predmot_v3', 'ces_full', 'unified_queries')):
                raise ValueError(f'Legacy switch enabled on {name}')
        from models.motip.id_decoder import IDDecoder
        if type(native_motip.id_decoder) is not IDDecoder:
            raise ValueError('The original native IDDecoder is required')
        if native_motip.detr.two_stage or native_motip.detr.num_feature_levels != 4:
            raise ValueError('Only four-scale, one-stage native MOTIP is supported')
        self.native = install_cpu_attention(native_motip)
        self.degradation_probe = PhysicalDegradationProbe()
        self.clfr = ConditionalLatentFlowRectifier(self.config)
        self.ssm_predictor = SelectiveKinematicSSM()
        self.tp_sft = TrajectoryFeatureTransporter(self.config)
        self.pc_dev = PredictiveCounterfactualVerifier(self.config, self.detr.class_embed[-1].out_features)
        self.hq_teacher = copy.deepcopy(self.detr).eval().requires_grad_(False) if self.config.use_hq_teacher else None

    @property
    def detr(self):
        return self.native.detr

    @property
    def num_id_vocabulary(self):
        return self.native.num_id_vocabulary

    def train(self, mode=True):
        super().train(mode)
        if self.hq_teacher is not None:
            self.hq_teacher.eval()
        return self

    def load_native_checkpoint(self, path):
        result = load_native_weights(self.native, path)
        if self.hq_teacher is not None:
            self.hq_teacher.load_state_dict(self.detr.state_dict(), strict=True)
        return result

    def encode_observation(self, frames):
        samples = as_nested(frames)
        srcs, masks, pos = extract_projected(self.detr, samples)
        pure_native = (self.config.clfr_mode == self.config.tpsft_mode == self.config.pcdev_mode == 'off'
                       and not self.config.use_hq_teacher)
        if pure_native:
            alpha, code = srcs[0].new_zeros(len(srcs[0]), 1), srcs[0].new_zeros(len(srcs[0]), 64)
            maps = [src.new_zeros(len(src), 1, *src.shape[-2:]) for src in srcs]
        else:
            alpha, code, maps = self.degradation_probe(samples.tensors, samples.mask, [x.shape[-2:] for x in srcs])
        rectified = self.clfr(srcs, alpha, code, maps)
        enc = self.detr.transformer.encode(rectified, masks, pos)
        return dict(srcs=srcs, masks=masks, rectified=rectified, alpha=alpha, d_code=code,
                    m_deg_maps=maps, enc_rect=enc)

    def calibrate(self, out, context, pred_tracks=None, prev_enc_rect=None, candidate_indices=None, bg_enc_rect=None):
        # The training objective supplies all matched positives plus hard negatives.
        # Inference uses an explicit floor and top-k cap; final thresholds remain fixed.
        logits, boxes = out['pred_logits'], out['pred_boxes']
        b, q, c = logits.shape
        if self.config.pcdev_mode == 'off':
            deg = sample_map(context['m_deg_maps'][0], boxes, context['enc_rect']['valid_ratios'][:, 0]).squeeze(-1)
            return {**out, 'raw_logits': logits, 'local_deg': deg, 'evidence': [], 'context': context}
        candidate_mask = torch.ones(b, q, dtype=torch.bool, device=logits.device)
        if candidate_indices is not None:
            candidate_mask.zero_()
            for i, ids in enumerate(candidate_indices):
                candidate_mask[i, ids] = True
        elif not self.training:
            score = logits.sigmoid().amax(-1)
            candidate_mask = score >= self.config.candidate_score_floor
            top = score.topk(min(q, self.config.candidate_topk), dim=1).indices
            topmask = torch.zeros_like(candidate_mask).scatter(1, top, True)
            candidate_mask &= topmask
        calibrated = logits.clone()
        local_deg = sample_map(context['m_deg_maps'][0], boxes, context['enc_rect']['valid_ratios'][:, 0]).squeeze(-1)
        details = []
        def slice_enc(enc, i):
            if enc is None:
                return None
            return {k: v if k in ('spatial_shapes', 'level_start_index') else v[i:i+1] for k, v in enc.items()}
        for i in range(b):
            idx = candidate_mask[i].nonzero().flatten()
            tracks = None if pred_tracks is None else {k: v[i:i+1] for k, v in pred_tracks.items()}
            evidence = self.pc_dev(slice_enc(context['enc_rect'], i), slice_enc(context['enc_trans'], i),
                                   boxes[i:i+1, idx], logits[i:i+1, idx], [m[i:i+1] for m in context['m_deg_maps']],
                                   tracks, slice_enc(prev_enc_rect, i), slice_enc(bg_enc_rect, i))
            calibrated[i, idx] = evidence['logits'][0]
            local_deg[i, idx] = evidence['local_deg'][0]
            details.append((idx, evidence))
        return {**out, 'pred_logits': calibrated, 'raw_logits': logits, 'local_deg': local_deg,
                'evidence': details, 'context': context}

    def forward(self, frames=None, pred_tracks=None, prev_enc_rect=None, *, part='detr',
                seq_info=None, use_decoder_checkpoint=False, bg_enc_rect=None):
        if part == 'trajectory_modeling':
            return self.native(part=part, seq_info=seq_info)
        if part == 'id_decoder':
            return self.native(part=part, seq_info=seq_info, use_decoder_checkpoint=use_decoder_checkpoint)
        if part != 'detr':
            raise ValueError(f'Unsupported part: {part}')
        out, context = self.detect(frames, pred_tracks)
        return self.calibrate(out, context, pred_tracks, prev_enc_rect, bg_enc_rect=bg_enc_rect)

    def detect(self, frames, pred_tracks=None):
        """Uncalibrated detector and observation context for sparse training matching."""
        context = self.encode_observation(frames)
        context['enc_trans'] = self.tp_sft(context['enc_rect'], context['m_deg_maps'], pred_tracks)
        return self.detr.forward_pred(cache=context['enc_trans']), context

    def decode_ids(self, seq_info, local_deg=None, pred_tracks=None, track_labels=None):
        seq_info = self.native(part='trajectory_modeling', seq_info=dict(seq_info))
        logits, labels, masks = self.native(part='id_decoder', seq_info=seq_info)
        if local_deg is not None and pred_tracks is not None:
            shape = seq_info['unknown_boxes'].shape
            d2 = mahalanobis_matrix(seq_info['unknown_boxes'].reshape(shape[0], -1, 4), pred_tracks)
            d2 = d2.reshape(*shape[:-1], -1)
            # Auxiliary ID layers concatenate along the batch axis.
            repeat = logits.shape[0] // shape[0]
            if repeat > 1:
                d2 = d2.repeat(repeat, 1, 1, 1, 1)
                local_deg = local_deg.repeat(repeat, 1, 1, 1)
            logits = self.pc_dev.fuse_id_logits(logits, local_deg, d2, track_labels)
        return logits, labels, masks

    @torch.no_grad()
    def teacher_features(self, hq_frames):
        if not self.training or self.hq_teacher is None:
            raise RuntimeError('HQ teacher is training-only and must be enabled explicitly')
        self.hq_teacher.eval()
        return extract_projected(self.hq_teacher, hq_frames)[0]
