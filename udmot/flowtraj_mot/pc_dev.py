"""Pure-observation counterfactual verifier, temporal coherence and ID fusion."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from .tp_sft import memory_maps


class NonNegZeroInitSoftplus(torch.autograd.Function):
    """Nonnegative shifted softplus with a feasible descent direction at zero.

    This is the architect-specified projected backward, not the ordinary derivative
    of clamp: negative upstream gradients can reopen a closed gate.
    """
    @staticmethod
    def forward(ctx, x):
        y = F.softplus(x) - math.log(2)
        ctx.save_for_backward(x, y)
        return y.clamp_min(0.)

    @staticmethod
    def backward(ctx, grad_output):
        x, y = ctx.saved_tensors
        allowed = (y > 0) | (grad_output < 0)
        return grad_output * x.sigmoid() * allowed


def sample_map(feature, boxes, valid_ratio):
    """3x3 box-aligned sampling in valid-image coordinates (align_corners=False)."""
    b, q, _ = boxes.shape
    if q == 0:
        return feature.new_empty(b, 0, feature.shape[1])
    axis = boxes.new_tensor([-.5, 0., .5])
    y, x = torch.meshgrid(axis, axis, indexing='ij')
    offsets = torch.stack([x.flatten(), y.flatten()], -1)
    grid = boxes[:, :, None, :2] + offsets[None, None] * boxes[:, :, None, 2:]
    grid = grid * valid_ratio[:, None, None] * 2 - 1
    sampled = F.grid_sample(feature, grid.reshape(b, q, 9, 2), align_corners=False)
    return sampled.mean(-1).transpose(1, 2)


def sample_box_features(enc_dict, boxes):
    maps = memory_maps(enc_dict)
    samples = []
    for l, feature in enumerate(maps):
        h, w = feature.shape[-2:]
        s = int(enc_dict['level_start_index'][l])
        mask = enc_dict['mask_flatten'][:, s:s + h * w].reshape(-1, 1, h, w)
        samples.append(sample_map(feature.masked_fill(mask, 0), boxes, enc_dict['valid_ratios'][:, l]))
    return torch.stack(samples).mean(0)


def mahalanobis_matrix(boxes, pred_tracks):
    if pred_tracks is None or pred_tracks['mu'].shape[1] == 0:
        return boxes.new_zeros(*boxes.shape[:2], 0)
    diff = boxes[:, :, None] - pred_tracks['mu'][:, None]
    size, sigma = pred_tracks['mu'][..., 2:], pred_tracks['sigma']
    eff_sigma = torch.cat([(.35 * size + sigma[..., :2]).clamp(.012, .25),
                           (.40 * size + sigma[..., 2:]).clamp(.012, .25)], -1)
    d2 = (diff.square() / (eff_sigma[:, None].square() + 1e-6)).sum(-1)
    return d2.masked_fill(~pred_tracks['valid'][:, None], 1e6)


def zero_mlp(cin, cout, width=128):
    head = nn.Sequential(nn.Linear(cin, width), nn.SiLU(), nn.Linear(width, cout))
    nn.init.zeros_(head[-1].weight)
    nn.init.zeros_(head[-1].bias)
    return head


def update_bg_ema(bg_enc_rect, enc_rect, gamma=0.10):
    """Causal online EMA over rectified encoder memory for stationary roadside background."""
    if enc_rect is None:
        return bg_enc_rect
    detached = {k: v.detach() for k, v in enc_rect.items()}
    if bg_enc_rect is None or bg_enc_rect['memory'].shape != detached['memory'].shape:
        return detached
    updated = dict(detached)
    updated['memory'] = (1.0 - gamma) * bg_enc_rect['memory'].detach() + gamma * detached['memory']
    return updated


class PredictiveCounterfactualVerifier(nn.Module):
    def __init__(self, config, num_classes):
        super().__init__()
        self.config = config
        self.cf_head = zero_mlp(256 * 3 + 5 + num_classes, num_classes)
        self.concat_head = zero_mlp(256 + 1 + num_classes, num_classes)
        self.newborn_head = zero_mlp(256 * 2 + 4 + num_classes, num_classes, 128)
        self.bg_contrast_head = zero_mlp(256 + 4 + num_classes, num_classes, 64) if config.use_bg_contrast else None
        # Exactly zero initially; nonnegative forward and feasible-direction backward.
        self.beta_scale = nn.Linear(2, 1, bias=False)
        nn.init.zeros_(self.beta_scale.weight)

    def forward(self, enc_rect, enc_trans, boxes, raw_logits, m_deg_maps,
                pred_tracks=None, prev_enc_rect=None, bg_enc_rect=None):
        z_obs = sample_box_features(enc_rect, boxes)
        z_joint = sample_box_features(enc_trans, boxes)
        deg = sample_map(m_deg_maps[0], boxes, enc_rect['valid_ratios'][:, 0])
        d2 = mahalanobis_matrix(boxes, pred_tracks)
        prior = torch.zeros_like(deg)
        exclusive_prior, parasitic_dup = torch.zeros_like(deg), torch.zeros_like(deg)
        proto = torch.zeros_like(z_obs)
        distance = torch.full_like(deg, 1e6)
        cosine = torch.zeros_like(deg)
        if d2.shape[-1] and boxes.shape[1]:
            sims = F.normalize(z_obs, dim=-1) @ F.normalize(pred_tracks['proto'], dim=-1).transpose(1, 2)
            # Spatial gate first, appearance resolves compatible alternatives.
            compatible = d2 <= self.config.mahalanobis_gate
            cost = (d2 - 2 * sims).masked_fill(~compatible, 1e6)
            idx = cost.argmin(-1)
            distance = d2.gather(-1, idx[..., None])
            supported = compatible.any(-1, keepdim=True)
            affinity = raw_logits.amax(-1)[..., None] + 2. * sims - .5 * d2
            winners = affinity.masked_fill(~compatible, -1e6).argmax(dim=1)
            owner = winners.gather(1, idx)[..., None]
            query = torch.arange(boxes.shape[1], device=boxes.device)[None, :, None]
            exclusive_prior = (supported & (query == owner)).to(z_obs.dtype)
            parasitic_dup = (supported & (query != owner)).to(z_obs.dtype)
            prior = exclusive_prior + parasitic_dup
            proto = pred_tracks['proto'].gather(1, idx[..., None].expand(-1, -1, 256)) * prior
            cosine = sims.gather(-1, idx[..., None]) * prior
        cf = torch.zeros_like(raw_logits)
        nb = torch.zeros_like(raw_logits)
        corr_max = torch.zeros_like(deg)
        corr_mean = torch.zeros_like(deg)
        bg_sim = torch.zeros_like(deg)
        fg_contrast = torch.zeros_like(deg)
        if self.config.pcdev_mode == 'counterfactual':
            evidence = torch.cat([z_obs, z_joint - z_obs, z_obs * proto, cosine,
                                  torch.exp(-.1 * distance), deg, exclusive_prior, parasitic_dup, raw_logits], -1)
            cf = 1.5 * torch.tanh(self.cf_head(evidence) / 1.5) * exclusive_prior
            if boxes.shape[1]:
                prev_best = torch.zeros_like(z_obs)
                has_prev = torch.zeros_like(deg)
                if prev_enc_rect is not None:
                    shifted = []
                    for dy in (-.025, 0., .025):
                        for dx in (-.025, 0., .025):
                            shifted.append(boxes + boxes.new_tensor([dx, dy, 0, 0]))
                    previous = sample_box_features(prev_enc_rect, torch.cat(shifted, 1))
                    previous = previous.reshape(boxes.shape[0], 9, boxes.shape[1], -1)
                    corr = F.cosine_similarity(previous, z_obs[:, None], dim=-1, eps=1e-6)
                    best = corr.max(1)
                    corr_max = best.values[..., None]
                    corr_mean = corr.mean(1)[..., None]
                    prev_best = previous.gather(1, best.indices[:, None, :, None].expand(
                        -1, 1, -1, z_obs.shape[-1])).squeeze(1)
                    has_prev = torch.ones_like(deg)
                # This head can learn semantics at frame zero without modifying
                # any current/past observation, transport or detector features.
                nb_in = torch.cat([z_obs.detach(), (z_obs.detach() - prev_best.detach()) * has_prev,
                                   corr_max.detach(), corr_mean.detach(), has_prev,
                                   deg.detach(), raw_logits.detach()], dim=-1)
                nb = 1.5 * torch.tanh(self.newborn_head(nb_in) / 1.5) * (1. - prior)
                if self.bg_contrast_head is not None:
                    has_bg = torch.zeros_like(deg)
                    if bg_enc_rect is not None:
                        z_bg = sample_box_features(bg_enc_rect, boxes)
                        bg_sim = F.cosine_similarity(z_obs, z_bg, dim=-1, eps=1e-6)[..., None]
                        denom = z_obs.norm(dim=-1, keepdim=True) + z_bg.norm(dim=-1, keepdim=True) + 1e-6
                        fg_contrast = (z_obs - z_bg).norm(dim=-1, keepdim=True) / denom
                        has_bg = torch.ones_like(deg)
                    bg_in = torch.cat([z_obs.detach(), bg_sim.detach(), fg_contrast.detach(),
                                       has_bg, deg.detach(), raw_logits.detach()], dim=-1)
                    delta_bg = 0.8 * torch.tanh(self.bg_contrast_head(bg_in) / 0.8) * (1. - prior) * has_bg
                    nb = nb + delta_bg
        elif self.config.pcdev_mode == 'concat_score':
            cf = 1.5 * torch.tanh(self.concat_head(torch.cat([z_joint, deg, raw_logits], -1)) / 1.5)
        return dict(logits=raw_logits + cf + nb, delta_cf=cf, delta_nb=nb, z_obs=z_obs,
                    z_joint=z_joint, local_deg=deg.squeeze(-1), has_prior=prior.squeeze(-1),
                    exclusive_prior=exclusive_prior, parasitic_dup=parasitic_dup,
                    d2=d2, max_prev_corr=corr_max.squeeze(-1), mean_prev_corr=corr_mean.squeeze(-1),
                    bg_sim=bg_sim.squeeze(-1), fg_contrast=fg_contrast.squeeze(-1))

    def fuse_id_logits(self, motip_id_logits, m_deg_i, d_mahalanobis_matrix, track_labels=None):
        if self.config.pcdev_mode != 'counterfactual' or d_mahalanobis_matrix.shape[-1] == 0:
            return motip_id_logits
        beta_input = torch.stack([torch.ones_like(m_deg_i), m_deg_i], -1)
        beta = NonNegZeroInitSoftplus.apply(20.0 * self.beta_scale(beta_input)).clamp_max(1.5)
        d_min = d_mahalanobis_matrix.min(dim=-1, keepdim=True).values
        anchor = d_min.clamp_max(self.config.mahalanobis_gate)
        d_eff = (d_mahalanobis_matrix - anchor).clamp(0., 25.)
        correction = beta * (-.5 * d_eff)
        delta = torch.zeros_like(motip_id_logits)
        if track_labels is None:
            if correction.shape[-1] != motip_id_logits.shape[-1] - 1:
                raise ValueError('Provide track_labels to map active tracks into the ID vocabulary')
            delta[..., :-1] = correction
        else:
            labels = track_labels.expand(*correction.shape[:-1], -1)
            if (labels < 0).any() or (labels >= motip_id_logits.shape[-1] - 1).any():
                raise ValueError('Active track label outside native vocabulary')
            delta = delta.scatter(-1, labels, correction)
        return motip_id_logits + delta
