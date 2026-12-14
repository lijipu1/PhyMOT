"""Gaussian transport into encoder memory, without adding object queries."""
import torch
from torch import nn
import torch.nn.functional as F


def memory_maps(enc):
    memory = enc['memory']
    result = []
    for shape, start in zip(enc['spatial_shapes'], enc['level_start_index']):
        h, w = map(int, shape)
        s = int(start)
        result.append(memory[:, s:s + h * w].transpose(1, 2).reshape(memory.shape[0], -1, h, w))
    return result


class TrajectoryFeatureTransporter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.proto_proj = nn.Linear(256, 256)
        self.gates = nn.ModuleList([nn.Conv2d(2, 1, 1) for _ in range(4)])
        self.residuals = nn.ModuleList([nn.Sequential(nn.Conv2d(768, 256, 1), nn.GroupNorm(32, 256),
                                                     nn.SiLU(), nn.Conv2d(256, 256, 1)) for _ in range(4)])
        for block in self.residuals:
            nn.init.zeros_(block[-1].weight)
            nn.init.zeros_(block[-1].bias)

    def forward(self, enc_rect, m_deg_maps, pred_tracks):
        if (self.config.tpsft_mode == 'off' or pred_tracks is None or
                pred_tracks['mu'].shape[1] == 0 or not pred_tracks['valid'].any()):
            return dict(enc_rect)
        p = pred_tracks
        mu, sigma = p['mu'], p['sigma']
        proto = self.proto_proj(p['proto'])
        age = torch.exp(-.15 * p['miss_count']) * p['conf'] * p.get('maturity', 1.) * p['valid']
        deltas = []
        for l, (feat, deg) in enumerate(zip(memory_maps(enc_rect), m_deg_maps)):
            b, _, h, w = feat.shape
            y, x = torch.meshgrid(torch.arange(h, device=feat.device, dtype=feat.dtype) + .5,
                                  torch.arange(w, device=feat.device, dtype=feat.dtype) + .5, indexing='ij')
            ratio = enc_rect['valid_ratios'][:, l].clamp_min(1e-6)
            x = x[None, None] / (w * ratio[:, None, None, None, 0])
            y = y[None, None] / (h * ratio[:, None, None, None, 1])
            sx = (.5 * mu[..., 2] + .5 * sigma[..., 0] * mu[..., 2].clamp_min(.04) / .04).clamp_min(.008)
            sy = (.5 * mu[..., 3] + .5 * sigma[..., 1] * mu[..., 3].clamp_min(.04) / .04).clamp_min(.008)
            distance = ((x - mu[..., 0, None, None]) / sx[..., None, None]).square()
            distance = distance + ((y - mu[..., 1, None, None]) / sy[..., None, None]).square()
            gaussian = torch.exp(-.5 * distance) * p['valid'][..., None, None]
            gaussian = gaussian * (gaussian >= .05)
            start = int(enc_rect['level_start_index'][l])
            valid = ~enc_rect['mask_flatten'][:, start:start + h * w].reshape(b, h, w)
            gaussian = gaussian * valid[:, None]
            gaussian = gaussian / (1 + gaussian.sum(1, keepdim=True))
            coverage = gaussian.sum(1, keepdim=True)
            projected = torch.einsum('bmhw,bmc->bchw', gaussian * age[..., None, None], proto)
            gate = (self.gates[l](torch.cat([deg, coverage], 1)).sigmoid()
                    if self.config.tpsft_mode == 'ssm_gated' else torch.ones_like(coverage))
            raw = self.residuals[l](torch.cat([feat, projected, projected - feat], 1))
            feat_rms = feat.detach().pow(2).mean(1, keepdim=True).sqrt().clamp_min(.1)
            cap = .25 * feat_rms
            delta = cap * torch.tanh(raw / cap) * gate * coverage
            deltas.append(delta.flatten(2).transpose(1, 2))
        return {**enc_rect, 'memory': enc_rect['memory'] + torch.cat(deltas, 1)}
