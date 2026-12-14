"""Conditional flow matching and severity-adaptive Heun integration."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from .degradation_probe import SeparableConv


class VelocityBlock(nn.Module):
    def __init__(self, channels=256):
        super().__init__()
        self.condition = nn.Sequential(nn.Linear(96, channels), nn.SiLU(), nn.Linear(channels, 2 * channels))
        self.body1 = SeparableConv(channels + 1, channels, 32)
        self.body2 = SeparableConv(channels, channels, 32)
        self.out = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.register_buffer('frequencies', torch.exp(torch.linspace(0, -math.log(10000), 16)))

    def forward(self, z, tau, code, degradation):
        phase = tau.reshape(-1, 1) * self.frequencies[None] * (2 * math.pi)
        condition = torch.cat([code, phase.sin(), phase.cos()], -1)
        scale, shift = self.condition(condition).chunk(2, -1)
        h = self.body1(torch.cat([z, degradation], 1))
        h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return self.out(self.body2(h))


class ConditionalLatentFlowRectifier(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList([VelocityBlock() for _ in range(4)])

    def horizon(self, alpha):
        c = self.config
        return (1 + c.clfr_extrap_gamma * F.relu(alpha - c.clfr_extrap_alpha_ref)).clamp(1, c.clfr_max_horizon)

    def _velocity(self, level, x, tau, d_code, deg):
        clip = self.config.clfr_soft_clip
        return (.05 + .95 * deg) * clip * torch.tanh(self.blocks[level](x, tau, d_code, deg) / clip)

    def integrate_unit(self, srcs, d_code, m_deg_maps):
        """Integrate to the supervised tau=1 endpoint with Heun steps."""
        dt = 1.0 / self.config.clfr_steps
        result = []
        for level, (src, deg) in enumerate(zip(srcs, m_deg_maps)):
            z = src
            tau = src.new_zeros(src.shape[0], 1)
            for _ in range(self.config.clfr_steps):
                v1 = self._velocity(level, z, tau, d_code, deg)
                v2 = self._velocity(level, z + dt * v1, tau + dt, d_code, deg)
                z = z + .5 * dt * (v1 + v2)
                tau = tau + dt
            result.append(z)
        return result

    def rectify(self, srcs, alpha, d_code, m_deg_maps):
        c = self.config
        if c.clfr_mode == 'off':
            return srcs
        if c.clfr_mode == 'l2_distill':
            result = []
            for block, src, deg in zip(self.blocks, srcs, m_deg_maps):
                tau = src.new_zeros(src.shape[0], 1)
                deg_gate = .05 + .95 * deg
                result.append(src + deg_gate * block(src, tau, d_code, deg))
            return result
        z_units = self.integrate_unit(srcs, d_code, m_deg_maps)
        extra = self.horizon(alpha) - 1.0
        if not (extra > 0).any():
            return z_units
        result = []
        for level, (z_unit, deg) in enumerate(zip(z_units, m_deg_maps)):
            energy = z_unit.detach().pow(2).mean(1, keepdim=True).sqrt()
            valid = deg > 0
            count = valid.sum((2, 3), keepdim=True)
            mean_energy = torch.where(count > 0,
                                      (energy * valid).sum((2, 3), keepdim=True) / count.clamp_min(1),
                                      energy.mean((2, 3), keepdim=True)).clamp_min(1e-5)
            salience = torch.sigmoid(3.0 * (energy / mean_energy - 1.15))
            ones = z_unit.new_ones(z_unit.shape[0], 1)
            result.append(z_unit + extra[:, :, None, None] * salience
                          * self._velocity(level, z_unit, ones, d_code, deg))
        return result

    forward = rectify

    def compute_cfm_loss(self, f_lq, f_hq, alpha, d_code, m_deg_maps, targets, masks, f_rect=None):
        zero = f_lq[0].sum() * 0
        if self.config.clfr_mode == 'off':
            return {'cfm': zero, 'cosine': zero}
        f_rect = self.rectify(f_lq, alpha, d_code, m_deg_maps) if f_rect is None else f_rect
        tau = torch.rand((f_lq[0].shape[0], 1), device=f_lq[0].device, dtype=f_lq[0].dtype)
        if self.config.clfr_mode == 'flow':
            z_units = self.integrate_unit(f_lq, d_code, m_deg_maps)
            tau1, tau2 = .5 * tau, .5 * tau + .5
        losses, cosines = [], []
        for l, (lq, hq, rect, mask) in enumerate(zip(f_lq, f_hq, f_rect, masks)):
            hq = hq.detach()
            valid = ~mask
            obj = target_region_mask(targets, mask)
            weights = valid.to(lq.dtype) * (1 + 2 * obj.to(lq.dtype))
            u_target = (hq - lq).detach()
            if self.config.clfr_mode == 'l2_distill':
                error = rect - hq
                level_mse = error.square().mean(1)
            else:
                scale = u_target.pow(2).mean().sqrt().clamp_min(1.).detach()
                t1, t2 = tau1[:, :, None, None], tau2[:, :, None, None]
                z1 = (1 - t1) * lq + t1 * hq
                z2 = (1 - t2) * lq + t2 * hq
                v_err1 = (self._velocity(l, z1, tau1, d_code, m_deg_maps[l]) - u_target) / scale
                v_err2 = (self._velocity(l, z2, tau2, d_code, m_deg_maps[l]) - u_target) / scale
                end_err = (z_units[l] - hq) / scale
                level_mse = (.25 * v_err1.square().mean(1) + .25 * v_err2.square().mean(1)
                             + .50 * end_err.square().mean(1))
            losses.append((level_mse * weights).sum() / weights.sum().clamp_min(1))
            cosine = 1 - F.cosine_similarity(rect, hq, dim=1, eps=1e-6)
            cosines.append((cosine * obj).sum() / obj.sum().clamp_min(1))
        return {'cfm': torch.stack(losses).mean(), 'cosine': torch.stack(cosines).mean()}


def target_region_mask(targets, padding_mask):
    b, h, w = padding_mask.shape
    y, x = torch.meshgrid(torch.arange(h, device=padding_mask.device) + .5,
                          torch.arange(w, device=padding_mask.device) + .5, indexing='ij')
    region = torch.zeros_like(padding_mask)
    for i, target in enumerate(targets):
        vh = (~padding_mask[i, :, 0]).sum().clamp_min(1)
        vw = (~padding_mask[i, 0]).sum().clamp_min(1)
        for cx, cy, bw, bh in target['boxes']:
            region[i] |= ((x / vw >= cx - bw / 2) & (x / vw <= cx + bw / 2)
                          & (y / vh >= cy - bh / 2) & (y / vh <= cy + bh / 2))
    return region & ~padding_mask
