"""Selective diagonal state-space dynamics with protected appearance prototypes."""
from dataclasses import dataclass, replace
import math
import torch
from torch import nn
import torch.nn.functional as F


@dataclass
class TrackSSMState:
    box: torch.Tensor
    vel: torch.Tensor
    hidden: torch.Tensor
    proto_feat: torch.Tensor
    proto_snr: torch.Tensor
    miss_count: int = 0
    hit_count: int = 1
    last_score: float = 1.

    def detached(self):
        return replace(self, **{k: getattr(self, k).detach() for k in
                                ('box', 'vel', 'hidden', 'proto_feat', 'proto_snr')})


class SelectiveKinematicSSM(nn.Module):
    def __init__(self):
        super().__init__()
        self.miss_embed = nn.Embedding(128, 16)
        self.input = nn.Linear(24, 128)
        self.delta = nn.Linear(24, 128)
        self.b_select = nn.Linear(24, 128)
        self.log_a = nn.Parameter(torch.zeros(128))
        self.box_head = nn.Linear(128, 4)
        self.std_head = nn.Linear(128, 4)
        self.miss_rate_head = nn.Linear(128, 4)
        self.update_gate = nn.Linear(10, 4)
        self.observation = nn.Linear(260, 128)
        self.hidden_gate = nn.Linear(256, 128)
        nn.init.zeros_(self.box_head.weight)
        nn.init.zeros_(self.box_head.bias)
        nn.init.zeros_(self.std_head.weight)
        nn.init.constant_(self.std_head.bias, math.log(.04))
        nn.init.zeros_(self.miss_rate_head.weight)
        nn.init.constant_(self.miss_rate_head.bias, math.log(math.expm1(.10)))

    def new_state(self, box, feature, score=1., local_deg=0.):
        score = torch.as_tensor(score, device=box.device, dtype=box.dtype)
        deg = torch.as_tensor(local_deg, device=box.device, dtype=box.dtype)
        snr = ((1 - deg).square() * score).clamp(.02, 1)
        return TrackSSMState(box, torch.zeros_like(box), box.new_zeros(128),
                             F.normalize(feature, dim=-1, eps=1e-6), snr, last_score=float(score.detach()))

    def predict_step(self, states, dt=1., mode='ssm_gated'):
        if not states:
            return None
        box, vel, hidden = (torch.stack([getattr(s, k) for s in states]) for k in ('box', 'vel', 'hidden'))
        miss = box.new_tensor([s.miss_count for s in states])
        dt = torch.as_tensor(dt, device=box.device, dtype=box.dtype).reshape(-1, 1)
        if (dt <= 0).any():
            raise ValueError('dt must be positive')
        if any(s.miss_count < 0 for s in states):
            raise ValueError('miss_count must be nonnegative')
        if mode == 'ssm_gated':
            def evolve(x):
                delta = F.softplus(self.delta(x)) * dt
                return torch.exp(-delta * self.log_a.exp()) * hidden + delta * self.b_select(x) * self.input(x)
            x_base = torch.cat([box, vel, self.miss_embed(torch.zeros_like(miss, dtype=torch.long))], -1)
            hidden_base = evolve(x_base)
            x = torch.cat([box, vel, self.miss_embed(miss.long().clamp_max(127))], -1)
            hidden = evolve(x)
            residual = .1 * torch.tanh(self.box_head(hidden))
            base_logstd = self.std_head(hidden_base).clamp(-4.5, -.7)
            rate = .05 + F.softplus(self.miss_rate_head(hidden_base))
        else:
            residual = torch.zeros_like(box)
            base_logstd = torch.full_like(box, math.log(.04))
            rate = torch.full_like(box, .15)
        # O(1) in miss_count. Strict growth before the mandated upper clamp;
        # after saturation uncertainty is constant, never decreasing.
        logstd = (base_logstd + rate * miss[:, None]).clamp(-4.5, -.7)
        sigma = logstd.exp()
        mu = (box + dt * vel + residual).clamp(0, 1)
        hits = box.new_tensor([s.hit_count for s in states])
        maturity = (1. - torch.exp(-.7 * hits)).clamp(.1, 1.)
        return dict(maturity=maturity[None], mu=mu[None], sigma=sigma[None], hidden=hidden[None],
                    proto=torch.stack([s.proto_feat for s in states])[None],
                    valid=torch.ones(1, len(states), dtype=torch.bool, device=box.device),
                    miss_count=miss[None], conf=box.new_tensor([[s.last_score for s in states]]))

    def update_step(self, state, obs_box, obs_feat, obs_score, local_deg, dt=1., predicted_hidden=None):
        score = torch.as_tensor(obs_score, device=obs_box.device, dtype=obs_box.dtype)
        deg = torch.as_tensor(local_deg, device=obs_box.device, dtype=obs_box.dtype)
        velocity = (obs_box - state.box) / dt
        gate = self.update_gate(torch.cat([obs_box - state.box, state.vel,
                                          score.reshape(1), deg.reshape(1)])).sigmoid()
        vel = (1 - gate) * state.vel + gate * velocity
        hidden = state.hidden if predicted_hidden is None else predicted_hidden
        obs_hidden = torch.tanh(self.observation(torch.cat([obs_feat, obs_box])))
        hg = self.hidden_gate(torch.cat([hidden, obs_hidden])).sigmoid()
        hidden = (1 - hg) * hidden + hg * obs_hidden
        clean = ((1 - deg).square() * score).clamp(.02, 1.)
        eta = clean / (clean + .85 * state.proto_snr).clamp_min(1e-6)
        proto = F.normalize((1 - eta) * state.proto_feat + eta * F.normalize(obs_feat, dim=-1), dim=-1, eps=1e-6)
        return TrackSSMState(obs_box, vel, hidden, proto, .85 * state.proto_snr + clean,
                             0, state.hit_count + 1, float(score.detach()))
