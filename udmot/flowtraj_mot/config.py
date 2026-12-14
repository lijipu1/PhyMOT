"""Validated experiment switches; evaluation thresholds are deliberately fixed."""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
import yaml


@dataclass(frozen=True)
class FlowTrajConfig:
    clfr_mode: str = 'flow'
    clfr_steps: int = 2
    clfr_extrap_alpha_ref: float = .45
    clfr_extrap_gamma: float = .5
    clfr_max_horizon: float = 1.5
    clfr_soft_clip: float = 5.
    tpsft_mode: str = 'ssm_gated'
    pcdev_mode: str = 'counterfactual'
    counterfactual_ghost_prob: float = .35
    candidate_score_floor: float = .05
    candidate_topk: int = 100
    mahalanobis_gate: float = 14.
    confirm_obs_thresh: float = 0.45
    tentative_max_jump: float = 0.22
    confirmed_max_d2: float = 49.0
    use_hq_teacher: bool = True
    miss_tolerance: int = 30
    history_length: int = 29
    assignment_protocol: str = 'object-max'
    id_use_focal: bool = False
    cfm_weight: float = .25
    deg_calib_weight: float = .2
    grad_clip_norm: float = 1.
    cosine_weight: float = .2
    motion_weight: float = 1.
    counterfactual_weight: float = 1.
    id_weight: float = 1.
    use_bg_contrast: bool = False
    bg_ema_gamma: float = 0.10
    protect_bbox_embed: bool = False

    def __post_init__(self):
        import math
        if not 0.0 < self.bg_ema_gamma <= 1.0:
            raise ValueError('bg_ema_gamma must be in (0, 1]')
        if not 0.0 <= self.confirm_obs_thresh <= 1.0:
            raise ValueError('confirm_obs_thresh must be between 0 and 1')
        if not self.tentative_max_jump > 0:
            raise ValueError('tentative_max_jump must be positive')
        if not self.confirmed_max_d2 >= self.mahalanobis_gate:
            raise ValueError('confirmed_max_d2 must be at least mahalanobis_gate')
        if self.assignment_protocol not in ('object-max', 'hungarian', 'id-max'):
            raise ValueError('Unsupported assignment_protocol')
        if self.miss_tolerance < 3:
            raise ValueError('miss_tolerance must be at least 3')
        if not math.isfinite(self.grad_clip_norm) or self.grad_clip_norm <= 0:
            raise ValueError('grad_clip_norm must be finite and positive')
        if any(not math.isfinite(v) or v < 0 for v in (self.cfm_weight, self.deg_calib_weight)):
            raise ValueError('Loss weights must be finite and nonnegative')
        for key, choices in [('clfr_mode', ('flow', 'l2_distill', 'off')),
                             ('tpsft_mode', ('ssm_gated', 'const_gate', 'off')),
                             ('pcdev_mode', ('counterfactual', 'concat_score', 'off'))]:
            if getattr(self, key) not in choices:
                raise ValueError(f'{key} must be one of {choices}')
        if self.clfr_steps < 1 or self.clfr_max_horizon < 1 or self.clfr_soft_clip <= 0:
            raise ValueError('Invalid flow integration settings')
        if not 0 <= self.counterfactual_ghost_prob <= 1 or not 0 <= self.candidate_score_floor < .3:
            raise ValueError('Invalid ghost probability or candidate floor')
        if min(self.history_length, self.miss_tolerance, self.candidate_topk) < 1:
            raise ValueError('History, tolerance and top-k must be positive')

    @classmethod
    def from_yaml(cls, path, **overrides):
        values = yaml.safe_load(Path(path).read_text()) or {}
        return cls(**{**values, **overrides})

    def override(self, **kwargs):
        return replace(self, **kwargs)

    def to_dict(self):
        return asdict(self)


DET_THRESH, NEWBORN_THRESH, ID_THRESH = .3, .6, .2
