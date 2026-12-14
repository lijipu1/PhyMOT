"""Physics-guided online roadside degradation synthesizer for real Sunny/Cloudy frames.

Given a clean real daytime clip I_HQ in [0, 1] of shape (T, 3, H, W), constructs a
clip-consistent mild-to-moderate degraded clip I_LQ in [0, 1] using:
  - Perspective relative depth field d(x, y) proportional to (1 - y)^(-gamma)
  - Mode 0 (Fog/Haze): Beer-Lambert scattering in linear radiance space
  - Mode 1 (Rain & Wet-Road Glare): contrast loss + slanted rain streaks + lower-road specular reflection
  - Mode 2 (Night & Headlight Glare): linear exposure drop + shot/read noise + local glare bloom
  - Optional Eq. (24) clip-consistent residual intensity extrapolation
With probability `clean_prob`, returns an identity clean pair (I_HQ, I_HQ) so the
Beer-Lambert probe anchors alpha_t -> 0 on real daytime frames.
"""
import math
import torch
import torch.nn.functional as F

from udm import directional_blur, linear_to_srgb, srgb_to_linear


def _perspective_depth(h, w, gamma, device, dtype):
    """Normalized roadside perspective depth in [0.15, 1.0]: top (horizon) is deeper than bottom."""
    y = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype)  # 0=top (far), 1=bottom (near)
    # Use smooth (1 - 0.85 * y)^(-gamma) normalized to [0.15, 1.0]
    raw = (0.15 + 0.85 * y).pow(-gamma)
    depth = (raw - raw.min()) / (raw.max() - raw.min()).clamp_min(1e-6)
    depth = 0.15 + 0.85 * depth
    return depth.view(1, 1, h, 1).expand(1, 1, h, w)


def _rand_uniform(low, high, generator, device=None):
    u = torch.rand((), generator=generator).item()
    return low + u * (high - low)


def _synth_fog(hq_lin, generator):
    t, _, h, w = hq_lin.shape
    device, dtype = hq_lin.device, hq_lin.dtype
    gamma = _rand_uniform(0.7, 1.4, generator)
    depth = _perspective_depth(h, w, gamma, device, dtype)
    beta = _rand_uniform(0.6, 1.8, generator)
    trans = torch.exp(-beta * depth).clamp(0.18, 0.96)
    air_val = _rand_uniform(0.45, 0.82, generator)
    tint = torch.tensor([
        air_val * _rand_uniform(0.95, 1.03, generator),
        air_val * _rand_uniform(0.97, 1.02, generator),
        air_val * _rand_uniform(0.98, 1.05, generator),
    ], device=device, dtype=dtype).view(1, 3, 1, 1)
    out = hq_lin * trans + tint * (1.0 - trans)
    # Mild forward-scatter veil
    if torch.rand((), generator=generator).item() < 0.5:
        blur_len = torch.full((t,), _rand_uniform(2.0, 4.5, generator), device=device, dtype=dtype)
        angle = torch.full((t,), _rand_uniform(0.0, math.pi, generator), device=device, dtype=dtype)
        out = 0.65 * out + 0.35 * directional_blur(out, blur_len, angle)
    return out.clamp(0.0, 1.0)


def _synth_rain(hq_lin, generator):
    t, _, h, w = hq_lin.shape
    device, dtype = hq_lin.device, hq_lin.dtype
    # Overcast exposure & local contrast compression
    darken = _rand_uniform(0.42, 0.78, generator)
    depth = _perspective_depth(h, w, _rand_uniform(0.6, 1.1, generator), device, dtype)
    mist = torch.exp(-_rand_uniform(0.25, 0.85, generator) * depth).clamp(0.35, 0.96)
    ambient = _rand_uniform(0.25, 0.50, generator)
    out = (hq_lin * darken) * mist + ambient * (1.0 - mist)

    # Slanted rain streaks (fresh per frame, consistent angle/density across clip)
    angle = _rand_uniform(1.25, 1.89, generator)  # near-vertical slanted streaks
    streak_len = _rand_uniform(5.0, 9.0, generator)
    density = _rand_uniform(0.008, 0.025, generator)
    strength = _rand_uniform(0.18, 0.42, generator)
    # Sample at half-res then upsample for natural camera-integrated streak thickness
    sh, sw = max(8, h // 2), max(8, w // 2)
    noise = torch.rand((t, 1, sh, sw), generator=generator, device='cpu').to(device=device, dtype=dtype)
    drops = (noise > (1.0 - density)).to(dtype) * _rand_uniform(0.6, 1.0, generator)
    drops = directional_blur(drops, torch.full((t,), streak_len, device=device, dtype=dtype),
                             torch.full((t,), angle, device=device, dtype=dtype))
    drops = F.interpolate(drops, size=(h, w), mode='bilinear', align_corners=False)
    out = out + strength * drops

    # Wet-asphalt specular vertical reflection smear in lower road plane
    y_road = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype).view(1, 1, h, 1)
    road_weight = ((y_road - 0.35) / 0.65).clamp(0.0, 1.0).pow(1.5)
    # Vertically blur bright highlights to mimic wet-road specular streaks
    bright = (out - 0.25).clamp_min(0.0)
    vert_smear = F.avg_pool2d(bright, kernel_size=(15, 3), stride=1, padding=(7, 1))
    glare_gain = _rand_uniform(0.25, 0.65, generator)
    out = out + glare_gain * road_weight * vert_smear
    return out.clamp(0.0, 1.0)


def _synth_night(hq_lin, generator):
    t, _, h, w = hq_lin.shape
    device, dtype = hq_lin.device, hq_lin.dtype
    # Strong linear-radiance exposure drop (matching real night surveillance cameras)
    exp_scale = math.exp(_rand_uniform(math.log(0.035), math.log(0.20), generator))
    # Slight blue/sodium-vapor color cast variation
    cast = torch.tensor([
        _rand_uniform(0.92, 1.15, generator),
        _rand_uniform(0.92, 1.05, generator),
        _rand_uniform(0.82, 1.12, generator),
    ], device=device, dtype=dtype).view(1, 3, 1, 1)
    out = hq_lin * exp_scale * cast

    # Synthetic headlight/streetlight bloom from bright image peaks + random road-zone bloom
    lum = (hq_lin * hq_lin.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    peak_thr = _rand_uniform(0.42, 0.72, generator)
    peaks = (lum - peak_thr).clamp_min(0.0)
    # Multi-scale Gaussian-like halo via cascaded box filters
    halo = F.avg_pool2d(peaks, 15, stride=1, padding=7)
    halo = F.avg_pool2d(halo, 15, stride=1, padding=7)
    bloom_gain = _rand_uniform(0.35, 1.10, generator)
    halo_tint = torch.tensor([1.0, _rand_uniform(0.88, 0.98, generator), _rand_uniform(0.65, 0.90, generator)],
                             device=device, dtype=dtype).view(1, 3, 1, 1)
    out = out + bloom_gain * halo * halo_tint

    # Poisson shot noise + Gaussian sensor read noise in linear radiance
    shot_k = _rand_uniform(0.004, 0.025, generator)
    read_sigma = _rand_uniform(0.002, 0.012, generator)
    eps_shot = torch.randn((t, 1, h, w), generator=generator, device='cpu').to(device=device, dtype=dtype)
    eps_read = torch.randn((t, 3, h, w), generator=generator, device='cpu').to(device=device, dtype=dtype)
    sig_lum = out.mean(1, keepdim=True).clamp_min(1e-5)
    out = out + (shot_k * sig_lum).sqrt() * eps_shot + read_sigma * eps_read
    return out.clamp(0.0, 1.0)


def synthesize_roadside_degradation(hq_srgb, generator, *, clean_prob=0.40,
                                    extrap_prob=0.45, kappa_range=(0.20, 0.80)):
    """Apply clip-consistent physics-guided degradation to a clean real clip.

    Args:
        hq_srgb: Tensor (T, 3, H, W) in [0, 1] sRGB.
        generator: CPU torch.Generator for deterministic reproducibility across models.
        clean_prob: Probability of keeping an exact identity clean clip (I_LQ = I_HQ).
        extrap_prob: Probability of Eq. (24) residual extrapolation on degraded clips.
        kappa_range: Uniform range for extrapolation factor kappa.

    Returns:
        lq_srgb: Tensor (T, 3, H, W) in [0, 1] sRGB.
        meta: dict(mode, is_clean_identity, extrapolation_k)
    """
    if torch.rand((), generator=generator).item() < clean_prob:
        return hq_srgb.clone(), dict(mode='clean', is_clean_identity=True, extrapolation_k=0.0)

    hq_lin = srgb_to_linear(hq_srgb.clamp(0.0, 1.0))
    # Weighted towards Night (0.40) and Rain (0.35) + Fog (0.25) to match real roadside stress
    u = torch.rand((), generator=generator).item()
    if u < 0.25:
        mode = 'fog'
        lq_lin = _synth_fog(hq_lin, generator)
    elif u < 0.60:
        mode = 'rain'
        lq_lin = _synth_rain(hq_lin, generator)
    else:
        mode = 'night'
        lq_lin = _synth_night(hq_lin, generator)

    # 8-bit linear quantization + sRGB conversion (matching camera ISP)
    lq_lin = torch.round(lq_lin.clamp(0.0, 1.0) * 255.0) / 255.0
    lq_srgb = torch.round(linear_to_srgb(lq_lin).clamp(0.0, 1.0) * 255.0) / 255.0

    # Paper Eq. (24): clip-consistent residual intensity extrapolation
    extrap_k = 0.0
    if torch.rand((), generator=generator).item() < extrap_prob:
        extrap_k = _rand_uniform(kappa_range[0], kappa_range[1], generator)
        lq_srgb = (hq_srgb + (1.0 + extrap_k) * (lq_srgb - hq_srgb)).clamp(0.0, 1.0)

    return lq_srgb, dict(mode=mode, is_clean_identity=False, extrapolation_k=float(extrap_k))
