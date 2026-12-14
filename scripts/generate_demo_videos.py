#!/usr/bin/env python3
"""Synthesize publication-grade 1080p English multi-model trajectory tracking videos
for project website hosting (H.264 yuv420p + faststart).

Produces 6 adverse-weather showcase videos in `paper_trc/demo_videos/`:
  1. 01_CARLA_Dense_Fog_S90.mp4          (Dense Advection Fog, Severity 90)
  2. 02_CARLA_Heavy_Rain_S90.mp4         (Heavy Rainstorm & Wet-Road Glare, Severity 90)
  3. 03_CARLA_Night_Glare_S90.mp4        (Low-Light Nighttime Glare, Severity 90)
  4. 04_CARLA_Blizzard_Snow_S90.mp4      (Heavy Blizzard Snow, Severity 90)
  5. 05_RealWorld_UADETRAC_Night_Glare.mp4  (Real-World UA-DETRAC Night MVI_40763, 25 FPS)
  6. 06_RealWorld_UADETRAC_Rainy_Glare.mp4  (Real-World UA-DETRAC Rainy MVI_40901, 25 FPS)
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import paper_trc.scripts.generate_trc_result_figures as carla_fig
from paper_trc.scripts.generate_ua_detrac_figure import per_frame_errors_and_matches
from udmot.flowtraj_mot.ua_detrac.dataset import find_detrac_dirs, parse_detrac_xml

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / 'paper_trc/demo_videos'
PREVIEW_DIR = Path('/home/abc/.gemini/antigravity/brain/7683ea8b-dbdb-416f-b23c-d92d75229a46/scratch/video_previews')
FFMPEG_BIN = '/home/abc/Mjm/miniconda3/envs/navsim/bin/ffmpeg'

FONT_BOLD = '/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf'
FONT_REG = '/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf'
FONT_MONO = '/usr/share/fonts/truetype/liberation2/LiberationMono-Bold.ttf'

W_OUT, H_OUT = 1920, 1080

# Colors (RGB)
BG_CANVAS = (248, 250, 252)
BG_CARD = (255, 255, 255)
INK_DARK = (15, 23, 42)
INK_MUTED = (71, 85, 105)
BORDER_LIGHT = (203, 213, 225)
TEAL = (11, 122, 117)
TEAL_LIGHT = (230, 247, 245)
RED_FN = (220, 38, 38)
AMBER_FP = (217, 119, 6)
PURPLE_IDSW = (147, 51, 234)
GREEN_OK = (16, 185, 129)

TRACK_PALETTE_RGB = [
    (0, 210, 240), (245, 180, 0), (34, 211, 102), (255, 107, 61), (217, 70, 239),
    (56, 189, 248), (251, 146, 60), (52, 211, 153), (244, 63, 94), (139, 92, 246),
    (20, 184, 166), (234, 179, 8), (59, 130, 246), (236, 72, 153), (132, 204, 22),
]

MODEL_COLORS = {
    'UniRestore + MOTIP': (214, 90, 90),
    'D-DETR + OC-SORT': (53, 92, 140),
    'MOTIP': (222, 158, 54),
    'PhyMOT (Ours)': (11, 122, 117),
}


def load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


F_TITLE = load_font(FONT_BOLD, 25)
F_SUB = load_font(FONT_REG, 16)
F_LEGEND = load_font(FONT_BOLD, 15)
F_CARD_HDR = load_font(FONT_BOLD, 19)
F_CARD_SUB = load_font(FONT_MONO, 15)
F_BADGE = load_font(FONT_BOLD, 15)
F_TID = load_font(FONT_BOLD, 13)
F_CHART_TTL = load_font(FONT_BOLD, 17)
F_CHART_AX = load_font(FONT_REG, 13)
F_MONO_SM = load_font(FONT_MONO, 14)
F_MONO_LG = load_font(FONT_MONO, 20)


def open_ffmpeg_writer(out_path: Path, fps: float, w: int = W_OUT, h: int = H_OUT):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        FFMPEG_BIN, '-y',
        '-f', 'rawvideo',
        '-vcodec', 'rawvideo',
        '-pix_fmt', 'rgb24',
        '-s', f'{w}x{h}',
        '-r', f'{fps:.3f}',
        '-i', '-',
        '-an',
        '-c:v', 'libx264',
        '-preset', 'medium',
        '-crf', '18',
        '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart',
        str(out_path),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def draw_dashed_rect(draw: ImageDraw.ImageDraw, x0: int, y0: int, x1: int, y1: int,
                     color: tuple[int, int, int], width: int = 2, dash: int = 8, gap: int = 5):
    def _line(ax, ay, bx, by):
        dist = max(1.0, float(np.hypot(bx - ax, by - ay)))
        step = dash + gap
        n = int(dist // step) + 1
        for i in range(n):
            t0 = min(1.0, (i * step) / dist)
            t1 = min(1.0, (i * step + dash) / dist)
            if t1 > t0:
                draw.line(
                    [(ax + (bx - ax) * t0, ay + (by - ay) * t0),
                     (ax + (bx - ax) * t1, ay + (by - ay) * t1)],
                    fill=color, width=width,
                )
    _line(x0, y0, x1, y0)
    _line(x1, y0, x1, y1)
    _line(x1, y1, x0, y1)
    _line(x0, y1, x0, y0)


def apply_display_gamma(rgb: np.ndarray, gamma: float) -> np.ndarray:
    if gamma >= 0.99:
        return rgb
    arr = rgb.astype(np.float32) / 255.0
    p99 = float(np.percentile(arr, 99.5))
    if 0.02 < p99 < 0.45:
        arr = np.clip(arr / max(p99 * 1.15, 0.15), 0.0, 1.0)
    return np.clip((arr ** gamma) * 255.0, 0.0, 255.0).astype(np.uint8)


def draw_pill(draw: ImageDraw.ImageDraw, x: int, y: int, text: str, font,
              bg: tuple[int, int, int], fg: tuple[int, int, int],
              border: tuple[int, int, int] | None = None, pad_x: int = 8, pad_y: int = 3,
              anchor_right: bool = False):
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    rw, rh = tw + 2 * pad_x, th + 2 * pad_y
    x0 = x - rw if anchor_right else x
    y0 = y
    draw.rounded_rectangle([x0, y0, x0 + rw, y0 + rh], radius=5, fill=bg,
                           outline=border, width=1 if border else 0)
    draw.text((x0 + pad_x - bb[0], y0 + pad_y - bb[1]), text, font=font, fill=fg)
    return rw, rh


def draw_top_header(draw: ImageDraw.ImageDraw, title: str, subtitle: str, frame_str: str):
    # Clean crisp white banner with bottom hairline
    draw.rectangle([0, 0, W_OUT, 68], fill=BG_CARD)
    draw.line([(0, 68), (W_OUT, 68)], fill=BORDER_LIGHT, width=2)
    # Accent teal bar on left
    draw.rectangle([0, 0, 8, 68], fill=TEAL)

    draw.text((26, 11), title, font=F_TITLE, fill=INK_DARK)
    draw.text((26, 42), subtitle, font=F_SUB, fill=INK_MUTED)

    # Compact error legend cleanly left of frame badge
    lx = 980
    ly = 24
    items = [
        ('Tracked', (0, 175, 200), 'solid'),
        ('Missed (FN)', RED_FN, 'dash'),
        ('False Alarm (FP)', AMBER_FP, 'dot'),
        ('ID Switch (IDSW)', PURPLE_IDSW, 'solid'),
    ]
    for label, col, style in items:
        if style == 'dash':
            draw_dashed_rect(draw, lx, ly + 2, lx + 18, ly + 16, col, width=2, dash=4, gap=3)
        elif style == 'dot':
            draw_dashed_rect(draw, lx, ly + 2, lx + 18, ly + 16, col, width=2, dash=2, gap=3)
        else:
            draw.rectangle([lx, ly + 2, lx + 18, ly + 16], outline=col, width=2)
        draw.text((lx + 24, ly), label, font=F_LEGEND, fill=INK_DARK)
        bb = draw.textbbox((0, 0), label, font=F_LEGEND)
        lx += (bb[2] - bb[0]) + 40

    # Frame counter pill on far right
    draw_pill(draw, W_OUT - 22, 18, frame_str, F_MONO_SM,
              bg=(241, 245, 249), fg=INK_DARK, border=BORDER_LIGHT, pad_x=12, pad_y=6, anchor_right=True)


def render_carla_tile(base_rgb_resized: np.ndarray, orig_w: int, orig_h: int,
                      tile_w: int, tile_h: int, tracks, frame: int, events: list[dict],
                      is_ours: bool) -> Image.Image:
    sx = tile_w / float(orig_w)
    sy = tile_h / float(orig_h)
    im = Image.fromarray(base_rgb_resized.copy(), mode='RGB')
    draw = ImageDraw.Draw(im)

    def _clip(x0, y0, x1, y1):
        cx0 = max(1, min(tile_w - 2, int(round(x0 * sx))))
        cy0 = max(1, min(tile_h - 2, int(round(y0 * sy))))
        cx1 = max(cx0 + 2, min(tile_w - 1, int(round(x1 * sx))))
        cy1 = max(cy0 + 2, min(tile_h - 1, int(round(y1 * sy))))
        return cx0, cy0, cx1, cy1

    # 1. Trajectory ribbons (20-frame history) + tracked boxes
    for row in tracks[frame]:
        x0, y0, x1, y1 = _clip(*row['bbox'])
        tid = int(row['track_id'])
        col = TRACK_PALETTE_RGB[tid % len(TRACK_PALETTE_RGB)]

        pts = []
        for f in range(max(0, frame - 20), frame + 1):
            m = [r for r in tracks[f] if r['track_id'] == tid and r['label'] == row['label']]
            if m:
                a, b, c, d = _clip(*m[0]['bbox'])
                pts.append(((a + c) // 2, (b + d) // 2))
            else:
                pts.append(None)
        for k in range(len(pts) - 1):
            if pts[k] is not None and pts[k + 1] is not None:
                dx = pts[k + 1][0] - pts[k][0]
                dy = pts[k + 1][1] - pts[k][1]
                if dx * dx + dy * dy <= 70 * 70:
                    w_line = 2 if k < len(pts) // 2 else 3
                    draw.line([pts[k], pts[k + 1]], fill=col, width=w_line)

        draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
        if (x1 - x0) * (y1 - y0) > 0.0012 * tile_w * tile_h:
            lbl = f'#{tid}'
            bb = draw.textbbox((0, 0), lbl, font=F_TID)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            tx = max(2, min(tile_w - tw - 8, x0))
            ty = max(2, y0 - th - 5)
            draw.rectangle([tx, ty, tx + tw + 6, ty + th + 3], fill=col)
            draw.text((tx + 3 - bb[0], ty + 1 - bb[1]), lbl, font=F_TID, fill=(10, 10, 10))

    # 2. Error overlays (FN / FP / IDSW)
    n_fn = sum(1 for e in events if e['kind'] == 'FN')
    n_fp = sum(1 for e in events if e['kind'] == 'FP')
    n_id = sum(1 for e in events if e['kind'] == 'IDSW')
    for kind, col, style in [('FN', RED_FN, 'dash'), ('FP', AMBER_FP, 'dot'), ('IDSW', PURPLE_IDSW, 'solid')]:
        sub = [e for e in events if e['kind'] == kind]
        sub.sort(key=lambda e: -((e['bbox'][2] - e['bbox'][0]) * (e['bbox'][3] - e['bbox'][1])))
        for rank_i, ev in enumerate(sub[:6]):
            x0, y0, x1, y1 = _clip(*ev['bbox'])
            if style == 'dash':
                draw_dashed_rect(draw, x0, y0, x1, y1, col, width=2, dash=7, gap=4)
            elif style == 'dot':
                draw_dashed_rect(draw, x0, y0, x1, y1, col, width=2, dash=3, gap=3)
            else:
                draw.rectangle([x0, y0, x1, y1], outline=col, width=3)
            if rank_i < 3:
                bb = draw.textbbox((0, 0), kind, font=F_TID)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                tx = max(2, min(tile_w - tw - 8, x1 - tw - 6))
                ty = min(tile_h - th - 5, y1 + 2) if (y1 + th + 6 < tile_h) else max(2, y0 - th - 5)
                draw.rectangle([tx, ty, tx + tw + 6, ty + th + 3], fill=col)
                draw.text((tx + 3 - bb[0], ty + 1 - bb[1]), kind, font=F_TID, fill=(255, 255, 255))

    # 3. Top-right per-frame error pill
    tot = n_fn + n_fp + n_id
    if tot == 0:
        draw_pill(draw, tile_w - 10, 10, '0 Errors', F_BADGE,
                  bg=(204, 251, 241), fg=TEAL, border=TEAL, pad_x=9, pad_y=4, anchor_right=True)
    else:
        parts = []
        if n_fn:
            parts.append(f'FN={n_fn}')
        if n_fp:
            parts.append(f'FP={n_fp}')
        if n_id:
            parts.append(f'IDSW={n_id}')
        draw_pill(draw, tile_w - 10, 10, ' · '.join(parts), F_BADGE,
                  bg=(254, 242, 242), fg=(185, 28, 28), border=(220, 38, 38),
                  pad_x=9, pad_y=4, anchor_right=True)
    return im


def draw_live_curve_card(draw: ImageDraw.ImageDraw, x0: int, y0: int, w: int, h: int,
                         title: str, series: list[tuple[str, np.ndarray, tuple[int, int, int], bool]],
                         cur_idx: int, total_len: int, y_max: float, x_label: str = 'Frame',
                         y_fmt: str = 'int', ref_line: tuple[float, str] | None = None,
                         fill_between_pair: tuple[int, int] | None = None):
    draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=8, fill=BG_CARD, outline=BORDER_LIGHT, width=1)
    draw.text((x0 + 14, y0 + 10), title, font=F_CHART_TTL, fill=INK_DARK)

    # Plot area inside card
    px0, py0 = x0 + 54, y0 + 44
    px1, py1 = x0 + w - 18, y0 + h - 42
    pw, ph = max(10, px1 - px0), max(10, py1 - py0)

    # Horizontal gridlines (4 levels)
    for k in range(5):
        frac = k / 4.0
        gy = int(round(py1 - frac * ph))
        val = frac * y_max
        draw.line([(px0, gy), (px1, gy)], fill=(226, 232, 240) if k > 0 else INK_MUTED, width=1)
        lbl = f'{int(round(val)):,}' if y_fmt == 'int' else f'{val:.2f}'
        bb = draw.textbbox((0, 0), lbl, font=F_CHART_AX)
        draw.text((px0 - 8 - (bb[2] - bb[0]), gy - (bb[3] - bb[1]) // 2 - 2), lbl, font=F_CHART_AX, fill=INK_MUTED)
    draw.line([(px0, py0), (px0, py1)], fill=INK_MUTED, width=1)

    # X ticks
    for frac in (0.0, 0.5, 1.0):
        gx = int(round(px0 + frac * pw))
        draw.line([(gx, py1), (gx, py1 + 4)], fill=INK_MUTED, width=1)
        lbl = f'{int(round(frac * (total_len - 1))) + 1}'
        bb = draw.textbbox((0, 0), lbl, font=F_CHART_AX)
        draw.text((gx - (bb[2] - bb[0]) // 2, py1 + 5), lbl, font=F_CHART_AX, fill=INK_MUTED)
    bb_xl = draw.textbbox((0, 0), x_label, font=F_CHART_AX)
    draw.text((px0 + (pw - (bb_xl[2] - bb_xl[0])) // 2, py1 + 22), x_label, font=F_CHART_AX, fill=INK_MUTED)

    def _pt(i: int, v: float):
        xx = px0 + (i / max(1, total_len - 1)) * pw
        yy = py1 - min(1.0, max(0.0, v / max(1e-6, y_max))) * ph
        return (int(round(xx)), int(round(yy)))

    if ref_line is not None:
        rv, rlbl = ref_line
        ry = _pt(0, rv)[1]
        for sx in range(px0, px1, 10):
            draw.line([(sx, ry), (min(px1, sx + 5), ry)], fill=(148, 163, 184), width=1)
        draw.text((px1 - 68, ry - 16), rlbl, font=F_CHART_AX, fill=INK_MUTED)

    # Optional translucent fill between two curves (rendered via alpha polygon if desired; skip alpha, use crisp lines)
    if fill_between_pair is not None and cur_idx >= 1:
        ia, ib = fill_between_pair
        va = series[ia][1][:cur_idx + 1]
        vb = series[ib][1][:cur_idx + 1]
        step = max(1, len(va) // 160)
        poly = [_pt(i, float(va[i])) for i in range(0, len(va), step)]
        poly += [_pt(i, float(vb[i])) for i in range(len(vb) - 1, -1, -step)]
        if len(poly) >= 3:
            draw.polygon(poly, fill=(230, 247, 245))

    # Draw series up to cur_idx
    for name, vals, col, is_ours in series:
        n_pts = min(cur_idx + 1, len(vals))
        if n_pts >= 2:
            step = max(1, n_pts // 220)
            pts = [_pt(i, float(vals[i])) for i in range(0, n_pts, step)]
            if pts[-1] != _pt(n_pts - 1, float(vals[n_pts - 1])):
                pts.append(_pt(n_pts - 1, float(vals[n_pts - 1])))
            draw.line(pts, fill=col, width=4 if is_ours else 2)
        if n_pts >= 1:
            cx, cy = _pt(n_pts - 1, float(vals[n_pts - 1]))
            r = 5 if is_ours else 3
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col, outline=(255, 255, 255), width=1)


def synthesize_carla_video(weather_label: str, filename: str, seq_key: tuple[str, str],
                           gamma: float, suite: dict, inv: dict):
    item = inv[seq_key]
    rows_by_m = {m[0]: {(r['source'], r['sequence']): r for r in suite[m[0]]['sevx_unseen']['sequences']}
                 for m in carla_fig.METHODS}

    # 4 representative SOTA paradigms in fixed 2x2 order
    chosen_models = [
        (4, 'UniRestore + MOTIP', 'Two-Stage Diffusion Restorer'),
        (2, 'D-DETR + OC-SORT', 'Decoupled Transformer MOT'),
        (6, 'MOTIP', 'End-to-End Transformer Baseline'),
        (7, 'PhyMOT (Ours)', 'Physics-Guided Closed-Loop MOT'),
    ]
    perf = {}
    seq_hota = {}
    for idx, disp, _ in chosen_models:
        m_name = carla_fig.METHODS[idx][0]
        p = carla_fig.load_preds(suite[m_name]['sevx_unseen'], seq_key)
        perf[idx] = carla_fig.analyze_sequence(item['gt'], item['ignored'], p, rows_by_m[m_name][seq_key])
        seq_hota[idx] = float(rows_by_m[m_name][seq_key]['HOTA'])

    n_frames = len(item['images'])
    max_err = max(int(perf[idx]['cumulative'][-1]) for idx, _, _ in chosen_models)
    y_max = max(20.0, float(max_err) * 1.18)

    # Exact 16:9 tile geometry on 1920x1080:
    # Left 2x2 grid: tile_w = 768, tile_h = 432 (exact 16:9!)
    # Header bar per tile = 36 px -> card_h = 468 px.
    # 2 rows: 2*468 + 16 gap = 952 px. Top banner = 68 px + 22 top/bottom pad -> fits 1080 cleanly!
    # Left width: 20 + 768 + 16 + 768 = 1572 px. Right sidebar: x = 1592..1900 (w = 308 px)!
    TILE_W, TILE_H = 768, 432
    HDR_H = 36
    CARD_H = HDR_H + TILE_H
    GAP = 16
    X0, Y0 = 20, 86
    SIDE_X = X0 + 2 * TILE_W + GAP + 20  # 1592
    SIDE_W = W_OUT - SIDE_X - 20         # 308

    tile_positions = [
        (X0, Y0),
        (X0 + TILE_W + GAP, Y0),
        (X0, Y0 + CARD_H + GAP),
        (X0 + TILE_W + GAP, Y0 + CARD_H + GAP),
    ]

    out_path = OUT_DIR / filename
    proc = open_ffmpeg_writer(out_path, fps=10.0)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    preview_fid = min(n_frames - 1, 65)

    # Pre-check source image dims
    im0 = Image.open(item['images'][0]).convert('RGB')
    orig_w, orig_h = im0.size

    series = [
        (disp, perf[idx]['cumulative'].astype(np.float64), MODEL_COLORS[disp], idx == 7)
        for idx, disp, _ in chosen_models
    ]

    for fid in range(n_frames):
        raw_rgb = np.asarray(Image.open(item['images'][fid]).convert('RGB'))
        disp_rgb = apply_display_gamma(raw_rgb, gamma)
        base_resized = cv2.resize(disp_rgb, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)

        canvas = Image.new('RGB', (W_OUT, H_OUT), BG_CANVAS)
        draw = ImageDraw.Draw(canvas)

        sub = f'CARLA Unseen Extreme Weather (Severity 90)  |  Sequence: {seq_key[1]}'
        if gamma < 0.99:
            sub += f'  |  Display γ={gamma:.2f}'
        draw_top_header(draw, f'PhyMOT — {weather_label}', sub, f'Frame {fid + 1:03d} / {n_frames:03d}  (10 FPS)')

        for (idx, disp, role), (tx, ty) in zip(chosen_models, tile_positions):
            is_ours = (idx == 7)
            hdr_bg = TEAL if is_ours else (30, 41, 59)
            border_c = TEAL if is_ours else BORDER_LIGHT
            # Card outer border
            draw.rounded_rectangle([tx - 2, ty - 2, tx + TILE_W + 2, ty + CARD_H + 2],
                                   radius=6, fill=BG_CARD, outline=border_c, width=3 if is_ours else 1)
            # Tile header bar
            draw.rectangle([tx, ty, tx + TILE_W, ty + HDR_H], fill=hdr_bg)
            draw.text((tx + 12, ty + 7), disp, font=F_CARD_HDR, fill=(255, 255, 255))
            cum_now = int(perf[idx]['cumulative'][fid])
            stat_txt = f'{role}   |   Cum. Err: {cum_now}'
            bb = draw.textbbox((0, 0), stat_txt, font=F_CARD_SUB)
            draw.text((tx + TILE_W - 12 - (bb[2] - bb[0]), ty + 9), stat_txt,
                      font=F_CARD_SUB, fill=(226, 252, 248) if is_ours else (203, 213, 225))

            tile_im = render_carla_tile(
                base_resized, orig_w, orig_h, TILE_W, TILE_H,
                perf[idx]['predictions'], fid, perf[idx]['events'][fid], is_ours=is_ours
            )
            canvas.paste(tile_im, (tx, ty + HDR_H))

        # Right sidebar: Top = Live Animated Cumulative Error Curve, Bottom = Live Scoreboard
        chart_h = 440
        draw_live_curve_card(
            draw, SIDE_X, Y0, SIDE_W, chart_h,
            'Live Cumulative Error (↓)', series, fid, n_frames, y_max,
            x_label='Frame (10 FPS)', y_fmt='int', fill_between_pair=(2, 3)
        )

        # Scoreboard card below chart
        sb_y = Y0 + chart_h + GAP
        sb_h = (2 * CARD_H + GAP) - chart_h - GAP
        draw.rounded_rectangle([SIDE_X, sb_y, SIDE_X + SIDE_W, sb_y + sb_h],
                               radius=8, fill=BG_CARD, outline=BORDER_LIGHT, width=1)
        draw.text((SIDE_X + 14, sb_y + 12), 'Running Error Tally', font=F_CHART_TTL, fill=INK_DARK)
        draw.text((SIDE_X + 14, sb_y + 34), 'FN + FP + IDSW up to current frame', font=F_CHART_AX, fill=INK_MUTED)

        row_y = sb_y + 62
        row_h = 100
        for idx, disp, _ in chosen_models:
            is_ours = (idx == 7)
            col = MODEL_COLORS[disp]
            fn_c = int(perf[idx]['counts'][:fid + 1, 0].sum())
            fp_c = int(perf[idx]['counts'][:fid + 1, 1].sum())
            id_c = int(perf[idx]['counts'][:fid + 1, 2].sum())
            tot_c = fn_c + fp_c + id_c

            card_bg = TEAL_LIGHT if is_ours else (248, 250, 252)
            card_bd = TEAL if is_ours else BORDER_LIGHT
            draw.rounded_rectangle([SIDE_X + 12, row_y, SIDE_X + SIDE_W - 12, row_y + row_h - 10],
                                   radius=6, fill=card_bg, outline=card_bd, width=2 if is_ours else 1)
            # Color indicator bar
            draw.rectangle([SIDE_X + 12, row_y + 4, SIDE_X + 18, row_y + row_h - 14], fill=col)
            draw.text((SIDE_X + 26, row_y + 8), disp, font=F_BADGE, fill=TEAL if is_ours else INK_DARK)
            err_s = f'{tot_c}'
            bb = draw.textbbox((0, 0), err_s, font=F_MONO_LG)
            draw.text((SIDE_X + SIDE_W - 22 - (bb[2] - bb[0]), row_y + 6), err_s,
                      font=F_MONO_LG, fill=TEAL if is_ours else INK_DARK)
            draw.text((SIDE_X + 26, row_y + 34), f'FN:{fn_c:<3d} FP:{fp_c:<3d} IDSW:{id_c:<2d}',
                      font=F_MONO_SM, fill=INK_MUTED)
            draw.text((SIDE_X + 26, row_y + 58), f'Full-Seq HOTA: {seq_hota[idx]:.2f}%',
                      font=F_CHART_AX, fill=TEAL if is_ours else INK_MUTED)
            row_y += row_h

        if fid == preview_fid:
            canvas.save(PREVIEW_DIR / f'{out_path.stem}_preview.png')
        proc.stdin.write(np.asarray(canvas).tobytes())

    proc.stdin.close()
    err_bytes = proc.stderr.read()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f'ffmpeg failed for {filename}: {err_bytes.decode("utf-8", "ignore")[-500:]}')
    print(f'Saved CARLA video -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)')


def render_ua_tile(base_rgb_resized: np.ndarray, orig_w: int, orig_h: int,
                   tile_w: int, tile_h: int, pred_filtered, finfo: dict, fid: int) -> Image.Image:
    sx = tile_w / float(orig_w)
    sy = tile_h / float(orig_h)
    im = Image.fromarray(base_rgb_resized.copy(), mode='RGB')
    draw = ImageDraw.Draw(im)

    def _clip(x0, y0, x1, y1):
        cx0 = max(1, min(tile_w - 2, int(round(x0 * sx))))
        cy0 = max(1, min(tile_h - 2, int(round(y0 * sy))))
        cx1 = max(cx0 + 2, min(tile_w - 1, int(round(x1 * sx))))
        cy1 = max(cy0 + 2, min(tile_h - 1, int(round(y1 * sy))))
        return cx0, cy0, cx1, cy1

    hist_start = max(0, fid - 20)
    track_hist = defaultdict(list)
    for t in range(hist_start, fid + 1):
        for p in pred_filtered[t]:
            a, b, c, d = _clip(*p['bbox_xyxy'])
            track_hist[p['track_id']].append(((a + c) // 2, d))

    for j, p in enumerate(finfo['preds']):
        x0, y0, x1, y1 = _clip(*p['bbox_xyxy'])
        tid = int(p['track_id'])
        col = TRACK_PALETTE_RGB[tid % len(TRACK_PALETTE_RGB)]
        if j in finfo['idsw_p']:
            draw.rectangle([x0, y0, x1, y1], outline=PURPLE_IDSW, width=3)
            lbl = f'#{tid}'
            bb = draw.textbbox((0, 0), lbl, font=F_TID)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            tx, ty = max(2, min(tile_w - tw - 8, x0)), max(2, y0 - th - 5)
            draw.rectangle([tx, ty, tx + tw + 6, ty + th + 3], fill=PURPLE_IDSW)
            draw.text((tx + 3 - bb[0], ty + 1 - bb[1]), lbl, font=F_TID, fill=(255, 255, 255))
        elif j in finfo['matched_p']:
            pts = track_hist.get(tid, [])
            for k in range(len(pts) - 1):
                dx = pts[k + 1][0] - pts[k][0]
                dy = pts[k + 1][1] - pts[k][1]
                if dx * dx + dy * dy <= 60 * 60:
                    draw.line([pts[k], pts[k + 1]], fill=col, width=2)
            draw.rectangle([x0, y0, x1, y1], outline=col, width=2)
            lbl = f'#{tid}'
            bb = draw.textbbox((0, 0), lbl, font=F_TID)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            tx, ty = max(2, min(tile_w - tw - 8, x0)), max(2, y0 - th - 5)
            draw.rectangle([tx, ty, tx + tw + 6, ty + th + 3], fill=col)
            draw.text((tx + 3 - bb[0], ty + 1 - bb[1]), lbl, font=F_TID, fill=(10, 10, 10))
        else:
            draw_dashed_rect(draw, x0, y0, x1, y1, AMBER_FP, width=2, dash=3, gap=3)
            bb = draw.textbbox((0, 0), 'FP', font=F_TID)
            tw, th = bb[2] - bb[0], bb[3] - bb[1]
            tx, ty = max(2, min(tile_w - tw - 8, x0)), max(2, y0 - th - 5)
            draw.rectangle([tx, ty, tx + tw + 6, ty + th + 3], fill=AMBER_FP)
            draw.text((tx + 3 - bb[0], ty + 1 - bb[1]), 'FP', font=F_TID, fill=(255, 255, 255))

    for box in finfo['fn_boxes']:
        x0, y0, x1, y1 = _clip(*box)
        draw_dashed_rect(draw, x0, y0, x1, y1, RED_FN, width=2, dash=7, gap=4)
        bb = draw.textbbox((0, 0), 'FN', font=F_TID)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        tx = max(2, min(tile_w - tw - 8, x0))
        ty = min(tile_h - th - 5, y1 + 2) if (y1 + th + 6 < tile_h) else max(2, y0 - th - 5)
        draw.rectangle([tx, ty, tx + tw + 6, ty + th + 3], fill=RED_FN)
        draw.text((tx + 3 - bb[0], ty + 1 - bb[1]), 'FN', font=F_TID, fill=(255, 255, 255))

    n_fn, n_fp, n_id = finfo['n_fn'], finfo['n_fp'], finfo['n_idsw']
    if n_fn + n_fp + n_id == 0:
        draw_pill(draw, tile_w - 10, 10, '0 Errors', F_BADGE,
                  bg=(204, 251, 241), fg=TEAL, border=TEAL, pad_x=9, pad_y=4, anchor_right=True)
    else:
        parts = []
        if n_fn:
            parts.append(f'FN={n_fn}')
        if n_fp:
            parts.append(f'FP={n_fp}')
        if n_id:
            parts.append(f'IDSW={n_id}')
        draw_pill(draw, tile_w - 10, 10, ' · '.join(parts), F_BADGE,
                  bg=(254, 242, 242), fg=(185, 28, 28), border=(220, 38, 38),
                  pad_x=9, pad_y=4, anchor_right=True)
    return im


def synthesize_ua_detrac_video(weather_title: str, filename: str, seq_name: str,
                               start_fid: int, clip_len: int):
    eval_path = ROOT / 'udmot/flowtraj_mot/artifacts/ua_detrac/eval_test40_1600'
    dirs = find_detrac_dirs(ROOT / 'udmot/data/ua_detrac')
    seq = parse_detrac_xml(dirs['test_xml'] / f'{seq_name}.xml', dirs['images_dir'] / seq_name)

    rows_oc = json.loads((eval_path / f'predictions/ocsort/{seq_name}.json').read_text())
    rows_mo = json.loads((eval_path / f'predictions/motip/{seq_name}.json').read_text())
    rows_ou = json.loads((eval_path / f'predictions/flowtraj/{seq_name}.json').read_text())
    diag_ou = json.loads((eval_path / f'diagnostics/flowtraj/{seq_name}.json').read_text())

    cum_oc, info_oc, pf_oc = per_frame_errors_and_matches(seq, rows_oc)
    cum_mo, info_mo, pf_mo = per_frame_errors_and_matches(seq, rows_mo)
    cum_ou, info_ou, pf_ou = per_frame_errors_and_matches(seq, rows_ou)
    alphas = np.asarray(diag_ou['alphas'], dtype=np.float64)

    end_fid = min(seq['num_frames'], start_fid + clip_len)
    fids = list(range(start_fid, end_fid))
    n_clip = len(fids)

    # Clip-relative cumulative errors for crisp live plotting over the 18s highlight
    base_oc = int(cum_oc[start_fid - 1]) if start_fid > 0 else 0
    base_mo = int(cum_mo[start_fid - 1]) if start_fid > 0 else 0
    base_ou = int(cum_ou[start_fid - 1]) if start_fid > 0 else 0
    c_oc = (cum_oc[start_fid:end_fid] - base_oc).astype(np.float64)
    c_mo = (cum_mo[start_fid:end_fid] - base_mo).astype(np.float64)
    c_ou = (cum_ou[start_fid:end_fid] - base_ou).astype(np.float64)
    a_clip = alphas[start_fid:end_fid]
    y_max_err = max(50.0, float(max(c_oc[-1], c_mo[-1], c_ou[-1])) * 1.18)

    # 2x2 Full-HD layout: 3 giant 16:9 tiles (816x459) + Bottom-Right Live Telemetry Dashboard (816x495)!
    TILE_W, TILE_H = 816, 459
    HDR_H = 34
    CARD_H = HDR_H + TILE_H  # 493
    GAP_X, GAP_Y = 36, 14
    X0 = (W_OUT - (2 * TILE_W + GAP_X)) // 2  # 126
    Y0 = 76

    models = [
        ('D-DETR + OC-SORT', 'Decoupled Transformer MOT', pf_oc, info_oc, c_oc, False, (X0, Y0)),
        ('MOTIP', 'End-to-End Transformer Baseline', pf_mo, info_mo, c_mo, False, (X0 + TILE_W + GAP_X, Y0)),
        ('PhyMOT (Ours)', 'Physics-Guided Closed-Loop MOT', pf_ou, info_ou, c_ou, True, (X0, Y0 + CARD_H + GAP_Y)),
    ]
    dash_x, dash_y = X0 + TILE_W + GAP_X, Y0 + CARD_H + GAP_Y

    series_err = [
        ('D-DETR + OC-SORT', c_oc, MODEL_COLORS['D-DETR + OC-SORT'], False),
        ('MOTIP', c_mo, MODEL_COLORS['MOTIP'], False),
        ('PhyMOT (Ours)', c_ou, MODEL_COLORS['PhyMOT (Ours)'], True),
    ]
    series_alpha = [
        ('Beer-Lambert Probe', a_clip, TEAL, True),
    ]

    orig_w, orig_h = seq['width'], seq['height']
    out_path = OUT_DIR / filename
    proc = open_ffmpeg_writer(out_path, fps=25.0)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    preview_i = min(n_clip - 1, int(0.77 * n_clip))

    for i, fid in enumerate(fids):
        raw_rgb = np.asarray(Image.open(seq['image_paths'][fid]).convert('RGB'))
        base_resized = cv2.resize(raw_rgb, (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)

        canvas = Image.new('RGB', (W_OUT, H_OUT), BG_CANVAS)
        draw = ImageDraw.Draw(canvas)

        draw_top_header(
            draw,
            f'PhyMOT — Real-World {weather_title} (UA-DETRAC)',
            f'Sequence: {seq_name}  |  100% Blind 25-FPS 720p Inference  |  Trained Strictly on Daytime Sunny + Cloudy Only',
            f'Frame #{fid + 1:04d} / {seq["num_frames"]:04d}  (25 FPS)'
        )

        for disp, role, pf, finfos, c_arr, is_ours, (tx, ty) in models:
            hdr_bg = TEAL if is_ours else (30, 41, 59)
            border_c = TEAL if is_ours else BORDER_LIGHT
            draw.rounded_rectangle([tx - 2, ty - 2, tx + TILE_W + 2, ty + CARD_H + 2],
                                   radius=6, fill=BG_CARD, outline=border_c, width=3 if is_ours else 1)
            draw.rectangle([tx, ty, tx + TILE_W, ty + HDR_H], fill=hdr_bg)
            draw.text((tx + 12, ty + 6), disp, font=F_CARD_HDR, fill=(255, 255, 255))
            stat_txt = f'{role}   |   Clip Err: {int(c_arr[i]):,}'
            bb = draw.textbbox((0, 0), stat_txt, font=F_CARD_SUB)
            draw.text((tx + TILE_W - 12 - (bb[2] - bb[0]), ty + 8), stat_txt,
                      font=F_CARD_SUB, fill=(226, 252, 248) if is_ours else (203, 213, 225))
            tile_im = render_ua_tile(base_resized, orig_w, orig_h, TILE_W, TILE_H, pf, finfos[fid], fid)
            canvas.paste(tile_im, (tx, ty + HDR_H))

        # Bottom-right Quadrant: Live Telemetry Dashboard (Top: Error Curves, Bottom: Probe alpha_t + Live Delta)
        err_h = 260
        draw_live_curve_card(
            draw, dash_x, dash_y, TILE_W, err_h,
            'Live Clip Cumulative Tracking Error (FN + FP + IDSW, ↓)',
            series_err, i, n_clip, y_max_err,
            x_label='Clip Frame (25 FPS)', y_fmt='int', fill_between_pair=(1, 2)
        )
        # Compact inline legend inside top-left of error chart
        lx = dash_x + 70
        ly = dash_y + 48
        for name, arr, col, is_ours in series_err:
            draw.line([(lx, ly + 8), (lx + 22, ly + 8)], fill=col, width=4 if is_ours else 2)
            lbl = f'{name}: {int(arr[i]):,}'
            draw.text((lx + 28, ly), lbl, font=F_MONO_SM, fill=TEAL if is_ours else INK_DARK)
            bb = draw.textbbox((0, 0), lbl, font=F_MONO_SM)
            lx += (bb[2] - bb[0]) + 48

        alp_y = dash_y + err_h + 13
        alp_h = CARD_H - err_h - 13
        draw_live_curve_card(
            draw, dash_x, alp_y, TILE_W, alp_h,
            f'Beer-Lambert Probe  (Current α_t = {a_clip[i]:.3f})',
            series_alpha, i, n_clip, 0.55,
            x_label='Clip Frame (25 FPS)', y_fmt='float', ref_line=(0.45, 'α0 = 0.45')
        )
        # Live error reduction badge inside top-right of probe card
        drop_pct = 100.0 * (1.0 - c_ou[i] / max(1.0, c_mo[i]))
        draw_pill(draw, dash_x + TILE_W - 14, alp_y + 10,
                  f'PhyMOT vs. MOTIP Error Drop: -{drop_pct:.1f}%', F_BADGE,
                  bg=TEAL_LIGHT, fg=TEAL, border=TEAL, pad_x=10, pad_y=4, anchor_right=True)

        if i == preview_i:
            canvas.save(PREVIEW_DIR / f'{out_path.stem}_preview.png')
        proc.stdin.write(np.asarray(canvas).tobytes())

    proc.stdin.close()
    err_bytes = proc.stderr.read()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f'ffmpeg failed for {filename}: {err_bytes.decode("utf-8", "ignore")[-500:]}')
    print(f'Saved Real-World video -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)')


def main():
    print('=== Loading CARLA SOTA suite & inventory ===')
    suite = carla_fig.load_suite()
    inv = carla_fig.read_inventory()

    carla_jobs = [
        ('Dense Advection Fog (Severity 90)', '01_CARLA_Dense_Fog_S90.mp4',
         ('carla_fixed4', 'viewpoint_001_jid_189_northbound__scene_05_balanced_heavier__Fog_90'), 1.0),
        ('Heavy Rainstorm & Wet-Road Glare (Severity 90)', '02_CARLA_Heavy_Rain_S90.mp4',
         ('carla_all_views', 'A4_road_42__scene_03__Rain_Custom_90'), 1.0),
        ('Low-Light Nighttime Glare (Severity 90)', '03_CARLA_Night_Glare_S90.mp4',
         ('carla_all_views', 'A1_road_17__scene_01__Night_Custom_90'), 0.48),
        ('Heavy Blizzard Snow (Severity 90)', '04_CARLA_Blizzard_Snow_S90.mp4',
         ('carla_all_views', 'A3_road_35__scene_04__Snow_Custom_90'), 0.48),
    ]
    for title, fname, skey, gam in carla_jobs:
        synthesize_carla_video(title, fname, skey, gam, suite, inv)

    print('\n=== Generating Real-World UA-DETRAC Cross-Weather Videos ===')
    ua_jobs = [
        ('Nighttime Glare', '05_RealWorld_UADETRAC_Night_Glare.mp4', 'MVI_40763', 900, 450),
        ('Rainy Wet-Road Glare', '06_RealWorld_UADETRAC_Rainy_Glare.mp4', 'MVI_40901', 260, 450),
    ]
    for title, fname, sname, sfid, clen in ua_jobs:
        synthesize_ua_detrac_video(title, fname, sname, sfid, clen)

    print('\n=== ALL 6 WEBSITE DEMO VIDEOS COMPLETED ===')


if __name__ == '__main__':
    main()
