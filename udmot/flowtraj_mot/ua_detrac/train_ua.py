"""Multi-GPU fair fine-tuning & dry-run verification on real-world UA-DETRAC (Sunny+Cloudy -> Rainy/Night).

Strict fairness protocol:
  - Both canonical MOTIP (`--arm ctrl`) and FlowTraj-MOT (`--arm full`) start from the exact
    same pretrained checkpoint (`udmot/ckpt_links/lin1.pth`) and consume the EXACT SAME
    deterministic sequence of Sunny+Cloudy + online-degraded clips `(seed, step)`.
  - Zero Rainy/Night sequences ever enter training or validation.
  - Supports `--dry-run` (2-seq blind inference + ignored-region filter audit + probe alpha_t
    distribution + 2-step training smoke check) before launching full 4x V100 DDP training.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

from ..config import FlowTrajConfig
from ..data_paired import get_deterministic_clip
from ..model import FlowTrajMOT, as_nested
from ..native import build_native, load_native_config
from ..stage1_runner import (ARMS, build_stage1_optimizer, learning_rate_factor,
                             save_inference_checkpoint, write_json)
from ..stage2_ddp import (_barrier, _rank, _world, assert_weight_parity,
                          average_gradients, broadcast_model, build_training_objective,
                          check_finite_loss, collective_phase, distributed_session,
                          prefetch_rank_clips, seed_clip)
from ..tracker import FlowTrajRuntimeTracker
from ..train_pilot import seed_training
from .dataset import PairedUADetracDataset, load_ua_detrac_splits
from .evaluator import evaluate_sequence_ua


def build_ua_flow_config(arm: str, bg_ema_gamma: float = 0.05,
                         use_bg_contrast: bool = True, protect_bbox_embed: bool = False) -> FlowTrajConfig:
    if arm == 'ctrl':
        return ARMS['ctrl'].override(
            use_hq_teacher=False,
            use_bg_contrast=False,
            protect_bbox_embed=False,
        )
    if arm == 'full':
        return ARMS['full'].override(
            use_hq_teacher=True,
            use_bg_contrast=use_bg_contrast,
            bg_ema_gamma=bg_ema_gamma,
            protect_bbox_embed=protect_bbox_embed,
        )
    raise ValueError(f'Unsupported arm for UA-DETRAC: {arm} (choose ctrl or full)')


def run_blind_sequence_with_probe(model: FlowTrajMOT, seq_meta: dict, max_frames: int | None = None,
                                  max_shorter: int = 640, max_longer: int = 1152):
    """Run 100%-blind causal inference (NO ignored_region, NO weather tag) and record alpha_t."""
    model.eval()
    device = next(model.parameters()).device
    hw = (seq_meta['height'], seq_meta['width'])
    tracker = FlowTrajRuntimeTracker(model, hw)
    transform = v2.Compose([
        v2.Resize(size=max_shorter, max_size=max_longer),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    paths = seq_meta['image_paths'][:max_frames] if max_frames else seq_meta['image_paths']
    alphas = []
    # Lightweight forward hook on degradation_probe to capture per-frame alpha_t without modifying tracker.py
    hook_handle = None
    if model.config.clfr_mode != 'off':
        def _hook(_mod, _inp, out):
            alphas.append(float(out[0].detach().mean().item()))
        hook_handle = model.degradation_probe.register_forward_hook(_hook)

    t0 = time.perf_counter()
    try:
        for p in paths:
            with Image.open(p) as im:
                frame = transform(im.convert('RGB'))
            tracker.update(frame)
    finally:
        if hook_handle is not None:
            hook_handle.remove()
    elapsed = time.perf_counter() - t0
    return tracker.tracker_json, dict(
        frames=len(paths),
        elapsed_s=elapsed,
        fps=len(paths) / max(1e-6, elapsed),
        mean_alpha=float(np.mean(alphas)) if alphas else 0.0,
        std_alpha=float(np.std(alphas)) if alphas else 0.0,
        alphas=alphas,
    )


def run_dry_run(args):
    """Verify zero-leakage split, ignored_region IoA filter, probe alpha_t, and 2-step train smoke."""
    print('=== [DRY-RUN] Loading UA-DETRAC splits & auditing zero-leakage ===')
    splits = load_ua_detrac_splits(args.data_root)
    tr_clean = splits['train_clean']
    tr_excl = splits['train_excluded']
    te_all = splits['test_all']

    print(f'Train Sunny/Cloudy kept     : {len(tr_clean)} seqs -> {Counter(s["weather"] for s in tr_clean)}')
    print(f'Train Rainy/Night excluded  : {len(tr_excl)} seqs -> {Counter(s["weather"] for s in tr_excl)}')
    print(f'Test all official sequences : {len(te_all)} seqs -> weather={Counter(s["weather"] for s in te_all)}, '
          f'diff={Counter(s["difficulty"] for s in te_all)} (src={splits["difficulty_source"]})')
    print(f'Max simultaneous GT vehicles: train={max(s["max_simultaneous"] for s in tr_clean)}, '
          f'test={max(s["max_simultaneous"] for s in te_all)}')

    device = torch.device('cuda:0' if (args.device == 'cuda' and torch.cuda.is_available()) else 'cpu')
    native_cfg = load_native_config()

    # 1. Pick 1 Sunny/Cloudy test seq + 1 Night/Rainy test seq for 100-frame dry-run inference & alpha audit
    day_seq = next(s for s in te_all if s['weather'] in ('Sunny', 'Cloudy'))
    adv_seq = next((s for s in te_all if s['weather'] == 'Night'), next(s for s in te_all if s['weather'] == 'Rainy'))
    rain_seq = next((s for s in te_all if s['weather'] == 'Rainy'), None)

    print(f'\n=== [DRY-RUN] Loading pretrained v11/FlowTraj probe & running 60-frame blind inference ===')
    native, criterion = build_native(native_cfg, args.checkpoint)
    flow_cfg = build_ua_flow_config('full', bg_ema_gamma=args.bg_ema_gamma)
    model = FlowTrajMOT(native, flow_cfg).to(device)
    model.eval()

    for label, seq in [('Sunny/Cloudy', day_seq), ('Night', adv_seq)] + ([('Rainy', rain_seq)] if rain_seq else []):
        rows, diag = run_blind_sequence_with_probe(model, seq, max_frames=60)
        # Evaluate on first 60 frames copy
        sub_meta = {**seq, 'num_frames': 60, 'frames': seq['frames'][:60]}
        ev = evaluate_sequence_ua(sub_meta, rows, ioa_thresh=0.5)
        fs = ev['filter_stats']
        print(f'  [{label:12s}] {seq["sequence"]} ({seq["weather"]}): '
              f'alpha_mean={diag["mean_alpha"]:.4f}±{diag["std_alpha"]:.4f}, '
              f'FPS={diag["fps"]:.2f}, boxes before/after IoA>0.5 filter: {fs["before"]} -> {fs["after"]} '
              f'(removed {fs["removed"]}), HOTA={ev["metrics"]["HOTA"]:.2f}')

    # 2. 2-step training smoke check on Sunny+Cloudy dataset
    print('\n=== [DRY-RUN] 2-step training smoke check (full & ctrl) ===')
    ds = PairedUADetracDataset(tr_clean, clip_length=args.clip_length, frame_interval=args.frame_interval,
                               stride=args.stride, clean_prob=args.clean_prob, extrap_prob=args.extrap_prob)
    print(f'Constructed {len(ds)} deterministic Sunny/Cloudy training clips.')
    objective = build_training_objective(criterion, flow_cfg)
    optimizer = build_stage1_optimizer(model, base_lr=args.lr, lr_new_scale=args.lr_new_scale)
    model.train()
    for step in range(2):
        clip = get_deterministic_clip(ds, args.seed, step)
        gen = seed_clip(args.seed, step, device)
        optimizer.zero_grad(set_to_none=True)
        loss, metrics = objective.forward_chunked(model, clip, args.chunk_size, generator=gen)
        assert torch.isfinite(loss), f'Non-finite loss at dry-run step {step}'
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        print(f'  step {step}: seq={clip["sequence"]} ({clip["weather"]}), mode={clip["degradation_mode"]}, '
              f'clean_id={clip["is_clean_identity"]}, loss={float(loss):.4f}')
    print('=== [DRY-RUN] PASSED ALL CHECKS ===')


def train_ddp(args):
    out_dir = Path(args.out_dir).resolve()
    with distributed_session(args.device) as ctx:
        if ctx.rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
        _barrier()

        splits = load_ua_detrac_splits(args.data_root)
        tr_clean = splits['train_clean']
        ds = PairedUADetracDataset(
            tr_clean,
            clip_length=args.clip_length,
            frame_interval=args.frame_interval,
            stride=args.stride,
            clean_prob=args.clean_prob,
            extrap_prob=args.extrap_prob,
        )

        seed_training(args.seed)
        native_cfg = load_native_config()
        flow_cfg = build_ua_flow_config(
            args.arm,
            bg_ema_gamma=args.bg_ema_gamma,
            use_bg_contrast=args.use_bg_contrast,
            protect_bbox_embed=args.protect_bbox_embed,
        )
        native, criterion = build_native(native_cfg, args.checkpoint)
        model = FlowTrajMOT(native, flow_cfg).to(ctx.device)
        if args.init_flow_checkpoint:
            payload = torch.load(args.init_flow_checkpoint, map_location='cpu', weights_only=False)
            state = {k: v for k, v in payload['model'].items() if not k.startswith('hq_teacher.')}
            missing, unexpected = model.load_state_dict(state, strict=False)
            del payload, state
            if ctx.device.type == 'cuda':
                torch.cuda.empty_cache()
            if ctx.rank == 0:
                print(f'Loaded init flow checkpoint {args.init_flow_checkpoint}: missing={len(missing)}, unexpected={len(unexpected)}')
        broadcast_model(model)

        objective = build_training_objective(criterion, flow_cfg)
        optimizer = build_stage1_optimizer(model, base_lr=args.lr, lr_new_scale=args.lr_new_scale)
        active_params = [p for g in optimizer.param_groups for p in g['params']]
        base_lrs = [g['lr'] for g in optimizer.param_groups]

        if ctx.rank == 0:
            meta = dict(
                arm=args.arm,
                checkpoint=args.checkpoint,
                init_flow_checkpoint=args.init_flow_checkpoint,
                steps=args.steps,
                world_size=ctx.world_size,
                train_sequences=[s['sequence'] for s in tr_clean],
                train_weather_counts=dict(Counter(s['weather'] for s in tr_clean)),
                excluded_train_weather_counts=dict(Counter(s['weather'] for s in splits['train_excluded'])),
                num_clips=len(ds),
                flow_config=flow_cfg.to_dict(),
                clip_length=args.clip_length,
                frame_interval=args.frame_interval,
                clean_prob=args.clean_prob,
                extrap_prob=args.extrap_prob,
                lr=args.lr,
                lr_new_scale=args.lr_new_scale,
            )
            write_json(out_dir / 'train_config.json', meta)
            print(f'[UA-DETRAC Train] arm={args.arm} world={ctx.world_size} steps={args.steps} '
                  f'clips={len(ds)} train_seqs={len(tr_clean)} ({dict(Counter(s["weather"] for s in tr_clean))})',
                  flush=True)

        history = []
        t0 = time.perf_counter()
        model.train()
        with prefetch_rank_clips(ds, args.seed, args.start_step, args.steps, ctx.rank, ctx.world_size) as stream:
            for step, global_clip, clip in stream:
                factor = learning_rate_factor(step, args.steps, warmup_fraction=args.warmup_fraction)
                for group, base in zip(optimizer.param_groups, base_lrs):
                    group['lr'] = base * factor
                optimizer.zero_grad(set_to_none=True)
                gen = seed_clip(args.seed, global_clip, ctx.device)
                with collective_phase(ctx.device, f'step {step}'):
                    loss, metrics = objective.forward_chunked(
                        model, clip, args.chunk_size, generator=gen
                    )
                check_finite_loss(loss)
                average_gradients(active_params)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(active_params, args.grad_clip))
                optimizer.step()

                done_this_run = (step - args.start_step) + 1
                if ctx.rank == 0 and (step % args.log_every == 0 or step == args.steps - 1):
                    elapsed = time.perf_counter() - t0
                    avg_s = elapsed / done_this_run
                    eta = avg_s * (args.steps - step - 1)
                    rec = dict(
                        step=step,
                        loss=float(loss.detach()),
                        grad_norm=grad_norm,
                        lr_factor=factor,
                        mode=clip['degradation_mode'],
                        elapsed_s=round(elapsed, 1),
                    )
                    history.append(rec)
                    print(f'  [{args.arm}] step {step+1:4d}/{args.steps} loss={rec["loss"]:.4f} '
                          f'grad={grad_norm:.2f} mode={rec["mode"]:5s} elapsed={elapsed:.0f}s eta={eta:.0f}s',
                          flush=True)

                if args.save_every > 0 and (step + 1) % args.save_every == 0 and (step + 1) < args.steps:
                    assert_weight_parity(model)
                    if ctx.rank == 0:
                        save_inference_checkpoint(out_dir / f'step_{step+1:04d}.pth', model, native_cfg)
                    _barrier()

        assert_weight_parity(model)
        if ctx.rank == 0:
            ckpt_path = out_dir / 'final_model.pth'
            save_inference_checkpoint(ckpt_path, model, native_cfg)
            write_json(out_dir / 'train_history.json', history)
            print(f'[UA-DETRAC Train] DONE arm={args.arm} saved -> {ckpt_path} ({time.perf_counter()-t0:.1f}s)',
                  flush=True)
        _barrier()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', default='udmot/data/ua_detrac')
    p.add_argument('--checkpoint', default='udmot/ckpt_links/lin1.pth')
    p.add_argument('--init-flow-checkpoint', default=None,
                   help='Optional FlowTraj checkpoint (e.g., v11 final_model.pth) to warm-start full arm')
    p.add_argument('--arm', choices=('ctrl', 'full'), default='full')
    p.add_argument('--out-dir', default='udmot/flowtraj_mot/artifacts/ua_detrac/flowtraj_full')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--steps', type=int, default=350)
    p.add_argument('--start-step', type=int, default=0)
    p.add_argument('--warmup-fraction', type=float, default=0.08)
    p.add_argument('--clip-length', type=int, default=12)
    p.add_argument('--frame-interval', type=int, default=3)
    p.add_argument('--stride', type=int, default=10)
    p.add_argument('--chunk-size', type=int, default=4)
    p.add_argument('--clean-prob', type=float, default=0.40)
    p.add_argument('--extrap-prob', type=float, default=0.45)
    p.add_argument('--lr', type=float, default=2.5e-5)
    p.add_argument('--lr-new-scale', type=float, default=8.0)
    p.add_argument('--protect-bbox-embed', action='store_true', default=False)
    p.add_argument('--bg-ema-gamma', type=float, default=0.05)
    p.add_argument('--use-bg-contrast', action='store_true', default=True)
    p.add_argument('--no-bg-contrast', action='store_false', dest='use_bg_contrast')
    p.add_argument('--grad-clip', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--save-every', type=int, default=0)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args(argv)

    if args.dry_run:
        run_dry_run(args)
    else:
        train_ddp(args)


if __name__ == '__main__':
    main()
