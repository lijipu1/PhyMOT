"""Multi-GPU sequence-sharded 100%-blind causal evaluation on UA-DETRAC-test (40 real sequences).

Evaluates the Top-2 strongest SOTA baselines + FlowTraj-MOT (Ours) under strict blind protocol:
  1. Deformable-DETR + OC-SORT (sharing exact fine-tuned MOTIP detector weights)
  2. Canonical MOTIP (`motip_ua/final_model.pth`)
  3. FlowTraj-MOT (`flowtraj_ua/final_model.pth`)

Zero weather metadata and zero ignored_region masks ever enter inference.
Official evaluation applies valid-GT-priority + IoA > 0.5 ignored-region filtering before TrackEval.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from itertools import islice
import json
from pathlib import Path
import time

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import v2

from ..config import FlowTrajConfig
from ..model import FlowTrajMOT, as_nested
from ..native import build_native
from ..sota_suite.inference import decode_detr
from ..sota_suite.trackers import OCSortTracker
from ..stage1_runner import write_json
from ..stage2_ddp import _barrier, distributed_session
from ..tracker import FlowTrajRuntimeTracker
from .dataset import load_ua_detrac_splits
from .evaluator import (evaluate_sequence_ua, export_summary_tables,
                        summarize_ua_results)


def load_flow_checkpoint(ckpt_path: Path | str, device: torch.device) -> FlowTrajMOT:
    payload = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    native, _ = build_native(payload['native_config'])
    cfg = FlowTrajConfig(**{**payload['flow_config'], 'use_hq_teacher': False})
    model = FlowTrajMOT(native, cfg)
    state = {k: v for k, v in payload['model'].items() if not k.startswith('hq_teacher.')}
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


class LongSequenceCausalTracker(FlowTrajRuntimeTracker):
    """Causal MOTIP / FlowTraj tracker for 1,400+ frame 25-FPS streams.

    Identical online assignment and thresholds, plus standard tentative-track lifecycle pruning:
    a 1-frame tentative detection (`hit_count < 2`) that is immediately missed (`miss_count >= 1`)
    is pruned from `trajectory_features` instead of lingering 29 frames as a zombie column in
    the ID decoder attention table. Confirmed tracks (`hit_count >= 2`) retain the full
    `miss_tolerance = 30` occlusion memory. Applied identically to MOTIP and FlowTraj-MOT.
    """
    def _filter_out_inactive_tracks(self):
        super()._filter_out_inactive_tracks()
        if self.trajectory_id_labels.shape[0] == 0:
            return
        t_labels = self.trajectory_id_labels[0].tolist()
        keep = []
        for lbl in t_labels:
            st = self.states.get(lbl)
            if st is not None and st.hit_count < 2 and st.miss_count >= 1:
                keep.append(False)
                self.id_label_to_id.pop(lbl, None)
            else:
                keep.append(True)
        if not all(keep):
            mask = torch.tensor(keep, dtype=torch.bool, device=self.device)
            self.trajectory_features = self.trajectory_features[:, mask]
            self.trajectory_boxes = self.trajectory_boxes[:, mask]
            self.trajectory_id_labels = self.trajectory_id_labels[:, mask]
            self.trajectory_times = self.trajectory_times[:, mask]
            self.trajectory_masks = self.trajectory_masks[:, mask]
            self.trajectory_obs = self.trajectory_obs[:, mask]


def run_sequence_flow_or_motip(model: FlowTrajMOT, seq_meta: dict,
                               max_shorter: int = 640, max_longer: int = 1152,
                               io_workers: int = 4, record_alpha: bool = False):
    """100%-blind causal tracking with O(1) memory across 1,400+ frames."""
    hw = (seq_meta['height'], seq_meta['width'])
    model.config = model.config.override(assignment_protocol='hungarian')
    tracker = LongSequenceCausalTracker(model, hw)
    transform = v2.Compose([
        v2.Resize(size=max_shorter, max_size=max_longer),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def decode(path):
        with Image.open(path) as im:
            return transform(im.convert('RGB'))

    alphas = []
    hook = None
    if record_alpha and model.config.clfr_mode != 'off':
        def _hook(_m, _inp, out):
            alphas.append(float(out[0].detach().mean().item()))
        hook = model.degradation_probe.register_forward_hook(_hook)

    paths = seq_meta['image_paths']
    t0 = time.perf_counter()
    try:
        pending = deque()
        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            it = iter(paths)
            pending.extend(pool.submit(decode, p) for p in islice(it, 8))
            while pending:
                frame = pending.popleft().result()
                tracker.update(frame)
                del frame
                nxt = next(it, None)
                if nxt is not None:
                    pending.append(pool.submit(decode, nxt))
    finally:
        if hook is not None:
            hook.remove()
    elapsed = time.perf_counter() - t0
    diag = dict(
        frames=len(paths),
        elapsed_s=round(elapsed, 2),
        fps=round(len(paths) / max(1e-6, elapsed), 2),
        mean_alpha=float(np.mean(alphas)) if alphas else None,
        alphas=alphas if record_alpha else None,
    )
    return tracker.tracker_json, diag


def run_sequence_ocsort(motip_model: FlowTrajMOT, seq_meta: dict,
                        max_shorter: int = 640, max_longer: int = 1152,
                        io_workers: int = 4):
    """Run Deformable-DETR + OC-SORT using the EXACT fine-tuned MOTIP detector weights."""
    device = next(motip_model.parameters()).device
    hw = (seq_meta['height'], seq_meta['width'])
    transform = v2.Compose([
        v2.Resize(size=max_shorter, max_size=max_longer),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    def decode(path):
        with Image.open(path) as im:
            return transform(im.convert('RGB'))

    tracker = OCSortTracker()
    rows = []
    paths = seq_meta['image_paths']
    t0 = time.perf_counter()
    pending = deque()
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=io_workers) as pool:
        it = iter(paths)
        pending.extend(pool.submit(decode, p) for p in islice(it, 8))
        fid = 0
        while pending:
            frame = pending.popleft().result().to(device)
            output = motip_model.native(part='detr', frames=as_nested(frame))
            det = decode_detr(output, hw)
            rows.extend(tracker.update(fid, det['boxes_xyxy'], det['scores'], det['labels']))
            del frame
            fid += 1
            nxt = next(it, None)
            if nxt is not None:
                pending.append(pool.submit(decode, nxt))
    elapsed = time.perf_counter() - t0
    return rows, dict(frames=len(paths), elapsed_s=round(elapsed, 2),
                      fps=round(len(paths) / max(1e-6, elapsed), 2))


def run_sharded_eval(args):
    out_dir = Path(args.out_dir).resolve()
    with distributed_session(args.device) as ctx:
        if ctx.rank == 0:
            out_dir.mkdir(parents=True, exist_ok=True)
        _barrier()

        splits = load_ua_detrac_splits(args.data_root)
        test_seqs = splits['test_all']
        if args.max_seqs:
            test_seqs = test_seqs[:args.max_seqs]

        # Shard sequences evenly across GPUs by total frame count for load balance
        indexed = sorted(enumerate(test_seqs), key=lambda pair: pair[1]['num_frames'], reverse=True)
        my_seqs = [seq for i, (_, seq) in enumerate(indexed) if i % ctx.world_size == ctx.rank]

        jobs = []
        if args.motip_ckpt:
            jobs.append(('D-DETR + OC-SORT', 'ocsort', args.motip_ckpt))
            jobs.append(('MOTIP', 'motip', args.motip_ckpt))
        if args.flowtraj_ckpt:
            jobs.append(('FlowTraj-MOT (Ours)', 'flowtraj', args.flowtraj_ckpt))

        for display_name, tag, ckpt_path in jobs:
            pred_dir = out_dir / 'predictions' / tag
            diag_dir = out_dir / 'diagnostics' / tag
            if ctx.rank == 0:
                pred_dir.mkdir(parents=True, exist_ok=True)
                diag_dir.mkdir(parents=True, exist_ok=True)
            _barrier()

            model = load_flow_checkpoint(ckpt_path, ctx.device)
            for idx, seq in enumerate(my_seqs):
                out_json = pred_dir / f'{seq["sequence"]}.json'
                diag_json = diag_dir / f'{seq["sequence"]}.json'
                if out_json.is_file() and diag_json.is_file() and not args.overwrite:
                    continue
                if tag == 'ocsort':
                    rows, diag = run_sequence_ocsort(model, seq, args.max_shorter, args.max_longer)
                else:
                    rows, diag = run_sequence_flow_or_motip(
                        model, seq, args.max_shorter, args.max_longer,
                        record_alpha=(tag == 'flowtraj')
                    )
                tmp = out_json.with_suffix('.json.tmp')
                tmp.write_text(json.dumps(rows))
                tmp.replace(out_json)
                dtmp = diag_json.with_suffix('.json.tmp')
                dtmp.write_text(json.dumps(diag))
                dtmp.replace(diag_json)
                if ctx.rank == 0 or idx % 3 == 0:
                    alpha_str = f' alpha={diag["mean_alpha"]:.3f}' if diag.get('mean_alpha') is not None else ''
                    print(f'  [rank {ctx.rank}] {tag:8s} {seq["sequence"]} ({seq["weather"]:6s}, {seq["num_frames"]:4d}f) '
                          f'rows={len(rows):5d} fps={diag["fps"]:.1f}{alpha_str}', flush=True)
            del model
            if ctx.device.type == 'cuda':
                torch.cuda.empty_cache()
            _barrier()

        # Rank 0 also runs matched OC-SORT association on FlowTraj-MOT's blind detections & aggregates all 4 arms
        if ctx.rank == 0:
            if args.flowtraj_ckpt:
                ft_oc_dir = out_dir / 'predictions' / 'flowtraj_ocsort'
                ft_oc_dir.mkdir(parents=True, exist_ok=True)
                for seq in test_seqs:
                    sname = seq['sequence']
                    dst_f = ft_oc_dir / f'{sname}.json'
                    if dst_f.is_file() and not args.overwrite:
                        continue
                    rows = json.loads((out_dir / 'predictions/flowtraj' / f'{sname}.json').read_text())
                    by_f = [[] for _ in range(seq['num_frames'])]
                    for r in rows:
                        fid = int(r['frame_id'])
                        if 0 <= fid < seq['num_frames']:
                            x, y, w, h = r['bbox_xywh']
                            by_f[fid].append(([x, y, x + w, y + h], float(r['score']), int(r.get('category_id', 2)) - 1))
                    tr = OCSortTracker()
                    oc_rows = []
                    for fid, dets in enumerate(by_f):
                        if dets:
                            boxes = np.asarray([d[0] for d in dets], dtype=np.float64)
                            scores = np.asarray([d[1] for d in dets], dtype=np.float64)
                            labels = np.asarray([d[2] for d in dets], dtype=np.int64)
                        else:
                            boxes = np.zeros((0, 4), dtype=np.float64)
                            scores = np.zeros((0,), dtype=np.float64)
                            labels = np.zeros((0,), dtype=np.int64)
                        oc_rows.extend(tr.update(fid, boxes, scores, labels))
                    dst_f.write_text(json.dumps(oc_rows))
                jobs.append(('FlowTraj-MOT + OC-SORT', 'flowtraj_ocsort', args.flowtraj_ckpt))

            model_summaries = {}
            per_model_seqs = {}
            probe_stats = {'Sunny + Cloudy': [], 'Rainy': [], 'Night': []}

            for display_name, tag, _ in jobs:
                pred_dir = out_dir / 'predictions' / tag
                diag_dir = out_dir / 'diagnostics' / tag
                seq_results = []
                for seq in test_seqs:
                    rows = json.loads((pred_dir / f'{seq["sequence"]}.json').read_text())
                    ev = evaluate_sequence_ua(seq, rows, ioa_thresh=0.5)
                    seq_results.append(ev)
                    if tag == 'flowtraj':
                        d = json.loads((diag_dir / f'{seq["sequence"]}.json').read_text())
                        if d.get('mean_alpha') is not None:
                            key = 'Sunny + Cloudy' if seq['weather'] in ('Sunny', 'Cloudy') else seq['weather']
                            if key in probe_stats:
                                probe_stats[key].append(d['mean_alpha'])
                summ = summarize_ua_results(seq_results)
                model_summaries[display_name] = summ
                # Strip raw numpy TrackEval dicts for JSON export
                per_model_seqs[display_name] = [
                    {k: v for k, v in r.items() if k != 'raw_trackeval'} for r in seq_results
                ]

            csv_path, md_path = export_summary_tables(model_summaries, out_dir)
            report = dict(
                model_summaries=model_summaries,
                per_sequence=per_model_seqs,
                probe_alpha_by_weather={
                    k: dict(mean=float(np.mean(v)), std=float(np.std(v)), n=len(v))
                    for k, v in probe_stats.items() if v
                },
            )
            write_json(out_dir / 'ua_detrac_full_report.json', report)
            print('\n' + md_path.read_text(), flush=True)
            print('Probe alpha_t by real weather:', json.dumps(report['probe_alpha_by_weather'], indent=2), flush=True)
            print(f'Saved CSV -> {csv_path}\nSaved MD  -> {md_path}', flush=True)
        _barrier()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', default='udmot/data/ua_detrac')
    p.add_argument('--motip-ckpt', required=True)
    p.add_argument('--flowtraj-ckpt', required=True)
    p.add_argument('--out-dir', default='udmot/flowtraj_mot/artifacts/ua_detrac/eval_test40')
    p.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    p.add_argument('--max-shorter', type=int, default=640)
    p.add_argument('--max-longer', type=int, default=1152)
    p.add_argument('--max-seqs', type=int, default=None)
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args(argv)
    run_sharded_eval(args)


if __name__ == '__main__':
    main()
