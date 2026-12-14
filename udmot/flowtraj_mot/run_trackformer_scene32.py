#!/usr/bin/env python3
"""Sharded 4-GPU official TrackFormer evaluation on scene32."""
from __future__ import annotations
import json
import os
import subprocess
import sys
from pathlib import Path
import yaml
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]


def run_worker(rank: int, world_size: int, items: list[tuple[str, str]],
               data_root: Path, res_dir: Path, ckpt: str):
    sys.path.insert(0, str(ROOT.parent / "Sota" / "TrackFormer_carla_benchmark_v1" / "src"))
    sys.path.insert(0, str(ROOT))
    from tools.run_trackformer_external import _load_model, _track_rows
    from trackformer.datasets.tracking.demo_sequence import DemoSequence
    from trackformer.models.tracker import Tracker

    model, postprocessors, args, _ = _load_model(ckpt, torch.device("cuda:0"))
    track_cfg_path = ROOT.parent / "Sota" / "TrackFormer_carla_benchmark_v1" / "cfgs" / "track.yaml"
    track_cfg = yaml.safe_load(track_cfg_path.read_text())
    tracker = Tracker(model, postprocessors, track_cfg["tracker_cfg"],
                      generate_attention_maps=False, logger=None, verbose=False)
    model.tracking()
    for src, seq in items[rank::world_size]:
        seq_dir = data_root / src / "val" / seq
        ds = DemoSequence(root_dir=str(seq_dir), img_transform=args.img_transform)
        loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
        tracker.reset()
        with torch.no_grad():
            for fd in loader:
                tracker.step(fd)
        rows = _track_rows(tracker.get_results())
        dest = res_dir / "tracking" / src / f"{seq}.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(rows, separators=(",", ":")) + "\n")


def main():
    ckpt = "/media/abc/One Touch/udmot_runs/tf_sevx_base/checkpoint.pth"
    data_root = (ROOT / "udmot" / "data_dev" / "ces_v2_scene_val32").resolve()
    out_dir = ROOT / "udmot" / "flowtraj_mot" / "artifacts" / "sota_scene32" / "trackformer" / "scene32"
    res_dir = out_dir / "result"

    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        rank = int(sys.argv[2])
        world_size = int(sys.argv[3])
        items = json.loads(sys.argv[4])
        run_worker(rank, world_size, items, data_root, res_dir, ckpt)
        return

    sys.path.insert(0, str(ROOT))
    from udmot.flowtraj_mot.eval_pilot import sequence_inventory
    from udmot.flowtraj_mot.stage1_runner import load_external_module, write_json

    inv = sequence_inventory(data_root, "val")
    items = [(src, seq) for src, m in sorted(inv.items()) for seq in sorted(m)]
    for src in ("carla_all_views", "carla_fixed4"):
        d = res_dir / "tracking" / src
        if d.exists():
            for p in d.glob("*.json"):
                if (src, p.stem) not in set(items):
                    p.unlink()
    missing = [(src, seq) for src, seq in items
               if not (res_dir / "tracking" / src / f"{seq}.json").is_file()]
    print(f"TrackFormer scene32 missing={len(missing)}/{len(items)}", flush=True)
    if missing:
        procs = []
        for r in range(4):
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(r)
            env["PYTHONPATH"] = f"{ROOT.parent / 'Sota' / 'TrackFormer_carla_benchmark_v1' / 'src'}:{ROOT}"
            procs.append(subprocess.Popen(
                [sys.executable, __file__, "--worker", str(r), "4", json.dumps(missing)],
                env=env,
            ))
        for p in procs:
            if p.wait() != 0:
                raise RuntimeError("TrackFormer worker failed")
    ev = load_external_module("eval_track")
    ev.DATA = data_root
    summary, rows, report = ev.summarize(res_dir.resolve(), "val")
    write_json(out_dir / "summary.json", dict(
        summary=summary, sequences=rows, checkpoint=ckpt,
        result_root=str(res_dir.resolve()), complete=True,
        split="val", dataset_root=str(data_root)))
    write_json(out_dir / "report_combined.json", report["combined"])
    s = summary["severe_70_90"]
    print(f"TrackFormer scene32 DONE: HOTA={s['HOTA']:.4f} FN={int(s['CLR_FN'])} FP={int(s['CLR_FP'])} IDSW={int(s['IDSW'])}", flush=True)


if __name__ == "__main__":
    main()
