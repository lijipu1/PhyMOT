"""CLI for the five external baselines; defaults do not consume GPUs."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import paths
from .io import atomic_json
from .runner import cpu_environment, dataset_jobs, dataset_signature, evaluate, run_shards

DETR_BASELINES = ('detr_bytetrack', 'detr_ocsort', 'detr_ucmctrack')


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    for name in ('extract-detr', 'track-detr', 'prepare-yolo-data', 'train-eval-yolo11', 'eval-unirestore-motip', '_worker'):
        sub = commands.add_parser(name)
        if name == '_worker':
            sub.add_argument('--spec', type=Path, required=True)
            continue
        sub.add_argument('--artifacts', type=Path, default=paths.ARTIFACTS)
        if name == 'prepare-yolo-data':
            sub.add_argument('--train-root', type=Path, default=paths.TRAIN_ROOT)
            sub.add_argument('--stride', type=int, default=4)
            continue
        sub.add_argument('--datasets', nargs='+', choices=paths.DATASETS, default=list(paths.DATASETS))
        if name == 'track-detr':
            sub.add_argument('--baselines', nargs='+', choices=DETR_BASELINES, default=list(DETR_BASELINES))
            sub.add_argument('--workers', type=int, default=4)
            continue
        sub.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
        sub.add_argument('--num-shards', type=int, default=4)
        if name in ('extract-detr', 'eval-unirestore-motip'):
            sub.add_argument('--checkpoint', type=Path, default=paths.CHECKPOINT)
        if name == 'train-eval-yolo11':
            sub.add_argument('--pretrained', type=Path, default=paths.YOLO_WEIGHTS)
            sub.add_argument('--best-weights', type=Path, help='Evaluate an already fine-tuned best.pt; skip training')
            sub.add_argument('--epochs', type=int, default=5)
            sub.add_argument('--train-device', default='0,1,2,3')
        if name == 'eval-unirestore-motip':
            sub.add_argument('--restore-batch-size', type=int, default=4)
            sub.add_argument('--max-long-edge', type=int, default=768)
            sub.add_argument('--precision', choices=('fp16', 'fp32'), default='fp32')
            sub.add_argument('--seed', type=int, default=42)
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == '_worker':
        from .runner import execute_worker
        execute_worker(json.loads(args.spec.read_text()))
        return
    for name in ('workers', 'num_shards', 'stride', 'epochs', 'restore_batch_size', 'max_long_edge'):
        if hasattr(args, name) and getattr(args, name) < 1:
            raise ValueError(f'{name} must be positive')
    if hasattr(args, 'datasets') and len(set(args.datasets)) != len(args.datasets):
        raise ValueError('Duplicate dataset keys')
    wanted_python = paths.YOLO_PYTHON if args.command in ('track-detr', 'train-eval-yolo11') else paths.NATIVE_PYTHON
    if Path(sys.executable).resolve() != wanted_python.resolve():
        env = cpu_environment() if args.command in ('track-detr', 'prepare-yolo-data') else dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([str(wanted_python), str(paths.RUNNER), *(sys.argv[1:] if argv is None else argv)],
                       cwd=paths.ROOT, env=env, check=True)
        return
    args.artifacts = args.artifacts.resolve()
    if args.command == 'prepare-yolo-data':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        from .yolo_data import prepare_yolo_data
        print(json.dumps(prepare_yolo_data(args.train_root, args.artifacts / 'yolo11_dataset', args.stride), indent=2))
        return
    if args.command == 'track-detr':
        from .runner import track_detr
        track_detr(args.datasets, args.artifacts, args.baselines, args.workers)
        return
    if args.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    jobs = dataset_jobs(args.datasets)
    if args.command == 'extract-detr':
        metadata = dict(checkpoint=str(args.checkpoint.resolve()), candidate_threshold=.05,
                        resize=dict(max_shorter=800, max_longer=1440), complete=False)
        for key in args.datasets:
            atomic_json(args.artifacts / 'detr_cache' / key / 'manifest.json', dict(metadata, dataset=dataset_signature(key)))
        run_shards('extract', jobs, args.artifacts, args.device, args.num_shards, paths.NATIVE_PYTHON, checkpoint=args.checkpoint.resolve())
        for key in args.datasets:
            atomic_json(args.artifacts / 'detr_cache' / key / 'manifest.json', dict(metadata, dataset=dataset_signature(key), complete=True))
        return
    if args.command == 'train-eval-yolo11':
        from .runner import gpu_ids, train_yolo
        if not args.best_weights and args.device != 'cuda':
            raise ValueError('Four-GPU training requires --device cuda; CPU evaluation needs --best-weights')
        if not args.best_weights:
            gpu_ids(4)  # An explicitly empty visibility mask must never be overridden.
        best = args.best_weights or train_yolo(args.artifacts / 'yolo11_dataset/dataset.yaml',
                                               args.artifacts, args.pretrained, args.epochs, args.train_device)
        if not best.is_file():
            raise FileNotFoundError(best)
        run_shards('yolo', jobs, args.artifacts, args.device, args.num_shards, paths.YOLO_PYTHON, weights=best.resolve())
        baseline = 'yolo11_bytetrack'
        details = dict(weights=str(best.resolve()), conf=.1, imgsz=960)
    else:
        from .restoration import RestoreAssets
        assets = RestoreAssets().validate()
        run_shards('restore', jobs, args.artifacts, args.device, args.num_shards, paths.NATIVE_PYTHON,
                   checkpoint=args.checkpoint.resolve(), batch_size=args.restore_batch_size,
                   max_long_edge=args.max_long_edge, precision=args.precision, seed=args.seed)
        baseline = 'unirestore_motip'
        details = dict(checkpoint=str(args.checkpoint.resolve()), restore_batch_size=args.restore_batch_size,
                       max_long_edge=args.max_long_edge, precision=args.precision, seed=args.seed,
                       assets={k: str(v) for k, v in vars(assets).items()})
    for key in args.datasets:
        cmd = evaluate(args.artifacts, baseline, key, [j for j in jobs if j['dataset'] == key])
        atomic_json(args.artifacts / baseline / key / 'run_manifest.json',
                    dict(complete=True, baseline=baseline, dataset=dataset_signature(key), evaluator=cmd, **details))
