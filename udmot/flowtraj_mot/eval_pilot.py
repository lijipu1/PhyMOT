"""Single-sequence CPU smoke tests and benchmark-compatible sequence-set inference."""
import argparse
import json
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path, PurePosixPath
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms import v2
from .config import FlowTrajConfig
from .native import build_native, load_native_config
from .model import FlowTrajMOT
from .tracker import FlowTrajRuntimeTracker

SOURCES = ('carla_all_views', 'carla_fixed4')


def run_sequence(model, paths, sequence_hw, size=None, max_shorter=800, max_longer=1440, io_workers=4):
    if io_workers < 1:
        raise ValueError("io_workers must be positive")
    tracker = FlowTrajRuntimeTracker(model, sequence_hw)
    native_transform = v2.Compose([v2.Resize(size=max_shorter, max_size=max_longer),
                                   v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                                   v2.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])])
    def decode(path):
        with Image.open(path) as image:
            image = image.convert('RGB')
            if size is None:
                frame = native_transform(image)
            else:
                image = TF.resize(image, list(size))
                frame = TF.normalize(TF.to_tensor(image), [.485, .456, .406], [.229, .224, .225])
        return frame
    # At most eight queued/in-flight frames, independent of sequence length.
    # A one-worker call retains the synchronous reference execution path.
    if io_workers == 1:
        for path in paths:
            tracker.update(decode(path))
    else:
        pending = deque()
        with ThreadPoolExecutor(max_workers=io_workers) as pool:
            iterator = iter(paths)
            pending.extend(pool.submit(decode, path) for path in islice(iterator, 8))
            try:
                while pending:
                    frame = pending.popleft().result()
                    tracker.update(frame)
                    del frame
                    path = next(iterator, None)
                    if path is not None:
                        pending.append(pool.submit(decode, path))
            finally:
                for future in pending:
                    future.cancel()
    return tracker.tracker_json


def sequence_inventory(dataset_root, split):
    """Read only image metadata. Neither annotations nor anchor/HQ paths are used."""
    root = Path(dataset_root)
    inventories = {}
    for source in SOURCES:
        path = root / source / 'annotations' / f'{split}.json'
        payload = json.loads(path.read_text())
        sequences = defaultdict(list)
        for image in payload['images']:
            filename = PurePosixPath(image['file_name'])
            if filename.is_absolute() or '..' in filename.parts:
                raise ValueError(f'Invalid relative frame path: {filename}')
            sequence = image.get('sequence_name') or filename.parts[0]
            if not sequence or Path(sequence).name != sequence or sequence in ('.', '..'):
                raise ValueError(f'Invalid sequence name: {sequence}')
            sequences[sequence].append(dict(frame_id=int(image['frame_id']),
                                            path=root / source / split / str(filename),
                                            hw=(int(image['height']), int(image['width']))))
        inventories[source] = {}
        for sequence, frames in sorted(sequences.items()):
            frames.sort(key=lambda row: row['frame_id'])
            if [row['frame_id'] for row in frames] != list(range(len(frames))):
                raise ValueError(f'Non-contiguous frame IDs in {source}/{sequence}')
            if any(row['hw'] != frames[0]['hw'] for row in frames):
                raise ValueError(f'Changing image dimensions in {source}/{sequence}')
            inventories[source][sequence] = frames
    return inventories


def run_dataset(model, dataset_root, split, out, max_frames=None, size=None,
                max_shorter=800, max_longer=1440, resume_existing=True, io_workers=4):
    if max_frames is not None and max_frames < 1:
        raise ValueError('max_frames must be positive or None for full sequences')
    if io_workers < 1:
        raise ValueError('io_workers must be positive')
    inventory = sequence_inventory(dataset_root, split)
    result = Path(out) / 'result'
    # Reject stale extras instead of silently handing the evaluator a wrong sequence set.
    for source, sequences in inventory.items():
        dest = result / 'tracking' / source
        dest.mkdir(parents=True, exist_ok=True)
        for temporary in dest.glob('*.tmp'):
            if temporary.is_file():
                temporary.unlink()
        extras = {p.name for p in dest.glob('*.json')} - {name + '.json' for name in sequences}
        if extras:
            raise ValueError(f'Stale extra sequences in {dest}: {sorted(extras)}')
    report = dict(dataset_root=str(Path(dataset_root).resolve()), split=split, max_frames=max_frames,
                  complete=True, resize=dict(size=size, max_shorter=max_shorter, max_longer=max_longer),
                  thresholds=dict(det=.3, newborn=.6, identity=.2),
                  assignment_protocol=model.config.assignment_protocol, miss_tolerance=model.config.miss_tolerance, sequences={})
    for source, sequences in inventory.items():
        report['sequences'][source] = {}
        for sequence, frames in sequences.items():
            selected = frames if max_frames is None else frames[:max_frames]
            dest = result / 'tracking' / source / f'{sequence}.json'
            rows = None
            if resume_existing and dest.is_file():
                try:
                    cached = json.loads(dest.read_text())
                    if isinstance(cached, list):
                        rows = cached
                except (ValueError, UnicodeError):
                    pass  # Incomplete or corrupt results are recomputed atomically.
            reused = rows is not None
            if not reused:
                rows = run_sequence(model, [r['path'] for r in selected], frames[0]['hw'],
                                    size, max_shorter, max_longer, io_workers=io_workers)
                temporary = dest.with_suffix('.json.tmp')
                temporary.write_text(json.dumps(rows, indent=2, allow_nan=False))
                temporary.replace(dest)
            report['complete'] &= len(selected) == len(frames)
            report['sequences'][source][sequence] = dict(total_frames=len(frames),
                                                        processed_frames=len(selected), detections=len(rows), reused=reused)
    (result / 'inference_manifest.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    return result, report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--native-config')
    p.add_argument('--flow-config', help='Mode switches for native checkpoint evaluation')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--flow-checkpoint', action='store_true')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--images', help='Single LQ sequence directory')
    source.add_argument('--dataset-root', help='Benchmark root containing both CARLA sources')
    p.add_argument('--split', default='val')
    p.add_argument('--frames', type=int, default=4, help='Single-sequence smoke-test length (1..16)')
    p.add_argument('--max-frames', type=int, help='Dataset mode per-sequence cap; omit for full sequences')
    p.add_argument('--height', type=int)
    p.add_argument('--width', type=int)
    p.add_argument('--max-shorter', type=int, default=800)
    p.add_argument('--max-longer', type=int, default=1440)
    p.add_argument('--out', default='udmot/flowtraj_mot/artifacts/eval')
    p.add_argument('--device', default='cpu')
    p.add_argument('--io-workers', type=int, default=4)
    p.add_argument('--no-resume-existing', action='store_true')
    args = p.parse_args(argv)
    if (args.height is None) != (args.width is None):
        p.error('--height and --width must be supplied together')
    if args.height is not None and min(args.height, args.width) <= 0:
        p.error('Image dimensions must be positive')
    if args.max_shorter <= 0 or args.max_longer <= args.max_shorter:
        p.error('Resize bounds require 0 < max-shorter < max-longer')
    if args.max_frames is not None and (args.max_frames < 1 or not args.dataset_root):
        p.error('--max-frames must be positive and requires --dataset-root')
    if args.images and not 1 <= args.frames <= 16:
        p.error('Single-sequence smoke tests permit 1 to 16 frames')
    torch.set_num_threads(2)
    if args.flow_checkpoint:
        if args.flow_config:
            p.error('Flow checkpoint contains its own configuration')
        payload = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        native, _ = build_native(payload['native_config'])
        cfg = FlowTrajConfig(**{**payload['flow_config'], 'use_hq_teacher': False})
        model = FlowTrajMOT(native, cfg)
        state = {k: v for k, v in payload['model'].items() if not k.startswith('hq_teacher.')}
        model.load_state_dict(state, strict=True)
        del payload, state
    else:
        native, _ = build_native(load_native_config(args.native_config), args.checkpoint)
        cfg = FlowTrajConfig.from_yaml(args.flow_config) if args.flow_config else FlowTrajConfig()
        model = FlowTrajMOT(native, cfg.override(use_hq_teacher=False))
    model.to(args.device).eval()
    size = (args.height, args.width) if args.height else None
    if args.dataset_root:
        result, report = run_dataset(model, args.dataset_root, args.split, args.out, args.max_frames,
                                     size, args.max_shorter, args.max_longer,
                                     resume_existing=not args.no_resume_existing, io_workers=args.io_workers)
        print(json.dumps(dict(result_root=str(result), complete=report['complete'],
                              sequences=report['sequences']), indent=2))
        return result, report
    paths = sorted(Path(args.images).glob('*.png'))[:args.frames]
    if len(paths) != args.frames:
        raise ValueError('Not enough PNG frames')
    with Image.open(paths[0]) as im:
        hw = (im.height, im.width)
    rows = run_sequence(model, paths, hw, size, args.max_shorter, args.max_longer, io_workers=args.io_workers)
    dst = Path(args.out) / 'tracker_json' / (Path(args.images).name + '.json')
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(rows, indent=2, allow_nan=False))
    print(f'{len(paths)} frames, {len(rows)} detections, {dst}')
    return dst


if __name__ == '__main__':
    main()
