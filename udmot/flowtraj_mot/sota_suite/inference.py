"""Per-sequence inference; each worker owns one model and one visible device."""
import hashlib
from pathlib import Path

import numpy as np

from .io import atomic_json, load_cache, save_cache, validate_rows
from .paths import CHECKPOINT, native_import_paths


def pilot_transform():
    import torch
    from torchvision.transforms import v2
    return v2.Compose([v2.Resize(size=800, max_size=1440), v2.ToImage(),
                       v2.ToDtype(torch.float32, scale=True),
                       v2.Normalize(mean=[.485, .456, .406], std=[.229, .224, .225])])


def pilot_size(hw):
    h, w = hw
    short, long = sorted((h, w))
    new_short, new_long = 800, int(800 * long / short)
    if new_long > 1440:
        new_short, new_long = int(1440 * new_short / new_long), 1440
    return (new_short, new_long) if h <= w else (new_long, new_short)


def decode_detr(output, hw):
    """No NMS, top-k truncation or class remapping before the tracker."""
    scores, labels = output['pred_logits'][0].sigmoid().max(-1)
    normalized = output['pred_boxes'][0]
    boxes = normalized.clone()
    boxes[:, :2] = normalized[:, :2] - normalized[:, 2:] / 2
    boxes[:, 2:] = normalized[:, :2] + normalized[:, 2:] / 2
    h, w = hw
    boxes *= boxes.new_tensor([w, h, w, h])
    keep = (scores >= .05) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return dict(boxes_xyxy=boxes[keep].detach().cpu().numpy(),
                scores=scores[keep].detach().cpu().numpy(), labels=labels[keep].detach().cpu().numpy())


def extract_sequences(jobs, artifacts, device, checkpoint=CHECKPOINT):
    import torch
    from PIL import Image
    native_import_paths()
    from udmot.flowtraj_mot.native import build_native, load_native_config
    from udmot.flowtraj_mot.model import as_nested
    torch.set_num_threads(2)
    native, _ = build_native(load_native_config(), checkpoint)
    native.to(device).requires_grad_(False).eval()
    transform = pilot_transform()
    for job in jobs:
        frames = []
        with torch.inference_mode():
            for frame in job['frames']:
                with Image.open(frame['path']) as image:
                    rgb = image.convert('RGB')
                    if (rgb.height, rgb.width) != tuple(frame['hw']):
                        raise ValueError(f'Image metadata mismatch: {frame["path"]}')
                    tensor = transform(rgb).to(device)
                output = native(part='detr', frames=as_nested(tensor))
                frames.append(dict(frame_id=frame['frame_id'], hw=frame['hw'], **decode_detr(output, frame['hw'])))
        save_cache(Path(artifacts) / 'detr_cache' / job['dataset'] / job['source'] / (job['sequence'] + '.npz'), frames)
        print(f'cached {job["dataset"]}/{job["source"]}/{job["sequence"]}', flush=True)


def track_cached_sequence(task):
    from .trackers import make_tracker
    job, artifacts, baseline = task
    frames = load_cache(Path(artifacts) / 'detr_cache' / job['dataset'] / job['source'] / (job['sequence'] + '.npz'), job['frames'])
    tracker = make_tracker(baseline)
    rows = []
    for f in frames:
        rows.extend(tracker.update(f['frame_id'], f['boxes_xyxy'], f['scores'], f['labels']))
    write_sequence(artifacts, baseline, job, rows)
    return dict(source=job['source'], sequence=job['sequence'], frames=len(frames), rows=len(rows))


def write_sequence(artifacts, baseline, job, rows):
    validate_rows(rows, len(job['frames']))
    target = Path(artifacts) / baseline / job['dataset'] / 'result/tracking' / job['source'] / (job['sequence'] + '.json')
    atomic_json(target, rows)


def yolo_sequences(jobs, artifacts, device, weights):
    from ultralytics import YOLO
    from .trackers import ByteTrack
    model = YOLO(str(weights))
    for job in jobs:
        tracker, rows = ByteTrack(), []
        for f in job['frames']:
            result = model.predict(f['path'], conf=.1, imgsz=960, verbose=False, device=device)[0]
            boxes = result.boxes.cpu().numpy()
            rows.extend(tracker.update(f['frame_id'], boxes.xyxy, boxes.conf, boxes.cls))
        write_sequence(artifacts, 'yolo11_bytetrack', job, rows)
        print(f'tracked YOLO {job["dataset"]}/{job["sequence"]}', flush=True)


def restore_sequences(jobs, artifacts, device, checkpoint=CHECKPOINT,
                      batch_size=4, max_long_edge=768, precision='fp32', seed=42):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision.transforms.functional import normalize
    from .restoration import build_restorer, restore_batch
    native_import_paths()
    from udmot.flowtraj_mot.stage1_runner import load_evaluation_model
    from udmot.flowtraj_mot.tracker import FlowTrajRuntimeTracker
    torch.set_num_threads(2)
    restorer = build_restorer(device=device)
    model = load_evaluation_model(str(checkpoint), device)
    if any(getattr(model.config, key) != 'off' for key in ('clfr_mode', 'tpsft_mode', 'pcdev_mode')):
        raise ValueError('Restore-then-track requires the pure native ctrl arm')
    for job in jobs:
        # Stable across shard counts. Batch-size changes still change random-number ordering.
        sequence_seed = int.from_bytes(hashlib.sha256(f'{seed}/{job["dataset"]}/{job["source"]}/{job["sequence"]}'.encode()).digest()[:4], 'little')
        torch.manual_seed(sequence_seed)
        tracker = FlowTrajRuntimeTracker(model, job['frames'][0]['hw'])
        for start in range(0, len(job['frames']), batch_size):
            selected = job['frames'][start:start + batch_size]
            images = []
            for f in selected:
                with Image.open(f['path']) as im:
                    images.append(im.convert('RGB'))
            restored = restore_batch(restorer, images, device, max_long_edge, precision)
            # Restore independently in a batch; native MOTIP advances strictly one frame at a time.
            restored = F.interpolate(restored, pilot_size(selected[0]['hw']), mode='bilinear',
                                     align_corners=False, antialias=True)
            for image in restored:
                tracker.update(normalize(image, [.485, .456, .406], [.229, .224, .225]))
        write_sequence(artifacts, 'unirestore_motip', job, tracker.tracker_json)
        print(f'tracked UniRestore {job["dataset"]}/{job["sequence"]}', flush=True)
