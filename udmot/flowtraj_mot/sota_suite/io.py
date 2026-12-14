"""Strict benchmark inventory, detection cache, and atomic result IO."""
import json
import os
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

from .paths import SOURCES


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def relative_path(value):
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or not path.parts:
        raise ValueError(f'Invalid relative path: {value}')
    return path


def sequence_inventory(root, split='val'):
    root = Path(root)
    sequences = []
    for source in SOURCES:
        payload = json.loads((root / source / 'annotations' / f'{split}.json').read_text())
        grouped = defaultdict(list)
        for image in payload['images']:
            filename = relative_path(image['file_name'])
            seq = image.get('sequence_name') or filename.parts[0]
            if seq in ('.', '..') or Path(seq).name != seq:
                raise ValueError(f'Invalid sequence: {seq}')
            grouped[seq].append(dict(frame_id=int(image['frame_id']),
                                     path=str(root / source / split / filename),
                                     hw=(int(image['height']), int(image['width']))))
        for seq, frames in sorted(grouped.items()):
            frames.sort(key=lambda f: f['frame_id'])
            if [f['frame_id'] for f in frames] != list(range(len(frames))):
                raise ValueError(f'Non-contiguous frame IDs: {source}/{seq}')
            if any(f['hw'] != frames[0]['hw'] or min(f['hw']) <= 0 for f in frames):
                raise ValueError(f'Invalid/changing resolution: {source}/{seq}')
            sequences.append(dict(source=source, sequence=seq, frames=frames))
    return sequences


def detections(boxes, scores, labels):
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if not (len(boxes) == len(scores) == len(labels)):
        raise ValueError('Detection column lengths differ')
    if (not np.isfinite(boxes).all() or not np.isfinite(scores).all()
            or not np.isfinite(labels).all() or (scores < 0).any() or (scores > 1).any()
            or (labels != labels.astype(int)).any() or (labels < 0).any() or (labels > 3).any()
            or (boxes[:, 2:] <= boxes[:, :2]).any()):
        raise ValueError('Invalid detection geometry, confidence, or class')
    return boxes, scores, labels.astype(np.int64)


def tracking_row(frame_id, track_id, box, score, label):
    x1, y1, x2, y2 = map(float, box)
    return dict(frame_id=int(frame_id), track_id=int(track_id), category_id=int(label) + 1,
                bbox_xywh=[x1, y1, x2 - x1, y2 - y1], score=float(score))


def validate_rows(rows, frame_count):
    seen = set()
    for row in rows:
        if set(row) != {'frame_id', 'track_id', 'category_id', 'bbox_xywh', 'score'}:
            raise ValueError('Unexpected tracking JSON schema')
        key = (row['frame_id'], row['track_id'])
        if (any(type(row[k]) is not int for k in ('frame_id', 'track_id', 'category_id'))
                or key in seen or not 0 <= row['frame_id'] < frame_count or row['track_id'] < 0
                or not 1 <= row['category_id'] <= 4):
            raise ValueError(f'Invalid/duplicate tracking identity: {key}')
        box = row['bbox_xywh']
        if (len(box) != 4 or not np.isfinite(box).all() or min(box[2:]) <= 0
                or not np.isfinite(row['score']) or not 0 <= row['score'] <= 1):
            raise ValueError(f'Invalid tracking geometry/confidence: {row}')
        seen.add(key)


def save_cache(path, frames):
    """Flat detection arrays plus offsets retain frames with zero detections.

    frame_ids is the complete T-vector; offsets is T+1; hw is T x 2.
    Arrays contain no pickles or padded detections.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = [detections(f['boxes_xyxy'], f['scores'], f['labels']) for f in frames]
    offsets = np.r_[0, np.cumsum([len(c[0]) for c in columns])].astype(np.int64)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('wb') as handle:
        np.savez_compressed(handle, frame_ids=np.array([f['frame_id'] for f in frames], dtype=np.int64),
                            boxes_xyxy=np.concatenate([c[0] for c in columns]),
                            scores=np.concatenate([c[1] for c in columns]),
                            labels=np.concatenate([c[2] for c in columns]), offsets=offsets,
                            hw=np.array([f['hw'] for f in frames], dtype=np.int64))
    temporary.replace(path)


def load_cache(path, expected_frames=None):
    with np.load(path, allow_pickle=False) as data:
        ids, hw, offsets = data['frame_ids'], data['hw'], data['offsets']
        boxes, scores, labels = detections(data['boxes_xyxy'], data['scores'], data['labels'])
        if (ids.dtype.kind not in 'iu' or not np.array_equal(ids, np.arange(len(ids)))
                or hw.shape != (len(ids), 2) or (hw <= 0).any()
                or offsets.dtype.kind not in 'iu' or offsets.shape != (len(ids) + 1,)
                or offsets[0] != 0 or offsets[-1] != len(boxes) or (np.diff(offsets) < 0).any()):
            raise ValueError(f'Corrupt cache: {path}')
        if expected_frames is not None and (len(ids) != len(expected_frames)
                or any(tuple(hw[i]) != tuple(f['hw']) or ids[i] != f['frame_id']
                       for i, f in enumerate(expected_frames))):
            raise ValueError(f'Cache/inventory mismatch: {path}')
        return [dict(frame_id=int(fid), hw=tuple(hw[i]), boxes_xyxy=boxes[offsets[i]:offsets[i+1]],
                     scores=scores[offsets[i]:offsets[i+1]], labels=labels[offsets[i]:offsets[i+1]])
                for i, fid in enumerate(ids)]
