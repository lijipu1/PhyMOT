"""Prepare a scene-disjoint YOLO monitor using only sev_extrap/train.json."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from .io import atomic_json, relative_path
from .paths import ARTIFACTS, SOURCES, TRAIN_ROOT

FORBIDDEN = ('sevx_unseen', 'scene32', 'ces_v2_scene_val32')


def reject_evaluation_path(path):
    for value in (str(path), str(Path(path).resolve())):
        if any(token in value.lower() for token in FORBIDDEN):
            raise ValueError(f'Evaluation data is forbidden in YOLO training: {path}')


def scene_key(sequence):
    # All weather/severity variants of one physical scene stay together.
    if '__' not in sequence:
        raise ValueError(f'Cannot identify physical scene: {sequence}')
    return sequence.rsplit('__', 1)[0]


def normalized_label(ann, width, height):
    if ann.get('ignore', False) or ann.get('iscrowd', 0) != 0:
        return None
    category = ann['category_id']
    if category not in (1, 2, 3, 4):
        raise ValueError(f'Unknown category: {category}')
    x, y, w, h = map(float, ann['bbox'])
    area = float(ann.get('area', w * h))
    if not np.isfinite([x, y, w, h, area]).all() or min(w, h, area) <= 0:
        return None
    x1, y1 = max(0., x), max(0., y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return [int(category) - 1, (x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
            (x2 - x1) / width, (y2 - y1) / height]


def prepare_yolo_data(train_root=TRAIN_ROOT, output=ARTIFACTS / 'yolo11_dataset', stride=4):
    train_root, output = Path(train_root).absolute(), Path(output).absolute()
    reject_evaluation_path(train_root)
    if stride < 1:
        raise ValueError('stride must be positive')
    payloads, scenes, annotations = {}, {}, {}
    for source in SOURCES:
        path = train_root / source / 'annotations/train.json'
        reject_evaluation_path(path)
        data = json.loads(path.read_text())
        payloads[source] = data
        scenes[source] = sorted({scene_key(im.get('sequence_name') or im['file_name'].split('/')[0])
                                 for im in data['images']})
        if len(scenes[source]) < 2:
            raise ValueError(f'Need at least two training scenes in {source}')
        annotations[source] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    # One complete scene from each camera source, selected without reading val annotations.
    heldout = {(s, scenes[s][0]) for s in SOURCES}
    records, planned = [], []
    sequence_counts, input_counts = {}, {}
    for source, data in payloads.items():
        by_image = defaultdict(list)
        for ann in data['annotations']:
            by_image[ann['image_id']].append(ann)
        sequence_counts[source] = len({im.get('sequence_name') or im['file_name'].split('/')[0]
                                       for im in data['images']})
        input_counts[source] = len(data['images'])
        seen_ids = set()
        for im in data['images']:
            if im['id'] in seen_ids:
                raise ValueError(f'Duplicate image ID in {source}: {im["id"]}')
            seen_ids.add(im['id'])
            filename = relative_path(im['file_name'])
            seq = im.get('sequence_name') or filename.parts[0]
            if int(seq.rsplit('_', 1)[1]) not in (10, 30, 50):
                raise ValueError(f'Non-mild training sequence: {seq}')
            src = train_root / source / 'train' / filename
            reject_evaluation_path(src)
            if im['frame_id'] % stride:
                continue
            scene = scene_key(seq)
            split = 'val' if (source, scene) in heldout else 'train'
            if not src.is_file():
                raise FileNotFoundError(src)
            width, height = int(im['width']), int(im['height'])
            if min(width, height) <= 0:
                raise ValueError(f'Invalid image dimensions: {src}')
            labels = [row for ann in by_image[im['id']]
                      if (row := normalized_label(ann, width, height)) is not None]
            name = f'{source}__{im["id"]:09d}'
            image_dst = output / 'images' / split / (name + src.suffix.lower())
            label_dst = output / 'labels' / split / (name + '.txt')
            planned.append((src, image_dst, label_dst, labels))
            records.append(dict(source=source, sequence=seq, scene=scene, frame_id=int(im['frame_id']),
                                image_id=int(im['id']), original_path=str(src), split=split,
                                image=str(image_dst.relative_to(output)),
                                label=str(label_dst.relative_to(output)), objects=len(labels)))
    expected = {str(p) for _, image, label, _ in planned for p in (image, label)}
    for folder in ('images', 'labels'):
        for path in (output / folder).glob('*/*'):
            if str(path) not in expected:
                raise ValueError(f'Stale dataset entry; use a fresh output directory: {path}')
    for src, image_dst, label_dst, labels in planned:
        image_dst.parent.mkdir(parents=True, exist_ok=True)
        label_dst.parent.mkdir(parents=True, exist_ok=True)
        if image_dst.is_symlink():
            if image_dst.resolve() != src.resolve():
                raise ValueError(f'Conflicting existing symlink: {image_dst}')
        elif image_dst.exists():
            raise ValueError(f'Expected image symlink: {image_dst}')
        else:
            image_dst.symlink_to(src)
        label_dst.write_text(''.join(f'{r[0]} ' + ' '.join(f'{x:.10f}' for x in r[1:]) + '\n' for r in labels))
    config = dict(path=str(output), train='images/train', val='images/val', nc=4, names=['0', '1', '2', '3'])
    (output / 'dataset.yaml').write_text(yaml.safe_dump(config, sort_keys=False))
    manifest = dict(training_root=str(train_root), annotation_files=annotations, stride=stride,
                    input_images=input_counts, input_sequences=sequence_counts,
                    monitor_scenes=[dict(source=s, scene=c) for s, c in sorted(heldout)],
                    counts=dict(Counter(r['split'] for r in records)), images=records)
    atomic_json(output / 'manifest.json', manifest)
    return verify_yolo_data(output)


def verify_yolo_data(output):
    output = Path(output)
    config = yaml.safe_load((output / 'dataset.yaml').read_text())
    if config != dict(path=str(output.absolute()), train='images/train', val='images/val',
                      nc=4, names=['0', '1', '2', '3']):
        raise ValueError('Unexpected dataset.yaml')
    manifest = json.loads((output / 'manifest.json').read_text())
    split_scenes = defaultdict(set)
    objects = 0
    for item in manifest['images']:
        image, label = output / item['image'], output / item['label']
        reject_evaluation_path(item['original_path'])
        reject_evaluation_path(image.resolve())
        if not image.is_symlink() or not image.is_file() or image.resolve() != Path(item['original_path']).resolve():
            raise ValueError(f'Invalid training symlink: {image}')
        if item['frame_id'] % manifest['stride']:
            raise ValueError('Frame subsampling mismatch')
        split_scenes[item['split']].add((item['source'], item['scene']))
        lines = label.read_text().splitlines()
        if len(lines) != item['objects']:
            raise ValueError(f'Label count mismatch: {label}')
        for line in lines:
            values = list(map(float, line.split()))
            if (len(values) != 5 or values[0] not in (0, 1, 2, 3)
                    or not np.isfinite(values).all() or not all(0 <= x <= 1 for x in values[1:])
                    or min(values[3:]) <= 0):
                raise ValueError(f'Invalid YOLO label: {label}: {line}')
            objects += 1
    if split_scenes['train'] & split_scenes['val'] or len(split_scenes['val']) != 2:
        raise ValueError('Internal monitor must contain two disjoint training scenes')
    report = dict(input_sequences=sum(manifest['input_sequences'].values()),
                  input_images=sum(manifest['input_images'].values()), selected_images=len(manifest['images']),
                  counts=manifest['counts'], objects=objects, monitor_scenes=manifest['monitor_scenes'],
                  evaluation_path_leakage=0, dataset_yaml=str(output / 'dataset.yaml'))
    atomic_json(output / 'verification.json', report)
    return report
