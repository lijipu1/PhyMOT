"""Official UA-DETRAC XML parser, zero-leakage weather split, and paired clip dataset."""
from __future__ import annotations

import json
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from ..data_paired import step_seed
from .degradation import synthesize_roadside_degradation

# Map merged single-class 'vehicle' (car/bus/van/others) to pretrained CARLA 'car' class index (1)
# so pretrained Deformable-DETR classifier weights transfer smoothly from Step 0.
VEHICLE_LABEL_IDX = 1

# Official UA-DETRAC-test 40-sequence difficulty sets (Easy / Medium / Hard) from UA-DETRAC benchmark paper.
# If DETRAC-MOT-toolkit provides authoritative sequence lists on disk, parse_official_difficulty_lists()
# overrides/augments these automatically.
OFFICIAL_TEST_HARD_FALLBACK = {
    'MVI_39031', 'MVI_39051', 'MVI_39211', 'MVI_39271', 'MVI_39311',
    'MVI_39361', 'MVI_39371', 'MVI_39401', 'MVI_39501', 'MVI_39511',
}


def find_detrac_dirs(root: Path | str):
    """Auto-locate DETRAC-Images, Train XML, Test XML, and MOT-toolkit directories under `root`."""
    root = Path(root).resolve()

    def _find_dir(name, marker_glob):
        candidates = []
        for p in root.rglob(name):
            if p.is_dir() and any(p.glob(marker_glob)):
                candidates.append(p)
        if not candidates:
            # Fallback: deepest dir containing marker_glob with name in path
            for p in root.rglob(marker_glob):
                if name.lower() in str(p.parent).lower():
                    candidates.append(p.parent)
                    break
        if not candidates:
            raise FileNotFoundError(f'Could not locate {name} ({marker_glob}) under {root}')
        # Prefer the innermost directory directly containing the targets
        candidates.sort(key=lambda d: len(d.parts), reverse=True)
        return candidates[0]

    train_xml = _find_dir('DETRAC-Train-Annotations-XML', 'MVI_*.xml')
    test_xml = _find_dir('DETRAC-Test-Annotations-XML', 'MVI_*.xml')
    images_dir = _find_dir('DETRAC-Images', 'MVI_*')
    toolkit_candidates = [p for p in root.rglob('DETRAC-MOT-toolkit') if p.is_dir()]
    toolkit_candidates.sort(key=lambda d: len(d.parts), reverse=True)
    toolkit_dir = toolkit_candidates[0] if toolkit_candidates else None
    return dict(
        root=root,
        images_dir=images_dir,
        train_xml=train_xml,
        test_xml=test_xml,
        toolkit_dir=toolkit_dir,
    )


def parse_official_difficulty_lists(toolkit_dir: Path | None) -> dict[str, str]:
    """Parse official UA-DETRAC tracking difficulty lists from DETRAC-MOT-toolkit.

    Official DETRAC-MOT-toolkit partitions the 40 test sequences into:
      - testlist-trk-beginner.txt    (10 sequences -> Easy)
      - testlist-trk-experienced.txt (30 sequences -> Experienced / Hard-tier)
    """
    mapping: dict[str, str] = {}
    if toolkit_dir is None or not Path(toolkit_dir).is_dir():
        return mapping
    for fname, label in [('testlist-trk-beginner.txt', 'Easy'),
                         ('testlist-trk-experienced.txt', 'Hard')]:
        for path in Path(toolkit_dir).rglob(fname):
            if path.is_file():
                for seq in re.findall(r'MVI_\d+', path.read_text(errors='ignore')):
                    mapping[seq] = label
    return mapping


def parse_detrac_xml(xml_path: Path, seq_img_dir: Path, difficulty: str = 'Unknown') -> dict:
    """Parse one official UA-DETRAC XML annotation file.

    Merges car/bus/van/others into a single 'vehicle' class (label=VEHICLE_LABEL_IDX).
    Preserves official weather attribute, camera state, ignored_region boxes (xyxy),
    and dense frame-by-frame annotations aligned to sorted image files.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    seq_name = root.attrib.get('name') or xml_path.stem

    attr_el = root.find('sequence_attribute')
    weather_raw = 'unknown'
    cam_state = 'unknown'
    if attr_el is not None:
        # Official XML uses typo 'sence_weather' in many files!
        weather_raw = (attr_el.attrib.get('sence_weather')
                       or attr_el.attrib.get('scene_weather')
                       or attr_el.attrib.get('weather')
                       or 'unknown').strip().lower()
        cam_state = attr_el.attrib.get('camera_state', 'unknown').strip().lower()

    # Normalize weather name to Sunny / Cloudy / Rainy / Night
    weather_map = {
        'sunny': 'Sunny',
        'cloudy': 'Cloudy',
        'rainy': 'Rainy',
        'night': 'Night',
    }
    weather = weather_map.get(weather_raw, weather_raw.capitalize())

    # Parse ignored_region boxes -> absolute xyxy
    ignored_boxes = []
    ign_el = root.find('ignored_region')
    if ign_el is not None:
        for box_el in ign_el.findall('box'):
            left = float(box_el.attrib['left'])
            top = float(box_el.attrib['top'])
            w = float(box_el.attrib['width'])
            h = float(box_el.attrib['height'])
            if w > 0 and h > 0:
                ignored_boxes.append([left, top, left + w, top + h])

    # Enumerate frame images (UA-DETRAC uses img00001.jpg ... img01400.jpg)
    img_files = sorted(seq_img_dir.glob('*.jpg'))
    if not img_files:
        img_files = sorted(seq_img_dir.glob('*.png'))
    if not img_files:
        raise FileNotFoundError(f'No frame images found in {seq_img_dir}')

    with Image.open(img_files[0]) as im:
        width, height = im.size

    # Map 1-based XML frame num -> 0-based frame index
    num_to_idx = {}
    for idx, p in enumerate(img_files):
        m = re.search(r'(\d+)$', p.stem)
        fnum = int(m.group(1)) if m else (idx + 1)
        num_to_idx[fnum] = idx

    frames = [dict(boxes=[], ids=[], raw_types=[]) for _ in range(len(img_files))]
    max_simultaneous = 0
    total_boxes = 0
    for frame_el in root.findall('frame'):
        fnum = int(frame_el.attrib['num'])
        idx = num_to_idx.get(fnum)
        if idx is None:
            continue
        tlist = frame_el.find('target_list')
        if tlist is None:
            continue
        f_boxes, f_ids, f_types = [], [], []
        for target in tlist.findall('target'):
            tid = int(target.attrib['id'])
            box_el = target.find('box')
            if box_el is None:
                continue
            left = float(box_el.attrib['left'])
            top = float(box_el.attrib['top'])
            bw = float(box_el.attrib['width'])
            bh = float(box_el.attrib['height'])
            if bw <= 0 or bh <= 0:
                continue
            # Clamp to image bounds
            x1 = max(0.0, min(float(width), left))
            y1 = max(0.0, min(float(height), top))
            x2 = max(0.0, min(float(width), left + bw))
            y2 = max(0.0, min(float(height), top + bh))
            if x2 - x1 <= 1.0 or y2 - y1 <= 1.0:
                continue
            attr = target.find('attribute')
            vtype = attr.attrib.get('vehicle_type', 'car').lower() if attr is not None else 'car'
            f_boxes.append([x1, y1, x2 - x1, y2 - y1])  # xywh
            f_ids.append(tid)
            f_types.append(vtype)
        frames[idx] = dict(boxes=f_boxes, ids=f_ids, raw_types=f_types)
        max_simultaneous = max(max_simultaneous, len(f_boxes))
        total_boxes += len(f_boxes)

    return dict(
        sequence=seq_name,
        weather=weather,
        camera_state=cam_state,
        difficulty=difficulty,
        width=width,
        height=height,
        num_frames=len(img_files),
        image_paths=[str(p) for p in img_files],
        ignored_boxes=ignored_boxes,  # list of [x1, y1, x2, y2]
        frames=frames,
        max_simultaneous=max_simultaneous,
        total_boxes=total_boxes,
    )


def load_ua_detrac_splits(root: Path | str):
    """Load official train (60 seqs) and test (40 seqs) metadata and enforce zero-leakage split.

    Train split strictly keeps ONLY `Sunny` and `Cloudy` sequences from `UA-DETRAC-train`.
    Test split keeps ALL 40 official `UA-DETRAC-test` sequences.
    """
    dirs = find_detrac_dirs(root)
    diff_map = parse_official_difficulty_lists(dirs['toolkit_dir'])

    def _load_set(xml_dir: Path, is_test: bool):
        seqs = []
        for xml_path in sorted(xml_dir.glob('MVI_*.xml')):
            seq_name = xml_path.stem
            img_dir = dirs['images_dir'] / seq_name
            if not img_dir.is_dir():
                # Some archives flatten or nest MVI dirs
                found = list(dirs['images_dir'].rglob(seq_name))
                found = [p for p in found if p.is_dir()]
                if not found:
                    raise FileNotFoundError(f'Missing image folder for {seq_name} under {dirs["images_dir"]}')
                img_dir = found[0]
            diff = diff_map.get(seq_name, 'Unknown')
            if is_test and diff == 'Unknown' and seq_name in OFFICIAL_TEST_HARD_FALLBACK:
                diff = 'Hard'
            seqs.append(parse_detrac_xml(xml_path, img_dir, difficulty=diff))
        return seqs

    all_train = _load_set(dirs['train_xml'], is_test=False)
    all_test = _load_set(dirs['test_xml'], is_test=True)

    # If official difficulty list wasn't present in toolkit, mark top-25% densest test seqs as Hard
    if not any(s['difficulty'] == 'Hard' for s in all_test):
        ranked = sorted(all_test, key=lambda s: s['total_boxes'] / max(1, s['num_frames']), reverse=True)
        for s in ranked[: max(1, len(ranked) // 4)]:
            s['difficulty'] = 'Hard'

    # STRICT ZERO-LEAKAGE FILTER: only Sunny and Cloudy in train!
    train_clean = [s for s in all_train if s['weather'] in ('Sunny', 'Cloudy')]
    train_excluded = [s for s in all_train if s['weather'] not in ('Sunny', 'Cloudy')]

    # Hard assertions against leakage
    assert len(train_clean) > 0, 'No Sunny/Cloudy sequences found in UA-DETRAC-train'
    assert all(s['weather'] in ('Sunny', 'Cloudy') for s in train_clean), 'Weather leakage in train split!'
    train_names = {s['sequence'] for s in train_clean}
    test_names = {s['sequence'] for s in all_test}
    assert train_names.isdisjoint(test_names), f'Sequence overlap between train and test: {train_names & test_names}'

    return dict(
        dirs=dirs,
        train_clean=train_clean,
        train_excluded=train_excluded,
        test_all=all_test,
        difficulty_source='toolkit' if diff_map else 'density_fallback',
    )


def build_ignored_mask(ignored_boxes, orig_hw, geom, out_hw):
    """Transform sequence ignored_region xyxy boxes through crop/flip/resize into boolean mask (H, W).

    True = ignored pixel, False = valid road pixel.
    Used ONLY during training (never during blind inference!).
    """
    oh, ow = out_hw
    mask = torch.zeros((oh, ow), dtype=torch.bool)
    if not ignored_boxes:
        return mask
    top, left, ch, cw, flip = geom['top'], geom['left'], geom['height'], geom['width'], geom['flip']
    sx, sy = ow / float(cw), oh / float(ch)
    for x1, y1, x2, y2 in ignored_boxes:
        cx1 = max(0.0, min(float(cw), x1 - left))
        cy1 = max(0.0, min(float(ch), y1 - top))
        cx2 = max(0.0, min(float(cw), x2 - left))
        cy2 = max(0.0, min(float(ch), y2 - top))
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        if flip:
            cx1, cx2 = cw - cx2, cw - cx1
        ix1 = max(0, min(ow, int(round(cx1 * sx))))
        iy1 = max(0, min(oh, int(round(cy1 * sy))))
        ix2 = max(0, min(ow, int(round(cx2 * sx))))
        iy2 = max(0, min(oh, int(round(cy2 * sy))))
        if ix2 > ix1 and iy2 > iy1:
            mask[iy1:iy2, ix1:ix2] = True
    return mask


class PairedUADetracDataset(Dataset):
    """Sunny/Cloudy real UA-DETRAC clip dataset with deterministic online physics degradation.

    Every clip yields:
      - lq: (T, 3, H, W) ImageNet-normalized degraded (or clean identity) real clip
      - hq: (T, 3, H, W) ImageNet-normalized clean real Sunny/Cloudy anchor clip
      - targets: list of T dicts(boxes=cxcywh_norm, labels=VEHICLE_LABEL_IDX, ids=track_id)
      - anchor_is_hq: list[bool] — True ONLY when lq != hq (so clean identity pairs drive
        alpha -> 0 cleanly via target_alpha=0 without triggering rank margin penalty!)
      - is_clean_identity: bool
      - ignored_mask: (H, W) bool (True inside ignored_region) for training-time loss masking
    """
    def __init__(self, sequences: list[dict], clip_length: int = 8, frame_interval: int = 3,
                 stride: int = 8, short_sizes=(512, 576, 640, 688, 736), max_size: int = 1312,
                 flip_prob: float = 0.5, crop_fraction=(0.72, 1.0),
                 clean_prob: float = 0.40, extrap_prob: float = 0.45):
        self.sequences = sequences
        self.clip_length = clip_length
        self.frame_interval = frame_interval
        self.span = (clip_length - 1) * frame_interval + 1
        self.short_sizes = tuple(short_sizes)
        self.max_size = max_size
        self.flip_prob = flip_prob
        self.crop_fraction = crop_fraction
        self.clean_prob = clean_prob
        self.extrap_prob = extrap_prob

        self.index = []
        for s_idx, seq in enumerate(sequences):
            if seq['num_frames'] < self.span:
                continue
            for start in range(0, seq['num_frames'] - self.span + 1, stride):
                # Keep clips that contain at least 1 vehicle in at least half the frames
                indices = list(range(start, start + self.span, frame_interval))
                non_empty = sum(1 for i in indices if len(seq['frames'][i]['boxes']) > 0)
                if non_empty >= max(1, clip_length // 2):
                    self.index.append((s_idx, start))
        if not self.index:
            raise ValueError('No valid training clips constructed from UA-DETRAC Sunny/Cloudy sequences')

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        return self.get_clip(index)

    def get_clip(self, index, rng=None, generator=None):
        rng = random.Random(index) if rng is None else rng
        if generator is None:
            generator = torch.Generator(device='cpu').manual_seed(index + 17)
        s_idx, start = self.index[index]
        seq = self.sequences[s_idx]
        indices = list(range(start, start + self.span, self.frame_interval))

        imgs = []
        for i in indices:
            with Image.open(seq['image_paths'][i]) as im:
                imgs.append(im.convert('RGB'))
        w, h = imgs[0].size

        f = rng.uniform(*self.crop_fraction)
        ch, cw = max(1, round(h * f)), max(1, round(w * f))
        geom = dict(top=rng.randint(0, h - ch), left=rng.randint(0, w - cw),
                    height=ch, width=cw, flip=rng.random() < self.flip_prob)

        short = rng.choice(self.short_sizes)
        short = min(short, int(self.max_size * min(ch, cw) / max(ch, cw)))
        size = ((short, int(short * cw / ch)) if ch <= cw else (int(short * ch / cw), short))
        geom['resize_hw'] = list(size)

        hq_list = []
        for im in imgs:
            im = TF.crop(im, geom['top'], geom['left'], geom['height'], geom['width'])
            if geom['flip']:
                im = TF.hflip(im)
            im = TF.resize(im, list(size))
            hq_list.append(TF.to_tensor(im))
        hq_srgb = torch.stack(hq_list)  # (T, 3, H, W) in [0, 1]

        lq_srgb, deg_meta = synthesize_roadside_degradation(
            hq_srgb, generator, clean_prob=self.clean_prob, extrap_prob=self.extrap_prob
        )

        lq = TF.normalize(lq_srgb, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        hq = TF.normalize(hq_srgb, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

        # Build normalized cxcywh targets
        targets = []
        for i in indices:
            fr = seq['frames'][i]
            if fr['boxes']:
                box = torch.tensor(fr['boxes'], dtype=torch.float32)  # xywh
                ids = torch.tensor(fr['ids'], dtype=torch.int64)
                box[:, 2:] += box[:, :2]  # xyxy
                box -= box.new_tensor([geom['left'], geom['top'], geom['left'], geom['top']])
                box[:, 0::2].clamp_(0.0, float(geom['width']))
                box[:, 1::2].clamp_(0.0, float(geom['height']))
                keep = ((box[:, 2] - box[:, 0]) > 2.0) & ((box[:, 3] - box[:, 1]) > 2.0)
                box = box[keep]
                ids = ids[keep]
                if geom['flip'] and len(box):
                    box[:, [0, 2]] = float(geom['width']) - box[:, [2, 0]]
                if len(box):
                    cxcywh = torch.cat([(box[:, :2] + box[:, 2:]) / 2.0, box[:, 2:] - box[:, :2]], dim=-1)
                    cxcywh /= cxcywh.new_tensor([geom['width'], geom['height'], geom['width'], geom['height']])
                else:
                    cxcywh = torch.zeros((0, 4), dtype=torch.float32)
                labels = torch.full((len(cxcywh),), VEHICLE_LABEL_IDX, dtype=torch.int64)
            else:
                cxcywh = torch.zeros((0, 4), dtype=torch.float32)
                labels = torch.zeros((0,), dtype=torch.int64)
                ids = torch.zeros((0,), dtype=torch.int64)
            targets.append(dict(boxes=cxcywh, labels=labels, ids=ids))

        ignored_mask = build_ignored_mask(seq['ignored_boxes'], (h, w), geom, size)
        is_clean = bool(deg_meta['is_clean_identity'])
        # Clean identity pairs pass anchor_is_hq=False to skip rank margin (alpha_hq - alpha + 0.05)
        # while still supervising target_alpha = 0 and map = 0 directly!
        anchor_flags = [not is_clean] * len(indices)

        return dict(
            lq=lq,
            hq=hq,
            targets=targets,
            geometry=geom,
            ignored_mask=ignored_mask,
            anchor_is_hq=anchor_flags,
            is_clean_identity=is_clean,
            degradation_mode=deg_meta['mode'],
            extrapolation_k=deg_meta['extrapolation_k'],
            sequence=seq['sequence'],
            weather=seq['weather'],
            start=start,
            frame_indices=indices,
            frame_interval=self.frame_interval,
        )
