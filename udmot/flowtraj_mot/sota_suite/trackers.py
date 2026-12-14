"""Thin adapters around official tracking implementations."""
import importlib
import importlib.util
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .io import detections, tracking_row
from .paths import UCMC_ROOT


class DetectionResults:
    """Exact NumPy results protocol consumed by Ultralytics 8.4.115."""
    def __init__(self, boxes, scores, labels):
        self.xyxy, self.conf, self.cls = detections(boxes, scores, labels)

    @property
    def xywh(self):
        result = self.xyxy.copy()
        result[:, :2] = (self.xyxy[:, :2] + self.xyxy[:, 2:]) / 2
        result[:, 2:] -= self.xyxy[:, :2]
        return result

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, index):
        return DetectionResults(self.xyxy[index], self.conf[index], self.cls[index])


class ByteTrack:
    def __init__(self, frame_rate=10):
        from ultralytics.trackers.byte_tracker import BYTETracker
        args = SimpleNamespace(track_high_thresh=.6, track_low_thresh=.1,
                               new_track_thresh=.6, track_buffer=30, match_thresh=.8, fuse_score=True)
        if 'frame_rate' in inspect.signature(BYTETracker).parameters:
            self.tracker = BYTETracker(args, frame_rate=frame_rate)
        else:
            self.tracker = BYTETracker(args)
            # 8.4.115 removed frame_rate and now uses the raw buffer as frames.
            # Reproduce canonical BYTETracker(args, frame_rate=10) semantics.
            self.tracker.max_frames_lost = int(frame_rate / 30. * args.track_buffer)

    def update(self, frame_id, boxes, scores, labels):
        output = self.tracker.update(DetectionResults(boxes, scores, labels))
        # Official output: x1 y1 x2 y2 track_id score cls detection_index.
        return [tracking_row(frame_id, row[4], row[:4], row[5], row[6]) for row in output]


class OCSortTracker:
    def __init__(self):
        from .ocsort import OCSort
        self.tracker = OCSort()

    def update(self, frame_id, boxes, scores, labels):
        boxes, scores, labels = detections(boxes, scores, labels)
        output = self.tracker.update(np.column_stack((boxes, scores, labels)))
        return [tracking_row(frame_id, row[4], row[:4], row[5], row[6]) for row in output]


def load_ucmc_modules(root=UCMC_ROOT):
    """Load the external repo under a private namespace, avoiding 'tracker' collisions."""
    root = Path(root).resolve()
    if not (root / 'tracker/ucmc.py').is_file():
        raise FileNotFoundError(root / 'tracker/ucmc.py')
    import hashlib
    name = '_sota_ucmc_' + hashlib.sha256(str(root).encode()).hexdigest()[:12]
    if name not in sys.modules:
        spec = importlib.util.spec_from_loader(name, loader=None, is_package=True)
        module = importlib.util.module_from_spec(spec)
        module.__path__ = [str(root)]
        sys.modules[name] = module
    return tuple(importlib.import_module(name + suffix) for suffix in
                 ('.tracker.ucmc', '.tracker.kalman', '.detector.mapper', '.detector.detector'))


class UCMCTracker:
    def __init__(self, root=UCMC_ROOT, camera=None):
        ucmc, kalman, mapper, detector = load_ucmc_modules(root)
        camera = Path(camera) if camera else Path(root) / 'demo/cam_para.txt'
        if not camera.is_file():
            raise FileNotFoundError(camera)
        self.mapper = mapper.Mapper(str(camera), 'MOT')
        if not self.mapper.is_ok:
            raise ValueError(f'Invalid UCMC calibration: {camera}')
        self.Detection = detector.Detection
        kalman.KalmanTracker.count = 1  # Official IDs start at one; reset per sequence.
        self.tracker = ucmc.UCMCTrack(a1=100., a2=100., wx=5., wy=5., vmax=10.,
                                     max_age=30, fps=10., dataset='MOT', high_score=.6, use_cmc=False)

    def update(self, frame_id, boxes, scores, labels):
        boxes, scores, labels = detections(boxes, scores, labels)
        dets = []
        for i, (box, score, cls) in enumerate(zip(boxes, scores, labels)):
            if score < .1:
                continue
            x1, y1, x2, y2 = map(float, box)
            det = self.Detection(i, x1, y1, x2 - x1, y2 - y1, float(score), int(cls))
            det.y, det.R = self.mapper.mapto(det.get_box())
            if not np.isfinite(det.y).all() or not np.isfinite(det.R).all():
                raise ValueError('UCMC projection is singular at this detection')
            dets.append(det)
        self.tracker.update(dets, int(frame_id))
        return [tracking_row(frame_id, d.track_id,
                             [d.bb_left, d.bb_top, d.bb_left + d.bb_width, d.bb_top + d.bb_height],
                             d.conf, d.det_class) for d in dets if d.track_id > 0]


def make_tracker(baseline):
    return {'detr_bytetrack': ByteTrack, 'detr_ocsort': OCSortTracker,
            'detr_ucmctrack': UCMCTracker, 'yolo11_bytetrack': ByteTrack}[baseline]()
