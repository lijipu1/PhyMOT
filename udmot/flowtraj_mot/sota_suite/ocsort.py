"""OC-SORT with the requested GIoU first stage and class/score propagation.

The seven-state filter, freeze/unfreeze ORU and observation momentum are
upstream OC_SORT, pinned under vendor/ocsort. Upstream's first stage uses
IoU; this benchmark explicitly requests GIoU there. BYTE and OCR remain IoU.
No class gate is introduced into the original class-agnostic association.
"""
import numpy as np

from .vendor.ocsort.association import giou_batch, iou_batch, linear_assignment, speed_direction_batch
from .vendor.ocsort.ocsort import KalmanBoxTracker, k_previous_obs


def associate(dets, predictions, velocities, observations, threshold, inertia, similarity=giou_batch):
    if not len(dets) or not len(predictions):
        return np.empty((0, 2), dtype=int), np.arange(len(dets)), np.arange(len(predictions))
    overlap = similarity(dets[:, :5], predictions)
    dy, dx = speed_direction_batch(dets[:, :5], observations)
    cosine = np.clip(velocities[:, 1, None] * dx + velocities[:, 0, None] * dy, -1, 1)
    angles = (np.pi / 2 - np.abs(np.arccos(cosine))) / np.pi
    angles[observations[:, 4] < 0] = 0
    direction_cost = angles.T * inertia * dets[:, 4, None]
    eligible = (overlap > threshold).astype(int)
    if eligible.sum(1).max() == 1 and eligible.sum(0).max() == 1:
        matched = np.stack(np.where(eligible), axis=1)
    else:
        matched = linear_assignment(-(overlap + direction_cost)).reshape(-1, 2)
    matched = np.array([m for m in matched if overlap[m[0], m[1]] >= threshold], dtype=int).reshape(-1, 2)
    return matched, np.setdiff1d(np.arange(len(dets)), matched[:, 0]), np.setdiff1d(np.arange(len(predictions)), matched[:, 1])


class ClassKalmanBoxTracker(KalmanBoxTracker):
    def __init__(self, detection, delta_t):
        super().__init__(detection[:5], delta_t=delta_t)
        self.score, self.cls = float(detection[4]), int(detection[5])

    def update(self, detection):
        if detection is not None:
            self.score, self.cls = float(detection[4]), int(detection[5])
        super().update(None if detection is None else detection[:5])


class OCSort:
    def __init__(self, det_thresh=.6, low_thresh=.1, max_age=30, min_hits=2,
                 iou_threshold=.3, delta_t=3, inertia=.2, use_byte=True,
                 first_similarity='giou'):
        self.det_thresh, self.low_thresh = det_thresh, low_thresh
        self.max_age, self.min_hits = max_age, min_hits
        self.iou_threshold, self.delta_t = iou_threshold, delta_t
        self.inertia, self.use_byte = inertia, use_byte
        self.similarity = {'giou': giou_batch, 'iou': iou_batch}[first_similarity]
        self.trackers, self.frame_count = [], 0
        KalmanBoxTracker.count = 0

    def update(self, detections):
        """Nx6 [xyxy, score, class] -> Nx7 [xyxy, id, score, class]."""
        dets = np.asarray(detections, dtype=float).reshape(-1, 6)
        self.frame_count += 1
        high = dets[dets[:, 4] >= self.det_thresh]
        low = dets[(dets[:, 4] >= self.low_thresh) & (dets[:, 4] < self.det_thresh)]
        predictions, living = [], []
        for track in self.trackers:
            box = track.predict()[0]
            if np.isfinite(box).all():
                predictions.append([*box, 0.])
                living.append(track)
        self.trackers = living
        predictions = np.asarray(predictions).reshape(-1, 5)
        velocities = np.asarray([t.velocity if t.velocity is not None else [0., 0.]
                                 for t in living]).reshape(-1, 2)
        previous = np.asarray([k_previous_obs(t.observations, t.age, self.delta_t)
                               for t in living]).reshape(-1, 5)
        matches, remaining_dets, remaining_tracks = associate(
            high, predictions, velocities, previous, self.iou_threshold, self.inertia, self.similarity)
        for di, ti in matches:
            living[ti].update(high[di])
        if self.use_byte and len(low) and len(remaining_tracks):
            overlaps = iou_batch(low, predictions[remaining_tracks])
            matched_tracks = []
            if overlaps.max() > self.iou_threshold:
                for di, local_ti in linear_assignment(-overlaps):
                    if overlaps[di, local_ti] < self.iou_threshold:
                        continue
                    ti = remaining_tracks[local_ti]
                    living[ti].update(low[di])
                    matched_tracks.append(ti)
            remaining_tracks = np.setdiff1d(remaining_tracks, matched_tracks)
        # OCR uses the last real observation, never the extrapolated state.
        if len(remaining_dets) and len(remaining_tracks):
            last = np.asarray([living[ti].last_observation for ti in remaining_tracks])
            overlaps = iou_batch(high[remaining_dets], last)
            matched_dets, matched_tracks = [], []
            if overlaps.max() > self.iou_threshold:
                for local_di, local_ti in linear_assignment(-overlaps):
                    if overlaps[local_di, local_ti] < self.iou_threshold:
                        continue
                    di, ti = remaining_dets[local_di], remaining_tracks[local_ti]
                    living[ti].update(high[di])
                    matched_dets.append(di)
                    matched_tracks.append(ti)
            remaining_dets = np.setdiff1d(remaining_dets, matched_dets)
            remaining_tracks = np.setdiff1d(remaining_tracks, matched_tracks)
        for ti in remaining_tracks:
            living[ti].update(None)  # Essential: freeze ORU at the first miss.
        for di in remaining_dets:
            living.append(ClassKalmanBoxTracker(high[di], self.delta_t))
        rows = []
        for track in reversed(living):
            box = track.get_state()[0] if track.last_observation.sum() < 0 else track.last_observation[:4]
            if track.time_since_update < 1 and (track.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                rows.append([*box, track.id + 1, track.score, track.cls])
        self.trackers = [t for t in living if t.time_since_update <= self.max_age]
        return np.asarray(rows).reshape(-1, 7)
