"""Lightweight pure-NumPy/SciPy ByteTrack MOT tracker (<0.5 ms CPU, zero GPU).

Follows ECCV 2022 ByteTrack two-stage IoU association:
  1. Match high-confidence detections to existing active/lost tracks.
  2. Match remaining low-confidence detections (0.15..0.45) to unmatched active tracks,
     preserving lock across partial tree occlusions.
"""

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute IoU matrix between two [N, 4] / [M, 4] arrays in (x1, y1, x2, y2) format."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    xx1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    yy1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xx2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    yy2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    inter = w * h
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter + 1e-6
    return inter / union


@dataclass
class Track:
    """Single tracked pedestrian bounding box with exponentially smoothed corner velocity."""
    track_id: int
    xyxy: np.ndarray
    score: float
    vel: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    hits: int = 1
    age: int = 0
    time_since_update: int = 0
    confirmed: bool = True

    def predict(self) -> None:
        """Advance bounding box by damped velocity and increment unmatched age."""
        self.xyxy = self.xyxy + self.vel
        self.age += 1
        self.time_since_update += 1
        self.vel *= 0.85

    def update(self, xyxy: np.ndarray, score: float) -> None:
        """Associate a new detection box, blending its displacement into velocity."""
        delta = xyxy - self.xyxy
        self.vel = 0.5 * self.vel + 0.5 * delta
        self.xyxy = xyxy.copy()
        self.score = float(score)
        self.hits += 1
        self.time_since_update = 0
        self.confirmed = True


class SimpleByteTracker:
    """Two-stage Hungarian IoU tracker matching high- then low-confidence detections."""

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.15,
        new_track_thresh: float = 0.50,
        match_thresh: float = 0.80,
        track_buffer: int = 45,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.new_track_thresh = new_track_thresh
        self.min_iou_high = max(0.15, 1.0 - match_thresh)
        self.min_iou_low = 0.25
        self.track_buffer = track_buffer
        self.next_id = 1
        self.tracks: List[Track] = []

    def _associate(
        self, trk_indices: List[int], det_boxes: np.ndarray, min_iou: float
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Solve minimum-cost bipartite matching (1 - IoU) above ``min_iou``."""
        if not trk_indices or len(det_boxes) == 0:
            return [], trk_indices, list(range(len(det_boxes)))
        t_boxes = np.stack([self.tracks[i].xyxy for i in trk_indices], axis=0)
        iou = _iou_matrix(t_boxes, det_boxes)
        rows, cols = linear_sum_assignment(1.0 - iou)
        matches, unmatched_t, unmatched_d = [], [], []
        matched_t, matched_d = set(), set()
        for r, c in zip(rows, cols):
            if iou[r, c] >= min_iou:
                matches.append((trk_indices[r], int(c)))
                matched_t.add(trk_indices[r])
                matched_d.add(int(c))
        for ti in trk_indices:
            if ti not in matched_t:
                unmatched_t.append(ti)
        for di in range(len(det_boxes)):
            if di not in matched_d:
                unmatched_d.append(di)
        return matches, unmatched_t, unmatched_d

    def update(self, det_xyxy: np.ndarray, det_scores: np.ndarray) -> List[Track]:
        """Run predict -> high-conf match -> low-conf match -> track birth/pruning.

        Returns only tracks updated in the current frame.
        """
        for t in self.tracks:
            t.predict()

        if len(det_xyxy) == 0:
            self.tracks = [t for t in self.tracks if t.time_since_update <= self.track_buffer]
            return []

        high_mask = det_scores >= self.high_thresh
        low_mask = (det_scores >= self.low_thresh) & (~high_mask)
        high_boxes, high_scores = det_xyxy[high_mask], det_scores[high_mask]
        low_boxes, low_scores = det_xyxy[low_mask], det_scores[low_mask]

        all_trk_idx = list(range(len(self.tracks)))
        # Stage 1: match high-score detections to all tracks
        matches1, unmatched_trks, unmatched_high = self._associate(all_trk_idx, high_boxes, self.min_iou_high)
        for ti, di in matches1:
            self.tracks[ti].update(high_boxes[di], high_scores[di])

        # Stage 2: match low-score detections to recently active unmatched tracks
        recent_unmatched = [ti for ti in unmatched_trks if self.tracks[ti].time_since_update <= 5]
        matches2, _, _ = self._associate(recent_unmatched, low_boxes, self.min_iou_low)
        for ti, di in matches2:
            self.tracks[ti].update(low_boxes[di], low_scores[di])

        # Stage 3: spawn new tracks for unmatched high-confidence detections
        for di in unmatched_high:
            if high_scores[di] >= self.new_track_thresh:
                self.tracks.append(Track(self.next_id, high_boxes[di].copy(), float(high_scores[di])))
                self.next_id += 1

        self.tracks = [t for t in self.tracks if t.time_since_update <= self.track_buffer]
        return [t for t in self.tracks if t.time_since_update == 0]
