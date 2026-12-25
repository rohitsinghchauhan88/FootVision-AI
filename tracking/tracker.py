"""ByteTrack multi-object player tracking for FootVision AI.

Note on ID-Switch Limitations:
    ByteTrack associates detections across frames using motion (Kalman filter IoU)
    and confidence thresholds. During heavy multi-player occlusions (e.g. corners,
    set pieces), abrupt camera pans, or long exits from the frame (> lost_track_buffer),
    a player may be assigned a new tracking ID or swap IDs with a nearby player.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Dict, List

import numpy as np
from ultralytics.trackers.byte_tracker import BYTETracker

from config import TRACKING
from detection.detector import FrameDetections


@dataclass
class TrackedPlayers:
    """Tracked player bounding boxes and persistent IDs for a single frame."""

    frame_index: int
    timestamp_sec: float
    boxes: np.ndarray        # (N, 4) xyxy
    confidences: np.ndarray  # (N,)
    track_ids: np.ndarray    # (N,) int

    @property
    def foot_points(self) -> np.ndarray:
        """Bottom-center (x, y) pixel coordinates representing pitch contact."""
        if len(self.boxes) == 0:
            return np.empty((0, 2), dtype=np.float32)
        cx = (self.boxes[:, 0] + self.boxes[:, 2]) * 0.5
        by = self.boxes[:, 3]
        return np.stack([cx, by], axis=1).astype(np.float32)


@dataclass
class TrackSummary:
    """Per-track lifecycle statistics for diagnostics and UI."""

    track_id: int
    first_frame: int
    last_frame: int
    frames_seen: int
    max_gap_frames: int = 0


class _TrackerDetections:
    """NumPy-backed detection container compatible with Ultralytics BYTETracker.update()."""

    def __init__(self, xywh: np.ndarray, conf: np.ndarray, cls: np.ndarray) -> None:
        self.xywh = xywh
        self.conf = conf
        self.cls = cls

    def __len__(self) -> int:
        return len(self.conf)

    def __getitem__(self, mask) -> "_TrackerDetections":
        return _TrackerDetections(
            xywh=self.xywh[mask],
            conf=self.conf[mask],
            cls=self.cls[mask],
        )

    @classmethod
    def from_xyxy(cls_type, boxes_xyxy: np.ndarray, confs: np.ndarray) -> "_TrackerDetections":
        if len(boxes_xyxy) == 0:
            return cls_type(
                xywh=np.empty((0, 4), dtype=np.float32),
                conf=np.empty((0,), dtype=np.float32),
                cls=np.empty((0,), dtype=np.float32),
            )
        w = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
        h = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
        cx = boxes_xyxy[:, 0] + w * 0.5
        cy = boxes_xyxy[:, 1] + h * 0.5
        xywh = np.stack([cx, cy, w, h], axis=1).astype(np.float32)
        cls_arr = np.zeros(len(confs), dtype=np.float32)
        return cls_type(xywh=xywh, conf=confs.astype(np.float32), cls=cls_arr)


class PlayerTracker:
    """Wrapper around Ultralytics BYTETracker with occlusion diagnostics."""

    def __init__(
        self,
        fps: float = 25.0,
        track_activation_threshold: float = TRACKING.track_activation_threshold,
        lost_track_buffer: int = TRACKING.lost_track_buffer,
        minimum_matching_threshold: float = TRACKING.minimum_matching_threshold,
        minimum_consecutive_frames: int = TRACKING.minimum_consecutive_frames,
    ) -> None:
        self.fps = max(1, int(round(fps)))
        self._args = SimpleNamespace(
            track_high_thresh=max(0.15, float(track_activation_threshold)),
            track_low_thresh=0.10,
            new_track_thresh=max(0.20, float(track_activation_threshold)),
            track_buffer=int(lost_track_buffer),
            match_thresh=float(minimum_matching_threshold),
            fuse_score=True,
        )
        self._tracker = BYTETracker(self._args)
        self._summaries: Dict[int, TrackSummary] = {}

    def update(self, detections: FrameDetections) -> TrackedPlayers:
        """Update ByteTrack with current frame player detections."""
        tracker_input = _TrackerDetections.from_xyxy(
            detections.player_boxes,
            detections.player_confs,
        )
        tracked_arr = self._tracker.update(tracker_input)

        if tracked_arr is None or len(tracked_arr) == 0:
            return TrackedPlayers(
                frame_index=detections.frame_index,
                timestamp_sec=detections.timestamp_sec,
                boxes=np.empty((0, 4), dtype=np.float32),
                confidences=np.empty((0,), dtype=np.float32),
                track_ids=np.empty((0,), dtype=int),
            )

        # Output columns: [x1, y1, x2, y2, track_id, score, cls, idx]
        boxes = tracked_arr[:, :4].astype(np.float32)
        track_ids = tracked_arr[:, 4].astype(int)
        confs = tracked_arr[:, 5].astype(np.float32)

        self._update_summaries(detections.frame_index, track_ids)
        return TrackedPlayers(
            frame_index=detections.frame_index,
            timestamp_sec=detections.timestamp_sec,
            boxes=boxes,
            confidences=confs,
            track_ids=track_ids,
        )

    def _update_summaries(self, frame_index: int, track_ids: np.ndarray) -> None:
        for tid in track_ids:
            tid_int = int(tid)
            if tid_int not in self._summaries:
                self._summaries[tid_int] = TrackSummary(
                    track_id=tid_int,
                    first_frame=frame_index,
                    last_frame=frame_index,
                    frames_seen=1,
                    max_gap_frames=0,
                )
            else:
                summary = self._summaries[tid_int]
                gap = max(0, frame_index - summary.last_frame - 1)
                summary.max_gap_frames = max(summary.max_gap_frames, gap)
                summary.last_frame = frame_index
                summary.frames_seen += 1

    def get_track_summaries(self) -> List[TrackSummary]:
        return sorted(self._summaries.values(), key=lambda s: s.track_id)

    def reset(self) -> None:
        self._tracker = BYTETracker(self._args)
        self._summaries.clear()
