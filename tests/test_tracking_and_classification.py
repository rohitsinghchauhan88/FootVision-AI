"""Tests for ByteTrack player tracking and K-Means team classification."""

from __future__ import annotations

import numpy as np

from classification.team_classifier import TeamClassifier, extract_jersey_color
from detection.detector import FrameDetections
from tracking.tracker import PlayerTracker


def test_player_tracker_assigns_consistent_ids():
    tracker = PlayerTracker(fps=25.0, minimum_consecutive_frames=1)
    for i in range(5):
        shift = i * 3.0
        det = FrameDetections(
            frame_index=i,
            timestamp_sec=i * 0.04,
            player_boxes=np.array(
                [
                    [100 + shift, 100, 140 + shift, 200],
                    [300 + shift, 120, 340 + shift, 220],
                ],
                dtype=np.float32,
            ),
            player_confs=np.array([0.9, 0.85], dtype=np.float32),
            ball_boxes=np.empty((0, 4), dtype=np.float32),
            ball_confs=np.empty((0,), dtype=np.float32),
        )
        tracked = tracker.update(det)
        assert len(tracked.track_ids) == 2

    summaries = tracker.get_track_summaries()
    assert len(summaries) == 2
    assert all(s.frames_seen == 5 for s in summaries)


def test_team_classifier_clustering_and_manual_override():
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    # Green pitch background
    frame[:, :] = (40, 120, 40)
    # Blue jersey (BGR: 220, 50, 20)
    frame[100:180, 100:140] = (220, 50, 20)
    # Red jersey (BGR: 30, 30, 230)
    frame[100:180, 300:340] = (30, 30, 230)

    boxes = np.array([[100, 100, 140, 200], [300, 100, 340, 200]], dtype=np.float32)
    tids = np.array([1, 2])

    c1 = extract_jersey_color(frame, boxes[0])
    c2 = extract_jersey_color(frame, boxes[1])
    assert c1 is not None and c2 is not None

    clf = TeamClassifier()
    assignments = clf.assign_frame_teams(frame, boxes, tids)
    assert assignments[1] != assignments[2]
    assert clf.is_fitted

    clf.set_manual_override(1, 1)
    assert clf.get_track_team(1) == 1
