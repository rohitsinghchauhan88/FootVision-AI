"""Tests for YOLO11 detector wrapper, CSV export, and edge cases."""

from __future__ import annotations

import numpy as np
import pandas as pd

from detection.detector import FootballDetector, detections_to_dataframe, save_detections_csv
from tests.conftest import MockYOLOModel


def test_detector_empty_frame():
    det = FootballDetector(model=MockYOLOModel())
    res = det.detect_frame(np.empty((0, 0, 3), dtype=np.uint8), frame_index=0)
    assert len(res.player_boxes) == 0
    assert len(res.ball_boxes) == 0
    assert res.best_ball_box is None


def test_detector_and_csv_export(tmp_path):
    det = FootballDetector(model=MockYOLOModel(), player_conf=0.3, ball_conf=0.2)
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    d0 = det.detect_frame(frame, frame_index=0, timestamp_sec=0.0)
    d1 = det.detect_frame(frame, frame_index=1, timestamp_sec=0.04)

    assert len(d0.player_boxes) == 4
    assert len(d0.ball_boxes) == 1
    assert d0.best_ball_conf is not None

    csv_path = save_detections_csv([d0, d1], tmp_path / "detections.csv")
    assert csv_path.exists()
    df = pd.read_csv(csv_path)
    assert len(df) == 10
    assert set(df["class_name"].unique()) == {"player", "ball"}
