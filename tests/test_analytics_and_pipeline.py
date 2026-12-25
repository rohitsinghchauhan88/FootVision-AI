"""Tests for pitch homography, player analytics, possession, pipeline, and dashboard imports."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analytics.pipeline import MatchPipeline
from analytics.player_analytics import compute_player_metrics, compute_team_summary, generate_heatmap_grid
from analytics.possession import compute_possession
from detection.detector import FootballDetector
from tests.conftest import MockYOLOModel
from visualization.pitch import PitchCalibration, default_full_pitch_points


def test_pitch_homography_transform():
    img_pts = [(0.0, 0.0), (1000.0, 0.0), (1000.0, 500.0), (0.0, 500.0)]
    cal = PitchCalibration.from_point_pairs(img_pts, default_full_pitch_points())
    assert cal.is_calibrated
    center = cal.image_to_pitch(np.array([[500.0, 250.0]], dtype=np.float32))
    assert np.allclose(center[0], [52.5, 34.0], atol=0.1)


def test_player_metrics_and_possession_with_uncertainty():
    tracks_df = pd.DataFrame(
        [
            {"frame_index": 0, "timestamp_sec": 0.0, "track_id": 1, "team_id": 0, "foot_x": 100.0, "foot_y": 100.0, "pitch_x": 10.0, "pitch_y": 10.0},
            {"frame_index": 1, "timestamp_sec": 1.0, "track_id": 1, "team_id": 0, "foot_x": 120.0, "foot_y": 100.0, "pitch_x": 14.0, "pitch_y": 10.0},
            {"frame_index": 0, "timestamp_sec": 0.0, "track_id": 2, "team_id": 1, "foot_x": 400.0, "foot_y": 200.0, "pitch_x": 60.0, "pitch_y": 40.0},
            {"frame_index": 1, "timestamp_sec": 1.0, "track_id": 2, "team_id": 1, "foot_x": 400.0, "foot_y": 200.0, "pitch_x": 60.0, "pitch_y": 40.0},
        ]
    )
    ball_df = pd.DataFrame(
        [
            {"frame_index": 0, "timestamp_sec": 0.0, "detected": True, "ball_x": 105.0, "ball_y": 102.0, "ball_pitch_x": 10.5, "ball_pitch_y": 10.2},
            {"frame_index": 1, "timestamp_sec": 1.0, "detected": False, "ball_x": None, "ball_y": None, "ball_pitch_x": None, "ball_pitch_y": None},
        ]
    )

    metrics = compute_player_metrics(tracks_df, is_calibrated=True)
    assert len(metrics) == 2
    p1 = metrics[metrics["track_id"] == 1].iloc[0]
    assert p1["total_distance_m"] == pytest.approx(4.0, abs=0.1)
    assert p1["measurement_mode"] == "Calibrated (meters)"

    team_sum = compute_team_summary(metrics)
    assert len(team_sum) == 2

    grid, _, _ = generate_heatmap_grid(tracks_df, use_pitch_coords=True)
    assert grid.sum() > 0

    poss_df, summary = compute_possession(tracks_df, ball_df, use_pitch_coords=True)
    assert len(poss_df) == 2
    assert summary.ball_occluded_frames == 1
    assert summary.team_a_possession_pct == 100.0
    assert "uncertainty" in summary.uncertainty_note.lower()


def test_end_to_end_pipeline_with_mock_detector(tmp_path, synthetic_video_path):
    detector = FootballDetector(model=MockYOLOModel())
    cal = PitchCalibration.from_point_pairs(
        [(0, 0), (640, 0), (640, 360), (0, 360)],
        default_full_pitch_points(),
    )
    pipeline = MatchPipeline(detector=detector, pitch_calibration=cal)
    result = pipeline.run(
        video_path=synthetic_video_path,
        output_dir=tmp_path / "outputs",
        sample_stride=2,
        max_frames=6,
        save_annotated_video=True,
    )

    assert result.sampled_frames == 6
    assert result.is_calibrated
    assert result.annotated_video_path is not None and result.annotated_video_path.exists()
    assert result.detections_csv_path.exists()
    assert result.tracks_csv_path.exists()
    assert result.player_metrics_csv_path.exists()
    assert not result.player_metrics_df.empty


def test_dashboard_module_import():
    import app

    assert hasattr(app, "main")
