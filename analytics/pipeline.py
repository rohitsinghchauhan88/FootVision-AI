"""End-to-end streaming match processing pipeline for FootVision AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from analytics.player_analytics import compute_player_metrics, compute_team_summary
from analytics.possession import PossessionSummary, compute_possession
from classification.team_classifier import TeamClassifier
from config import PATHS
from detection.detector import FootballDetector, FrameDetections, detections_to_dataframe, save_detections_csv
from tracking.tracker import PlayerTracker, TrackSummary
from video_processing.video_io import VideoMetadata, VideoReader, VideoWriter
from visualization.annotator import annotate_frame
from visualization.pitch import PitchCalibration


@dataclass
class MatchResult:
    """Complete outputs produced by processing a football match clip."""

    metadata: VideoMetadata
    sampled_frames: int
    is_calibrated: bool
    detections_df: pd.DataFrame
    tracks_df: pd.DataFrame
    ball_df: pd.DataFrame
    player_metrics_df: pd.DataFrame
    team_summary_df: pd.DataFrame
    possession_df: pd.DataFrame
    possession_summary: PossessionSummary
    track_summaries: List[TrackSummary]
    annotated_video_path: Optional[Path]
    detections_csv_path: Path
    tracks_csv_path: Path
    player_metrics_csv_path: Path
    team_names: Tuple[str, str]


class MatchPipeline:
    """Coordinates streaming video reading, detection, tracking, team ID, and analytics."""

    def __init__(
        self,
        detector: Optional[FootballDetector] = None,
        team_names: Tuple[str, str] = ("Team A", "Team B"),
        pitch_calibration: Optional[PitchCalibration] = None,
    ) -> None:
        self.detector = detector or FootballDetector()
        self.team_names = team_names
        self.pitch_calibration = pitch_calibration

    def run(
        self,
        video_path: str | Path,
        output_dir: str | Path = PATHS.outputs_dir,
        sample_stride: int = 1,
        max_frames: Optional[int] = None,
        resize_width: Optional[int] = None,
        save_annotated_video: bool = True,
        show_confidence: bool = True,
        manual_team_overrides: Optional[Dict[int, int]] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> MatchResult:
        """Process a video frame-by-frame without loading the full video into RAM."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        reader = VideoReader(
            video_path=video_path,
            sample_stride=sample_stride,
            max_frames=max_frames,
            resize_width=resize_width,
        )
        meta = reader.metadata
        effective_fps = max(1.0, meta.fps / sample_stride)

        tracker = PlayerTracker(fps=effective_fps)
        classifier = TeamClassifier(team_names=self.team_names)
        if manual_team_overrides:
            for tid, team_id in manual_team_overrides.items():
                classifier.set_manual_override(tid, team_id)

        all_detections: List[FrameDetections] = []
        track_rows: List[Dict] = []
        ball_rows: List[Dict] = []

        stem = Path(video_path).stem
        annotated_path = out_dir / f"{stem}_annotated.mp4" if save_annotated_video else None
        writer: Optional[VideoWriter] = None

        estimated_total = (
            max(1, meta.total_frames // sample_stride)
            if meta.total_frames > 0
            else 1
        )
        if max_frames is not None:
            estimated_total = min(estimated_total, max_frames)

        is_calibrated = self.pitch_calibration is not None and self.pitch_calibration.is_calibrated
        sampled_count = 0

        try:
            for packet in reader:
                sampled_count += 1
                if save_annotated_video and writer is None and annotated_path is not None:
                    h, w = packet.frame.shape[:2]
                    writer = VideoWriter(annotated_path, fps=effective_fps, frame_size=(w, h))

                det = self.detector.detect_frame(
                    packet.frame,
                    frame_index=packet.frame_index,
                    timestamp_sec=packet.timestamp_sec,
                )
                all_detections.append(det)

                tracked = tracker.update(det)
                team_map = classifier.assign_frame_teams(
                    packet.frame,
                    tracked.boxes,
                    tracked.track_ids,
                )

                foot_pts = tracked.foot_points
                pitch_pts = (
                    self.pitch_calibration.image_to_pitch(foot_pts)
                    if is_calibrated and len(foot_pts) > 0 and self.pitch_calibration is not None
                    else None
                )

                for idx, (box, conf, tid, fp) in enumerate(
                    zip(tracked.boxes, tracked.confidences, tracked.track_ids, foot_pts)
                ):
                    tid_int = int(tid)
                    row = {
                        "frame_index": packet.frame_index,
                        "timestamp_sec": round(packet.timestamp_sec, 3),
                        "track_id": tid_int,
                        "team_id": team_map.get(tid_int, -1),
                        "confidence": round(float(conf), 4),
                        "x1": round(float(box[0]), 2),
                        "y1": round(float(box[1]), 2),
                        "x2": round(float(box[2]), 2),
                        "y2": round(float(box[3]), 2),
                        "foot_x": round(float(fp[0]), 2),
                        "foot_y": round(float(fp[1]), 2),
                    }
                    if pitch_pts is not None:
                        row["pitch_x"] = round(float(pitch_pts[idx, 0]), 3)
                        row["pitch_y"] = round(float(pitch_pts[idx, 1]), 3)
                    track_rows.append(row)

                ball_box = det.best_ball_box
                ball_conf = det.best_ball_conf
                if ball_box is not None:
                    bx = float((ball_box[0] + ball_box[2]) * 0.5)
                    by = float((ball_box[1] + ball_box[3]) * 0.5)
                    b_row = {
                        "frame_index": packet.frame_index,
                        "timestamp_sec": round(packet.timestamp_sec, 3),
                        "detected": True,
                        "ball_conf": round(float(ball_conf or 0.0), 4),
                        "ball_x": round(bx, 2),
                        "ball_y": round(by, 2),
                    }
                    if is_calibrated and self.pitch_calibration is not None:
                        bp = self.pitch_calibration.image_to_pitch(np.array([[bx, by]], dtype=np.float32))[0]
                        b_row["ball_pitch_x"] = round(float(bp[0]), 3)
                        b_row["ball_pitch_y"] = round(float(bp[1]), 3)
                else:
                    b_row = {
                        "frame_index": packet.frame_index,
                        "timestamp_sec": round(packet.timestamp_sec, 3),
                        "detected": False,
                        "ball_conf": 0.0,
                        "ball_x": None,
                        "ball_y": None,
                    }
                    if is_calibrated:
                        b_row["ball_pitch_x"] = None
                        b_row["ball_pitch_y"] = None
                ball_rows.append(b_row)

                if writer is not None:
                    annotated = annotate_frame(
                        packet.frame,
                        tracked=tracked,
                        team_assignments=team_map,
                        detections=det,
                        team_names=self.team_names,
                        show_confidence=show_confidence,
                    )
                    writer.write(annotated)

                if progress_callback is not None:
                    progress_callback(
                        sampled_count,
                        max(sampled_count, estimated_total),
                        f"Processed frame {packet.frame_index}",
                    )
        finally:
            if writer is not None:
                writer.close()

        detections_df = detections_to_dataframe(all_detections)
        tracks_df = pd.DataFrame(track_rows)
        ball_df = pd.DataFrame(ball_rows)

        # Re-apply final majority-vote team assignments consistently across all frames
        if not tracks_df.empty:
            final_teams = classifier.get_all_track_assignments()
            tracks_df["team_id"] = tracks_df["track_id"].map(final_teams).fillna(-1).astype(int)

        player_metrics_df = compute_player_metrics(tracks_df, is_calibrated=is_calibrated)
        team_summary_df = compute_team_summary(player_metrics_df)
        possession_df, possession_summary = compute_possession(
            tracks_df,
            ball_df,
            use_pitch_coords=is_calibrated,
        )

        detections_csv_path = save_detections_csv(all_detections, out_dir / f"{stem}_detections.csv")
        tracks_csv_path = out_dir / f"{stem}_tracks.csv"
        player_metrics_csv_path = out_dir / f"{stem}_player_metrics.csv"
        tracks_df.to_csv(tracks_csv_path, index=False)
        player_metrics_df.to_csv(player_metrics_csv_path, index=False)

        return MatchResult(
            metadata=meta,
            sampled_frames=sampled_count,
            is_calibrated=is_calibrated,
            detections_df=detections_df,
            tracks_df=tracks_df,
            ball_df=ball_df,
            player_metrics_df=player_metrics_df,
            team_summary_df=team_summary_df,
            possession_df=possession_df,
            possession_summary=possession_summary,
            track_summaries=tracker.get_track_summaries(),
            annotated_video_path=annotated_path,
            detections_csv_path=detections_csv_path,
            tracks_csv_path=tracks_csv_path,
            player_metrics_csv_path=player_metrics_csv_path,
            team_names=self.team_names,
        )
