"""Ball tracking and team possession estimation with uncertainty reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from config import ANALYTICS


@dataclass(frozen=True)
class PossessionSummary:
    """Match-level possession statistics and ball visibility reliability."""

    total_frames: int
    ball_detected_frames: int
    ball_occluded_frames: int
    ball_detection_rate_pct: float
    team_a_frames: int
    team_b_frames: int
    contested_or_unknown_frames: int
    team_a_possession_pct: float
    team_b_possession_pct: float
    uncertainty_note: str


def compute_possession(
    tracks_df: pd.DataFrame,
    ball_df: pd.DataFrame,
    use_pitch_coords: bool = False,
) -> Tuple[pd.DataFrame, PossessionSummary]:
    """Estimate frame-by-frame ball possession by finding the closest tracked player."""
    if ball_df.empty:
        summary = PossessionSummary(
            total_frames=0,
            ball_detected_frames=0,
            ball_occluded_frames=0,
            ball_detection_rate_pct=0.0,
            team_a_frames=0,
            team_b_frames=0,
            contested_or_unknown_frames=0,
            team_a_possession_pct=50.0,
            team_b_possession_pct=50.0,
            uncertainty_note="No frames available to estimate possession.",
        )
        return pd.DataFrame(
            columns=["frame_index", "timestamp_sec", "ball_detected", "owner_track_id", "owner_team_id", "distance"]
        ), summary

    has_pitch = (
        use_pitch_coords
        and {"pitch_x", "pitch_y"}.issubset(tracks_df.columns)
        and {"ball_pitch_x", "ball_pitch_y"}.issubset(ball_df.columns)
    )
    max_dist = ANALYTICS.possession_max_distance_m if has_pitch else ANALYTICS.possession_max_distance_px

    tracks_by_frame = {
        int(fidx): grp for fidx, grp in tracks_df.groupby("frame_index")
    } if not tracks_df.empty else {}

    records = []
    team_a_frames = 0
    team_b_frames = 0
    contested_frames = 0
    detected_frames = 0

    for _, brow in ball_df.sort_values("frame_index").iterrows():
        fidx = int(brow["frame_index"])
        ts = float(brow["timestamp_sec"])
        detected = bool(brow["detected"])

        if not detected:
            contested_frames += 1
            records.append(
                {
                    "frame_index": fidx,
                    "timestamp_sec": ts,
                    "ball_detected": False,
                    "owner_track_id": -1,
                    "owner_team_id": -1,
                    "distance": None,
                }
            )
            continue

        detected_frames += 1
        frame_players = tracks_by_frame.get(fidx)
        if frame_players is None or frame_players.empty:
            contested_frames += 1
            records.append(
                {
                    "frame_index": fidx,
                    "timestamp_sec": ts,
                    "ball_detected": True,
                    "owner_track_id": -1,
                    "owner_team_id": -1,
                    "distance": None,
                }
            )
            continue

        if has_pitch and pd.notna(brow.get("ball_pitch_x")) and pd.notna(brow.get("ball_pitch_y")):
            bx, by = float(brow["ball_pitch_x"]), float(brow["ball_pitch_y"])
            px = frame_players["pitch_x"].to_numpy(dtype=np.float64)
            py = frame_players["pitch_y"].to_numpy(dtype=np.float64)
        else:
            bx, by = float(brow["ball_x"]), float(brow["ball_y"])
            px = frame_players["foot_x"].to_numpy(dtype=np.float64)
            py = frame_players["foot_y"].to_numpy(dtype=np.float64)

        dists = np.hypot(px - bx, py - by)
        min_idx = int(np.argmin(dists))
        min_dist = float(dists[min_idx])

        if min_dist <= max_dist:
            owner_row = frame_players.iloc[min_idx]
            owner_tid = int(owner_row["track_id"])
            owner_team = int(owner_row["team_id"])
            if owner_team == 0:
                team_a_frames += 1
            elif owner_team == 1:
                team_b_frames += 1
            else:
                contested_frames += 1
        else:
            owner_tid = -1
            owner_team = -1
            contested_frames += 1

        records.append(
            {
                "frame_index": fidx,
                "timestamp_sec": ts,
                "ball_detected": True,
                "owner_track_id": owner_tid,
                "owner_team_id": owner_team,
                "distance": round(min_dist, 2),
            }
        )

    total_frames = len(ball_df)
    occluded_frames = total_frames - detected_frames
    detection_rate = (detected_frames / total_frames * 100.0) if total_frames > 0 else 0.0

    known_team_frames = team_a_frames + team_b_frames
    if known_team_frames > 0:
        team_a_pct = team_a_frames / known_team_frames * 100.0
        team_b_pct = team_b_frames / known_team_frames * 100.0
    else:
        team_a_pct = 0.0
        team_b_pct = 0.0

    if detection_rate < 35.0:
        uncertainty = (
            f"High uncertainty: ball detected in only {detection_rate:.1f}% of sampled frames "
            f"({occluded_frames} occluded/missed). Possession estimates may be unreliable."
        )
    elif detection_rate < 70.0:
        uncertainty = (
            f"Moderate uncertainty: ball occluded or missed in {occluded_frames} of {total_frames} "
            f"frames ({100.0 - detection_rate:.1f}%)."
        )
    else:
        uncertainty = (
            f"High visibility: ball tracked in {detection_rate:.1f}% of sampled frames "
            f"({occluded_frames} occluded)."
        )

    summary = PossessionSummary(
        total_frames=total_frames,
        ball_detected_frames=detected_frames,
        ball_occluded_frames=occluded_frames,
        ball_detection_rate_pct=round(detection_rate, 1),
        team_a_frames=team_a_frames,
        team_b_frames=team_b_frames,
        contested_or_unknown_frames=contested_frames,
        team_a_possession_pct=round(team_a_pct, 1),
        team_b_possession_pct=round(team_b_pct, 1),
        uncertainty_note=uncertainty,
    )
    return pd.DataFrame(records), summary
