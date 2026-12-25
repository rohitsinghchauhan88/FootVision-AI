"""Player kinematics, trajectories, heatmaps, and team activity analytics."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from config import ANALYTICS, PITCH


def compute_player_metrics(
    tracks_df: pd.DataFrame,
    is_calibrated: bool = False,
) -> pd.DataFrame:
    """Compute distance travelled and speed per tracked player.

    Clearly separates calibrated physical measurements (meters, m/s, km/h)
    from uncalibrated pixel-based estimates (px, px/s).
    """
    columns = [
        "track_id",
        "team_id",
        "team_label",
        "frames_tracked",
        "duration_sec",
        "total_distance_px",
        "avg_speed_px_s",
        "max_speed_px_s",
        "total_distance_m",
        "avg_speed_mps",
        "max_speed_mps",
        "max_speed_kmh",
        "measurement_mode",
    ]
    if tracks_df.empty:
        return pd.DataFrame(columns=columns)

    has_pitch = is_calibrated and {"pitch_x", "pitch_y"}.issubset(tracks_df.columns)
    mode_label = "Calibrated (meters)" if has_pitch else "Uncalibrated (pixels)"
    rows = []

    for tid, group in tracks_df.groupby("track_id"):
        g = group.sort_values("frame_index")
        t = g["timestamp_sec"].to_numpy(dtype=np.float64)
        dt = np.diff(t)
        valid_dt = dt > 1e-4

        fx = g["foot_x"].to_numpy(dtype=np.float64)
        fy = g["foot_y"].to_numpy(dtype=np.float64)
        step_px = np.hypot(np.diff(fx), np.diff(fy))
        total_px = float(np.sum(step_px))

        if np.any(valid_dt):
            speeds_px = step_px[valid_dt] / dt[valid_dt]
            avg_px_s = float(np.mean(speeds_px))
            max_px_s = float(np.percentile(speeds_px, 95))
        else:
            avg_px_s = 0.0
            max_px_s = 0.0

        total_m: Optional[float] = None
        avg_mps: Optional[float] = None
        max_mps: Optional[float] = None
        max_kmh: Optional[float] = None

        if has_pitch:
            px_m = g["pitch_x"].to_numpy(dtype=np.float64)
            py_m = g["pitch_y"].to_numpy(dtype=np.float64)
            step_m = np.hypot(np.diff(px_m), np.diff(py_m))
            if np.any(valid_dt):
                speeds_mps = step_m[valid_dt] / dt[valid_dt]
                # Filter out implausible detector-jump spikes
                plausible = speeds_mps <= ANALYTICS.max_plausible_speed_mps
                filtered_steps = step_m[valid_dt][plausible]
                filtered_speeds = speeds_mps[plausible]
                total_m = float(np.sum(filtered_steps))
                avg_mps = float(np.mean(filtered_speeds)) if len(filtered_speeds) > 0 else 0.0
                max_mps = float(np.max(filtered_speeds)) if len(filtered_speeds) > 0 else 0.0
                max_kmh = max_mps * 3.6
            else:
                total_m = 0.0
                avg_mps = 0.0
                max_mps = 0.0
                max_kmh = 0.0

        team_id = int(g["team_id"].mode().iloc[0]) if not g["team_id"].empty else -1
        team_label = {0: "Team A", 1: "Team B"}.get(team_id, "Unassigned")
        duration = float(t[-1] - t[0]) if len(t) > 1 else 0.0

        rows.append(
            {
                "track_id": int(tid),
                "team_id": team_id,
                "team_label": team_label,
                "frames_tracked": int(len(g)),
                "duration_sec": round(duration, 2),
                "total_distance_px": round(total_px, 1),
                "avg_speed_px_s": round(avg_px_s, 1),
                "max_speed_px_s": round(max_px_s, 1),
                "total_distance_m": round(total_m, 2) if total_m is not None else None,
                "avg_speed_mps": round(avg_mps, 2) if avg_mps is not None else None,
                "max_speed_mps": round(max_mps, 2) if max_mps is not None else None,
                "max_speed_kmh": round(max_kmh, 2) if max_kmh is not None else None,
                "measurement_mode": mode_label,
            }
        )

    return pd.DataFrame(rows, columns=columns).sort_values("frames_tracked", ascending=False).reset_index(drop=True)


def compute_team_summary(player_metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate activity metrics by team."""
    if player_metrics_df.empty:
        return pd.DataFrame(
            columns=["team_label", "players_tracked", "total_distance_px", "total_distance_m", "avg_speed_mps"]
        )

    df = player_metrics_df[player_metrics_df["team_id"].isin([0, 1])].copy()
    if df.empty:
        return pd.DataFrame(
            columns=["team_label", "players_tracked", "total_distance_px", "total_distance_m", "avg_speed_mps"]
        )

    summary = (
        df.groupby("team_label", as_index=False)
        .agg(
            players_tracked=("track_id", "count"),
            total_distance_px=("total_distance_px", "sum"),
            avg_speed_px_s=("avg_speed_px_s", "mean"),
            total_distance_m=("total_distance_m", "sum"),
            avg_speed_mps=("avg_speed_mps", "mean"),
        )
    )
    return summary


def generate_heatmap_grid(
    tracks_df: pd.DataFrame,
    track_id: Optional[int] = None,
    team_id: Optional[int] = None,
    use_pitch_coords: bool = False,
    frame_size: Tuple[int, int] = (1280, 720),
    bins: Tuple[int, int] = (42, 28),
    sigma: float = 1.4,
) -> Tuple[np.ndarray, Tuple[float, float], Tuple[float, float]]:
    """Compute a smoothed 2D spatial density grid for a player, team, or all players."""
    df = tracks_df
    if track_id is not None:
        df = df[df["track_id"] == track_id]
    if team_id is not None:
        df = df[df["team_id"] == team_id]

    if use_pitch_coords and {"pitch_x", "pitch_y"}.issubset(df.columns):
        x_range = (0.0, PITCH.length_m)
        y_range = (0.0, PITCH.width_m)
        xs = df["pitch_x"].to_numpy(dtype=np.float64)
        ys = df["pitch_y"].to_numpy(dtype=np.float64)
    else:
        x_range = (0.0, float(frame_size[0]))
        y_range = (0.0, float(frame_size[1]))
        xs = df["foot_x"].to_numpy(dtype=np.float64) if not df.empty else np.array([])
        ys = df["foot_y"].to_numpy(dtype=np.float64) if not df.empty else np.array([])

    if len(xs) == 0:
        return np.zeros((bins[1], bins[0]), dtype=np.float32), x_range, y_range

    hist, _, _ = np.histogram2d(
        ys,
        xs,
        bins=[bins[1], bins[0]],
        range=[[y_range[0], y_range[1]], [x_range[0], x_range[1]]],
    )
    smoothed = gaussian_filter(hist, sigma=sigma).astype(np.float32)
    return smoothed, x_range, y_range
