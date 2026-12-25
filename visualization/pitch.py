"""2D football pitch mapping and homography calibration for FootVision AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import plotly.graph_objects as go

from config import PITCH


@dataclass
class PitchCalibration:
    """Manual 4+ point homography calibration from image pixels to FIFA pitch meters."""

    image_points: np.ndarray  # (N, 2) float32 in pixels
    pitch_points: np.ndarray  # (N, 2) float32 in meters [0..105, 0..68]
    homography_matrix: Optional[np.ndarray] = None

    @property
    def is_calibrated(self) -> bool:
        return self.homography_matrix is not None

    @classmethod
    def from_point_pairs(
        cls,
        image_points: Sequence[Tuple[float, float]],
        pitch_points: Sequence[Tuple[float, float]],
    ) -> "PitchCalibration":
        if len(image_points) < 4 or len(pitch_points) < 4:
            raise ValueError("At least 4 corresponding points are required for homography.")
        if len(image_points) != len(pitch_points):
            raise ValueError("image_points and pitch_points must have the same length.")

        src = np.asarray(image_points, dtype=np.float32)
        dst = np.asarray(pitch_points, dtype=np.float32)

        if len(src) == 4:
            matrix = cv2.getPerspectiveTransform(src, dst)
        else:
            matrix, _ = cv2.findHomography(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0)

        if matrix is None:
            raise RuntimeError("Homography estimation failed; check that points are not collinear.")

        return cls(image_points=src, pitch_points=dst, homography_matrix=matrix)

    def image_to_pitch(self, points_xy: np.ndarray) -> np.ndarray:
        """Transform (N, 2) pixel coordinates into (N, 2) pitch coordinates in meters."""
        if not self.is_calibrated or self.homography_matrix is None:
            raise RuntimeError("PitchCalibration is not calibrated.")
        pts = np.asarray(points_xy, dtype=np.float32)
        if pts.size == 0:
            return np.empty((0, 2), dtype=np.float32)
        pts_reshaped = pts.reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts_reshaped, self.homography_matrix)
        result = transformed.reshape(-1, 2)
        # Clamp slightly outside touchlines to keep visualization clean
        result[:, 0] = np.clip(result[:, 0], -5.0, PITCH.length_m + 5.0)
        result[:, 1] = np.clip(result[:, 1], -5.0, PITCH.width_m + 5.0)
        return result


def default_full_pitch_points() -> List[Tuple[float, float]]:
    """Standard 4 corner coordinates (meters) of a 105m x 68m FIFA pitch."""
    return [
        (0.0, 0.0),
        (PITCH.length_m, 0.0),
        (PITCH.length_m, PITCH.width_m),
        (0.0, PITCH.width_m),
    ]


def create_plotly_pitch(
    title: str = "2D Tactical Pitch",
    dark_mode: bool = True,
) -> go.Figure:
    """Create an interactive Plotly 2D football pitch diagram (105m x 68m)."""
    bg_color = "#0E1726" if dark_mode else "#1B5E20"
    pitch_color = "#132A1F" if dark_mode else "#2E7D32"
    line_color = "rgba(226, 232, 240, 0.72)"

    L = PITCH.length_m
    W = PITCH.width_m
    pa_l = PITCH.penalty_area_length_m
    pa_w = PITCH.penalty_area_width_m
    ga_l = PITCH.goal_area_length_m
    ga_w = PITCH.goal_area_width_m
    r = PITCH.center_circle_radius_m

    shapes = [
        # Outer pitch
        dict(type="rect", x0=0, y0=0, x1=L, y1=W, line=dict(color=line_color, width=2), fillcolor=pitch_color, layer="below"),
        # Halfway line
        dict(type="line", x0=L / 2, y0=0, x1=L / 2, y1=W, line=dict(color=line_color, width=2), layer="below"),
        # Center circle
        dict(type="circle", x0=L / 2 - r, y0=W / 2 - r, x1=L / 2 + r, y1=W / 2 + r, line=dict(color=line_color, width=2), layer="below"),
        # Left penalty area
        dict(type="rect", x0=0, y0=(W - pa_w) / 2, x1=pa_l, y1=(W + pa_w) / 2, line=dict(color=line_color, width=2), layer="below"),
        # Right penalty area
        dict(type="rect", x0=L - pa_l, y0=(W - pa_w) / 2, x1=L, y1=(W + pa_w) / 2, line=dict(color=line_color, width=2), layer="below"),
        # Left goal area
        dict(type="rect", x0=0, y0=(W - ga_w) / 2, x1=ga_l, y1=(W + ga_w) / 2, line=dict(color=line_color, width=1.5), layer="below"),
        # Right goal area
        dict(type="rect", x0=L - ga_l, y0=(W - ga_w) / 2, x1=L, y1=(W + ga_w) / 2, line=dict(color=line_color, width=1.5), layer="below"),
    ]

    fig = go.Figure()
    # Center spot & penalty spots
    fig.add_trace(
        go.Scatter(
            x=[L / 2, PITCH.penalty_spot_m, L - PITCH.penalty_spot_m],
            y=[W / 2, W / 2, W / 2],
            mode="markers",
            marker=dict(size=6, color=line_color),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(color="#F3F6FC", size=16)),
        shapes=shapes,
        plot_bgcolor=bg_color,
        paper_bgcolor=bg_color,
        xaxis=dict(range=[-3, L + 3], showgrid=False, zeroline=False, title="Length (m)", color="#94A3B8"),
        yaxis=dict(range=[-3, W + 3], showgrid=False, zeroline=False, title="Width (m)", color="#94A3B8", scaleanchor="x", scaleratio=1),
        margin=dict(l=30, r=30, t=50, b=35),
        height=480,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#F3F6FC")),
    )
    return fig
