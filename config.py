"""Centralized configuration for FootVision AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


@dataclass(frozen=True)
class PathConfig:
    """Filesystem paths used across the application."""

    base_dir: Path = BASE_DIR
    sample_videos_dir: Path = BASE_DIR / "sample_videos"
    outputs_dir: Path = BASE_DIR / os.getenv("FOOTVISION_OUTPUT_DIR", "outputs")
    screenshots_dir: Path = BASE_DIR / "screenshots"
    docs_dir: Path = BASE_DIR / "docs"

    def ensure_dirs(self) -> None:
        for directory in (
            self.sample_videos_dir,
            self.outputs_dir,
            self.screenshots_dir,
            self.docs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DetectionConfig:
    """YOLO11 object detection settings."""

    model_path: str = os.getenv("FOOTVISION_MODEL_PATH", "yolo11n.pt")
    device: str = os.getenv("FOOTVISION_DEVICE", "auto")
    player_conf_threshold: float = float(os.getenv("FOOTVISION_CONF_THRESHOLD", "0.30"))
    ball_conf_threshold: float = float(os.getenv("FOOTVISION_BALL_CONF_THRESHOLD", "0.20"))
    iou_threshold: float = 0.50
    imgsz: int = 640
    # COCO class IDs: 0 = person, 32 = sports ball
    person_class_id: int = 0
    ball_class_id: int = 32


@dataclass(frozen=True)
class TrackingConfig:
    """ByteTrack multi-object tracking settings."""

    track_activation_threshold: float = 0.25
    lost_track_buffer: int = 30
    minimum_matching_threshold: float = 0.80
    minimum_consecutive_frames: int = 2


@dataclass(frozen=True)
class PitchConfig:
    """Standard FIFA football pitch dimensions in meters."""

    length_m: float = 105.0
    width_m: float = 68.0
    penalty_area_length_m: float = 16.5
    penalty_area_width_m: float = 40.32
    goal_area_length_m: float = 5.5
    goal_area_width_m: float = 18.32
    center_circle_radius_m: float = 9.15
    penalty_spot_m: float = 11.0


@dataclass(frozen=True)
class AnalyticsConfig:
    """Possession and kinematics thresholds."""

    possession_max_distance_px: float = 65.0
    possession_max_distance_m: float = 3.5
    max_plausible_speed_mps: float = 12.5  # ~45 km/h sprint cap to filter detector jumps
    smoothing_window: int = 5


@dataclass(frozen=True)
class ThemeConfig:
    """Dark sports-analytics UI palette."""

    bg_primary: str = "#0B0F17"
    bg_secondary: str = "#121826"
    bg_card: str = "#182032"
    border: str = "#26324A"
    text_primary: str = "#F3F6FC"
    text_secondary: str = "#94A3B8"
    accent_emerald: str = "#10B981"
    accent_cyan: str = "#06B6D4"
    accent_amber: str = "#F59E0B"
    team_a_hex: str = "#3B82F6"
    team_b_hex: str = "#EF4444"
    ball_hex: str = "#FACC15"
    team_colors_bgr: Dict[int, Tuple[int, int, int]] = field(
        default_factory=lambda: {
            0: (246, 130, 59),   # Team A (Blue in BGR)
            1: (68, 68, 239),    # Team B (Red in BGR)
            -1: (160, 160, 160), # Unassigned / Referee
        }
    )


SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")

PATHS = PathConfig()
DETECTION = DetectionConfig()
TRACKING = TrackingConfig()
PITCH = PitchConfig()
ANALYTICS = AnalyticsConfig()
THEME = ThemeConfig()
