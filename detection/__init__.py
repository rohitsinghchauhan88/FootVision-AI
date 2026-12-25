"""Object detection module for FootVision AI."""

from detection.detector import (
    FootballDetector,
    FrameDetections,
    detections_to_dataframe,
    save_detections_csv,
)

__all__ = [
    "FootballDetector",
    "FrameDetections",
    "detections_to_dataframe",
    "save_detections_csv",
]
