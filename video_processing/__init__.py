"""Video processing module for FootVision AI."""

from video_processing.video_io import (
    FramePacket,
    VideoMetadata,
    VideoReader,
    VideoWriter,
    get_video_metadata,
    validate_video_path,
)

__all__ = [
    "FramePacket",
    "VideoMetadata",
    "VideoReader",
    "VideoWriter",
    "get_video_metadata",
    "validate_video_path",
]
