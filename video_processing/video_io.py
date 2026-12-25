"""Streaming video I/O utilities for FootVision AI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Optional, Tuple

import cv2
import numpy as np

from config import SUPPORTED_VIDEO_EXTENSIONS


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata describing an opened video stream."""

    path: Path
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float
    codec: str

    @property
    def resolution(self) -> Tuple[int, int]:
        return (self.width, self.height)


@dataclass
class FramePacket:
    """Single sampled video frame with index and timestamp."""

    frame_index: int
    sampled_index: int
    timestamp_sec: float
    frame: np.ndarray


def validate_video_path(video_path: str | Path) -> Path:
    """Validate that a video file exists and uses a supported extension."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Video file not found: {path}")
    if path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{path.suffix}'. "
            f"Supported formats: {', '.join(SUPPORTED_VIDEO_EXTENSIONS)}"
        )
    return path


def get_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Read video metadata without loading frames into memory."""
    path = validate_video_path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video stream: {path}")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)).strip("\x00")
        duration = total_frames / fps if total_frames > 0 and fps > 0 else 0.0
        return VideoMetadata(
            path=path,
            width=width,
            height=height,
            fps=fps,
            total_frames=max(total_frames, 0),
            duration_seconds=duration,
            codec=codec or "unknown",
        )
    finally:
        cap.release()


class VideoReader:
    """Memory-efficient frame-by-frame video reader with configurable sampling."""

    def __init__(
        self,
        video_path: str | Path,
        sample_stride: int = 1,
        max_frames: Optional[int] = None,
        resize_width: Optional[int] = None,
    ) -> None:
        if sample_stride < 1:
            raise ValueError("sample_stride must be >= 1")
        self.path = validate_video_path(video_path)
        self.sample_stride = sample_stride
        self.max_frames = max_frames
        self.resize_width = resize_width
        self.metadata = get_video_metadata(self.path)

    def __iter__(self) -> Generator[FramePacket, None, None]:
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open video stream: {self.path}")

        frame_idx = 0
        sampled_idx = 0
        fps = self.metadata.fps if self.metadata.fps > 0 else 25.0

        try:
            while True:
                if self.max_frames is not None and sampled_idx >= self.max_frames:
                    break

                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                if frame_idx % self.sample_stride == 0:
                    if self.resize_width and frame.shape[1] != self.resize_width:
                        scale = self.resize_width / frame.shape[1]
                        new_h = max(1, int(round(frame.shape[0] * scale)))
                        frame = cv2.resize(frame, (self.resize_width, new_h), interpolation=cv2.INTER_AREA)

                    yield FramePacket(
                        frame_index=frame_idx,
                        sampled_index=sampled_idx,
                        timestamp_sec=frame_idx / fps,
                        frame=frame,
                    )
                    sampled_idx += 1

                frame_idx += 1
        finally:
            cap.release()


class VideoWriter:
    """Streaming video writer with automatic codec fallback for Windows/browser playback."""

    def __init__(
        self,
        output_path: str | Path,
        fps: float,
        frame_size: Tuple[int, int],
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps if fps > 0 else 25.0
        self.frame_size = frame_size
        self._writer = self._open_writer()

    def _open_writer(self) -> cv2.VideoWriter:
        # Use mp4v first on Windows for reliable, warning-free MP4 writing, then avc1/XVID fallback.
        candidates = ["mp4v", "avc1", "XVID"]
        for fourcc_str in candidates:
            fourcc = cv2.VideoWriter_fourcc(*fourcc_str)
            writer = cv2.VideoWriter(str(self.output_path), fourcc, self.fps, self.frame_size)
            if writer.isOpened():
                return writer
            writer.release()
        raise RuntimeError(f"Could not initialize VideoWriter for {self.output_path}")

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1] != self.frame_size[0] or frame.shape[0] != self.frame_size[1]:
            frame = cv2.resize(frame, self.frame_size)
        self._writer.write(frame)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
