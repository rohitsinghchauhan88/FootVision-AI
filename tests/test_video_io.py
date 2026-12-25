"""Tests for streaming video I/O and validation."""

from __future__ import annotations

import pytest

from video_processing.video_io import VideoReader, VideoWriter, get_video_metadata, validate_video_path


def test_validate_video_path_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        validate_video_path(tmp_path / "missing.mp4")

    bad_ext = tmp_path / "clip.txt"
    bad_ext.write_text("not a video", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_video_path(bad_ext)


def test_video_reader_sampling_and_metadata(synthetic_video_path):
    meta = get_video_metadata(synthetic_video_path)
    assert meta.width == 640
    assert meta.height == 360
    assert meta.total_frames == 20
    assert meta.fps > 0

    packets = list(VideoReader(synthetic_video_path, sample_stride=2, max_frames=5, resize_width=320))
    assert len(packets) == 5
    assert [p.frame_index for p in packets] == [0, 2, 4, 6, 8]
    assert packets[0].frame.shape[1] == 320


def test_video_writer_roundtrip(tmp_path, synthetic_video_path):
    out_file = tmp_path / "out.mp4"
    packets = list(VideoReader(synthetic_video_path, max_frames=5))
    with VideoWriter(out_file, fps=25.0, frame_size=(640, 360)) as writer:
        for p in packets:
            writer.write(p.frame)
    assert out_file.exists()
    assert get_video_metadata(out_file).total_frames == 5
