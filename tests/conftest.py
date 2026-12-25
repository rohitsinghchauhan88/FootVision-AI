"""Pytest fixtures for FootVision AI."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from utils.sample_generator import generate_synthetic_match_video


@pytest.fixture(scope="session")
def synthetic_video_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("videos")
    return generate_synthetic_match_video(out_dir / "test_match.mp4", num_frames=20, fps=25.0, size=(640, 360))


class MockYOLOModel:
    """Lightweight deterministic mock of Ultralytics YOLO for fast unit tests."""

    def __init__(self) -> None:
        self._step = 0

    def predict(self, source, **kwargs):
        self._step += 1
        dx = self._step * 4.0
        # 4 players (2 blue-ish left, 2 red-ish right) + 1 ball
        xyxy = np.array(
            [
                [100 + dx, 140, 130 + dx, 210],
                [180 + dx, 200, 210 + dx, 270],
                [420 - dx, 150, 450 - dx, 220],
                [490 - dx, 210, 520 - dx, 280],
                [215 + dx, 260, 227 + dx, 272],  # ball near player 2
            ],
            dtype=np.float32,
        )
        conf = np.array([0.91, 0.88, 0.86, 0.84, 0.72], dtype=np.float32)
        cls = np.array([0, 0, 0, 0, 32], dtype=np.float32)

        class _TensorWrap:
            def __init__(self, arr: np.ndarray) -> None:
                self._arr = arr

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

        class _BoxesMock:
            def __init__(self, xyxy_arr, conf_arr, cls_arr) -> None:
                self.xyxy = _TensorWrap(xyxy_arr)
                self.conf = _TensorWrap(conf_arr)
                self.cls = _TensorWrap(cls_arr)

            def __len__(self) -> int:
                return len(self.xyxy._arr)

        boxes = _BoxesMock(xyxy, conf, cls)
        boxes_list = [SimpleNamespace(boxes=boxes)]
        return boxes_list
