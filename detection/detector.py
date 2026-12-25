"""YOLO11 football object detection (players and ball) with CSV export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from config import DETECTION


@dataclass
class FrameDetections:
    """Structured detections for a single video frame."""

    frame_index: int
    timestamp_sec: float
    player_boxes: np.ndarray      # shape (N, 4) xyxy
    player_confs: np.ndarray      # shape (N,)
    ball_boxes: np.ndarray        # shape (M, 4) xyxy
    ball_confs: np.ndarray        # shape (M,)

    @property
    def best_ball_box(self) -> Optional[np.ndarray]:
        if len(self.ball_boxes) == 0:
            return None
        best_idx = int(np.argmax(self.ball_confs))
        return self.ball_boxes[best_idx]

    @property
    def best_ball_conf(self) -> Optional[float]:
        if len(self.ball_confs) == 0:
            return None
        return float(np.max(self.ball_confs))


class FootballDetector:
    """YOLO11 detector for football players and the match ball.

    Handles missing detections, low-confidence ball filtering, and CPU/GPU selection.
    """

    def __init__(
        self,
        model_path: str = DETECTION.model_path,
        device: str = DETECTION.device,
        player_conf: float = DETECTION.player_conf_threshold,
        ball_conf: float = DETECTION.ball_conf_threshold,
        iou_threshold: float = DETECTION.iou_threshold,
        imgsz: int = DETECTION.imgsz,
        model: Optional[Any] = None,
    ) -> None:
        self.model_path = model_path
        self.device = self._resolve_device(device)
        self.player_conf = player_conf
        self.ball_conf = ball_conf
        self.iou_threshold = iou_threshold
        self.imgsz = imgsz
        self._model = model

    @staticmethod
    def _resolve_device(requested: str) -> str:
        if requested != "auto":
            return requested
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    @property
    def model(self) -> Any:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_path)
        return self._model

    def detect_frame(
        self,
        frame: np.ndarray,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
    ) -> FrameDetections:
        """Run YOLO11 inference on a single BGR frame."""
        if frame is None or frame.size == 0:
            return FrameDetections(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                player_boxes=np.empty((0, 4), dtype=np.float32),
                player_confs=np.empty((0,), dtype=np.float32),
                ball_boxes=np.empty((0, 4), dtype=np.float32),
                ball_confs=np.empty((0,), dtype=np.float32),
            )

        min_conf = min(self.player_conf, self.ball_conf)
        results = self.model.predict(
            source=frame,
            conf=min_conf,
            iou=self.iou_threshold,
            imgsz=self.imgsz,
            classes=[DETECTION.person_class_id, DETECTION.ball_class_id],
            device=self.device,
            verbose=False,
        )

        if not results:
            return FrameDetections(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                player_boxes=np.empty((0, 4), dtype=np.float32),
                player_confs=np.empty((0,), dtype=np.float32),
                ball_boxes=np.empty((0, 4), dtype=np.float32),
                ball_confs=np.empty((0,), dtype=np.float32),
            )

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return FrameDetections(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                player_boxes=np.empty((0, 4), dtype=np.float32),
                player_confs=np.empty((0,), dtype=np.float32),
                ball_boxes=np.empty((0, 4), dtype=np.float32),
                ball_confs=np.empty((0,), dtype=np.float32),
            )

        xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
        confs = boxes.conf.cpu().numpy().astype(np.float32)
        cls_ids = boxes.cls.cpu().numpy().astype(int)

        player_mask = (cls_ids == DETECTION.person_class_id) & (confs >= self.player_conf)
        ball_mask = (cls_ids == DETECTION.ball_class_id) & (confs >= self.ball_conf)

        # Filter out implausibly huge ball boxes (false positives like heads/logos > 8% of frame width)
        if np.any(ball_mask):
            frame_w = frame.shape[1]
            widths = xyxy[:, 2] - xyxy[:, 0]
            heights = xyxy[:, 3] - xyxy[:, 1]
            valid_ball_size = (widths <= frame_w * 0.08) & (heights <= frame_w * 0.08)
            ball_mask = ball_mask & valid_ball_size

        return FrameDetections(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            player_boxes=xyxy[player_mask],
            player_confs=confs[player_mask],
            ball_boxes=xyxy[ball_mask],
            ball_confs=confs[ball_mask],
        )


def detections_to_dataframe(detections_list: Sequence[FrameDetections]) -> pd.DataFrame:
    """Convert frame-level detections into a clean tabular DataFrame."""
    rows: List[Dict[str, Any]] = []
    for det in detections_list:
        for box, conf in zip(det.player_boxes, det.player_confs):
            rows.append(
                {
                    "frame_index": det.frame_index,
                    "timestamp_sec": round(det.timestamp_sec, 3),
                    "class_name": "player",
                    "confidence": round(float(conf), 4),
                    "x1": round(float(box[0]), 2),
                    "y1": round(float(box[1]), 2),
                    "x2": round(float(box[2]), 2),
                    "y2": round(float(box[3]), 2),
                }
            )
        for box, conf in zip(det.ball_boxes, det.ball_confs):
            rows.append(
                {
                    "frame_index": det.frame_index,
                    "timestamp_sec": round(det.timestamp_sec, 3),
                    "class_name": "ball",
                    "confidence": round(float(conf), 4),
                    "x1": round(float(box[0]), 2),
                    "y1": round(float(box[1]), 2),
                    "x2": round(float(box[2]), 2),
                    "y2": round(float(box[3]), 2),
                }
            )

    columns = [
        "frame_index",
        "timestamp_sec",
        "class_name",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
    ]
    return pd.DataFrame(rows, columns=columns)


def save_detections_csv(detections_list: Sequence[FrameDetections], output_path: str | Path) -> Path:
    """Persist detection results to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = detections_to_dataframe(detections_list)
    df.to_csv(path, index=False)
    return path
