"""Synthetic football match clip generator for testing and demo fixtures."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


def generate_synthetic_match_video(
    output_path: str | Path,
    num_frames: int = 75,
    fps: float = 25.0,
    size: Tuple[int, int] = (960, 540),
) -> Path:
    """Generate a realistic synthetic football pitch clip with moving players and ball.

    Intended as a deterministic test fixture and quick demo clip; never fabricates
    AI detection results (YOLO11/detectors still run on the generated frames).
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    w, h = size

    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create synthetic video at {out}")

    # 6 Team A (blue) and 6 Team B (red) players
    rng = np.random.default_rng(42)
    team_a_pos = np.column_stack([rng.uniform(140, 440, 6), rng.uniform(90, 450, 6)])
    team_b_pos = np.column_stack([rng.uniform(520, 820, 6), rng.uniform(90, 450, 6)])
    team_a_vel = rng.uniform(-2.8, 2.8, (6, 2))
    team_b_vel = rng.uniform(-2.8, 2.8, (6, 2))

    ball_pos = np.array([w * 0.5, h * 0.5], dtype=np.float64)
    ball_vel = np.array([4.2, 2.5], dtype=np.float64)

    try:
        for _ in range(num_frames):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            # Pitch green stripes
            stripe_w = w // 10
            for i in range(10):
                color = (42, 118, 42) if i % 2 == 0 else (36, 104, 36)
                frame[:, i * stripe_w : (i + 1) * stripe_w] = color

            # Pitch markings
            cv2.rectangle(frame, (40, 40), (w - 40, h - 40), (235, 240, 235), 2)
            cv2.line(frame, (w // 2, 40), (w // 2, h - 40), (235, 240, 235), 2)
            cv2.circle(frame, (w // 2, h // 2), 65, (235, 240, 235), 2)
            cv2.rectangle(frame, (40, h // 2 - 110), (165, h // 2 + 110), (235, 240, 235), 2)
            cv2.rectangle(frame, (w - 165, h // 2 - 110), (w - 40, h // 2 + 110), (235, 240, 235), 2)

            # Update and draw players (torso + head + legs silhouette)
            for pos_arr, vel_arr, jersey_bgr in [
                (team_a_pos, team_a_vel, (220, 100, 30)),
                (team_b_pos, team_b_vel, (40, 40, 220)),
            ]:
                pos_arr += vel_arr
                for idx in range(len(pos_arr)):
                    if pos_arr[idx, 0] < 70 or pos_arr[idx, 0] > w - 70:
                        vel_arr[idx, 0] *= -1
                    if pos_arr[idx, 1] < 70 or pos_arr[idx, 1] > h - 70:
                        vel_arr[idx, 1] *= -1
                    cx, cy = int(pos_arr[idx, 0]), int(pos_arr[idx, 1])
                    # Legs
                    cv2.rectangle(frame, (cx - 6, cy + 8), (cx - 1, cy + 22), (30, 30, 30), -1)
                    cv2.rectangle(frame, (cx + 1, cy + 8), (cx + 6, cy + 22), (30, 30, 30), -1)
                    # Jersey torso
                    cv2.rectangle(frame, (cx - 9, cy - 10), (cx + 9, cy + 9), jersey_bgr, -1)
                    # Head
                    cv2.circle(frame, (cx, cy - 16), 5, (180, 200, 225), -1)

            # Update and draw ball
            ball_pos += ball_vel
            if ball_pos[0] < 60 or ball_pos[0] > w - 60:
                ball_vel[0] *= -1
            if ball_pos[1] < 60 or ball_pos[1] > h - 60:
                ball_vel[1] *= -1
            cv2.circle(frame, (int(ball_pos[0]), int(ball_pos[1])), 7, (250, 250, 250), -1)
            cv2.circle(frame, (int(ball_pos[0]), int(ball_pos[1])), 7, (20, 20, 20), 1)

            writer.write(frame)
    finally:
        writer.release()

    return out
