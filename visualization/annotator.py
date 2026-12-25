"""Frame annotation utilities for FootVision AI."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config import THEME
from detection.detector import FrameDetections
from tracking.tracker import TrackedPlayers


def annotate_frame(
    frame_bgr: np.ndarray,
    tracked: TrackedPlayers,
    team_assignments: Dict[int, int],
    detections: Optional[FrameDetections] = None,
    team_names: Tuple[str, str] = ("Team A", "Team B"),
    show_confidence: bool = True,
    show_hud: bool = True,
) -> np.ndarray:
    """Draw player ellipses/boxes, track IDs, team colors, ball marker, and HUD."""
    annotated = frame_bgr.copy()

    for box, conf, tid in zip(tracked.boxes, tracked.confidences, tracked.track_ids):
        tid_int = int(tid)
        team_id = team_assignments.get(tid_int, -1)
        color = THEME.team_colors_bgr.get(team_id, (160, 160, 160))

        x1, y1, x2, y2 = [int(round(v)) for v in box]
        cx = int((x1 + x2) * 0.5)
        w_box = max(12, x2 - x1)

        # Draw foot ellipse for clean broadcast look + subtle bounding box
        cv2.ellipse(
            annotated,
            center=(cx, y2),
            axes=(int(w_box * 0.55), max(4, int(w_box * 0.18))),
            angle=0.0,
            startAngle=-45,
            endAngle=235,
            color=color,
            thickness=2,
            lineType=cv2.LINE_AA,
        )
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1, lineType=cv2.LINE_AA)

        team_tag = "A" if team_id == 0 else ("B" if team_id == 1 else "?")
        label = f"#{tid_int} [{team_tag}]"
        if show_confidence:
            label += f" {conf:.2f}"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ly = max(th + 6, y1)
        cv2.rectangle(annotated, (x1, ly - th - 6), (x1 + tw + 8, ly), color, -1)
        cv2.putText(
            annotated,
            label,
            (x1 + 4, ly - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Draw ball marker if detected
    ball_box = detections.best_ball_box if detections is not None else None
    ball_conf = detections.best_ball_conf if detections is not None else None
    if ball_box is not None:
        bx1, by1, bx2, by2 = [int(round(v)) for v in ball_box]
        bcx = int((bx1 + bx2) * 0.5)
        bcy = int((by1 + by2) * 0.5)
        ball_bgr = (21, 204, 250)  # Yellow-gold
        cv2.circle(annotated, (bcx, bcy), max(6, int((bx2 - bx1) * 0.6)), ball_bgr, 2, lineType=cv2.LINE_AA)
        pts = np.array([[bcx, by1 - 4], [bcx - 6, by1 - 14], [bcx + 6, by1 - 14]], dtype=np.int32)
        cv2.fillPoly(annotated, [pts], ball_bgr)
        if show_confidence and ball_conf is not None:
            cv2.putText(
                annotated,
                f"Ball {ball_conf:.2f}",
                (bx2 + 4, bcy + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                ball_bgr,
                1,
                cv2.LINE_AA,
            )

    if show_hud:
        team_a_count = sum(1 for tid in tracked.track_ids if team_assignments.get(int(tid), -1) == 0)
        team_b_count = sum(1 for tid in tracked.track_ids if team_assignments.get(int(tid), -1) == 1)
        hud_text = (
            f"FootVision AI | Frame {tracked.frame_index} | "
            f"{team_names[0]}: {team_a_count} | {team_names[1]}: {team_b_count} | "
            f"Ball: {'Detected' if ball_box is not None else 'Occluded'}"
        )
        cv2.rectangle(annotated, (10, 10), (min(annotated.shape[1] - 10, 680), 40), (15, 23, 42), -1)
        cv2.putText(
            annotated,
            hud_text,
            (18, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (243, 246, 252),
            1,
            cv2.LINE_AA,
        )

    return annotated
