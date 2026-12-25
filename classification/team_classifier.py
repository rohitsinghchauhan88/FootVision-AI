"""Jersey color extraction and K-means team classification with manual override."""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from sklearn.cluster import KMeans


def extract_jersey_color(frame_bgr: np.ndarray, box_xyxy: np.ndarray) -> Optional[np.ndarray]:
    """Extract dominant RGB jersey color from the upper-torso crop, masking pitch green."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None

    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)

    bw = x2 - x1
    bh = y2 - y1
    if bw < 6 or bh < 10:
        return None

    # Upper-torso region: vertically 18%-55%, horizontally 25%-75%
    tx1 = x1 + int(bw * 0.25)
    tx2 = x1 + int(bw * 0.75)
    ty1 = y1 + int(bh * 0.18)
    ty2 = y1 + int(bh * 0.55)

    crop = frame_bgr[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Mask typical green pitch hues (H in [30, 90], S >= 35, V >= 35)
    green_mask = (
        (hsv[:, :, 0] >= 30)
        & (hsv[:, :, 0] <= 90)
        & (hsv[:, :, 1] >= 35)
        & (hsv[:, :, 2] >= 35)
    )
    valid_pixels = crop[~green_mask]
    if len(valid_pixels) < 8:
        valid_pixels = crop.reshape(-1, 3)

    # Convert BGR -> RGB and take median to be robust against outliers
    median_bgr = np.median(valid_pixels, axis=0)
    return median_bgr[::-1].astype(np.float32)


class TeamClassifier:
    """Unsupervised K-means (k=2) team classifier with track-level voting and manual overrides."""

    def __init__(self, team_names: Tuple[str, str] = ("Team A", "Team B")) -> None:
        self.team_names = team_names
        self._kmeans: Optional[KMeans] = None
        self._track_votes: Dict[int, Counter] = defaultdict(Counter)
        self._manual_overrides: Dict[int, int] = {}
        self._team_rgb_centers: Optional[np.ndarray] = None

    @property
    def is_fitted(self) -> bool:
        return self._kmeans is not None

    @property
    def team_rgb_centers(self) -> Optional[np.ndarray]:
        return self._team_rgb_centers

    def fit(self, jersey_colors: Iterable[np.ndarray]) -> bool:
        """Fit 2-cluster K-means on extracted RGB jersey colors."""
        samples = np.array([c for c in jersey_colors if c is not None], dtype=np.float32)
        if len(samples) < 2:
            return False

        # If all samples are identical, K-means cannot meaningfully separate 2 teams
        if np.allclose(np.std(samples, axis=0), 0.0, atol=1.0):
            return False

        kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
        kmeans.fit(samples)
        self._kmeans = kmeans
        self._team_rgb_centers = kmeans.cluster_centers_.astype(np.float32)
        return True

    def predict_color(self, rgb_color: Optional[np.ndarray]) -> int:
        """Predict team index (0 or 1), or -1 if unfitted / invalid."""
        if self._kmeans is None or rgb_color is None:
            return -1
        label = int(self._kmeans.predict(rgb_color.reshape(1, -1))[0])
        return label

    def assign_frame_teams(
        self,
        frame_bgr: np.ndarray,
        boxes: np.ndarray,
        track_ids: np.ndarray,
    ) -> Dict[int, int]:
        """Classify tracked players in a frame and update per-track vote history."""
        assignments: Dict[int, int] = {}
        if len(boxes) == 0:
            return assignments

        extracted: List[Tuple[int, Optional[np.ndarray]]] = []
        for box, tid in zip(boxes, track_ids):
            tid_int = int(tid)
            color = extract_jersey_color(frame_bgr, box)
            extracted.append((tid_int, color))

        # Auto-fit on first frame with enough diverse samples if not yet fitted
        if not self.is_fitted:
            valid_colors = [c for _, c in extracted if c is not None]
            self.fit(valid_colors)

        for tid_int, color in extracted:
            if tid_int in self._manual_overrides:
                assignments[tid_int] = self._manual_overrides[tid_int]
                continue

            pred = self.predict_color(color)
            if pred in (0, 1):
                self._track_votes[tid_int][pred] += 1
                assignments[tid_int] = self.get_track_team(tid_int)
            else:
                assignments[tid_int] = self.get_track_team(tid_int)

        return assignments

    def get_track_team(self, track_id: int) -> int:
        """Return manual override if set, else majority-voted team for track_id, else -1."""
        if track_id in self._manual_overrides:
            return self._manual_overrides[track_id]
        votes = self._track_votes.get(track_id)
        if not votes:
            return -1
        return int(votes.most_common(1)[0][0])

    def set_manual_override(self, track_id: int, team_id: int) -> None:
        """Manually assign a track_id to team 0, team 1, or -1 (unassigned/referee)."""
        if team_id not in (-1, 0, 1):
            raise ValueError("team_id must be 0, 1, or -1")
        self._manual_overrides[int(track_id)] = int(team_id)

    def clear_manual_overrides(self) -> None:
        self._manual_overrides.clear()

    def get_all_track_assignments(self) -> Dict[int, int]:
        """Return final team assignment for every seen track_id."""
        all_ids = set(self._track_votes.keys()) | set(self._manual_overrides.keys())
        return {tid: self.get_track_team(tid) for tid in sorted(all_ids)}
