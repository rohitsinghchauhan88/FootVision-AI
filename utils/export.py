"""Report and CSV export helpers for FootVision AI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from analytics.pipeline import MatchResult


def build_match_report_dict(result: MatchResult) -> Dict[str, Any]:
    """Build a structured JSON-serializable summary of match analytics."""
    ps = result.possession_summary
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "video": {
            "filename": result.metadata.path.name,
            "resolution": f"{result.metadata.width}x{result.metadata.height}",
            "fps": round(result.metadata.fps, 2),
            "total_frames": result.metadata.total_frames,
            "sampled_frames": result.sampled_frames,
            "duration_seconds": round(result.metadata.duration_seconds, 2),
        },
        "calibration": {
            "is_calibrated": result.is_calibrated,
            "measurement_mode": "Calibrated (meters)" if result.is_calibrated else "Uncalibrated (pixels)",
        },
        "teams": {
            "team_a_name": result.team_names[0],
            "team_b_name": result.team_names[1],
            "unique_tracks": len(result.track_summaries),
        },
        "possession": {
            "team_a_pct": ps.team_a_possession_pct,
            "team_b_pct": ps.team_b_possession_pct,
            "ball_detection_rate_pct": ps.ball_detection_rate_pct,
            "ball_occluded_frames": ps.ball_occluded_frames,
            "uncertainty_note": ps.uncertainty_note,
        },
        "top_players": result.player_metrics_df.head(10).to_dict(orient="records"),
    }


def export_match_report_json(result: MatchResult, output_path: str | Path) -> Path:
    """Save match analytics summary as JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = build_match_report_dict(result)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path


def export_match_report_markdown(result: MatchResult) -> str:
    """Generate a downloadable Markdown scouting report."""
    ps = result.possession_summary
    mode = "Calibrated (meters / km/h)" if result.is_calibrated else "Uncalibrated (pixels / px/s)"
    lines = [
        f"# FootVision AI — Match Analytics Report",
        f"",
        f"**Match Video:** `{result.metadata.path.name}`  ",
        f"**Resolution:** {result.metadata.width}x{result.metadata.height} @ {result.metadata.fps:.1f} FPS  ",
        f"**Sampled Frames:** {result.sampled_frames}  ",
        f"**Measurement Mode:** {mode}",
        f"",
        f"## Possession Summary",
        f"- **{result.team_names[0]}:** {ps.team_a_possession_pct:.1f}%",
        f"- **{result.team_names[1]}:** {ps.team_b_possession_pct:.1f}%",
        f"- **Ball Detection Rate:** {ps.ball_detection_rate_pct:.1f}% ({ps.ball_occluded_frames} occluded frames)",
        f"- **Reliability Note:** {ps.uncertainty_note}",
        f"",
        f"## Top Tracked Players",
        result.player_metrics_df.head(10).to_markdown(index=False) if not result.player_metrics_df.empty else "_No tracked players._",
    ]
    return "\n".join(lines)
