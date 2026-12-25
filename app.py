"""FootVision AI — Streamlit Sports Analytics Dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from analytics.pipeline import MatchPipeline, MatchResult
from analytics.player_analytics import compute_player_metrics, compute_team_summary, generate_heatmap_grid
from analytics.possession import compute_possession
from config import DETECTION, PATHS, PITCH, SUPPORTED_VIDEO_EXTENSIONS, THEME
from detection.detector import FootballDetector
from utils.export import build_match_report_dict, export_match_report_json, export_match_report_markdown
from utils.sample_generator import generate_synthetic_match_video
from video_processing.video_io import get_video_metadata
from visualization.charts import (
    heatmap_figure,
    pitch_positions_figure,
    player_distance_chart,
    possession_donut_chart,
    possession_timeline_chart,
)
from visualization.pitch import PitchCalibration, default_full_pitch_points

PATHS.ensure_dirs()

st.set_page_config(
    page_title="FootVision AI | Football Match Analytics",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = f"""
<style>
    .stApp {{
        background-color: {THEME.bg_primary};
        color: {THEME.text_primary};
    }}
    .fv-card {{
        background: linear-gradient(145deg, {THEME.bg_card}, {THEME.bg_secondary});
        border: 1px solid {THEME.border};
        border-radius: 12px;
        padding: 1.1rem 1.25rem;
        margin-bottom: 0.9rem;
    }}
    .fv-kpi-label {{
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {THEME.text_secondary};
        margin-bottom: 0.25rem;
    }}
    .fv-kpi-value {{
        font-size: 1.65rem;
        font-weight: 700;
        color: {THEME.text_primary};
    }}
    .fv-badge {{
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        background-color: rgba(16, 185, 129, 0.16);
        color: {THEME.accent_emerald};
        border: 1px solid rgba(16, 185, 129, 0.4);
    }}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _init_session_state() -> None:
    defaults = {
        "video_path": None,
        "match_result": None,
        "manual_overrides": {},
        "team_names": ("Team A", "Team B"),
        "pitch_calibration": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _kpi_card(label: str, value: str, sub: str = "") -> None:
    st.markdown(
        f"""
        <div class="fv-card">
            <div class="fv-kpi-label">{label}</div>
            <div class="fv-kpi-value">{value}</div>
            <div style="font-size:0.8rem;color:{THEME.text_secondary};margin-top:0.2rem;">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _require_result() -> Optional[MatchResult]:
    res: Optional[MatchResult] = st.session_state.get("match_result")
    if res is None:
        st.info("No processed match data yet. Upload or generate a video in **Video Upload** and run **Match Processing**.")
    return res


def page_home() -> None:
    st.markdown('<span class="fv-badge">AI-POWERED FOOTBALL ANALYTICS</span>', unsafe_allow_html=True)
    st.title("⚽ FootVision AI")
    st.caption("End-to-end computer vision & tactical telemetry system powered by YOLO11, ByteTrack, K-Means, and Homography.")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        _kpi_card("Object Detection", "YOLO11", "Players & football detection")
    with col2:
        _kpi_card("Multi-Object Tracking", "ByteTrack", "Persistent IDs & occlusion buffer")
    with col3:
        _kpi_card("Team Clustering", "K-Means (k=2)", "HSV grass masking + manual override")
    with col4:
        _kpi_card("Pitch Mapping", "Homography", "2D FIFA 105m × 68m projection")

    st.markdown("### Workflow")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="fv-card">
                <h4>1. Ingest & Configure</h4>
                <p style="color:#94A3B8;">Upload MP4, AVI, MOV, or MKV match footage (or generate a synthetic test clip), set frame sampling stride, and optionally calibrate 4 pitch corners.</p>
                <h4>2. AI Vision Pipeline</h4>
                <p style="color:#94A3B8;">Frames stream one-by-one without loading the full match into RAM. YOLO11 detects players and the ball; ByteTrack maintains player IDs across frames.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="fv-card">
                <h4>3. Team & Tactical Analytics</h4>
                <p style="color:#94A3B8;">Jersey colors are clustered into two teams with manual correction support. Distance, speed, heatmaps, and ball possession are computed with explicit uncertainty reporting.</p>
                <h4>4. Export & Scouting</h4>
                <p style="color:#94A3B8;">Download annotated match video, detections CSV, tracking CSV, player metrics CSV, JSON telemetry, and Markdown scouting reports.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def page_video_upload() -> None:
    st.header("📹 Video Upload & Fixture Setup")
    uploaded = st.file_uploader(
        "Upload a football match recording",
        type=[ext.lstrip(".") for ext in SUPPORTED_VIDEO_EXTENSIONS],
        help="Supported formats: MP4, AVI, MOV, MKV. Large videos are streamed frame-by-frame.",
    )

    if uploaded is not None:
        save_path = PATHS.sample_videos_dir / uploaded.name
        with open(save_path, "wb") as f:
            f.write(uploaded.getbuffer())
        st.session_state["video_path"] = str(save_path)
        st.success(f"Saved uploaded video to `{save_path}`")

    st.divider()
    st.subheader("Quick Demo / Test Fixture")
    col_a, col_b = st.columns([1, 2])
    with col_a:
        if st.button("Generate Synthetic Match Clip (3s)", use_container_width=True):
            fixture_path = PATHS.sample_videos_dir / "synthetic_match_3s.mp4"
            generate_synthetic_match_video(fixture_path, num_frames=75, fps=25.0)
            st.session_state["video_path"] = str(fixture_path)
            st.success(f"Generated sample clip: `{fixture_path.name}`")

    existing_samples = sorted(
        p for p in PATHS.sample_videos_dir.iterdir() if p.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    )
    with col_b:
        if existing_samples:
            chosen = st.selectbox(
                "Or select an existing video in sample_videos/",
                options=[str(p) for p in existing_samples],
                format_func=lambda s: Path(s).name,
            )
            if st.button("Load Selected Sample"):
                st.session_state["video_path"] = chosen
                st.success(f"Selected `{Path(chosen).name}`")

    current_video = st.session_state.get("video_path")
    if current_video and Path(current_video).exists():
        meta = get_video_metadata(current_video)
        st.markdown("### Active Video Metadata")
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            _kpi_card("Resolution", f"{meta.width}×{meta.height}", meta.path.name)
        with m2:
            _kpi_card("Frame Rate", f"{meta.fps:.2f} FPS", f"Codec: {meta.codec}")
        with m3:
            _kpi_card("Total Frames", f"{meta.total_frames:,}", "Streamed on disk")
        with m4:
            _kpi_card("Duration", f"{meta.duration_seconds:.1f} s", f"{meta.duration_seconds / 60:.1f} min")


def page_match_processing() -> None:
    st.header("⚙️ Match Processing Pipeline")
    current_video = st.session_state.get("video_path")
    if not current_video or not Path(current_video).exists():
        st.warning("Please upload or select a video in **Video Upload** first.")
        return

    meta = get_video_metadata(current_video)
    st.info(f"Ready to process **{meta.path.name}** ({meta.width}×{meta.height}, {meta.total_frames} frames @ {meta.fps:.1f} FPS)")

    c1, c2, c3 = st.columns(3)
    with c1:
        team_a = st.text_input("Team A Name", value=st.session_state["team_names"][0])
        team_b = st.text_input("Team B Name", value=st.session_state["team_names"][1])
        model_choice = st.selectbox("YOLO11 Model", ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"], index=0)
    with c2:
        sample_stride = st.number_input("Frame Sample Stride", min_value=1, max_value=30, value=2, help="Process every Nth frame to speed up long videos.")
        max_frames_opt = st.number_input("Max Sampled Frames (0 = all)", min_value=0, max_value=50000, value=60)
        resize_w = st.selectbox("Processing Width (px)", [None, 640, 960, 1280], index=2)
    with c3:
        player_conf = st.slider("Player Confidence", 0.10, 0.85, float(DETECTION.player_conf_threshold), 0.05)
        ball_conf = st.slider("Ball Confidence", 0.05, 0.80, float(DETECTION.ball_conf_threshold), 0.05)
        save_video = st.checkbox("Save Annotated Video", value=True)
        show_conf = st.checkbox("Draw Confidence Scores", value=True)

    with st.expander("Optional: Manual 4-Point Pitch Homography Calibration"):
        st.caption(
            "Enter 4 pixel coordinates (x, y) from the video frame corresponding to the 4 FIFA pitch corners "
            "(Top-Left [0,0], Top-Right [105,0], Bottom-Right [105,68], Bottom-Left [0,68])."
        )
        enable_cal = st.checkbox("Enable Manual Pitch Calibration", value=False)
        cal_obj: Optional[PitchCalibration] = None
        if enable_cal:
            w_ref, h_ref = meta.width, meta.height
            p1, p2, p3, p4 = st.columns(4)
            with p1:
                tl_x = st.number_input("TL X", value=int(w_ref * 0.08))
                tl_y = st.number_input("TL Y", value=int(h_ref * 0.15))
            with p2:
                tr_x = st.number_input("TR X", value=int(w_ref * 0.92))
                tr_y = st.number_input("TR Y", value=int(h_ref * 0.15))
            with p3:
                br_x = st.number_input("BR X", value=int(w_ref * 0.96))
                br_y = st.number_input("BR Y", value=int(h_ref * 0.90))
            with p4:
                bl_x = st.number_input("BL X", value=int(w_ref * 0.04))
                bl_y = st.number_input("BL Y", value=int(h_ref * 0.90))
            try:
                cal_obj = PitchCalibration.from_point_pairs(
                    [(tl_x, tl_y), (tr_x, tr_y), (br_x, br_y), (bl_x, bl_y)],
                    default_full_pitch_points(),
                )
            except Exception as exc:
                st.error(f"Calibration error: {exc}")

    if st.button("🚀 Run FootVision AI Pipeline", type="primary", use_container_width=True):
        st.session_state["team_names"] = (team_a, team_b)
        st.session_state["pitch_calibration"] = cal_obj

        progress_bar = st.progress(0, text="Initializing YOLO11 & ByteTrack...")
        detector = FootballDetector(
            model_path=model_choice,
            player_conf=player_conf,
            ball_conf=ball_conf,
        )
        pipeline = MatchPipeline(
            detector=detector,
            team_names=(team_a, team_b),
            pitch_calibration=cal_obj,
        )

        def on_progress(curr: int, total: int, msg: str) -> None:
            pct = min(100, int(round(curr / max(1, total) * 100)))
            progress_bar.progress(pct, text=f"{msg} ({curr}/{total})")

        result = pipeline.run(
            video_path=current_video,
            sample_stride=int(sample_stride),
            max_frames=int(max_frames_opt) if max_frames_opt > 0 else None,
            resize_width=resize_w,
            save_annotated_video=save_video,
            show_confidence=show_conf,
            manual_team_overrides=st.session_state["manual_overrides"],
            progress_callback=on_progress,
        )
        progress_bar.progress(100, text="Processing complete!")
        st.session_state["match_result"] = result
        st.success("Match processing completed successfully!")

    res: Optional[MatchResult] = st.session_state.get("match_result")
    if res is not None and res.annotated_video_path and res.annotated_video_path.exists():
        st.markdown("### Annotated Output Video")
        st.video(str(res.annotated_video_path))


def page_player_detection() -> None:
    st.header("🎯 Player & Ball Detection (YOLO11)")
    res = _require_result()
    if res is None:
        return

    df = res.detections_df
    c1, c2, c3 = st.columns(3)
    with c1:
        _kpi_card("Total Detections", f"{len(df):,}", f"Across {res.sampled_frames} sampled frames")
    with c2:
        p_cnt = int((df["class_name"] == "player").sum()) if not df.empty else 0
        _kpi_card("Player Detections", f"{p_cnt:,}", "COCO class: person")
    with c3:
        b_cnt = int((df["class_name"] == "ball").sum()) if not df.empty else 0
        _kpi_card("Ball Detections", f"{b_cnt:,}", f"Visibility: {res.possession_summary.ball_detection_rate_pct:.1f}%")

    if not df.empty:
        fig = px.histogram(
            df,
            x="confidence",
            color="class_name",
            nbins=20,
            title="Detection Confidence Distribution",
            color_discrete_map={"player": THEME.accent_cyan, "ball": THEME.ball_hex},
        )
        fig.update_layout(plot_bgcolor=THEME.bg_secondary, paper_bgcolor=THEME.bg_secondary, font=dict(color=THEME.text_primary))
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df.head(300), use_container_width=True)


def page_player_tracking() -> None:
    st.header("🛰️ Multi-Object Player Tracking (ByteTrack)")
    res = _require_result()
    if res is None:
        return

    st.info(
        "**Tracking Note:** ByteTrack uses Kalman filtering + IoU matching. During heavy occlusions "
        "(corners, crowded box) or long exits from camera view, ID switches can occur."
    )

    if res.track_summaries:
        summary_df = pd.DataFrame([s.__dict__ for s in res.track_summaries])
        c1, c2, c3 = st.columns(3)
        with c1:
            _kpi_card("Unique Track IDs", str(len(summary_df)), "Assigned by ByteTrack")
        with c2:
            _kpi_card("Avg Frames / Track", f"{summary_df['frames_seen'].mean():.1f}", "Track persistence")
        with c3:
            _kpi_card("Max Occlusion Gap", f"{summary_df['max_gap_frames'].max()} frames", "Recovered via buffer")

        st.dataframe(summary_df, use_container_width=True)

    if not res.tracks_df.empty:
        track_ids = sorted(res.tracks_df["track_id"].unique().tolist())
        selected_tid = st.selectbox("Inspect Player Trajectory (Track ID)", track_ids)
        sub = res.tracks_df[res.tracks_df["track_id"] == selected_tid].sort_values("frame_index")
        x_col = "pitch_x" if res.is_calibrated and "pitch_x" in sub.columns else "foot_x"
        y_col = "pitch_y" if res.is_calibrated and "pitch_y" in sub.columns else "foot_y"
        fig = px.line(sub, x=x_col, y=y_col, title=f"Trajectory — Player #{selected_tid}", markers=True)
        if not res.is_calibrated:
            fig.update_yaxes(autorange="reversed")
        fig.update_layout(plot_bgcolor=THEME.bg_secondary, paper_bgcolor=THEME.bg_secondary, font=dict(color=THEME.text_primary))
        st.plotly_chart(fig, use_container_width=True)


def page_team_analysis() -> None:
    st.header("👕 Team Classification & Manual Correction")
    res = _require_result()
    if res is None:
        return

    if res.tracks_df.empty:
        st.warning("No tracked players available.")
        return

    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Team Activity Summary")
        if not res.team_summary_df.empty:
            st.dataframe(res.team_summary_df, use_container_width=True)
        else:
            st.info("No players assigned to Team A / Team B yet.")

    with col2:
        st.subheader("Manual Team Override")
        track_ids = sorted(res.tracks_df["track_id"].unique().tolist())
        sel_tid = st.selectbox("Select Track ID to Reassign", track_ids)
        current_team = int(res.tracks_df[res.tracks_df["track_id"] == sel_tid]["team_id"].mode().iloc[0])
        st.caption(f"Current assignment for Track #{sel_tid}: **Team {current_team}** (`0={res.team_names[0]}`, `1={res.team_names[1]}`, `-1=Unassigned`)")

        new_team = st.radio(
            "New Team Assignment",
            options=[0, 1, -1],
            format_func=lambda v: {0: res.team_names[0], 1: res.team_names[1], -1: "Unassigned / Referee"}[v],
            horizontal=True,
        )
        if st.button("Apply Override & Recompute Analytics"):
            st.session_state["manual_overrides"][sel_tid] = new_team
            res.tracks_df.loc[res.tracks_df["track_id"] == sel_tid, "team_id"] = new_team
            res.player_metrics_df = compute_player_metrics(res.tracks_df, is_calibrated=res.is_calibrated)
            res.team_summary_df = compute_team_summary(res.player_metrics_df)
            res.possession_df, res.possession_summary = compute_possession(
                res.tracks_df, res.ball_df, use_pitch_coords=res.is_calibrated
            )
            st.success(f"Updated Track #{sel_tid} and recomputed team & possession analytics.")


def page_heatmaps() -> None:
    st.header("🔥 Player & Team Heatmaps")
    res = _require_result()
    if res is None or res.tracks_df.empty:
        return

    scope = st.radio("Heatmap Scope", ["All Players", "By Team", "Single Player"], horizontal=True)
    tid_arg: Optional[int] = None
    team_arg: Optional[int] = None

    if scope == "By Team":
        team_arg = st.selectbox("Select Team", [0, 1], format_func=lambda v: res.team_names[v])
    elif scope == "Single Player":
        tid_arg = st.selectbox("Select Track ID", sorted(res.tracks_df["track_id"].unique().tolist()))

    grid, x_range, y_range = generate_heatmap_grid(
        res.tracks_df,
        track_id=tid_arg,
        team_id=team_arg,
        use_pitch_coords=res.is_calibrated,
        frame_size=(res.metadata.width, res.metadata.height),
    )
    fig = heatmap_figure(
        grid,
        x_range=x_range,
        y_range=y_range,
        title=f"Spatial Activity Heatmap ({scope})",
        use_pitch_coords=res.is_calibrated,
    )
    st.plotly_chart(fig, use_container_width=True)


def page_pitch_visualization() -> None:
    st.header("🏟️ 2D Football Pitch Visualization")
    res = _require_result()
    if res is None or res.tracks_df.empty:
        return

    mode_badge = "Calibrated FIFA Pitch (meters)" if res.is_calibrated else "Uncalibrated Image Plane (pixels — enable homography in Match Processing for meters)"
    st.caption(f"Coordinate Mode: **{mode_badge}**")

    frames = sorted(res.tracks_df["frame_index"].unique().tolist())
    sel_frame = st.select_slider("Select Sampled Frame", options=frames, value=frames[0])
    fig = pitch_positions_figure(
        res.tracks_df,
        res.ball_df,
        frame_index=sel_frame,
        use_pitch_coords=res.is_calibrated,
        team_names=res.team_names,
    )
    st.plotly_chart(fig, use_container_width=True)


def page_match_statistics() -> None:
    st.header("📊 Match Statistics & Exports")
    res = _require_result()
    if res is None:
        return

    ps = res.possession_summary
    if ps.ball_detection_rate_pct < 70.0:
        st.warning(ps.uncertainty_note)
    else:
        st.info(ps.uncertainty_note)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _kpi_card(res.team_names[0], f"{ps.team_a_possession_pct:.1f}%", f"{ps.team_a_frames} frames")
    with c2:
        _kpi_card(res.team_names[1], f"{ps.team_b_possession_pct:.1f}%", f"{ps.team_b_frames} frames")
    with c3:
        _kpi_card("Ball Visibility", f"{ps.ball_detection_rate_pct:.1f}%", f"{ps.ball_occluded_frames} occluded")
    with c4:
        _kpi_card("Measurement Mode", "Meters" if res.is_calibrated else "Pixels", "Homography status")

    col_l, col_r = st.columns(2)
    with col_l:
        st.plotly_chart(possession_donut_chart(ps, res.team_names), use_container_width=True)
    with col_r:
        st.plotly_chart(possession_timeline_chart(res.possession_df, res.team_names), use_container_width=True)

    st.plotly_chart(player_distance_chart(res.player_metrics_df, use_calibrated=res.is_calibrated), use_container_width=True)

    st.subheader("Player Kinematics & Distance Table")
    st.dataframe(res.player_metrics_df, use_container_width=True)

    st.subheader("Download Reports & CSVs")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.download_button(
            "⬇️ Detections CSV",
            data=res.detections_df.to_csv(index=False),
            file_name=res.detections_csv_path.name,
            mime="text/csv",
            use_container_width=True,
        )
    with d2:
        st.download_button(
            "⬇️ Tracks CSV",
            data=res.tracks_df.to_csv(index=False),
            file_name=res.tracks_csv_path.name,
            mime="text/csv",
            use_container_width=True,
        )
    with d3:
        st.download_button(
            "⬇️ Player Metrics CSV",
            data=res.player_metrics_df.to_csv(index=False),
            file_name=res.player_metrics_csv_path.name,
            mime="text/csv",
            use_container_width=True,
        )
    with d4:
        md_report = export_match_report_markdown(res)
        st.download_button(
            "⬇️ Scouting Report (.md)",
            data=md_report,
            file_name=f"{res.metadata.path.stem}_report.md",
            mime="text/markdown",
            use_container_width=True,
        )


def main() -> None:
    _init_session_state()

    with st.sidebar:
        st.markdown("## ⚽ FootVision AI")
        st.caption("Football Match Analytics System")
        page = st.radio(
            "Navigation",
            [
                "Home",
                "Video Upload",
                "Match Processing",
                "Player Detection",
                "Player Tracking",
                "Team Analysis",
                "Player Heatmaps",
                "Pitch Visualization",
                "Match Statistics",
            ],
        )
        st.divider()
        vp = st.session_state.get("video_path")
        st.caption(f"**Video:** `{Path(vp).name}`" if vp else "**Video:** None loaded")
        st.caption(f"**Processed:** {'Yes' if st.session_state.get('match_result') else 'No'}")

    pages = {
        "Home": page_home,
        "Video Upload": page_video_upload,
        "Match Processing": page_match_processing,
        "Player Detection": page_player_detection,
        "Player Tracking": page_player_tracking,
        "Team Analysis": page_team_analysis,
        "Player Heatmaps": page_heatmaps,
        "Pitch Visualization": page_pitch_visualization,
        "Match Statistics": page_match_statistics,
    }
    pages[page]()


if __name__ == "__main__":
    main()
