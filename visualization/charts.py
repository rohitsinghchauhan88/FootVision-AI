"""Plotly dark-theme sports analytics charts for FootVision AI."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from analytics.possession import PossessionSummary
from config import THEME
from visualization.pitch import create_plotly_pitch


def _apply_dark_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(color=THEME.text_primary, size=15)),
        plot_bgcolor=THEME.bg_secondary,
        paper_bgcolor=THEME.bg_secondary,
        font=dict(color=THEME.text_primary),
        height=height,
        margin=dict(l=40, r=25, t=50, b=40),
        legend=dict(font=dict(color=THEME.text_primary)),
    )
    fig.update_xaxes(gridcolor="#1E293B", zerolinecolor="#334155")
    fig.update_yaxes(gridcolor="#1E293B", zerolinecolor="#334155")
    return fig


def possession_donut_chart(
    summary: PossessionSummary,
    team_names: Tuple[str, str] = ("Team A", "Team B"),
) -> go.Figure:
    """Create a dark donut chart of estimated team possession."""
    fig = go.Figure(
        data=[
            go.Pie(
                labels=[team_names[0], team_names[1]],
                values=[summary.team_a_possession_pct, summary.team_b_possession_pct],
                hole=0.62,
                marker=dict(colors=[THEME.team_a_hex, THEME.team_b_hex]),
                textinfo="label+percent",
                textfont=dict(color=THEME.text_primary, size=13),
            )
        ]
    )
    return _apply_dark_layout(fig, "Estimated Team Possession (%)", height=340)


def possession_timeline_chart(
    possession_df: pd.DataFrame,
    team_names: Tuple[str, str] = ("Team A", "Team B"),
) -> go.Figure:
    """Plot rolling ball possession over match time."""
    fig = go.Figure()
    if possession_df.empty:
        return _apply_dark_layout(fig, "Possession Timeline", height=320)

    df = possession_df.copy()
    df["team_a"] = (df["owner_team_id"] == 0).astype(float) * 100.0
    df["team_b"] = (df["owner_team_id"] == 1).astype(float) * 100.0
    window = max(3, min(15, len(df) // 4 or 3))
    df["team_a_roll"] = df["team_a"].rolling(window, min_periods=1).mean()
    df["team_b_roll"] = df["team_b"].rolling(window, min_periods=1).mean()

    fig.add_trace(
        go.Scatter(
            x=df["timestamp_sec"],
            y=df["team_a_roll"],
            name=team_names[0],
            line=dict(color=THEME.team_a_hex, width=2.5),
            fill="tozeroy",
            fillcolor="rgba(59, 130, 246, 0.15)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["timestamp_sec"],
            y=df["team_b_roll"],
            name=team_names[1],
            line=dict(color=THEME.team_b_hex, width=2.5),
            fill="tozeroy",
            fillcolor="rgba(239, 68, 68, 0.15)",
        )
    )
    fig.update_xaxes(title_text="Time (s)")
    fig.update_yaxes(title_text="Rolling Possession (%)", range=[0, 105])
    return _apply_dark_layout(fig, "Possession Momentum Over Time", height=320)


def player_distance_chart(
    player_metrics_df: pd.DataFrame,
    top_n: int = 12,
    use_calibrated: bool = False,
) -> go.Figure:
    """Bar chart comparing top tracked players by distance travelled."""
    if player_metrics_df.empty:
        return _apply_dark_layout(go.Figure(), "Player Distance Comparison", height=360)

    metric_col = "total_distance_m" if (use_calibrated and player_metrics_df["total_distance_m"].notna().any()) else "total_distance_px"
    unit = "m" if metric_col == "total_distance_m" else "px"
    df = player_metrics_df.head(top_n).copy()
    df["player"] = df["track_id"].apply(lambda x: f"Player #{x}")

    fig = px.bar(
        df,
        x="player",
        y=metric_col,
        color="team_label",
        color_discrete_map={
            "Team A": THEME.team_a_hex,
            "Team B": THEME.team_b_hex,
            "Unassigned": "#64748B",
        },
        labels={metric_col: f"Distance ({unit})", "player": "Tracked Player", "team_label": "Team"},
    )
    return _apply_dark_layout(fig, f"Top Players by Distance Travelled ({unit})", height=360)


def heatmap_figure(
    grid: np.ndarray,
    x_range: Tuple[float, float],
    y_range: Tuple[float, float],
    title: str = "Spatial Activity Heatmap",
    use_pitch_coords: bool = False,
) -> go.Figure:
    """Render a 2D spatial heatmap (either on FIFA pitch or image coordinates)."""
    x_coords = np.linspace(x_range[0], x_range[1], grid.shape[1])
    y_coords = np.linspace(y_range[0], y_range[1], grid.shape[0])

    if use_pitch_coords:
        fig = create_plotly_pitch(title=title)
        fig.add_trace(
            go.Heatmap(
                x=x_coords,
                y=y_coords,
                z=grid,
                colorscale="YlOrRd",
                opacity=0.65,
                showscale=True,
                colorbar=dict(title="Density", tickfont=dict(color=THEME.text_primary)),
            )
        )
        return fig

    fig = go.Figure(
        data=go.Heatmap(
            x=x_coords,
            y=y_coords,
            z=grid,
            colorscale="YlOrRd",
            colorbar=dict(title="Density"),
        )
    )
    fig.update_yaxes(autorange="reversed", title_text="Image Y (px)")
    fig.update_xaxes(title_text="Image X (px)")
    return _apply_dark_layout(fig, title, height=420)


def pitch_positions_figure(
    tracks_df: pd.DataFrame,
    ball_df: Optional[pd.DataFrame],
    frame_index: int,
    use_pitch_coords: bool = False,
    team_names: Tuple[str, str] = ("Team A", "Team B"),
) -> go.Figure:
    """Plot player positions and ball on a 2D pitch (or image plane if uncalibrated) for a frame."""
    frame_players = tracks_df[tracks_df["frame_index"] == frame_index]
    if use_pitch_coords and {"pitch_x", "pitch_y"}.issubset(tracks_df.columns):
        fig = create_plotly_pitch(title=f"2D Pitch Map — Frame {frame_index} (Calibrated Meters)")
        x_col, y_col = "pitch_x", "pitch_y"
    else:
        fig = go.Figure()
        x_col, y_col = "foot_x", "foot_y"
        fig.update_yaxes(autorange="reversed", title_text="Image Y (px)")
        fig.update_xaxes(title_text="Image X (px)")
        _apply_dark_layout(fig, f"2D Player Map — Frame {frame_index} (Uncalibrated Pixels)", height=450)

    for team_id, name, color in [
        (0, team_names[0], THEME.team_a_hex),
        (1, team_names[1], THEME.team_b_hex),
        (-1, "Unassigned", "#94A3B8"),
    ]:
        sub = frame_players[frame_players["team_id"] == team_id]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub[x_col],
                y=sub[y_col],
                mode="markers+text",
                name=name,
                text=[f"#{tid}" for tid in sub["track_id"]],
                textposition="top center",
                textfont=dict(color="#F8FAFC", size=11),
                marker=dict(size=13, color=color, line=dict(width=1.5, color="#FFFFFF")),
            )
        )

    if ball_df is not None and not ball_df.empty:
        b_row = ball_df[(ball_df["frame_index"] == frame_index) & (ball_df["detected"])]
        if not b_row.empty:
            bx_col = "ball_pitch_x" if (use_pitch_coords and "ball_pitch_x" in b_row.columns) else "ball_x"
            by_col = "ball_pitch_y" if (use_pitch_coords and "ball_pitch_y" in b_row.columns) else "ball_y"
            if pd.notna(b_row[bx_col].iloc[0]) and pd.notna(b_row[by_col].iloc[0]):
                fig.add_trace(
                    go.Scatter(
                        x=b_row[bx_col],
                        y=b_row[by_col],
                        mode="markers",
                        name="Ball",
                        marker=dict(size=11, color=THEME.ball_hex, symbol="circle", line=dict(width=1.5, color="#000000")),
                    )
                )

    return fig
