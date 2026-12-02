"""
Page 1: Home Dashboard
Displays total frame-level Helmet/NoHelmet detections, simple detection charts,
and recent processing sessions from SQLite.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.backend_interface import (
    get_analysis_results,
    get_sessions_list,
    is_backend_connected,
)
from components.charts import (
    build_helmet_counts_chart,
    build_violation_breakdown_chart,
)
from components.ui_elements import (
    render_capability_card,
    render_empty_state,
    render_notice_banner,
    render_page_header,
    render_section_title,
    render_stat_card,
)


def render() -> None:
    connected = is_backend_connected()
    render_page_header(
        eyebrow="AI CCTV Safety Platform",
        title="Helmet Detection & NoHelmet Violation System",
        description=(
            "Direct YOLO11n CPU-optimized CCTV monitoring dashboard for Helmet and "
            "NoHelmet detection, annotated video output, violation evidence capture, and reporting."
        ),
        badge_text="Database Connected" if connected else "Backend Offline",
        badge_variant="success" if connected else "danger",
    )

    if not connected:
        render_notice_banner(
            title="Backend Unavailable",
            message="Could not locate the backend directory or SQLite database.",
            variant="demo",
        )
        return

    summary = get_analysis_results()
    sessions = get_sessions_list()

    render_section_title("Detection Overview (Frame-Level Totals)", icon_name="helmet")
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        render_stat_card(
            label="Total Detections",
            value=f"{summary.total_detections:,}",
            subtitle=f"Across {summary.total_sessions} session(s)",
            icon_name="helmet",
            badge_text="TOTAL",
            badge_variant="cyan",
        )
    with c2:
        render_stat_card(
            label="Helmet Detections",
            value=f"{summary.helmet_detections:,}",
            subtitle="Compliant frame-level detections",
            icon_name="shield",
            badge_text="HELMET",
            badge_variant="success",
        )
    with c3:
        render_stat_card(
            label="NoHelmet Detections",
            value=f"{summary.no_helmet_detections:,}",
            subtitle="Unprotected frame-level detections",
            icon_name="alert",
            badge_text="VIOLATION",
            badge_variant="danger" if summary.no_helmet_detections else "cyan",
        )
    with c4:
        render_stat_card(
            label="Evidence Captured",
            value=f"{summary.evidence_captured:,}",
            subtitle=f"{summary.needs_review:,} pending review",
            icon_name="file",
            badge_text="SQLITE",
            badge_variant="blue",
        )

    st.caption(
        "Note: Helmet/NoHelmet totals represent frame-level detections, while Evidence Captured uses lightweight "
        "head-box IoU/centroid event tracking with an occlusion grace window to avoid duplicate captures per continuous event."
    )

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)

    render_section_title("Active Pipeline", icon_name="shield")
    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        render_capability_card(
            title="YOLO11n Helmet Model",
            description=(
                "Trained on the cleaned EdgeVision motorcycle dataset with 2 classes: "
                "Helmet (Class 0) and NoHelmet (Class 1) at 640px resolution."
            ),
            icon_name="helmet",
        )
    with k2:
        render_capability_card(
            title="Direct CCTV Processing",
            description=(
                "Runs fused CPU inference directly per frame, draws green/red boxes with confidence "
                "scores, and renders an H.264 annotated MP4 video."
            ),
            icon_name="video",
        )
    with k3:
        render_capability_card(
            title="Event-Level Evidence & SQLite",
            description=(
                "Associates continuous NoHelmet riders across frames with an occlusion grace window "
                "so each continuous event captures one representative snapshot in SQLite."
            ),
            icon_name="file",
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    render_section_title("Helmet & NoHelmet Analytics", icon_name="video")
    if not summary.has_results:
        render_empty_state(
            title="No Recorded Sessions Yet",
            description="Open Analyze Video to process a CCTV clip and view detection charts here.",
            icon_name="video",
        )
    else:
        chart_l, chart_r = st.columns(2, gap="medium")
        with chart_l:
            with st.container(border=True):
                st.altair_chart(
                    build_helmet_counts_chart(summary.helmet_detections, summary.no_helmet_detections),
                    use_container_width=True,
                )
        with chart_r:
            with st.container(border=True):
                st.altair_chart(
                    build_violation_breakdown_chart(summary.helmet_detections, summary.no_helmet_detections),
                    use_container_width=True,
                )

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)
    render_section_title("Recent Processing Sessions", icon_name="file")
    if not sessions:
        render_empty_state(
            title="No Sessions Recorded",
            description="Processed CCTV videos will appear here chronologically.",
            icon_name="file",
        )
    else:
        df = pd.DataFrame(
            [
                {
                    "Session ID": s.get("session_id", ""),
                    "Video Name": s.get("video_name", ""),
                    "Date & Time": s.get("created_at", ""),
                    "Mode": s.get("processing_mode", "Balanced") or "Balanced",
                    "Frames": int(s.get("total_frames", 0) or 0),
                    "Total Detections": int(s.get("total_detections", 0) or 0),
                    "Helmet": int(s.get("helmet_detections", 0) or 0),
                    "NoHelmet": int(s.get("no_helmet_detections", 0) or 0),
                    "Evidence Saved": int(s.get("total_violations", 0) or 0),
                }
                for s in sessions[:12]
            ]
        )
        st.dataframe(df, use_container_width=True, hide_index=True)


render()
