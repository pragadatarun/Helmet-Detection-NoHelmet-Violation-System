"""
Page 4: Reports
Processing history, Helmet/NoHelmet statistics, date-wise summaries,
processed video downloads, and CSV exports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import streamlit as st

from components.backend_interface import (
    ensure_browser_playable_mp4,
    export_sessions_csv,
    export_violations_csv,
    get_analysis_results,
    get_datewise_summary,
    get_sessions_list,
    is_backend_connected,
    list_processed_videos,
)
from components.charts import (
    build_helmet_counts_chart,
    build_violation_breakdown_chart,
)
from components.ui_elements import (
    render_empty_state,
    render_notice_banner,
    render_page_header,
    render_section_title,
    render_stat_card,
)


def render() -> None:
    connected = is_backend_connected()
    render_page_header(
        eyebrow="Summaries & CSV Export",
        title="Helmet Detection Reports",
        description=(
            "Review processing history, Helmet vs NoHelmet detection totals, date-wise summaries, "
            "and export CSV reports or annotated output videos."
        ),
        badge_text="Reports Ready" if connected else "Backend Offline",
        badge_variant="cyan" if connected else "danger",
    )

    if not connected:
        render_notice_banner(
            title="Backend Unavailable",
            message="Could not connect to the backend SQLite database.",
            variant="demo",
        )
        return

    sessions = get_sessions_list()
    if not sessions:
        render_empty_state(
            title="No Reports Available Yet",
            description="Process a video on Analyze Video to generate detection summaries and CSV exports.",
            icon_name="file",
        )
        return

    session_options = {"All Sessions": None}
    for s in sessions:
        lbl = f"{s['video_name']} ({s['session_id']}) — {s.get('created_at', '')[:10]}"
        session_options[lbl] = s["session_id"]

    chosen = st.selectbox("Select Session Scope", options=list(session_options.keys()), key="rep_session_scope")
    selected_session_id: Optional[str] = session_options[chosen]

    summary = get_analysis_results(session_id=selected_session_id)
    datewise = get_datewise_summary(session_id=selected_session_id)

    render_section_title("Helmet & NoHelmet Summary", icon_name="helmet")
    c1, c2, c3, c4 = st.columns(4, gap="medium")
    with c1:
        render_stat_card("Total Detections", f"{summary.total_detections:,}", f"{summary.total_sessions} session(s)", "helmet", "TOTAL", "cyan")
    with c2:
        render_stat_card("Helmet Detections", f"{summary.helmet_detections:,}", "Compliant heads", "shield", "HELMET", "success")
    with c3:
        render_stat_card("NoHelmet Detections", f"{summary.no_helmet_detections:,}", "Unhelmeted heads", "alert", "VIOLATION", "danger" if summary.no_helmet_detections else "cyan")
    with c4:
        render_stat_card("Evidence Snapshots", f"{summary.evidence_captured:,}", "Saved in SQLite", "file", "SQLITE", "blue")

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)
    cl, cr = st.columns(2, gap="medium")
    with cl:
        with st.container(border=True):
            st.altair_chart(
                build_helmet_counts_chart(summary.helmet_detections, summary.no_helmet_detections),
                use_container_width=True,
            )
    with cr:
        with st.container(border=True):
            st.altair_chart(
                build_violation_breakdown_chart(summary.helmet_detections, summary.no_helmet_detections),
                use_container_width=True,
            )

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)
    render_section_title("Date-Wise Summary", icon_name="file")
    if datewise:
        dw_df = pd.DataFrame(
            [
                {
                    "Date": d.get("session_date", ""),
                    "Videos Processed": int(d.get("videos_processed", 0) or 0),
                    "Total Frames": int(d.get("total_frames", 0) or 0),
                    "Total Detections": int(d.get("total_detections", 0) or 0),
                    "Helmet Detections": int(d.get("helmet_detections", 0) or 0),
                    "NoHelmet Detections": int(d.get("no_helmet_detections", 0) or 0),
                    "Evidence Saved": int(d.get("evidence_saved", 0) or 0),
                }
                for d in datewise
            ]
        )
        st.dataframe(dw_df, use_container_width=True, hide_index=True)

    render_section_title("Processing History", icon_name="video")
    filtered_sessions = [
        s for s in sessions if (selected_session_id is None or s.get("session_id") == selected_session_id)
    ]
    sess_df = pd.DataFrame(
        [
            {
                "Session ID": s.get("session_id", ""),
                "Video Name": s.get("video_name", ""),
                "Timestamp": s.get("created_at", ""),
                "Mode": s.get("processing_mode", "Balanced") or "Balanced",
                "Frames": int(s.get("total_frames", 0) or 0),
                "Total Detections": int(s.get("total_detections", 0) or 0),
                "Helmet": int(s.get("helmet_detections", 0) or 0),
                "NoHelmet": int(s.get("no_helmet_detections", 0) or 0),
                "Evidence Saved": int(s.get("total_violations", 0) or 0),
                "Runtime (s)": float(s.get("processing_time_sec", 0.0) or 0.0),
            }
            for s in filtered_sessions
        ]
    )
    st.dataframe(sess_df, use_container_width=True, hide_index=True)

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)
    render_section_title("CSV Exports", icon_name="file")
    ex1, ex2 = st.columns(2, gap="medium")
    with ex1:
        st.download_button(
            label=f"Export NoHelmet Evidence CSV ({len(summary.records)})",
            data=export_violations_csv(session_id=selected_session_id),
            file_name=f"nohelmet_evidence_{selected_session_id or 'all'}.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )
    with ex2:
        st.download_button(
            label=f"Export Processing Sessions CSV ({len(sessions)})",
            data=export_sessions_csv(),
            file_name="helmet_processing_sessions.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)
    render_section_title("Annotated Output Videos", icon_name="video")
    videos = list_processed_videos()
    if selected_session_id:
        videos = [p for p in videos if selected_session_id[:8] in p.name] or videos[:1]
    if not videos:
        render_empty_state(
            title="No Output Videos Yet",
            description="Annotated MP4 clips saved during video analysis appear here.",
            icon_name="video",
        )
    else:
        v_map = {f"{p.name} ({p.stat().st_size / (1024*1024):.1f} MB)": p for p in videos}
        picked = st.selectbox("Select Output Video", options=list(v_map.keys()), key="rep_video_picker")
        v_path: Path = v_map[picked]
        playable_path, is_ok, _ = ensure_browser_playable_mp4(str(v_path))
        if playable_path and is_ok:
            st.video(playable_path)
        else:
            st.info("Download MP4 below for local media-player playback.")
        st.download_button(
            label=f"Download {v_path.name}",
            data=v_path.read_bytes(),
            file_name=v_path.name,
            mime="video/mp4",
        )


render()
