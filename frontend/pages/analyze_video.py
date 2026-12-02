"""
Page 2: Analyze Video
Upload a CCTV clip or select a sample video, run direct YOLO11n Helmet/NoHelmet
detection, watch live progress, preview/download annotated H.264 video, and view
detection statistics + saved NoHelmet evidence.
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, Optional

import streamlit as st

from components.backend_interface import (
    PROCESSING_MODES,
    AnalysisOptions,
    AnalysisSummary,
    analyze_video,
    get_sample_videos,
    is_backend_connected,
)
from components.ui_elements import (
    render_empty_state,
    render_notice_banner,
    render_page_header,
    render_record_card,
    render_section_title,
    render_stat_card,
)


def _format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:d}h {mins:02d}m {rem:02d}s"
    if mins > 0:
        return f"{mins:d}m {rem:02d}s"
    return f"{rem:d}s"


def render() -> None:
    connected = is_backend_connected()
    render_page_header(
        eyebrow="Direct CCTV Video Inference",
        title="Analyze CCTV Video",
        description=(
            "Upload a CCTV video or pick a sample clip to run direct YOLO11n Helmet / NoHelmet "
            "detection, generate annotated video output, and save NoHelmet evidence."
        ),
        badge_text="Pipeline Ready" if connected else "Backend Offline",
        badge_variant="success" if connected else "danger",
    )

    if not connected:
        render_notice_banner(
            title="Backend Unavailable",
            message="The backend directory could not be located.",
            variant="demo",
        )
        return

    left_col, right_col = st.columns([1.3, 1.0], gap="large")
    selected_source: Optional[Any] = None
    selected_name: str = ""
    source_kind: str = ""

    with left_col:
        render_section_title("1. Select CCTV Video", icon_name="video")
        tab_upload, tab_sample = st.tabs(["Upload CCTV Video", "Sample Videos"])

        with tab_upload:
            uploaded_file = st.file_uploader(
                "Upload CCTV Video",
                type=["mp4", "avi", "mov", "mkv"],
                help="Drag and drop MP4, AVI, MOV, or MKV footage.",
            )
            if uploaded_file is not None:
                selected_source = uploaded_file
                selected_name = uploaded_file.name
                source_kind = "Uploaded Video"
                st.success(f"Selected file: {uploaded_file.name}")

        with tab_sample:
            samples = get_sample_videos()
            if samples:
                labels = [f"{s['name']} ({s['filename']})" for s in samples]
                chosen = st.selectbox(
                    "Choose a sample clip from input_videos/",
                    options=["-- Select a sample video --"] + labels,
                )
                if chosen != "-- Select a sample video --":
                    item = samples[labels.index(chosen)]
                    if selected_source is None:
                        selected_source = item["path"]
                        selected_name = item["filename"]
                        source_kind = "Sample Clip"
                    st.info(f"Sample selected: {item['filename']}")
            else:
                render_empty_state(
                    title="No Sample Videos Found",
                    description="Place .mp4/.avi sample clips inside input_videos/ to use them here.",
                    icon_name="video",
                )

    with right_col:
        render_section_title("2. Processing Settings", icon_name="helmet")
        with st.container(border=True):
            mode_options = {
                "Balanced (Full Video • Stride 1 — Default)": ("Balanced", PROCESSING_MODES["Balanced"]),
                "Fast Preview (Stride 3 — Faster CPU Preview)": ("Fast Preview", PROCESSING_MODES["Fast Preview"]),
            }
            chosen_mode = st.radio(
                "Processing Mode",
                options=list(mode_options.keys()),
                index=0,
                key="helmet_processing_mode",
            )
            mode_name, frame_stride = mode_options[chosen_mode]

            max_frames = st.number_input(
                "Max Frames Limit (0 = Full Video)",
                min_value=0,
                max_value=100000,
                value=0,
                step=50,
                key="helmet_max_frames",
            )

            st.caption(
                f"Active Model: **YOLO11n (`helmet_yolo11n.pt`)** • Mode: **{mode_name} (Stride {frame_stride})**"
            )
            start_clicked = st.button("Start Processing", type="primary", use_container_width=True)

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    render_section_title("Input Video Preview", icon_name="video")
    if selected_source is not None:
        with st.container(border=True):
            st.caption(f"Previewing ({source_kind}): **{selected_name}**")
            st.video(selected_source)
    else:
        render_empty_state(
            title="No Video Selected",
            description="Upload a video or pick a sample clip above to preview it.",
            icon_name="video",
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    render_section_title("Processing Progress & Results", icon_name="helmet")

    if start_clicked:
        if selected_source is None:
            st.error("Please upload or select a video before clicking Start Processing.")
        else:
            options = AnalysisOptions(
                processing_mode=mode_name,
                frame_stride=int(frame_stride),
                max_frames=int(max_frames),
            )
            progress_bar = st.progress(0.0, text="Loading YOLO11n Helmet model...")
            status_text = st.empty()

            row1 = st.columns(4)
            m_frames, m_fps, m_eta, m_total = [c.empty() for c in row1]
            row2 = st.columns(3)
            m_helmet, m_no_helmet, m_ev = [c.empty() for c in row2]

            t0 = time.perf_counter()
            tick = {"last_n": 0}

            def _on_progress(curr: int, total: int, pct: float, metrics: Dict[str, Any]) -> None:
                tick["last_n"] += 1
                has_total = total is not None and total > 0
                if tick["last_n"] != 1 and (not has_total or curr < total) and tick["last_n"] % 4 != 0:
                    return
                elapsed = max(0.001, time.perf_counter() - t0)
                avg_fps = curr / elapsed
                clamped = max(0.0, min(1.0, float(pct))) if has_total else 0.0
                eta = _format_duration(max(0, total - curr) / avg_fps) if (has_total and avg_fps > 0) else "Unknown"
                frame_lbl = f"{curr} / {total}" if has_total else f"{curr}"

                progress_bar.progress(clamped, text=f"{mode_name} • {clamped*100:.1f}% • Frames {frame_lbl}")
                status_text.caption(f"Elapsed: **{_format_duration(elapsed)}** | Avg throughput: **{avg_fps:.2f} FPS** | ETA: **{eta}**")

                m_frames.metric("Frames Processed", frame_lbl)
                m_fps.metric("Processing FPS", f"{avg_fps:.2f}")
                m_eta.metric("Est. Remaining", eta)
                m_total.metric("Total Detections", metrics.get("total_detections", 0))

                m_helmet.metric("Helmet Detections", metrics.get("helmet_detections", 0))
                m_no_helmet.metric("NoHelmet Detections", metrics.get("no_helmet_detections", 0))
                m_ev.metric("Evidence Saved", metrics.get("violations_count", 0))

            res = analyze_video(selected_source, options=options, progress_callback=_on_progress)
            if res.get("status") != "completed":
                progress_bar.empty()
                st.error(res.get("message", "Video processing failed."))
            else:
                progress_bar.progress(1.0, text="Processing completed.")
                st.session_state["last_helmet_run"] = res
                st.success(res["message"])

    last_run = st.session_state.get("last_helmet_run")
    if isinstance(last_run, dict) and last_run.get("status") == "completed":
        summary: AnalysisSummary = last_run["summary"]
        raw = last_run.get("raw_result", {})

        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_stat_card("Total Detections", f"{summary.total_detections:,}", f"Processed {summary.processed_frame_count} frame(s)", "helmet", "TOTAL", "cyan")
        with k2:
            render_stat_card("Helmet Detections", f"{summary.helmet_detections:,}", "Green Helmet boxes", "shield", "HELMET", "success")
        with k3:
            render_stat_card("NoHelmet Detections", f"{summary.no_helmet_detections:,}", "Red NoHelmet boxes", "alert", "VIOLATION", "danger" if summary.no_helmet_detections else "cyan")
        with k4:
            render_stat_card("Evidence Snapshots", f"{summary.evidence_captured:,}", f"Runtime {summary.processing_time_sec:.2f}s ({raw.get('processing_fps', 0)} FPS)", "file", "EVIDENCE", "blue")

        st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)
        render_section_title("Annotated Video Output", icon_name="video")
        out_path = summary.processed_video_path or summary.raw_output_video_path
        if out_path and os.path.exists(out_path):
            with st.container(border=True):
                st.caption(
                    f"Output Codec: `{summary.output_codec or 'mp4v'}` | Status: **{summary.processing_status}**"
                )
                if summary.is_browser_playable:
                    st.video(out_path)
                else:
                    st.warning("Browser H.264 playback unavailable; use the Download button below.")
                with open(out_path, "rb") as fh:
                    st.download_button(
                        label="Download Annotated MP4",
                        data=fh.read(),
                        file_name=os.path.basename(out_path),
                        mime="video/mp4",
                        type="primary",
                    )

        if summary.records:
            st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)
            render_section_title(f"Captured NoHelmet Evidence ({len(summary.records)})", icon_name="alert")
            for rec in summary.records[:6]:
                render_record_card(rec)


render()
