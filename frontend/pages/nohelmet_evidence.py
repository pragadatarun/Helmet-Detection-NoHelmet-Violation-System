"""
Page 3: NoHelmet Evidence
Browse saved NoHelmet violation screenshots, inspect confidence, frame number,
and timestamp, and update officer verification status in SQLite.
"""

from __future__ import annotations

from typing import Optional

import streamlit as st

from components.backend_interface import (
    get_analysis_results,
    get_sessions_list,
    is_backend_connected,
    update_violation_review,
)
from components.ui_elements import (
    render_empty_state,
    render_notice_banner,
    render_page_header,
    render_record_card,
    render_section_title,
)


def render() -> None:
    connected = is_backend_connected()
    render_page_header(
        eyebrow="Violation Evidence Audit",
        title="NoHelmet Evidence Gallery",
        description=(
            "Inspect saved NoHelmet violation frames, verify detection confidence scores "
            "and timestamps, and record review status in SQLite."
        ),
        badge_text="Evidence Registry" if connected else "Backend Offline",
        badge_variant="blue" if connected else "danger",
    )

    if not connected:
        render_notice_banner(
            title="Backend Unavailable",
            message="Could not connect to the SQLite database.",
            variant="demo",
        )
        return

    sessions = get_sessions_list()
    if not sessions:
        render_empty_state(
            title="No Evidence Captured Yet",
            description="Process a video on Analyze Video to capture NoHelmet violation frames.",
            icon_name="alert",
        )
        return

    session_options = {"All Sessions": None}
    for s in sessions:
        lbl = f"{s['video_name']} ({s['session_id']}) — {int(s.get('total_violations', 0) or 0)} evidence"
        session_options[lbl] = s["session_id"]

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.3, 1.0, 0.9])
        with c1:
            chosen_sess = st.selectbox("Filter by Session", options=list(session_options.keys()), key="ev_sess_filter")
            selected_session_id: Optional[str] = session_options[chosen_sess]
        with c2:
            status_filter = st.selectbox(
                "Officer Review Status",
                options=["ALL", "SUSPECTED VIOLATION", "NEEDS HUMAN REVIEW", "REVIEWED", "DISMISSED"],
                key="ev_status_filter",
            )
        with c3:
            min_conf_pct = st.slider("Min Confidence (%)", 0, 100, 0, 5, key="ev_min_conf")

    summary = get_analysis_results(session_id=selected_session_id)
    filtered = [
        r
        for r in summary.records
        if (status_filter == "ALL" or r.status_label == status_filter)
        and int(round(r.confidence * 100)) >= min_conf_pct
    ]

    render_section_title(f"Captured Evidence Frames ({len(filtered)})", icon_name="alert")
    if not filtered:
        render_empty_state(
            title="No Matching NoHelmet Evidence",
            description="Adjust filters above or analyze another traffic clip.",
            icon_name="shield",
        )
        return

    for record in filtered[:30]:
        render_record_card(record)

    if len(filtered) > 30:
        st.info(f"Showing the latest 30 of {len(filtered)} matching evidence items. Filter by session to inspect earlier frames.")

    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
    render_section_title("Officer Verification Update", icon_name="shield")
    with st.form("helmet_officer_review_form"):
        f1, f2, f3 = st.columns([1.0, 1.0, 2.0])
        id_map = {r.record_id: int(r.record_id.split("-")[1]) for r in filtered}
        with f1:
            chosen_rec = st.selectbox("Evidence ID", options=list(id_map.keys()))
        with f2:
            new_status = st.selectbox(
                "Review Status",
                options=["REVIEWED", "NEEDS HUMAN REVIEW", "DISMISSED", "SUSPECTED VIOLATION"],
            )
        with f3:
            notes = st.text_input("Officer Notes", placeholder="Optional verification note...")

        if st.form_submit_button("Update Review Status", type="primary"):
            update_violation_review(
                violation_id=id_map[chosen_rec],
                new_status=new_status,
                notes=notes.strip() or None,
            )
            st.success(f"{chosen_rec} updated to '{new_status}'.")
            st.rerun()


render()
