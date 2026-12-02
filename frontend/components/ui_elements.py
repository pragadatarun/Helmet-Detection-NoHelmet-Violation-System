"""Reusable UI Components for the Helmet Detection & Violation Dashboard."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

import streamlit as st

from components.backend_interface import DetectionRecord

ICONS = {
    "helmet": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M4 14a8 8 0 1 1 16 0v2a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2v-2z"/>'
        '<path d="M10 14h9"/><path d="M12 6v4"/></svg>'
    ),
    "info": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>'
    ),
    "alert": (
        '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>'
        '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>'
    ),
    "video": (
        '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="2" y="5" width="14" height="14" rx="2"/><path d="m16 10 6-3v10l-6-3z"/></svg>'
    ),
    "shield": (
        '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '<path d="m9 12 2 2 4-4"/></svg>'
    ),
    "file": (
        '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>'
    ),
}


def render_page_header(
    eyebrow: str,
    title: str,
    description: str,
    badge_text: Optional[str] = None,
    badge_variant: str = "cyan",
) -> None:
    badge_html = (
        f'<span class="anpr-pill anpr-pill-{html.escape(badge_variant)}">{html.escape(badge_text)}</span>'
        if badge_text
        else ""
    )
    st.html(
        f"""
<div class="anpr-page-header">
  <div>
    <div class="anpr-eyebrow">{html.escape(eyebrow)}</div>
    <h1 class="anpr-page-title">{html.escape(title)}</h1>
    <p class="anpr-page-desc">{html.escape(description)}</p>
  </div>
  <div>{badge_html}</div>
</div>
"""
    )


def render_notice_banner(message: str, variant: str = "info", title: Optional[str] = None) -> None:
    icon = ICONS["alert"] if variant == "demo" else ICONS["info"]
    css_class = "anpr-banner-demo" if variant == "demo" else "anpr-banner-info"
    title_html = f"<strong>{html.escape(title)}:</strong> " if title else ""
    st.html(
        f"""
<div class="anpr-banner {css_class}">
  <div style="margin-top:2px;flex-shrink:0;">{icon}</div>
  <div>{title_html}{html.escape(message)}</div>
</div>
"""
    )


def render_stat_card(
    label: str,
    value: str,
    subtitle: str,
    icon_name: str = "helmet",
    badge_text: Optional[str] = None,
    badge_variant: str = "cyan",
) -> None:
    icon = ICONS.get(icon_name, ICONS["helmet"])
    badge_html = (
        f'<span class="anpr-pill anpr-pill-{html.escape(badge_variant)}">{html.escape(badge_text)}</span>'
        if badge_text
        else ""
    )
    st.html(
        f"""
<div class="anpr-stat-card">
  <div class="anpr-stat-top">
    <div class="anpr-stat-icon">{icon}</div>
    {badge_html}
  </div>
  <div class="anpr-stat-value">{html.escape(str(value))}</div>
  <div class="anpr-stat-label">{html.escape(label)}</div>
  <div class="anpr-stat-sub">{html.escape(subtitle)}</div>
</div>
"""
    )


def render_capability_card(title: str, description: str, icon_name: str = "helmet") -> None:
    icon = ICONS.get(icon_name, ICONS["helmet"])
    st.html(
        f"""
<div class="anpr-cap-card">
  <div class="anpr-cap-header">
    <div class="anpr-cap-icon">{icon}</div>
    <h3 class="anpr-cap-title">{html.escape(title)}</h3>
  </div>
  <p class="anpr-cap-text">{html.escape(description)}</p>
</div>
"""
    )


def render_empty_state(title: str, description: str, icon_name: str = "video") -> None:
    icon = ICONS.get(icon_name, ICONS["video"])
    st.html(
        f"""
<div class="anpr-empty-state">
  <div class="anpr-empty-icon">{icon}</div>
  <h3 class="anpr-empty-title">{html.escape(title)}</h3>
  <p class="anpr-empty-desc">{html.escape(description)}</p>
</div>
"""
    )


def render_section_title(title: str, icon_name: str = "shield") -> None:
    icon = ICONS.get(icon_name, ICONS["shield"])
    st.html(
        f"""
<div class="anpr-section-title">
  <span style="color:#22D3EE;display:inline-flex;">{icon}</span>
  <span>{html.escape(title)}</span>
</div>
"""
    )


def render_image_preview(image_path: Optional[str], caption: str = "") -> None:
    if not image_path:
        st.caption("No snapshot available on disk.")
        return
    path = Path(image_path)
    if not path.exists():
        st.caption(f"Image not found: {path.name}")
        return
    st.image(str(path), caption=caption or None, use_container_width=True)


def render_record_card(record: DetectionRecord) -> None:
    """Render a clean NoHelmet violation evidence card from SQLite."""
    status_upper = record.status_label.upper()
    if "SUSPECTED" in status_upper:
        status_variant = "danger"
    elif "REVIEW" in status_upper and "NEED" in status_upper:
        status_variant = "warning"
    elif "REVIEWED" in status_upper or "VERIFIED" in status_upper:
        status_variant = "success"
    else:
        status_variant = "cyan"

    det_pct = int(round(max(0.0, min(1.0, record.confidence)) * 100))
    ev_pill = (
        f'<span class="anpr-pill anpr-pill-cyan">Event #{record.event_id}</span>'
        if getattr(record, "event_id", 0) > 0
        else ""
    )

    with st.container(border=True):
        col_img, col_info = st.columns([1.05, 1.35], gap="medium")

        with col_img:
            render_image_preview(
                record.evidence_image,
                caption=f"{record.record_id} • Annotated CCTV Frame (Frame {record.frame_number})",
            )

        with col_info:
            st.html(
                f"""
<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:0.7rem;">
  <div class="anpr-plate-chip">{html.escape(record.record_id)} • NoHelmet</div>
  <div style="display:flex;flex-wrap:wrap;gap:6px;align-items:center;">
    {ev_pill}
    <span class="anpr-pill anpr-pill-blue">Frame #{record.frame_number}</span>
    <span class="anpr-pill anpr-pill-{status_variant}">{html.escape(record.status_label)}</span>
  </div>
</div>

<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin-bottom:0.75rem;">
  <div style="background:rgba(8,14,26,0.65);border:1px solid rgba(148,163,184,0.12);border-radius:8px;padding:8px 10px;">
    <div style="font-size:0.72rem;color:#64748B;text-transform:uppercase;letter-spacing:0.05em;">Video &amp; Session</div>
    <div style="font-size:0.84rem;font-weight:600;color:#F1F5F9;margin-top:3px;">
      {html.escape(record.video_name)} ({html.escape(record.session_id)})
    </div>
  </div>
  <div style="background:rgba(8,14,26,0.65);border:1px solid rgba(148,163,184,0.12);border-radius:8px;padding:8px 10px;">
    <div style="font-size:0.72rem;color:#64748B;text-transform:uppercase;letter-spacing:0.05em;">Captured Timestamp</div>
    <div style="font-size:0.84rem;font-weight:600;color:#E2E8F0;margin-top:3px;">
      {html.escape(record.timestamp)}
    </div>
  </div>
</div>

<div class="anpr-confidence-wrap">
  <div class="anpr-confidence-meta">
    <span>NoHelmet Detection Confidence</span>
    <span style="color:#E2E8F0;font-weight:600;">{det_pct}%</span>
  </div>
  <div class="anpr-confidence-track">
    <div class="anpr-confidence-fill" style="width:{det_pct}%;"></div>
  </div>
</div>
"""
            )
            if record.notes:
                st.caption(f"Notes: {record.notes}")

            if record.evidence_original_image:
                with st.expander("View Original Unaltered CCTV Frame", expanded=False):
                    render_image_preview(
                        record.evidence_original_image,
                        caption=f"Original Frame #{record.frame_number}",
                    )
