"""Theme Loader & Sidebar Chrome Helpers."""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from components.backend_interface import BACKEND_ROOT, is_backend_connected

ROOT_DIR = Path(__file__).resolve().parent.parent
CSS_PATH = ROOT_DIR / "styles" / "main.css"
LOGO_PATH = ROOT_DIR / "assets" / "logo.svg"


def load_custom_styles() -> None:
    """Inject the custom dark navy & cyan CSS theme into the Streamlit page."""
    if CSS_PATH.exists():
        st.html(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>")


def render_sidebar_chrome() -> None:
    """Render brand identity and live backend status inside the sidebar."""
    logo_html = ""
    if LOGO_PATH.exists():
        encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
        logo_html = (
            f'<img src="data:image/svg+xml;base64,{encoded}" '
            f'alt="HelmetVision Logo" style="width:38px;height:38px;border-radius:10px;flex-shrink:0;" />'
        )

    connected = is_backend_connected()
    dot_class = "connected" if connected else "standby"
    status_label = "Backend Connected" if connected else "Backend Unavailable"
    status_detail = (
        "YOLO11n Helmet • OpenCV • SQLite"
        if connected
        else f"Not found: {BACKEND_ROOT}"
    )

    with st.sidebar:
        st.html(
            f"""
<div class="anpr-sidebar-brand">
  {logo_html}
  <div>
    <div class="anpr-sidebar-title">HelmetVision AI</div>
    <div class="anpr-sidebar-subtitle">Helmet &amp; Violation Monitor</div>
  </div>
</div>
"""
        )

        st.html(
            f"""
<div class="anpr-sidebar-status">
  <div style="font-weight:600;color:#E2E8F0;margin-bottom:4px;">
    <span class="anpr-status-dot {dot_class}"></span>{status_label}
  </div>
  <div style="font-size:0.74rem;color:#94A3B8;line-height:1.45;">
    {status_detail}
  </div>
</div>
"""
        )
