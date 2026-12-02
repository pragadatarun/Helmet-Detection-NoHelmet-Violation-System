"""
HelmetVision AI — Helmet Detection & NoHelmet Violation Monitoring Dashboard
Run with:
    streamlit run frontend/app.py
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "6")
os.environ.setdefault("MKL_NUM_THREADS", "6")

import streamlit as st

from components.navigation import load_custom_styles, render_sidebar_chrome


st.set_page_config(
    page_title="HelmetVision AI | Helmet & Violation Monitor",
    page_icon=":material/health_and_safety:",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_custom_styles()

pages = [
    st.Page(
        "pages/home.py",
        title="Home Dashboard",
        icon=":material/space_dashboard:",
        default=True,
    ),
    st.Page(
        "pages/analyze_video.py",
        title="Analyze Video",
        icon=":material/smart_display:",
    ),
    st.Page(
        "pages/nohelmet_evidence.py",
        title="NoHelmet Evidence",
        icon=":material/photo_library:",
    ),
    st.Page(
        "pages/reports_dashboard.py",
        title="Reports",
        icon=":material/summarize:",
    ),
]

nav = st.navigation(pages, position="sidebar")
render_sidebar_chrome()
nav.run()
