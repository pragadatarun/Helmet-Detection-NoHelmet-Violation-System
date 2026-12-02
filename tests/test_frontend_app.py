"""
tests/test_frontend_app.py
End-to-end Streamlit UI & backend integration tests for the simplified HelmetVision AI dashboard.
"""

import os
from pathlib import Path
import sys

import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_ROOT = PROJECT_ROOT / "frontend"
_mirror_env = os.environ.get("REDESIGNED_DASHBOARD_ROOT")
REDESIGNED_ROOT = Path(_mirror_env) if _mirror_env else None

if str(FRONTEND_ROOT) not in sys.path:
    sys.path.insert(0, str(FRONTEND_ROOT))

from components.backend_interface import (
    PROCESSING_MODES,
    AnalysisOptions,
    export_sessions_csv,
    export_violations_csv,
    get_analysis_results,
    get_datewise_summary,
    get_sample_videos,
    is_backend_connected,
)


def test_backend_connection_and_exports():
    assert is_backend_connected() is True
    assert PROCESSING_MODES == {"Balanced": 1, "Fast Preview": 3}
    opts = AnalysisOptions()
    assert opts.processing_mode == "Balanced" and opts.frame_stride == 1 and opts.max_frames == 0

    samples = get_sample_videos()
    assert len(samples) >= 1

    summary = get_analysis_results()
    assert summary.connected is True

    v_csv = export_violations_csv().decode("utf-8")
    assert "detection_confidence" in v_csv
    assert "plate_number" not in v_csv

    s_csv = export_sessions_csv().decode("utf-8")
    assert "helmet_detections" in s_csv and "no_helmet_detections" in s_csv

    assert isinstance(get_datewise_summary(), list)


def _assert_page_renders_cleanly(page_rel: str) -> AppTest:
    at = AppTest.from_file(str(FRONTEND_ROOT / page_rel), default_timeout=20)
    at.run()
    assert not at.exception, f"Uncaught exception rendering {page_rel}: {at.exception}"
    return at


def test_all_four_dashboard_pages_render():
    for rel in (
        "pages/home.py",
        "pages/analyze_video.py",
        "pages/nohelmet_evidence.py",
        "pages/reports_dashboard.py",
    ):
        _assert_page_renders_cleanly(rel)


@pytest.mark.skipif(
    REDESIGNED_ROOT is None or not REDESIGNED_ROOT.exists(),
    reason="Optional external dashboard mirror not present",
)
def test_redesigned_dashboard_mirror_renders():
    assert REDESIGNED_ROOT is not None
    assert (REDESIGNED_ROOT / "app.py").exists()
    assert (REDESIGNED_ROOT / "pages" / "nohelmet_evidence.py").exists()
    for rel in (
        "pages/home.py",
        "pages/analyze_video.py",
        "pages/nohelmet_evidence.py",
        "pages/reports_dashboard.py",
    ):
        at = AppTest.from_file(str(REDESIGNED_ROOT / rel), default_timeout=20)
        at.run()
        assert not at.exception, f"Uncaught exception in Redesigned_Dashboard/{rel}: {at.exception}"


def test_dashboard_pages_exclude_obsolete_anpr_widgets():
    for rel in ("pages/home.py", "pages/analyze_video.py", "pages/nohelmet_evidence.py", "pages/reports_dashboard.py"):
        at = _assert_page_renders_cleanly(rel)
        markdown_text = " ".join(m.value for m in at.markdown).lower()
        assert "easyocr" not in markdown_text
        assert "bytetrack" not in markdown_text
        assert "plate crop" not in markdown_text
