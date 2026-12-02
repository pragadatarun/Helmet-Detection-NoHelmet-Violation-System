"""
utils/time_utils.py
Timestamp utilities, frame-to-time math, and ISO datetime formatters.
"""

from datetime import datetime
from typing import Optional


def get_current_iso_timestamp() -> str:
    """
    Returns current local datetime in ISO 8601 string format (YYYY-MM-DDTHH:MM:SS).
    """
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def format_timestamp_for_display(iso_str: Optional[str] = None) -> str:
    """
    Formats ISO timestamp string into human-readable format: DD-Mon-YYYY HH:MM:SS.
    """
    if not iso_str:
        dt = datetime.now()
    else:
        try:
            dt = datetime.fromisoformat(iso_str)
        except Exception:
            return iso_str
    return dt.strftime("%d-%b-%Y %H:%M:%S")


def frame_to_video_time(frame_index: int, fps: float) -> str:
    """
    Converts frame index and video FPS into HH:MM:SS format.
    """
    if fps <= 0:
        return "00:00:00"
    total_seconds = int(frame_index / fps)
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"
