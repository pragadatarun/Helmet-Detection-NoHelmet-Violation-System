"""
reports/csv_exporter.py
CSV Export Utilities for Helmet Detection Sessions and NoHelmet Violation Evidence.
"""

from pathlib import Path
from typing import Optional
import pandas as pd

from database.db_manager import DatabaseManager
from utils.logger import setup_logger

logger = setup_logger("CSVExporter")


class CSVExporter:
    """Exports Helmet/NoHelmet sessions and violation records to clean CSV files."""

    def __init__(self, db_manager: DatabaseManager):
        self.db = db_manager

    def export_violations_to_csv(
        self,
        output_path: str = "../reports/no_helmet_violations_export.csv",
        session_id: Optional[str] = None,
        violation_type: Optional[str] = "NO_HELMET",
    ) -> str:
        records = self.db.get_all_violations(
            session_id=session_id, violation_type=violation_type
        )
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)

        cols = [
            "violation_id",
            "event_id",
            "session_id",
            "video_name",
            "violation_type",
            "timestamp",
            "frame_number",
            "detection_confidence",
            "helmet_count",
            "no_helmet_count",
            "review_status",
            "evidence_annotated_path",
            "notes",
        ]
        if not records:
            df = pd.DataFrame(columns=cols)
        else:
            df = pd.DataFrame(records)
            df = df[[c for c in cols if c in df.columns]]

        df.to_csv(output_path, index=False, encoding="utf-8")
        logger.info(f"Exported {len(df)} NoHelmet evidence rows to '{output_path}'")
        return output_path

    def export_sessions_to_csv(
        self,
        output_path: str = "../reports/processing_sessions_export.csv",
    ) -> str:
        sessions = self.db.get_all_sessions()
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        cols = [
            "session_id",
            "video_name",
            "created_at",
            "total_frames",
            "fps",
            "total_detections",
            "helmet_detections",
            "no_helmet_detections",
            "total_violations",
            "processing_mode",
            "processing_time_sec",
            "output_video_path",
        ]
        if not sessions:
            df = pd.DataFrame(columns=cols)
        else:
            df = pd.DataFrame(sessions)
            df = df[[c for c in cols if c in df.columns]]

        df.to_csv(output_path, index=False, encoding="utf-8")
        logger.info(f"Exported {len(df)} processing sessions to '{output_path}'")
        return output_path
