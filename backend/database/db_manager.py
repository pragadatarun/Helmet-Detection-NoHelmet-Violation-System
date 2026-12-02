"""
database/db_manager.py
Thread-safe, backward-compatible SQLite persistence for Helmet & NoHelmet monitoring.
Preserves all historical records and smoothly adds helmet metric columns.
"""

from contextlib import contextmanager
from pathlib import Path
import sqlite3
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd

from utils.logger import setup_logger

logger = setup_logger("DatabaseManager")

DEFAULT_DB_PATH = str(Path(__file__).resolve().parent / "traffic_violations.db")
DEFAULT_SCHEMA_PATH = str(Path(__file__).resolve().parent / "schema.sql")


class DatabaseManager:
    """Manages SQLite connections, safe schema migrations, and CRUD queries."""

    def __init__(
        self,
        db_path: str = DEFAULT_DB_PATH,
        schema_path: str = DEFAULT_SCHEMA_PATH,
    ):
        self.db_path = self._resolve_path(db_path)
        self.schema_path = self._resolve_path(schema_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize_schema()

    @staticmethod
    def _resolve_path(path_str: str) -> str:
        p = Path(path_str)
        if p.is_absolute() or p.exists():
            return str(p)
        backend_dir = Path(__file__).resolve().parent.parent
        cand = backend_dir / path_str
        return str(cand)

    @contextmanager
    def _get_connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _ensure_column(
        self,
        conn: sqlite3.Connection,
        table: str,
        column: str,
        col_def: str,
    ) -> None:
        existing = {
            row["name"] for row in conn.execute(f"PRAGMA table_info({table});").fetchall()
        }
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_def};")

    def _initialize_schema(self) -> None:
        """Create tables if missing and safely add new helmet columns if upgrading."""
        with self._get_connection() as conn:
            if Path(self.schema_path).exists():
                schema_sql = Path(self.schema_path).read_text(encoding="utf-8")
                conn.executescript(schema_sql)

            # Safe backward-compatible column upgrades on existing DBs
            session_upgrades = [
                ("total_detections", "INTEGER DEFAULT 0"),
                ("helmet_detections", "INTEGER DEFAULT 0"),
                ("no_helmet_detections", "INTEGER DEFAULT 0"),
                ("output_video_path", "TEXT DEFAULT ''"),
                ("processing_time_sec", "REAL DEFAULT 0.0"),
                ("processing_mode", "TEXT DEFAULT 'Balanced'"),
            ]
            for col, ddl in session_upgrades:
                self._ensure_column(conn, "sessions", col, ddl)

            violation_upgrades = [
                ("event_id", "INTEGER DEFAULT 0"),
                ("helmet_count", "INTEGER DEFAULT 0"),
                ("no_helmet_count", "INTEGER DEFAULT 1"),
            ]
            for col, ddl in violation_upgrades:
                self._ensure_column(conn, "violations", col, ddl)

            conn.commit()
        logger.info(f"Database initialized at '{self.db_path}'")

    # ----------------- SESSION OPERATIONS -----------------

    def insert_session(
        self,
        session_id: str,
        video_name: str,
        created_at: str,
        total_frames: int = 0,
        fps: float = 30.0,
        processing_mode: str = "Balanced",
    ) -> None:
        query = """
            INSERT OR REPLACE INTO sessions (
                session_id, video_name, created_at, total_frames, fps,
                total_vehicles, total_violations, total_detections,
                helmet_detections, no_helmet_detections,
                output_video_path, processing_time_sec, processing_mode
            ) VALUES (?, ?, ?, ?, ?, 0, 0, 0, 0, 0, '', 0.0, ?);
        """
        with self._get_connection() as conn:
            conn.execute(
                query,
                (session_id, video_name, created_at, total_frames, fps, processing_mode),
            )
            conn.commit()

    def update_session_totals(
        self,
        session_id: str,
        total_vehicles: int = 0,
        total_violations: int = 0,
        total_detections: int = 0,
        helmet_detections: int = 0,
        no_helmet_detections: int = 0,
        output_video_path: str = "",
        processing_time_sec: float = 0.0,
    ) -> None:
        query = """
            UPDATE sessions
            SET total_vehicles = ?,
                total_violations = ?,
                total_detections = ?,
                helmet_detections = ?,
                no_helmet_detections = ?,
                output_video_path = ?,
                processing_time_sec = ?
            WHERE session_id = ?;
        """
        with self._get_connection() as conn:
            conn.execute(
                query,
                (
                    total_vehicles,
                    total_violations,
                    total_detections,
                    helmet_detections,
                    no_helmet_detections,
                    output_video_path,
                    processing_time_sec,
                    session_id,
                ),
            )
            conn.commit()

    def get_all_sessions(self) -> List[Dict[str, Any]]:
        query = "SELECT * FROM sessions ORDER BY created_at DESC;"
        with self._get_connection() as conn:
            return [dict(row) for row in conn.execute(query).fetchall()]

    # ----------------- VIOLATION OPERATIONS -----------------

    def insert_violation(
        self,
        session_id: str,
        violation_type: str = "NO_HELMET",
        timestamp: str = "",
        frame_number: int = 0,
        detection_confidence: float = 0.0,
        evidence_original_path: str = "",
        evidence_annotated_path: str = "",
        review_status: str = "SUSPECTED VIOLATION",
        notes: str = "",
        helmet_count: int = 0,
        no_helmet_count: int = 1,
        # Kept optional for backward compatibility with existing tests/callers
        track_id: int = 0,
        event_id: int = 0,
        plate_number: str = "N/A",
        ocr_confidence: float = 0.0,
        signal_state: str = "N/A",
        plate_crop_path: str = "",
    ) -> int:
        resolved_event_id = int(event_id or track_id or 0)
        resolved_track_id = int(track_id or event_id or 0)
        query = """
            INSERT INTO violations (
                session_id, track_id, event_id, violation_type, timestamp, frame_number,
                plate_number, ocr_confidence, detection_confidence, signal_state,
                evidence_original_path, evidence_annotated_path, plate_crop_path,
                review_status, notes, helmet_count, no_helmet_count
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                query,
                (
                    session_id,
                    resolved_track_id,
                    resolved_event_id,
                    violation_type,
                    timestamp,
                    frame_number,
                    plate_number,
                    ocr_confidence,
                    detection_confidence,
                    signal_state,
                    evidence_original_path,
                    evidence_annotated_path,
                    plate_crop_path,
                    review_status,
                    notes,
                    helmet_count,
                    no_helmet_count,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def update_violation_status(
        self, violation_id: int, review_status: str, notes: Optional[str] = None
    ) -> None:
        if notes is not None:
            query = "UPDATE violations SET review_status = ?, notes = ? WHERE violation_id = ?;"
            params = (review_status, notes, violation_id)
        else:
            query = "UPDATE violations SET review_status = ? WHERE violation_id = ?;"
            params = (review_status, violation_id)

        with self._get_connection() as conn:
            conn.execute(query, params)
            conn.commit()

    def get_all_violations(
        self,
        violation_type: Optional[str] = "NO_HELMET",
        review_status: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = """
            SELECT v.*, COALESCE(s.video_name, v.session_id) AS video_name
            FROM violations v
            LEFT JOIN sessions s ON s.session_id = v.session_id
            WHERE 1=1
        """
        params: List[Any] = []

        if violation_type and violation_type != "ALL":
            query += " AND v.violation_type = ?"
            params.append(violation_type)

        if review_status and review_status != "ALL":
            query += " AND v.review_status = ?"
            params.append(review_status)

        if session_id and session_id != "ALL":
            query += " AND v.session_id = ?"
            params.append(session_id)

        query += " ORDER BY v.violation_id DESC;"

        with self._get_connection() as conn:
            return [dict(row) for row in conn.execute(query, params).fetchall()]

    def get_violation_by_id(self, violation_id: int) -> Optional[Dict[str, Any]]:
        query = """
            SELECT v.*, COALESCE(s.video_name, v.session_id) AS video_name
            FROM violations v
            LEFT JOIN sessions s ON s.session_id = v.session_id
            WHERE v.violation_id = ?;
        """
        with self._get_connection() as conn:
            row = conn.execute(query, (violation_id,)).fetchone()
            return dict(row) if row else None

    def get_violations_dataframe(
        self, session_id: Optional[str] = None, violation_type: Optional[str] = "NO_HELMET"
    ) -> pd.DataFrame:
        rows = self.get_all_violations(violation_type=violation_type, session_id=session_id)
        return pd.DataFrame(rows)

    def get_helmet_kpis(self, session_id: Optional[str] = None) -> Dict[str, int]:
        """Return aggregated Helmet/NoHelmet metrics and evidence totals."""
        with self._get_connection() as conn:
            if session_id:
                s_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_sessions,
                        COALESCE(SUM(total_detections), 0) AS total_detections,
                        COALESCE(SUM(helmet_detections), 0) AS helmet_detections,
                        COALESCE(SUM(no_helmet_detections), 0) AS no_helmet_detections
                    FROM sessions
                    WHERE session_id = ?;
                    """,
                    (session_id,),
                ).fetchone()
                v_cnt = conn.execute(
                    "SELECT COUNT(*) FROM violations WHERE session_id = ? AND violation_type = 'NO_HELMET';",
                    (session_id,),
                ).fetchone()[0]
                rev_cnt = conn.execute(
                    """
                    SELECT COUNT(*) FROM violations
                    WHERE session_id = ? AND violation_type = 'NO_HELMET'
                      AND review_status IN ('NEEDS HUMAN REVIEW', 'SUSPECTED VIOLATION');
                    """,
                    (session_id,),
                ).fetchone()[0]
            else:
                s_row = conn.execute(
                    """
                    SELECT
                        COUNT(*) AS total_sessions,
                        COALESCE(SUM(total_detections), 0) AS total_detections,
                        COALESCE(SUM(helmet_detections), 0) AS helmet_detections,
                        COALESCE(SUM(no_helmet_detections), 0) AS no_helmet_detections
                    FROM sessions;
                    """
                ).fetchone()
                v_cnt = conn.execute(
                    "SELECT COUNT(*) FROM violations WHERE violation_type = 'NO_HELMET';"
                ).fetchone()[0]
                rev_cnt = conn.execute(
                    """
                    SELECT COUNT(*) FROM violations
                    WHERE violation_type = 'NO_HELMET'
                      AND review_status IN ('NEEDS HUMAN REVIEW', 'SUSPECTED VIOLATION');
                    """
                ).fetchone()[0]

        return {
            "total_sessions": int(s_row["total_sessions"] or 0),
            "total_detections": int(s_row["total_detections"] or 0),
            "helmet_detections": int(s_row["helmet_detections"] or 0),
            "no_helmet_detections": int(s_row["no_helmet_detections"] or 0),
            "evidence_captured": int(v_cnt or 0),
            "needs_review": int(rev_cnt or 0),
        }

    def get_dashboard_kpis(self) -> Dict[str, int]:
        """Backward-compatible alias mapping helmet KPIs cleanly."""
        kpis = self.get_helmet_kpis()
        return {
            "total_videos": kpis["total_sessions"],
            "total_detections": kpis["total_detections"],
            "helmet_detections": kpis["helmet_detections"],
            "no_helmet_detections": kpis["no_helmet_detections"],
            "total_violations": kpis["evidence_captured"],
            "helmet_violations": kpis["evidence_captured"],
            "needs_review": kpis["needs_review"],
        }

    def get_datewise_summary(self, session_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return sessions aggregated by calendar date (YYYY-MM-DD)."""
        where_clause = "WHERE session_id = ?" if session_id else ""
        params = (session_id,) if session_id else ()
        query = f"""
            SELECT
                SUBSTR(created_at, 1, 10) AS session_date,
                COUNT(*) AS videos_processed,
                COALESCE(SUM(total_frames), 0) AS total_frames,
                COALESCE(SUM(total_detections), 0) AS total_detections,
                COALESCE(SUM(helmet_detections), 0) AS helmet_detections,
                COALESCE(SUM(no_helmet_detections), 0) AS no_helmet_detections,
                COALESCE(SUM(total_violations), 0) AS evidence_saved
            FROM sessions
            {where_clause}
            GROUP BY SUBSTR(created_at, 1, 10)
            ORDER BY session_date DESC;
        """
        with self._get_connection() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]
