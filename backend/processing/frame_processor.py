"""
processing/frame_processor.py
Direct Frame-Level Helmet / NoHelmet Inference Pipeline with Event-Level Duplicate Prevention.
"""

from typing import Any, Dict, Optional, Tuple
import uuid

import cv2
import numpy as np

from database.db_manager import DatabaseManager
from detection.helmet_detector import HelmetDetector
from evidence.evidence_manager import COLOR_HELMET, COLOR_NO_HELMET, EvidenceManager
from processing.event_tracker import HelmetEventTracker
from utils.image_utils import draw_styled_box
from utils.logger import setup_logger
from utils.time_utils import get_current_iso_timestamp

logger = setup_logger("FrameProcessor")


class FrameProcessor:
    """Executes direct YOLO11n Helmet/NoHelmet inference and event-level duplicate prevention."""

    def __init__(
        self,
        helmet_detector: HelmetDetector,
        evidence_manager: EvidenceManager,
        db_manager: DatabaseManager,
        grace_period_frames: Optional[int] = None,
        min_event_frames: int = 2,
        match_iou_threshold: float = 0.20,
        match_distance_factor: float = 0.65,
        evidence_cooldown_frames: int = 20,
        session_id: Optional[str] = None,
    ):
        self.helmet_detector = helmet_detector
        self.evidence = evidence_manager
        self.db = db_manager

        grace = grace_period_frames if grace_period_frames is not None else evidence_cooldown_frames
        self.event_tracker = HelmetEventTracker(
            grace_period_frames=grace,
            min_event_frames=min_event_frames,
            match_iou_threshold=match_iou_threshold,
            match_distance_factor=match_distance_factor,
        )
        self.session_id = session_id or str(uuid.uuid4())[:8]

        self.frames_processed = 0
        self.total_detections = 0
        self.helmet_detections = 0
        self.no_helmet_detections = 0
        self.violations_saved = 0

    def reset(self, new_session_id: Optional[str] = None) -> None:
        """Reset all per-video counters and event tracker state."""
        self.session_id = new_session_id or str(uuid.uuid4())[:8]
        self.event_tracker.reset()
        self.frames_processed = 0
        self.total_detections = 0
        self.helmet_detections = 0
        self.no_helmet_detections = 0
        self.violations_saved = 0

    def process_frame(
        self,
        frame: np.ndarray,
        frame_number: int,
        timestamp_sec: float,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Run direct Helmet/NoHelmet detection, track continuous NoHelmet events, and draw HUD."""
        annotated = frame.copy()
        detections = self.helmet_detector.detect(frame)

        helmets = [d for d in detections if not d.is_violation]
        no_helmets = [d for d in detections if d.is_violation]

        frame_helmet = len(helmets)
        frame_no_helmet = len(no_helmets)
        frame_total = len(detections)

        self.frames_processed += 1
        self.helmet_detections += frame_helmet
        self.no_helmet_detections += frame_no_helmet
        self.total_detections += frame_total

        for det in helmets:
            draw_styled_box(
                annotated,
                det.bbox,
                f"Helmet {det.confidence:.0%}",
                color=COLOR_HELMET,
                thickness=2,
            )

        assignments, new_evidence_events = self.event_tracker.update(no_helmets, frame_number)
        for det, eid in assignments:
            draw_styled_box(
                annotated,
                det.bbox,
                f"NoHelmet #{eid} {det.confidence:.0%}",
                color=COLOR_NO_HELMET,
                thickness=2,
            )

        # Save one representative evidence snapshot per genuinely new continuous NoHelmet event
        for ev in new_evidence_events:
            ts_str = get_current_iso_timestamp()
            paths = self.evidence.capture_helmet_evidence(
                original_frame=frame,
                session_id=self.session_id,
                frame_number=frame_number,
                detections=detections,
                event_id=ev.event_id,
                target_bbox=ev.bbox,
                timestamp_label=f"{timestamp_sec:.1f}s",
                max_no_helmet_conf=ev.last_confidence,
            )
            self.db.insert_violation(
                session_id=self.session_id,
                track_id=ev.event_id,
                event_id=ev.event_id,
                violation_type="NO_HELMET",
                timestamp=ts_str,
                frame_number=frame_number,
                detection_confidence=ev.last_confidence,
                evidence_original_path=paths["original_path"],
                evidence_annotated_path=paths["annotated_path"],
                review_status="SUSPECTED VIOLATION",
                notes=(
                    f"Event #{ev.event_id}: NoHelmet detection "
                    f"({frame_no_helmet} NoHelmet, {frame_helmet} Helmet in frame)."
                ),
                helmet_count=frame_helmet,
                no_helmet_count=frame_no_helmet,
            )
            self.violations_saved += 1

        self._render_hud(
            annotated,
            frame_total=frame_total,
            frame_helmet=frame_helmet,
            frame_no_helmet=frame_no_helmet,
        )

        metrics = {
            "frame_number": frame_number,
            "timestamp_sec": timestamp_sec,
            "frame_total_detections": frame_total,
            "frame_helmet_detections": frame_helmet,
            "frame_no_helmet_detections": frame_no_helmet,
            "total_detections": self.total_detections,
            "helmet_detections": self.helmet_detections,
            "no_helmet_detections": self.no_helmet_detections,
            "violations_count": self.violations_saved,
            "active_events": len(self.event_tracker.active_events),
        }
        return annotated, metrics

    def _render_hud(
        self,
        frame: np.ndarray,
        frame_total: int,
        frame_helmet: int,
        frame_no_helmet: int,
    ) -> None:
        h, w = frame.shape[:2]
        hud_h = 38
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, hud_h), (12, 16, 26), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

        text = (
            f"DETECTIONS: {self.total_detections} (F:{frame_total})  |  "
            f"HELMET: {self.helmet_detections} ({frame_helmet})  |  "
            f"NOHELMET: {self.no_helmet_detections} ({frame_no_helmet})  |  "
            f"EVENTS SAVED: {self.violations_saved}"
        )
        cv2.putText(
            frame,
            text,
            (14, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (240, 245, 250),
            1,
            cv2.LINE_AA,
        )
