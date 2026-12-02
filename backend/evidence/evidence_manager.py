"""
evidence/evidence_manager.py
Saves clean original and annotated photographic evidence for NoHelmet events.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from detection.helmet_detector import HelmetDetection
from utils.image_utils import draw_styled_box
from utils.logger import setup_logger

logger = setup_logger("EvidenceManager")

COLOR_HELMET = (40, 205, 65)      # Green BGR
COLOR_NO_HELMET = (40, 40, 240)   # Red BGR


class EvidenceManager:
    """Stores original and annotated CCTV violation snapshots in organized folders."""

    def __init__(self, evidence_dir: str = "../evidence"):
        raw_dir = Path(evidence_dir)
        if not raw_dir.is_absolute():
            backend_dir = Path(__file__).resolve().parent.parent
            raw_dir = (backend_dir / raw_dir).resolve()
        self.evidence_dir = raw_dir
        self.project_root = Path(__file__).resolve().parent.parent.parent
        (self.evidence_dir / "original").mkdir(parents=True, exist_ok=True)
        (self.evidence_dir / "annotated").mkdir(parents=True, exist_ok=True)

    def _to_stored_path(self, full_path: Path) -> str:
        try:
            return full_path.resolve().relative_to(self.project_root.resolve()).as_posix()
        except Exception:
            return str(full_path)

    def capture_helmet_evidence(
        self,
        original_frame: np.ndarray,
        session_id: str,
        frame_number: int,
        detections: List[HelmetDetection],
        event_id: int = 0,
        target_bbox: Optional[Tuple[int, int, int, int]] = None,
        timestamp_label: str = "",
        max_no_helmet_conf: float = 0.0,
    ) -> Dict[str, str]:
        """Save original CCTV frame and annotated frame highlighting the triggered NoHelmet event."""
        ev_tag = f"_ev{event_id}" if event_id > 0 else ""
        base_name = f"{session_id[:8]}{ev_tag}_no_helmet_f{frame_number}"
        orig_full = self.evidence_dir / "original" / f"{base_name}_orig.jpg"
        annot_full = self.evidence_dir / "annotated" / f"{base_name}_annot.jpg"

        cv2.imwrite(str(orig_full), original_frame)

        annot_frame = original_frame.copy()
        helmet_cnt = 0
        no_helmet_cnt = 0
        for det in detections:
            if det.is_violation:
                no_helmet_cnt += 1
                color = COLOR_NO_HELMET
                is_target = target_bbox is not None and det.bbox == target_bbox
                prefix = f"Event #{event_id} " if (event_id > 0 and is_target) else ""
                label = f"{prefix}NoHelmet {det.confidence:.0%}"
                draw_styled_box(annot_frame, det.bbox, label, color=color, thickness=3 if is_target else 2)
            else:
                helmet_cnt += 1
                draw_styled_box(annot_frame, det.bbox, f"Helmet {det.confidence:.0%}", color=COLOR_HELMET, thickness=2)

        self._draw_evidence_banner(
            annot_frame,
            session_id=session_id,
            event_id=event_id,
            frame_num=frame_number,
            max_conf=max_no_helmet_conf,
            no_helmet_cnt=no_helmet_cnt,
            helmet_cnt=helmet_cnt,
            timestamp_label=timestamp_label,
        )
        cv2.imwrite(str(annot_full), annot_frame)

        return {
            "original_path": self._to_stored_path(orig_full),
            "annotated_path": self._to_stored_path(annot_full),
        }

    @staticmethod
    def _draw_evidence_banner(
        frame: np.ndarray,
        session_id: str,
        event_id: int,
        frame_num: int,
        max_conf: float,
        no_helmet_cnt: int,
        helmet_cnt: int,
        timestamp_label: str,
    ) -> None:
        h, w = frame.shape[:2]
        banner_h = 52
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, banner_h), (18, 22, 32), -1)
        cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

        ev_str = f"Event #{event_id}  |  " if event_id > 0 else ""
        title = f"NO-HELMET EVIDENCE  |  {ev_str}Conf: {max_conf:.0%}"
        info = (
            f"Session: {session_id[:8]}  |  Frame: {frame_num}  |  "
            f"NoHelmet: {no_helmet_cnt}  |  Helmet: {helmet_cnt}"
        )
        if timestamp_label:
            info += f"  |  Time: {timestamp_label}"

        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, title, (14, 21), font, 0.58, (65, 95, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, info, (14, 42), font, 0.46, (235, 240, 248), 1, cv2.LINE_AA)
