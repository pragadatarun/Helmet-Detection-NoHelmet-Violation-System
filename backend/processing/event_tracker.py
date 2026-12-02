"""
processing/event_tracker.py
Lightweight Velocity-Predicted IoU + Normalized Distance NoHelmet Event Tracker.
Associates NoHelmet detections across frames on CPU (<0.1 ms/frame) to prevent
duplicate evidence captures for continuous rider events while preserving a
configurable grace period across brief occlusions.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Tuple

from detection.helmet_detector import HelmetDetection


def _bbox_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return float(inter / (area_a + area_b - inter))


def _center_and_diag(b: Tuple[int, int, int, int]) -> Tuple[float, float, float]:
    w = max(1.0, float(b[2] - b[0]))
    h = max(1.0, float(b[3] - b[1]))
    cx = float(b[0] + b[2]) * 0.5
    cy = float(b[1] + b[3]) * 0.5
    return cx, cy, math.hypot(w, h)


def _shift_bbox(b: Tuple[int, int, int, int], dx: float, dy: float) -> Tuple[int, int, int, int]:
    return (
        int(round(b[0] + dx)),
        int(round(b[1] + dy)),
        int(round(b[2] + dx)),
        int(round(b[3] + dy)),
    )


@dataclass
class TrackedNoHelmetEvent:
    """State of one continuous NoHelmet event."""

    event_id: int
    bbox: Tuple[int, int, int, int]
    first_seen_frame: int
    last_seen_frame: int
    frames_seen: int
    max_confidence: float
    last_confidence: float
    vx: float = 0.0
    vy: float = 0.0
    evidence_saved: bool = False


class HelmetEventTracker:
    """
    Lightweight event-level tracker for NoHelmet detections.

    Limitations: Uses single-camera 2D head-box IoU + constant-velocity centroid
    association (not full-body appearance ReID). Occlusions longer than
    `grace_period_frames` or crossing trajectories can open a new event_id.
    """

    def __init__(
        self,
        grace_period_frames: int = 20,
        min_event_frames: int = 2,
        match_iou_threshold: float = 0.20,
        match_distance_factor: float = 0.65,
    ):
        self.grace_period_frames = max(1, int(grace_period_frames))
        self.min_event_frames = max(1, int(min_event_frames))
        self.match_iou_threshold = float(match_iou_threshold)
        self.match_distance_factor = float(match_distance_factor)

        self._next_event_id = 1
        self.active_events: Dict[int, TrackedNoHelmetEvent] = {}
        self.total_events_created = 0

    def reset(self) -> None:
        self._next_event_id = 1
        self.active_events.clear()
        self.total_events_created = 0

    def _prune_expired(self, frame_number: int) -> None:
        expired = [
            eid
            for eid, ev in self.active_events.items()
            if (frame_number - ev.last_seen_frame) > self.grace_period_frames
        ]
        for eid in expired:
            del self.active_events[eid]

    def update(
        self,
        no_helmet_detections: List[HelmetDetection],
        frame_number: int,
    ) -> Tuple[List[Tuple[HelmetDetection, int]], List[TrackedNoHelmetEvent]]:
        """
        Associate current frame NoHelmet detections with active/grace events.

        Returns:
            assignments: List of `(detection, event_id)` aligned to input detections.
            new_evidence_events: List of `TrackedNoHelmetEvent` objects that reached
                `min_event_frames` and have NOT yet saved an evidence image.
        """
        self._prune_expired(frame_number)

        if not no_helmet_detections:
            return [], []

        det_meta = [_center_and_diag(d.bbox) for d in no_helmet_detections]
        candidates: List[Tuple[float, int, int]] = []  # (score, det_idx, event_id)

        for eid, ev in self.active_events.items():
            dt = max(1, frame_number - ev.last_seen_frame)
            damping = 0.85 ** max(0, dt - 1)
            pred_dx = ev.vx * dt * damping
            pred_dy = ev.vy * dt * damping
            pred_box = _shift_bbox(ev.bbox, pred_dx, pred_dy)
            ev_cx, ev_cy, ev_diag = _center_and_diag(ev.bbox)
            pred_cx, pred_cy = ev_cx + pred_dx, ev_cy + pred_dy

            gap_scale = min(2.2, 1.0 + 0.08 * max(0, dt - 1))
            max_dist_allowed = self.match_distance_factor * gap_scale

            for d_idx, det in enumerate(no_helmet_detections):
                d_cx, d_cy, d_diag = det_meta[d_idx]
                mean_diag = max(24.0, 0.5 * (d_diag + ev_diag))
                iou = max(_bbox_iou(det.bbox, ev.bbox), _bbox_iou(det.bbox, pred_box))
                dist_raw = math.hypot(d_cx - ev_cx, d_cy - ev_cy)
                dist_pred = math.hypot(d_cx - pred_cx, d_cy - pred_cy)
                norm_dist = min(dist_raw, dist_pred) / mean_diag

                if iou >= self.match_iou_threshold or norm_dist <= max_dist_allowed:
                    score = (3.0 * iou) + max(0.0, max_dist_allowed - norm_dist)
                    candidates.append((score, d_idx, eid))

        candidates.sort(key=lambda item: item[0], reverse=True)
        matched_dets: Dict[int, int] = {}
        used_eids = set()

        for _, d_idx, eid in candidates:
            if d_idx in matched_dets or eid in used_eids:
                continue
            matched_dets[d_idx] = eid
            used_eids.add(eid)

            det = no_helmet_detections[d_idx]
            ev = self.active_events[eid]
            dt = max(1, frame_number - ev.last_seen_frame)
            new_cx, new_cy, _ = det_meta[d_idx]
            old_cx, old_cy, _ = _center_and_diag(ev.bbox)
            inst_vx = (new_cx - old_cx) / dt
            inst_vy = (new_cy - old_cy) / dt
            alpha = 0.45
            ev.vx = alpha * inst_vx + (1.0 - alpha) * ev.vx
            ev.vy = alpha * inst_vy + (1.0 - alpha) * ev.vy
            ev.bbox = det.bbox
            ev.last_seen_frame = frame_number
            ev.frames_seen += 1
            ev.last_confidence = float(det.confidence)
            if det.confidence > ev.max_confidence:
                ev.max_confidence = float(det.confidence)

        # Create new events only for unmatched detections that do not merely overlap an active box
        for d_idx, det in enumerate(no_helmet_detections):
            if d_idx in matched_dets:
                continue

            overlap_eid = None
            best_overlap_score = 0.0
            d_cx, d_cy, d_diag = det_meta[d_idx]
            for eid, ev in self.active_events.items():
                iou = _bbox_iou(det.bbox, ev.bbox)
                ev_cx, ev_cy, ev_diag = _center_and_diag(ev.bbox)
                norm_dist = math.hypot(d_cx - ev_cx, d_cy - ev_cy) / max(24.0, 0.5 * (d_diag + ev_diag))
                if iou >= 0.30 or norm_dist <= 0.45:
                    sc = iou + (1.0 - norm_dist)
                    if sc > best_overlap_score:
                        best_overlap_score = sc
                        overlap_eid = eid

            if overlap_eid is not None:
                matched_dets[d_idx] = overlap_eid
                continue

            eid = self._next_event_id
            self._next_event_id += 1
            self.total_events_created += 1
            self.active_events[eid] = TrackedNoHelmetEvent(
                event_id=eid,
                bbox=det.bbox,
                first_seen_frame=frame_number,
                last_seen_frame=frame_number,
                frames_seen=1,
                max_confidence=float(det.confidence),
                last_confidence=float(det.confidence),
            )
            matched_dets[d_idx] = eid

        assignments: List[Tuple[HelmetDetection, int]] = [
            (det, matched_dets[idx]) for idx, det in enumerate(no_helmet_detections)
        ]

        new_evidence_events: List[TrackedNoHelmetEvent] = []
        seen_new = set()
        for _, eid in assignments:
            if eid in seen_new:
                continue
            ev = self.active_events[eid]
            if not ev.evidence_saved and ev.frames_seen >= self.min_event_frames:
                ev.evidence_saved = True
                new_evidence_events.append(ev)
                seen_new.add(eid)

        return assignments, new_evidence_events
