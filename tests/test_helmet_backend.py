"""
tests/test_helmet_backend.py
Comprehensive Phase 8 backend test suite covering:
1. Model loading & class mapping
2. Helmet detection
3. NoHelmet detection
4. Confidence threshold behavior
5. Event-level duplicate prevention
6. Same rider across multiple frames & occlusion grace period
7. New rider generating a separate event (and post-grace expiration)
8. Evidence image creation (original & annotated)
9. Database event persistence & connection cleanup
10. Video processing
11. CSV export
"""

from pathlib import Path
import sqlite3
import sys

import cv2
import numpy as np
import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
TEST_IMGS_DIR = PROJECT_ROOT / "datasets" / "helmet_detection" / "yolo_prepared" / "test" / "images"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from database.db_manager import DatabaseManager
from detection.helmet_detector import HelmetDetection, HelmetDetector
from evidence.evidence_manager import EvidenceManager
from processing.event_tracker import HelmetEventTracker
from processing.frame_processor import FrameProcessor
from processing.video_processor import VideoProcessor
from reports.csv_exporter import CSVExporter


def test_1_model_loading_and_class_mapping():
    cfg = yaml.safe_load((BACKEND_ROOT / "config.yaml").read_text(encoding="utf-8"))
    hcfg = cfg["models"]["helmet_detector"]
    assert hcfg["imgsz"] == 640
    assert float(hcfg["confidence_threshold"]) == pytest.approx(0.35)
    assert dict(hcfg["classes"]) == {0: "Helmet", 1: "NoHelmet"}

    detector = HelmetDetector(
        weights_path=hcfg["weights_path"],
        confidence_threshold=float(hcfg["confidence_threshold"]),
        imgsz=int(hcfg["imgsz"]),
        device="cpu",
        fuse=True,
    )
    assert dict(detector.model.names) == {0: "Helmet", 1: "NoHelmet"}


def test_2_3_4_helmet_nohelmet_and_confidence_threshold():
    # Use a real untouched test image with both Helmet & NoHelmet riders
    sample_img = TEST_IMGS_DIR / "Image_00733.jpg"
    assert sample_img.exists()
    bgr = cv2.imread(str(sample_img))

    det_std = HelmetDetector(confidence_threshold=0.35, imgsz=640)
    dets = det_std.detect(bgr)
    helmets = [d for d in dets if d.class_id == 0 and d.class_name == "Helmet" and not d.is_violation]
    no_helmets = [d for d in dets if d.class_id == 1 and d.class_name == "NoHelmet" and d.is_violation]
    assert len(helmets) >= 1, "Expected Helmet detection on real sample image"
    assert len(no_helmets) >= 1, "Expected NoHelmet detection on real sample image"
    assert all(d.confidence >= 0.35 for d in dets)

    # Higher threshold strictly filters low-confidence boxes
    det_strict = HelmetDetector(confidence_threshold=0.95, imgsz=640)
    strict_dets = det_strict.detect(bgr)
    assert len(strict_dets) < len(dets)
    assert all(d.confidence >= 0.95 for d in strict_dets)


def test_5_6_7_event_tracker_duplicate_suppression_grace_and_new_rider():
    tracker = HelmetEventTracker(
        grace_period_frames=10,
        min_event_frames=1,
        match_iou_threshold=0.20,
        match_distance_factor=0.65,
    )

    # Rider 1 moves smoothly across frames 1..15 -> only 1 trigger on frame 1
    ev_triggers = []
    seen_ids = []
    for f in range(1, 16):
        dx = (f - 1) * 12
        det = HelmetDetection(bbox=(100 + dx, 100, 160 + dx, 160), class_id=1, class_name="NoHelmet", confidence=0.85)
        assigns, new_evs = tracker.update([det], frame_number=f)
        seen_ids.append(assigns[0][1])
        ev_triggers.extend(new_evs)

    assert len(set(seen_ids)) == 1 and seen_ids[0] == 1
    assert len(ev_triggers) == 1

    # Rider 1 disappears for 5 frames (< grace=10) and reappears at frame 21 -> STILL Event #1, 0 new evidence!
    for f in range(16, 21):
        assigns, new_evs = tracker.update([], frame_number=f)
        assert assigns == [] and new_evs == []

    reappear = HelmetDetection(bbox=(270, 100, 330, 160), class_id=1, class_name="NoHelmet", confidence=0.88)
    assigns_re, new_re = tracker.update([reappear], frame_number=21)
    assert assigns_re[0][1] == 1
    assert new_re == []

    # Second genuinely separate rider appears simultaneously at far right -> creates Event #2!
    rider2 = HelmetDetection(bbox=(820, 180, 890, 250), class_id=1, class_name="NoHelmet", confidence=0.91)
    assigns_both, new_both = tracker.update([reappear, rider2], frame_number=22)
    ids_both = {eid for _, eid in assigns_both}
    assert ids_both == {1, 2}
    assert len(new_both) == 1 and new_both[0].event_id == 2

    # After grace_period_frames expires (>10 missing frames), a detection creates Event #3
    assigns_exp, new_exp = tracker.update([rider2], frame_number=40)
    assert assigns_exp[0][1] == 3
    assert len(new_exp) == 1 and new_exp[0].event_id == 3


def test_5_8_9_10_11_frame_processor_db_evidence_video_and_csv(tmp_path):
    class MovingStubDetector:
        def detect(self, frame):
            # Read frame index encoded cleanly via test call order using instance counter
            self.calls = getattr(self, "calls", 0) + 1
            dx = (self.calls - 1) * 10
            dets = [
                HelmetDetection(bbox=(40 + dx, 40, 100 + dx, 100), class_id=0, class_name="Helmet", confidence=0.92),
                HelmetDetection(bbox=(200 + dx, 40, 260 + dx, 100), class_id=1, class_name="NoHelmet", confidence=0.88),
            ]
            # Add a second unrelated NoHelmet rider starting at frame 6
            if self.calls >= 6:
                dets.append(
                    HelmetDetection(bbox=(500, 120, 560, 180), class_id=1, class_name="NoHelmet", confidence=0.84)
                )
            return dets

    # Verify backward-compatible migration of legacy DB too
    db_file = tmp_path / "helmet_test.db"
    with sqlite3.connect(str(db_file)) as conn:
        conn.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                video_name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                total_frames INTEGER DEFAULT 0,
                fps REAL DEFAULT 30.0,
                total_vehicles INTEGER DEFAULT 0,
                total_violations INTEGER DEFAULT 0
            );
            CREATE TABLE violations (
                violation_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                violation_type TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                frame_number INTEGER NOT NULL,
                plate_number TEXT DEFAULT 'PLATE UNREADABLE',
                ocr_confidence REAL DEFAULT 0.0,
                detection_confidence REAL NOT NULL,
                signal_state TEXT DEFAULT 'N/A',
                evidence_original_path TEXT NOT NULL,
                evidence_annotated_path TEXT NOT NULL,
                plate_crop_path TEXT DEFAULT '',
                review_status TEXT DEFAULT 'SUSPECTED VIOLATION',
                notes TEXT DEFAULT ''
            );
            INSERT INTO sessions VALUES ('hist01', 'legacy.mp4', '2026-11-21T10:00:00', 100, 30.0, 5, 1);
            INSERT INTO violations (session_id, track_id, violation_type, timestamp, frame_number, detection_confidence, evidence_original_path, evidence_annotated_path)
            VALUES ('hist01', 1, 'NO_HELMET', '2026-11-21T10:00:01', 12, 0.88, 'data/evidence/original/a.jpg', 'data/evidence/annotated/a.jpg');
            """
        )
    conn.close()

    db = DatabaseManager(db_path=str(db_file))
    ev = EvidenceManager(evidence_dir=str(tmp_path / "evidence"))
    fp = FrameProcessor(
        helmet_detector=MovingStubDetector(),
        evidence_manager=ev,
        db_manager=db,
        grace_period_frames=10,
        min_event_frames=1,
    )
    vp = VideoProcessor(frame_processor=fp, db_manager=db, output_dir=str(tmp_path / "output_videos"))

    clip = tmp_path / "sample_10f.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (640, 360))
    for _ in range(10):
        writer.write(np.zeros((360, 640, 3), dtype=np.uint8))
    writer.release()

    res = vp.process_video(str(clip), session_id="evtest01", frame_stride=1)
    assert res["processed_frames"] == 10
    assert Path(res["output_video_path"]).exists()
    # Rider 1 across frames 1..10 = 1 event; Rider 2 across frames 6..10 = 1 event -> exactly 2 total events!
    assert res["total_violations"] == 2
    assert res["helmet_detections"] == 10
    assert res["no_helmet_detections"] == 15

    # Verify historical record preserved & new event records persisted with valid image files
    all_sessions = db.get_all_sessions()
    assert len(all_sessions) == 2
    new_viols = db.get_all_violations(session_id="evtest01")
    assert len(new_viols) == 2
    assert {v["event_id"] for v in new_viols} == {1, 2}
    assert len(list((tmp_path / "evidence" / "annotated").glob("*.jpg"))) == 2
    assert len(list((tmp_path / "evidence" / "original").glob("*.jpg"))) == 2

    # CSV export verification
    exporter = CSVExporter(db)
    v_csv = tmp_path / "viols.csv"
    s_csv = tmp_path / "sess.csv"
    exporter.export_violations_to_csv(str(v_csv), session_id="evtest01")
    exporter.export_sessions_to_csv(str(s_csv))
    v_txt = v_csv.read_text(encoding="utf-8")
    assert "event_id" in v_txt and "evtest01" in v_txt
    assert "helmet_detections" in s_csv.read_text(encoding="utf-8")

    # Verify SQLite file handle closed cleanly (deletion succeeds on Windows)
    db_file.unlink()
    assert not db_file.exists()
