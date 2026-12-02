-- Backward-Compatible SQLite Schema for Helmet Detection & NoHelmet Violation System

CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    video_name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    total_frames INTEGER DEFAULT 0,
    fps REAL DEFAULT 30.0,
    total_vehicles INTEGER DEFAULT 0,
    total_violations INTEGER DEFAULT 0,
    total_detections INTEGER DEFAULT 0,
    helmet_detections INTEGER DEFAULT 0,
    no_helmet_detections INTEGER DEFAULT 0,
    output_video_path TEXT DEFAULT '',
    processing_time_sec REAL DEFAULT 0.0,
    processing_mode TEXT DEFAULT 'Balanced'
);

CREATE TABLE IF NOT EXISTS violations (
    violation_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    track_id INTEGER NOT NULL DEFAULT 0,
    event_id INTEGER DEFAULT 0,
    violation_type TEXT NOT NULL DEFAULT 'NO_HELMET',
    timestamp TEXT NOT NULL,
    frame_number INTEGER NOT NULL,
    plate_number TEXT DEFAULT 'N/A',
    ocr_confidence REAL DEFAULT 0.0,
    detection_confidence REAL NOT NULL,
    signal_state TEXT DEFAULT 'N/A',
    evidence_original_path TEXT NOT NULL,
    evidence_annotated_path TEXT NOT NULL,
    plate_crop_path TEXT DEFAULT '',
    review_status TEXT DEFAULT 'SUSPECTED VIOLATION',
    notes TEXT DEFAULT '',
    helmet_count INTEGER DEFAULT 0,
    no_helmet_count INTEGER DEFAULT 1,
    FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_violations_session ON violations(session_id);
CREATE INDEX IF NOT EXISTS idx_violations_type ON violations(violation_type);
CREATE INDEX IF NOT EXISTS idx_violations_status ON violations(review_status);
