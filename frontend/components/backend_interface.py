"""
Backend Integration Adapter
===========================

Connects the simplified HelmetVision AI Streamlit Dashboard directly to the
Helmet Detection & NoHelmet Violation backend directory (`backend/`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

import cv2
import streamlit as st
import yaml


def _detect_backend_root() -> Path:
    env_override = os.environ.get("HELMET_BACKEND_ROOT") or os.environ.get("ANPR_BACKEND_ROOT")
    if env_override:
        return Path(env_override).resolve()
    local_candidate = Path(__file__).resolve().parent.parent.parent / "backend"
    if local_candidate.exists():
        return local_candidate.resolve()
    return local_candidate.resolve()


BACKEND_ROOT = _detect_backend_root()
PROJECT_ROOT = BACKEND_ROOT.parent

PROCESSING_MODES: Dict[str, int] = {
    "Balanced": 1,
    "Fast Preview": 3,
}


def _ensure_backend_paths() -> None:
    if not BACKEND_ROOT.exists():
        raise FileNotFoundError(f"Backend directory not found at: {BACKEND_ROOT}")
    if str(BACKEND_ROOT) not in sys.path:
        sys.path.insert(0, str(BACKEND_ROOT))
    if Path.cwd().resolve() != BACKEND_ROOT:
        os.chdir(str(BACKEND_ROOT))


def load_backend_config() -> Dict[str, Any]:
    cfg_path = BACKEND_ROOT / "config.yaml"
    if not cfg_path.exists():
        return {}
    with cfg_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def resolve_project_path(path_str: Optional[str]) -> Optional[str]:
    """Resolve stored paths (current or legacy `data/evidence/...`) on disk."""
    if not path_str:
        return None
    p = Path(path_str)
    if p.is_absolute():
        return str(p) if p.exists() else None

    candidates = [PROJECT_ROOT / p, BACKEND_ROOT / p]
    norm = p.as_posix()
    if norm.startswith("data/evidence/"):
        candidates.insert(0, PROJECT_ROOT / norm[len("data/") :])

    for cand in candidates:
        if cand.exists():
            return str(cand)
    return None


@dataclass
class AnalysisOptions:
    processing_mode: str = "Balanced"
    frame_stride: int = 1
    max_frames: int = 0


@dataclass
class DetectionRecord:
    """Single NoHelmet evidence record loaded from SQLite."""

    record_id: str
    session_id: str
    video_name: str
    violation_type: str
    status_label: str
    timestamp: str
    confidence: float
    frame_number: int = 0
    event_id: int = 0
    helmet_count: int = 0
    no_helmet_count: int = 1
    notes: str = ""
    evidence_image: Optional[str] = None
    evidence_original_image: Optional[str] = None


@dataclass
class AnalysisSummary:
    """Aggregate summary of SQLite records or current video processing run."""

    connected: bool = False
    has_results: bool = False
    status_message: str = ""
    session_id: Optional[str] = None
    video_name: str = ""
    processed_video_path: Optional[str] = None
    raw_output_video_path: Optional[str] = None
    is_browser_playable: bool = False
    output_codec: str = ""
    original_duration_sec: float = 0.0
    original_frame_count: int = 0
    original_fps: float = 0.0
    processed_frame_count: int = 0
    output_duration_sec: float = 0.0
    output_fps: float = 0.0
    processing_time_sec: float = 0.0
    processing_status: str = ""
    total_sessions: int = 0
    total_detections: int = 0
    helmet_detections: int = 0
    no_helmet_detections: int = 0
    evidence_captured: int = 0
    needs_review: int = 0
    records: List[DetectionRecord] = field(default_factory=list)


def is_backend_connected() -> bool:
    try:
        return (
            BACKEND_ROOT.exists()
            and (BACKEND_ROOT / "processing" / "video_processor.py").exists()
            and (BACKEND_ROOT / "detection" / "helmet_detector.py").exists()
        )
    except Exception:
        return False


@st.cache_resource
def get_database():
    _ensure_backend_paths()
    from database.db_manager import DatabaseManager

    cfg = load_backend_config()
    storage_cfg = cfg.get("storage", {})
    return DatabaseManager(
        db_path=storage_cfg.get("database_path", "database/traffic_violations.db"),
        schema_path=storage_cfg.get("schema_path", "database/schema.sql"),
    )


@st.cache_resource
def get_shared_pipeline():
    """Initialize and cache the streamlined HelmetDetector + VideoProcessor pipeline."""
    _ensure_backend_paths()
    cfg = load_backend_config()
    sys_cfg = cfg.get("system", {})
    models_cfg = cfg.get("models", {})
    viol_cfg = cfg.get("violations", {})
    storage_cfg = cfg.get("storage", {})
    helm_cfg = models_cfg.get("helmet_detector", {})

    from detection.helmet_detector import HelmetDetector
    from evidence.evidence_manager import EvidenceManager
    from processing.frame_processor import FrameProcessor
    from processing.video_processor import VideoProcessor

    db = get_database()
    evidence = EvidenceManager(evidence_dir=storage_cfg.get("evidence_dir", "../evidence"))
    detector = HelmetDetector(
        weights_path=helm_cfg.get("weights_path", "../models/helmet_yolo11n.pt"),
        confidence_threshold=float(helm_cfg.get("confidence_threshold", 0.35)),
        imgsz=int(helm_cfg.get("imgsz", 640)),
        device=sys_cfg.get("device", "cpu"),
        fuse=bool(helm_cfg.get("fuse", True)),
        cpu_threads=int(sys_cfg.get("cpu_threads", 6)),
        interop_threads=int(sys_cfg.get("interop_threads", 1)),
    )
    h_viol_cfg = viol_cfg.get("helmet", {})
    frame_proc = FrameProcessor(
        helmet_detector=detector,
        evidence_manager=evidence,
        db_manager=db,
        grace_period_frames=int(h_viol_cfg.get("grace_period_frames", 20)),
        min_event_frames=int(h_viol_cfg.get("min_event_frames", 2)),
        match_iou_threshold=float(h_viol_cfg.get("match_iou_threshold", 0.20)),
        match_distance_factor=float(h_viol_cfg.get("match_distance_factor", 0.65)),
    )
    vid_proc = VideoProcessor(
        frame_processor=frame_proc,
        db_manager=db,
        output_dir=storage_cfg.get("output_videos_dir", "../output_videos"),
    )
    return vid_proc, db, frame_proc


def get_video_metadata(video_path: Optional[str]) -> Dict[str, Any]:
    if not video_path or not os.path.isfile(video_path):
        return {"frame_count": 0, "fps": 0.0, "duration_sec": 0.0, "width": 0, "height": 0, "codec": ""}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"frame_count": 0, "fps": 0.0, "duration_sec": 0.0, "width": 0, "height": 0, "codec": ""}
    try:
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        codec = "".join(chr((fcc >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00")
        duration_sec = (frame_count / fps) if fps > 0 else 0.0
        return {
            "frame_count": frame_count,
            "fps": round(fps, 2),
            "duration_sec": round(duration_sec, 2),
            "width": width,
            "height": height,
            "codec": codec,
        }
    finally:
        cap.release()


def _find_ffmpeg_executable() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # type: ignore

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def ensure_browser_playable_mp4(video_path: Optional[str]) -> Tuple[Optional[str], bool, str]:
    """Ensure processed MP4 uses browser-compatible H.264 codec when possible."""
    if not video_path or not os.path.isfile(video_path) or os.path.getsize(video_path) == 0:
        return None, False, "missing_or_empty"

    src_meta = get_video_metadata(video_path)
    if src_meta.get("codec", "").lower() in {"h264", "avc1", "x264"}:
        return video_path, True, "already_h264"

    src_path = Path(video_path)
    dst_path: Optional[Path] = None
    for cand_dir in (src_path.parent, Path(tempfile.gettempdir()) / "helmet_web_videos"):
        try:
            cand_dir.mkdir(parents=True, exist_ok=True)
            cand = cand_dir / f"{src_path.stem}_h264.mp4"
            if cand.exists() and cand.stat().st_size > 0:
                meta = get_video_metadata(str(cand))
                if meta["frame_count"] > 0 and meta["codec"].lower() in {"h264", "avc1", "x264"}:
                    return str(cand), True, "cached_h264"
            dst_path = cand
            break
        except OSError:
            continue

    if dst_path is None:
        return video_path, False, "no_writable_dir"

    ffmpeg_exe = _find_ffmpeg_executable()
    if ffmpeg_exe:
        try:
            proc = subprocess.run(
                [
                    ffmpeg_exe, "-y", "-i", str(src_path),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(dst_path),
                ],
                capture_output=True, text=True, timeout=180,
            )
            if proc.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 0:
                if get_video_metadata(str(dst_path))["frame_count"] > 0:
                    return str(dst_path), True, "converted_h264_ffmpeg"
        except Exception:
            pass

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        return video_path, False, "source_unreadable"

    writer = None
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or src_meta["fps"] or 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or src_meta["width"] or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or src_meta["height"] or 0)
        if width <= 0 or height <= 0:
            return video_path, False, "invalid_dimensions"

        msmf_api = getattr(cv2, "CAP_MSMF", 0)
        for tag in ("H264", "avc1"):
            cand_w = cv2.VideoWriter(str(dst_path), msmf_api, cv2.VideoWriter_fourcc(*tag), fps, (width, height))
            if cand_w.isOpened():
                writer = cand_w
                break
            cand_w.release()

        if writer is None:
            return video_path, False, "h264_encoder_unavailable"

        written = 0
        while True:
            ok, frm = cap.read()
            if not ok:
                break
            writer.write(frm)
            written += 1

        writer.release()
        writer = None

        if written > 0 and dst_path.exists() and dst_path.stat().st_size > 0:
            dst_meta = get_video_metadata(str(dst_path))
            if dst_meta["frame_count"] > 0 and dst_meta["codec"].lower() in {"h264", "avc1", "x264"}:
                return str(dst_path), True, "converted_h264_msmf"
    except Exception:
        pass
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    return video_path, False, "conversion_failed_using_original"


def analyze_video(
    video_source: Any,
    options: Optional[AnalysisOptions] = None,
    progress_callback: Optional[Callable[[int, int, float, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run direct Helmet/NoHelmet VideoProcessor on an uploaded file or sample video."""
    opts = options or AnalysisOptions()
    try:
        vid_proc, _, frame_proc = get_shared_pipeline()
    except Exception as exc:
        return {"connected": False, "status": "error", "message": f"Failed to initialize Helmet pipeline: {exc}"}

    temp_video_path: Optional[str] = None
    if isinstance(video_source, (str, Path)):
        video_path = str(video_source)
        original_video_name = Path(video_path).name
    else:
        original_video_name = getattr(video_source, "name", "uploaded_video.mp4")
        suffix = Path(original_video_name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video_source.getvalue())
            temp_video_path = tmp.name
        video_path = temp_video_path

    if not os.path.exists(video_path):
        return {"connected": True, "status": "error", "message": f"Video file not found: {video_path}"}

    probe = cv2.VideoCapture(video_path)
    if not probe.isOpened():
        probe.release()
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.remove(temp_video_path)
            except OSError:
                pass
        return {"connected": True, "status": "error", "message": f"Unable to decode video: {original_video_name}"}
    probe.release()

    orig_meta = get_video_metadata(video_path)
    session_id = str(uuid.uuid4())[:8]
    stride = max(1, int(opts.frame_stride))
    max_frames = int(opts.max_frames) if opts.max_frames and int(opts.max_frames) > 0 else None

    try:
        result = vid_proc.process_video(
            video_path=video_path,
            session_id=session_id,
            frame_stride=stride,
            max_frames=max_frames,
            processing_mode=opts.processing_mode,
            video_name_override=original_video_name,
            progress_callback=progress_callback,
        )
    except Exception as exc:
        return {"connected": True, "status": "error", "message": f"Video processing error: {exc}"}
    finally:
        if temp_video_path and os.path.exists(temp_video_path):
            try:
                os.remove(temp_video_path)
            except OSError:
                pass

    raw_out = resolve_project_path(result.get("output_video_path"))
    playable_path, is_playable, conv_note = ensure_browser_playable_mp4(raw_out)
    out_meta = get_video_metadata(playable_path or raw_out)

    summary = get_analysis_results(session_id=session_id)
    summary.video_name = original_video_name
    summary.raw_output_video_path = raw_out
    summary.processed_video_path = playable_path or raw_out
    summary.is_browser_playable = is_playable
    summary.output_codec = out_meta.get("codec", "")
    summary.original_duration_sec = float(orig_meta.get("duration_sec", 0.0))
    summary.original_frame_count = int(orig_meta.get("frame_count", 0))
    summary.original_fps = float(orig_meta.get("fps", 0.0))
    summary.processed_frame_count = int(result.get("processed_frames", out_meta.get("frame_count", 0)))
    summary.output_duration_sec = float(out_meta.get("duration_sec", 0.0))
    summary.output_fps = float(out_meta.get("fps", 0.0))
    summary.processing_time_sec = float(result.get("elapsed_seconds", 0.0))
    summary.processing_status = (
        f"Completed ({opts.processing_mode} • H.264 Ready)"
        if is_playable
        else f"Completed ({opts.processing_mode} • {conv_note})"
    )

    return {
        "connected": True,
        "status": "completed",
        "message": (
            f"Processed {summary.processed_frame_count} frame(s) in {summary.processing_time_sec:.2f}s "
            f"({result.get('processing_fps', 0):.2f} FPS) | Detections={summary.total_detections} "
            f"(Helmet={summary.helmet_detections}, NoHelmet={summary.no_helmet_detections}), "
            f"Evidence saved={summary.evidence_captured}."
        ),
        "raw_result": result,
        "summary": summary,
    }


def get_sessions_list() -> List[Dict[str, Any]]:
    if not is_backend_connected():
        return []
    return get_database().get_all_sessions()


def get_datewise_summary(session_id: Optional[str] = None) -> List[Dict[str, Any]]:
    if not is_backend_connected():
        return []
    return get_database().get_datewise_summary(session_id=session_id)


def update_violation_review(violation_id: int, new_status: str, notes: Optional[str] = None) -> None:
    get_database().update_violation_status(violation_id, new_status, notes)


def find_processed_video_for_session(session_id: Optional[str] = None) -> Optional[str]:
    cfg = load_backend_config()
    out_cfg = cfg.get("storage", {}).get("output_videos_dir", "../output_videos")
    out_dir = Path(out_cfg)
    if not out_dir.is_absolute():
        out_dir = (BACKEND_ROOT / out_dir).resolve()
    if not out_dir.exists():
        return None
    mp4s = sorted(
        (p for p in out_dir.glob("*.mp4") if not p.name.endswith("_h264.mp4")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not mp4s:
        return None
    if session_id:
        for p in mp4s:
            if session_id[:8] in p.name:
                return str(p)
        return None
    return str(mp4s[0])


def list_processed_videos() -> List[Path]:
    cfg = load_backend_config()
    out_cfg = cfg.get("storage", {}).get("output_videos_dir", "../output_videos")
    out_dir = Path(out_cfg)
    if not out_dir.is_absolute():
        out_dir = (BACKEND_ROOT / out_dir).resolve()
    if not out_dir.exists():
        return []
    return sorted(
        (p for p in out_dir.glob("*.mp4") if not p.name.endswith("_h264.mp4")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


def get_sample_videos() -> List[Dict[str, str]]:
    cfg = load_backend_config()
    in_cfg = cfg.get("storage", {}).get("input_videos_dir", "../input_videos")
    samples_dir = Path(in_cfg)
    if not samples_dir.is_absolute():
        samples_dir = (BACKEND_ROOT / samples_dir).resolve()
    if not samples_dir.exists():
        return []
    supported = {".mp4", ".avi", ".mov", ".mkv"}
    return [
        {"name": p.stem.replace("_", " ").title(), "filename": p.name, "path": str(p)}
        for p in sorted(samples_dir.iterdir())
        if p.is_file() and p.suffix.lower() in supported
    ]


def get_analysis_results(session_id: Optional[str] = None) -> AnalysisSummary:
    if not is_backend_connected():
        return AnalysisSummary(
            connected=False,
            has_results=False,
            status_message=f"Backend directory not found at {BACKEND_ROOT}",
        )

    db = get_database()
    sessions = db.get_all_sessions()
    kpis = db.get_helmet_kpis(session_id=session_id)
    violations = db.get_all_violations(violation_type="NO_HELMET", session_id=session_id)

    video_name = f"All Sessions ({len(sessions)})"
    if session_id:
        row = next((s for s in sessions if s["session_id"] == session_id), None)
        video_name = row["video_name"] if row else session_id

    records: List[DetectionRecord] = []
    for v in violations:
        records.append(
            DetectionRecord(
                record_id=f"V-{v['violation_id']}",
                session_id=str(v.get("session_id", "")),
                video_name=str(v.get("video_name") or v.get("session_id", "")),
                violation_type="NoHelmet",
                status_label=str(v.get("review_status") or "SUSPECTED VIOLATION"),
                timestamp=str(v.get("timestamp", "")),
                confidence=float(v.get("detection_confidence", 0.0)),
                frame_number=int(v.get("frame_number", 0)),
                event_id=int(v.get("event_id") or v.get("track_id") or 0),
                helmet_count=int(v.get("helmet_count", 0) or 0),
                no_helmet_count=int(v.get("no_helmet_count", 1) or 1),
                notes=str(v.get("notes") or ""),
                evidence_image=resolve_project_path(v.get("evidence_annotated_path")),
                evidence_original_image=resolve_project_path(v.get("evidence_original_path")),
            )
        )

    has_any = len(sessions) > 0 or len(records) > 0 or kpis["total_detections"] > 0
    return AnalysisSummary(
        connected=True,
        has_results=has_any,
        status_message="Connected to SQLite database." if has_any else "Ready to process CCTV footage.",
        session_id=session_id,
        video_name=video_name,
        processed_video_path=find_processed_video_for_session(session_id),
        total_sessions=len(sessions),
        total_detections=kpis["total_detections"],
        helmet_detections=kpis["helmet_detections"],
        no_helmet_detections=kpis["no_helmet_detections"],
        evidence_captured=kpis["evidence_captured"],
        needs_review=kpis["needs_review"],
        records=records,
    )


def export_violations_csv(session_id: Optional[str] = None) -> bytes:
    _ensure_backend_paths()
    from reports.csv_exporter import CSVExporter

    exporter = CSVExporter(get_database())
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        out_path = tmp.name
    try:
        exporter.export_violations_to_csv(output_path=out_path, session_id=session_id, violation_type="NO_HELMET")
        return Path(out_path).read_bytes()
    finally:
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass


def export_sessions_csv() -> bytes:
    _ensure_backend_paths()
    from reports.csv_exporter import CSVExporter

    exporter = CSVExporter(get_database())
    with tempfile.NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
        out_path = tmp.name
    try:
        exporter.export_sessions_to_csv(output_path=out_path)
        return Path(out_path).read_bytes()
    finally:
        if os.path.exists(out_path):
            try:
                os.remove(out_path)
            except OSError:
                pass
