"""
processing/video_processor.py
Direct CCTV Video Processing Engine for Helmet / NoHelmet detection.
"""

from pathlib import Path
import os
import time
from typing import Any, Callable, Dict, Optional

import cv2

from database.db_manager import DatabaseManager
from processing.frame_processor import FrameProcessor
from utils.logger import setup_logger
from utils.time_utils import get_current_iso_timestamp

logger = setup_logger("VideoProcessor")


class VideoProcessor:
    """Processes video streams frame-by-frame, writes annotated MP4, and logs SQLite totals."""

    def __init__(
        self,
        frame_processor: FrameProcessor,
        db_manager: DatabaseManager,
        output_dir: str = "../output_videos",
    ):
        self.frame_processor = frame_processor
        self.db = db_manager
        raw_out = Path(output_dir)
        if not raw_out.is_absolute():
            backend_dir = Path(__file__).resolve().parent.parent
            raw_out = (backend_dir / raw_out).resolve()
        self.output_dir = raw_out
        self.project_root = Path(__file__).resolve().parent.parent.parent
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _to_stored_path(self, p: Path) -> str:
        try:
            return p.resolve().relative_to(self.project_root.resolve()).as_posix()
        except Exception:
            return str(p)

    def process_video(
        self,
        video_path: str,
        session_id: str,
        frame_stride: int = 1,
        max_frames: Optional[int] = None,
        processing_mode: str = "Balanced",
        video_name_override: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, float, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Input video not found at: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        effective_total = min(total_frames, max_frames) if max_frames else total_frames
        video_filename = video_name_override or Path(video_path).name

        out_stem = Path(video_filename).stem
        out_filename = f"{out_stem}_helmet_{session_id[:8]}.mp4"
        out_path = self.output_dir / out_filename

        stride = max(1, int(frame_stride))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps / stride, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to initialize VideoWriter for '{out_path}'")

        self.frame_processor.reset(new_session_id=session_id)
        self.db.insert_session(
            session_id=session_id,
            video_name=video_filename,
            created_at=get_current_iso_timestamp(),
            total_frames=effective_total,
            fps=fps,
            processing_mode=processing_mode,
        )

        frame_idx = 0
        processed_count = 0
        start_time = time.perf_counter()

        logger.info(
            f"Starting helmet video processing: '{video_filename}' "
            f"({effective_total} frames, {fps:.1f} FPS, stride={stride})"
        )

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                if max_frames and frame_idx > max_frames:
                    break

                if (frame_idx - 1) % stride != 0:
                    continue

                timestamp_sec = frame_idx / fps
                annotated_frame, metrics = self.frame_processor.process_frame(
                    frame=frame,
                    frame_number=frame_idx,
                    timestamp_sec=timestamp_sec,
                )
                writer.write(annotated_frame)
                processed_count += 1

                if progress_callback:
                    pct = min(1.0, frame_idx / max(1, effective_total))
                    progress_callback(frame_idx, effective_total, pct, metrics)
        finally:
            cap.release()
            writer.release()

        elapsed_sec = max(0.05, time.perf_counter() - start_time)
        processing_fps = processed_count / elapsed_sec

        self.db.update_session_totals(
            session_id=session_id,
            total_vehicles=0,
            total_violations=self.frame_processor.violations_saved,
            total_detections=self.frame_processor.total_detections,
            helmet_detections=self.frame_processor.helmet_detections,
            no_helmet_detections=self.frame_processor.no_helmet_detections,
            output_video_path=self._to_stored_path(out_path),
            processing_time_sec=round(elapsed_sec, 2),
        )

        logger.info(
            f"Completed '{video_filename}' in {elapsed_sec:.2f}s ({processing_fps:.2f} FPS) | "
            f"Total={self.frame_processor.total_detections}, "
            f"Helmet={self.frame_processor.helmet_detections}, "
            f"NoHelmet={self.frame_processor.no_helmet_detections}, "
            f"Evidence={self.frame_processor.violations_saved}"
        )

        return {
            "session_id": session_id,
            "video_name": video_filename,
            "output_video_path": str(out_path),
            "processed_frames": processed_count,
            "total_frames": effective_total,
            "elapsed_seconds": round(elapsed_sec, 2),
            "processing_fps": round(processing_fps, 2),
            "total_detections": self.frame_processor.total_detections,
            "helmet_detections": self.frame_processor.helmet_detections,
            "no_helmet_detections": self.frame_processor.no_helmet_detections,
            "total_violations": self.frame_processor.violations_saved,
        }
