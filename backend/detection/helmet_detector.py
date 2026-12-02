"""
detection/helmet_detector.py
Direct YOLO11n Helmet & NoHelmet Detection Module optimized for Ryzen 5 5500U CPU.
Classes: 0 = Helmet, 1 = NoHelmet.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
from typing import List, Optional, Tuple

import numpy as np
import torch


def _ensure_ultralytics_config_dir() -> None:
    if os.environ.get("YOLO_CONFIG_DIR"):
        return
    appdata = os.environ.get("APPDATA")
    target = Path(appdata) / "Ultralytics" if appdata else None
    try:
        if target is not None:
            target.mkdir(parents=True, exist_ok=True)
            probe = target / ".write_check"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return
    except Exception:
        pass
    fallback = Path(tempfile.gettempdir()) / "ultralytics_cfg"
    fallback.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(fallback)


_ensure_ultralytics_config_dir()
from ultralytics import YOLO

from utils.logger import setup_logger

logger = setup_logger("HelmetDetector")

_CPU_CONFIGURED = False


def configure_cpu_runtime(cpu_threads: int = 6, interop_threads: int = 1) -> None:
    """Configure PyTorch/OMP threads for 6-core Ryzen 5 5500U CPU inference."""
    global _CPU_CONFIGURED
    if _CPU_CONFIGURED:
        return
    os.environ.setdefault("OMP_NUM_THREADS", str(cpu_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(cpu_threads))
    try:
        torch.set_num_threads(int(cpu_threads))
    except Exception:
        pass
    try:
        torch.set_num_interop_threads(int(interop_threads))
    except Exception:
        pass
    _CPU_CONFIGURED = True


@dataclass
class HelmetDetection:
    """Represents a single frame-level Helmet or NoHelmet detection."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    class_id: int                    # 0: Helmet, 1: NoHelmet
    class_name: str                  # "Helmet" or "NoHelmet"
    confidence: float

    @property
    def is_violation(self) -> bool:
        return self.class_id == 1 or "no" in self.class_name.lower()


class HelmetDetector:
    """CPU-optimized YOLO11n detector for Helmet (0) and NoHelmet (1)."""

    CLASS_LABELS = {
        0: "Helmet",
        1: "NoHelmet",
    }

    def __init__(
        self,
        weights_path: str = "../models/helmet_yolo11n.pt",
        confidence_threshold: float = 0.35,
        imgsz: int = 640,
        device: str = "cpu",
        fuse: bool = True,
        cpu_threads: int = 6,
        interop_threads: int = 1,
    ):
        configure_cpu_runtime(cpu_threads=cpu_threads, interop_threads=interop_threads)
        self.weights_path = self._resolve_weights_path(weights_path)
        self.confidence_threshold = float(confidence_threshold)
        self.imgsz = int(imgsz)
        self.device = "cpu" if device == "cuda" and not torch.cuda.is_available() else device
        self.fuse_enabled = bool(fuse)

        self.model = self._load_model()
        logger.info(
            f"HelmetDetector ready on {self.device.upper()} "
            f"(imgsz={self.imgsz}, conf={self.confidence_threshold:.2f}, fused={self.fuse_enabled}, "
            f"weights='{self.weights_path}')"
        )

    @staticmethod
    def _resolve_weights_path(weights_path: str) -> str:
        p = Path(weights_path)
        if p.exists():
            return str(p)
        backend_dir = Path(__file__).resolve().parent.parent
        project_root = backend_dir.parent
        for base in (backend_dir, project_root):
            cand = (base / weights_path).resolve()
            if cand.exists():
                return str(cand)
        if weights_path.startswith("models/"):
            alt = project_root / weights_path
            if alt.exists():
                return str(alt)
        return weights_path

    def _load_model(self) -> YOLO:
        if not os.path.exists(self.weights_path):
            raise FileNotFoundError(f"Helmet detection model weights not found at: {self.weights_path}")
        model = YOLO(self.weights_path)
        if self.fuse_enabled:
            try:
                model.fuse()
            except Exception as exc:
                logger.warning(f"In-memory model fusion skipped: {exc}")
        return model

    def detect(
        self,
        frame: np.ndarray,
        roi_bbox: Optional[Tuple[int, int, int, int]] = None,
    ) -> List[HelmetDetection]:
        """Run Helmet/NoHelmet inference on full frame or an optional ROI."""
        if frame is None or frame.size == 0:
            return []

        offset_x = 0
        offset_y = 0
        target_img = frame

        if roi_bbox is not None:
            rx1, ry1, rx2, ry2 = [int(v) for v in roi_bbox]
            h, w = frame.shape[:2]
            rx1, ry1 = max(0, rx1), max(0, ry1)
            rx2, ry2 = min(w, rx2), min(h, ry2)
            if rx2 > rx1 and ry2 > ry1:
                target_img = frame[ry1:ry2, rx1:rx2]
                offset_x, offset_y = rx1, ry1

        detections: List[HelmetDetection] = []
        try:
            with torch.inference_mode():
                results = self.model.predict(
                    source=target_img,
                    imgsz=self.imgsz,
                    conf=self.confidence_threshold,
                    device=self.device,
                    verbose=False,
                )

            if not results or results[0].boxes is None or len(results[0].boxes) == 0:
                return detections

            boxes = results[0].boxes
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)

            for box_arr, conf_val, cls_val in zip(xyxy, confs, classes):
                cls_id = int(cls_val)
                label = self.CLASS_LABELS.get(cls_id, "NoHelmet" if cls_id == 1 else "Helmet")
                detections.append(
                    HelmetDetection(
                        bbox=(
                            int(box_arr[0] + offset_x),
                            int(box_arr[1] + offset_y),
                            int(box_arr[2] + offset_x),
                            int(box_arr[3] + offset_y),
                        ),
                        class_id=cls_id,
                        class_name=label,
                        confidence=float(conf_val),
                    )
                )
        except Exception as exc:
            logger.error(f"Helmet inference failed: {exc}")

        return detections
