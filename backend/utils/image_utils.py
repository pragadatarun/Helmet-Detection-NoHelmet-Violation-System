"""
utils/image_utils.py
Geometric calculations, bounding box metrics, and OpenCV visualization helpers.
"""

from typing import Tuple, List, Optional
import cv2
import numpy as np


def compute_iou(boxA: Tuple[float, float, float, float], boxB: Tuple[float, float, float, float]) -> float:
    """
    Computes Intersection over Union (IoU) between two bounding boxes (x1, y1, x2, y2).
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_width = max(0.0, xB - xA)
    inter_height = max(0.0, yB - yA)
    inter_area = inter_width * inter_height

    boxA_area = max(0.0, (boxA[2] - boxA[0]) * (boxA[3] - boxA[1]))
    boxB_area = max(0.0, (boxB[2] - boxB[0]) * (boxB[3] - boxB[1]))

    union_area = boxA_area + boxB_area - inter_area
    if union_area <= 0:
        return 0.0

    return inter_area / union_area


def compute_centroid(box: Tuple[float, float, float, float]) -> Tuple[int, int]:
    """
    Calculates center (cx, cy) of bounding box (x1, y1, x2, y2).
    """
    cx = int((box[0] + box[2]) / 2.0)
    cy = int((box[1] + box[3]) / 2.0)
    return cx, cy


def compute_bottom_center(box: Tuple[float, float, float, float]) -> Tuple[int, int]:
    """
    Calculates ground contact point (bottom center) of a vehicle bounding box.
    Useful for tripwire stop-line crossing detection.
    """
    bx = int((box[0] + box[2]) / 2.0)
    by = int(box[3])
    return bx, by


def check_containment(inner_box: Tuple[float, float, float, float], outer_box: Tuple[float, float, float, float], tolerance: float = 0.15) -> float:
    """
    Calculates the fraction of inner_box area contained within outer_box.
    Returns value between 0.0 and 1.0.
    """
    xA = max(inner_box[0], outer_box[0])
    yA = max(inner_box[1], outer_box[1])
    xB = min(inner_box[2], outer_box[2])
    yB = min(inner_box[3], outer_box[3])

    inter_width = max(0.0, xB - xA)
    inter_height = max(0.0, yB - yA)
    inter_area = inter_width * inter_height

    inner_area = max(1.0, (inner_box[2] - inner_box[0]) * (inner_box[3] - inner_box[1]))
    return inter_area / inner_area


def line_intersects_segment(p1: Tuple[float, float], p2: Tuple[float, float], q1: Tuple[float, float], q2: Tuple[float, float]) -> bool:
    """
    Determines if segment p1-p2 intersects segment q1-q2.
    Uses 2D cross product orientation test.
    """
    def ccw(A, B, C):
        return (C[1] - A[1]) * (B[0] - A[0]) > (B[1] - A[1]) * (C[0] - A[0])

    return (ccw(p1, q1, q2) != ccw(p2, q1, q2)) and (ccw(p1, p2, q1) != ccw(p1, p2, q2))


def crop_image_with_padding(image: np.ndarray, bbox: Tuple[int, int, int, int], padding: int = 5) -> np.ndarray:
    """
    Crops region of interest with safety bounds checking and optional padding.
    bbox: (x1, y1, x2, y2)
    """
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]

    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)

    if x2 <= x1 or y2 <= y1:
        return np.zeros((10, 10, 3), dtype=np.uint8)

    return image[y1:y2, x1:x2].copy()


def draw_styled_box(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    label: str,
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    fill_label: bool = True
) -> np.ndarray:
    """
    Draws a clean bounding box with a rounded label header.
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

    if label:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        font_thick = 1
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, font_thick)

        label_y1 = max(0, y1 - text_h - 6)
        label_y2 = y1
        label_x2 = min(frame.shape[1], x1 + text_w + 8)

        if fill_label:
            cv2.rectangle(frame, (x1, label_y1), (label_x2, label_y2), color, -1)
            cv2.putText(frame, label, (x1 + 4, y1 - 4), font, font_scale, (0, 0, 0), font_thick, cv2.LINE_AA)
        else:
            cv2.putText(frame, label, (x1 + 4, y1 - 4), font, font_scale, color, font_thick, cv2.LINE_AA)

    return frame
