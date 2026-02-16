from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class DetectedDiagram:
    id: int
    bbox: Tuple[int, int, int, int]


def detect_diagrams(binary_image: np.ndarray, text_bboxes: List[Tuple[int, int, int, int]]) -> List[DetectedDiagram]:
    """
    Very simple diagram detector:
    - Works on a binarized image.
    - Finds large connected components / contours with area above a threshold.
    - Discards regions that significantly overlap text boxes.
    """
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    diagrams: List[DetectedDiagram] = []
    diag_id = 0

    def _iou(b1, b2) -> float:
        x1, y1, w1, h1 = b1
        x2, y2, w2, h2 = b2
        xa = max(x1, x2)
        ya = max(y1, y2)
        xb = min(x1 + w1, x2 + w2)
        yb = min(y1 + h1, y2 + h2)
        inter = max(0, xb - xa) * max(0, yb - ya)
        if inter <= 0:
            return 0.0
        union = w1 * h1 + w2 * h2 - inter + 1e-6
        return inter / union

    h, w = binary_image.shape[:2]
    min_area = (h * w) * 0.01  # ignore very small regions

    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area = bw * bh
        if area < min_area:
            continue

        # Ignore if this heavily overlaps a text bbox (likely text region, not pure diagram).
        is_text_like = False
        for tb in text_bboxes:
            if _iou((x, y, bw, bh), tb) > 0.5:
                is_text_like = True
                break
        if is_text_like:
            continue

        diagrams.append(DetectedDiagram(id=diag_id, bbox=(x, y, bw, bh)))
        diag_id += 1

    return diagrams


__all__ = ["DetectedDiagram", "detect_diagrams"]

