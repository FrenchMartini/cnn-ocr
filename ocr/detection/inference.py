from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torch import nn

from ocr.models import EASTTextDetector


@dataclass
class DetectedTextBox:
    """
    Simple container for detected text bounding boxes.
    """

    bbox: Tuple[int, int, int, int]  # x, y, w, h
    score: float


class TextDetectionModel(nn.Module):
    """
    Wrapper around `EASTTextDetector` for inference-time convenience.

    NOTE: Post-processing here is intentionally minimal; full production-quality
    geometry decoding and NMS will be added in later phases.
    """

    def __init__(self, score_threshold: float = 0.5, device: str | None = None):
        super().__init__()
        self.detector = EASTTextDetector()
        self.score_threshold = score_threshold
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.to(self.device)

    @staticmethod
    def _nms(boxes: List[DetectedTextBox], iou_thresh: float = 0.3) -> List[DetectedTextBox]:
        """
        Simple NMS over axis-aligned boxes.
        """
        if not boxes:
            return []

        b = np.array([list(x.bbox) for x in boxes], dtype=np.float32)
        scores = np.array([x.score for x in boxes], dtype=np.float32)

        x1 = b[:, 0]
        y1 = b[:, 1]
        x2 = b[:, 0] + b[:, 2]
        y2 = b[:, 1] + b[:, 3]

        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]

        keep: List[int] = []
        while order.size > 0:
            i = int(order[0])
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1 + 1)
            h = np.maximum(0.0, yy2 - yy1 + 1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

            inds = np.where(iou <= iou_thresh)[0]
            order = order[inds + 1]

        return [boxes[i] for i in keep]

    def forward(self, images: torch.Tensor) -> List[List[DetectedTextBox]]:
        """
        Args:
            images: (N, 3, H, W) tensor in [0,1] or [0,255]

        Returns:
            list of per-image lists of `DetectedTextBox`.
        """
        self.eval()
        with torch.no_grad():
            images = images.to(self.device)
            score_map, geo_map = self.detector(images)

        score_map_np = score_map.cpu().numpy()  # (N, 1, H', W')
        results: List[List[DetectedTextBox]] = []

        for n in range(score_map_np.shape[0]):
            sm = score_map_np[n, 0]
            # Threshold the score map to get candidate regions
            _, thr = cv2.threshold(sm.astype(np.float32), self.score_threshold, 1.0, cv2.THRESH_BINARY)
            thr_uint8 = (thr * 255).astype(np.uint8)

            contours, _ = cv2.findContours(thr_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            boxes: List[DetectedTextBox] = []
            for cnt in contours:
                x, y, w, h = cv2.boundingRect(cnt)
                if w * h < 10:  # ignore very small artifacts
                    continue
                region_scores = sm[y : y + h, x : x + w]
                mean_score = float(region_scores.mean())
                if mean_score < self.score_threshold:
                    continue
                # Upscale back to input resolution (backbone stride ~4)
                boxes.append(
                    DetectedTextBox(
                        bbox=(int(x * 4), int(y * 4), int(w * 4), int(h * 4)),
                        score=mean_score,
                    )
                )

            boxes = self._nms(boxes)
            results.append(boxes)

        return results

