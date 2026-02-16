from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch

from ocr.preprocessing import preprocess_document
from ocr.detection import TextDetectionModel, DetectedTextBox
from ocr.recognition import TextRecognitionModel
from ocr.layout import WordInstance, group_words_into_lines, group_lines_into_blocks
from ocr.tables import detect_tables_from_lines
from ocr.diagrams import detect_diagrams
from ocr.classification import RegionClassificationModel
from ocr.inference.markdown import blocks_and_tables_to_markdown


class OCRPipeline:
    """
    End-to-end OCR pipeline:
    - Preprocess image
    - Detect text regions (CNN detector)
    - Recognize text (CRNN recognizer)
    - Group into lines and blocks
    - Detect tables and diagrams
    - Classify non-text image regions (logos, signatures, stamps)
    - Produce structured JSON and Markdown
    """

    def __init__(self, device: str | None = None, lightweight: bool = False):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.lightweight = lightweight

        # Models
        self.detector = TextDetectionModel(score_threshold=0.6, device=str(self.device))
        self.recognizer = TextRecognitionModel(device=str(self.device))
        self.region_classifier = RegionClassificationModel(device=str(self.device))

    @staticmethod
    def _prepare_tensor(image_bgr: np.ndarray) -> torch.Tensor:
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
        return tensor.unsqueeze(0)  # (1, 3, H, W)

    @staticmethod
    def _crop_and_resize(
        image_bgr: np.ndarray,
        bbox: Tuple[int, int, int, int],
        out_height: int = 32,
        min_width: int = 32,
    ) -> np.ndarray:
        h_img, w_img = image_bgr.shape[:2]
        x, y, w, h = bbox
        x = max(0, x)
        y = max(0, y)
        w = max(1, min(w, w_img - x))
        h = max(1, min(h, h_img - y))
        crop = image_bgr[y : y + h, x : x + w]
        scale = out_height / max(h, 1)
        new_w = max(int(w * scale), min_width)
        resized = cv2.resize(crop, (new_w, out_height), interpolation=cv2.INTER_LINEAR)
        return resized

    def _detect_and_recognize(
        self, image_bgr: np.ndarray
    ) -> Tuple[List[WordInstance], List[Tuple[int, int, int, int]]]:
        """
        Detect text regions and recognize text within them.

        Returns:
            words: list of WordInstance
            text_bboxes: list of bboxes for all detected text regions
        """
        tensor = self._prepare_tensor(image_bgr)
        boxes_batch = self.detector(tensor)
        boxes: List[DetectedTextBox] = boxes_batch[0] if boxes_batch else []

        if not boxes:
            return [], []

        crops: List[np.ndarray] = []
        bboxes: List[Tuple[int, int, int, int]] = []
        scores: List[float] = []

        for box in boxes:
            crop = self._crop_and_resize(image_bgr, box.bbox)
            crops.append(crop)
            bboxes.append(box.bbox)
            scores.append(box.score)

        # Prepare batch for recognizer
        tensors = []
        max_w = max(c.shape[1] for c in crops)
        for c in crops:
            h, w, _ = c.shape
            if w < max_w:
                pad = np.zeros((h, max_w - w, 3), dtype=c.dtype)
                c = np.concatenate([c, pad], axis=1)
            t = torch.from_numpy(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
            tensors.append(t)
        batch = torch.stack(tensors, dim=0)  # (N_words, 3, H, W)

        recognized = self.recognizer(batch)

        words: List[WordInstance] = []
        for bbox, score, rec in zip(bboxes, scores, recognized):
            words.append(WordInstance(text=rec.text, bbox=bbox, score=score * rec.confidence))

        return words, bboxes

    def run(self, image_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Run the full OCR pipeline on a single-page image (BGR OpenCV format).

        Returns a dict with:
        - pages: list with a single page containing words, lines, blocks, tables, diagrams, regions
        - markdown: Markdown representation of the content
        """
        processed_color, binary = preprocess_document(image_bgr)
        h, w = processed_color.shape[:2]

        # 1) Text detection + recognition
        words, text_bboxes = self._detect_and_recognize(processed_color)

        # 2) Layout: lines and blocks
        lines = group_words_into_lines(words)
        blocks = group_lines_into_blocks(lines)

        # 3) Table detection
        tables = detect_tables_from_lines(lines)

        # 4) Diagram detection
        diagrams = detect_diagrams(binary, text_bboxes)

        # 5) Region classification (logos, signatures, stamps) - use diagram boxes as candidates
        regions_json: List[Dict[str, Any]] = []
        if not self.lightweight and diagrams:
            patches = []
            region_bboxes = []
            for d in diagrams:
                x, y, bw, bh = d.bbox
                crop = processed_color[y : y + bh, x : x + bw]
                if crop.size == 0:
                    continue
                crop_resized = cv2.resize(crop, (128, 128), interpolation=cv2.INTER_LINEAR)
                t = torch.from_numpy(cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
                patches.append(t)
                region_bboxes.append(d.bbox)

            if patches:
                batch_patches = torch.stack(patches, dim=0)
                classified = self.region_classifier(batch_patches, region_bboxes)
                for cr in classified:
                    regions_json.append(
                        {
                            "label": cr.label,
                            "confidence": cr.confidence,
                            "bbox": list(cr.bbox),
                        }
                    )

        # 6) Build JSON structures
        words_json: List[Dict[str, Any]] = []
        lines_json: List[Dict[str, Any]] = []
        blocks_json: List[Dict[str, Any]] = []
        tables_json: List[Dict[str, Any]] = []
        diagrams_json: List[Dict[str, Any]] = []

        word_id = 0
        # Build block/line/word hierarchy
        for block in blocks:
            blocks_json.append(
                {
                    "id": block.id,
                    "bbox": list(block.bbox),
                }
            )
            for line in block.lines:
                lines_json.append(
                    {
                        "id": line.id,
                        "block_id": block.id,
                        "bbox": list(line.bbox),
                    }
                )
                # Order words left-to-right
                for w_inst in sorted(line.words, key=lambda w: w.bbox[0]):
                    words_json.append(
                        {
                            "id": word_id,
                            "text": w_inst.text,
                            "bbox": list(w_inst.bbox),
                            "confidence": float(w_inst.score),
                            "block_id": block.id,
                            "line_id": line.id,
                        }
                    )
                    word_id += 1

        for tbl in tables:
            cells_json = []
            for c in tbl.cells:
                cells_json.append(
                    {
                        "row": c.row,
                        "col": c.col,
                        "bbox": list(c.bbox),
                        "text": c.text,
                    }
                )
            tables_json.append(
                {
                    "id": tbl.id,
                    "bbox": list(tbl.bbox),
                    "n_rows": tbl.n_rows,
                    "n_cols": tbl.n_cols,
                    "cells": cells_json,
                }
            )

        for d in diagrams:
            diagrams_json.append(
                {
                    "id": d.id,
                    "bbox": list(d.bbox),
                }
            )

        # 7) Markdown
        markdown = blocks_and_tables_to_markdown(blocks, tables)

        page = {
            "page_index": 0,
            "width": w,
            "height": h,
            "words": words_json,
            "lines": lines_json,
            "blocks": blocks_json,
            "tables": tables_json,
            "diagrams": diagrams_json,
            "regions": regions_json,
        }

        return {
            "pages": [page],
            "markdown": markdown,
        }


__all__ = ["OCRPipeline"]

