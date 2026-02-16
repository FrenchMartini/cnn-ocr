from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

import albumentations as A
import cv2
import numpy as np


ENGLISH_CHARS = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Example Hindi (Devanagari) subset for multilingual support.
HINDI_CHARS = "अआइईउऊएऐओऔकखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह"


@dataclass
class SyntheticWord:
    text: str
    bbox: Tuple[int, int, int, int]


@dataclass
class SyntheticTable:
    bbox: Tuple[int, int, int, int]
    cells: List[Tuple[int, int, str, Tuple[int, int, int, int]]]  # row, col, text, bbox


@dataclass
class SyntheticSample:
    image: np.ndarray
    words: List[SyntheticWord]
    tables: List[SyntheticTable]


class SyntheticDocumentGenerator:
    """
    Lightweight synthetic document generator for training and evaluation.

    Generates:
    - Random text lines
    - Simple tables (borderless)
    - Optional multilingual text (English + Hindi subset)
    - Augmentations: skew, blur, noise, rotation via Albumentations
    """

    def __init__(
        self,
        width: int = 1024,
        height: int = 768,
        use_multilingual: bool = True,
    ):
        self.width = width
        self.height = height
        self.use_multilingual = use_multilingual

        self.augment = A.Compose(
            [
                A.ShiftScaleRotate(
                    shift_limit=0.02,
                    scale_limit=0.05,
                    rotate_limit=5,
                    border_mode=cv2.BORDER_REPLICATE,
                    p=0.7,
                ),
                A.GaussianBlur(blur_limit=(3, 5), p=0.5),
                A.GaussNoise(var_limit=(5.0, 30.0), p=0.5),
            ]
        )

    def _random_text(self, min_len: int = 3, max_len: int = 12) -> str:
        length = random.randint(min_len, max_len)
        if self.use_multilingual and random.random() < 0.3:
            alphabet = ENGLISH_CHARS + HINDI_CHARS
        else:
            alphabet = ENGLISH_CHARS
        return "".join(random.choice(alphabet) for _ in range(length))

    def _draw_text(self, img: np.ndarray, text: str, x: int, y: int, scale: float = 0.7):
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 1
        (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
        cv2.putText(img, text, (x, y + th), font, scale, (0, 0, 0), thickness, cv2.LINE_AA)
        return (x, y, tw, th)

    def _add_text_lines(self, img: np.ndarray, n_lines: int = 5) -> List[SyntheticWord]:
        words: List[SyntheticWord] = []
        y = 60
        for _ in range(n_lines):
            x = 50
            n_words = random.randint(3, 8)
            for _ in range(n_words):
                txt = self._random_text()
                bbox = self._draw_text(img, txt, x, y)
                words.append(SyntheticWord(text=txt, bbox=bbox))
                x += bbox[2] + random.randint(15, 40)
            y += random.randint(40, 60)
        return words

    def _add_table(self, img: np.ndarray) -> SyntheticTable:
        rows = random.randint(2, 4)
        cols = random.randint(2, 5)
        start_x = random.randint(50, 150)
        start_y = random.randint(self.height // 2, self.height - 200)
        cell_w = random.randint(80, 120)
        cell_h = random.randint(30, 50)

        cells: List[Tuple[int, int, str, Tuple[int, int, int, int]]] = []
        for r in range(rows):
            for c in range(cols):
                txt = self._random_text(min_len=2, max_len=6)
                x = start_x + c * cell_w + 5
                y = start_y + r * cell_h + 5
                bbox = self._draw_text(img, txt, x, y)
                x_b, y_b, w_b, h_b = bbox
                cells.append((r, c, txt, (x_b, y_b, w_b, h_b)))

        tbl_bbox = (
            start_x,
            start_y,
            cols * cell_w,
            rows * cell_h,
        )
        return SyntheticTable(bbox=tbl_bbox, cells=cells)

    def generate(self) -> SyntheticSample:
        img = np.ones((self.height, self.width, 3), dtype=np.uint8) * 255
        words = self._add_text_lines(img, n_lines=random.randint(3, 7))
        tables: List[SyntheticTable] = []
        if random.random() < 0.7:
            tbl = self._add_table(img)
            tables.append(tbl)
            for _, _, txt, bbox in tbl.cells:
                words.append(SyntheticWord(text=txt, bbox=bbox))

        # Apply augmentations
        aug = self.augment(image=img)
        img_aug = aug["image"]
        return SyntheticSample(image=img_aug, words=words, tables=tables)


__all__ = [
    "ENGLISH_CHARS",
    "HINDI_CHARS",
    "SyntheticWord",
    "SyntheticTable",
    "SyntheticSample",
    "SyntheticDocumentGenerator",
]

