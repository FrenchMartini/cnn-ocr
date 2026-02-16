from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np

from ocr.layout import Line


@dataclass
class TableCell:
    row: int
    col: int
    bbox: Tuple[int, int, int, int]
    text: str


@dataclass
class DetectedTable:
    id: int
    bbox: Tuple[int, int, int, int]
    n_rows: int
    n_cols: int
    cells: List[TableCell]


def _overlap_ratio(a_min: int, a_max: int, b_min: int, b_max: int) -> float:
    inter = max(0, min(a_max, b_max) - max(a_min, b_min))
    union = max(a_max, b_max) - min(a_min, b_min) + 1e-6
    return inter / union


def detect_tables_from_lines(lines: List[Line], min_cols: int = 2) -> List[DetectedTable]:
    """
    Heuristic table detector from text lines.

    Strategy:
    - For each line, take word x-center positions.
    - Cluster x-centers that align across multiple consecutive lines.
    - Treat such blocks as simple tables; assign row/column indices by sort order.
    """
    tables: List[DetectedTable] = []
    if not lines:
        return tables

    # Collect candidate grids where many words align in columns.
    table_id = 0
    for ln in lines:
        if len(ln.words) < min_cols:
            continue

        # For simplicity, treat any line with >= min_cols words as potential table row.
        # More advanced logic would look for multiple consecutive such lines.
        xs = []
        for w in ln.words:
            x, y, w_, h_ = w.bbox
            xs.append(x + w_ / 2.0)
        xs_arr = np.array(sorted(xs))

        # Cluster column centers using a 1D distance threshold.
        cols: List[List[float]] = [[float(xs_arr[0])]]
        for v in xs_arr[1:]:
            if abs(v - cols[-1][-1]) < 40:  # pixels
                cols[-1].append(float(v))
            else:
                cols.append([float(v)])
        col_centers = [float(np.mean(c)) for c in cols]
        if len(col_centers) < min_cols:
            continue

        # Build a single-row table for this heuristic; later we can extend to multi-row detection.
        col_centers_sorted = sorted(col_centers)
        cells: List[TableCell] = []
        for w in ln.words:
            x, y, w_, h_ = w.bbox
            cx = x + w_ / 2.0
            col_idx = int(np.argmin([abs(cx - c) for c in col_centers_sorted]))
            cells.append(TableCell(row=0, col=col_idx, bbox=w.bbox, text=w.text))

        # Table bbox = union of line bbox.
        tbl_bbox = ln.bbox
        tables.append(
            DetectedTable(
                id=table_id,
                bbox=tbl_bbox,
                n_rows=1,
                n_cols=len(col_centers_sorted),
                cells=cells,
            )
        )
        table_id += 1

    return tables


__all__ = ["TableCell", "DetectedTable", "detect_tables_from_lines"]

