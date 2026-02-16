from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple, Dict


@dataclass
class WordInstance:
    text: str
    bbox: Tuple[int, int, int, int]  # x, y, w, h
    score: float


@dataclass
class Line:
    id: int
    bbox: Tuple[int, int, int, int]
    words: List[WordInstance]


@dataclass
class Block:
    id: int
    bbox: Tuple[int, int, int, int]
    lines: List[Line]


def _merge_bbox(bboxes: List[Tuple[int, int, int, int]]) -> Tuple[int, int, int, int]:
    xs = [b[0] for b in bboxes]
    ys = [b[1] for b in bboxes]
    x2s = [b[0] + b[2] for b in bboxes]
    y2s = [b[1] + b[3] for b in bboxes]
    x_min, y_min = min(xs), min(ys)
    x_max, y_max = max(x2s), max(y2s)
    return x_min, y_min, x_max - x_min, y_max - y_min


def group_words_into_lines(words: List[WordInstance], y_thresh: int = 10) -> List[Line]:
    """
    Group word boxes into text lines based on vertical proximity.
    """
    if not words:
        return []

    # Sort by y then x
    words_sorted = sorted(words, key=lambda w: (w.bbox[1], w.bbox[0]))
    lines: List[List[WordInstance]] = []
    current_line: List[WordInstance] = [words_sorted[0]]

    for w in words_sorted[1:]:
        _, y_prev, _, h_prev = current_line[-1].bbox
        _, y, _, h = w.bbox
        cy_prev = y_prev + h_prev / 2.0
        cy = y + h / 2.0
        if abs(cy - cy_prev) <= y_thresh:
            current_line.append(w)
        else:
            lines.append(current_line)
            current_line = [w]
    if current_line:
        lines.append(current_line)

    line_objs: List[Line] = []
    for i, line_words in enumerate(lines):
        bbox = _merge_bbox([w.bbox for w in line_words])
        line_objs.append(Line(id=i, bbox=bbox, words=line_words))
    return line_objs


def group_lines_into_blocks(lines: List[Line], y_gap_thresh: int = 25) -> List[Block]:
    """
    Group lines into paragraph-like blocks based on vertical gaps.
    """
    if not lines:
        return []

    lines_sorted = sorted(lines, key=lambda l: l.bbox[1])
    blocks: List[List[Line]] = []
    current_block: List[Line] = [lines_sorted[0]]

    for ln in lines_sorted[1:]:
        _, y_prev, _, h_prev = current_block[-1].bbox
        y = ln.bbox[1]
        gap = y - (y_prev + h_prev)
        if gap <= y_gap_thresh:
            current_block.append(ln)
        else:
            blocks.append(current_block)
            current_block = [ln]
    if current_block:
        blocks.append(current_block)

    block_objs: List[Block] = []
    for i, block_lines in enumerate(blocks):
        bbox = _merge_bbox([ln.bbox for ln in block_lines])
        block_objs.append(Block(id=i, bbox=bbox, lines=block_lines))
    return block_objs


__all__ = ["WordInstance", "Line", "Block", "group_words_into_lines", "group_lines_into_blocks"]

