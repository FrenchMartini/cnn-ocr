from __future__ import annotations

from typing import List, Tuple

import numpy as np


def _normalize_text(s: str) -> str:
    # Basic normalization: strip and lower; users can extend for language-specific rules.
    return "".join(s.strip().lower().split())


def cer(pred: str, target: str) -> float:
    """
    Character Error Rate using Levenshtein distance.
    """
    pred_n = _normalize_text(pred)
    tgt_n = _normalize_text(target)
    if len(tgt_n) == 0:
        return 0.0 if len(pred_n) == 0 else 1.0

    dp = np.zeros((len(tgt_n) + 1, len(pred_n) + 1), dtype=int)
    for i in range(len(tgt_n) + 1):
        dp[i, 0] = i
    for j in range(len(pred_n) + 1):
        dp[0, j] = j
    for i in range(1, len(tgt_n) + 1):
        for j in range(1, len(pred_n) + 1):
            cost = 0 if tgt_n[i - 1] == pred_n[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,      # deletion
                dp[i, j - 1] + 1,      # insertion
                dp[i - 1, j - 1] + cost,  # substitution
            )
    return float(dp[len(tgt_n), len(pred_n)] / max(1, len(tgt_n)))


def wer(pred: str, target: str) -> float:
    """
    Word Error Rate using Levenshtein distance on word tokens.
    """
    pred_tokens = _normalize_text(pred).split()
    tgt_tokens = _normalize_text(target).split()
    if len(tgt_tokens) == 0:
        return 0.0 if len(pred_tokens) == 0 else 1.0

    dp = np.zeros((len(tgt_tokens) + 1, len(pred_tokens) + 1), dtype=int)
    for i in range(len(tgt_tokens) + 1):
        dp[i, 0] = i
    for j in range(len(pred_tokens) + 1):
        dp[0, j] = j
    for i in range(1, len(tgt_tokens) + 1):
        for j in range(1, len(pred_tokens) + 1):
            cost = 0 if tgt_tokens[i - 1] == pred_tokens[j - 1] else 1
            dp[i, j] = min(
                dp[i - 1, j] + 1,
                dp[i, j - 1] + 1,
                dp[i - 1, j - 1] + cost,
            )
    return float(dp[len(tgt_tokens), len(pred_tokens)] / max(1, len(tgt_tokens)))


def bbox_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    """
    IoU for axis-aligned bounding boxes (x, y, w, h).
    """
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh

    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter + 1e-6
    return float(inter / union)


def detection_iou(pred_boxes: List[Tuple[int, int, int, int]], gt_boxes: List[Tuple[int, int, int, int]]) -> float:
    """
    Mean IoU between predicted and ground-truth boxes using 1-1 greedy matching.
    """
    if not pred_boxes or not gt_boxes:
        return 0.0
    used_gt = set()
    ious = []
    for pb in pred_boxes:
        best_iou, best_j = 0.0, None
        for j, gb in enumerate(gt_boxes):
            if j in used_gt:
                continue
            iou_val = bbox_iou(pb, gb)
            if iou_val > best_iou:
                best_iou, best_j = iou_val, j
        if best_j is not None:
            used_gt.add(best_j)
            ious.append(best_iou)
    if not ious:
        return 0.0
    return float(sum(ious) / len(ious))


def table_structure_accuracy(
    pred_cells: List[Tuple[int, int, str]],
    gt_cells: List[Tuple[int, int, str]],
) -> float:
    """
    Simple table structure accuracy:
    - Each cell is represented as (row, col, text).
    - Accuracy = correct cell text at correct (row, col) / max(|pred|, |gt|).
    """
    if not pred_cells and not gt_cells:
        return 1.0
    pred_map = {(r, c): t for (r, c, t) in pred_cells}
    gt_map = {(r, c): t for (r, c, t) in gt_cells}
    keys = set(pred_map.keys()) | set(gt_map.keys())
    correct = 0
    for k in keys:
        pt = _normalize_text(pred_map.get(k, ""))
        gt = _normalize_text(gt_map.get(k, ""))
        if pt == gt and gt != "":
            correct += 1
    denom = max(len(pred_cells), len(gt_cells), 1)
    return float(correct / denom)


__all__ = ["cer", "wer", "bbox_iou", "detection_iou", "table_structure_accuracy"]

