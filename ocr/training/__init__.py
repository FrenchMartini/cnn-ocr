"""Training pipelines, synthetic data generators, and evaluation metrics."""

from .metrics import cer, wer, bbox_iou, detection_iou, table_structure_accuracy
from .synthetic import SyntheticDocumentGenerator

__all__ = [
    "cer",
    "wer",
    "bbox_iou",
    "detection_iou",
    "table_structure_accuracy",
    "SyntheticDocumentGenerator",
]

