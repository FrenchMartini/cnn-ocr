"""
Model definitions for the OCR system.

This subpackage contains:
- Shared backbone/blocks
- Text detection networks
- Text recognition networks
"""

from .backbones import ResNetBackbone
from .text_detection import EASTTextDetector
from .text_recognition import CRNNTextRecognizer

__all__ = [
    "ResNetBackbone",
    "EASTTextDetector",
    "CRNNTextRecognizer",
]
