"""
High-level text recognition utilities.

This module wraps the low-level CRNN recognizer and will later contain:
- Vocabulary handling (English + Indic language)
- CTC-based decoding (greedy / beam search)
- Confidence scoring
"""

from .inference import TextRecognitionModel

__all__ = ["TextRecognitionModel"]

