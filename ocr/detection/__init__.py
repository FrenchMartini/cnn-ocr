"""
High-level text detection utilities.

This module wraps the low-level CNN detector and will later contain:
- Pre/post-processing
- Score/geometry thresholding
- Bounding box and quadrilateral generation
- Rotated text handling
"""

from .inference import TextDetectionModel

__all__ = ["TextDetectionModel"]

