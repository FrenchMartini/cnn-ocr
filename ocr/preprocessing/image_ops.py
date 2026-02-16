from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def read_image_from_bytes(data: bytes) -> np.ndarray:
    """
    Decode image bytes into a BGR OpenCV image.
    """
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Failed to decode image bytes.")
    return img


def denoise_image(img: np.ndarray) -> np.ndarray:
    """
    Basic noise removal using bilateral filter.
    """
    return cv2.bilateralFilter(img, d=9, sigmaColor=75, sigmaSpace=75)


def _compute_skew_angle(img_gray: np.ndarray) -> float:
    """
    Estimate skew angle using Hough transform on edges.
    """
    edges = cv2.Canny(img_gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLines(edges, 1, np.pi / 180, threshold=150)
    if lines is None:
        return 0.0

    angles = []
    for rho, theta in lines[:, 0]:
        # Ignore near-vertical lines; we care about text baselines (near-horizontal)
        angle_deg = (theta * 180.0 / np.pi) - 90
        if -45 < angle_deg < 45:
            angles.append(angle_deg)

    if not angles:
        return 0.0
    return float(np.median(angles))


def deskew_image(img: np.ndarray) -> np.ndarray:
    """
    Deskew a document image using estimated skew angle.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    angle = _compute_skew_angle(gray)
    if abs(angle) < 0.5:
        return img

    h, w = gray.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return rotated


def binarize_image(img: np.ndarray) -> np.ndarray:
    """
    Adaptive thresholding-based binarization.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bin_img = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        21,
        10,
    )
    return bin_img


def normalize_contrast(img: np.ndarray) -> np.ndarray:
    """
    Contrast limited adaptive histogram equalization (CLAHE) on the luminance channel.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l)
    lab_eq = cv2.merge((l_eq, a, b))
    return cv2.cvtColor(lab_eq, cv2.COLOR_LAB2BGR)


def preprocess_document(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Full preprocessing pipeline for a document image.

    Returns:
        processed_color: contrast-normalized, denoised, deskewed BGR image
        processed_binary: binarized image useful for downstream heuristics
    """
    denoised = denoise_image(img)
    normalized = normalize_contrast(denoised)
    deskewed = deskew_image(normalized)
    binary = binarize_image(deskewed)
    return deskewed, binary


__all__ = [
    "read_image_from_bytes",
    "denoise_image",
    "deskew_image",
    "binarize_image",
    "normalize_contrast",
    "preprocess_document",
]

