"""Small image helpers shared by the pipeline stages."""

from __future__ import annotations

import numpy as np

from .alignment import ARCFACE_TEMPLATE_112, estimate_similarity


def check_bgr_image(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("image must be an HxWx3 BGR array")
    if image.dtype != np.uint8:
        raise ValueError(f"image must be uint8, got {image.dtype}")


def arcface_template(size: int) -> np.ndarray:
    """ArcFace 5-point template for a size x size crop.

    Multiples of 112 scale the template. Multiples of 128 (InSwapper) scale by
    size/128 and shift right by 8 px per 128, matching insightface.
    """
    if size % 112 == 0:
        return ARCFACE_TEMPLATE_112 * (size / 112)
    if size % 128 == 0:
        ratio = size / 128
        return ARCFACE_TEMPLATE_112 * ratio + np.array([8.0 * ratio, 0.0])
    raise ValueError("size must be a multiple of 112 or 128")


def alignment_matrix(landmarks: np.ndarray, size: int) -> np.ndarray:
    """2x3 matrix that maps image pixels into the aligned size x size crop."""
    landmarks = np.asarray(landmarks, dtype=np.float64)
    if landmarks.shape != (5, 2):
        raise ValueError(f"expected 5 landmarks, got shape {landmarks.shape}")
    return estimate_similarity(landmarks, arcface_template(size)).matrix


def aligned_crop(image: np.ndarray, landmarks: np.ndarray, size: int = 112) -> np.ndarray:
    """Warp a face so its 5 landmarks sit on the ArcFace template, size x size."""
    import cv2

    return cv2.warpAffine(image, alignment_matrix(landmarks, size), (size, size), borderValue=0.0)


def arcface_window(crop: np.ndarray) -> np.ndarray:
    """Cut the ArcFace-aligned square out of a 128-multiple aligned crop.

    The 128 template is the 112 template shifted right by 8 px (per 128), so
    the 112-aligned face is a fixed window, no extra warp needed.
    """
    size = crop.shape[0]
    if crop.shape[1] != size or size % 128 != 0:
        raise ValueError("crop must be square with a side that is a multiple of 128")
    r = size // 128
    return crop[0 : 112 * r, 8 * r : 120 * r]
