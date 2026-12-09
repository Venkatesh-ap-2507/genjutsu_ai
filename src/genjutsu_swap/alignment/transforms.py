"""Step 4: alignment, scale and rotation from landmarks.

Closed-form least-squares (Umeyama 1991). This is exact and fast, so it runs
in code, not in the LLM.
"""

from __future__ import annotations

import numpy as np

from ..types import SimilarityTransform

# Standard 5-point ArcFace template for a 112x112 aligned crop:
# left eye, right eye, nose tip, left mouth corner, right mouth corner.
ARCFACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


def estimate_similarity(src: np.ndarray, dst: np.ndarray) -> SimilarityTransform:
    """Best scale, rotation and translation mapping src points onto dst points.

    src, dst: (N, 2) arrays of matching landmarks, N >= 2.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 2:
        raise ValueError("src and dst must both be (N, 2) with N >= 2")

    mu_src, mu_dst = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - mu_src, dst - mu_dst
    var_src = (src_c**2).sum() / len(src)
    if var_src < 1e-12:
        raise ValueError("source points are degenerate (all the same)")

    cov = dst_c.T @ src_c / len(src)
    u, d, vt = np.linalg.svd(cov)
    sign = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1] = -1  # avoid a reflection
    r = u @ np.diag(sign) @ vt

    scale = float((d * sign).sum() / var_src)
    rotation = float(np.arctan2(r[1, 0], r[0, 0]))
    translation = mu_dst - scale * r @ mu_src
    return SimilarityTransform(scale=scale, rotation=rotation, translation=translation)


def apply_transform(t: SimilarityTransform, points: np.ndarray) -> np.ndarray:
    """Apply a similarity transform to (N, 2) points."""
    m = t.matrix
    return np.asarray(points, dtype=np.float64) @ m[:, :2].T + m[:, 2]
