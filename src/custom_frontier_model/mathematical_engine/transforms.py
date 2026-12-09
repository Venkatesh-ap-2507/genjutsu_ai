"""Similarity / rigid transforms in 2D and 3D, fitted from point pairs.

Model: dst ~= s * R @ src + t  (s scale, R rotation, t translation).
Fit: closed-form least squares (Umeyama 1991): SVD of the cross-covariance
of the centred point sets. Exact for noise-free data, optimal in the
least-squares sense otherwise. Every fit reports its residuals so the
caller can see how well the model explains the points.
"""

from __future__ import annotations

import numpy as np

from .arrays import as_array, points
from .errors import MathInputError
from .rotations import matrix_to_euler

# 5-point ArcFace template (112 x 112): left eye, right eye, nose, left mouth, right mouth.
ARCFACE_112 = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]])
# 5-point FFHQ template (512 x 512) used by GFPGAN-style restorers.
FFHQ_512 = np.array([[192.98138, 239.94708], [318.90277, 240.19360], [256.63416, 314.01935],
                     [201.26117, 371.41043], [313.08905, 371.15118]])
TEMPLATES = {"arcface_112": ARCFACE_112, "arcface_128": ARCFACE_112 + [8.0, 0.0], "ffhq_512": FFHQ_512}


def fit_similarity(src, dst, allow_scale: bool = True, allow_reflection: bool = False) -> dict:
    src = points(src, "src", min_rows=2)
    dst = points(dst, "dst", min_rows=2)
    if src.shape != dst.shape:
        raise MathInputError(f"src and dst must match, got {src.shape} and {dst.shape}")
    n, d = src.shape
    if d == 3 and n < 3:
        raise MathInputError("3D fits need at least 3 non-collinear points")

    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    var_s = (sc**2).sum() / n
    if var_s < 1e-12:
        raise MathInputError("src points are all the same; transform is undefined")
    cov = dc.T @ sc / n
    U, S, Vt = np.linalg.svd(cov)
    sign = np.ones(d)
    if not allow_reflection and np.linalg.det(U) * np.linalg.det(Vt) < 0:
        sign[-1] = -1
    R = U @ np.diag(sign) @ Vt
    s = float((S * sign).sum() / var_s) if allow_scale else 1.0
    t = mu_d - s * R @ mu_s

    pred = s * src @ R.T + t
    err = np.linalg.norm(pred - dst, axis=1)
    out = {
        "scale": s,
        "rotation_matrix": R.tolist(),
        "translation": t.tolist(),
        "matrix": np.hstack([s * R, t[:, None]]).tolist(),   # d x (d+1), usable with cv2.warpAffine in 2D
        "residuals": {"rmse": float(np.sqrt((err**2).mean())), "max": float(err.max()), "per_point": err.tolist()},
        "checks": {"determinant_R": float(np.linalg.det(R)), "orthogonality_error": float(np.abs(R @ R.T - np.eye(d)).max())},
    }
    if d == 2:
        out["rotation_deg"] = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    else:
        out["rotation_euler"] = matrix_to_euler(R) if np.linalg.det(R) > 0 else None
    return out


def to_homogeneous(matrix) -> np.ndarray:
    """Accept d x (d+1) (2x3, 3x4) or (d+1) x (d+1) (3x3, 4x4) and return the square form."""
    m = as_array(matrix, "matrix")
    if m.ndim != 2 or m.shape not in ((2, 3), (3, 3), (3, 4), (4, 4)):
        raise MathInputError(f"matrix must be 2x3, 3x3, 3x4 or 4x4, got {m.shape}")
    if m.shape[0] == m.shape[1]:
        if not np.allclose(m[-1], np.eye(m.shape[0])[-1]):
            raise MathInputError("square matrix must be homogeneous (last row 0 ... 0 1)")
        return m
    return np.vstack([m, np.eye(m.shape[1])[-1]])


def apply_transform(matrix, pts) -> np.ndarray:
    H = to_homogeneous(matrix)
    d = H.shape[0] - 1
    p = points(pts, "points", dims=(d,))
    return p @ H[:d, :d].T + H[:d, d]


def compose(first, then) -> np.ndarray:
    """Matrix that applies `first`, then `then`."""
    A, B = to_homogeneous(first), to_homogeneous(then)
    if A.shape != B.shape:
        raise MathInputError("both transforms must have the same dimension")
    return (B @ A)[:-1]


def invert(matrix) -> np.ndarray:
    H = to_homogeneous(matrix)
    if abs(np.linalg.det(H)) < 1e-12:
        raise MathInputError("transform is singular and cannot be inverted")
    return np.linalg.inv(H)[:-1]
