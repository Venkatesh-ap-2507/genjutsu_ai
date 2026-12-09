"""Pinhole camera projection between 3D camera coordinates and 2D pixels.

Intrinsics K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].
World -> camera: X_c = R @ X_w + t.  Camera -> pixel: u = fx X/Z + cx, v = fy Y/Z + cy.
Pixel + depth -> camera: X = (u - cx) Z / fx, Y = (v - cy) Z / fy.
Depth Z is distance along the optical axis (not along the ray).
"""

from __future__ import annotations

import numpy as np

from .arrays import as_array, points
from .errors import MathInputError
from .rotations import check_rotation


def intrinsics(fx: float | None = None, fy: float | None = None, cx: float | None = None, cy: float | None = None,
               image_size: tuple[int, int] | None = None, fov_x_deg: float | None = None) -> tuple[np.ndarray, list[str]]:
    """Build K. Missing values are approximated from the image size, and every
    approximation is reported in the returned notes."""
    notes = []
    if image_size is not None:
        w, h = image_size
        if w <= 0 or h <= 0:
            raise MathInputError("image_size must be positive [width, height]")
    if fx is None:
        if image_size is None:
            raise MathInputError("give fx (and ideally fy, cx, cy) or image_size")
        if fov_x_deg is not None:
            if not 0 < fov_x_deg < 180:
                raise MathInputError("fov_x_deg must be between 0 and 180")
            fx = (w / 2) / np.tan(np.radians(fov_x_deg) / 2)
            notes.append(f"fx computed from fov_x_deg={fov_x_deg}")
        else:
            fx = float(w)
            notes.append("fx approximated as image width (about 53 deg horizontal field of view); give real intrinsics for accurate metric results")
    fy = fx if fy is None else fy
    if cx is None or cy is None:
        if image_size is None:
            raise MathInputError("give cx and cy, or image_size")
        cx = w / 2 if cx is None else cx
        cy = h / 2 if cy is None else cy
        notes.append("principal point assumed at the image centre")
    if fx <= 0 or fy <= 0:
        raise MathInputError("focal lengths must be positive")
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]]), notes


def _extrinsics(R, t) -> tuple[np.ndarray, np.ndarray]:
    R = np.eye(3) if R is None else check_rotation(R)
    t = np.zeros(3) if t is None else as_array(t, "t", (3,))
    return R, t


def project(points_3d, K: np.ndarray, R=None, t=None) -> dict:
    X = points(points_3d, "points_3d", dims=(3,))
    R, t = _extrinsics(R, t)
    Xc = X @ R.T + t
    z = Xc[:, 2]
    behind = z <= 1e-9
    safe_z = np.where(behind, np.nan, z)
    uv = np.stack([K[0, 0] * Xc[:, 0] / safe_z + K[0, 2], K[1, 1] * Xc[:, 1] / safe_z + K[1, 2]], axis=1)
    return {"pixels": [None if b else p for b, p in zip(behind.tolist(), uv.tolist())], "depth": z.tolist(),
            "behind_camera": behind.tolist(), "camera_points": Xc.tolist()}


def unproject(pixels, depth, K: np.ndarray) -> np.ndarray:
    uv = points(pixels, "pixels", dims=(2,))
    z = as_array(depth, "depth")
    z = np.full(len(uv), float(z)) if z.ndim == 0 else z
    if z.shape != (len(uv),):
        raise MathInputError("depth must be one number or one per pixel")
    if np.any(z <= 0):
        raise MathInputError("depth must be positive (in front of the camera)")
    x = (uv[:, 0] - K[0, 2]) * z / K[0, 0]
    y = (uv[:, 1] - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=1)


def depth_map_to_points(depth_map, K: np.ndarray, stride: int = 1) -> np.ndarray:
    """Dense depth (H x W) to an (M x 3) point cloud, skipping invalid (<= 0) pixels."""
    D = as_array(depth_map, "depth_map", (None, None))
    vs, us = np.mgrid[0 : D.shape[0] : stride, 0 : D.shape[1] : stride]
    z = D[vs, us]
    ok = z > 0
    return unproject(np.stack([us[ok], vs[ok]], 1), z[ok], K)


def reprojection_error(points_3d, points_2d, K: np.ndarray, R=None, t=None) -> dict:
    obs = points(points_2d, "points_2d", dims=(2,))
    proj = project(points_3d, K, R, t)
    if any(proj["behind_camera"]):
        raise MathInputError("some 3D points are behind the camera")
    err = np.linalg.norm(np.asarray(proj["pixels"], dtype=float) - obs, axis=1)
    return {"rmse_px": float(np.sqrt((err**2).mean())), "max_px": float(err.max()), "per_point_px": err.tolist()}
