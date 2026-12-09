"""Head-centred coordinate frame and metric scale from 68 3D landmarks (iBUG 68 layout).

Input landmarks are insightface 1k3d68 output: x, y in image pixels, z relative
depth in the same pixel units, larger z = further from the camera.

Head frame (pose-invariant): origin at the midpoint between the eye centres,
x towards the subject's left eye (image right when frontal), y down towards the
mouth, z = x cross y (away from the camera). Units: millimetres, using the
average adult interpupillary distance (63 mm) as the scale. That scale is an
assumption; it is reported with every result.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MEAN_IPD_MM = 63.0

# iBUG 68 index sets. "right_*" is the subject's right side (image left when facing the camera).
JAW = list(range(0, 17))
RIGHT_BROW = list(range(17, 22))
LEFT_BROW = list(range(22, 27))
NOSE_BRIDGE = [27, 28, 29, 30]
NOSE_BASE = [31, 32, 33, 34, 35]
RIGHT_EYE = list(range(36, 42))
LEFT_EYE = list(range(42, 48))
OUTER_LIPS = list(range(48, 60))
INNER_LIPS = list(range(60, 68))
NOSE_TIP, SUBNASALE, NASION, MENTON = 30, 33, 27, 8


@dataclass
class HeadFrame:
    origin: np.ndarray        # (3,) in landmark units
    axes: np.ndarray          # (3, 3) rows = unit x, y, z axes in landmark space
    mm_per_unit: float

    def to_head(self, pts: np.ndarray) -> np.ndarray:
        """Landmark-space points (N,3) -> head frame, mm."""
        return (np.asarray(pts, float) - self.origin) @ self.axes.T * self.mm_per_unit

    def to_camera_mm(self, pts: np.ndarray) -> np.ndarray:
        """Landmark-space points -> camera-aligned axes in mm (origin unchanged, no rotation)."""
        return (np.asarray(pts, float) - self.origin) * self.mm_per_unit

    def from_head(self, pts_mm: np.ndarray) -> np.ndarray:
        """Head frame (mm) -> landmark space (pixels x, y and relative z)."""
        return np.asarray(pts_mm, float) / self.mm_per_unit @ self.axes + self.origin

    @property
    def rotation(self) -> np.ndarray:
        """Rotation taking head-frame directions to camera directions (columns = head axes)."""
        return self.axes.T


def head_frame(lm68: np.ndarray) -> HeadFrame:
    lm = np.asarray(lm68, float)
    if lm.shape != (68, 3):
        raise ValueError(f"need 68x3 landmarks, got {lm.shape}")
    r_eye, l_eye = lm[RIGHT_EYE].mean(0), lm[LEFT_EYE].mean(0)
    mid = (r_eye + l_eye) / 2
    ex = l_eye - r_eye
    ipd = float(np.linalg.norm(ex))
    if ipd < 1e-6:
        raise ValueError("eye centres coincide")
    ex /= ipd
    down = lm[OUTER_LIPS].mean(0) - mid
    ey = down - (down @ ex) * ex
    ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    return HeadFrame(origin=mid, axes=np.stack([ex, ey, ez]), mm_per_unit=MEAN_IPD_MM / ipd)
