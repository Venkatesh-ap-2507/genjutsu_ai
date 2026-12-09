"""Shared data types passed between pipeline stages."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Face:
    """One detected face in one image or frame."""

    bbox: np.ndarray            # (4,) x1, y1, x2, y2
    landmarks: np.ndarray       # (N, 2) keypoints, N = 5 for SCRFD
    score: float
    embedding: np.ndarray | None = None   # (512,) L2-normalised identity vector


@dataclass
class SimilarityTransform:
    """2D similarity transform: x' = scale * R(rotation) @ x + translation."""

    scale: float
    rotation: float             # radians
    translation: np.ndarray     # (2,)

    @property
    def matrix(self) -> np.ndarray:
        """2x3 affine matrix, usable with cv2.warpAffine."""
        c, s = np.cos(self.rotation), np.sin(self.rotation)
        r = self.scale * np.array([[c, -s], [s, c]])
        return np.hstack([r, self.translation.reshape(2, 1)])


@dataclass
class FrameReport:
    """What happened to one frame. The orchestrator reads these."""

    index: int
    faces_found: int
    track_id: int | None = None   # which tracked face this report is about
    identity_similarity: float | None = None
    retries: int = 0
    notes: list[str] = field(default_factory=list)
