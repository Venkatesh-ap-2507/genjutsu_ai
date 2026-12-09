"""Face detection plus dense landmarks (third-party insightface models already in models/buffalo_l).

- det_10g: face boxes and 5 keypoints
- 1k3d68: 68 landmarks in the iBUG layout with relative depth (x, y pixels; z same units, larger = further)
- 2d106det: 106 2D landmarks (kept in the output for downstream use; the object definitions use the 68 layout)
Licence: insightface model packs are non-commercial research only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class FaceLandmarks:
    bbox: np.ndarray            # x0, y0, x1, y1
    score: float
    kps5: np.ndarray            # (5, 2)
    lm68: np.ndarray            # (68, 3)
    lm106: np.ndarray | None    # (106, 2)
    pose_insightface: np.ndarray | None  # pitch, yaw, roll (deg) as insightface reports it


class FaceLandmarker:
    def __init__(self, models_dir: str | Path = "models", pack: str = "buffalo_l", det_size=(640, 640),
                 min_confidence: float = 0.5):
        from insightface.app import FaceAnalysis

        pack_dir = Path(models_dir).resolve() / pack
        if not pack_dir.exists():
            raise FileNotFoundError(f"insightface pack not found: {pack_dir}")
        self.app = FaceAnalysis(name=str(pack_dir), allowed_modules=["detection", "landmark_3d_68", "landmark_2d_106"])
        self.app.prepare(ctx_id=-1, det_thresh=min_confidence, det_size=tuple(det_size))

    def detect(self, image: np.ndarray) -> list[FaceLandmarks]:
        out = []
        for f in self.app.get(image):
            if getattr(f, "landmark_3d_68", None) is None:
                continue
            out.append(FaceLandmarks(
                bbox=np.asarray(f.bbox, float), score=float(f.det_score), kps5=np.asarray(f.kps, float),
                lm68=np.asarray(f.landmark_3d_68, float),
                lm106=None if getattr(f, "landmark_2d_106", None) is None else np.asarray(f.landmark_2d_106, float),
                pose_insightface=None if getattr(f, "pose", None) is None else np.asarray(f.pose, float),
            ))
        return sorted(out, key=lambda f: -(f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
