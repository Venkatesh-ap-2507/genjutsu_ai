"""Step 1: find faces and landmarks in a frame."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..imaging import check_bgr_image
from ..model_store import ensure_pack
from ..types import Face


class FaceDetector(Protocol):
    def detect(self, image: np.ndarray) -> list[Face]:
        """Return faces in a BGR image, highest score first."""
        ...


class ScrfdDetector:
    """SCRFD detector from an insightface model pack.

    Fills in bbox, the 5 landmarks (left eye, right eye, nose, left mouth,
    right mouth, in image pixels) and the detection score.

    Weights come from model_store.ensure_pack (downloaded on first use).
    The insightface pretrained packs are licensed for non-commercial research
    use only.
    """

    def __init__(
        self,
        models_dir: str | Path = "models",
        min_confidence: float = 0.5,
        det_size: tuple[int, int] = (640, 640),
        model_pack: str = "buffalo_l",
        ctx_id: int = -1,
        _app: Any = None,
    ):
        """ctx_id: -1 runs on CPU (CoreML where onnxruntime picks it), >= 0 selects a GPU.
        _app: an already prepared FaceAnalysis-like object, for tests."""
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("min_confidence must be in [0, 1]")
        self.min_confidence = min_confidence

        if _app is None:
            from insightface.app import FaceAnalysis

            pack_dir = ensure_pack(models_dir, model_pack)
            _app = FaceAnalysis(name=str(pack_dir), allowed_modules=["detection"])
            _app.prepare(ctx_id=ctx_id, det_thresh=min_confidence, det_size=tuple(det_size))
        self._app = _app

    def detect(self, image: np.ndarray) -> list[Face]:
        check_bgr_image(image)
        faces = []
        for f in self._app.get(image):
            score = float(f.det_score)
            if score < self.min_confidence or f.kps is None:
                continue
            faces.append(
                Face(
                    bbox=np.asarray(f.bbox, dtype=np.float64).reshape(4),
                    landmarks=np.asarray(f.kps, dtype=np.float64).reshape(-1, 2),
                    score=score,
                )
            )
        faces.sort(key=lambda face: face.score, reverse=True)
        return faces
