"""Steps 5 and 6: generate the target face with the reference identity."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..blending import paste_back
from ..imaging import alignment_matrix, check_bgr_image
from ..types import Face

INSWAPPER_FILE = "inswapper_128.onnx"
INSWAPPER_SHA256 = "e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af"


class FaceSwapper(Protocol):
    def swap(self, frame: np.ndarray, target: Face, source_embedding: np.ndarray) -> np.ndarray:
        """Return the frame with target's face replaced by the source identity,
        keeping target's pose and expression."""
        ...


def ensure_inswapper(models_dir: str | Path = "models", verify: bool = True) -> Path:
    """Return the InSwapper weights path, downloading from insightface's
    official GitHub release if missing (about 530 MB, non-commercial licence)."""
    models_dir = Path(models_dir).resolve()
    path = models_dir / INSWAPPER_FILE
    if not path.is_file():
        from insightface.utils.storage import download_onnx

        models_dir.mkdir(parents=True, exist_ok=True)
        root = models_dir.parent if models_dir.name == "models" else models_dir
        path = Path(download_onnx("models", INSWAPPER_FILE, root=str(root))).resolve()
    if verify:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != INSWAPPER_SHA256:
            raise ValueError(f"{path} checksum mismatch; delete it and download again")
    return path


class InSwapper:
    """InSwapper 128 generator (insightface).

    The target face is aligned with the project's alignment code, the model
    renders it with the source identity, and the result is pasted back with a
    feathered mask. Swap for SimSwap or a diffusion model later by writing
    another class with the same swap() method.
    """

    def __init__(
        self,
        models_dir: str | Path = "models",
        blend_method: str = "feather",
        _model: Any = None,
    ):
        """_model: an object with input_size, emap, session, input_names and
        output_names (insightface INSwapper), for tests."""
        if _model is None:
            from insightface.model_zoo import get_model

            _model = get_model(str(ensure_inswapper(models_dir)))
            if _model is None or not hasattr(_model, "emap"):
                raise ValueError("file did not load as an InSwapper model")
        self._model = _model
        self.size = int(_model.input_size[0])
        self.blend_method = blend_method

    def swap_crop(self, frame: np.ndarray, target: Face, source_embedding: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (swapped aligned face crop, frame -> crop matrix), before paste-back."""
        import cv2

        check_bgr_image(frame)
        emb = np.asarray(source_embedding, dtype=np.float64).reshape(-1)
        norm = np.linalg.norm(emb)
        if emb.shape[0] != self._model.emap.shape[0] or norm < 1e-12:
            raise ValueError(f"source_embedding must be a non-zero {self._model.emap.shape[0]}-d vector")

        matrix = alignment_matrix(target.landmarks, self.size)
        crop = cv2.warpAffine(frame, matrix, (self.size, self.size), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 255.0, (self.size, self.size), (0, 0, 0), swapRB=True)

        latent = (emb / norm).reshape(1, -1) @ self._model.emap
        latent = (latent / np.linalg.norm(latent)).astype(np.float32)

        m = self._model
        pred = m.session.run(m.output_names, {m.input_names[0]: blob, m.input_names[1]: latent})[0]
        rgb = pred.transpose(0, 2, 3, 1)[0]
        face = np.clip(255 * rgb, 0, 255).astype(np.uint8)[:, :, ::-1]
        return np.ascontiguousarray(face), matrix

    def swap(self, frame: np.ndarray, target: Face, source_embedding: np.ndarray) -> np.ndarray:
        face, matrix = self.swap_crop(frame, target, source_embedding)
        return paste_back(frame, face, matrix, method=self.blend_method)
