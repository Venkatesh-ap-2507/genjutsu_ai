"""Steps 2 and 3: turn a face into an identity vector."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..imaging import aligned_crop, check_bgr_image
from ..model_store import ensure_pack
from ..types import Face


class FaceEmbedder(Protocol):
    def embed(self, image: np.ndarray, face: Face) -> np.ndarray:
        """Return an L2-normalised identity embedding for the face."""
        ...


class ArcFaceEmbedder:
    """ArcFace identity embeddings (w600k_r50 from the insightface pack).

    The face is aligned to the ArcFace template with the project's own
    alignment code, then the model returns a 512-d vector. Vectors are
    L2-normalised, so cosine similarity is a dot product. Same person usually
    scores well above 0.4, different people near 0.
    """

    def __init__(
        self,
        models_dir: str | Path = "models",
        model_pack: str = "buffalo_l",
        model_file: str = "w600k_r50.onnx",
        ctx_id: int = -1,
        _model: Any = None,
    ):
        """_model: an object with input_size and get_feat(crop), for tests."""
        if _model is None:
            from insightface.model_zoo import get_model

            path = ensure_pack(models_dir, model_pack) / model_file
            if not path.is_file():
                raise FileNotFoundError(f"recognition model not found: {path}")
            _model = get_model(str(path))
            if _model is None or getattr(_model, "taskname", None) != "recognition":
                raise ValueError(f"{path.name} is not a recognition model")
            _model.prepare(ctx_id=ctx_id)
        self._model = _model
        self.crop_size = int(_model.input_size[0])

    def embed(self, image: np.ndarray, face: Face) -> np.ndarray:
        """Embed one face and store the vector on face.embedding."""
        check_bgr_image(image)
        face.embedding = self.embed_aligned(aligned_crop(image, face.landmarks, self.crop_size))
        return face.embedding

    def embed_aligned(self, crop: np.ndarray) -> np.ndarray:
        """Embed a face crop already aligned to the ArcFace template."""
        import cv2

        check_bgr_image(crop)
        if crop.shape[:2] != (self.crop_size, self.crop_size):
            crop = cv2.resize(crop, (self.crop_size, self.crop_size), interpolation=cv2.INTER_AREA)
        vec = np.asarray(self._model.get_feat(crop), dtype=np.float64).reshape(-1)
        norm = np.linalg.norm(vec)
        if not np.isfinite(norm) or norm < 1e-12:
            raise ValueError("model returned an empty embedding")
        return vec / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Identity similarity between two embeddings, in [-1, 1]."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def reference_embedding(image: np.ndarray, detector: Any, embedder: FaceEmbedder) -> np.ndarray:
    """Step 3: embed the reference photo. Uses its largest face.

    Tightly cropped headshots, where the face fills the frame, are often
    missed by the detector, so if nothing is found the image is retried with a
    black border around it.

    Raises ValueError if still no face is found, so a bad reference fails early
    instead of producing a swapped video with the wrong identity.
    """
    import cv2

    faces = detector.detect(image)
    if not faces:
        pad = max(image.shape[:2]) // 2
        image = cv2.copyMakeBorder(image, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        faces = detector.detect(image)
    if not faces:
        raise ValueError("no face found in the reference image")
    largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    return embedder.embed(image, largest)
