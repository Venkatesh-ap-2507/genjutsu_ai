"""HyperSwap 1b 256 generator (FaceFusion model set 3.3.0), a 256 px alternative to InSwapper 128.

Model file: models/hyperswap_1b_256.onnx, downloaded from huggingface.co/facefusion/models-3.3.0
(CRC32 36312901, as published next to it in hyperswap_1b_256.hash).
Licence: ResearchRAIL / OpenRAIL-AS with use restrictions, for testing, not cleared for products.

Inputs: source = L2-normalised ArcFace (w600k_r50) embedding, shape (1, 512);
        target = 256x256 RGB face crop aligned to the ArcFace-128 template, scaled to [-1, 1].
Outputs: output = swapped crop in [-1, 1]; mask = the model's own face mask in [0, 1].
The mask is used to keep the crop's original hair and background before the usual paste-back.

Pixel boost (as in FaceFusion): a face much larger than 256 px is swapped at k x 256 px. The aligned
k*256 crop is split into k x k interleaved sub-images (every k-th pixel, offset (i, j)); each is a full
256 px view of the face, swapped by the same model, and the outputs are put back in their pixel grid.
The result has real swapped detail at k*256 px, so no face restorer is needed to hide upscaling blur.
pixel_boost="auto" picks k = round(face width / 256), clamped to 1..3.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np

from ..blending import paste_back
from ..imaging import alignment_matrix, check_bgr_image
from ..types import Face

HYPERSWAP_FILE = "hyperswap_1b_256.onnx"
HYPERSWAP_CRC32 = "36312901"


def ensure_hyperswap(models_dir: str | Path = "models", verify: bool = True) -> Path:
    path = Path(models_dir).resolve() / HYPERSWAP_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; download hyperswap_1b_256.onnx from "
                                "huggingface.co/facefusion/models-3.3.0 into models/")
    if verify:
        crc = 0
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                crc = zlib.crc32(chunk, crc)
        if format(crc & 0xFFFFFFFF, "08x") != HYPERSWAP_CRC32:
            raise ValueError(f"{path} checksum mismatch; delete it and download again")
    return path


class HyperSwapper:
    size = 256

    def __init__(self, models_dir: str | Path = "models", blend_method: str = "feather",
                 providers: list[str] | None = None, use_model_mask: bool = True, _session=None,
                 pixel_boost: int | str = 1, max_boost: int = 3):
        if _session is None:
            import onnxruntime as ort

            _session = ort.InferenceSession(str(ensure_hyperswap(models_dir)),
                                            providers=providers or ["CPUExecutionProvider"])
        self.session = _session
        self.blend_method = blend_method
        self.use_model_mask = use_model_mask
        self.pixel_boost = pixel_boost
        self.max_boost = max_boost

    def boost_factor(self, target: Face) -> int:
        if self.pixel_boost == "auto":
            w = float(target.bbox[2] - target.bbox[0])
            return int(np.clip(round(w / self.size), 1, self.max_boost))
        return int(np.clip(int(self.pixel_boost), 1, self.max_boost))

    def _run(self, emb: np.ndarray, crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = (crop[:, :, ::-1].astype(np.float32) / 255.0 - 0.5) / 0.5
        out, mask = self.session.run(["output", "mask"], {
            "source": emb, "target": np.ascontiguousarray(x.transpose(2, 0, 1)[None])})
        face = np.clip((out[0].transpose(1, 2, 0) * 0.5 + 0.5) * 255.0, 0, 255)[:, :, ::-1]
        return face, np.clip(mask[0, 0], 0, 1)

    def swap_crop(self, frame: np.ndarray, target: Face, source_embedding: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (swapped aligned 256 crop, frame -> crop matrix), before paste-back."""
        import cv2

        check_bgr_image(frame)
        emb = np.asarray(source_embedding, dtype=np.float64).reshape(-1)
        norm = np.linalg.norm(emb)
        if emb.shape[0] != 512 or norm < 1e-12:
            raise ValueError("source_embedding must be a non-zero 512-d vector")
        k = self.boost_factor(target)
        size = self.size * k
        matrix = alignment_matrix(target.landmarks, size)
        crop = cv2.warpAffine(frame, matrix, (size, size), flags=cv2.INTER_CUBIC if k > 1 else cv2.INTER_LINEAR,
                              borderValue=0.0)
        e = (emb / norm).reshape(1, -1).astype(np.float32)
        if k == 1:
            face, m = self._run(e, crop)
        else:
            face = np.zeros((size, size, 3), np.float32)
            m = np.zeros((size, size), np.float32)
            for i in range(k):
                for j in range(k):
                    f_, m_ = self._run(e, np.ascontiguousarray(crop[i::k, j::k]))
                    face[i::k, j::k] = f_
                    m[i::k, j::k] = m_
        if self.use_model_mask:
            m = cv2.GaussianBlur(m, (0, 0), 2.0 * k)[..., None]
            face = face * m + crop.astype(np.float32) * (1 - m)
        return np.ascontiguousarray(np.clip(face, 0, 255).astype(np.uint8)), matrix

    def swap(self, frame: np.ndarray, target: Face, source_embedding: np.ndarray) -> np.ndarray:
        face, matrix = self.swap_crop(frame, target, source_embedding)
        return paste_back(frame, face, matrix, method=self.blend_method)
