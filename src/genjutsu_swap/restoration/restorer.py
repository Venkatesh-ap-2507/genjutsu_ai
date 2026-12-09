"""Step 7: sharpen swapped faces with GFPGAN v1.4 (ONNX, 512 x 512).

InSwapper renders faces at 128 px, so they look soft when the face is large
in the frame. GFPGAN redraws the face at 512 px. `weight` mixes the restored
face with the unrestored one: 1 = fully restored, 0 = unchanged.

The ONNX file is made once by tools/export_gfpgan_onnx.py from the official
weights. Licence: Apache 2.0 code, StyleGAN2 parts under the NVIDIA Source
Code License (research or evaluation use only).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..alignment import estimate_similarity
from ..blending import paste_back
from ..imaging import check_bgr_image

# Standard 5-point FFHQ template for a 512 x 512 crop (as used by GFPGAN / facexlib).
FFHQ_TEMPLATE_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float64,
)


class GfpganRestorer:
    def __init__(
        self,
        models_dir: str | Path = "models",
        model_file: str = "gfpgan_1.4.onnx",
        weight: float = 0.8,
        providers: list[str] | None = None,
        _session: Any = None,
    ):
        """_session: an object with run(None, {"input": x}) -> [y], for tests."""
        if not 0.0 <= weight <= 1.0:
            raise ValueError("weight must be in [0, 1]")
        self.weight = weight
        self.size = 512
        if _session is None:
            import onnxruntime as ort

            path = Path(models_dir) / model_file
            if not path.is_file():
                raise FileNotFoundError(
                    f"{path} not found. Create it once with: ../.venv/bin/python tools/export_gfpgan_onnx.py"
                )
            _session = ort.InferenceSession(str(path), providers=providers or ["CPUExecutionProvider"])
        self._session = _session

    def restore_crop(self, crop: np.ndarray) -> np.ndarray:
        """Restore an FFHQ-aligned 512 x 512 BGR face crop."""
        check_bgr_image(crop)
        if crop.shape[:2] != (self.size, self.size):
            raise ValueError(f"crop must be {self.size}x{self.size}")
        x = crop[:, :, ::-1].astype(np.float32) / 255.0          # BGR -> RGB, 0..1
        x = ((x - 0.5) / 0.5).transpose(2, 0, 1)[None]           # -1..1, NCHW
        y = self._session.run(None, {"input": np.ascontiguousarray(x)})[0][0]
        y = (np.clip(y, -1, 1).transpose(1, 2, 0) + 1) / 2 * 255.0
        restored = y[:, :, ::-1]                                  # RGB -> BGR
        mixed = self.weight * restored + (1 - self.weight) * crop.astype(np.float32)
        return np.clip(mixed + 0.5, 0, 255).astype(np.uint8)

    def restore(self, frame: np.ndarray, landmarks: np.ndarray, blend_method: str = "feather") -> np.ndarray:
        """Restore the face at these 5 landmarks and paste it back into the frame."""
        import cv2

        check_bgr_image(frame)
        if self.weight == 0.0:
            return frame
        matrix = estimate_similarity(np.asarray(landmarks, dtype=np.float64), FFHQ_TEMPLATE_512).matrix
        crop = cv2.warpAffine(frame, matrix, (self.size, self.size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return paste_back(frame, self.restore_crop(crop), matrix, method=blend_method)
