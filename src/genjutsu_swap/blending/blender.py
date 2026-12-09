"""Step 7: blend the swapped face into the frame (lighting, skin, edges)."""

from __future__ import annotations

import numpy as np


def paste_back(frame: np.ndarray, face_crop: np.ndarray, matrix: np.ndarray, method: str = "feather") -> np.ndarray:
    """Warp an aligned face crop back into the frame and blend it in.

    matrix: the 2x3 frame -> crop alignment matrix used to make the crop.

    feather: soft mask over the crop area, eroded and blurred so edges fade
    out (same approach as insightface's InSwapper paste-back).
    poisson: not implemented yet (cv2.seamlessClone, for lighting match).
    """
    import cv2

    if method == "poisson":
        raise NotImplementedError("Poisson blending is not implemented yet")
    if method != "feather":
        raise ValueError(f"unknown blend method: {method}")

    h, w = frame.shape[:2]
    inverse = cv2.invertAffineTransform(matrix)
    # Lanczos: the crop is usually enlarged 2-5x here; bilinear would blur it further.
    warped = cv2.warpAffine(face_crop, inverse, (w, h), flags=cv2.INTER_LANCZOS4, borderValue=0.0)

    crop_mask = np.full(face_crop.shape[:2], 255, dtype=np.float32)
    mask = cv2.warpAffine(crop_mask, inverse, (w, h), borderValue=0.0)
    mask[mask > 20] = 255

    ys, xs = np.nonzero(mask == 255)
    if len(ys) == 0:
        return frame.copy()  # face lies outside the frame
    mask_size = int(np.sqrt((ys.max() - ys.min()) * (xs.max() - xs.min())))
    k = max(mask_size // 10, 10)
    mask = cv2.erode(mask, np.ones((k, k), np.uint8), iterations=1)
    k = max(mask_size // 20, 5)
    mask = cv2.GaussianBlur(mask, (2 * k + 1, 2 * k + 1), 0)

    alpha = (mask / 255.0)[:, :, None]
    out = alpha * warped.astype(np.float32) + (1 - alpha) * frame.astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def blend(frame: np.ndarray, swapped: np.ndarray, mask: np.ndarray, method: str = "poisson") -> np.ndarray:
    """Merge a swapped region into frame using a given mask.

    TODO: poisson via cv2.seamlessClone, then optional GFPGAN/CodeFormer
    restoration.
    """
    raise NotImplementedError("Wire up blending here")
