"""Detail (sharpness) matching: make a swapped face exactly as sharp as the footage around it.

A swapped face is generated at 128 or 256 px and enlarged to the on-screen face size (often 600 px), so it
carries far less fine detail than the real frame. Generic sharpening guesses how much to add; this measures it.

Maths, per frame and per face, on CIE L* only:
1. Band-pass pyramid. B_k = G(s_{k-1}) * L - G(s_k) * L with Gaussian scales s = 0, 1, 2, 4 px (scaled with face
   size): band 1 = finest (pores, stubble, grain), band 3 = small features (lash lines, lip edges).
2. Energy. E_k = standard deviation of B_k over the upper face (eyes, nose, cheeks: no beard, no mouth), measured
   both in the ORIGINAL frame (the camera's real sharpness for this face, focus and motion blur included) and in
   the swapped result.
3. Gain. g_k = clip(E_k(original) / E_k(swapped), 1, max_gain): a band is only boosted, never softened, and only
   up to what the real footage shows.
4. Apply. L += mask * sum_k (g_k - 1) * B_k(swapped), inside a feathered face ellipse.
5. Grain. If the finest band is still short after the gain cap, the missing energy is added as Gaussian grain
   (std = sqrt(E_orig^2 - E_now^2)), so the face has the same sensor noise as the rest of the frame.
"""

from __future__ import annotations

import cv2
import numpy as np


def _bands(L: np.ndarray, scales: list[float]) -> list[np.ndarray]:
    blurred = [L] + [cv2.GaussianBlur(L, (0, 0), s) for s in scales[1:]]
    return [blurred[i] - blurred[i + 1] for i in range(len(blurred) - 1)]


def face_regions(shape: tuple[int, int], kps5: np.ndarray, bbox: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(measure mask: upper face from the 5 keypoints, apply mask: feathered face ellipse), both float32 0..1."""
    h, w = shape
    kps = np.asarray(kps5, float)
    eye_l, eye_r, nose = kps[0], kps[1], kps[2]
    d = float(np.linalg.norm(eye_r - eye_l))
    measure = np.zeros((h, w), np.uint8)
    x0 = int(min(eye_l[0], eye_r[0]) - 0.35 * d)
    x1 = int(max(eye_l[0], eye_r[0]) + 0.35 * d)
    y0 = int(min(eye_l[1], eye_r[1]) - 0.45 * d)
    y1 = int(nose[1] + 0.15 * d)
    measure[max(y0, 0):max(y1, 0), max(x0, 0):max(x1, 0)] = 1
    bx0, by0, bx1, by1 = np.asarray(bbox, float)
    apply = np.zeros((h, w), np.uint8)
    cv2.ellipse(apply, (int((bx0 + bx1) / 2), int((by0 + by1) / 2)),
                (max(1, int(0.46 * (bx1 - bx0))), max(1, int(0.5 * (by1 - by0)))), 0, 0, 360, 1, -1)
    apply = cv2.GaussianBlur(apply.astype(np.float32), (0, 0), max(1.0, 0.06 * (bx1 - bx0)))
    return measure.astype(bool), apply


def upper_face_crop(image: np.ndarray, kps5: np.ndarray, bbox: np.ndarray) -> tuple[np.ndarray, float]:
    """The same upper-face box face_regions measures, cut from an image (e.g. the reference photo)."""
    measure, _ = face_regions(image.shape[:2], kps5, bbox)
    ys, xs = np.nonzero(measure)
    return image[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy(), float(bbox[2] - bbox[0])


def match_detail(original: np.ndarray, swapped: np.ndarray, measure: np.ndarray, apply: np.ndarray,
                 face_width: float, max_gain: float = 3.0, grain: bool = True,
                 rng: np.random.Generator | None = None,
                 reference: tuple[np.ndarray, float] | None = None,
                 target_scale: float = 1.0) -> tuple[np.ndarray, dict]:
    """Return (swapped with its detail bands raised to the original's measured energy, report).

    reference: (upper-face crop of the reference photo, its face width). If given, each band's target is
    max(original footage, photo rescaled to this face's size): the face is made at least as sharp as the
    footage, and as sharp as the photo where the photo is sharper.
    """
    if measure.sum() < 200:
        return swapped, {"skipped": "face too small"}
    # Work on the face's bounding box only.
    ys, xs = np.nonzero(apply > 0.01)
    if len(ys) == 0:
        return swapped, {"skipped": "empty mask"}
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    o = cv2.cvtColor(original[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    s = cv2.cvtColor(swapped[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    meas, m = measure[y0:y1, x0:x1], apply[y0:y1, x0:x1]
    unit = max(0.5, face_width / 600.0)                      # band scales follow face size (1 px at 600 px)
    scales = [0.0, 1.0 * unit, 2.0 * unit, 4.0 * unit]
    bo, bs = _bands(o[..., 0], scales), _bands(s[..., 0], scales)
    ref_e = None
    if reference is not None:
        crop, ref_w = reference
        k = face_width / max(ref_w, 1.0)
        rc = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
        rL = cv2.cvtColor(rc, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
        ref_e = [float(b.std()) for b in _bands(rL, scales)]
    L = s[..., 0].copy()
    gains, energies = [], []
    for i, (b_o, b_s) in enumerate(zip(bo, bs)):
        e_o, e_s = float(b_o[meas].std()), float(b_s[meas].std())
        if ref_e is not None:
            e_o = max(e_o, ref_e[i])
        e_o *= target_scale
        g = float(np.clip(e_o / max(e_s, 1e-3), 1.0, max_gain))
        L += m * (g - 1.0) * b_s
        gains.append(round(g, 3))
        energies.append((round(e_o, 3), round(e_s, 3)))
    grain_std = 0.0
    if grain:
        e_o, e_s = energies[0]
        e_now = e_s * gains[0]
        grain_std = float(np.sqrt(max(0.0, e_o ** 2 - e_now ** 2)))
        if grain_std > 0.05:
            rng = rng or np.random.default_rng()
            noise = cv2.GaussianBlur(rng.normal(0, 1, L.shape).astype(np.float32), (0, 0), 0.5 * unit)
            noise *= grain_std / max(float(noise.std()), 1e-6)
            L += m * noise
    s[..., 0] = L
    out = swapped.copy()
    new = cv2.cvtColor(np.clip(s, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    out[y0:y1, x0:x1] = np.where((m > 0.01)[..., None], new, swapped[y0:y1, x0:x1])  # rest stays bit-identical
    return out, {"band_gains": gains, "band_energy_original_vs_swapped": energies,
                 "grain_std": round(grain_std, 3)}
