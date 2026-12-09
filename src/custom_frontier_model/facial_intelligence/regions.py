"""2D facial objects: one mask per component, built from landmarks and segmentation.

Sources, recorded per object so nothing estimated is presented as measured:
- "landmarks": polygon from the 68 detected landmarks (eyes, lids, brows, nose, lips, cheeks, jaw).
- "landmarks+pixels": landmark geometry refined by image measurements (brow thickness, iris).
- "segmentation": SegFormer-B2 clothes labels (hair; face skin used for forehead).
- "estimated": geometric/anthropometric estimate with weak image support (ears, neck when
  the segmenter has no label for it). These carry an evidence score.
"""

from __future__ import annotations

import cv2
import numpy as np

from ..spatial_intelligence.head_frame import (INNER_LIPS, JAW, LEFT_BROW, LEFT_EYE, NOSE_BASE, NOSE_BRIDGE,
                                               OUTER_LIPS, RIGHT_BROW, RIGHT_EYE)

# Polygons over the 68 layout. Lips are split along the inner lip line.
POLYGONS = {
    "right_eye": RIGHT_EYE,
    "left_eye": LEFT_EYE,
    "upper_lip": [48, 49, 50, 51, 52, 53, 54, 64, 63, 62, 61, 60],
    "lower_lip": [54, 55, 56, 57, 58, 59, 48, 60, 67, 66, 65, 64],
    "mouth_opening": INNER_LIPS,
    "nostrils": [31, 32, 33, 34, 35, 30],
    "right_cheek": [1, 2, 3, 4, 48, 31, 40, 41, 36],
    "left_cheek": [15, 14, 13, 12, 54, 35, 47, 46, 45],
    "chin_jaw": list(range(3, 14)) + [54, 55, 56, 57, 58, 59, 48],
}
LANDMARK_SETS = {
    "right_eye": RIGHT_EYE, "left_eye": LEFT_EYE,
    "right_upper_eyelid": [36, 37, 38, 39], "right_lower_eyelid": [39, 40, 41, 36],
    "left_upper_eyelid": [42, 43, 44, 45], "left_lower_eyelid": [45, 46, 47, 42],
    "right_eyebrow": RIGHT_BROW, "left_eyebrow": LEFT_BROW,
    "nose": NOSE_BRIDGE + NOSE_BASE, "nose_bridge": NOSE_BRIDGE, "nose_tip": [30], "nostrils": NOSE_BASE,
    "upper_lip": POLYGONS["upper_lip"], "lower_lip": POLYGONS["lower_lip"], "mouth_opening": INNER_LIPS,
    "mouth": OUTER_LIPS + INNER_LIPS,
    "right_cheek": POLYGONS["right_cheek"], "left_cheek": POLYGONS["left_cheek"],
    "jawline": JAW, "chin_jaw": POLYGONS["chin_jaw"], "chin": [6, 7, 8, 9, 10, 57],
}


def poly_mask(shape, pts) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    if len(pts) >= 3:
        cv2.fillPoly(m, [np.round(np.asarray(pts)[:, :2]).astype(np.int32)], 1)
    return m.astype(bool)


def polyline_mask(shape, pts, thickness: int) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    cv2.polylines(m, [np.round(np.asarray(pts)[:, :2]).astype(np.int32)], False, 1, max(1, int(thickness)))
    return m.astype(bool)


def face_axes_2d(lm68: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Unit image vectors along the eye line (ex) and down the face (ey), and the eye-centre distance (px)."""
    r, l = lm68[RIGHT_EYE, :2].mean(0), lm68[LEFT_EYE, :2].mean(0)
    ex = l - r
    iod = float(np.linalg.norm(ex))
    ex = ex / iod
    ey = np.array([-ex[1], ex[0]])
    if (lm68[OUTER_LIPS, :2].mean(0) - (r + l) / 2) @ ey < 0:
        ey = -ey
    return ex, ey, iod


def _dark_run_width(gray: np.ndarray, p: np.ndarray, normal: np.ndarray, half: float) -> float:
    """Width (px) of the dark band through p along normal: a brow-thickness measurement."""
    ts = np.linspace(-half, half, int(2 * half) + 1)
    xy = p[None] + ts[:, None] * normal[None]
    xs = np.clip(np.round(xy[:, 0]).astype(int), 0, gray.shape[1] - 1)
    ys = np.clip(np.round(xy[:, 1]).astype(int), 0, gray.shape[0] - 1)
    prof = gray[ys, xs].astype(float)
    thr = (prof.min() + np.median(prof)) / 2
    c = int(np.argmin(np.abs(ts)))
    if prof[c] > thr:  # landmark not on the dark band; take the nearest dark sample
        dark = np.flatnonzero(prof <= thr)
        if dark.size == 0:
            return 0.0
        c = int(dark[np.argmin(np.abs(dark - c))])
    lo = c
    while lo > 0 and prof[lo - 1] <= thr:
        lo -= 1
    hi = c
    while hi < len(prof) - 1 and prof[hi + 1] <= thr:
        hi += 1
    return float(ts[hi] - ts[lo] + 1)


def brow_geometry(gray: np.ndarray, lm68: np.ndarray, idx: list[int], ey: np.ndarray, iod: float) -> dict:
    pts = lm68[idx, :2]
    widths = [_dark_run_width(gray, p, ey, 0.12 * iod) for p in pts[1:-1]]
    thickness = float(np.median(widths)) if widths else 0.08 * iod
    thickness = float(np.clip(thickness, 0.03 * iod, 0.2 * iod))
    seg = np.diff(pts, axis=0)
    length = float(np.linalg.norm(seg, axis=1).sum())
    # curvature: quadratic fit in the brow's own frame (chord = x axis)
    chord = pts[-1] - pts[0]
    cx = chord / (np.linalg.norm(chord) + 1e-9)
    cy = np.array([-cx[1], cx[0]])
    u, v = (pts - pts[0]) @ cx, (pts - pts[0]) @ cy
    a = float(np.polyfit(u, v, 2)[0]) if len(u) >= 3 else 0.0
    arch = float(np.max(np.abs(v)))
    return {"thickness_px": thickness, "length_px": length, "arch_height_px": arch,
            "curvature_per_px": 2 * abs(a), "measured_thickness_samples_px": [round(w, 1) for w in widths]}


def brow_mask(shape, lm68, idx, ey, thickness) -> np.ndarray:
    pts = lm68[idx, :2]
    upper = pts - ey * thickness * 0.35
    lower = pts + ey * thickness * 0.65
    return poly_mask(shape, np.vstack([upper, lower[::-1]]))


def nose_polygon(lm68, ex) -> np.ndarray:
    base_w = float(np.linalg.norm(lm68[35, :2] - lm68[31, :2]))
    bridge = lm68[NOSE_BRIDGE, :2]
    widths = np.linspace(0.18, 0.32, len(bridge)) * base_w
    left = bridge - ex * widths[:, None]
    right = bridge + ex * widths[:, None]
    return np.vstack([left, lm68[NOSE_BASE, :2], right[::-1]])


def iris_estimate(gray: np.ndarray, eye_mask: np.ndarray, eye_pts: np.ndarray) -> dict | None:
    """Iris and pupil from the darkest pixels inside the eye opening (estimate; no iris model installed)."""
    ys, xs = np.nonzero(eye_mask)
    if len(xs) < 20:
        return None
    vals = gray[ys, xs].astype(float)
    dark = vals <= np.percentile(vals, 30)
    w = (np.percentile(vals, 30) - vals[dark] + 1.0)
    cx, cy = float((xs[dark] * w).sum() / w.sum()), float((ys[dark] * w).sum() / w.sum())
    eye_w = float(np.linalg.norm(eye_pts[3, :2] - eye_pts[0, :2]))
    r_iris = 0.21 * eye_w          # iris diameter about 0.42 of the eye opening width (anthropometric)
    corner_vec = eye_pts[3, :2] - eye_pts[0, :2]
    gaze = float(((np.array([cx, cy]) - eye_pts[0, :2]) @ corner_vec) / (corner_vec @ corner_vec))
    return {"iris_center_px": [cx, cy], "iris_radius_px": r_iris, "pupil_radius_px": 0.4 * r_iris,
            "horizontal_position": gaze,  # 0 = outer corner side, 1 = inner corner side, about 0.5 centred
            "contrast": float(np.median(vals) - vals[dark].mean())}


def circle_mask(shape, c, r) -> np.ndarray:
    m = np.zeros(shape[:2], np.uint8)
    cv2.circle(m, (int(round(c[0])), int(round(c[1]))), max(1, int(round(r))), 1, -1)
    return m.astype(bool)


def strand_orientation(gray: np.ndarray, mask: np.ndarray) -> dict | None:
    """Hair strand direction from the image structure tensor inside the hair mask."""
    if mask.sum() < 200:
        return None
    g = gray.astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 3)[mask]
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 3)[mask]
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 3)[mask]
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2       # strand direction is across the gradient
    coherence = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (jxx + jyy + 1e-6)
    ang = np.degrees(theta) % 180
    hist, _ = np.histogram(ang, bins=8, range=(0, 180), weights=coherence)
    dom = 0.5 * np.degrees(np.arctan2((coherence * np.sin(2 * theta)).sum(), (coherence * np.cos(2 * theta)).sum())) % 180
    return {"dominant_direction_deg": float(dom), "mean_coherence": float(coherence.mean()),
            "direction_histogram_8bins_0_180": (hist / (hist.sum() + 1e-9)).round(4).tolist()}


def mask_stats(mask: np.ndarray) -> dict:
    # Work inside the object's bounding box: objects are small, frames are 1080x1920.
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    if len(rows) == 0:
        return {"area_px": 0}
    y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    crop = mask[y0:y1, x0:x1]
    ys, xs = np.nonzero(crop)
    cnts, _ = cv2.findContours(crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = max(cnts, key=cv2.contourArea)
    eps = 0.01 * cv2.arcLength(big, True)
    return {"area_px": int(len(xs)), "bbox_px": [int(x0), int(y0), int(x1 - 1), int(y1 - 1)],
            "centroid_px": [float(xs.mean() + x0), float(ys.mean() + y0)],
            "contour_px": (cv2.approxPolyDP(big, eps, True)[:, 0] + [x0, y0]).tolist()}
