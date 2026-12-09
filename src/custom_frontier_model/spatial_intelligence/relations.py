"""Spatial relationships between facial objects, computed by the mathematical engine.

All values are in the head frame (mm), so they do not change with head rotation.
Each relation reports its value, the formula used, and a broad plausibility range.
The ranges are sanity bounds for catching broken reconstructions, not population
norms, and are labelled that way.
"""

from __future__ import annotations

import numpy as np

from ..mathematical_engine import call_tool, vectors
from .head_frame import (LEFT_EYE, MENTON, NASION, NOSE_TIP, RIGHT_EYE, SUBNASALE)


def _plane(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = points.mean(0)
    n = np.linalg.svd(points - c)[2][-1]
    if n[2] > 0:          # normal towards the camera (-z)
        n = -n
    return c, n


def _status(value, lo, hi):
    if value is None:
        return "not_available"
    return "ok" if lo <= value <= hi else "out_of_range"


def _rel(name, value, unit, formula, rng, **extra):
    v = None if value is None else round(float(value), 2)
    return {"relation": name, "value": v, "unit": unit, "formula": formula,
            "sanity_range": list(rng), "status": _status(v, *rng), **extra}


def compute_relations(head_lm: np.ndarray, objects: dict) -> list[dict]:
    """head_lm: 68 x 3 landmarks in the head frame (mm). objects: name -> object dict from the mapper."""
    H = head_lm
    rel = []
    eye_r, eye_l = H[RIGHT_EYE].mean(0), H[LEFT_EYE].mean(0)
    c, n = _plane(H[[36, 45, 48, 54]])

    # 1. nose depth relative to the facial plane and the cheeks
    protrusion = float((H[NOSE_TIP] - c) @ n)
    rel.append(_rel("nose_tip_protrusion_from_facial_plane", protrusion, "mm",
                    "signed distance of landmark 30 from the plane through eye corners 36,45 and mouth corners 48,54",
                    (8, 45)))
    for side in ("right", "left"):
        ck = objects.get(f"{side}_cheek", {}).get("geometry_3d", {}).get("centroid_head_mm")
        if ck is not None:
            rel.append(_rel(f"nose_tip_in_front_of_{side}_cheek", float(ck[2] - H[NOSE_TIP][2]), "mm",
                            "cheek centroid z minus nose-tip z (head frame, z away from camera)", (5, 60)))

    # 2. eyes relative to the nose bridge
    d_r = vectors.distance(eye_r, H[NASION])
    d_l = vectors.distance(eye_l, H[NASION])
    rel.append(_rel("right_eye_to_nasion", d_r, "mm", "|right eye centre - landmark 27|", (20, 50)))
    rel.append(_rel("left_eye_to_nasion", d_l, "mm", "|left eye centre - landmark 27|", (20, 50)))
    rel.append(_rel("eye_to_nasion_symmetry_ratio", d_l / d_r, "ratio", "left / right eye-to-nasion distance", (0.8, 1.25)))
    rel.append(_rel("intercanthal_width", vectors.distance(H[39], H[42]), "mm", "|39 - 42| (inner eye corners)", (22, 45)))
    rel.append(_rel("eyes_behind_nasion", float((eye_r[2] + eye_l[2]) / 2 - H[NASION][2]), "mm",
                    "mean eye-centre z minus nasion z", (-2, 25)))

    # 3. mouth relative to nose and chin
    stomion = (H[62] + H[66]) / 2
    up = vectors.distance(H[SUBNASALE], stomion)
    low = vectors.distance(stomion, H[MENTON])
    rel.append(_rel("subnasale_to_stomion", up, "mm", "|33 - midpoint(62,66)|", (10, 35)))
    rel.append(_rel("stomion_to_menton", low, "mm", "|midpoint(62,66) - 8|", (25, 70)))
    rel.append(_rel("upper_to_lower_face_ratio", up / low, "ratio", "subnasale-stomion / stomion-menton", (0.25, 0.9)))
    rel.append(_rel("mouth_midline_offset", float(stomion[0] - H[NOSE_TIP][0]), "mm",
                    "stomion x minus nose-tip x (0 = mouth centred under the nose)", (-8, 8)))
    rel.append(_rel("mouth_opening", vectors.distance(H[62], H[66]), "mm", "|62 - 66| (inner lips)", (0, 60)))

    # 4. cheek volume and curvature (curvature from the quadric fit on each cheek's mesh)
    for side in ("right", "left"):
        g = objects.get(f"{side}_cheek", {}).get("geometry_3d", {})
        cv = g.get("curvature")
        vol = objects.get(f"{side}_cheek", {}).get("volume_above_facial_plane_mm3")
        rel.append(_rel(f"{side}_cheek_mean_curvature", None if cv is None else abs(cv["mean_curvature_per_mm"]) * 1000,
                        "1/m", "|mean curvature| of a quadric fitted to the cheek surface, x1000", (0, 200)))
        rel.append(_rel(f"{side}_cheek_volume_in_front_of_facial_plane", vol, "mm3",
                        "sum over cheek mesh triangles of (area projected on the facial plane) x (mean height in front of it)", (0, 60000)))

    # 5. hair relative to forehead
    hl = objects.get("hairline", {}).get("height_above_brows_mm")
    rel.append(_rel("hairline_height_above_brows", hl, "mm",
                    "mean head-frame y distance from the brow line to the forehead's top boundary", (20, 110)))
    hair = objects.get("hair", {}).get("layers")
    rel.append(_rel("hair_shell_thickness", None if not hair else hair["thickness_mm"], "mm",
                    "median hair-silhouette excess beyond the skull model at the top of the head", (2, 80),
                    source=None if not hair else hair["thickness_source"]))

    # 6. ears relative to head and jaw (ears are estimated; relation checks the jaw landmarks agree)
    for side, jaw_idx in (("right", 0), ("left", 16)):
        ear = objects.get(f"{side}_ear", {}).get("geometry_3d", {}).get("center_head_mm")
        if ear is not None:
            rel.append(_rel(f"{side}_ear_to_jaw_top", vectors.distance(np.array(ear), H[jaw_idx]), "mm",
                            f"|estimated ear centre - landmark {jaw_idx}|", (0, 60), basis="estimated ear"))

    # pose-invariance check of the whole layout via the engine: fit the head-frame landmarks to themselves mirrored
    mirror = H.copy()
    mirror[:, 0] *= -1
    pairs = list(range(16, -1, -1)) + list(range(26, 16, -1)) + [27, 28, 29, 30] + [35, 34, 33, 32, 31] + \
        [45, 44, 43, 42, 47, 46] + [39, 38, 37, 36, 41, 40] + [54, 53, 52, 51, 50, 49, 48, 59, 58, 57, 56, 55] + \
        [64, 63, 62, 61, 60, 67, 66, 65]
    fit = call_tool("fit_similarity_transform", {"src": mirror[pairs].tolist(), "dst": H.tolist()})
    if "error" not in fit:
        rel.append(_rel("bilateral_asymmetry_rmse", fit["residuals"]["rmse"], "mm",
                        "RMSE after aligning the mirrored landmark set to the original (Umeyama, maths engine)", (0, 8)))
    return rel
