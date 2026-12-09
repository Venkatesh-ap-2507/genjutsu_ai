"""Measurements on 2D facial landmarks.

Five-point order (insightface / SCRFD): left eye, right eye, nose tip,
left mouth corner, right mouth corner ("left" = image left).

- Inter-ocular distance (IOD): distance between the two eye centres.
- Roll from eyes: angle of the eye line against the image x axis.
- Symmetry error: mirror the right-side points across the face's vertical
  axis (the line through the eye midpoint perpendicular to the eye line)
  and measure how far they land from their left-side partners, divided by IOD.
- NME (normalised mean error) against reference landmarks: mean point
  distance divided by IOD of the reference, the standard landmark metric.
"""

from __future__ import annotations

import numpy as np

from .arrays import points
from .errors import MathInputError

PAIRS_5 = [(0, 1), (3, 4)]  # (left, right) pairs: eyes, mouth corners


def landmark_metrics(landmarks, reference=None) -> dict:
    L = points(landmarks, "landmarks", dims=(2,), min_rows=5)
    if len(L) != 5:
        raise MathInputError("landmark_metrics expects the 5-point layout (eyes, nose, mouth corners)")
    le, re = L[0], L[1]
    eye_vec = re - le
    iod = float(np.linalg.norm(eye_vec))
    if iod < 1e-9:
        raise MathInputError("eye landmarks coincide")
    roll = float(np.degrees(np.arctan2(eye_vec[1], eye_vec[0])))

    mid = (le + re) / 2
    ex = eye_vec / iod                    # unit vector along the eye line
    ey = np.array([-ex[1], ex[0]])        # perpendicular, pointing down the face

    def mirror(p):
        d = p - mid
        return mid - (d @ ex) * ex + (d @ ey) * ey

    sym = [float(np.linalg.norm(mirror(L[r]) - L[l]) / iod) for l, r in PAIRS_5]
    nose_offset = float(((L[2] - mid) @ ex) / iod)  # sideways nose shift, a yaw cue

    out = {
        "inter_ocular_distance": iod,
        "roll_from_eyes_deg": roll,
        "eye_midpoint": mid.tolist(),
        "centroid": L.mean(0).tolist(),
        "mouth_width": float(np.linalg.norm(L[4] - L[3])),
        "eye_to_mouth_distance": float(np.linalg.norm((L[3] + L[4]) / 2 - mid)),
        "symmetry_error_over_iod": {"eyes": sym[0], "mouth": sym[1], "mean": float(np.mean(sym))},
        "nose_offset_over_iod": nose_offset,
    }
    if reference is not None:
        ref = points(reference, "reference", dims=(2,))
        if ref.shape != L.shape:
            raise MathInputError("reference must have the same shape as landmarks")
        ref_iod = float(np.linalg.norm(ref[1] - ref[0]))
        if ref_iod < 1e-9:
            raise MathInputError("reference eye landmarks coincide")
        err = np.linalg.norm(L - ref, axis=1)
        out["vs_reference"] = {"nme": float(err.mean() / ref_iod), "per_point_px": err.tolist(), "max_px": float(err.max())}
    return out
