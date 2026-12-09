"""Head pose (yaw, pitch, roll) from 2D landmarks via Perspective-n-Point.

Given 3D model points of a face and their 2D image positions, PnP finds the
rotation R and translation t with  pixel = project(K, R @ X + t).
Solved with OpenCV SQPnP (globally optimal for >= 3 points), then reported
with the reprojection error so the caller can judge the fit.

GENERIC_FACE_5 is an approximate average face in millimetres (nose tip at
the origin, x right in the image, y down, z away from the camera). It is a
rough generic model, not measured from a dataset: angles are approximate
(typically a few degrees). Pass your own model points for better accuracy.
"""

from __future__ import annotations

import numpy as np

from .arrays import points
from .errors import MathInputError
from .projection import reprojection_error
from .rotations import axis_angle_to_matrix, matrix_to_euler

GENERIC_FACE_5 = np.array([
    [-32.0, -35.0, 30.0],   # left eye centre (image left)
    [32.0, -35.0, 30.0],    # right eye centre
    [0.0, 0.0, 0.0],        # nose tip
    [-25.0, 30.0, 25.0],    # left mouth corner
    [25.0, 30.0, 25.0],     # right mouth corner
])


def estimate_head_pose(landmarks_2d, K: np.ndarray, model_points_3d=None) -> dict:
    import cv2

    img = points(landmarks_2d, "landmarks_2d", dims=(2,), min_rows=4)
    model = GENERIC_FACE_5 if model_points_3d is None else points(model_points_3d, "model_points_3d", dims=(3,), min_rows=4)
    if len(model) != len(img):
        raise MathInputError(f"need one 3D model point per landmark: {len(model)} model points, {len(img)} landmarks")
    ok, rvec, tvec = cv2.solvePnP(model.astype(np.float64), img.astype(np.float64), K, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        raise MathInputError("PnP did not converge for these landmarks")
    R = axis_angle_to_matrix(rvec.ravel())
    t = tvec.ravel()
    if t[2] <= 0:
        raise MathInputError("pose solution puts the face behind the camera; check landmark order")
    return {
        **matrix_to_euler(R),
        "rotation_matrix": R.tolist(),
        "translation": t.tolist(),
        "distance_from_camera": float(np.linalg.norm(t)),
        "reprojection": reprojection_error(model, img, K, R, t),
        "model": "generic_face_5 (approximate)" if model_points_3d is None else "caller-supplied",
    }
