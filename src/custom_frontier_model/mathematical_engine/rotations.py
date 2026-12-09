"""Rotation representations and conversions (3D).

Conventions (documented once, used everywhere):
- Camera frame as in OpenCV: x right, y down, z forward (into the scene).
- Head-pose angles, degrees: pitch about x (nod), yaw about y (turn),
  roll about z (tilt). R = Rz(roll) @ Ry(yaw) @ Rx(pitch).
- Quaternions are [w, x, y, z], unit length.
- Axis-angle is a 3-vector whose direction is the axis and length the angle
  in radians (OpenCV Rodrigues).
"""

from __future__ import annotations

import numpy as np

from .arrays import as_array
from .errors import MathInputError


def rx(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def ry(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rz(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def check_rotation(R, name: str = "rotation", tol: float = 1e-6) -> np.ndarray:
    R = as_array(R, name, (3, 3))
    orth = float(np.abs(R @ R.T - np.eye(3)).max())
    det = float(np.linalg.det(R))
    if orth > tol or abs(det - 1) > tol:
        raise MathInputError(f"{name} is not a rotation (orthogonality error {orth:.2e}, det {det:.6f})")
    return R


def rotation_checks(R: np.ndarray) -> dict:
    return {"orthogonality_error": float(np.abs(R @ R.T - np.eye(3)).max()), "determinant": float(np.linalg.det(R))}


def euler_to_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    y, p, r = np.radians([yaw_deg, pitch_deg, roll_deg])
    return rz(r) @ ry(y) @ rx(p)


def matrix_to_euler(R) -> dict:
    """Inverse of euler_to_matrix. Near yaw = +-90 deg (gimbal lock) roll is
    set to 0 and the combined rotation is put in pitch."""
    R = check_rotation(R)
    sy = -R[2, 0]
    yaw = np.arcsin(np.clip(sy, -1.0, 1.0))
    gimbal = abs(np.cos(yaw)) < 1e-6
    if not gimbal:
        pitch = np.arctan2(R[2, 1], R[2, 2])
        roll = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = 0.0
        pitch = np.arctan2(-R[1, 2], R[1, 1])
    return {"yaw_deg": float(np.degrees(yaw)), "pitch_deg": float(np.degrees(pitch)),
            "roll_deg": float(np.degrees(roll)), "gimbal_lock": bool(gimbal)}


def axis_angle_to_matrix(v) -> np.ndarray:
    """Rodrigues: R = I + sin(t) K + (1 - cos(t)) K^2, K the skew matrix of the unit axis."""
    v = as_array(v, "axis_angle", (3,))
    t = np.linalg.norm(v)
    if t < 1e-12:
        return np.eye(3)
    k = v / t
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


def matrix_to_quaternion(R) -> np.ndarray:
    """Shepperd's method (numerically stable). Returns [w, x, y, z] with w >= 0."""
    R = check_rotation(R)
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def quaternion_to_matrix(q) -> np.ndarray:
    q = as_array(q, "quaternion", (4,))
    n = np.linalg.norm(q)
    if n < 1e-12:
        raise MathInputError("quaternion must be non-zero")
    w, x, y, z = q / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def matrix_to_axis_angle(R) -> np.ndarray:
    q = matrix_to_quaternion(R)
    s = np.linalg.norm(q[1:])
    if s < 1e-12:
        return np.zeros(3)
    angle = 2 * np.arctan2(s, q[0])
    return q[1:] / s * angle


def all_representations(R: np.ndarray) -> dict:
    return {
        "matrix": R.tolist(),
        "euler": matrix_to_euler(R),
        "quaternion_wxyz": matrix_to_quaternion(R).tolist(),
        "axis_angle_rad": matrix_to_axis_angle(R).tolist(),
        "angle_deg": float(np.degrees(np.linalg.norm(matrix_to_axis_angle(R)))),
        "checks": rotation_checks(R),
    }
