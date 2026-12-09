"""Vector mathematics: products, norms, similarity, angles.

cosine(a, b)  = a.b / (|a| |b|)
angle(a, b)   = arccos(cosine), reported in degrees
distance(a,b) = |a - b|
"""

from __future__ import annotations

import numpy as np

from .arrays import as_array
from .errors import MathInputError

EPS = 1e-12


def _pair(a, b) -> tuple[np.ndarray, np.ndarray]:
    a, b = as_array(a, "a", (None,)), as_array(b, "b", (None,))
    if a.shape != b.shape:
        raise MathInputError(f"a and b must have the same length, got {a.size} and {b.size}")
    return a, b


def norm(a) -> float:
    return float(np.linalg.norm(as_array(a, "a", (None,))))


def normalize(a) -> np.ndarray:
    a = as_array(a, "a", (None,))
    n = np.linalg.norm(a)
    if n < EPS:
        raise MathInputError("cannot normalise a zero vector")
    return a / n


def dot(a, b) -> float:
    a, b = _pair(a, b)
    return float(a @ b)


def cosine_similarity(a, b) -> float:
    a, b = _pair(a, b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < EPS or nb < EPS:
        raise MathInputError("cosine similarity is undefined for a zero vector")
    return float(np.clip(a @ b / (na * nb), -1.0, 1.0))


def angle_deg(a, b) -> float:
    return float(np.degrees(np.arccos(cosine_similarity(a, b))))


def distance(a, b) -> float:
    a, b = _pair(a, b)
    return float(np.linalg.norm(a - b))


def cross(a, b) -> np.ndarray:
    a, b = _pair(a, b)
    if a.size != 3:
        raise MathInputError("cross product needs 3D vectors")
    return np.cross(a, b)


def project_onto(a, b) -> np.ndarray:
    """Component of a along b: (a.b / b.b) b."""
    a, b = _pair(a, b)
    bb = b @ b
    if bb < EPS:
        raise MathInputError("cannot project onto a zero vector")
    return (a @ b) / bb * b
