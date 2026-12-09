"""Triangle-mesh geometry and validity checks.

Face normal  n = (v1 - v0) x (v2 - v0), area = |n| / 2.
Vertex normal = area-weighted sum of adjacent face normals, normalised.
Signed volume (closed mesh) = sum over faces of v0 . (v1 x v2) / 6 (divergence theorem);
positive when faces are wound counter-clockwise seen from outside.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .arrays import as_array, points
from .errors import MathInputError


def _mesh(vertices, faces) -> tuple[np.ndarray, np.ndarray]:
    V = points(vertices, "vertices", dims=(3,), min_rows=3)
    F = as_array(faces, "faces", (None, 3))
    if not np.all(F == np.round(F)):
        raise MathInputError("faces must be integer vertex indices")
    F = F.astype(np.int64)
    if len(F) == 0:
        raise MathInputError("mesh has no faces")
    if F.min() < 0 or F.max() >= len(V):
        raise MathInputError(f"face index out of range 0..{len(V) - 1}")
    return V, F


def face_normals_and_areas(vertices, faces) -> tuple[np.ndarray, np.ndarray]:
    V, F = _mesh(vertices, faces)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = np.linalg.norm(n, axis=1) / 2
    unit = np.divide(n, 2 * area[:, None], out=np.zeros_like(n), where=area[:, None] > 1e-15)
    return unit, area


def vertex_normals(vertices, faces) -> np.ndarray:
    V, F = _mesh(vertices, faces)
    raw = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])  # length = 2 * area: area weighting
    acc = np.zeros_like(V)
    for k in range(3):
        np.add.at(acc, F[:, k], raw)
    n = np.linalg.norm(acc, axis=1, keepdims=True)
    return np.divide(acc, n, out=np.zeros_like(acc), where=n > 1e-15)


def barycentric(point, triangle) -> dict:
    """Coordinates (w0, w1, w2) with point = w0 a + w1 b + w2 c (projected onto the triangle's plane in 3D)."""
    T = points(triangle, "triangle", dims=(2, 3), min_rows=3)
    if len(T) != 3:
        raise MathInputError("triangle must have exactly 3 vertices")
    p = as_array(point, "point", (T.shape[1],))
    a, b, c = T
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11, d20, d21 = v0 @ v0, v0 @ v1, v1 @ v1, v2 @ v0, v2 @ v1
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-15:
        raise MathInputError("triangle is degenerate (zero area)")
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    w = np.array([1 - w1 - w2, w1, w2])
    closest = w @ T
    return {"weights": w.tolist(), "inside": bool(np.all(w >= -1e-12)),
            "distance_to_plane": float(np.linalg.norm(p - closest))}


def analyze(vertices, faces) -> dict:
    V, F = _mesh(vertices, faces)
    normals, area = face_normals_and_areas(V, F)
    edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    undirected = Counter(map(tuple, np.sort(edges, axis=1)))
    directed = Counter(map(tuple, edges))
    boundary = sum(1 for c in undirected.values() if c == 1)
    non_manifold = sum(1 for c in undirected.values() if c > 2)
    # In a consistently oriented mesh each interior edge is used once in each direction.
    orientation_conflicts = sum(1 for e, c in directed.items() if c > 1)
    lengths = np.linalg.norm(V[edges[:, 0]] - V[edges[:, 1]], axis=1)
    degenerate = int((area < 1e-12).sum())
    used = np.unique(F)
    closed = boundary == 0 and non_manifold == 0
    volume = float(np.einsum("ij,ij->i", V[F[:, 0]], np.cross(V[F[:, 1]], V[F[:, 2]])).sum() / 6) if closed else None
    euler_characteristic = len(used) - len(undirected) + len(F)
    lo, hi = V.min(0), V.max(0)
    return {
        "vertices": len(V), "faces": len(F), "edges": len(undirected),
        "surface_area": float(area.sum()),
        "face_area": {"min": float(area.min()), "mean": float(area.mean()), "max": float(area.max())},
        "edge_length": {"min": float(lengths.min()), "mean": float(lengths.mean()), "max": float(lengths.max())},
        "bounding_box": {"min": lo.tolist(), "max": hi.tolist(), "size": (hi - lo).tolist()},
        "centroid": V[used].mean(0).tolist(),
        "closed": closed,
        "signed_volume": volume,
        "euler_characteristic": euler_characteristic,
        "validity": {
            "degenerate_faces": degenerate,
            "boundary_edges": boundary,
            "non_manifold_edges": non_manifold,
            "orientation_conflicts": orientation_conflicts,
            "unused_vertices": int(len(V) - len(used)),
            "ok": degenerate == 0 and non_manifold == 0 and orientation_conflicts == 0,
        },
    }
