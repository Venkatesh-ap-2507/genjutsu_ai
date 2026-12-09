"""3D reconstruction of facial objects from 68 3D landmarks, a fixed mesh and a head model.

Measured (from the landmark model): face surface mesh (68 vertices, 117 triangles),
dense face depth by barycentric interpolation, per-object vertices, normals,
curvature and visibility.

Estimated (anthropometric head model, labelled as such): skull ellipsoid behind the
face, forehead surface above the landmark mesh, ear positions, neck, and the hair as
a separate two-layer shell (inner = scalp, outer = hair surface) whose thickness is
measured from how far the hair silhouette extends beyond the skull silhouette.

Coordinates: head frame in mm (see head_frame.py); camera-aligned copies are given
too. Image projection is the landmark model's own scaled-orthographic mapping
(exact for the landmarks); a perspective PnP check is in mapper.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..mathematical_engine import mesh as me_mesh
from .head_frame import MEAN_IPD_MM, HeadFrame
from .topology68 import TRIANGLES_68

TRI = np.asarray(TRIANGLES_68, int)

# Skull ellipsoid in the head frame (mm), scaled by measured IPD / 63 mm. Broad adult proportions:
# breadth about 152 mm, front-back length about 196 mm, eye line to vertex about 120 mm.
SKULL_CENTER = np.array([0.0, -15.0, 90.0])
SKULL_AXES = np.array([76.0, 105.0, 98.0])
EAR_CENTER = np.array([72.0, 10.0, 70.0])   # x mirrored for the right ear
EAR_SIZE = np.array([10.0, 60.0, 30.0])      # thickness, height, front-back (semi-axes / 2 used for drawing)


def triangle_normals(v: np.ndarray, tri: np.ndarray = TRI) -> tuple[np.ndarray, np.ndarray]:
    n = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    area = 0.5 * np.linalg.norm(n, axis=1)
    return n / np.maximum(2 * area[:, None], 1e-12), area


def rasterize_depth(shape, lm68: np.ndarray, tri: np.ndarray = TRI) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel landmark-space z of the face mesh (nearest surface wins) and the triangle id map."""
    h, w = shape[:2]
    depth = np.full((h, w), np.inf, np.float32)
    tri_id = np.full((h, w), -1, np.int32)
    for k, (a, b, c) in enumerate(tri):
        P = lm68[[a, b, c]]
        x0, y0 = np.floor(P[:, :2].min(0)).astype(int)
        x1, y1 = np.ceil(P[:, :2].max(0)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w - 1), min(y1, h - 1)
        if x1 < x0 or y1 < y0:
            continue
        ys, xs = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        T = np.array([[P[0, 0] - P[2, 0], P[1, 0] - P[2, 0]], [P[0, 1] - P[2, 1], P[1, 1] - P[2, 1]]])
        det = np.linalg.det(T)
        if abs(det) < 1e-9:
            continue
        inv = np.linalg.inv(T)
        dx, dy = xs + 0.5 - P[2, 0], ys + 0.5 - P[2, 1]
        l0 = inv[0, 0] * dx + inv[0, 1] * dy
        l1 = inv[1, 0] * dx + inv[1, 1] * dy
        l2 = 1 - l0 - l1
        inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
        z = l0 * P[0, 2] + l1 * P[1, 2] + l2 * P[2, 2]
        sub_d = depth[y0:y1 + 1, x0:x1 + 1]
        sub_t = tri_id[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (z < sub_d)
        sub_d[upd] = z[upd]
        sub_t[upd] = k
    return depth, tri_id


def quadric_curvature(pts_mm: np.ndarray) -> dict | None:
    """Fit z = ax^2 + bxy + cy^2 + dx + ey + f (local frame from PCA); principal curvatures in 1/mm."""
    if len(pts_mm) < 6:
        return None
    c = pts_mm.mean(0)
    _, _, vt = np.linalg.svd(pts_mm - c)
    loc = (pts_mm - c) @ vt.T                       # columns: two in-plane axes, normal
    if loc[:, 2].std() < 1e-9 and len(pts_mm) < 10:
        return {"k1_per_mm": 0.0, "k2_per_mm": 0.0, "mean_curvature_per_mm": 0.0, "gaussian_curvature_per_mm2": 0.0,
                "shape": "flat", "fit_rmse_mm": 0.0}
    x, y, z = loc[:, 0], loc[:, 1], loc[:, 2]
    A = np.stack([x * x, x * y, y * y, x, y, np.ones_like(x)], 1)
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    a, b, cc = coef[:3]
    k = np.linalg.eigvalsh(np.array([[2 * a, b], [b, 2 * cc]]))
    rmse = float(np.sqrt(np.mean((A @ coef - z) ** 2)))
    H, K = float(k.mean()), float(k[0] * k[1])
    shape = "flat" if max(abs(k)) < 1e-3 else ("dome/cup" if K > 0 else ("saddle" if K < -1e-7 else "cylindrical"))
    return {"k1_per_mm": float(k[1]), "k2_per_mm": float(k[0]), "mean_curvature_per_mm": H,
            "gaussian_curvature_per_mm2": K, "shape": shape, "fit_rmse_mm": rmse,
            "note": "sign depends on the local normal direction; magnitudes compare across objects"}


def sample_surface(v_mm: np.ndarray, tri: np.ndarray, per_tri: int = 6) -> np.ndarray:
    """Points on the mesh: vertices plus barycentric samples per triangle (for curvature fits)."""
    bary = np.array([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4], [2, 2, 1], [1, 2, 2]], float)[:per_tri]
    bary /= bary.sum(1, keepdims=True)
    samples = np.einsum("kj,tjd->tkd", bary, v_mm[tri]).reshape(-1, 3)
    return np.vstack([v_mm[np.unique(tri)], samples])


def object_mesh(mask: np.ndarray, tri_id: np.ndarray, idx: list[int] | None) -> np.ndarray:
    """Triangles of the face mesh belonging to an object.

    First by landmark membership (all three vertices in the object's landmark set): this
    does not depend on head pose, so the same object keeps the same triangles in every
    frame. Objects without enough own triangles fall back to pixel coverage of their mask.
    """
    if idx:
        s = set(idx)
        own = np.asarray([t for t in TRI if set(t) <= s], int).reshape(-1, 3)
        if len(own) >= 2:
            return own
    hits = tri_id[mask & (tri_id >= 0)]
    if hits.size:
        counts = np.bincount(hits, minlength=len(TRI))
        own = np.flatnonzero(counts >= max(3, 0.05 * counts.max()))
        if len(own):
            return TRI[own]
    return np.zeros((0, 3), int)


def object_3d(frame: HeadFrame, lm68: np.ndarray, idx: list[int] | None, tris: np.ndarray) -> dict:
    v_head = frame.to_head(lm68)
    out: dict = {}
    if idx:
        P = v_head[idx]
        out["landmark_indices"] = list(map(int, idx))
        out["points_head_mm"] = P.round(2).tolist()
        out["points_camera_mm"] = frame.to_camera_mm(lm68[idx]).round(2).tolist()
        out["centroid_head_mm"] = P.mean(0).round(2).tolist()
        out["extent_head_mm"] = (P.max(0) - P.min(0)).round(2).tolist()
        out["depth_head_mm"] = {"min": round(float(P[:, 2].min()), 2), "mean": round(float(P[:, 2].mean()), 2),
                                "max": round(float(P[:, 2].max()), 2)}
    if len(tris):
        used = np.unique(tris)
        remap = {int(o): i for i, o in enumerate(used)}
        local = np.vectorize(remap.get)(tris)
        verts = v_head[used]
        stats = me_mesh.analyze(verts, local)
        n_head, area = triangle_normals(v_head, tris)
        n_cam, _ = triangle_normals(lm68, tris)            # camera-aligned (landmark space)
        facing = float(area[n_cam[:, 2] < 0].sum() / max(area.sum(), 1e-9))
        mean_n = (n_head * area[:, None]).sum(0)
        out["mesh"] = {"vertex_landmark_ids": used.tolist(), "vertices_head_mm": verts.round(2).tolist(),
                       "triangles": local.tolist(), "surface_area_mm2": round(stats["surface_area"], 1),
                       "mean_normal_head": (mean_n / (np.linalg.norm(mean_n) + 1e-12)).round(4).tolist(),
                       "validity": stats["validity"]}
        out["visible_fraction"] = round(facing, 3)
        out["curvature"] = quadric_curvature(sample_surface(v_head, tris))
    return out


def volume_above_plane(v_mm: np.ndarray, tris: np.ndarray, c: np.ndarray, n: np.ndarray) -> float:
    """Volume (mm^3) between a surface patch and a plane, on the side n points to (pose-invariant).

    Each triangle contributes (area of its projection onto the plane) x (mean clipped height of its vertices).
    """
    if len(tris) == 0:
        return 0.0
    h = np.maximum(0.0, (v_mm - c) @ n)
    proj = v_mm - ((v_mm - c) @ n)[:, None] * n
    a = 0.5 * np.linalg.norm(np.cross(proj[tris[:, 1]] - proj[tris[:, 0]], proj[tris[:, 2]] - proj[tris[:, 0]]), axis=1)
    return float((a * h[tris].mean(1)).sum())


# ---- head model (estimated) -----------------------------------------------------------------

def skull(frame: HeadFrame) -> tuple[np.ndarray, np.ndarray]:
    s = MEAN_IPD_MM / 63.0  # measured IPD is 63 mm by construction; kept for clarity
    return SKULL_CENTER * s, SKULL_AXES * s


def ray_ellipsoid(p0: np.ndarray, d: np.ndarray, c: np.ndarray, r: np.ndarray):
    """Front intersection of rays p0 + t d with the ellipsoid; for misses, the closest-approach point."""
    q, dd = (p0 - c) / r, d / r
    A = (dd * dd).sum(-1)
    B = 2 * (q * dd).sum(-1)
    C = (q * q).sum(-1) - 1
    disc = B * B - 4 * A * C
    hit = disc >= 0
    t = np.where(hit, (-B - np.sqrt(np.maximum(disc, 0))) / (2 * A), -B / (2 * A))
    pts = p0 + t[:, None] * d
    closest = np.sqrt(np.maximum(C + 1 - B * B / (4 * A), 0))   # min normalised radius along the ray
    outside = np.where(hit, 0.0, np.maximum(closest - 1, 0))     # normalised radial excess beyond the skull
    return pts, hit, outside


def ellipsoid_normal(p, c, r):
    n = (p - c) / (r * r)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def hair_layers(frame: HeadFrame, hair_mask: np.ndarray, step: int) -> dict | None:
    """Two-layer hair shell. Inner layer on the skull model; outer layer offset by measured thickness."""
    ys, xs = np.mgrid[0:hair_mask.shape[0]:step, 0:hair_mask.shape[1]:step]
    sel = hair_mask[ys, xs]
    if sel.sum() < 10:
        return None
    u, v = xs[sel].astype(float), ys[sel].astype(float)
    c, r = skull(frame)
    p0 = frame.to_head(np.stack([u, v, np.zeros_like(u)], 1))
    d = frame.axes @ np.array([0.0, 0.0, 1.0])                 # camera viewing ray in the head frame
    inner, hit, excess = ray_ellipsoid(p0, np.broadcast_to(d, p0.shape), c, r)
    n = ellipsoid_normal(inner, c, r)
    top = inner[:, 1] < c[1] - 0.3 * r[1]
    outside_mm = excess * r.mean()
    beyond = outside_mm[(~hit) & top]
    if beyond.size >= 5:
        thickness, t_src = float(np.clip(np.median(beyond), 3.0, 60.0)), "measured: hair silhouette beyond skull model"
    else:
        thickness, t_src = 8.0, "default 8 mm (hair does not extend beyond the skull silhouette)"
    outer = inner + n * thickness
    mm_per_px = frame.mm_per_unit
    cos = np.abs(n @ d)
    area_mm2 = (step * mm_per_px) ** 2 / np.maximum(cos, 0.2)
    grid = -np.ones(xs.shape, int)
    grid[sel] = np.arange(sel.sum())
    quads = []
    for i in range(grid.shape[0] - 1):
        for j in range(grid.shape[1] - 1):
            a, b, cc, dd = grid[i, j], grid[i, j + 1], grid[i + 1, j + 1], grid[i + 1, j]
            if min(a, b, cc, dd) >= 0:
                quads += [[a, cc, b], [a, dd, cc]]
    return {
        "inner_layer_head_mm": inner.round(2).tolist(), "outer_layer_head_mm": outer.round(2).tolist(),
        "triangles": quads, "sample_pixels": np.stack([u, v], 1).astype(int).tolist(),
        "thickness_mm": round(thickness, 1), "thickness_source": t_src,
        "visible_volume_mm3": round(float((area_mm2 * thickness).sum()), 0),
        "visible_area_mm2": round(float(area_mm2.sum()), 0),
        "pixels_beyond_skull_fraction": round(float((~hit).mean()), 3),
        "model": "two-layer shell on an anthropometric skull ellipsoid (estimated)",
    }


def ear_model(frame: HeadFrame, side: str) -> dict:
    s = 1.0 if side == "left" else -1.0
    c = EAR_CENTER * np.array([s, 1, 1])
    # ellipse outline in the ear plane (y-z), pushed slightly outward
    t = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    outline = np.stack([np.full_like(t, c[0] + s * 4), c[1] + 0.5 * EAR_SIZE[1] * np.sin(t),
                        c[2] + 0.5 * EAR_SIZE[2] * np.cos(t)], 1)
    view = frame.axes @ np.array([0.0, 0.0, 1.0])
    facing = float(-(np.array([s, 0, 0]) @ view))          # >0 when that side faces the camera
    return {"center_head_mm": c.round(2).tolist(), "outline_head_mm": outline.round(2).tolist(),
            "size_mm": {"height": EAR_SIZE[1], "front_back": EAR_SIZE[2]}, "side_facing_camera": round(facing, 3),
            "model": "anthropometric ear placement on the skull model (estimated, not detected)"}


def project_head_points(frame: HeadFrame, pts_mm: np.ndarray) -> np.ndarray:
    """Head-frame mm -> image pixels (the landmark model's scaled-orthographic mapping)."""
    return frame.from_head(pts_mm)[:, :2]


def write_obj(path, groups: dict[str, tuple[np.ndarray, np.ndarray]]) -> None:
    """groups: name -> (vertices N x 3, triangles M x 3). One OBJ with a group per object."""
    lines, base = ["# facial object reconstruction (head frame, mm)"], 1
    for name, (v, f) in groups.items():
        if len(v) == 0:
            continue
        lines.append(f"o {name}")
        lines += [f"v {x:.3f} {-y:.3f} {-z:.3f}" for x, y, z in v]   # flip y,z for y-up viewers
        lines += [f"f {a + base} {b + base} {c + base}" for a, b, c in np.asarray(f, int)]
        base += len(v)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
