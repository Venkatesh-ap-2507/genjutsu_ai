"""Visual outputs of a FaceMap: object overlay, depth image, 3D mesh export."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..spatial_intelligence import reconstruction as rc
from .mapper import FaceMap

# Draw order: large regions first, small parts on top.
ORDER = ["neck", "hair", "forehead", "chin_jaw", "right_cheek", "left_cheek", "mouth_region", "right_eye_region",
         "left_eye_region", "nose", "nose_bridge", "nostrils", "nose_tip", "upper_lip", "lower_lip", "mouth_opening",
         "right_eyebrow", "left_eyebrow", "right_eye", "left_eye", "right_iris", "left_iris", "right_pupil", "left_pupil",
         "right_upper_eyelid", "right_lower_eyelid", "left_upper_eyelid", "left_lower_eyelid", "jawline", "hairline",
         "right_ear", "left_ear"]


def _colour(i: int) -> tuple[int, int, int]:
    hsv = np.uint8([[[(i * 37) % 180, 200, 255]]])
    return tuple(int(c) for c in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0])


def skull_outline_px(fm: FaceMap) -> np.ndarray:
    """Silhouette of the skull ellipsoid in the image: convex hull of projected surface samples."""
    c, r = rc.skull(fm.frame)
    th, ph = np.meshgrid(np.linspace(0, np.pi, 40), np.linspace(0, 2 * np.pi, 80))
    pts = c + r * np.stack([np.sin(th) * np.cos(ph), np.cos(th), np.sin(th) * np.sin(ph)], -1).reshape(-1, 3)
    px = rc.project_head_points(fm.frame, pts).astype(np.float32)
    return cv2.convexHull(px)[:, 0]


def overlay(image: np.ndarray, fm: FaceMap, labels: bool = True, alpha: float = 0.45) -> np.ndarray:
    out = image.astype(np.float32)
    for name in ORDER:
        m = fm.masks.get(name)
        if m is None or not m.any():
            continue
        col = np.array(_colour(fm.objects[name]["id"]), np.float32)
        a = alpha * (0.5 if fm.objects[name]["source"].startswith("estimated") else 1.0)
        out[m] = out[m] * (1 - a) + col * a
    out = out.astype(np.uint8)
    for name in ORDER:
        m = fm.masks.get(name)
        if m is None or not m.any():
            continue
        col = _colour(fm.objects[name]["id"])
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dashed = fm.objects[name]["source"].startswith("estimated")
        cv2.drawContours(out, cnts, -1, col, 1 if dashed else 2)
    for p in fm.lm68[:, :2]:
        cv2.circle(out, (int(p[0]), int(p[1])), 2, (255, 255, 255), -1)
    sk = skull_outline_px(fm)
    cv2.polylines(out, [np.round(sk).astype(np.int32)], True, (200, 200, 200), 1, cv2.LINE_AA)
    if labels:
        scale = max(0.35, (fm.detection["bbox_px"][2] - fm.detection["bbox_px"][0]) / 700)
        for name in ORDER:
            o = fm.objects.get(name)
            if o and o.get("centroid_px") and name not in ("right_upper_eyelid", "right_lower_eyelid", "left_upper_eyelid",
                                                           "left_lower_eyelid", "right_pupil", "left_pupil", "nose_tip"):
                x, y = map(int, o["centroid_px"])
                cv2.putText(out, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(out, name, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def depth_image(image: np.ndarray, fm: FaceMap) -> np.ndarray:
    """Face depth (from the landmark mesh) and hair outer-layer depth, mm from the nose tip, as colour."""
    h, w = image.shape[:2]
    depth = fm.depth_mm.copy()
    hair = fm.objects.get("hair", {}).get("layers")
    if hair:
        px = np.array(hair["sample_pixels"])
        outer = np.array(hair["outer_layer_head_mm"])
        nose_z = fm.frame.to_head(fm.lm68[[30]])[0, 2]
        hz = np.full((h, w), np.nan, np.float32)
        step = max(1, int(np.median(np.diff(np.unique(px[:, 0])))) if len(px) > 2 else 1)
        for (x, y), z in zip(px, outer[:, 2] - nose_z):
            hz[y:y + step, x:x + step] = z
        depth = np.where(np.isnan(depth), hz, depth)
    valid = np.isfinite(depth)
    vis = np.zeros((h, w, 3), np.uint8)
    if valid.any():
        lo, hi = np.percentile(depth[valid], [1, 99])
        norm = np.nan_to_num(np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1))
        col = cv2.applyColorMap((255 * (1 - norm)).astype(np.uint8), cv2.COLORMAP_TURBO)
        vis[valid] = col[valid]
        cv2.putText(vis, f"near {lo:.0f} mm  far {hi:.0f} mm (from nose tip)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return (0.25 * image + 0.75 * vis).astype(np.uint8) if valid.any() else image


def export_obj(fm: FaceMap, path: str | Path) -> None:
    """Face mesh with one group per object, hair inner/outer layers, ear proxies, all in the head frame (mm)."""
    v_head = fm.frame.to_head(fm.lm68)
    groups = {"face_surface": (v_head, rc.TRI)}
    for name, o in fm.objects.items():
        mesh = o.get("geometry_3d", {}).get("mesh")
        if mesh and mesh["triangles"]:
            groups[name] = (np.array(mesh["vertices_head_mm"]), np.array(mesh["triangles"]))
    hair = fm.objects.get("hair", {}).get("layers")
    if hair and hair["triangles"]:
        groups["hair_inner_layer"] = (np.array(hair["inner_layer_head_mm"]), np.array(hair["triangles"]))
        groups["hair_outer_layer"] = (np.array(hair["outer_layer_head_mm"]), np.array(hair["triangles"]))
    for side in ("right", "left"):
        ear = fm.objects.get(f"{side}_ear", {}).get("geometry_3d", {}).get("outline_head_mm")
        if ear:
            ring = np.array(ear)
            centre = ring.mean(0, keepdims=True)
            v = np.vstack([centre, ring])
            f = [[0, i + 1, (i + 1) % len(ring) + 1] for i in range(len(ring))]
            groups[f"{side}_ear_estimated"] = (v, np.array(f))
    rc.write_obj(path, groups)
