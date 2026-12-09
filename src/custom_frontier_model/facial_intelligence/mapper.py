"""Multi-layer facial object mapping: every facial component as its own 2D + 3D object.

FaceObjectMapper.map_image(image) returns one FaceMap per face. Each object has:
  id, name, source (landmarks / segmentation / estimated), 2D mask stats and contour,
  2D landmarks, 3D points (head frame and camera axes, mm), depth, sub-mesh,
  normals, curvature, visibility, and a numeric feature vector with named layout.
Relations between objects are computed by the maths engine (spatial_intelligence/relations.py).

Used models (all already installed, third-party): insightface buffalo_l (detection,
68 3D and 106 2D landmarks; non-commercial) and SegFormer-B2 clothes (hair and face
skin masks; NVIDIA SegFormer licence, non-commercial). No depth network: face depth
comes from the 3D landmarks, hair/ears/forehead/neck from a labelled head model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..mathematical_engine import call_tool
from ..mathematical_engine.tools import _jsonable
from ..spatial_intelligence import reconstruction as rc
from ..spatial_intelligence.head_frame import (JAW, LEFT_BROW, RIGHT_BROW, HeadFrame, head_frame)
from ..spatial_intelligence.relations import compute_relations
from . import regions as rg
from .landmarks import FaceLandmarker, FaceLandmarks

HAIR, FACE_LABEL, UPPER_CLOTHES = 2, 11, 4
OBJECT_IDS = {n: i for i, n in enumerate([
    "right_eye", "left_eye", "right_iris", "left_iris", "right_pupil", "left_pupil",
    "right_upper_eyelid", "right_lower_eyelid", "left_upper_eyelid", "left_lower_eyelid",
    "right_eye_region", "left_eye_region", "right_eyebrow", "left_eyebrow",
    "nose", "nose_bridge", "nose_tip", "nostrils",
    "upper_lip", "lower_lip", "mouth_opening", "mouth_region",
    "right_cheek", "left_cheek", "forehead", "hairline", "jawline", "chin_jaw",
    "right_ear", "left_ear", "hair", "neck"], start=1)}


@dataclass
class FaceMap:
    face_index: int
    image_size: tuple[int, int]
    detection: dict
    head_frame: dict
    pose: dict
    objects: dict[str, dict] = field(default_factory=dict)
    relations: list[dict] = field(default_factory=list)
    masks: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    depth_mm: np.ndarray | None = field(default=None, repr=False)
    lm68: np.ndarray | None = field(default=None, repr=False)
    frame: HeadFrame | None = field(default=None, repr=False)

    def to_json(self, include_points: bool = True) -> dict:
        objs = {}
        for k, o in self.objects.items():
            o = dict(o)
            if not include_points:
                o.pop("contour_px", None)
                g = dict(o.get("geometry_3d", {}))
                for key in ("points_head_mm", "points_camera_mm", "mesh"):
                    g.pop(key, None)
                o["geometry_3d"] = g
                if "layers" in o:
                    o["layers"] = {kk: vv for kk, vv in o["layers"].items()
                                   if kk not in ("inner_layer_head_mm", "outer_layer_head_mm", "triangles", "sample_pixels")}
            objs[k] = o
        return _jsonable({"face_index": self.face_index, "image_size": list(self.image_size), "detection": self.detection,
                          "head_frame": self.head_frame, "pose": self.pose, "objects": objs, "relations": self.relations})


class Segmenter:
    """SegFormer-B2 clothes, used here for hair and face-skin probabilities (optional)."""

    def __init__(self, models_dir: Path, model_dir: str = "segformer_b2_clothes"):
        import torch
        from transformers import AutoModelForSemanticSegmentation

        self.torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = AutoModelForSemanticSegmentation.from_pretrained(str(Path(models_dir) / model_dir)).to(self.device).eval()

    def __call__(self, bgr: np.ndarray, size: int = 768) -> np.ndarray:
        torch = self.torch
        h, w = bgr.shape[:2]
        s = size / max(h, w)
        x = cv2.resize(bgr, (max(32, int(w * s) // 32 * 32), max(32, int(h * s) // 32 * 32)))[..., ::-1] / 255.0
        x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        x = torch.tensor(x.transpose(2, 0, 1)[None], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            lg = self.model(pixel_values=x).logits
            p = torch.nn.functional.interpolate(lg, size=(h, w), mode="bilinear", align_corners=False).softmax(1)
        return p[0].cpu().numpy()


def _vector(name: str, o: dict, iod_px: float) -> tuple[list[float], list[str]]:
    g = o.get("geometry_3d", {})
    layout, v = [], []

    def add(key, vals):
        vals = [0.0 if x is None else float(x) for x in (vals if isinstance(vals, (list, tuple)) else [vals])]
        layout.extend([f"{key}[{i}]" if len(vals) > 1 else key for i in range(len(vals))])
        v.extend(vals)

    add("object_id", OBJECT_IDS.get(name, 0))
    add("centroid_head_mm", g.get("centroid_head_mm", [0, 0, 0]))
    add("extent_head_mm", g.get("extent_head_mm", [0, 0, 0]))
    add("area_over_iod2", o.get("area_px", 0) / (iod_px ** 2))
    add("surface_area_mm2", (g.get("mesh") or {}).get("surface_area_mm2", 0))
    cv = g.get("curvature") or {}
    add("curvature_k1_k2_per_mm", [cv.get("k1_per_mm", 0), cv.get("k2_per_mm", 0)])
    add("visible_fraction", g.get("visible_fraction", o.get("visible_fraction", 1.0)))
    add("confidence", o.get("confidence", 1.0))
    return [round(x, 5) for x in v], layout


class FaceObjectMapper:
    def __init__(self, models_dir: str | Path = "models", use_segmentation: bool = True):
        self.models_dir = Path(models_dir)
        self.landmarker = FaceLandmarker(self.models_dir)
        self.segmenter = None
        if use_segmentation and (self.models_dir / "segformer_b2_clothes").exists():
            self.segmenter = Segmenter(self.models_dir)

    # -- public ---------------------------------------------------------------------------------
    def map_image(self, image: np.ndarray, max_faces: int = 4) -> list[FaceMap]:
        faces = self.landmarker.detect(image)[:max_faces]
        probs = self.segmenter(image) if (self.segmenter is not None and faces) else None
        return [self.map_face(image, f, i, probs) for i, f in enumerate(faces)]

    def map_face(self, image: np.ndarray, face: FaceLandmarks, index: int = 0, probs: np.ndarray | None = None) -> FaceMap:
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lm = face.lm68
        fr = head_frame(lm)
        H = fr.to_head(lm)
        ex, ey, iod = rg.face_axes_2d(lm)
        depth_lm, tri_id = rc.rasterize_depth(image.shape, lm)
        face_px = np.isfinite(depth_lm)
        depth_mm = np.where(face_px, (depth_lm - lm[30, 2]) * fr.mm_per_unit, np.nan).astype(np.float32)

        pose = self._pose(lm, fr, (w, h), face)
        fm = FaceMap(index, (w, h), {"bbox_px": face.bbox.round(1).tolist(), "score": round(face.score, 4),
                                     "landmarks_68_3d": lm.round(2).tolist(),
                                     "landmarks_106_2d": None if face.lm106 is None else face.lm106.round(2).tolist()},
                     {"origin": "midpoint of eye centres", "axes": "x to subject's left eye, y down, z away from camera",
                      "mm_per_landmark_unit": round(fr.mm_per_unit, 5),
                      "scale_assumption": "eye-centre distance = 63 mm (adult mean)"},
                     pose, depth_mm=depth_mm, lm68=lm, frame=fr)
        objs, masks = fm.objects, fm.masks

        def add(name, mask, source, idx=None, confidence=1.0, extra=None, tris=None):
            mask = np.asarray(mask, bool)
            st = rg.mask_stats(mask)
            if idx is not None:
                st["landmarks_2d_px"] = lm[idx, :2].round(2).tolist()
            if tris is None:
                tris = rc.object_mesh(mask, tri_id, idx) if (idx or mask.any()) else np.zeros((0, 3), int)
            st["geometry_3d"] = rc.object_3d(fr, lm, idx, tris) if (idx or len(tris)) else {}
            on_face = mask & face_px
            d = depth_mm[on_face]
            if d.size:
                st["dense_depth_rel_nose_tip_mm"] = {"min": round(float(d.min()), 2), "mean": round(float(d.mean()), 2),
                                                     "max": round(float(d.max()), 2)}
                g = st["geometry_3d"]
                if "centroid_head_mm" not in g:   # objects without own landmarks: back-project their pixels
                    ys, xs = np.nonzero(on_face)
                    P = fr.to_head(np.stack([xs + 0.5, ys + 0.5, depth_lm[ys, xs]], 1))
                    g["centroid_head_mm"] = P.mean(0).round(2).tolist()
                    g["extent_head_mm"] = (P.max(0) - P.min(0)).round(2).tolist()
                    g["depth_head_mm"] = {"min": round(float(P[:, 2].min()), 2), "mean": round(float(P[:, 2].mean()), 2),
                                          "max": round(float(P[:, 2].max()), 2)}
                    g["points_source"] = "pixels back-projected onto the landmark mesh"
            st.update({"id": OBJECT_IDS[name], "name": name, "source": source, "confidence": round(float(confidence), 3)})
            if extra:
                st.update(extra)
            objs[name], masks[name] = st, mask

        # eyes, lids, iris, pupils
        for side, idx in (("right", rg.RIGHT_EYE), ("left", rg.LEFT_EYE)):
            em = rg.poly_mask(image.shape, lm[idx])
            add(f"{side}_eye", em, "landmarks", idx)
            for lid in ("upper", "lower"):
                li = rg.LANDMARK_SETS[f"{side}_{lid}_eyelid"]
                add(f"{side}_{lid}_eyelid", rg.polyline_mask(image.shape, lm[li], max(2, 0.03 * iod)), "landmarks", li)
            ir = rg.iris_estimate(gray, em, lm[idx])
            if ir:
                im = rg.circle_mask(image.shape, ir["iris_center_px"], ir["iris_radius_px"]) & em
                pm = rg.circle_mask(image.shape, ir["iris_center_px"], ir["pupil_radius_px"]) & em
                conf = float(np.clip(ir["contrast"] / 40, 0, 1))
                add(f"{side}_iris", im, "landmarks+pixels (estimated: darkest region in the eye)", None, conf, {"iris": ir})
                add(f"{side}_pupil", pm, "landmarks+pixels (estimated: 0.4 x iris radius)", None, conf * 0.8)
            k = np.ones((max(3, int(0.25 * iod)),) * 2, np.uint8)
            region = cv2.dilate(em.astype(np.uint8), k).astype(bool) & ~em
            add(f"{side}_eye_region", region, "landmarks (dilated eye)", None, 0.9)

        # brows (thickness measured from pixels)
        for side, idx in (("right", RIGHT_BROW), ("left", LEFT_BROW)):
            geo = rg.brow_geometry(gray, lm, idx, ey, iod)
            add(f"{side}_eyebrow", rg.brow_mask(image.shape, lm, idx, ey, geo["thickness_px"]),
                "landmarks+pixels", idx, 1.0, {"brow": {**geo, "thickness_mm": round(geo["thickness_px"] * fr.mm_per_unit, 2),
                                                        "length_mm": round(geo["length_px"] * fr.mm_per_unit, 2),
                                                        "arch_height_mm": round(geo["arch_height_px"] * fr.mm_per_unit, 2)}})

        # nose and parts
        nm = rg.poly_mask(image.shape, rg.nose_polygon(lm, ex))
        add("nose", nm, "landmarks", rg.LANDMARK_SETS["nose"])
        add("nose_bridge", rg.polyline_mask(image.shape, lm[rg.NOSE_BRIDGE], max(3, 0.12 * iod)) & nm, "landmarks", rg.NOSE_BRIDGE)
        add("nose_tip", rg.circle_mask(image.shape, lm[30], 0.12 * iod), "landmarks", [30])
        add("nostrils", rg.poly_mask(image.shape, lm[rg.POLYGONS["nostrils"]]), "landmarks", rg.NOSE_BASE)

        # mouth
        for name in ("upper_lip", "lower_lip", "mouth_opening"):
            add(name, rg.poly_mask(image.shape, lm[rg.POLYGONS[name]]), "landmarks", rg.LANDMARK_SETS[name])
        lips = masks["upper_lip"] | masks["lower_lip"] | masks["mouth_opening"]
        k = np.ones((max(3, int(0.3 * iod)),) * 2, np.uint8)
        add("mouth_region", cv2.dilate(lips.astype(np.uint8), k).astype(bool) & ~lips & ~nm, "landmarks (dilated lips)", None, 0.9)

        # cheeks with volume in front of the facial plane
        c_pl, n_pl = self._facial_plane(H)
        for side in ("right", "left"):
            cm = rg.poly_mask(image.shape, lm[rg.POLYGONS[f"{side}_cheek"]]) & ~masks[f"{side}_eye"] & ~nm & ~lips
            idx = rg.LANDMARK_SETS[f"{side}_cheek"]
            vol = rc.volume_above_plane(H, rc.object_mesh(cm, tri_id, idx), c_pl, n_pl)
            add(f"{side}_cheek", cm, "landmarks", idx, extra={"volume_above_facial_plane_mm3": round(vol, 1)})

        # jaw
        add("jawline", rg.polyline_mask(image.shape, lm[JAW], max(3, 0.05 * iod)), "landmarks", JAW)
        add("chin_jaw", rg.poly_mask(image.shape, lm[rg.POLYGONS["chin_jaw"]]), "landmarks", rg.LANDMARK_SETS["chin_jaw"])

        # hair, forehead, hairline, neck, ears
        hair_m = self._hair_mask(probs, face, iod) if probs is not None else np.zeros((h, w), bool)
        if probs is not None:
            masks["_face_skin"] = probs[FACE_LABEL] > 0.5   # for supervision; not an output object
        if hair_m.any():
            layers = rc.hair_layers(fr, hair_m, step=max(2, int(iod / 10)))
            add("hair", hair_m, "segmentation (SegFormer hair) + estimated layer geometry", None,
                float(probs[HAIR][hair_m].mean()), {"strands": rg.strand_orientation(gray, hair_m), "layers": layers},
                tris=np.zeros((0, 3), int))
        self._forehead(image, probs, lm, ey, iod, fr, hair_m, add, objs, masks)
        self._ears(image, fr, lm, hair_m, add)
        self._neck(image, probs, lm, ey, iod, add, masks)

        # numeric vectors
        for name, o in objs.items():
            o["vector"], o["vector_layout"] = _vector(name, o, iod)

        fm.relations = compute_relations(H, objs)
        return fm

    # -- pieces ---------------------------------------------------------------------------------
    def _pose(self, lm, fr: HeadFrame, size, face) -> dict:
        from ..mathematical_engine import rotations

        e = rotations.matrix_to_euler(fr.rotation)
        out = {"from_head_frame": {k: round(v, 2) for k, v in e.items()},
               "convention": "R = Rz(roll) Ry(yaw) Rx(pitch), OpenCV camera axes (maths engine)",
               "note": ("from_head_frame is relative to the line of sight to the face (scaled-orthographic); "
                        "perspective_pnp is relative to the camera's optical axis, so it also contains the angle "
                        "at which the face sits off the image centre")}
        # perspective check: PnP of the head-frame model against the detected 2D landmarks
        model = fr.to_head(lm)
        r = call_tool("estimate_head_pose", {"landmarks_2d": lm[:, :2].tolist(), "camera": {"image_size": list(size)},
                                             "model_points_3d": model.tolist()})
        if "error" not in r:
            out["perspective_pnp"] = {"yaw_deg": round(r["yaw_deg"], 2), "pitch_deg": round(r["pitch_deg"], 2),
                                      "roll_deg": round(r["roll_deg"], 2),
                                      "distance_mm": round(r["distance_from_camera"], 1),
                                      "reprojection_rmse_px": round(r["reprojection"]["rmse_px"], 3),
                                      "notes": r.get("notes", [])}
        if face.pose_insightface is not None:
            out["insightface_pitch_yaw_roll"] = face.pose_insightface.round(2).tolist()
        return out

    @staticmethod
    def _facial_plane(H):
        P = H[[36, 45, 48, 54]]
        c = P.mean(0)
        n = np.linalg.svd(P - c)[2][-1]
        return c, (-n if n[2] > 0 else n)

    @staticmethod
    def _hair_mask(probs, face, iod) -> np.ndarray:
        hard = (probs[HAIR] > 0.5).astype(np.uint8)
        n, lab = cv2.connectedComponents(hard, connectivity=8)
        x0, y0, x1, y1 = face.bbox
        fw = x1 - x0
        roi = np.zeros_like(hard)
        roi[max(0, int(y0 - 1.2 * fw)):int(y1), max(0, int(x0 - 0.6 * fw)):int(x1 + 0.6 * fw)] = 1
        keep = [i for i in range(1, n) if (roi[lab == i]).mean() > 0.3 and (lab == i).sum() > 0.02 * iod * iod]
        return np.isin(lab, keep)

    def _forehead(self, image, probs, lm, ey, iod, fr, hair_m, add, objs, masks):
        brows = np.vstack([lm[RIGHT_BROW, :2], lm[LEFT_BROW, :2]])
        top = brows - ey * 1.6 * iod
        poly = np.vstack([brows, top[::-1]])
        region = rg.poly_mask(image.shape, poly)
        if probs is not None:
            skin = probs[FACE_LABEL] > 0.5
            fh, src, conf = region & skin & ~hair_m, "segmentation (face skin above brows)", 0.9
        else:
            fh, src, conf = rg.poly_mask(image.shape, np.vstack([brows, (brows - ey * 0.7 * iod)[::-1]])), "estimated", 0.4
        fh &= ~masks["right_eyebrow"] & ~masks["left_eyebrow"]
        # forehead 3D: skull-model surface under its pixels (estimated)
        ys, xs = np.nonzero(fh)
        g = {}
        if len(xs):
            sel = np.linspace(0, len(xs) - 1, min(400, len(xs))).astype(int)
            p0 = fr.to_head(np.stack([xs[sel], ys[sel], np.zeros(len(sel))], 1).astype(float))
            d = fr.axes @ np.array([0.0, 0.0, 1.0])
            c, r = rc.skull(fr)
            pts, hit, _ = rc.ray_ellipsoid(p0, np.broadcast_to(d, p0.shape), c, r)
            pts = pts[hit]
            if len(pts) >= 6:
                g = {"points_head_mm_sample": pts[::8].round(2).tolist(), "centroid_head_mm": pts.mean(0).round(2).tolist(),
                     "extent_head_mm": (pts.max(0) - pts.min(0)).round(2).tolist(),
                     "curvature": rc.quadric_curvature(pts), "model": "skull ellipsoid surface (estimated)"}
        add("forehead", fh, src, None, conf, {"geometry_3d_estimated": g}, tris=np.zeros((0, 3), int))
        if g:
            objs["forehead"]["geometry_3d"] = {k: v for k, v in g.items() if k != "points_head_mm_sample"}
        # hairline = top boundary of the forehead, as a polyline in face-aligned columns
        if len(xs) and hair_m.any():
            ex = np.array([ey[1], -ey[0]])
            u = (np.stack([xs, ys], 1) - lm[27, :2]) @ ex
            vv = (np.stack([xs, ys], 1) - lm[27, :2]) @ ey
            bins = np.linspace(u.min(), u.max(), 24)
            line = []
            for a, b in zip(bins[:-1], bins[1:]):
                m = (u >= a) & (u < b)
                if m.sum() > 3:
                    k = np.argmin(vv[m])
                    line.append([float(xs[m][k]), float(ys[m][k])])
            line = np.array(line)
            if len(line) >= 3:
                adj = cv2.dilate(hair_m.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
                touch = float(np.mean([adj[int(y), int(x)] for x, y in line]))
                brow_y = float(((brows - lm[27, :2]) @ ey).mean())
                line_y = float(((line - lm[27, :2]) @ ey).mean())
                hm = rg.polyline_mask(image.shape, line, max(2, 0.03 * iod))
                add("hairline", hm, "segmentation boundary (forehead skin / hair)", None, touch,
                    {"polyline_px": line.round(1).tolist(), "touches_hair_fraction": round(touch, 3),
                     "height_above_brows_mm": round((brow_y - line_y) * fr.mm_per_unit, 1)},
                    tris=np.zeros((0, 3), int))

    def _ears(self, image, fr, lm, hair_m, add):
        h, w = image.shape[:2]
        for side in ("right", "left"):
            em = rc.ear_model(fr, side)
            outline = rc.project_head_points(fr, np.array(em["outline_head_mm"]))
            mask = rg.poly_mask(image.shape, outline)
            in_frame = float(np.mean((outline[:, 0] >= 0) & (outline[:, 0] < w) & (outline[:, 1] >= 0) & (outline[:, 1] < h)))
            visible = em["side_facing_camera"] > -0.2 and in_frame > 0.5
            support = float((mask & ~hair_m).sum() / max(mask.sum(), 1))   # not hidden by hair
            conf = 0.5 * visible * support
            add(f"{side}_ear", mask if visible else np.zeros_like(mask), "estimated (anthropometric, not detected)",
                None, conf, {"geometry_3d": {"center_head_mm": em["center_head_mm"], "outline_head_mm": em["outline_head_mm"],
                                             "model": em["model"], "size_mm": em["size_mm"]},
                             "visible": bool(visible), "in_frame_fraction": round(in_frame, 3),
                             "not_covered_by_hair_fraction": round(support, 3)},
                tris=np.zeros((0, 3), int))

    def _neck(self, image, probs, lm, ey, iod, add, masks):
        jaw = lm[3:14, :2]
        below = jaw + ey * 1.3 * iod
        region = rg.poly_mask(image.shape, np.vstack([jaw, below[::-1]])) & ~masks["chin_jaw"]
        if probs is not None:
            skin_like = (probs[FACE_LABEL] + probs[0] * 0.5) > 0.35
            nk = region & skin_like & ~(probs[UPPER_CLOTHES] > 0.5) & ~(probs[HAIR] > 0.5)
            src, conf = "estimated region below the jaw, refined by segmentation (no neck label available)", 0.5
        else:
            nk, src, conf = region, "estimated (region below the jaw)", 0.3
        add("neck", nk, src, None, conf, tris=np.zeros((0, 3), int))
