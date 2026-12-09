"""Supervision of a facial reconstruction: measurable checks plus corrective guidance.

Each check reports value, threshold, pass/fail, which module it concerns and what to
change when it fails. These are deterministic. A frontier vision model (Claude, via the
face-math MCP tools, which return the overlay image path and this report) can review
the rendered overlay on top of these numbers; it does not replace them.
"""

from __future__ import annotations

import numpy as np

from ..mathematical_engine import call_tool
from ..spatial_intelligence import reconstruction as rc


def _check(name, value, threshold, passed, module, guidance, info=False):
    return {"check": name, "value": None if value is None else round(float(value), 4), "threshold": threshold,
            "passed": bool(passed), "module": module, "guidance": None if passed else guidance,
            "severity": "info" if info else ("ok" if passed else "fail")}


def supervise(fm, prev=None) -> dict:
    lm, fr = fm.lm68, fm.frame
    H = fr.to_head(lm)
    iod_px = float(np.linalg.norm(lm[42:48, :2].mean(0) - lm[36:42, :2].mean(0)))
    checks = []

    checks.append(_check("detection_confidence", fm.detection["score"], ">= 0.6", fm.detection["score"] >= 0.6,
                         "detection", "low detector confidence: treat this face as unreliable (skip edits)"))

    five = np.stack([lm[36:42, :2].mean(0), lm[42:48, :2].mean(0), lm[30, :2], lm[48, :2], lm[54, :2]])
    fit = call_tool("fit_similarity_transform", {"src": five.tolist(), "template": "arcface_112"})
    rmse = fit.get("residuals", {}).get("rmse")
    checks.append(_check("landmark_template_fit_rmse", rmse, "<= 13", rmse is not None and rmse <= 13, "landmarks",
                         "landmarks do not form a plausible face: skip this frame or re-detect with a larger det_size"))

    mesh = call_tool("mesh_analyze", {"vertices": H.tolist(), "faces": rc.TRI.tolist()})
    n_head, area = rc.triangle_normals(H)
    folds = int((n_head[:, 2] > 0.2).sum())
    checks.append(_check("mesh_fold_overs", folds, "<= 2", folds <= 2 and mesh.get("validity", {}).get("degenerate_faces", 1) == 0,
                         "3d_reconstruction", "mesh triangles folded over (landmarks crossing): raise landmark smoothing or skip the frame"))

    nearest = int(np.argmin(H[:, 2]))
    tip_gap = float(H[30, 2] - H[:, 2].min())
    checks.append(_check("nose_tip_is_nearest_point_mm", tip_gap, "<= 3", tip_gap <= 3, "depth",
                         f"landmark {nearest}, not the nose tip, is nearest the camera: depth ordering is wrong"))

    rel = {r["relation"]: r for r in fm.relations}
    bad = [r["relation"] for r in fm.relations if r["status"] == "out_of_range"]
    frac = 1 - len(bad) / max(1, sum(r["status"] != "not_available" for r in fm.relations))
    checks.append(_check("relations_in_sanity_range", frac, ">= 0.9", frac >= 0.9, "maths_engine",
                         f"implausible spatial relations: {bad}"))

    skin = fm.masks.get("_face_skin")
    if skin is not None:
        hull = np.zeros(skin.shape, np.uint8)
        import cv2
        cv2.fillConvexPoly(hull, cv2.convexHull(np.round(lm[:, :2]).astype(np.int32)), 1)
        hull = hull.astype(bool)
        cover = float((skin & hull).sum() / max(hull.sum(), 1))
        checks.append(_check("segmentation_covers_landmark_face", cover, ">= 0.6", cover >= 0.6, "2d_segmentation",
                             "face skin mask and landmarks disagree (occlusion by hands, hair, glasses or a bad mask): "
                             "edit only objects that are visible"))

    hl = fm.objects.get("hairline")
    if hl is not None:
        t = hl.get("touches_hair_fraction", 0)
        checks.append(_check("hairline_touches_hair", t, ">= 0.6", t >= 0.6, "hair_segmentation",
                             "forehead top does not meet the hair mask: hair edits near the hairline are unreliable"))

    pnp = fm.pose.get("perspective_pnp")
    if pnp:
        r = pnp["reprojection_rmse_px"] / iod_px
        guessed = any("approximated" in n for n in pnp.get("notes", []))
        # With a guessed focal length a close, strongly turned face cannot match a perspective model well, so the
        # check says nothing about the reconstruction; it is reported as information until real intrinsics are given.
        checks.append(_check("pnp_reprojection_over_iod", r, "<= 0.08" + (" (info: focal length guessed)" if guessed else ""),
                             r <= 0.08 or guessed, "2d_3d_mapping",
                             "3D landmarks do not reproject onto the 2D ones under the given camera: check the intrinsics",
                             info=guessed))

    hidden = [k for k, o in fm.objects.items()
              if (o.get("geometry_3d") or {}).get("visible_fraction") is not None and o["geometry_3d"]["visible_fraction"] < 0.3]
    checks.append(_check("objects_hidden_by_head_rotation", len(hidden), "info", True, "visibility", None, info=True)
                  | {"objects": hidden})

    if prev is not None:
        Hp = prev.frame.to_head(prev.lm68)
        f = call_tool("fit_similarity_transform", {"src": Hp.tolist(), "dst": H.tolist()})
        jit = f.get("residuals", {}).get("rmse")
        checks.append(_check("temporal_nonrigid_change_mm", jit, "<= 2.5", jit is not None and jit <= 2.5, "temporal",
                             "face shape changed sharply between frames (jitter or a bad frame): raise temporal smoothing"))
        pa = {r["relation"]: r["value"] for r in prev.relations}
        key = "nose_tip_protrusion_from_facial_plane"
        if pa.get(key) is not None and rel.get(key, {}).get("value") is not None:
            dz = abs(rel[key]["value"] - pa[key])
            checks.append(_check("temporal_depth_change_mm", dz, "<= 3", dz <= 3, "depth",
                                 "depth of the nose relative to the face jumped between frames: depth estimate unstable"))

    scored = [c for c in checks if c["severity"] != "info"]
    score = float(np.mean([c["passed"] for c in scored])) if scored else 1.0
    return {"score": round(score, 3), "passed": all(c["passed"] for c in scored), "checks": checks,
            "guidance": [{"module": c["module"], "action": c["guidance"]} for c in scored if not c["passed"]],
            "frontier_review": "call the face_object_map MCP tool and read overlay_png to have Claude review this frame"}
