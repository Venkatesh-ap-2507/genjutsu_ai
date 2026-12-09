"""Compare two face maps object by object (reference vs video face, or original vs swapped frame).

For every object with its own landmarks, the maths engine fits a similarity transform
(Umeyama) from map B's object to map A's object in the head frame. The fit gives the
mapping (scale, rotation, translation) and the shape difference that no similarity
transform can remove (residual RMSE, mm). Relations are compared value by value.
"""

from __future__ import annotations

import numpy as np

from ..mathematical_engine import call_tool


def compare_maps(a, b, label_a: str = "a", label_b: str = "b") -> dict:
    Ha, Hb = a.frame.to_head(a.lm68), b.frame.to_head(b.lm68)
    whole = call_tool("fit_similarity_transform", {"src": Hb.tolist(), "dst": Ha.tolist()})
    objects = []
    for name, oa in a.objects.items():
        idx = oa.get("geometry_3d", {}).get("landmark_indices")
        ob = b.objects.get(name)
        if not idx or ob is None or len(idx) < 3:
            continue
        Pa, Pb = Ha[idx], Hb[idx]
        fit = call_tool("fit_similarity_transform", {"src": Pb.tolist(), "dst": Pa.tolist()})
        if "error" in fit:
            continue
        ext_a, ext_b = np.ptp(Pa, 0), np.ptp(Pb, 0)
        objects.append({
            "object": name,
            "shape_difference_rmse_mm": round(fit["residuals"]["rmse"], 3),
            "position_offset_mm": (Pb.mean(0) - Pa.mean(0)).round(2).tolist(),
            "size_ratio_b_over_a": round(float(fit["scale"]) ** -1, 4),
            "extent_ratio_xyz_b_over_a": (ext_b / np.maximum(ext_a, 1e-6)).round(3).tolist(),
            "mapping_b_to_a": {"scale": round(fit["scale"], 4), "rotation_euler_deg": fit.get("rotation_euler"),
                               "translation_mm": np.round(fit["translation"], 2).tolist()},
        })
    objects.sort(key=lambda o: -o["shape_difference_rmse_mm"])
    ra = {r["relation"]: r["value"] for r in a.relations}
    rel = []
    for r in b.relations:
        va = ra.get(r["relation"])
        if va is not None and r["value"] is not None:
            rel.append({"relation": r["relation"], label_a: va, label_b: r["value"], "difference": round(r["value"] - va, 2),
                        "unit": r["unit"]})
    rel.sort(key=lambda x: -abs(x["difference"]) / (abs(x[label_a]) + 1e-6))
    return {
        "a": label_a, "b": label_b,
        "whole_face": {"shape_difference_rmse_mm": round(whole["residuals"]["rmse"], 3), "scale_b_to_a": round(whole["scale"], 4)},
        "objects_most_different_first": objects,
        "relations_largest_relative_change_first": rel,
        "method": "per-object Umeyama similarity fit in the head frame (maths engine); residual = non-rigid shape difference",
    }
