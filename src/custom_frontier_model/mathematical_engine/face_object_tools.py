"""MCP/OpenRouter tools for the facial object mapping engine (heavy models load on first use).

These let a frontier model (Claude in Claude Code, or an OpenRouter model) run the
2D-3D facial mapping, read the numbers and the supervision report, and open the
rendered overlay image to review it visually.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .errors import MathInputError

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=1)
def _mapper():
    from ..facial_intelligence.mapper import FaceObjectMapper

    return FaceObjectMapper(PROJECT_ROOT / "models")


def _read(path: str, time_s: float | None):
    import cv2

    p = Path(path).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if not p.exists():
        raise MathInputError(f"file not found: {p}")
    if time_s is None and p.suffix.lower() not in (".mp4", ".mov", ".mkv", ".avi", ".webm"):
        img = cv2.imread(str(p))
    else:
        cap = cv2.VideoCapture(str(p))
        cap.set(cv2.CAP_PROP_POS_MSEC, (time_s or 0.0) * 1000)
        ok, img = cap.read()
        img = img if ok else None
    if img is None:
        raise MathInputError(f"cannot read an image from {p}" + (f" at {time_s} s" if time_s is not None else ""))
    return img, p


def _summary(fm) -> dict:
    objs = []
    for name, o in fm.objects.items():
        g = o.get("geometry_3d") or {}
        objs.append({"name": name, "source": o["source"], "confidence": o["confidence"], "area_px": o.get("area_px", 0),
                     "centroid_px": o.get("centroid_px"), "centroid_head_mm": g.get("centroid_head_mm"),
                     "visible_fraction": g.get("visible_fraction")})
    return {"objects": objs, "relations": fm.relations, "pose": fm.pose, "head_frame": fm.head_frame}


def face_object_map(image_path: str, time_s: float | None = None, face: int = 0, out_dir: str | None = None) -> dict:
    import cv2

    from ..facial_intelligence import render
    from ..supervisory_model.checks import supervise

    img, p = _read(image_path, time_s)
    maps = _mapper().map_image(img)
    if len(maps) <= face:
        raise MathInputError(f"found {len(maps)} face(s); face index {face} not available")
    fm = maps[face]
    sup = supervise(fm)
    out = Path(out_dir) if out_dir else PROJECT_ROOT / "outputs" / "face_map_mcp" / (p.stem + (f"_t{time_s}" if time_s is not None else ""))
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "overlay.png"), render.overlay(img, fm))
    cv2.imwrite(str(out / "depth.png"), render.depth_image(img, fm))
    render.export_obj(fm, out / "face_objects.obj")
    (out / "face_map.json").write_text(json.dumps({**fm.to_json(), "supervision": sup}))
    return {"faces_found": len(maps), "face": face, **_summary(fm), "supervision": sup,
            "files": {"overlay_png": str(out / "overlay.png"), "depth_png": str(out / "depth.png"),
                      "mesh_obj": str(out / "face_objects.obj"), "full_json": str(out / "face_map.json")},
            "review_hint": "open overlay_png to check that each coloured object sits on the right facial part"}


def compare_face_objects(reference_path: str, target_path: str, target_time_s: float | None = None,
                         reference_time_s: float | None = None) -> dict:
    from ..spatial_intelligence.compare import compare_maps

    ref, _ = _read(reference_path, reference_time_s)
    tgt, _ = _read(target_path, target_time_s)
    ra, tb = _mapper().map_image(ref), _mapper().map_image(tgt)
    if not ra or not tb:
        raise MathInputError("no face found in " + ("reference" if not ra else "target"))
    return compare_maps(ra[0], tb[0], "reference", "target")
