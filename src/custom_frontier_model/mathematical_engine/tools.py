"""Tool definitions: the interface any large model uses to call the engine.

Each tool has a name, a description written for an LLM, a JSON-schema for
its arguments and a Python function. `call_tool` validates, runs, and returns
a JSON-serialisable dict. Errors come back as {"error": ...} so the model
can correct its call instead of the session failing.

The same registry is served over MCP (mcp_server.py) and to OpenRouter
models (inference/openrouter_agent.py).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import face_metrics, matrices, mesh, pose, projection, rotations, transforms, vectors
from .errors import MathInputError

NUM = {"type": "number"}
VEC = {"type": "array", "items": NUM}
MAT = {"type": "array", "items": VEC}
PTS = {"type": "array", "items": VEC, "description": "list of points, each [x, y] or [x, y, z]"}
INTRINSICS = {
    "type": "object",
    "description": "camera: give fx, fy, cx, cy in pixels, or image_size [width, height] (optionally fov_x_deg) to approximate them",
    "properties": {"fx": NUM, "fy": NUM, "cx": NUM, "cy": NUM,
                   "image_size": {"type": "array", "items": NUM, "minItems": 2, "maxItems": 2}, "fov_x_deg": NUM},
    "additionalProperties": False,
}


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    schema: dict
    fn: Callable[..., dict]


def _schema(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


def _K(cam: dict | None) -> tuple[np.ndarray, list[str]]:
    if not cam:
        raise MathInputError("camera is required")
    unknown = set(cam) - set(INTRINSICS["properties"])
    if unknown:
        raise MathInputError(f"unknown camera fields: {sorted(unknown)}")
    return projection.intrinsics(**cam)


# ---- tool functions ------------------------------------------------------------------------

def _vector_ops(op: str, a, b=None) -> dict:
    unary = {"norm": vectors.norm, "normalize": vectors.normalize}
    binary = {"dot": vectors.dot, "cosine_similarity": vectors.cosine_similarity, "angle_deg": vectors.angle_deg,
              "distance": vectors.distance, "cross": vectors.cross, "project_onto": vectors.project_onto}
    if op in unary:
        r = unary[op](a)
    elif op in binary:
        if b is None:
            raise MathInputError(f"{op} needs b")
        r = binary[op](a, b)
    elif op == "compare":
        if b is None:
            raise MathInputError("compare needs b")
        return {"cosine_similarity": vectors.cosine_similarity(a, b), "angle_deg": vectors.angle_deg(a, b),
                "distance": vectors.distance(a, b), "norm_a": vectors.norm(a), "norm_b": vectors.norm(b)}
    else:
        raise MathInputError(f"unknown op {op!r}")
    return {"result": r.tolist() if isinstance(r, np.ndarray) else r}


def _fit(src, dst=None, template=None, allow_scale=True, allow_reflection=False) -> dict:
    if (dst is None) == (template is None):
        raise MathInputError("give exactly one of dst or template")
    if template is not None:
        if template not in transforms.TEMPLATES:
            raise MathInputError(f"template must be one of {sorted(transforms.TEMPLATES)}")
        dst = transforms.TEMPLATES[template]
    return transforms.fit_similarity(src, dst, allow_scale, allow_reflection)


def _transform_ops(op: str, matrix, points=None, then=None) -> dict:
    if op == "apply":
        if points is None:
            raise MathInputError("apply needs points")
        return {"result": transforms.apply_transform(matrix, points).tolist()}
    if op == "invert":
        inv = transforms.invert(matrix)
        H = transforms.to_homogeneous(matrix)
        err = float(np.abs(H @ transforms.to_homogeneous(inv) - np.eye(len(H))).max())
        return {"result": inv.tolist(), "checks": {"identity_error": err}}
    if op == "compose":
        if then is None:
            raise MathInputError("compose needs then (the transform applied second)")
        return {"result": transforms.compose(matrix, then).tolist()}
    raise MathInputError(f"unknown op {op!r}")


def _rotation_convert(matrix=None, euler=None, quaternion=None, axis_angle=None) -> dict:
    given = [x for x in (matrix, euler, quaternion, axis_angle) if x is not None]
    if len(given) != 1:
        raise MathInputError("give exactly one of matrix, euler, quaternion, axis_angle")
    if matrix is not None:
        R = rotations.check_rotation(matrix)
    elif euler is not None:
        missing = {"yaw_deg", "pitch_deg", "roll_deg"} - set(euler)
        if missing:
            raise MathInputError(f"euler needs {sorted(missing)}")
        R = rotations.euler_to_matrix(euler["yaw_deg"], euler["pitch_deg"], euler["roll_deg"])
    elif quaternion is not None:
        R = rotations.quaternion_to_matrix(quaternion)
    else:
        R = rotations.axis_angle_to_matrix(axis_angle)
    return rotations.all_representations(R)


def _project(points_3d, camera, rotation=None, translation=None) -> dict:
    K, notes = _K(camera)
    return {**projection.project(points_3d, K, rotation, translation), "intrinsics": K.tolist(), "notes": notes}


def _unproject(pixels, depth, camera) -> dict:
    K, notes = _K(camera)
    return {"points_3d": projection.unproject(pixels, depth, K).tolist(), "intrinsics": K.tolist(), "notes": notes}


def _reproj(points_3d, points_2d, camera, rotation=None, translation=None) -> dict:
    K, notes = _K(camera)
    return {**projection.reprojection_error(points_3d, points_2d, K, rotation, translation), "notes": notes}


def _head_pose(landmarks_2d, camera, model_points_3d=None) -> dict:
    K, notes = _K(camera)
    out = pose.estimate_head_pose(landmarks_2d, K, model_points_3d)
    if model_points_3d is None:
        notes.append("generic 5-point face model: angles are approximate (a few degrees)")
    return {**out, "notes": notes}


# ---- registry ------------------------------------------------------------------------------

TOOLS: list[Tool] = [
    Tool("vector_ops",
         "Exact vector maths on equal-length vectors (any dimension, e.g. 512-d face embeddings). "
         "ops: dot, norm, normalize, cosine_similarity, angle_deg, distance, cross (3D), project_onto, "
         "compare (cosine, angle, distance and both norms at once).",
         _schema({"op": {"type": "string", "enum": ["dot", "norm", "normalize", "cosine_similarity", "angle_deg",
                                                     "distance", "cross", "project_onto", "compare"]},
                  "a": VEC, "b": VEC}, ["op", "a"]),
         _vector_ops),
    Tool("matrix_ops",
         "Matrix operations with built-in checks: multiply (a @ b), inverse, determinant, transpose, svd, solve (a x = b), rank.",
         _schema({"op": {"type": "string", "enum": ["multiply", "inverse", "determinant", "transpose", "svd", "solve", "rank"]},
                  "a": MAT, "b": {"type": "array"}}, ["op", "a"]),
         lambda op, a, b=None: matrices.matrix_op(op, a, b)),
    Tool("fit_similarity_transform",
         "Best-fit scale + rotation + translation mapping src points onto dst points (2D or 3D, least squares, Umeyama). "
         "Use for face alignment: pass 5 face landmarks as src and template 'arcface_112', 'arcface_128' or 'ffhq_512' "
         "instead of dst. Returns the matrix (usable with cv2.warpAffine in 2D), rotation angle(s), scale and residual errors.",
         _schema({"src": PTS, "dst": PTS, "template": {"type": "string", "enum": sorted(transforms.TEMPLATES)},
                  "allow_scale": {"type": "boolean", "default": True},
                  "allow_reflection": {"type": "boolean", "default": False}}, ["src"]),
         _fit),
    Tool("transform_ops",
         "Work with affine transform matrices (2x3 / 3x3 for 2D, 3x4 / 4x4 for 3D): apply to points, invert, "
         "or compose (matrix first, then `then`).",
         _schema({"op": {"type": "string", "enum": ["apply", "invert", "compose"]}, "matrix": MAT, "points": PTS,
                  "then": MAT}, ["op", "matrix"]),
         _transform_ops),
    Tool("rotation_convert",
         "Convert a 3D rotation between representations and get all of them back: rotation matrix, "
         "head-pose euler angles {yaw_deg, pitch_deg, roll_deg} (R = Rz(roll) Ry(yaw) Rx(pitch); OpenCV camera axes "
         "x right, y down, z forward), quaternion [w, x, y, z], axis-angle (radians). Give exactly one input.",
         _schema({"matrix": MAT,
                  "euler": {"type": "object", "properties": {"yaw_deg": NUM, "pitch_deg": NUM, "roll_deg": NUM},
                            "required": ["yaw_deg", "pitch_deg", "roll_deg"], "additionalProperties": False},
                  "quaternion": VEC, "axis_angle": VEC}, []),
         _rotation_convert),
    Tool("project_points",
         "Pinhole projection of 3D points to pixels: u = fx X/Z + cx, v = fy Y/Z + cy, after optional "
         "world-to-camera rotation (3x3) and translation. Points behind the camera are flagged.",
         _schema({"points_3d": PTS, "camera": INTRINSICS, "rotation": MAT, "translation": VEC}, ["points_3d", "camera"]),
         _project),
    Tool("unproject_points",
         "Pixels plus depth (Z along the optical axis, one value or one per pixel) to 3D camera coordinates.",
         _schema({"pixels": PTS, "depth": {"anyOf": [NUM, VEC]}, "camera": INTRINSICS}, ["pixels", "depth", "camera"]),
         _unproject),
    Tool("reprojection_error",
         "How far projected 3D points land from observed 2D points, in pixels (RMSE, max, per point). "
         "The standard check for a 3D reconstruction or pose.",
         _schema({"points_3d": PTS, "points_2d": PTS, "camera": INTRINSICS, "rotation": MAT, "translation": VEC},
                 ["points_3d", "points_2d", "camera"]),
         _reproj),
    Tool("estimate_head_pose",
         "Head pose (yaw, pitch, roll in degrees, rotation, translation) from 2D face landmarks with PnP. "
         "Default model: 5 landmarks in the order left eye, right eye, nose tip, left mouth corner, right mouth corner "
         "(image left/right), matched to an approximate generic 3D face. Returns the reprojection error.",
         _schema({"landmarks_2d": PTS, "camera": INTRINSICS, "model_points_3d": PTS}, ["landmarks_2d", "camera"]),
         _head_pose),
    Tool("mesh_analyze",
         "Analyse a triangle mesh: surface area, signed volume (closed meshes), edge and face statistics, bounding box, "
         "and validity (degenerate faces, boundary and non-manifold edges, inconsistent winding).",
         _schema({"vertices": PTS, "faces": {"type": "array", "items": {"type": "array", "items": {"type": "integer"},
                                                                      "minItems": 3, "maxItems": 3}}},
                 ["vertices", "faces"]),
         lambda vertices, faces: mesh.analyze(vertices, faces)),
    Tool("barycentric",
         "Barycentric coordinates of a point in a 2D or 3D triangle, whether it is inside, and its distance to the triangle's plane.",
         _schema({"point": VEC, "triangle": PTS}, ["point", "triangle"]),
         lambda point, triangle: mesh.barycentric(point, triangle)),
    Tool("landmark_metrics",
         "Measurements on 5 face landmarks (left eye, right eye, nose, left mouth, right mouth): inter-ocular distance, "
         "roll from the eye line, symmetry error, nose offset (a yaw cue), and NME against optional reference landmarks.",
         _schema({"landmarks": PTS, "reference": PTS}, ["landmarks"]),
         lambda landmarks, reference=None: face_metrics.landmark_metrics(landmarks, reference)),
]

def _face_object_map(image_path, time_s=None, face=0, out_dir=None):
    from .face_object_tools import face_object_map
    return face_object_map(image_path, time_s, face, out_dir)


def _compare_face_objects(reference_path, target_path, target_time_s=None, reference_time_s=None):
    from .face_object_tools import compare_face_objects
    return compare_face_objects(reference_path, target_path, target_time_s, reference_time_s)


PATH = {"type": "string", "description": "image or video path (absolute, or relative to the project folder)"}
TOOLS += [
    Tool("face_object_map",
         "Map every facial component of a face in an image (or a video frame via time_s) as its own object: eyes, "
         "eyelids, iris/pupil (estimated), brows, nose bridge/tip/nostrils, lips, mouth opening, cheeks, forehead, "
         "hairline, jaw, ears (estimated), hair (separate two-layer shell) and neck. Returns per-object 2D stats and "
         "3D head-frame coordinates (mm), spatial relations, head pose, and a supervision report; writes overlay.png, "
         "depth.png, an OBJ mesh and the full JSON. Open overlay_png to review the mapping visually. Slow (loads models).",
         _schema({"image_path": PATH, "time_s": NUM, "face": {"type": "integer", "minimum": 0},
                  "out_dir": {"type": "string"}}, ["image_path"]),
         _face_object_map),
    Tool("compare_face_objects",
         "Compare two faces object by object (e.g. a reference photo vs a video frame, or an original vs a swapped "
         "frame): per-object shape difference after similarity alignment (mm), size ratios, the transform mapping "
         "each target object onto the reference, and relation differences (e.g. hairline height, mouth opening).",
         _schema({"reference_path": PATH, "target_path": PATH, "target_time_s": NUM, "reference_time_s": NUM},
                 ["reference_path", "target_path"]),
         _compare_face_objects),
]

REGISTRY = {t.name: t for t in TOOLS}


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def call_tool(name: str, arguments: dict | None) -> dict:
    """Run a tool. Never raises for bad input: returns {"error": message}."""
    tool = REGISTRY.get(name)
    if tool is None:
        return {"error": f"unknown tool {name!r}; available: {sorted(REGISTRY)}"}
    args = arguments or {}
    if not isinstance(args, dict):
        return {"error": "arguments must be a JSON object"}
    allowed = set(tool.schema["properties"])
    unknown = set(args) - allowed
    if unknown:
        return {"error": f"unknown argument(s) {sorted(unknown)}; allowed: {sorted(allowed)}"}
    missing = [k for k in tool.schema["required"] if k not in args]
    if missing:
        return {"error": f"missing required argument(s) {missing}"}
    try:
        return _jsonable(tool.fn(**args))
    except MathInputError as e:
        return {"error": str(e)}
    except (ValueError, TypeError, np.linalg.LinAlgError) as e:
        return {"error": f"{type(e).__name__}: {e}"}


def call_tool_json(name: str, arguments: dict | None) -> str:
    return json.dumps(call_tool(name, arguments))
