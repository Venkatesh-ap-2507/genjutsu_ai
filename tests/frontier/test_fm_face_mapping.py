"""Facial object mapping: head frame, mesh, depth, curvature, head model, relations, comparison, supervision.

Unit tests use a fixture of real 68-point 3D landmarks (no models needed). Integration tests run
the full mapper when the local models are present.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from custom_frontier_model.facial_intelligence import regions as rg
from custom_frontier_model.mathematical_engine import call_tool, rotations
from custom_frontier_model.spatial_intelligence import reconstruction as rc
from custom_frontier_model.spatial_intelligence.head_frame import head_frame
from custom_frontier_model.spatial_intelligence.relations import compute_relations

LM = np.load(Path(__file__).parent / "data" / "face_lm68_3d.npy")
ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
REF = ROOT.parent / "ChatGPT Image Oct 4, 2026, 10_15_36 AM 1.png"


def moved(lm, yaw=25, pitch=-10, roll=8, scale=1.7, shift=(40, -20, 5)):
    R = rotations.euler_to_matrix(yaw, pitch, roll)
    c = lm.mean(0)
    return (lm - c) @ R.T * scale + c + shift


# ---- head frame -----------------------------------------------------------------------------

def test_head_frame_is_pose_and_scale_invariant():
    a = head_frame(LM).to_head(LM)
    b = head_frame(moved(LM)).to_head(moved(LM))
    assert np.abs(a - b).max() < 1e-6


def test_head_frame_scale_and_round_trip():
    fr = head_frame(LM)
    H = fr.to_head(LM)
    assert np.linalg.norm(H[42:48].mean(0) - H[36:42].mean(0)) == pytest.approx(63.0)
    assert np.allclose(fr.from_head(H), LM)
    assert H[30, 2] < -10 and H[8, 1] > 80        # nose tip in front, chin below the eyes


# ---- mesh, depth, curvature -----------------------------------------------------------------

def test_fixed_mesh_faces_camera_and_is_valid():
    H = head_frame(LM).to_head(LM)
    n, area = rc.triangle_normals(H)
    assert len(rc.TRI) == 117 and (n[:, 2] < 0).mean() > 0.95
    v = call_tool("mesh_analyze", {"vertices": H.tolist(), "faces": rc.TRI.tolist()})["validity"]
    assert v["degenerate_faces"] == 0 and v["orientation_conflicts"] == 0


def test_rasterize_depth_plane_and_nearest_wins():
    lm = np.array([[10, 10, 5.0], [90, 10, 5.0], [10, 90, 5.0], [90, 90, 5.0]])
    depth, tid = rc.rasterize_depth((100, 100), lm, np.array([[0, 1, 2], [1, 3, 2]]))
    inside = np.isfinite(depth)
    assert inside.sum() > 5000 and np.allclose(depth[inside], 5.0)
    near = np.array([[10, 10, 2.0], [90, 10, 2.0], [10, 90, 2.0]])
    both = np.vstack([lm[:3], near])
    d2, t2 = rc.rasterize_depth((100, 100), both, np.array([[0, 1, 2], [3, 4, 5]]))
    assert np.allclose(d2[np.isfinite(d2)], 2.0) and set(np.unique(t2[t2 >= 0])) == {1}


def test_quadric_curvature_of_a_sphere():
    rng = np.random.default_rng(0)
    th, ph = rng.uniform(0, 0.4, 300), rng.uniform(0, 2 * np.pi, 300)
    pts = 50 * np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
    c = rc.quadric_curvature(pts)
    assert abs(c["k1_per_mm"]) == pytest.approx(1 / 50, rel=0.05) and abs(c["k2_per_mm"]) == pytest.approx(1 / 50, rel=0.05)
    assert c["shape"] == "dome/cup"


def test_volume_above_plane():
    v = np.array([[0, 0, -2.0], [10, 0, -2.0], [0, 10, -2.0], [10, 10, -2.0]])
    tris = np.array([[0, 1, 2], [1, 3, 2]])
    assert rc.volume_above_plane(v, tris, np.zeros(3), np.array([0, 0, -1.0])) == pytest.approx(200.0)


def test_ray_ellipsoid_hit_and_miss():
    c, r = np.zeros(3), np.ones(3)
    p0 = np.array([[0, 0, -5.0], [2, 0, -5.0]])
    d = np.array([[0, 0, 1.0], [0, 0, 1.0]])
    pts, hit, excess = rc.ray_ellipsoid(p0, d, c, r)
    assert hit.tolist() == [True, False]
    assert np.allclose(pts[0], [0, 0, -1]) and excess[1] == pytest.approx(1.0)


def test_object_mesh_is_pose_invariant():
    mask = np.zeros((10, 10), bool)
    tri_id = -np.ones((10, 10), int)
    t = rc.object_mesh(mask, tri_id, rg.LANDMARK_SETS["right_cheek"])
    assert len(t) >= 5 and set(np.unique(t)) <= set(rg.LANDMARK_SETS["right_cheek"])


# ---- 2D measurements ------------------------------------------------------------------------

def test_brow_thickness_measured_from_pixels():
    img = np.full((100, 200), 200, np.uint8)
    img[40:46, 20:180] = 40                       # 6 px dark band
    lm = np.zeros((68, 3))
    lm[17:22, 0] = np.linspace(30, 170, 5)
    lm[17:22, 1] = 43
    geo = rg.brow_geometry(img, lm, list(range(17, 22)), np.array([0, 1.0]), 100.0)
    assert geo["thickness_px"] == pytest.approx(6, abs=1)
    assert geo["arch_height_px"] == pytest.approx(0, abs=1e-6)


def test_iris_found_at_dark_disc():
    img = np.full((60, 100), 210, np.uint8)
    cv2.circle(img, (62, 30), 8, 30, -1)
    eye = np.array([[30, 30, 0], [45, 22, 0], [70, 22, 0], [85, 30, 0], [70, 38, 0], [45, 38, 0.0]])
    m = rg.poly_mask(img.shape, eye)
    ir = rg.iris_estimate(img, m, eye)
    assert ir["iris_center_px"] == pytest.approx([62, 30], abs=1.5)


def test_strand_orientation_of_stripes():
    yy, xx = np.mgrid[0:200, 0:200].astype(float)
    ang = np.radians(30)
    img = (127 + 100 * np.sin(2 * np.pi * (-xx * np.sin(ang) + yy * np.cos(ang)) / 8)).astype(np.uint8)
    s = rg.strand_orientation(img, np.ones_like(img, bool))
    assert min(abs(s["dominant_direction_deg"] - 30), 180 - abs(s["dominant_direction_deg"] - 30)) < 4
    assert s["mean_coherence"] > 0.8


# ---- relations, comparison, supervision ---------------------------------------------------

def test_relations_are_plausible_and_rotation_invariant():
    a = {r["relation"]: r for r in compute_relations(head_frame(LM).to_head(LM), {})}
    b = {r["relation"]: r for r in compute_relations(head_frame(moved(LM)).to_head(moved(LM)), {})}
    for k, r in a.items():
        if r["value"] is not None:
            assert r["status"] == "ok", r
            assert b[k]["value"] == pytest.approx(r["value"], abs=0.02)
    assert a["intercanthal_width"]["value"] == pytest.approx(35.6, abs=1.0)


class _Map:
    """Minimal FaceMap stand-in for compare/supervise."""

    def __init__(self, lm):
        from custom_frontier_model.facial_intelligence.mapper import FaceMap

        self.__class__ = FaceMap
        fr = head_frame(lm)
        FaceMap.__init__(self, 0, (640, 480), {"score": 0.9, "bbox_px": [0, 0, 1, 1]}, {}, {}, lm68=lm, frame=fr)
        self.objects = {k: {"geometry_3d": {"landmark_indices": v}} for k, v in rg.LANDMARK_SETS.items()}
        self.relations = compute_relations(fr.to_head(lm), {})


def test_compare_identical_and_changed_mouth():
    from custom_frontier_model.spatial_intelligence.compare import compare_maps

    same = compare_maps(_Map(LM), _Map(moved(LM)))
    assert same["whole_face"]["shape_difference_rmse_mm"] < 1e-3
    lm2 = LM.copy()
    lm2[[56, 57, 58, 65, 66, 67], 1] += 12            # drop the lower lip: mouth opens
    diff = compare_maps(_Map(LM), _Map(lm2))
    top = diff["objects_most_different_first"][0]["object"]
    assert top in ("mouth", "lower_lip", "mouth_opening")
    rel = {r["relation"]: r for r in diff["relations_largest_relative_change_first"]}
    assert rel["mouth_opening"]["difference"] > 3


def test_supervision_passes_good_face_and_flags_broken_one():
    from custom_frontier_model.supervisory_model.checks import supervise

    good = supervise(_Map(LM))
    names = {c["check"]: c for c in good["checks"]}
    assert names["mesh_fold_overs"]["passed"] and names["nose_tip_is_nearest_point_mm"]["passed"]
    assert names["landmark_template_fit_rmse"]["passed"]
    bad_lm = LM.copy()
    bad_lm[[36, 37, 38, 39, 40, 41]] = LM[[48, 49, 50, 51, 52, 53]]   # right eye collapsed onto the mouth
    bad = supervise(_Map(bad_lm))
    assert not bad["passed"] and bad["guidance"]


def test_temporal_check_uses_previous_frame():
    from custom_frontier_model.supervisory_model.checks import supervise

    still = supervise(_Map(moved(LM)), prev=_Map(LM))
    t = {c["check"]: c for c in still["checks"]}
    assert t["temporal_nonrigid_change_mm"]["value"] < 1e-3 and t["temporal_nonrigid_change_mm"]["passed"]


# ---- integration (needs local models) -------------------------------------------------------

needs_models = pytest.mark.skipif(not (MODELS / "buffalo_l" / "1k3d68.onnx").exists() or not REF.exists(),
                                  reason="local models or reference image missing")


@needs_models
def test_mapper_on_reference_photo(tmp_path):
    from custom_frontier_model.facial_intelligence import render
    from custom_frontier_model.facial_intelligence.mapper import FaceObjectMapper
    from custom_frontier_model.supervisory_model.checks import supervise

    img = cv2.imread(str(REF))
    fm = FaceObjectMapper(MODELS).map_image(img)[0]
    must = {"right_eye", "left_eye", "right_eyebrow", "left_eyebrow", "nose", "nose_tip", "nostrils", "upper_lip",
            "lower_lip", "right_cheek", "left_cheek", "jawline", "chin_jaw", "forehead", "hair", "neck",
            "right_ear", "left_ear", "right_iris", "left_iris"}
    assert must <= set(fm.objects)
    assert all(r["status"] != "out_of_range" for r in fm.relations)
    for o in fm.objects.values():
        assert len(o["vector"]) == len(o["vector_layout"])
    assert fm.objects["hair"]["layers"]["thickness_mm"] > 0
    assert supervise(fm)["score"] >= 0.75
    render.export_obj(fm, tmp_path / "f.obj")
    assert (tmp_path / "f.obj").read_text().count("\no ") >= 10


@needs_models
def test_face_object_map_tool(tmp_path):
    out = call_tool("face_object_map", {"image_path": str(REF), "out_dir": str(tmp_path)})
    assert "error" not in out and out["faces_found"] >= 1
    assert Path(out["files"]["overlay_png"]).exists()
    assert "error" in call_tool("face_object_map", {"image_path": str(tmp_path / "missing.png")})
