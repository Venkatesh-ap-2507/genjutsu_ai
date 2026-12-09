"""Tests for the face-maths engine, its MCP server and the OpenRouter tool loop.

Every numeric tool is checked against a case with a known answer.
"""

import io
import json
import subprocess
import sys

import numpy as np
import pytest

from custom_frontier_model.mathematical_engine import REGISTRY, call_tool
from custom_frontier_model.mathematical_engine import mcp_server, rotations, transforms
from custom_frontier_model.mathematical_engine.pose import GENERIC_FACE_5
from custom_frontier_model.inference import openrouter_agent

CAM = {"fx": 600.0, "fy": 600.0, "cx": 320.0, "cy": 240.0}


def ok(name, **args):
    out = call_tool(name, args)
    assert "error" not in out, out
    return out


# ---- vectors and matrices -------------------------------------------------------------------

def test_vector_ops_known_values():
    assert ok("vector_ops", op="dot", a=[1, 2, 3], b=[4, 5, 6])["result"] == 32
    assert ok("vector_ops", op="norm", a=[3, 4])["result"] == pytest.approx(5)
    assert ok("vector_ops", op="cosine_similarity", a=[1, 0], b=[0, 1])["result"] == pytest.approx(0)
    assert ok("vector_ops", op="angle_deg", a=[1, 0], b=[1, 1])["result"] == pytest.approx(45)
    assert ok("vector_ops", op="cross", a=[1, 0, 0], b=[0, 1, 0])["result"] == pytest.approx([0, 0, 1])
    cmp = ok("vector_ops", op="compare", a=[1, 1], b=[2, 2])
    assert cmp["cosine_similarity"] == pytest.approx(1) and cmp["distance"] == pytest.approx(np.sqrt(2))


def test_vector_ops_rejects_mismatched_and_zero():
    assert "error" in call_tool("vector_ops", {"op": "dot", "a": [1, 2], "b": [1, 2, 3]})
    assert "error" in call_tool("vector_ops", {"op": "normalize", "a": [0, 0, 0]})


def test_matrix_ops_with_checks():
    A = [[4, 7], [2, 6]]
    inv = ok("matrix_ops", op="inverse", a=A)
    assert np.allclose(np.array(A) @ np.array(inv["result"]), np.eye(2))
    assert inv["checks"]["identity_error"] < 1e-12
    assert ok("matrix_ops", op="determinant", a=A)["result"] == pytest.approx(10)
    sol = ok("matrix_ops", op="solve", a=A, b=[1, 2])
    assert sol["checks"]["residual"] < 1e-12
    assert np.array(ok("matrix_ops", op="multiply", a=[[1, 2, 3]], b=[[1], [1], [1]])["result"]).tolist() == [[6]]
    assert ok("matrix_ops", op="svd", a=[[1, 2], [3, 4], [5, 6]])["checks"]["reconstruction_error"] < 1e-12
    assert ok("matrix_ops", op="rank", a=[[1, 2], [2, 4]])["result"] == 1
    assert "error" in call_tool("matrix_ops", {"op": "inverse", "a": [[1, 2], [2, 4]]})


# ---- rotations ------------------------------------------------------------------------------

# yaw = asin(-R20) lies in [-90, 90]; pitch and roll cover (-180, 180].
@pytest.mark.parametrize("yaw,pitch,roll", [(0, 0, 0), (30, -20, 10), (-75, 40, -120), (60, 170, -179)])
def test_euler_round_trip(yaw, pitch, roll):
    R = rotations.euler_to_matrix(yaw, pitch, roll)
    e = rotations.matrix_to_euler(R)
    assert np.allclose(rotations.euler_to_matrix(e["yaw_deg"], e["pitch_deg"], e["roll_deg"]), R, atol=1e-9)
    assert (e["yaw_deg"], e["pitch_deg"], e["roll_deg"]) == pytest.approx((yaw, pitch, roll), abs=1e-9)


@pytest.mark.parametrize("yaw", [90, -90])
def test_euler_gimbal_lock_rebuilds_same_matrix(yaw):
    R = rotations.euler_to_matrix(yaw, 25, 40)
    e = rotations.matrix_to_euler(R)
    assert e["yaw_deg"] == pytest.approx(yaw)
    assert np.allclose(rotations.euler_to_matrix(e["yaw_deg"], e["pitch_deg"], e["roll_deg"]), R, atol=1e-9)


def test_quaternion_and_axis_angle_round_trips():
    rng = np.random.default_rng(0)
    for _ in range(50):
        R = rotations.euler_to_matrix(*rng.uniform(-180, 180, 3) * [0.49, 1, 1])
        q = rotations.matrix_to_quaternion(R)
        assert q[0] >= 0 and np.linalg.norm(q) == pytest.approx(1)
        assert np.allclose(rotations.quaternion_to_matrix(q), R, atol=1e-9)
        assert np.allclose(rotations.axis_angle_to_matrix(rotations.matrix_to_axis_angle(R)), R, atol=1e-8)


def test_rotation_convert_tool_and_bad_matrix():
    out = ok("rotation_convert", axis_angle=[0, 0, np.pi / 2])
    assert out["euler"]["roll_deg"] == pytest.approx(90)
    assert "error" in call_tool("rotation_convert", {"matrix": [[2, 0, 0], [0, 1, 0], [0, 0, 1]]})
    assert "error" in call_tool("rotation_convert", {})


# ---- similarity transforms ------------------------------------------------------------------

def test_fit_similarity_recovers_known_2d_transform():
    src = np.array(transforms.ARCFACE_112)
    th = np.radians(17)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    dst = 2.5 * src @ R.T + [40, -12]
    out = ok("fit_similarity_transform", src=src.tolist(), dst=dst.tolist())
    assert out["scale"] == pytest.approx(2.5)
    assert out["rotation_deg"] == pytest.approx(17)
    assert out["translation"] == pytest.approx([40, -12])
    assert out["residuals"]["rmse"] < 1e-9


def test_fit_similarity_recovers_known_3d_transform():
    src = np.random.default_rng(1).normal(size=(10, 3))
    R = rotations.euler_to_matrix(20, -10, 5)
    dst = 0.7 * src @ R.T + [1, 2, 3]
    out = transforms.fit_similarity(src, dst)
    assert out["scale"] == pytest.approx(0.7)
    assert np.allclose(out["rotation_matrix"], R)
    assert out["rotation_euler"]["yaw_deg"] == pytest.approx(20)


def test_transform_ops_invert_and_compose():
    M = [[2, 0, 5], [0, 2, -3]]
    inv = ok("transform_ops", op="invert", matrix=M)
    assert inv["checks"]["identity_error"] < 1e-12
    ident = ok("transform_ops", op="compose", matrix=M, then=inv["result"])["result"]
    assert np.allclose(ident, [[1, 0, 0], [0, 1, 0]])
    assert ok("transform_ops", op="apply", matrix=M, points=[[1, 1]])["result"] == [[7, -1]]


def test_template_alignment_identity():
    out = ok("fit_similarity_transform", src=transforms.ARCFACE_112, template="arcface_112")
    assert out["scale"] == pytest.approx(1) and out["residuals"]["rmse"] < 1e-9


# ---- projection and pose --------------------------------------------------------------------

def test_project_unproject_round_trip():
    pts = [[0.1, -0.2, 2.0], [-0.3, 0.05, 1.5], [0, 0, 1]]
    proj = ok("project_points", points_3d=pts, camera=CAM)
    assert proj["pixels"][2] == pytest.approx([320, 240])
    back = ok("unproject_points", pixels=proj["pixels"], depth=proj["depth"], camera=CAM)
    assert np.allclose(back["points_3d"], pts)


def test_point_behind_camera_has_no_pixel():
    proj = ok("project_points", points_3d=[[0, 0, -1]], camera=CAM)
    assert proj["pixels"][0] is None and proj["behind_camera"][0] is True


def test_default_intrinsics_note():
    out = ok("project_points", points_3d=[[0, 0, 1]], camera={"image_size": [640, 480]})
    assert out["notes"]  # the assumed focal length is reported, not hidden


def test_head_pose_recovers_known_pose():
    R = rotations.euler_to_matrix(15, -8, 4)
    t = np.array([10.0, -5.0, 600.0])
    K = np.array([[600, 0, 320], [0, 600, 240], [0, 0, 1.0]])
    cam = GENERIC_FACE_5 @ R.T + t
    uv = (cam @ K.T)[:, :2] / cam[:, 2:]
    out = ok("estimate_head_pose", landmarks_2d=uv.tolist(), camera=CAM)
    assert (out["yaw_deg"], out["pitch_deg"], out["roll_deg"]) == pytest.approx((15, -8, 4), abs=1e-3)
    assert out["translation"] == pytest.approx(t.tolist(), abs=1e-2)
    assert out["reprojection"]["rmse_px"] < 1e-3


def test_reprojection_error_tool():
    out = ok("reprojection_error", points_3d=[[0, 0, 1]], points_2d=[[323, 244]], camera=CAM)
    assert out["rmse_px"] == pytest.approx(5)


# ---- mesh -----------------------------------------------------------------------------------

TET_V = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
TET_F = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]]  # outward winding


def test_mesh_tetrahedron():
    out = ok("mesh_analyze", vertices=TET_V, faces=TET_F)
    assert out["closed"] and out["validity"]["ok"]
    assert out["signed_volume"] == pytest.approx(1 / 6)
    assert out["surface_area"] == pytest.approx(1.5 + np.sqrt(3) / 2)
    assert out["euler_characteristic"] == 2


def test_mesh_flipped_face_and_open_mesh():
    flipped = [TET_F[0][::-1]] + TET_F[1:]
    assert ok("mesh_analyze", vertices=TET_V, faces=flipped)["validity"]["orientation_conflicts"] > 0
    open_mesh = ok("mesh_analyze", vertices=TET_V, faces=TET_F[:3])
    assert not open_mesh["closed"] and open_mesh["signed_volume"] is None
    assert open_mesh["validity"]["boundary_edges"] == 3


def test_mesh_bad_index():
    assert "error" in call_tool("mesh_analyze", {"vertices": TET_V, "faces": [[0, 1, 9]]})


def test_barycentric():
    out = ok("barycentric", point=[0.25, 0.25], triangle=[[0, 0], [1, 0], [0, 1]])
    assert out["weights"] == pytest.approx([0.5, 0.25, 0.25]) and out["inside"]
    assert not ok("barycentric", point=[1, 1], triangle=[[0, 0], [1, 0], [0, 1]])["inside"]
    d = ok("barycentric", point=[0.2, 0.2, 3], triangle=[[0, 0, 0], [1, 0, 0], [0, 1, 0]])
    assert d["distance_to_plane"] == pytest.approx(3)


# ---- landmark metrics -----------------------------------------------------------------------

def test_landmark_metrics_symmetric_face():
    lm = [[40, 50], [80, 50], [60, 70], [45, 90], [75, 90]]
    out = ok("landmark_metrics", landmarks=lm, reference=lm)
    assert out["inter_ocular_distance"] == pytest.approx(40)
    assert out["roll_from_eyes_deg"] == pytest.approx(0)
    assert out["symmetry_error_over_iod"]["mean"] == pytest.approx(0, abs=1e-12)
    assert out["nose_offset_over_iod"] == pytest.approx(0)
    assert out["vs_reference"]["nme"] == pytest.approx(0)


def test_landmark_metrics_nme_and_roll():
    lm = np.array([[40, 50], [80, 50], [60, 70], [45, 90], [75, 90]], float)
    shifted = lm + [4, 0]
    assert ok("landmark_metrics", landmarks=shifted.tolist(), reference=lm.tolist())["vs_reference"]["nme"] == pytest.approx(0.1)
    th = np.radians(10)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    rolled = (lm - lm.mean(0)) @ R.T + lm.mean(0)
    assert ok("landmark_metrics", landmarks=rolled.tolist())["roll_from_eyes_deg"] == pytest.approx(10)


# ---- tool dispatch --------------------------------------------------------------------------

def test_call_tool_errors_are_returned_not_raised():
    assert "unknown tool" in call_tool("nope", {})["error"]
    assert "error" in call_tool("vector_ops", {"op": "dot"})                  # missing a
    assert "error" in call_tool("vector_ops", {"op": "norm", "a": [1], "x": 1})  # unknown arg
    assert "error" in call_tool("project_points", {"points_3d": [[1, 2]], "camera": CAM})  # 2D given
    assert "error" in call_tool("project_points", {"points_3d": [[1, 2, 3]], "camera": {"focal": 1}})


def test_results_are_json_and_finite():
    for name, args in [("vector_ops", {"op": "compare", "a": [1, 2], "b": [2, 1]}),
                       ("mesh_analyze", {"vertices": TET_V, "faces": TET_F})]:
        json.loads(json.dumps(call_tool(name, args), allow_nan=False))


def test_every_tool_schema_is_valid_shape():
    for t in REGISTRY.values():
        assert t.schema["type"] == "object" and set(t.schema["required"]) <= set(t.schema["properties"])
        assert t.description


# ---- MCP server -----------------------------------------------------------------------------

def _rpc(lines):
    out = io.StringIO()
    mcp_server.serve(io.StringIO("".join(json.dumps(m) + "\n" if not isinstance(m, str) else m for m in lines)), out)
    return [json.loads(x) for x in out.getvalue().splitlines()]


def test_mcp_handshake_list_and_call():
    r = _rpc([
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
         "params": {"name": "vector_ops", "arguments": {"op": "norm", "a": [3, 4]}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "bogus"},
        "not json\n",
    ])
    assert [m.get("id") for m in r] == [1, 2, 3, 4, 5, None]  # the notification gets no reply
    assert r[0]["result"]["protocolVersion"] == "2025-03-26"
    assert r[0]["result"]["serverInfo"]["name"] == "face-math"
    assert len(r[1]["result"]["tools"]) == len(REGISTRY)
    assert json.loads(r[2]["result"]["content"][0]["text"])["result"] == pytest.approx(5)
    assert r[2]["result"]["isError"] is False and r[3]["result"]["isError"] is True
    assert r[4]["error"]["code"] == -32601 and r[5]["error"]["code"] == -32700


def test_mcp_server_runs_as_subprocess():
    msgs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"}]
    p = subprocess.run([sys.executable, "-m", "custom_frontier_model.mathematical_engine.mcp_server"],
                       input="".join(json.dumps(m) + "\n" for m in msgs), capture_output=True, text=True, timeout=60)
    replies = [json.loads(x) for x in p.stdout.splitlines()]
    assert [m["id"] for m in replies] == [1, 2] and replies[1]["result"] == {}


# ---- OpenRouter tool loop (fake transport, no network) --------------------------------------

def test_openrouter_loop_runs_tools_then_answers():
    sent = []

    def fake(body):
        sent.append(body)
        if len(sent) == 1:
            return {"choices": [{"message": {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": "vector_ops", "arguments": json.dumps({"op": "norm", "a": [3, 4]})}},
                {"id": "c2", "type": "function", "function": {"name": "vector_ops", "arguments": "{bad"}}]}}]}
        return {"choices": [{"message": {"role": "assistant", "content": "The norm is 5."}}]}

    out = openrouter_agent.run("norm of [3,4]?", "some/model", fake)
    assert out["answer"] == "The norm is 5." and out["turns"] == 2
    assert out["tool_calls"][0]["result"]["result"] == pytest.approx(5)
    assert "error" in out["tool_calls"][1]["result"]
    tool_msgs = [m for m in sent[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["c1", "c2"]
    assert len(sent[0]["tools"]) == len(REGISTRY) and sent[0]["model"] == "some/model"


def test_openrouter_loop_gives_up_after_max_turns():
    loop = {"choices": [{"message": {"role": "assistant", "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "vector_ops", "arguments": '{"op":"norm","a":[1]}'}}]}}]}
    with pytest.raises(RuntimeError):
        openrouter_agent.run("x", "m", lambda body: loop, max_turns=3)
