"""Service tests: planner, options, input checks, job lifecycle and the HTTP API (fake runner, no models)."""

import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from genjutsu_swap.service.assistant import TOOL_SPECS, Assistant, plan
from genjutsu_swap.service.jobs import JobManager, Upload
from genjutsu_swap.service.media import InputError, probe_video
from genjutsu_swap.service.presets import SwapOptions, build_cli_args

ROOT = Path(__file__).resolve().parents[1]
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")


def _video(path: Path, frames: int = 10, audio: bool = True) -> Path:
    vw = cv2.VideoWriter(str(path.with_suffix(".raw.mp4")), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for i in range(frames):
        vw.write(np.full((48, 64, 3), i * 20 % 255, np.uint8))
    vw.release()
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(path.with_suffix(".raw.mp4"))]
    if audio:
        cmd += ["-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-shortest", "-c:a", "aac"]
    subprocess.run(cmd + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def _wait(jobs: JobManager, job_id: str, timeout: float = 10.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = jobs.get(job_id).public()
        if st["status"] not in ("queued", "running"):
            return st
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_plan_reads_common_requests():
    p = plan("Replace the man at 3.5 seconds with my reference, clean-shaven, keep the earring, red polo")
    assert p.options["target_seconds"] == 3.5
    assert p.options["remove_beard"] is True
    assert p.options["remove_earrings"] is False
    assert p.options["match_appearance"] is True
    assert plan("quick preview, first 20 frames").options == {"preset": "fast", "max_frames": 20}
    assert plan("swap him from 0:12").options["target_seconds"] == 12.0
    assert plan("keep his beard").options["remove_beard"] is False


def test_options_reject_unknown_and_bad_values():
    with pytest.raises(InputError):
        SwapOptions.from_dict({"colour": "red"})
    with pytest.raises(InputError):
        SwapOptions.from_dict({"execution": "cuda"})
    assert SwapOptions.from_dict({}).preset == "quality"


def test_quality_preset_cli_args(tmp_path):
    args = build_cli_args(SwapOptions(), Path("r.png"), Path("v.mp4"), Path("o.mp4"), Path("q.json"), ROOT)
    for flag in ("--pixel-boost", "--no-restore", "--shave", "--keep-mouth", "--remove-earrings"):
        assert flag in args
    with pytest.raises(InputError):
        build_cli_args(SwapOptions(masks_dir="/etc"), Path("r"), Path("v"), Path("o"), Path("q"), ROOT)


@needs_ffmpeg
def test_probe_video_reads_metadata(tmp_path):
    info = probe_video(_video(tmp_path / "a.mp4", frames=10))
    assert (info.width, info.height) == (64, 48)
    assert abs(info.fps - 25) < 0.01 and info.has_audio
    with pytest.raises(InputError):
        probe_video(tmp_path / "a.txt")


def _fake_runner(job):
    """Stands in for the pipeline; max_frames=99 makes it fail like a crashed CLI."""
    time.sleep(0.05)
    job.frames_done = job.frames_total
    job.summary = {"faces_swapped": 3, "frames": job.frames_total}
    if job.options.get("max_frames") == 99:
        raise RuntimeError("pipeline exited with code 1")


def _upload(jobs: JobManager, tmp_path: Path) -> str:
    uid, d = jobs.new_upload_dir()
    jobs.register_upload(Upload(upload_id=uid, reference=str(d / "r.png"), video=str(d / "v.mp4"),
                                video_info={"frames": 10, "width": 64, "height": 48, "fps": 25.0, "duration": 0.4,
                                            "has_audio": False},
                                reference_info={"faces": 1, "warnings": []}))
    return uid


def test_job_lifecycle_and_failure(tmp_path):
    jobs = JobManager(tmp_path / "svc", ROOT, runner=_fake_runner)
    uid = _upload(jobs, tmp_path)
    ok = _wait(jobs, jobs.submit(uid, SwapOptions()).job_id)
    assert ok["status"] == "succeeded" and ok["progress"] == 1.0
    bad = _wait(jobs, jobs.submit(uid, SwapOptions(max_frames=99)).job_id)
    assert bad["status"] == "failed" and "code 1" in bad["error"]
    with pytest.raises(InputError):
        jobs.submit("nope", SwapOptions())
    # state survives a restart
    again = JobManager(tmp_path / "svc", ROOT, runner=_fake_runner)
    assert again.get(ok["job_id"]).status == "succeeded"


def test_assistant_plans_validates_and_starts(tmp_path):
    jobs = JobManager(tmp_path / "svc", ROOT, runner=_fake_runner)
    uid = _upload(jobs, tmp_path)
    a = Assistant(jobs)
    r = a.handle("replace the man at 2 seconds, no beard", upload_id=uid)
    assert [s["tool"] for s in r["steps"]] == ["validate_inputs", "start_faceswap"]
    assert r["steps"][1]["arguments"]["target_seconds"] == 2.0
    assert "no audio" in r["reply"]
    _wait(jobs, r["job_id"])
    s = a.handle("status?", job_id=r["job_id"])
    assert "done" in s["reply"]
    assert {t["function"]["name"] for t in TOOL_SPECS} == {"validate_inputs", "start_faceswap", "get_job_status",
                                                           "get_job_result"}
    assert a.call("get_job_status", {"job_id": r["job_id"]})["status"] == "succeeded"


@needs_ffmpeg
def test_http_api_end_to_end_with_fake_runner(tmp_path):
    from fastapi.testclient import TestClient

    from genjutsu_swap.service.api import create_app

    def runner(job):
        d = tmp_path / "svc" / "jobs" / job.job_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "result.mp4").write_bytes(b"\x00" * 16)
        job.output = str(d / "result.mp4")
        job.summary = {"faces_swapped": 1}

    app = create_app(tmp_path / "svc", ROOT, detector_factory=None, runner=runner)
    c = TestClient(app)
    vid = _video(tmp_path / "in.mp4")
    ok, png = cv2.imencode(".png", np.full((32, 32, 3), 128, np.uint8))
    r = c.post("/api/faceswap/upload", files={"reference": ("ref.png", png.tobytes(), "image/png"),
                                              "video": ("in.mp4", vid.read_bytes(), "video/mp4")})
    assert r.status_code == 200, r.text
    uid = r.json()["upload_id"]
    assert r.json()["video"]["fps"] == 25.0
    bad = c.post("/api/faceswap/upload", files={"reference": ("ref.txt", b"x", "text/plain"),
                                                "video": ("in.mp4", b"x", "video/mp4")})
    assert bad.status_code == 422
    job = c.post("/api/faceswap/process", json={"upload_id": uid, "options": {"preset": "fast"}}).json()
    _wait(app.state.jobs, job["job_id"])
    assert c.get(f"/api/faceswap/status/{job['job_id']}").json()["status"] == "succeeded"
    res = c.get(f"/api/faceswap/result/{job['job_id']}")
    assert res.status_code == 200 and res.headers["content-type"] == "video/mp4"
    assert c.get("/api/faceswap/status/unknown").status_code == 404
    assert c.post("/api/faceswap/process", json={"upload_id": uid, "options": {"x": 1}}).status_code == 422
