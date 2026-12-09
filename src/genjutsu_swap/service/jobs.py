"""Uploads and background face-swap jobs.

Each job runs the real pipeline (python -m genjutsu_swap.cli) in a child process, one job at a time
(a 1080p swap uses most of a 16 GB machine). Progress is read from the CLI's "frame N/M" output.
State is kept in memory and mirrored to <root>/jobs/<id>/job.json, so a restart still knows finished jobs.
The finished MP4 is tagged as synthetic (metadata comment) with ffmpeg stream copy; audio is kept.
"""

from __future__ import annotations

import json
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .media import InputError
from .presets import SwapOptions, build_cli_args

SYNTHETIC_NOTE = "AI-generated: face replaced by genjutsu-swap"
_PROGRESS = re.compile(r"frame (\d+)/(\d+|\?)")


@dataclass
class Upload:
    upload_id: str
    reference: str
    video: str
    video_info: dict
    reference_info: dict
    created: float = field(default_factory=time.time)


@dataclass
class Job:
    job_id: str
    upload_id: str
    options: dict
    status: str = "queued"          # queued | running | succeeded | failed | cancelled
    progress: float = 0.0           # 0..1
    frames_done: int = 0
    frames_total: int = 0
    message: str = ""
    error: str | None = None
    summary: dict | None = None
    output: str | None = None
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None

    def public(self) -> dict:
        d = asdict(self)
        d.pop("output", None)
        d["elapsed_s"] = round((self.finished or time.time()) - self.started, 1) if self.started else None
        return d


class JobManager:
    def __init__(self, root: Path, project_root: Path, python: str | None = None, runner=None):
        self.root = Path(root)
        self.project_root = Path(project_root)
        self.python = python or sys.executable
        self.uploads: dict[str, Upload] = {}
        self.jobs: dict[str, Job] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue[str] = queue.Queue()
        self._runner = runner or self._run_cli          # injectable for tests
        (self.root / "uploads").mkdir(parents=True, exist_ok=True)
        (self.root / "jobs").mkdir(parents=True, exist_ok=True)
        self._load()
        threading.Thread(target=self._worker, daemon=True, name="faceswap-worker").start()

    # ---- persistence -------------------------------------------------------------------------------------
    def _load(self) -> None:
        for f in (self.root / "uploads").glob("*/upload.json"):
            try:
                u = Upload(**json.loads(f.read_text()))
                self.uploads[u.upload_id] = u
            except (TypeError, ValueError):
                continue
        for f in (self.root / "jobs").glob("*/job.json"):
            try:
                j = Job(**json.loads(f.read_text()))
            except (TypeError, ValueError):
                continue
            if j.status in ("queued", "running"):          # interrupted by a restart
                j.status, j.error = "failed", "the service restarted while this job was running"
            self.jobs[j.job_id] = j

    def _save_job(self, job: Job) -> None:
        d = self.root / "jobs" / job.job_id
        d.mkdir(parents=True, exist_ok=True)
        (d / "job.json").write_text(json.dumps(asdict(job), indent=1))

    # ---- uploads -----------------------------------------------------------------------------------------
    def new_upload_dir(self) -> tuple[str, Path]:
        uid = uuid.uuid4().hex[:12]
        d = self.root / "uploads" / uid
        d.mkdir(parents=True)
        return uid, d

    def register_upload(self, upload: Upload) -> Upload:
        (self.root / "uploads" / upload.upload_id / "upload.json").write_text(json.dumps(asdict(upload), indent=1))
        self.uploads[upload.upload_id] = upload
        return upload

    # ---- jobs --------------------------------------------------------------------------------------------
    def submit(self, upload_id: str, options: SwapOptions) -> Job:
        if upload_id not in self.uploads:
            raise InputError(f"unknown upload_id {upload_id!r}")
        job = Job(job_id=uuid.uuid4().hex[:12], upload_id=upload_id, options=options.as_dict(),
                  frames_total=int(self.uploads[upload_id].video_info.get("frames", 0)), message="waiting in queue")
        with self._lock:
            self.jobs[job.job_id] = job
        self._save_job(job)
        self._queue.put(job.job_id)
        return job

    def get(self, job_id: str) -> Job:
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return job

    def cancel(self, job_id: str) -> Job:
        job = self.get(job_id)
        if job.status in ("queued", "running"):
            job.status, job.message, job.finished = "cancelled", "cancelled by request", time.time()
            proc = self._procs.get(job_id)
            if proc is not None and proc.poll() is None:
                proc.terminate()
            self._save_job(job)
        return job

    def cleanup(self, max_age_hours: float = 24.0) -> int:
        """Delete uploads and finished jobs older than max_age_hours. Returns the number removed."""
        cutoff = time.time() - max_age_hours * 3600
        removed = 0
        for jid, job in list(self.jobs.items()):
            if job.status not in ("queued", "running") and (job.finished or job.created) < cutoff:
                shutil.rmtree(self.root / "jobs" / jid, ignore_errors=True)
                self.jobs.pop(jid, None)
                removed += 1
        busy = {j.upload_id for j in self.jobs.values() if j.status in ("queued", "running")}
        for uid, up in list(self.uploads.items()):
            if uid not in busy and up.created < cutoff:
                shutil.rmtree(self.root / "uploads" / uid, ignore_errors=True)
                self.uploads.pop(uid, None)
                removed += 1
        return removed

    def _worker(self) -> None:
        while True:
            job_id = self._queue.get()
            job = self.jobs.get(job_id)
            if job is None or job.status != "queued":
                continue
            job.status, job.started, job.message = "running", time.time(), "processing frames"
            self._save_job(job)
            try:
                self._runner(job)
                if job.status == "running":
                    job.status, job.progress, job.message = "succeeded", 1.0, "done"
            except Exception as e:  # noqa: BLE001 - any failure must end in a failed job, not a dead worker
                if job.status == "running":
                    job.status, job.error, job.message = "failed", str(e)[:2000], "failed"
            job.finished = time.time()
            self._save_job(job)

    def _run_cli(self, job: Job) -> None:
        up = self.uploads[job.upload_id]
        d = self.root / "jobs" / job.job_id
        d.mkdir(parents=True, exist_ok=True)
        raw, qc, final = d / "swapped_raw.mp4", d / "qc.json", d / "result.mp4"
        opts = SwapOptions.from_dict(job.options)
        cmd = [self.python, "-m", "genjutsu_swap.cli"] + build_cli_args(
            opts, Path(up.reference), Path(up.video), raw, qc, self.project_root)
        if shutil.which("caffeinate"):
            # macOS: keep the machine awake while the job runs (a sleeping Mac made a 15 min job take 2.5 h).
            cmd = ["caffeinate", "-i"] + cmd
        log = open(d / "run.log", "w")
        proc = subprocess.Popen(cmd, cwd=self.project_root, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, bufsize=1, env=_child_env(self.project_root))
        self._procs[job.job_id] = proc
        stdout_chunks: list[str] = []
        t = threading.Thread(target=lambda: stdout_chunks.append(proc.stdout.read()), daemon=True)
        t.start()
        buf = ""
        while True:
            ch = proc.stderr.read(1)
            if not ch:
                break
            log.write(ch)
            buf += ch
            if ch in "\r\n":
                m = _PROGRESS.search(buf)
                if m:
                    job.frames_done = int(m.group(1))
                    if m.group(2) != "?":
                        job.frames_total = int(m.group(2))
                    if job.frames_total:
                        job.progress = round(min(0.99, job.frames_done / job.frames_total), 4)
                    job.message = f"frame {job.frames_done}/{job.frames_total or '?'}"
                buf = ""
        proc.wait()
        t.join(timeout=5)
        log.close()
        self._procs.pop(job.job_id, None)
        if job.status == "cancelled":
            return
        if proc.returncode != 0 or not raw.exists():
            tail = (d / "run.log").read_text(errors="replace")[-1500:]
            raise RuntimeError(f"pipeline exited with code {proc.returncode}: {tail}")
        try:
            job.summary = json.loads("".join(stdout_chunks) or "{}")
        except ValueError:
            job.summary = None
        if not job.summary or int(job.summary.get("faces_swapped", 0)) == 0:
            raise RuntimeError("no face was swapped; check the reference face and target_seconds")
        tag_synthetic(raw, final)
        raw.unlink(missing_ok=True)
        job.output = str(final)


def _child_env(project_root: Path) -> dict:
    import os

    env = dict(os.environ)
    src = str(project_root / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def tag_synthetic(src: Path, dst: Path) -> None:
    """Copy streams unchanged and add a metadata note that the video is synthetic."""
    if shutil.which("ffmpeg") is None:
        shutil.copyfile(src, dst)
        return
    r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-map", "0", "-c", "copy",
                        "-metadata", f"comment={SYNTHETIC_NOTE}", "-movflags", "+faststart", str(dst)],
                       capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        shutil.copyfile(src, dst)
