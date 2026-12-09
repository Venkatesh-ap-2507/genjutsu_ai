"""Orchestration layer: understand a face-swap request, validate, start the job, report status.

User request -> Assistant (planner) -> tools (validate_inputs, start_faceswap, get_job_status, get_job_result)
-> JobManager -> pipeline (vision models) -> video.

The planner here is rule-based (no external LLM, by decision on 08/12/2026). The tools are described with
JSON schemas in the common function-calling format (TOOL_SPECS), so an LLM can be put in front of the same
tools later without changing them: it would choose the tool calls that plan() makes here. The vision
models do all pixel work; the planner only picks options and reports.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .jobs import JobManager
from .media import InputError
from .presets import SwapOptions

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "validate_inputs",
        "description": "Check an upload: video metadata (fps, resolution, duration, audio) and that the reference "
                       "image shows a face. Returns the facts and any warnings.",
        "parameters": {"type": "object", "properties": {"upload_id": {"type": "string"}},
                       "required": ["upload_id"]}}},
    {"type": "function", "function": {
        "name": "start_faceswap",
        "description": "Start a background job that replaces the target person's face in the uploaded video with "
                       "the reference face. Returns job_id.",
        "parameters": {"type": "object", "properties": {
            "upload_id": {"type": "string"},
            "options": {"type": "object", "properties": {
                "preset": {"type": "string", "enum": ["quality", "fast"]},
                "target_seconds": {"type": "number", "description": "time where the person to replace has the "
                                                                    "largest face"},
                "remove_beard": {"type": "boolean"}, "remove_earrings": {"type": "boolean"},
                "keep_mouth": {"type": "boolean"}, "match_appearance": {"type": "boolean"},
                "swap_hard_poses": {"type": "boolean"},
                "execution": {"type": "string", "enum": ["cpu", "coreml"]},
                "masks_dir": {"type": "string"}, "max_frames": {"type": "integer"}}}},
            "required": ["upload_id"]}}},
    {"type": "function", "function": {
        "name": "get_job_status",
        "description": "Status, progress (0..1) and message of a job.",
        "parameters": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]}}},
    {"type": "function", "function": {
        "name": "get_job_result",
        "description": "Download URL and quality summary of a finished job.",
        "parameters": {"type": "object", "properties": {"job_id": {"type": "string"}}, "required": ["job_id"]}}},
]

_NUM = r"(\d+(?:\.\d+)?)"


@dataclass
class Plan:
    options: dict
    notes: list[str] = field(default_factory=list)


def plan(text: str) -> Plan:
    """Turn a plain-language request into job options. Unknown wording keeps the safe defaults."""
    t = " " + (text or "").lower() + " "
    o: dict = {}
    notes: list[str] = []
    if re.search(r"\b(fast|quick|draft|preview)\b", t):
        o["preset"] = "fast"
        notes.append("fast preset: 256 px swap with the GFPGAN restorer")
    if re.search(r"\b(keep|leave)\b[^.]*\bbeard\b|\bwith (a |the )?beard\b", t):
        o["remove_beard"] = False
        notes.append("the actor's beard is kept")
    elif re.search(r"\b(no|remove|without|clean[- ]?shaven|shave)\b[^.]*\bbeard\b|\bclean[- ]?shaven\b", t):
        o["remove_beard"] = True
    if re.search(r"\bkeep\b[^.]*\bearring", t):
        o["remove_earrings"] = False
        notes.append("earrings are kept")
    if re.search(r"\b(shirt|polo|clothes|outfit|hair colou?r|skin tone|appearance)\b", t):
        o["match_appearance"] = True
        notes.append("shirt and hair colour and skin tone are matched to the reference")
    if re.search(r"\b(coreml|gpu|neural engine)\b", t):
        o["execution"] = "coreml"
    m = re.search(r"\b(?:at|from|around)\s+" + _NUM + r"\s*(?:s|sec|secs|seconds)\b", t) or \
        re.search(r"\b(\d{1,2}):(\d{2})\b", t)
    if m:
        secs = float(m.group(1)) * 60 + float(m.group(2)) if m.lastindex == 2 else float(m.group(1))
        o["target_seconds"] = secs
        notes.append(f"the person to replace is taken from {secs:g} s into the video")
    m = re.search(r"\bfirst\s+(\d+)\s+frames\b", t)
    if m:
        o["max_frames"] = int(m.group(1))
        notes.append(f"test run: first {m.group(1)} frames only")
    return Plan(options=o, notes=notes)


class Assistant:
    def __init__(self, jobs: JobManager):
        self.jobs = jobs

    # ---- tools (the same functions an LLM would call) ----------------------------------------------------
    def validate_inputs(self, upload_id: str) -> dict:
        up = self.jobs.uploads.get(upload_id)
        if up is None:
            raise InputError(f"unknown upload_id {upload_id!r}")
        warnings = list(up.reference_info.get("warnings", []))
        if not up.video_info.get("has_audio"):
            warnings.append("the video has no audio track")
        return {"upload_id": upload_id, "video": up.video_info, "reference": up.reference_info, "warnings": warnings}

    def start_faceswap(self, upload_id: str, options: dict | None = None) -> dict:
        job = self.jobs.submit(upload_id, SwapOptions.from_dict(options))
        return {"job_id": job.job_id, "status": job.status}

    def get_job_status(self, job_id: str) -> dict:
        return self.jobs.get(job_id).public()

    def get_job_result(self, job_id: str) -> dict:
        job = self.jobs.get(job_id)
        if job.status != "succeeded":
            return {"job_id": job_id, "status": job.status, "ready": False, "error": job.error}
        s = job.summary or {}
        return {"job_id": job_id, "ready": True, "download": f"/api/faceswap/result/{job_id}",
                "faces_swapped": s.get("faces_swapped"), "frames": s.get("frames"),
                "identity_similarity_mean": s.get("identity_similarity_mean"),
                "faces_reverted_by_supervisor": s.get("faces_reverted_by_supervisor"),
                "audio_copied": s.get("audio_copied")}

    def call(self, name: str, arguments: dict) -> dict:
        """Run one tool by name (the entry point for an LLM's function call)."""
        tools = {"validate_inputs": self.validate_inputs, "start_faceswap": self.start_faceswap,
                 "get_job_status": self.get_job_status, "get_job_result": self.get_job_result}
        if name not in tools:
            raise InputError(f"unknown tool {name!r}")
        return tools[name](**(arguments or {}))

    # ---- the rule-based planner driving those tools ------------------------------------------------------
    def handle(self, message: str, upload_id: str | None = None, job_id: str | None = None) -> dict:
        steps: list[dict] = []
        t = (message or "").lower()
        if job_id and re.search(r"\b(status|progress|done|ready|result|how long|finished)\b|^\s*\?\s*$", t or "?"):
            status = self.get_job_status(job_id)
            steps.append({"tool": "get_job_status", "result": status})
            if status["status"] == "succeeded":
                res = self.get_job_result(job_id)
                steps.append({"tool": "get_job_result", "result": res})
                return {"reply": f"Job {job_id} is done: {res['faces_swapped']} faces swapped. Download: "
                                 f"{res['download']}", "steps": steps}
            if status["status"] == "failed":
                return {"reply": f"Job {job_id} failed: {status['error']}", "steps": steps}
            return {"reply": f"Job {job_id} is {status['status']} ({status['message']}, "
                             f"{round(100 * status['progress'])}%).", "steps": steps}
        if not upload_id:
            return {"reply": "Upload a reference image and a video first (POST /api/faceswap/upload), then send "
                             "the request with its upload_id.", "steps": steps}
        check = self.validate_inputs(upload_id)
        steps.append({"tool": "validate_inputs", "result": check})
        p = plan(message)
        started = self.start_faceswap(upload_id, p.options)
        steps.append({"tool": "start_faceswap", "arguments": p.options, "result": started})
        v = check["video"]
        notes = "; ".join(p.notes) if p.notes else "quality preset with default options"
        warn = (" Warnings: " + "; ".join(check["warnings"]) + ".") if check["warnings"] else ""
        return {"reply": f"Started job {started['job_id']} on a {v['width']}x{v['height']} video, {v['fps']:g} fps, "
                         f"{v['duration']:g} s ({notes}).{warn} Ask for its status with job_id "
                         f"{started['job_id']}.", "steps": steps, "job_id": started["job_id"]}
