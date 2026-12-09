"""Input checks for the face-swap service: video metadata (ffprobe) and a face in the reference image."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
MAX_VIDEO_SECONDS = 600.0


class InputError(ValueError):
    """An input the service cannot use; the message is safe to show to the user."""


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    frames: int
    has_audio: bool
    codec: str

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class ImageInfo:
    width: int
    height: int
    faces: int
    largest_face_px: int
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def _fps(rate: str) -> float:
    num, _, den = rate.partition("/")
    try:
        return float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe_video(path: Path) -> VideoInfo:
    """Read fps, resolution, duration, frame count and audio presence with ffprobe."""
    path = Path(path)
    if path.suffix.lower() not in VIDEO_EXTS:
        raise InputError(f"unsupported video type {path.suffix!r}; use one of {sorted(VIDEO_EXTS)}")
    if shutil.which("ffprobe") is None:
        raise InputError("ffprobe is not installed (brew install ffmpeg)")
    r = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
                       capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        raise InputError("the video could not be read (corrupt or not a video)")
    data = json.loads(r.stdout or "{}")
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    if video is None:
        raise InputError("the file has no video stream")
    fps = _fps(video.get("avg_frame_rate") or video.get("r_frame_rate") or "0/1")
    duration = float(video.get("duration") or data.get("format", {}).get("duration") or 0.0)
    frames = int(video.get("nb_frames") or round(fps * duration))
    info = VideoInfo(width=int(video.get("width", 0)), height=int(video.get("height", 0)), fps=round(fps, 3),
                     duration=round(duration, 3), frames=frames,
                     has_audio=any(s.get("codec_type") == "audio" for s in streams),
                     codec=str(video.get("codec_name", "")))
    if info.width <= 0 or info.height <= 0 or info.fps <= 0:
        raise InputError("the video has no readable resolution or frame rate")
    if info.duration > MAX_VIDEO_SECONDS:
        raise InputError(f"the video is {info.duration:.0f} s long; the limit is {MAX_VIDEO_SECONDS:.0f} s")
    return info


def check_reference_image(path: Path, detector) -> ImageInfo:
    """Decode the reference image and require exactly one clearly visible face (the largest is used)."""
    import cv2

    path = Path(path)
    if path.suffix.lower() not in IMAGE_EXTS:
        raise InputError(f"unsupported image type {path.suffix!r}; use one of {sorted(IMAGE_EXTS)}")
    img = cv2.imread(str(path))
    if img is None or img.ndim != 3:
        raise InputError("the reference image could not be decoded")
    faces = detector.detect(img) if detector is not None else []
    if detector is not None and not faces:
        raise InputError("no face was found in the reference image")
    widths = [int(f.bbox[2] - f.bbox[0]) for f in faces]
    info = ImageInfo(width=img.shape[1], height=img.shape[0], faces=len(faces),
                     largest_face_px=max(widths) if widths else 0)
    if len(faces) > 1:
        info.warnings.append(f"{len(faces)} faces found; the largest one is used as the reference")
    if widths and max(widths) < 160:
        info.warnings.append("the reference face is small (< 160 px wide); identity will be weaker")
    return info


def first_frame_faces(path: Path, detector, seconds: float = 0.0) -> int:
    """Count faces in the frame at `seconds` (to confirm the video shows someone to replace)."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return 0
    return len(detector.detect(np.ascontiguousarray(frame))) if detector is not None else 0
