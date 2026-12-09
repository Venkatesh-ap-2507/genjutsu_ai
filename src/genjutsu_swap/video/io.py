"""Read and write video frames with OpenCV; final encode and audio with ffmpeg."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np


def read_frames(path: str | Path) -> tuple[Iterator[np.ndarray], float, int]:
    """Return (frame iterator, fps, frame count estimate). Frames are BGR uint8."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def _iter() -> Iterator[np.ndarray]:
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
        finally:
            cap.release()

    return _iter(), fps, count


def write_video(path: str | Path, frames: Iterable[np.ndarray], fps: float) -> int:
    """Write BGR frames to a video file. Returns the number of frames written.

    With ffmpeg: frames are piped raw and stored losslessly (H.264, qp 0, 4:4:4), so the only lossy step is the
    final encode in finalize_with_ffmpeg. Without ffmpeg: OpenCV mp4v (lossy, visibly softens faces).
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return _write_video_opencv(path, frames, fps)
    proc, n = None, 0
    try:
        for frame in frames:
            if proc is None:
                h, w = frame.shape[:2]
                proc = subprocess.Popen([
                    ffmpeg, "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                    "-c:v", "libx264", "-qp", "0", "-preset", "ultrafast", "-pix_fmt", "yuv444p", str(path),
                ], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            n += 1
    finally:
        if proc is not None:
            proc.stdin.close()
            err = proc.stderr.read().decode(errors="replace")
            if proc.wait() != 0:
                raise RuntimeError(f"ffmpeg failed writing {path}: {err.strip()}")
    return n


def _write_video_opencv(path: str | Path, frames: Iterable[np.ndarray], fps: float) -> int:
    import cv2

    writer, n = None, 0
    try:
        for frame in frames:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if not writer.isOpened():
                    raise OSError(f"cannot write video: {path}")
            writer.write(frame)
            n += 1
    finally:
        if writer is not None:
            writer.release()
    return n


def finalize_with_ffmpeg(video_only: Path, audio_source: Path, output: Path, crf: int = 14) -> bool:
    """Re-encode to H.264 and copy the audio track from audio_source, if any.

    Returns False (and leaves the job to the caller) when ffmpeg is not installed.
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-i", str(video_only), "-i", str(audio_source),
        "-map", "0:v:0", "-map", "1:a?",
        "-c:v", "libx264", "-crf", str(crf), "-preset", "slow", "-tune", "film", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-shortest", "-movflags", "+faststart",
        str(output),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr.strip()}")
    return True
