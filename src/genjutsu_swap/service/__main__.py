"""Start the face-swap API:  python -m genjutsu_swap.service --host 127.0.0.1 --port 8000"""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1", help="127.0.0.1 keeps the API on this machine only")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--data", type=Path, default=None, help="uploads and jobs folder (default outputs/service)")
    ap.add_argument("--cleanup-hours", type=float, default=24.0, help="delete uploads and jobs older than this")
    a = ap.parse_args()

    import uvicorn

    from .api import create_app

    project_root = Path(__file__).resolve().parents[3]
    data = a.data or project_root / "outputs" / "service"

    def detector():
        from ..detection.detector import ScrfdDetector

        return ScrfdDetector(models_dir=project_root / "models")

    app = create_app(data, project_root, detector_factory=detector)
    removed = app.state.jobs.cleanup(a.cleanup_hours)
    if removed:
        print(f"removed {removed} old uploads/jobs")
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
