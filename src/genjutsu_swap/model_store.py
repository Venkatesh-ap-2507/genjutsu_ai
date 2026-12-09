"""Find or download insightface model packs under the project's models folder."""

from __future__ import annotations

from pathlib import Path


def ensure_pack(models_dir: str | Path = "models", pack: str = "buffalo_l") -> Path:
    """Return the folder holding the pack's .onnx files, downloading it if missing.

    insightface downloads to <root>/models/<pack>. With models_dir named
    "models" (the default) the pack lands in <models_dir>/<pack>; otherwise in
    <models_dir>/models/<pack>. buffalo_l is about 280 MB and is licensed for
    non-commercial research use only.
    """
    models_dir = Path(models_dir).resolve()
    for candidate in (models_dir / pack, models_dir / "models" / pack):
        if candidate.is_dir() and any(candidate.glob("*.onnx")):
            return candidate

    from insightface.utils.storage import ensure_available

    models_dir.mkdir(parents=True, exist_ok=True)
    root = models_dir.parent if models_dir.name == "models" else models_dir
    return Path(ensure_available("models", pack, root=str(root)))
