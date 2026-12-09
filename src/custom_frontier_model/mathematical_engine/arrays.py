"""Turn JSON-ish inputs into validated numpy arrays."""

from __future__ import annotations

from typing import Any

import numpy as np

from .errors import MathInputError


def as_array(x: Any, name: str, shape: tuple = (), min_rows: int = 0) -> np.ndarray:
    """shape uses None for any size, e.g. (None, 2) for N x 2 points."""
    try:
        arr = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as e:
        raise MathInputError(f"{name} must be numbers, got {type(x).__name__}") from e
    if shape:
        if arr.ndim != len(shape) or any(s is not None and a != s for a, s in zip(arr.shape, shape)):
            want = " x ".join("N" if s is None else str(s) for s in shape)
            raise MathInputError(f"{name} must have shape {want}, got {' x '.join(map(str, arr.shape)) or 'scalar'}")
    if min_rows and arr.shape[0] < min_rows:
        raise MathInputError(f"{name} needs at least {min_rows} rows, got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise MathInputError(f"{name} contains NaN or infinity")
    return arr


def points(x: Any, name: str, dims: tuple[int, ...] = (2, 3), min_rows: int = 1) -> np.ndarray:
    arr = as_array(x, name)
    if arr.ndim != 2 or arr.shape[1] not in dims:
        raise MathInputError(f"{name} must be a list of {' or '.join(map(str, dims))}D points (N x D), got shape {arr.shape}")
    if arr.shape[0] < min_rows:
        raise MathInputError(f"{name} needs at least {min_rows} points, got {arr.shape[0]}")
    return arr
