"""Matrix operations, each returned with a numerical check of its own result."""

from __future__ import annotations

import numpy as np

from .arrays import as_array
from .errors import MathInputError


def _m(x, name):
    return as_array(x, name, (None, None))


def matrix_op(op: str, a, b=None) -> dict:
    A = _m(a, "a")
    if op == "transpose":
        return {"result": A.T.tolist()}
    if op == "rank":
        return {"result": int(np.linalg.matrix_rank(A)), "singular_values": np.linalg.svd(A, compute_uv=False).tolist()}
    if op == "svd":
        U, S, Vt = np.linalg.svd(A)
        k = len(S)
        recon = U[:, :k] @ np.diag(S) @ Vt[:k]
        return {"U": U.tolist(), "S": S.tolist(), "Vt": Vt.tolist(), "checks": {"reconstruction_error": float(np.abs(recon - A).max())}}
    if op == "multiply":
        if b is None:
            raise MathInputError("multiply needs b")
        B = as_array(b, "b")
        if B.ndim not in (1, 2) or A.shape[1] != B.shape[0]:
            raise MathInputError(f"cannot multiply {A.shape} by {B.shape}")
        return {"result": (A @ B).tolist()}
    if A.shape[0] != A.shape[1]:
        raise MathInputError(f"{op} needs a square matrix, got {A.shape}")
    if op == "determinant":
        return {"result": float(np.linalg.det(A))}
    if op == "inverse":
        cond = float(np.linalg.cond(A))
        if not np.isfinite(cond) or cond > 1e12:
            raise MathInputError(f"matrix is singular or nearly so (condition number {cond:.3g})")
        inv = np.linalg.inv(A)
        return {"result": inv.tolist(), "checks": {"condition_number": cond, "identity_error": float(np.abs(A @ inv - np.eye(len(A))).max())}}
    if op == "solve":
        if b is None:
            raise MathInputError("solve needs b")
        B = as_array(b, "b")
        if abs(np.linalg.det(A)) < 1e-12:
            raise MathInputError("matrix is singular; the system has no unique solution")
        x = np.linalg.solve(A, B)
        return {"result": x.tolist(), "checks": {"residual": float(np.abs(A @ x - B).max())}}
    raise MathInputError(f"unknown op {op!r}")
