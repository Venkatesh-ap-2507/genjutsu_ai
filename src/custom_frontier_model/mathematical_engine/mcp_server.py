"""MCP server (stdio) exposing the face-maths tools to Claude Code or any MCP client.

Protocol: JSON-RPC 2.0, one message per line on stdin/stdout (MCP stdio
transport). Implements initialize, ping, tools/list and tools/call. Nothing
but protocol messages is written to stdout; logs go to stderr.

Run:  ../.venv/bin/python -m custom_frontier_model.mathematical_engine.mcp_server
"""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO

from .. import __version__
from .tools import TOOLS, call_tool

SERVER_NAME = "face-math"
DEFAULT_PROTOCOL = "2025-06-18"
INSTRUCTIONS = (
    "Exact maths for face geometry: vectors and embedding similarity, matrices, 2D/3D similarity transforms and "
    "face alignment templates, rotations and head-pose angles, pinhole projection and depth, PnP head pose, "
    "triangle-mesh analysis and landmark metrics. Use these tools for every numeric result instead of computing "
    "by hand, and report the checks (residuals, reprojection error, orthogonality) they return. "
    "Conventions: OpenCV camera axes (x right, y down, z forward), angles in degrees, 5-point landmarks ordered "
    "left eye, right eye, nose tip, left mouth corner, right mouth corner (image left/right)."
)


def _result(msg_id: Any, result: dict) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "result": result}


def _error(msg_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": msg_id, "error": {"code": code, "message": message}}


def handle(message: Any) -> dict | None:
    """Handle one decoded JSON-RPC message. Returns the response, or None for notifications."""
    if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
        return _error(None, -32600, "invalid request")
    method, msg_id = message.get("method"), message.get("id")
    is_notification = "id" not in message
    params = message.get("params") or {}

    if is_notification:
        return None  # notifications/initialized, notifications/cancelled, ...
    if method == "initialize":
        return _result(msg_id, {
            "protocolVersion": params.get("protocolVersion") or DEFAULT_PROTOCOL,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": SERVER_NAME, "version": __version__},
            "instructions": INSTRUCTIONS,
        })
    if method == "ping":
        return _result(msg_id, {})
    if method == "tools/list":
        return _result(msg_id, {"tools": [{"name": t.name, "description": t.description, "inputSchema": t.schema}
                                          for t in TOOLS]})
    if method == "tools/call":
        name = params.get("name")
        if not isinstance(name, str):
            return _error(msg_id, -32602, "tools/call needs a tool name")
        out = call_tool(name, params.get("arguments"))
        return _result(msg_id, {"content": [{"type": "text", "text": json.dumps(out)}], "isError": "error" in out})
    return _error(msg_id, -32601, f"method not found: {method}")


def serve(stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            response = _error(None, -32700, "parse error")
        else:
            try:
                response = handle(message)
            except Exception as e:  # keep the server alive; report the failure to the client
                print(f"{SERVER_NAME}: internal error: {e!r}", file=sys.stderr)
                response = _error(message.get("id") if isinstance(message, dict) else None, -32603, "internal error")
        if response is not None:
            stdout.write(json.dumps(response) + "\n")
            stdout.flush()


if __name__ == "__main__":
    serve()
