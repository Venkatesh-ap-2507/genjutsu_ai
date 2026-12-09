"""Fallback: let any OpenRouter-hosted model call the face-maths tools.

Uses OpenRouter's chat-completions API with function tools. The model decides
which tool to call; this loop runs the tool locally and sends the result back,
until the model answers without a tool call.

Credentials: OPENROUTER_API_KEY from the environment (never hard-coded).
Model: pass --model or set OPENROUTER_MODEL (an id from openrouter.ai/models).
"""

from __future__ import annotations

import json
import os
import ssl
import urllib.request
from typing import Any, Callable

from ..mathematical_engine.mcp_server import INSTRUCTIONS
from ..mathematical_engine.tools import TOOLS, call_tool

API_URL = "https://openrouter.ai/api/v1/chat/completions"
SYSTEM_PROMPT = (
    INSTRUCTIONS + " Never estimate a number yourself when a tool can compute it. If a tool returns an error, "
    "fix the arguments and call it again. In the final answer, give the numbers with their units and the checks."
)

Transport = Callable[[dict], dict]


def tool_specs() -> list[dict]:
    return [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.schema}}
            for t in TOOLS]


def http_transport(api_key: str, timeout: float = 120.0) -> Transport:
    try:  # python.org builds on macOS do not use the system certificate store
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        ctx = ssl.create_default_context()

    def post(body: dict) -> dict:
        req = urllib.request.Request(
            API_URL, data=json.dumps(body).encode(), method="POST",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                     "X-Title": "face-math-tools"},
        )
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            raise RuntimeError(f"OpenRouter HTTP {e.code}: {detail}") from e

    return post


def run(prompt: str, model: str, transport: Transport, max_turns: int = 12, log: Callable[[str], None] | None = None) -> dict:
    """Returns {"answer": str, "tool_calls": [...], "turns": int}."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    calls: list[dict] = []
    for turn in range(1, max_turns + 1):
        resp = transport({"model": model, "messages": messages, "tools": tool_specs(), "tool_choice": "auto"})
        if "error" in resp:
            raise RuntimeError(f"OpenRouter error: {resp['error']}")
        msg = resp["choices"][0]["message"]
        tool_calls = msg.get("tool_calls") or []
        messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
        if not tool_calls:
            return {"answer": msg.get("content") or "", "tool_calls": calls, "turns": turn}
        for tc in tool_calls:
            name = tc["function"]["name"]
            try:
                args = json.loads(tc["function"].get("arguments") or "{}")
                result = call_tool(name, args)
            except json.JSONDecodeError:
                args, result = None, {"error": "arguments were not valid JSON"}
            calls.append({"tool": name, "arguments": args, "result": result})
            if log:
                log(f"tool {name}: {'error: ' + result['error'] if 'error' in result else 'ok'}")
            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(result)})
    raise RuntimeError(f"no final answer after {max_turns} turns")


def main() -> None:
    import argparse
    import sys

    p = argparse.ArgumentParser(description="Ask an OpenRouter model a face-geometry question; it calls our maths tools.")
    p.add_argument("prompt")
    p.add_argument("--model", default=os.environ.get("OPENROUTER_MODEL"))
    p.add_argument("--max-turns", type=int, default=12)
    p.add_argument("--show-calls", action="store_true")
    args = p.parse_args()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        sys.exit("Set OPENROUTER_API_KEY in your environment (from openrouter.ai/keys).")
    if not args.model:
        sys.exit("Pass --model or set OPENROUTER_MODEL (an id from openrouter.ai/models).")
    out = run(args.prompt, args.model, http_transport(key), args.max_turns, log=lambda s: print(s, file=sys.stderr))
    if args.show_calls:
        print(json.dumps(out["tool_calls"], indent=2), file=sys.stderr)
    print(out["answer"])


if __name__ == "__main__":
    main()
