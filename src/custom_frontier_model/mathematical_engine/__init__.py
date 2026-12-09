"""Exact face-geometry maths for large models to call as tools.

The language model decides what to compute; this package computes it exactly
and returns checks alongside every result. Served over MCP (mcp_server.py)
and to OpenRouter models (custom_frontier_model.inference.openrouter_agent).
"""

from .errors import MathInputError
from .tools import REGISTRY, TOOLS, call_tool, call_tool_json

__all__ = ["MathInputError", "REGISTRY", "TOOLS", "call_tool", "call_tool_json"]
