# 0005: Face maths engine served to large models (MCP first, OpenRouter fallback)

Date: 07/12/2026. Status: accepted.

## Context
Training our own model further (small.yaml) is on hold by request. The immediate need is exact face-geometry maths that a large, capable model can use today.

## Decision
- Build the Phase 6 engine now as deterministic numpy/OpenCV code (`mathematical_engine/`), 12 tools with JSON schemas. Every result carries its own checks (fit residuals, reprojection error, orthogonality, identity error, solve residual) and notes on any assumption made (for example a default focal length or the generic 5-point face model).
- Primary access: an MCP stdio server (`mathematical_engine/mcp_server.py`, hand-written JSON-RPC, no new dependency), registered at project scope in `Genjustic/.mcp.json`. The user's existing Claude Code session calls it, so no API key or extra billing is involved.
- Fallback: `inference/openrouter_agent.py`, an OpenAI-compatible tool loop against OpenRouter. The key comes only from `OPENROUTER_API_KEY`; the model id must be given explicitly.
- Conventions fixed in one place: OpenCV camera axes (x right, y down, z forward), degrees, R = Rz(roll) Ry(yaw) Rx(pitch), 5-point landmark order left eye, right eye, nose, left mouth, right mouth.

## Consequences
The same tool schemas will later be the targets for training our own model's `<|tool_call|>` output (Phase 6 training), so this work is not thrown away. Head-pose angles from the generic face model are approximate (a few degrees); the tool says so in its notes.
