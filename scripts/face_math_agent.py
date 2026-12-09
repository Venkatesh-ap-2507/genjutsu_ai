"""Ask an OpenRouter model a face-geometry question; it calls our exact maths tools.

    export OPENROUTER_API_KEY=...            # from openrouter.ai/keys
    ../.venv/bin/python scripts/face_math_agent.py --model <openrouter-model-id> "question"
"""

from custom_frontier_model.inference.openrouter_agent import main

if __name__ == "__main__":
    main()
