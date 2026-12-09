"""The LLM's role: decide, check quality, retry. It never does pixel math.

The orchestrator gets FrameReports (numbers already computed by the vision
models) and returns an Action. RuleBasedPolicy is a working default; an
LLMPolicy can replace it once a provider is chosen.
"""

from __future__ import annotations

from enum import Enum
from typing import Protocol

from ..types import FrameReport


class Action(str, Enum):
    ACCEPT = "accept"
    RETRY = "retry"                 # rerun swap with adjusted settings
    KEEP_ORIGINAL = "keep_original"  # leave frame untouched (e.g. no face)
    RESET_TRACKING = "reset_tracking"  # scene cut, reset smoothing


class Policy(Protocol):
    def decide(self, report: FrameReport) -> Action: ...


class RuleBasedPolicy:
    def __init__(self, min_identity_similarity: float = 0.35, max_retries: int = 2):
        self.min_identity_similarity = min_identity_similarity
        self.max_retries = max_retries

    def decide(self, report: FrameReport) -> Action:
        if report.faces_found == 0:
            return Action.KEEP_ORIGINAL
        if report.identity_similarity is None:
            return Action.ACCEPT
        if report.identity_similarity < self.min_identity_similarity:
            return Action.RETRY if report.retries < self.max_retries else Action.KEEP_ORIGINAL
        return Action.ACCEPT


class LLMPolicy:
    """Placeholder: send a compact summary of recent FrameReports to an LLM and
    parse a structured Action back. Pick the provider and model, then implement."""

    def decide(self, report: FrameReport) -> Action:
        raise NotImplementedError("Choose an LLM provider and implement")


class Orchestrator:
    def __init__(self, policy: Policy):
        self.policy = policy
        self.history: list[FrameReport] = []

    def review(self, report: FrameReport) -> Action:
        action = self.policy.decide(report)
        report.notes.append(f"action={action.value}")
        self.history.append(report)
        return action
