from genjutsu_swap.orchestrator import Action, Orchestrator, RuleBasedPolicy
from genjutsu_swap.types import FrameReport


def make():
    return Orchestrator(RuleBasedPolicy(min_identity_similarity=0.35, max_retries=2))


def test_no_face_keeps_original():
    assert make().review(FrameReport(index=0, faces_found=0)) is Action.KEEP_ORIGINAL


def test_low_similarity_retries_then_gives_up():
    o = make()
    assert o.review(FrameReport(0, 1, identity_similarity=0.1, retries=0)) is Action.RETRY
    assert o.review(FrameReport(0, 1, identity_similarity=0.1, retries=2)) is Action.KEEP_ORIGINAL


def test_good_similarity_accepts():
    assert make().review(FrameReport(0, 1, identity_similarity=0.6)) is Action.ACCEPT
