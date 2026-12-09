import pytest

from custom_frontier_model.llm_core import SPECIAL_TOKENS, BPETokenizer

TEXT = ["the cat sat on the mat. the cat ran! " * 20, "Lily and Tom played in the park, 123 4567 times."]


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer.train(TEXT, vocab_size=256 + len(SPECIAL_TOKENS) + 40)


def test_round_trip_any_unicode(tok):
    for s in ["the cat sat", "", "  spaces\n\nnew lines\t", "नमस्ते दुनिया ₹500", "emoji 🙂 ok", "12/05/2026"]:
        assert tok.decode(tok.encode(s)) == s


def test_merges_compress_seen_text(tok):
    s = "the cat sat on the mat."
    assert len(tok.encode(s)) < len(s.encode("utf-8"))
    # a tiny corpus runs out of pairs seen twice before 40 merges; training stops early
    assert 0 < len(tok.merges) <= 40


def test_vocab_size_and_special_ids(tok):
    assert tok.vocab_size == 256 + len(tok.merges) + len(SPECIAL_TOKENS)
    assert len(set(tok.special_tokens.values())) == len(SPECIAL_TOKENS)
    assert max(tok.special_tokens.values()) == tok.vocab_size - 1


def test_special_tokens_only_when_allowed(tok):
    s = "hi <|eos|> there"
    assert tok.eos_id not in tok.encode(s)
    ids = tok.encode(s, allow_special=True)
    assert tok.eos_id in ids
    assert tok.decode(ids, skip_special=False) == s
    assert tok.decode(tok.encode("x", add_bos=True, add_eos=True)) == "x"


def test_save_load_identical(tok, tmp_path):
    tok.save(tmp_path / "t.json")
    tok2 = BPETokenizer.load(tmp_path / "t.json")
    s = "the cat played 99 times"
    assert tok2.encode(s) == tok.encode(s) and tok2.vocab_size == tok.vocab_size


def test_reaches_requested_vocab_on_enough_text():
    words = [f"w{i} x{i % 7} y{i % 11}" for i in range(3000)]
    tok = BPETokenizer.train(words, vocab_size=256 + len(SPECIAL_TOKENS) + 60)
    assert len(tok.merges) == 60


def test_too_small_vocab_rejected():
    with pytest.raises(ValueError):
        BPETokenizer.train(TEXT, vocab_size=100)
