import numpy as np
import pytest

from custom_frontier_model.llm_core import BPETokenizer
from custom_frontier_model.training import TokenWriter
from custom_frontier_model.training.text_prep import doc_key, encode_documents, iter_documents


def test_iter_documents_streams_and_splits(tmp_path):
    f = tmp_path / "c.txt"
    f.write_text("One story.\nLine two.\n<|endoftext|>\n\n<|endoftext|>Two <|endoftext|> three\nend")
    assert list(iter_documents(f)) == ["One story.\nLine two.", "Two", "three\nend"]


def test_doc_key_ignores_whitespace_only_changes():
    assert doc_key("a  b\nc") == doc_key(" a b c ") != doc_key("a b d")


def test_token_writer_flushes_in_chunks_and_checks_range(tmp_path):
    with TokenWriter(tmp_path / "t.bin", vocab_size=300, flush_every=4) as w:
        for i in range(10):
            w.write([i, 299])
    assert w.count == 20
    np.testing.assert_array_equal(np.fromfile(tmp_path / "t.bin", dtype=np.uint16)[:4], [0, 299, 1, 299])
    with pytest.raises(ValueError):
        with TokenWriter(tmp_path / "bad.bin", vocab_size=10) as w:
            w.write([10])


def test_encode_documents_removes_val_duplicates_and_counts(tmp_path):
    docs = ["the cat sat", "a dog ran", "the  cat sat"]          # third is a whitespace variant of first
    tok = BPETokenizer.train(docs * 5, vocab_size=280)
    stats = encode_documents(docs, tok, tmp_path / "train.bin", exclude={doc_key("the cat sat")})
    assert stats["documents"] == 1 and stats["skipped_duplicates"] == 2
    ids = np.fromfile(tmp_path / "train.bin", dtype=np.uint16).tolist()
    assert ids == tok.encode("a dog ran", add_eos=True) and stats["tokens"] == len(ids)
    assert stats["bytes"] == len("a dog ran")
