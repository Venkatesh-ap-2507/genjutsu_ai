import math

import pytest
import torch

from custom_frontier_model.llm_core import DecoderLM, KVCache, ModelConfig, RotaryEmbedding

torch.manual_seed(0)


def small(**kw):
    cfg = dict(vocab_size=97, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq_len=64)
    cfg.update(kw)
    return DecoderLM(ModelConfig(**cfg)).eval()


def test_shapes_and_loss_near_uniform_at_init():
    m = small()
    x = torch.randint(0, 97, (3, 20))
    y = torch.randint(0, 97, (3, 20))   # targets independent of inputs
    logits, loss = m(x, y)
    assert logits.shape == (3, 20, 97)
    assert abs(loss.item() - math.log(97)) < 0.3   # untrained model ~ uniform guess


def test_causal_future_tokens_do_not_change_past_outputs():
    m = small()
    x = torch.randint(0, 97, (1, 16))
    y = x.clone()
    y[0, 10:] = torch.randint(0, 97, (6,))
    a, _ = m(x)
    b, _ = m(y)
    torch.testing.assert_close(a[:, :10], b[:, :10])
    assert not torch.allclose(a[:, 10:], b[:, 10:])


@pytest.mark.parametrize("kv_heads", [4, 2, 1])   # MHA, GQA, MQA
def test_kv_cache_matches_full_recompute(kv_heads):
    m = small(n_kv_heads=kv_heads)
    x = torch.randint(0, 97, (2, 12))
    full, _ = m(x)
    cache = KVCache.empty(m.cfg.n_layers)
    step_logits = [m(x[:, :5], cache=cache)[0][:, -1]]      # prefill 5 tokens
    step_logits.append(m(x[:, 5:8], cache=cache)[0][:, -1])  # a block of 3 with past
    for t in range(8, 12):                                   # then one at a time
        step_logits.append(m(x[:, t : t + 1], cache=cache)[0][:, -1])
    torch.testing.assert_close(step_logits[0], full[:, 4], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(step_logits[1], full[:, 7], rtol=1e-4, atol=1e-4)
    for i, t in enumerate(range(8, 12)):
        torch.testing.assert_close(step_logits[2 + i], full[:, t], rtol=1e-4, atol=1e-4)
    assert cache.length == 12


def test_rope_scores_depend_only_on_relative_position():
    rope = RotaryEmbedding(head_dim=16, max_seq_len=64)
    q = torch.randn(1, 1, 1, 16)
    k = torch.randn(1, 1, 1, 16)

    def score(pq, pk):
        qq, _ = rope(q, q, start_pos=pq)
        _, kk = rope(k, k, start_pos=pk)
        return (qq * kk).sum().item()

    assert score(10, 7) == pytest.approx(score(33, 30), abs=1e-4)
    assert score(10, 7) != pytest.approx(score(10, 2), abs=1e-3)


def test_tied_embeddings_and_param_count():
    m = small()
    assert m.lm_head.weight is m.embed.weight
    from custom_frontier_model.infra import transformer_params
    c = m.cfg
    assert m.num_params() == transformer_params(c.vocab_size, c.d_model, c.n_layers, c.n_heads, c.n_kv_heads, c.ffn_hidden)


def test_greedy_generate_is_deterministic_and_bounded():
    m = small()
    x = torch.randint(0, 97, (1, 4))
    a = m.generate(x, 10, temperature=0)
    b = m.generate(x, 10, temperature=0)
    assert torch.equal(a, b) and a.shape == (1, 14) and torch.equal(a[:, :4], x)
    with pytest.raises(ValueError):
        m.generate(x, 100)


def test_overfits_a_single_batch():
    torch.manual_seed(0)
    m = small().train()
    x = torch.randint(0, 97, (4, 32))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        _, loss = m(x[:, :-1], x[:, 1:])
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2 < first


def test_bad_configs_rejected():
    with pytest.raises(ValueError):
        small(n_heads=5)
    with pytest.raises(ValueError):
        small(n_kv_heads=3)
