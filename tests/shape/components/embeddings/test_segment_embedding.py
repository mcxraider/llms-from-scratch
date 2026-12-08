"""Shape tests for step 05 (BERT embeddings)."""

import torch

from components.embeddings.segment_embedding import bert_embeddings


def _loop_reference(token_ids, segment_ids, tok, pos, seg):
    B, S = token_ids.shape
    out = torch.empty(B, S, tok.shape[1], dtype=tok.dtype)
    for b in range(B):
        for s in range(S):
            out[b, s] = tok[token_ids[b, s]] + pos[s] + seg[segment_ids[b, s]]
    return out


def _inputs(B, S, V, P, H, dtype):
    g = torch.Generator().manual_seed(0)
    token_ids = torch.randint(0, V, (B, S), generator=g)
    segment_ids = torch.randint(0, 2, (B, S), generator=g)
    tok = torch.randn(V, H, generator=g, dtype=dtype)
    pos = torch.randn(P, H, generator=g, dtype=dtype)
    seg = torch.randn(2, H, generator=g, dtype=dtype)
    return token_ids, segment_ids, tok, pos, seg


def test_batch_and_longer_position_table():
    args = _inputs(B=4, S=7, V=11, P=16, H=5, dtype=torch.float32)
    out = bert_embeddings(*args)
    assert out.shape == (4, 7, 5)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _loop_reference(*args))


def test_float64_stays_float64():
    args = _inputs(B=3, S=4, V=6, P=4, H=3, dtype=torch.float64)
    out = bert_embeddings(*args)
    assert out.shape == (3, 4, 3)
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, _loop_reference(*args))
