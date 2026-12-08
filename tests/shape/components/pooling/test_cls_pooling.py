"""Shape tests for step 08 (BERT pooler)."""

import torch

from components.pooling.cls_pooling import bert_pooler


def _loop_reference(H, W, b):
    B, _, D = H.shape
    out = torch.empty(B, D, dtype=H.dtype)
    for i in range(B):
        for j in range(D):
            out[i, j] = torch.tanh(sum(H[i, 0, k] * W[k, j] for k in range(D)) + b[j])
    return out


def _inputs(B, S, D, dtype, seed):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(B, S, D, generator=g, dtype=dtype),
        torch.randn(D, D, generator=g, dtype=dtype) / D**0.5,
        torch.randn(D, generator=g, dtype=dtype),
    )


def test_batch_greater_than_one():
    H, W, b = _inputs(B=5, S=6, D=4, dtype=torch.float32, seed=0)
    out = bert_pooler(H, W, b)
    assert out.shape == (5, 4)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _loop_reference(H, W, b))


def test_float64_stays_float64():
    H, W, b = _inputs(B=3, S=2, D=5, dtype=torch.float64, seed=1)
    out = bert_pooler(H, W, b)
    assert out.shape == (3, 5)
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, _loop_reference(H, W, b))
