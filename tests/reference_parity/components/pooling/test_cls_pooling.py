"""Reference parity for step 08: nn.Linear (weight = W_pool.T) followed by nn.Tanh on the [CLS] vector."""

import torch
import torch.nn as nn

from components.pooling.cls_pooling import bert_pooler


def test_matches_nn_linear_tanh():
    g = torch.Generator().manual_seed(2)
    B, S, D = 4, 10, 16
    H = torch.randn(B, S, D, generator=g)
    W = torch.randn(D, D, generator=g) / D**0.5
    b = torch.randn(D, generator=g) * 0.1

    dense = nn.Linear(D, D)
    with torch.no_grad():
        dense.weight.copy_(W.T)  # nn.Linear stores (out, in) and computes x @ weight.T
        dense.bias.copy_(b)
    with torch.no_grad():
        expected = nn.Tanh()(dense(H[:, 0]))

    out = bert_pooler(H, W, b)
    assert out.shape == (B, D)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected)
