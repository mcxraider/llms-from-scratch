"""Shape tests for step 06 (GELU): any input shape, dtype preserved."""

import math

import torch

from components.activations.gelu import gelu


def _reference(x):
    # Elementwise with Python's math.erf, independent of torch.erf.
    flat = [0.5 * v * (1.0 + math.erf(v / math.sqrt(2.0))) for v in x.flatten().tolist()]
    return torch.tensor(flat, dtype=x.dtype).reshape(x.shape)


def test_batched_3d_input():
    x = torch.randn(4, 5, 6, generator=torch.Generator().manual_seed(0))
    out = gelu(x)
    assert out.shape == (4, 5, 6)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _reference(x))


def test_float64_stays_float64():
    x = torch.randn(3, 7, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    out = gelu(x)
    assert out.shape == (3, 7)
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, _reference(x))


def test_scalar_input():
    x = torch.tensor(1.0)
    out = gelu(x)
    assert out.shape == ()
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, torch.tensor(0.841345))
