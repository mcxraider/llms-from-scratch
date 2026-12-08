"""Numerical stability for step 06 (GELU): large |x| gives finite results, no nan."""

import torch

from components.activations.gelu import gelu


def test_large_magnitudes_float32():
    x = torch.tensor([-1e4, -100.0, -30.0, 30.0, 100.0, 1e4], dtype=torch.float32)
    out = gelu(x)
    assert out.shape == (6,)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    # Phi(x) is 0 to float precision for x <= -30 and 1 for x >= 30, so gelu(x) is 0 or x there.
    torch.testing.assert_close(out, torch.tensor([0.0, 0.0, 0.0, 30.0, 100.0, 1e4]))


def test_large_magnitudes_float64():
    x = torch.tensor([-1e300, -800.0, 800.0, 1e300], dtype=torch.float64)
    out = gelu(x)
    assert out.shape == (4,)
    assert out.dtype == torch.float64
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, torch.tensor([0.0, 0.0, 800.0, 1e300], dtype=torch.float64))
