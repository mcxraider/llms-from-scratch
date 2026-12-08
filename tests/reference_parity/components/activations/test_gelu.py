"""Reference parity for step 06: agreement with F.gelu (exact, approximate='none')."""

import torch
import torch.nn.functional as F

from components.activations.gelu import gelu


def test_matches_F_gelu_float32():
    x = torch.randn(8, 64, generator=torch.Generator().manual_seed(0)) * 4
    out = gelu(x)
    assert out.shape == (8, 64)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, F.gelu(x, approximate="none"))


def test_matches_F_gelu_float64():
    x = torch.randn(2, 3, 50, dtype=torch.float64, generator=torch.Generator().manual_seed(1)) * 4
    out = gelu(x)
    assert out.shape == (2, 3, 50)
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, F.gelu(x, approximate="none"))


def test_does_not_match_tanh_approximation():
    x = torch.tensor([-3.0, 3.0], dtype=torch.float64)
    out = gelu(x)
    assert out.shape == (2,)
    assert out.dtype == torch.float64
    torch.testing.assert_close(out, F.gelu(x, approximate="none"))
    assert not torch.allclose(out, F.gelu(x, approximate="tanh"), rtol=0, atol=1e-5)
