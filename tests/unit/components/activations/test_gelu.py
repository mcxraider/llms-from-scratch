"""Unit tests for step 06 (GELU): the step file examples, boundaries and forbidden APIs."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from components.activations.gelu import gelu


def _t(values):
    return torch.tensor(values, dtype=torch.float32)


def test_example_1():
    out = gelu(_t([-1.0, 0.0, 1.0]))
    assert out.shape == (3,)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _t([-0.158655, 0.000000, 0.841345]))


def test_example_2():
    # The tanh approximation would give [-0.003637, 2.996363].
    out = gelu(_t([-3.0, 3.0]))
    assert out.shape == (2,)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _t([-0.004050, 2.995950]))


def test_example_3():
    out = gelu(_t([[0.5, -0.5, 2.0], [-2.0, 1.5, -0.25]]))
    assert out.shape == (2, 3)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _t([[0.345731, -0.154269, 1.954500], [-0.045500, 1.399789, -0.100323]]))


def test_boundary_zero_is_zero():
    out = gelu(torch.zeros(4))
    assert out.shape == (4,)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, torch.zeros(4))


def test_odd_part_is_identity():
    # gelu(x) - gelu(-x) = x * Phi(x) + x * Phi(-x) = x, because Phi(x) + Phi(-x) = 1.
    x = torch.linspace(-4.0, 4.0, 17)
    out = gelu(x) - gelu(-x)
    assert out.shape == (17,)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, x)


def test_forbidden_builtin_gelu(monkeypatch):
    def _forbidden(*args, **kwargs):
        raise AssertionError("F.gelu / nn.GELU is forbidden in this step: write x * Phi(x) yourself")

    monkeypatch.setattr(F, "gelu", _forbidden)
    monkeypatch.setattr(torch._C._nn, "gelu", _forbidden)
    monkeypatch.setattr(nn.GELU, "forward", _forbidden)
    out = gelu(_t([-1.0, 0.0, 1.0]))
    assert out.shape == (3,)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _t([-0.158655, 0.000000, 0.841345]))
