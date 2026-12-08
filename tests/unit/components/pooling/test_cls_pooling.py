"""Unit tests for step 08 (BERT pooler): the step file examples, boundaries and forbidden APIs."""

import math

import torch
import torch.nn.functional as F

from components.pooling.cls_pooling import bert_pooler


def _t(values):
    return torch.tensor(values, dtype=torch.float32)


def test_example_1():
    H = _t([[[1.0, 0.0], [5.0, 5.0]]])
    W = _t([[1.0, 0.0], [0.0, 1.0]])
    b = _t([0.0, 0.0])
    out = bert_pooler(H, W, b)
    assert out.shape == (1, 2)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _t([[0.761594, 0.000000]]))


def test_example_2():
    # Using W_pool.T would give [[0.462117, 0.800499]].
    H = _t([[[1.0, 2.0], [0.0, 0.0]]])
    W = _t([[0.1, 0.2], [0.3, 0.4]])
    b = _t([0.0, 0.0])
    out = bert_pooler(H, W, b)
    assert out.shape == (1, 2)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _t([[0.604368, 0.761594]]))


def test_example_3():
    H = _t([[[3.0, -7.0], [1.0, 1.0]], [[-2.0, 4.0], [0.0, 8.0]]])
    W = torch.zeros(2, 2)
    b = _t([0.5, -1.0])
    out = bert_pooler(H, W, b)
    assert out.shape == (2, 2)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _t([[0.462117, -0.761594], [0.462117, -0.761594]]))


def test_example_4():
    H = _t([
        [[0.2, -0.4, 1.0], [9.0, 9.0, 9.0], [-9.0, -9.0, -9.0]],
        [[-1.0, 0.5, 0.3], [1.0, 1.0, 1.0], [2.0, 2.0, 2.0]],
    ])
    W = _t([[0.5, -0.2, 0.1], [0.3, 0.8, -0.6], [-0.1, 0.4, 0.2]])
    b = _t([0.1, 0.0, -0.2])
    out = bert_pooler(H, W, b)
    assert out.shape == (2, 3)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _t([[-0.019997, 0.039979, 0.254296], [-0.272905, 0.616909, -0.492988]]))


def test_boundary_single_position_sequence():
    H = _t([[[0.5, -0.5]]])
    W = _t([[2.0, 0.0], [0.0, 2.0]])
    b = _t([0.0, 0.0])
    out = bert_pooler(H, W, b)
    assert out.shape == (1, 2)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _t([[math.tanh(1.0), math.tanh(-1.0)]]))


def test_boundary_only_cls_position_matters():
    # Changing every non-[CLS] position must not change the output.
    H = _t([[[1.0, 2.0], [0.0, 0.0], [0.0, 0.0]]])
    H_changed = H.clone()
    H_changed[:, 1:, :] = 50.0
    W = _t([[0.1, 0.2], [0.3, 0.4]])
    b = _t([0.0, 0.0])
    out = bert_pooler(H_changed, W, b)
    assert out.shape == (1, 2)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _t([[0.604368, 0.761594]]))


def test_forbidden_linear(monkeypatch):
    def _forbidden(*args, **kwargs):
        raise AssertionError("F.linear / nn.Linear is forbidden in this step: write x @ W + b yourself")

    monkeypatch.setattr(F, "linear", _forbidden)
    H = _t([[[1.0, 2.0], [0.0, 0.0]]])
    W = _t([[0.1, 0.2], [0.3, 0.4]])
    b = _t([0.0, 0.0])
    out = bert_pooler(H, W, b)
    assert out.shape == (1, 2)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _t([[0.604368, 0.761594]]))
