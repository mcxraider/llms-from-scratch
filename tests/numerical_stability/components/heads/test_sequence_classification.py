"""Numerical-stability tests for step 10 (Fine-tuning Step): huge logits, all-equal logits, zero weights.

Expected values are hand-computed. With logits (z_0, z_1) and z_0 - z_1 = d very large,
softmax is (1, 0) to working precision and the cross-entropy of class 1 is d (+ log(1 + e^-d), which rounds away).
"""

import math

import pytest
import torch

from components.heads.sequence_classification import bert_fine_tuning_step


def _assert_tensor(actual, expected):
    assert actual.shape == expected.shape
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("dtype, big", [(torch.float32, 150.0), (torch.float32, 1000.0), (torch.float64, 800.0)])
def test_huge_logit_gap_through_the_bias(dtype, big):
    # h_cls = [1, 0], W = 0, b = [big, 0] -> logits [[big, 0], [big, 0]].
    hidden_states = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=dtype)
    labels = torch.tensor([0, 1])
    W = torch.zeros(2, 2, dtype=dtype)
    b = torch.tensor([big, 0.0], dtype=dtype)
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 1.0)
    # probs = [1, 0] for both rows. Row 0 loss 0, row 1 loss big. Mean = big / 2.
    _assert_tensor(out["loss"], torch.tensor(big / 2, dtype=dtype))
    # G = ([1,0]-[1,0], [1,0]-[0,1]) / 2 = [[0, 0], [0.5, -0.5]].
    # grad_W = h^T G = [[0, 0], [0.5, -0.5]]; grad_b = [0.5, -0.5].
    _assert_tensor(out["new_classifier_W"], torch.tensor([[0.0, 0.0], [-0.5, 0.5]], dtype=dtype))
    _assert_tensor(out["new_classifier_b"], torch.tensor([big - 0.5, 0.5], dtype=dtype))


@pytest.mark.parametrize("dtype, scale", [(torch.float32, 120.0), (torch.float64, 750.0)])
def test_huge_logits_through_the_hidden_states(dtype, scale):
    # h_cls = [scale, -scale], W = I -> logits [scale, -scale]; label 1 is the losing class.
    hidden_states = torch.tensor([[[scale, -scale], [0.0, 0.0]]], dtype=dtype)
    labels = torch.tensor([1])
    W = torch.eye(2, dtype=dtype)
    b = torch.zeros(2, dtype=dtype)
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 0.01)
    # loss = log(e^s + e^-s) - (-s) = 2s. probs = [1, 0], G = [[1, -1]].
    # grad_W = [[s, -s], [-s, s]]; grad_b = [1, -1].
    _assert_tensor(out["loss"], torch.tensor(2 * scale, dtype=dtype))
    lr = 0.01
    expected_W = torch.tensor([[1 - lr * scale, lr * scale], [lr * scale, 1 - lr * scale]], dtype=dtype)
    _assert_tensor(out["new_classifier_W"], expected_W)
    _assert_tensor(out["new_classifier_b"], torch.tensor([-lr, lr], dtype=dtype))
    for value in out.values():
        assert torch.isfinite(value).all()


@pytest.mark.parametrize("dtype, level", [(torch.float32, 500.0), (torch.float64, 1000.0)])
def test_all_equal_large_logits(dtype, level):
    # Every logit equals `level`, so softmax is uniform (1/4) and the loss is log 4.
    hidden_states = torch.ones(3, 2, 1, dtype=dtype)
    labels = torch.tensor([0, 1, 3])
    W = torch.full((1, 4), level, dtype=dtype)
    b = torch.zeros(4, dtype=dtype)
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 1.0)
    _assert_tensor(out["loss"], torch.tensor(math.log(4.0), dtype=dtype))
    # grad_b = sum_i (1/4 - onehot_i) / 3 = (3/4 - counts) / 3 with counts [1, 1, 0, 1].
    grad_b = torch.tensor([-1 / 12, -1 / 12, 1 / 4, -1 / 12], dtype=dtype)
    # h_cls = 1 for every row, so grad_W = grad_b as a (1, 4) row.
    _assert_tensor(out["new_classifier_b"], -grad_b)
    _assert_tensor(out["new_classifier_W"], level - grad_b.unsqueeze(0))


def test_zero_weights():
    # W = 0, b = 0: logits are 0 whatever the hidden state, softmax is uniform (1/3), loss is log 3.
    hidden_states = torch.tensor([[[2.0, -1.0], [9.0, 9.0]], [[0.5, 4.0], [9.0, 9.0]]])
    labels = torch.tensor([1, 1])
    W = torch.zeros(2, 3)
    b = torch.zeros(3)
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 3.0)
    _assert_tensor(out["loss"], torch.tensor(math.log(3.0)))
    # G rows are both [1/3, -2/3, 1/3] / 2 = [1/6, -1/3, 1/6]. grad_b = [1/3, -2/3, 1/3].
    _assert_tensor(out["new_classifier_b"], torch.tensor([-1.0, 2.0, -1.0]))
    # grad_W = h_cls^T G = [[2.5], [3.0]] @ [[1/6, -1/3, 1/6]].
    expected_W = -3.0 * torch.tensor([[2.5], [3.0]]) @ torch.tensor([[1 / 6, -1 / 3, 1 / 6]])
    _assert_tensor(out["new_classifier_W"], expected_W)


@pytest.mark.parametrize("dtype, level", [(torch.float32, 200.0), (torch.float64, 800.0)])
def test_rows_at_very_different_logit_levels(dtype, level):
    # The max must be taken per row. Row 0 has logits [level, level - 1], row 1 has [-level, -level - 1].
    # Subtracting one global max shifts row 1 by -2 * level, so every exp in that row underflows to 0.
    hidden_states = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=dtype)
    labels = torch.tensor([0, 1])
    W = torch.tensor([[level, level - 1], [-level, -level - 1]], dtype=dtype)
    b = torch.zeros(2, dtype=dtype)
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 1.0)
    # Both rows have a logit gap of 1, so softmax is [s, 1 - s] with s = sigmoid(1).
    # Row 0 picks the larger logit: loss log(1 + e^-1). Row 1 picks the smaller: loss log(1 + e^1).
    s = 1.0 / (1.0 + math.exp(-1.0))
    loss = (math.log1p(math.exp(-1.0)) + math.log1p(math.exp(1.0))) / 2
    _assert_tensor(out["loss"], torch.tensor(loss, dtype=dtype))
    # G rows: ([s, 1 - s] - [1, 0]) / 2 and ([s, 1 - s] - [0, 1]) / 2. h_cls is the identity, so grad_W = G.
    G = torch.tensor([[(s - 1) / 2, (1 - s) / 2], [s / 2, -s / 2]], dtype=dtype)
    _assert_tensor(out["new_classifier_W"], W - G)
    _assert_tensor(out["new_classifier_b"], -G.sum(dim=0))
