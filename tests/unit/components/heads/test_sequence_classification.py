"""Unit tests for step 10 (Fine-tuning Step): the step file's examples, boundaries, return structure and forbidden APIs."""

import math

import pytest
import torch
import torch.nn.functional as F

from components.heads.sequence_classification import bert_fine_tuning_step

KEYS = {"new_classifier_W", "new_classifier_b", "loss"}


def _check(out, new_W, new_b, loss):
    """Assert the three outputs match the expected tensors in value, shape and dtype."""
    assert set(out) == KEYS
    for key, expected in (("new_classifier_W", new_W), ("new_classifier_b", new_b), ("loss", loss)):
        assert out[key].shape == expected.shape, key
        assert out[key].dtype == expected.dtype, key
        torch.testing.assert_close(out[key], expected)


def test_example_1():
    hidden_states = torch.tensor([[[1.0, 0.0], [5.0, 5.0]]])
    labels = torch.tensor([0])
    W = torch.zeros(2, 2)
    b = torch.zeros(2)
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 1.0)
    _check(
        out,
        torch.tensor([[0.5, -0.5], [0.0, 0.0]]),
        torch.tensor([0.5, -0.5]),
        torch.tensor(math.log(2.0)),
    )


def test_example_2():
    hidden_states = torch.tensor([[[1.0, 2.0]], [[3.0, -1.0]]])
    labels = torch.tensor([2, 0])
    W = torch.zeros(2, 3)
    b = torch.zeros(3)
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 0.5)
    _check(
        out,
        torch.tensor([[5 / 12, -1 / 3, -1 / 12], [-1 / 3, -1 / 12, 5 / 12]]),
        torch.tensor([1 / 12, -1 / 6, 1 / 12]),
        torch.tensor(math.log(3.0)),
    )


def test_example_3():
    hidden_states = torch.tensor(
        [
            [[0.5, -1.2, 0.3], [0.9, 0.1, -0.4], [0.0, 0.7, 1.1]],
            [[-0.8, 0.4, 1.5], [0.2, -0.3, 0.6], [1.0, 1.0, -1.0]],
        ]
    )
    labels = torch.tensor([1, 0])
    W = torch.tensor([[0.2, -0.5], [0.7, 0.1], [-0.3, 0.4]])
    b = torch.tensor([0.1, -0.2])
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 0.1)
    _check(
        out,
        torch.tensor([[0.159455, -0.459455], [0.740719, 0.059281], [-0.250612, 0.350612]]),
        torch.tensor([0.115707, -0.215707]),
        torch.tensor(0.963914),
    )


def test_return_structure():
    hidden_states = torch.randn(3, 4, 5, generator=torch.Generator().manual_seed(0))
    labels = torch.tensor([0, 2, 1])
    W = torch.full((5, 3), 0.1)
    b = torch.zeros(3)
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 0.1)
    assert isinstance(out, dict)
    assert set(out) == KEYS
    for value in out.values():
        assert type(value) is torch.Tensor
    assert out["loss"].dim() == 0
    assert out["loss"].dtype == torch.float32
    assert out["new_classifier_W"].shape == (5, 3)
    assert out["new_classifier_W"].dtype == torch.float32
    assert out["new_classifier_b"].shape == (3,)
    assert out["new_classifier_b"].dtype == torch.float32


def test_loss_is_computed_before_the_update():
    gen = torch.Generator().manual_seed(1)
    hidden_states = torch.randn(4, 3, 6, generator=gen)
    labels = torch.tensor([1, 0, 2, 1])
    W = torch.randn(6, 3, generator=gen)
    b = torch.randn(3, generator=gen)
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 0.5)
    before = F.cross_entropy(hidden_states[:, 0] @ W + b, labels)
    after = F.cross_entropy(hidden_states[:, 0] @ out["new_classifier_W"] + out["new_classifier_b"], labels)
    assert out["loss"].shape == before.shape
    assert out["loss"].dtype == before.dtype
    torch.testing.assert_close(out["loss"], before)
    assert not torch.isclose(out["loss"], after)


def test_only_the_cls_position_is_used():
    gen = torch.Generator().manual_seed(2)
    hidden_states = torch.randn(2, 4, 3, generator=gen)
    labels = torch.tensor([1, 0])
    W = torch.randn(3, 2, generator=gen)
    b = torch.randn(2, generator=gen)
    other = hidden_states.clone()
    other[:, 1:, :] = torch.randn(2, 3, 3, generator=gen) * 10
    out_a = bert_fine_tuning_step(hidden_states, labels, W, b, 0.1)
    out_b = bert_fine_tuning_step(other, labels, W, b, 0.1)
    for key in KEYS:
        assert out_b[key].shape == out_a[key].shape
        assert out_b[key].dtype == out_a[key].dtype
        torch.testing.assert_close(out_b[key], out_a[key])


def test_boundary_zero_learning_rate():
    gen = torch.Generator().manual_seed(3)
    hidden_states = torch.randn(2, 2, 3, generator=gen)
    labels = torch.tensor([0, 1])
    W = torch.randn(3, 2, generator=gen)
    b = torch.randn(2, generator=gen)
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 0.0)
    expected_loss = F.cross_entropy(hidden_states[:, 0] @ W + b, labels)
    _check(out, W, b, expected_loss)


def test_inputs_not_modified_in_place():
    gen = torch.Generator().manual_seed(4)
    hidden_states = torch.randn(2, 3, 4, generator=gen)
    labels = torch.tensor([1, 0])
    W = torch.randn(4, 2, generator=gen)
    b = torch.randn(2, generator=gen)
    copies = [t.clone() for t in (hidden_states, labels, W, b)]
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 0.5)
    assert out["new_classifier_W"].shape == W.shape
    assert out["new_classifier_W"].dtype == W.dtype
    for original, copy in zip((hidden_states, labels, W, b), copies):
        assert original.shape == copy.shape
        assert original.dtype == copy.dtype
        torch.testing.assert_close(original, copy, rtol=0, atol=0)
    assert not torch.equal(out["new_classifier_W"], W)
    assert not torch.equal(out["new_classifier_b"], b)


def _forbid(monkeypatch, owner, name):
    def raiser(*args, **kwargs):
        raise AssertionError(f"{name} is forbidden in this step")

    monkeypatch.setattr(owner, name, raiser)


def _call_example_2():
    hidden_states = torch.tensor([[[1.0, 2.0]], [[3.0, -1.0]]])
    labels = torch.tensor([2, 0])
    out = bert_fine_tuning_step(hidden_states, labels, torch.zeros(2, 3), torch.zeros(3), 0.5)
    assert out["new_classifier_b"].shape == (3,)
    assert out["new_classifier_b"].dtype == torch.float32
    torch.testing.assert_close(out["new_classifier_b"], torch.tensor([1 / 12, -1 / 6, 1 / 12]))


def test_forbidden_backward(monkeypatch):
    _forbid(monkeypatch, torch.Tensor, "backward")
    _forbid(monkeypatch, torch.autograd, "backward")
    _call_example_2()


def test_forbidden_autograd_grad(monkeypatch):
    _forbid(monkeypatch, torch.autograd, "grad")
    _call_example_2()


def test_forbidden_cross_entropy(monkeypatch):
    _forbid(monkeypatch, F, "cross_entropy")
    _forbid(monkeypatch, F, "nll_loss")
    _call_example_2()


def test_forbidden_softmax(monkeypatch):
    for owner in (torch, F, torch.Tensor, torch.special):
        _forbid(monkeypatch, owner, "softmax")
        _forbid(monkeypatch, owner, "log_softmax")
    _call_example_2()
