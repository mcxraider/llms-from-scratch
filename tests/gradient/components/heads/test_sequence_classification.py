"""Gradient tests for step 10 (Fine-tuning Step): the hand-written update must match torch.autograd."""

import pytest
import torch
import torch.nn.functional as F

from components.heads.sequence_classification import bert_fine_tuning_step


def _autograd_step(hidden_states, labels, W, b, lr):
    """Reference: one SGD step with F.cross_entropy and torch.autograd, encoder frozen."""
    W = W.clone().requires_grad_(True)
    b = b.clone().requires_grad_(True)
    loss = F.cross_entropy(hidden_states[:, 0, :] @ W + b, labels)
    grad_W, grad_b = torch.autograd.grad(loss, (W, b))
    return (W - lr * grad_W).detach(), (b - lr * grad_b).detach(), loss.detach()


@pytest.mark.parametrize(
    "B, S, H, C, dtype, seed",
    [
        (1, 1, 2, 2, torch.float32, 0),
        (4, 5, 8, 3, torch.float32, 1),
        (8, 3, 16, 5, torch.float64, 2),
        (3, 7, 4, 10, torch.float64, 3),
    ],
)
def test_update_matches_autograd(B, S, H, C, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    hidden_states = torch.randn(B, S, H, generator=gen, dtype=dtype)
    labels = torch.randint(0, C, (B,), generator=gen)
    W = torch.randn(H, C, generator=gen, dtype=dtype)
    b = torch.randn(C, generator=gen, dtype=dtype)
    lr = 0.3

    expected_W, expected_b, expected_loss = _autograd_step(hidden_states, labels, W, b, lr)
    out = bert_fine_tuning_step(hidden_states, labels, W, b, lr)

    assert out["new_classifier_W"].shape == (H, C)
    assert out["new_classifier_W"].dtype == dtype
    assert out["new_classifier_b"].shape == (C,)
    assert out["new_classifier_b"].dtype == dtype
    assert out["loss"].shape == ()
    assert out["loss"].dtype == dtype
    torch.testing.assert_close(out["new_classifier_W"], expected_W)
    torch.testing.assert_close(out["new_classifier_b"], expected_b)
    torch.testing.assert_close(out["loss"], expected_loss)


def test_implied_gradient_matches_autograd_with_repeated_labels():
    """(W - new_W) / lr recovers grad_W; a batch where every row has the same label checks the 1/B scaling."""
    gen = torch.Generator().manual_seed(5)
    hidden_states = torch.randn(6, 2, 4, generator=gen, dtype=torch.float64)
    labels = torch.full((6,), 2)
    W = torch.randn(4, 3, generator=gen, dtype=torch.float64)
    b = torch.randn(3, generator=gen, dtype=torch.float64)
    lr = 1.0

    W_ref = W.clone().requires_grad_(True)
    b_ref = b.clone().requires_grad_(True)
    loss = F.cross_entropy(hidden_states[:, 0] @ W_ref + b_ref, labels)
    grad_W, grad_b = torch.autograd.grad(loss, (W_ref, b_ref))

    out = bert_fine_tuning_step(hidden_states, labels, W, b, lr)
    implied_grad_W = (W - out["new_classifier_W"]) / lr
    implied_grad_b = (b - out["new_classifier_b"]) / lr
    assert implied_grad_W.shape == grad_W.shape
    assert implied_grad_W.dtype == grad_W.dtype
    assert implied_grad_b.shape == grad_b.shape
    assert implied_grad_b.dtype == grad_b.dtype
    torch.testing.assert_close(implied_grad_W, grad_W)
    torch.testing.assert_close(implied_grad_b, grad_b)


def test_outputs_do_not_track_gradients():
    gen = torch.Generator().manual_seed(6)
    hidden_states = torch.randn(2, 3, 4, generator=gen)
    labels = torch.tensor([0, 1])
    W = torch.randn(4, 2, generator=gen)
    b = torch.randn(2, generator=gen)
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 0.1)
    for key, shape in (("new_classifier_W", (4, 2)), ("new_classifier_b", (2,)), ("loss", ())):
        assert out[key].shape == shape
        assert out[key].dtype == torch.float32
        assert not out[key].requires_grad
