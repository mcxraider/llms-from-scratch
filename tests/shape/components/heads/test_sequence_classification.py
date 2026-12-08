"""Shape and dtype tests for step 10 (Fine-tuning Step): batches, many classes, H != C, float64."""

import pytest
import torch
import torch.nn.functional as F

from components.heads.sequence_classification import bert_fine_tuning_step


def _reference(hidden_states, labels, W, b, lr):
    W = W.clone().requires_grad_(True)
    b = b.clone().requires_grad_(True)
    loss = F.cross_entropy(hidden_states[:, 0, :] @ W + b, labels)
    grad_W, grad_b = torch.autograd.grad(loss, (W, b))
    return (W - lr * grad_W).detach(), (b - lr * grad_b).detach(), loss.detach()


@pytest.mark.parametrize(
    "B, S, H, C, dtype",
    [
        (2, 1, 3, 2, torch.float32),
        (5, 4, 7, 3, torch.float32),
        (16, 9, 12, 6, torch.float32),
        (3, 2, 5, 11, torch.float64),
        (7, 6, 2, 4, torch.float64),
    ],
)
def test_output_shapes_and_dtypes(B, S, H, C, dtype):
    gen = torch.Generator().manual_seed(B * 100 + C)
    hidden_states = torch.randn(B, S, H, generator=gen, dtype=dtype)
    labels = torch.randint(0, C, (B,), generator=gen)
    W = torch.randn(H, C, generator=gen, dtype=dtype)
    b = torch.randn(C, generator=gen, dtype=dtype)
    expected_W, expected_b, expected_loss = _reference(hidden_states, labels, W, b, 0.2)

    out = bert_fine_tuning_step(hidden_states, labels, W, b, 0.2)
    assert out["new_classifier_W"].shape == (H, C)
    assert out["new_classifier_W"].dtype == dtype
    assert out["new_classifier_b"].shape == (C,)
    assert out["new_classifier_b"].dtype == dtype
    assert out["loss"].shape == ()
    assert out["loss"].dtype == dtype
    torch.testing.assert_close(out["new_classifier_W"], expected_W)
    torch.testing.assert_close(out["new_classifier_b"], expected_b)
    torch.testing.assert_close(out["loss"], expected_loss)


def test_float64_stays_float64():
    hidden_states = torch.tensor([[[1.0, 2.0]], [[3.0, -1.0]]], dtype=torch.float64)
    labels = torch.tensor([2, 0])
    W = torch.zeros(2, 3, dtype=torch.float64)
    b = torch.zeros(3, dtype=torch.float64)
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 0.5)
    expected_b = torch.tensor([1 / 12, -1 / 6, 1 / 12], dtype=torch.float64)
    assert out["new_classifier_b"].shape == (3,)
    assert out["new_classifier_b"].dtype == torch.float64
    torch.testing.assert_close(out["new_classifier_b"], expected_b)
    assert out["new_classifier_W"].shape == (2, 3)
    assert out["new_classifier_W"].dtype == torch.float64
    assert out["loss"].shape == ()
    assert out["loss"].dtype == torch.float64
