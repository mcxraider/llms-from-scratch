"""Reference-parity tests for step 10 (Fine-tuning Step): the loss must equal F.cross_entropy on the [CLS] logits."""

import pytest
import torch
import torch.nn.functional as F

from components.heads.sequence_classification import bert_fine_tuning_step


@pytest.mark.parametrize(
    "B, S, H, C, dtype, scale",
    [
        (1, 3, 4, 2, torch.float32, 1.0),
        (8, 5, 16, 4, torch.float32, 3.0),
        (4, 2, 8, 7, torch.float64, 1.0),
        (32, 4, 10, 3, torch.float64, 10.0),
    ],
)
def test_loss_matches_cross_entropy(B, S, H, C, dtype, scale):
    gen = torch.Generator().manual_seed(B + S + H + C)
    hidden_states = torch.randn(B, S, H, generator=gen, dtype=dtype) * scale
    labels = torch.randint(0, C, (B,), generator=gen)
    W = torch.randn(H, C, generator=gen, dtype=dtype)
    b = torch.randn(C, generator=gen, dtype=dtype)

    expected = F.cross_entropy(hidden_states[:, 0, :] @ W + b, labels)
    out = bert_fine_tuning_step(hidden_states, labels, W, b, 0.1)

    assert out["loss"].shape == expected.shape
    assert out["loss"].dtype == expected.dtype
    torch.testing.assert_close(out["loss"], expected)
