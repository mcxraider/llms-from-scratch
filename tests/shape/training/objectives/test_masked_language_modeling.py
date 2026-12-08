"""Shape tests for step 04 (BERT): apply_mlm_mask on batched and float64 inputs."""

import torch

from training.objectives.masked_language_modeling import apply_mlm_mask

T, F = True, False


def t64(x):
    return torch.tensor(x, dtype=torch.int64)


def test_batch_of_three_unequal_batch_and_length():
    # B=3, S=5 (B != S). Row 0: one of each branch; row 1: nothing selected; row 2: everything selected.
    token_ids = t64([
        [101, 2026, 3899, 2003, 102],
        [101, 7592, 2088, 1012, 102],
        [2307, 2154, 2005, 1037, 3231],
    ])
    mask_positions = torch.tensor([
        [F, T, T, T, F],
        [F, F, F, F, F],
        [T, T, T, T, T],
    ])
    replace_probs = torch.tensor([
        [0.0, 0.0, 0.8, 0.9, 0.0],
        [0.0, 0.1, 0.85, 0.95, 0.0],
        [0.79999, 0.8, 0.89999, 0.9, 0.5],
    ])
    random_tokens = t64([
        [11, 12, 13, 14, 15],
        [21, 22, 23, 24, 25],
        [31, 32, 33, 34, 35],
    ])
    out = apply_mlm_mask(token_ids, mask_positions, replace_probs, random_tokens)

    expected_masked = t64([
        [101, 103, 13, 2003, 102],
        [101, 7592, 2088, 1012, 102],
        [103, 32, 33, 1037, 103],
    ])
    expected_labels = t64([
        [-100, 2026, 3899, 2003, -100],
        [-100, -100, -100, -100, -100],
        [2307, 2154, 2005, 1037, 3231],
    ])
    for key, want in (("masked_ids", expected_masked), ("labels", expected_labels)):
        assert out[key].shape == (3, 5)
        assert out[key].dtype == torch.int64
        torch.testing.assert_close(out[key], want)


def test_float64_probs_give_int64_outputs():
    token_ids = t64([[101, 2026, 102], [101, 3899, 102]])
    mask_positions = torch.tensor([[F, T, F], [F, T, F]])
    replace_probs = torch.tensor([[0.0, 0.8, 0.0], [0.0, 0.9, 0.0]], dtype=torch.float64)
    random_tokens = t64([[1, 4937, 1], [1, 4937, 1]])
    out = apply_mlm_mask(token_ids, mask_positions, replace_probs, random_tokens)
    for key in ("masked_ids", "labels"):
        assert out[key].shape == (2, 3)
        assert out[key].dtype == torch.int64
    torch.testing.assert_close(out["masked_ids"], t64([[101, 4937, 102], [101, 3899, 102]]))
    torch.testing.assert_close(out["labels"], t64([[-100, 2026, -100], [-100, 3899, -100]]))


def test_single_column_batch():
    # (B, 1): batch of one-token sequences, all selected.
    out = apply_mlm_mask(
        token_ids=t64([[2026], [3899], [2003], [15892]]),
        mask_positions=torch.tensor([[T], [T], [T], [F]]),
        replace_probs=torch.tensor([[0.1], [0.85], [0.95], [0.1]]),
        random_tokens=t64([[7], [8], [9], [10]]),
    )
    assert out["masked_ids"].shape == (4, 1)
    assert out["labels"].shape == (4, 1)
    assert out["masked_ids"].dtype == torch.int64 and out["labels"].dtype == torch.int64
    torch.testing.assert_close(out["masked_ids"], t64([[103], [8], [2003], [15892]]))
    torch.testing.assert_close(out["labels"], t64([[2026], [3899], [2003], [-100]]))
