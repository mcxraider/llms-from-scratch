"""Unit tests for step 04 (BERT): training/objectives/masked_language_modeling.py::apply_mlm_mask.

Token ids are real bert-base-uncased ids: [CLS]=101, [SEP]=102, [MASK]=103,
my=2026, dog=3899, is=2003, hairy=15892, hello=7592, world=2088, great=2307, day=2154.
Expected values are worked out by hand from the 80/10/10 rule in the step file.
"""

import random

import torch

from training.objectives.masked_language_modeling import apply_mlm_mask

T, F = True, False


def t64(x):
    return torch.tensor(x, dtype=torch.int64)


def check(out, masked_ids, labels):
    assert isinstance(out, dict)
    assert set(out.keys()) == {"masked_ids", "labels"}
    for key, want in (("masked_ids", masked_ids), ("labels", labels)):
        got = out[key]
        assert isinstance(got, torch.Tensor)
        assert got.dtype == torch.int64, f"{key} must be torch.int64, got {got.dtype}"
        assert got.shape == want.shape
        torch.testing.assert_close(got, want)


def test_example_1():
    out = apply_mlm_mask(
        token_ids=t64([101, 2026, 3899, 2003, 15892, 102]),
        mask_positions=torch.tensor([F, F, F, F, T, F]),
        replace_probs=torch.tensor([0.5, 0.5, 0.5, 0.5, 0.3, 0.5]),
        random_tokens=t64([1996, 1996, 1996, 1996, 1996, 1996]),
    )
    check(out,
          t64([101, 2026, 3899, 2003, 103, 102]),
          t64([-100, -100, -100, -100, 15892, -100]))


def test_example_2():
    out = apply_mlm_mask(
        token_ids=t64([101, 2026, 3899, 2003, 15892, 102]),
        mask_positions=torch.tensor([F, T, T, T, F, F]),
        replace_probs=torch.tensor([0.0, 0.1, 0.85, 0.95, 0.0, 0.0]),
        random_tokens=t64([1996, 2003, 6207, 2154, 2307, 1037]),
    )
    check(out,
          t64([101, 103, 6207, 2003, 15892, 102]),
          t64([-100, 2026, 3899, 2003, -100, -100]))


def test_example_3():
    out = apply_mlm_mask(
        token_ids=t64([[101, 7592, 2088, 102], [101, 2307, 2154, 102]]),
        mask_positions=torch.tensor([[F, T, T, F], [F, T, T, F]]),
        replace_probs=torch.tensor([[0.0, 0.8, 0.9, 0.0], [0.5, 0.79, 0.89, 0.2]]),
        random_tokens=t64([[1996, 4937, 3899, 1012], [1037, 2158, 2214, 1010]]),
    )
    check(out,
          t64([[101, 4937, 2088, 102], [101, 103, 2214, 102]]),
          t64([[-100, 7592, 2088, -100], [-100, 2307, 2154, -100]]))


def test_boundary_r_0_8_gives_random_token():
    for dtype in (torch.float32, torch.float64):
        out = apply_mlm_mask(
            token_ids=t64([101, 7592, 102]),
            mask_positions=torch.tensor([F, T, F]),
            replace_probs=torch.tensor([0.0, 0.8, 0.0], dtype=dtype),
            random_tokens=t64([1, 4937, 1]),
        )
        check(out, t64([101, 4937, 102]), t64([-100, 7592, -100]))


def test_boundary_r_0_9_keeps_token():
    for dtype in (torch.float32, torch.float64):
        out = apply_mlm_mask(
            token_ids=t64([101, 7592, 102]),
            mask_positions=torch.tensor([F, T, F]),
            replace_probs=torch.tensor([0.0, 0.9, 0.0], dtype=dtype),
            random_tokens=t64([1, 4937, 1]),
        )
        check(out, t64([101, 7592, 102]), t64([-100, 7592, -100]))


def test_boundary_r_0_just_selected_and_unselected():
    # r = 0 at a selected position masks it; r = 0 at an unselected position changes nothing.
    out = apply_mlm_mask(
        token_ids=t64([2026, 3899]),
        mask_positions=torch.tensor([T, F]),
        replace_probs=torch.tensor([0.0, 0.0]),
        random_tokens=t64([1996, 1996]),
    )
    check(out, t64([103, 3899]), t64([2026, -100]))


def test_unselected_positions_ignore_every_branch():
    # Each unselected position has an r that would trigger a different branch if selected.
    out = apply_mlm_mask(
        token_ids=t64([101, 2026, 3899, 2003, 102]),
        mask_positions=torch.tensor([F, F, F, F, F]),
        replace_probs=torch.tensor([0.0, 0.5, 0.8, 0.85, 0.99]),
        random_tokens=t64([1996, 1996, 1996, 1996, 1996]),
    )
    check(out, t64([101, 2026, 3899, 2003, 102]), t64([-100, -100, -100, -100, -100]))


def test_custom_mask_token_id():
    out = apply_mlm_mask(
        token_ids=t64([5, 6, 7]),
        mask_positions=torch.tensor([T, T, F]),
        replace_probs=torch.tensor([0.2, 0.95, 0.2]),
        random_tokens=t64([9, 9, 9]),
        mask_token_id=4,
    )
    check(out, t64([4, 6, 7]), t64([5, 6, -100]))


def test_return_structure():
    out = apply_mlm_mask(
        token_ids=t64([101, 2026, 102]),
        mask_positions=torch.tensor([F, T, F]),
        replace_probs=torch.tensor([0.0, 0.5, 0.0]),
        random_tokens=t64([1996, 1996, 1996]),
    )
    assert type(out) is dict
    assert set(out.keys()) == {"masked_ids", "labels"}
    assert out["masked_ids"].dtype == torch.int64
    assert out["labels"].dtype == torch.int64
    assert out["masked_ids"].shape == (3,)
    assert out["labels"].shape == (3,)


def test_inputs_not_mutated():
    token_ids = t64([101, 2026, 3899, 2003, 102])
    mask_positions = torch.tensor([F, T, T, T, F])
    replace_probs = torch.tensor([0.0, 0.1, 0.85, 0.95, 0.0])
    random_tokens = t64([1996, 2003, 6207, 2154, 1037])
    before = [x.clone() for x in (token_ids, mask_positions, replace_probs, random_tokens)]
    out = apply_mlm_mask(token_ids, mask_positions, replace_probs, random_tokens)
    for x, b in zip((token_ids, mask_positions, replace_probs, random_tokens), before):
        assert torch.equal(x, b)
    check(out, t64([101, 103, 6207, 2003, 102]), t64([-100, 2026, 3899, 2003, -100]))


def test_forbidden_random_draws(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("apply_mlm_mask must not draw random numbers; randomness is passed in")

    for name in ("rand", "rand_like", "randint", "randint_like", "randn", "randn_like", "bernoulli", "multinomial", "randperm"):
        monkeypatch.setattr(torch, name, forbidden)
    monkeypatch.setattr(torch.Tensor, "bernoulli_", forbidden)
    monkeypatch.setattr(torch.Tensor, "uniform_", forbidden)
    for name in ("random", "randint", "randrange", "choice", "choices", "sample", "shuffle", "uniform"):
        monkeypatch.setattr(random, name, forbidden)
    out = apply_mlm_mask(
        token_ids=t64([101, 2026, 102]),
        mask_positions=torch.tensor([F, T, F]),
        replace_probs=torch.tensor([0.0, 0.85, 0.0]),
        random_tokens=t64([1996, 6207, 1996]),
    )
    check(out, t64([101, 6207, 102]), t64([-100, 2026, -100]))
