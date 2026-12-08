"""Unit tests for step 03 (BERT): data/collators/bert_inputs.py::pack_sentence_pair.

Token ids are real bert-base-uncased ids ([PAD]=0, [CLS]=101, [SEP]=102, [MASK]=103).
Expected outputs are written out by hand from the layout [CLS] A [SEP] B [SEP] [PAD]...
"""

import sys

import pytest
import torch

from data.collators.bert_inputs import pack_sentence_pair

KEYS = {"input_ids", "segment_ids", "attention_mask"}


def check(out, input_ids, segment_ids, attention_mask):
    assert set(out) == KEYS
    for key, values in [("input_ids", input_ids), ("segment_ids", segment_ids), ("attention_mask", attention_mask)]:
        expected = torch.tensor(values, dtype=torch.int64)
        assert out[key].shape == expected.shape, key
        assert out[key].dtype == torch.int64, key
        torch.testing.assert_close(out[key], expected, msg=key)


# ---- step file examples (copied exactly) -------------------------------------------------


def test_example_1():
    # "hello" / "world"
    out = pack_sentence_pair([7592], [2088], max_length=6)
    check(
        out,
        input_ids=[101, 7592, 102, 2088, 102, 0],
        segment_ids=[0, 0, 0, 1, 1, 0],
        attention_mask=[1, 1, 1, 1, 1, 0],
    )


def test_example_2():
    # Figure 2: "my dog is cute" / "he likes play ##ing", an exact fit.
    out = pack_sentence_pair([2026, 3899, 2003, 10140], [2002, 7777, 2377, 2075], max_length=11)
    check(
        out,
        input_ids=[101, 2026, 3899, 2003, 10140, 102, 2002, 7777, 2377, 2075, 102],
        segment_ids=[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        attention_mask=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    )


def test_example_3():
    # "the man went to [MASK] store" / "he bought milk"
    out = pack_sentence_pair([1996, 2158, 2253, 2000, 103, 3573], [2002, 4149, 6501], max_length=14)
    check(
        out,
        input_ids=[101, 1996, 2158, 2253, 2000, 103, 3573, 102, 2002, 4149, 6501, 102, 0, 0],
        segment_ids=[0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0],
        attention_mask=[1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
    )


# ---- boundaries ----------------------------------------------------------------------------


def test_boundary_exact_fit_has_no_padding():
    out = pack_sentence_pair([2026, 3899], [2002], max_length=6)
    check(
        out,
        input_ids=[101, 2026, 3899, 102, 2002, 102],
        segment_ids=[0, 0, 0, 0, 1, 1],
        attention_mask=[1, 1, 1, 1, 1, 1],
    )


def test_boundary_one_position_short_raises():
    # 2 + 1 + 3 = 6 positions fit in max_length=6 ...
    out = pack_sentence_pair([2026, 3899], [2002], max_length=6)
    assert out["input_ids"].shape == (6,)
    # ... but not in max_length=5.
    with pytest.raises(ValueError):
        pack_sentence_pair([2026, 3899], [2002], max_length=5)


def test_boundary_unequal_sentence_lengths():
    # A is long, B is a single token: the segment switch follows the first [SEP], not the midpoint.
    out = pack_sentence_pair([1996, 2158, 2253, 2000, 3573], [2002], max_length=10)
    check(
        out,
        input_ids=[101, 1996, 2158, 2253, 2000, 3573, 102, 2002, 102, 0],
        segment_ids=[0, 0, 0, 0, 0, 0, 0, 1, 1, 0],
        attention_mask=[1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
    )


def test_boundary_heavy_padding():
    out = pack_sentence_pair([7592], [2088], max_length=10)
    check(
        out,
        input_ids=[101, 7592, 102, 2088, 102, 0, 0, 0, 0, 0],
        segment_ids=[0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
        attention_mask=[1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
    )


# ---- spec rules ----------------------------------------------------------------------------


def test_custom_special_ids():
    # Non-default ids catch hard-coded 101 / 102 / 0.
    out = pack_sentence_pair([7, 8], [9], max_length=8, cls_id=1, sep_id=2, pad_id=5)
    check(
        out,
        input_ids=[1, 7, 8, 2, 9, 2, 5, 5],
        segment_ids=[0, 0, 0, 0, 1, 1, 0, 0],
        attention_mask=[1, 1, 1, 1, 1, 1, 0, 0],
    )


def test_inputs_are_not_mutated():
    ids_a, ids_b = [7592], [2088]
    pack_sentence_pair(ids_a, ids_b, max_length=8)
    assert ids_a == [7592] and ids_b == [2088]


# ---- return structure ----------------------------------------------------------------------


def test_return_structure():
    out = pack_sentence_pair([7592], [2088], max_length=7)
    assert type(out) is dict
    assert set(out) == KEYS
    for key in KEYS:
        assert isinstance(out[key], torch.Tensor), key
        assert out[key].dtype == torch.int64, key
        assert out[key].shape == (7,), key


# ---- forbidden APIs ------------------------------------------------------------------------


def test_forbidden_library_tokenizers(monkeypatch):
    # A None entry in sys.modules makes `import transformers` / `import tokenizers` raise.
    for name in ["transformers", "tokenizers"]:
        monkeypatch.setitem(sys.modules, name, None)
    out = pack_sentence_pair([7592], [2088], max_length=6)
    check(
        out,
        input_ids=[101, 7592, 102, 2088, 102, 0],
        segment_ids=[0, 0, 0, 1, 1, 0],
        attention_mask=[1, 1, 1, 1, 1, 0],
    )
