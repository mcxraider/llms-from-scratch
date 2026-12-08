"""Shape tests for step 03 (BERT): every output has shape (max_length,) and dtype int64."""

import pytest
import torch

from data.collators.bert_inputs import pack_sentence_pair


@pytest.mark.parametrize(
    "len_a, len_b, max_length",
    [(1, 1, 5), (1, 1, 32), (7, 2, 12), (2, 7, 12), (20, 30, 53), (20, 30, 128)],
)
def test_shapes_and_counts(len_a, len_b, max_length):
    ids_a = list(range(1000, 1000 + len_a))
    ids_b = list(range(2000, 2000 + len_b))
    out = pack_sentence_pair(ids_a, ids_b, max_length)
    for key in ["input_ids", "segment_ids", "attention_mask"]:
        assert out[key].shape == (max_length,), key
        assert out[key].dtype == torch.int64, key
    num_real = len_a + len_b + 3
    # Hand-derived counts: mask ones = real positions; segment ones = B plus its closing [SEP].
    assert int(out["attention_mask"].sum()) == num_real
    assert int(out["segment_ids"].sum()) == len_b + 1
    assert int((out["input_ids"] == 0).sum()) == max_length - num_real
    assert int((out["input_ids"] == 102).sum()) == 2
