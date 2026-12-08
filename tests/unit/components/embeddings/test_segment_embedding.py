"""Unit tests for step 05 (BERT embeddings): the step file examples, boundaries and forbidden APIs."""

import pytest
import torch
import torch.nn.functional as F

from components.embeddings.segment_embedding import bert_embeddings


def _t(values):
    return torch.tensor(values, dtype=torch.float32)


def _ids(values):
    return torch.tensor(values, dtype=torch.int64)


def test_example_1():
    tok = _t([[0, 0], [1, 2], [3, 4]])
    pos = _t([[10, 20], [30, 40], [50, 60]])
    seg = _t([[100, 100], [200, 200]])
    out = bert_embeddings(_ids([[1, 1]]), _ids([[0, 1]]), tok, pos, seg)
    expected = _t([[[111, 122], [231, 242]]])
    assert out.shape == (1, 2, 2)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected)


def test_example_2():
    tok = _t([[1, 0], [0, 1], [2, 2]])
    pos = _t([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]])
    seg = _t([[0, 0], [-1, -1]])
    out = bert_embeddings(_ids([[2, 0], [1, 2]]), _ids([[0, 0], [1, 1]]), tok, pos, seg)
    expected = _t([[[2.1, 2.2], [1.3, 0.4]], [[-0.9, 0.2], [1.3, 1.4]]])
    assert out.shape == (2, 2, 2)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected)


def test_example_3():
    tok = _t([[0.5, -0.5, 1.0], [0.25, 0.0, -0.25], [-1.0, 2.0, 0.5]])
    pos = _t([
        [0.01, 0.02, 0.03],
        [0.04, 0.05, 0.06],
        [0.07, 0.08, 0.09],
        [0.10, 0.11, 0.12],
        [0.13, 0.14, 0.15],
    ])
    seg = _t([[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]])
    out = bert_embeddings(_ids([[0, 2, 1]]), _ids([[0, 0, 1]]), tok, pos, seg)
    expected = _t([[[0.51, -0.48, 1.03], [-0.96, 2.05, 0.56], [0.82, 0.58, 0.34]]])
    assert out.shape == (1, 3, 3)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected)


def test_boundary_position_table_exactly_seq_len():
    # P == S: every position row is used, none is skipped.
    tok = _t([[0, 0], [1, 1]])
    pos = _t([[1, 0], [0, 1], [2, 2]])
    seg = _t([[0, 0], [0, 0]])
    out = bert_embeddings(_ids([[1, 1, 1]]), _ids([[0, 0, 0]]), tok, pos, seg)
    expected = _t([[[2, 1], [1, 2], [3, 3]]])
    assert out.shape == (1, 3, 2)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected)


def test_boundary_single_position():
    # S == 1 uses position row 0 only, whatever P is.
    tok = _t([[1.0, 2.0], [3.0, 4.0]])
    pos = _t([[0.5, 0.5], [9.0, 9.0], [9.0, 9.0]])
    seg = _t([[0.0, 1.0], [1.0, 0.0]])
    out = bert_embeddings(_ids([[1], [0]]), _ids([[1], [0]]), tok, pos, seg)
    expected = _t([[[4.5, 4.5]], [[1.5, 3.5]]])
    assert out.shape == (2, 1, 2)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected)


def test_same_token_different_positions_differ():
    tok = _t([[0, 0], [1, 1]])
    pos = _t([[0, 0], [5, 5]])
    seg = _t([[0, 0], [0, 0]])
    out = bert_embeddings(_ids([[1, 1]]), _ids([[0, 0]]), tok, pos, seg)
    assert out.shape == (1, 2, 2)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _t([[[1, 1], [6, 6]]]))


def test_forbidden_embedding_functional(monkeypatch):
    def _forbidden(*args, **kwargs):
        raise AssertionError("F.embedding / nn.Embedding is forbidden in this step: index the tables directly")

    monkeypatch.setattr(F, "embedding", _forbidden)
    tok = _t([[0, 0], [1, 2], [3, 4]])
    pos = _t([[10, 20], [30, 40], [50, 60]])
    seg = _t([[100, 100], [200, 200]])
    out = bert_embeddings(_ids([[1, 1]]), _ids([[0, 1]]), tok, pos, seg)
    assert out.shape == (1, 2, 2)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, _t([[[111, 122], [231, 242]]]))
