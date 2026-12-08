"""Unit tests for step 02 (BERT): training/objectives/next_sentence_prediction.py::create_nsp_pairs.

Expected values are worked out by hand from the rule in the step file:
is_next = 1 only when doc_b == doc_a and sent_b == sent_a + 1.
"""

import copy
import random

from training.objectives.next_sentence_prediction import create_nsp_pairs

PAPER_DOCS = [
    ["the man went to the store .", "he bought a gallon of milk ."],
    ["penguins are flightless birds ."],
]

TWO_DOCS = [
    ["i went to the park .", "the sun was shining .", "we ate ice cream ."],
    ["the stock market fell .", "investors were worried .", "analysts expect a rebound ."],
]


def pair(a, b, is_next):
    return {"sentence_a": a, "sentence_b": b, "is_next": is_next}


def assert_pairs_equal(out, expected):
    assert isinstance(out, list)
    assert len(out) == len(expected)
    for got, want in zip(out, expected):
        assert isinstance(got, dict)
        assert set(got.keys()) == {"sentence_a", "sentence_b", "is_next"}
        assert type(got["is_next"]) is int, f"is_next must be a Python int, got {type(got['is_next']).__name__}"
        assert got == want


def test_example_1():
    out = create_nsp_pairs(PAPER_DOCS, [(0, 0, 0, 1), (0, 0, 1, 0)])
    assert_pairs_equal(out, [
        pair("the man went to the store .", "he bought a gallon of milk .", 1),
        pair("the man went to the store .", "penguins are flightless birds .", 0),
    ])


def test_example_2():
    out = create_nsp_pairs(TWO_DOCS, [(0, 0, 1, 1), (0, 0, 0, 2), (0, 1, 1, 1), (1, 0, 1, 1)])
    assert_pairs_equal(out, [
        pair("i went to the park .", "investors were worried .", 0),
        pair("i went to the park .", "we ate ice cream .", 0),
        pair("the sun was shining .", "investors were worried .", 0),
        pair("the stock market fell .", "investors were worried .", 1),
    ])


def test_example_3():
    out = create_nsp_pairs(TWO_DOCS, [(1, 2, 1, 1), (0, 1, 0, 1), (0, 2, 1, 0), (0, 1, 0, 2), (1, 1, 1, 2)])
    assert_pairs_equal(out, [
        pair("analysts expect a rebound .", "investors were worried .", 0),
        pair("the sun was shining .", "the sun was shining .", 0),
        pair("we ate ice cream .", "the stock market fell .", 0),
        pair("the sun was shining .", "we ate ice cream .", 1),
        pair("investors were worried .", "analysts expect a rebound .", 1),
    ])


def test_boundary_right_index_wrong_document():
    # sent_b == sent_a + 1 holds, but B is in another document.
    out = create_nsp_pairs(TWO_DOCS, [(1, 0, 0, 1)])
    assert out == [pair("the stock market fell .", "the sun was shining .", 0)]
    assert type(out[0]["is_next"]) is int


def test_boundary_last_sentence_then_first_of_next_document():
    # Adjacent in the flattened corpus, but crossing a document boundary is NotNext.
    out = create_nsp_pairs(TWO_DOCS, [(0, 2, 1, 0)])
    assert out[0]["is_next"] == 0
    assert type(out[0]["is_next"]) is int


def test_boundary_previous_sentence_is_not_next():
    # sent_b == sent_a - 1: adjacent but in the wrong order.
    out = create_nsp_pairs(TWO_DOCS, [(0, 2, 0, 1)])
    assert out[0]["is_next"] == 0


def test_boundary_same_sentence_is_not_next():
    out = create_nsp_pairs(TWO_DOCS, [(1, 1, 1, 1)])
    assert out[0]["is_next"] == 0


def test_return_structure():
    out = create_nsp_pairs(PAPER_DOCS, [(0, 0, 0, 1), (1, 0, 0, 0)])
    assert type(out) is list
    assert len(out) == 2
    for item in out:
        assert type(item) is dict
        assert set(item.keys()) == {"sentence_a", "sentence_b", "is_next"}
        assert type(item["is_next"]) is int
        assert item["is_next"] in (0, 1)
        assert type(item["sentence_a"]) is str and type(item["sentence_b"]) is str


def test_is_next_is_int_not_bool():
    out = create_nsp_pairs(PAPER_DOCS, [(0, 0, 0, 1), (0, 1, 1, 0)])
    assert [type(p["is_next"]) for p in out] == [int, int]
    assert [p["is_next"] for p in out] == [1, 0]


def test_output_order_follows_pair_specs():
    specs = [(1, 1, 1, 2), (0, 0, 0, 1), (1, 0, 0, 2)]
    out = create_nsp_pairs(TWO_DOCS, specs)
    assert [(p["sentence_a"], p["sentence_b"]) for p in out] == [
        ("investors were worried .", "analysts expect a rebound ."),
        ("i went to the park .", "the sun was shining ."),
        ("the stock market fell .", "we ate ice cream ."),
    ]
    assert [p["is_next"] for p in out] == [1, 1, 0]


def test_documents_not_mutated():
    docs = copy.deepcopy(TWO_DOCS)
    create_nsp_pairs(docs, [(0, 0, 0, 1), (0, 1, 1, 2)])
    assert docs == TWO_DOCS


def test_forbidden_random_draws(monkeypatch):
    # The pairs are given in pair_specs; nothing may be sampled or shuffled.
    def forbidden(*args, **kwargs):
        raise AssertionError("create_nsp_pairs must not draw random numbers; the pairs are passed in")

    for name in ("random", "randint", "randrange", "choice", "choices", "sample", "shuffle", "uniform"):
        monkeypatch.setattr(random, name, forbidden)
    out = create_nsp_pairs(PAPER_DOCS, [(0, 0, 0, 1), (0, 0, 1, 0)])
    assert_pairs_equal(out, [
        pair("the man went to the store .", "he bought a gallon of milk .", 1),
        pair("the man went to the store .", "penguins are flightless birds .", 0),
    ])
