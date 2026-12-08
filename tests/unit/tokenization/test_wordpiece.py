"""Unit tests for step 01 (BERT): tokenization/wordpiece.py::wordpiece_tokenize.

Expected outputs are worked out by hand from the greedy longest-match-first rule.
"""

import sys

from tokenization.wordpiece import wordpiece_tokenize


def as_vocab(tokens):
    """Only membership matters, so the ids are arbitrary."""
    return {tok: i for i, tok in enumerate(tokens)}


UNAFFABLE_VOCAB = as_vocab(["un", "##aff", "##able", "##a", "##ff", "##ble"])


# ---- step file examples (copied exactly) -------------------------------------------------


def test_example_1():
    out = wordpiece_tokenize("unaffable", UNAFFABLE_VOCAB)
    assert out == ["un", "##aff", "##able"]


def test_example_2():
    vocab = as_vocab(["known", "my", "##ster"])
    out = wordpiece_tokenize("known mystery", vocab)
    assert out == ["known", "[UNK]"]


def test_example_3():
    vocab = as_vocab(
        ["he", "likes", "play", "##ing", "##in", "p", "##l",
         "un", "##aff", "##able", "##a", "##ff", "##ble"]
    )
    out = wordpiece_tokenize("He likes PLAYING  unaffable", vocab)
    assert out == ["he", "likes", "play", "##ing", "un", "##aff", "##able"]


def test_example_4():
    vocab = as_vocab(["hello", "##o"])
    out = wordpiece_tokenize("hello helloo", vocab, max_word_length=5)
    assert out == ["hello", "[UNK]"]


# ---- boundaries ----------------------------------------------------------------------------


def test_boundary_word_of_exactly_max_word_length_is_tokenized():
    vocab = as_vocab(["a", "##a"])
    out = wordpiece_tokenize("a" * 100, vocab)
    assert out == ["a"] + ["##a"] * 99


def test_boundary_word_one_over_max_word_length_is_unk():
    vocab = as_vocab(["a", "##a"])
    out = wordpiece_tokenize("a" * 101 + " a", vocab)
    assert out == ["[UNK]", "a"]


def test_boundary_first_piece_has_no_prefix():
    # Only "##un" exists, but the first piece of a word is looked up without "##".
    vocab = as_vocab(["##un", "##aff", "##able"])
    assert wordpiece_tokenize("unaffable", vocab) == ["[UNK]"]


def test_boundary_continuation_pieces_need_prefix():
    # "aff" and "able" exist only without "##", so they cannot continue a word.
    vocab = as_vocab(["un", "aff", "able"])
    assert wordpiece_tokenize("unaffable aff", vocab) == ["[UNK]", "aff"]


def test_boundary_whole_word_beats_its_pieces():
    vocab = as_vocab(["playing", "play", "##ing"])
    assert wordpiece_tokenize("playing", vocab) == ["playing"]


def test_boundary_failure_on_last_character_discards_whole_word():
    vocab = as_vocab(["un", "##aff", "##abl"])
    # un + ##aff + ##abl, then no piece for "e": the whole word is one [UNK].
    assert wordpiece_tokenize("unaffable un", vocab) == ["[UNK]", "un"]


def test_boundary_single_character_word():
    vocab = as_vocab(["a", "i"])
    assert wordpiece_tokenize("a i o", vocab) == ["a", "i", "[UNK]"]


# ---- spec rules ----------------------------------------------------------------------------


def test_mixed_case_is_lowercased():
    assert wordpiece_tokenize("UnAfFaBlE", UNAFFABLE_VOCAB) == ["un", "##aff", "##able"]


def test_split_on_whitespace_only():
    # Punctuation is not split off: "," is matched as an ordinary continuation piece.
    vocab = as_vocab(["un", "##,", "##aff", "known"])
    out = wordpiece_tokenize("un,aff\tknown\nknown", vocab)
    assert out == ["un", "##,", "##aff", "known", "known"]


def test_custom_unk_token():
    vocab = as_vocab(["known", "my", "##ster"])
    out = wordpiece_tokenize("known mystery", vocab, unk_token="<unk>")
    assert out == ["known", "<unk>"]


def test_vocab_ids_are_ignored():
    tokens = ["un", "##aff", "##able", "##a", "##ff", "##ble"]
    out = wordpiece_tokenize("unaffable", {tok: 0 for tok in tokens})
    assert out == ["un", "##aff", "##able"]


# ---- return structure ----------------------------------------------------------------------


def test_return_structure():
    out = wordpiece_tokenize("unaffable mystery", UNAFFABLE_VOCAB)
    assert type(out) is list
    assert all(type(tok) is str for tok in out)
    assert out == ["un", "##aff", "##able", "[UNK]"]


# ---- forbidden APIs ------------------------------------------------------------------------


def test_forbidden_library_tokenizers(monkeypatch):
    # A None entry in sys.modules makes `import transformers` / `import tokenizers` raise.
    for name in ["transformers", "tokenizers", "sentencepiece"]:
        monkeypatch.setitem(sys.modules, name, None)
    assert wordpiece_tokenize("unaffable", UNAFFABLE_VOCAB) == ["un", "##aff", "##able"]
