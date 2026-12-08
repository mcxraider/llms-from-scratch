# 01 · WordPiece Tokenization

**Difficulty:** Hard · **Paper:** Section 3, "Input/Output Representations" (WordPiece, Wu et al. 2016)

**Implement:** `tokenization/wordpiece.py::wordpiece_tokenize` TODO 1–3

## Problem

BERT reads text as WordPiece tokens from a 30,000-entry vocabulary. A word in the vocabulary stays whole; any other word is split into the longest vocabulary pieces that cover it, and every piece after the first is marked with `##`. Implement `wordpiece_tokenize(text, vocab, unk_token="[UNK]", max_word_length=100)`. It returns the list of pieces for the whole text.

## Spec

For each word $w = w_0 w_1 \dots w_{n-1}$, the pieces are found greedily from left to right. At position $s$, take the longest piece that is in the vocabulary:

$$
e^\star = \max\{\, e \in (s, n] : \mathrm{piece}(s, e) \in V \,\},
\qquad
\mathrm{piece}(s, e) =
\begin{cases}
w_{s:e} & s = 0 \\
\texttt{"\#\#"} + w_{s:e} & s > 0
\end{cases}
$$

then continue from $s = e^\star$, until $s = n$.

- **Pre-processing (given):** lowercase the whole text, then split on whitespace only: `text.lower().split()`. Punctuation is *not* split off, so `"un,aff"` is one word.
- **Long words:** a word with `len(word) > max_word_length` becomes one `unk_token` without being searched. A word of exactly `max_word_length` characters is tokenized normally.
- **Greedy longest-match-first:** at each position, try the longest remaining substring first and shrink it one character at a time. The first match wins. Do not look ahead to check whether a shorter piece would let the rest of the word match.
- **`##` prefix:** the first piece of a word is looked up bare (`"un"`). Every later piece is looked up with `"##"` in front (`"##aff"`), and that prefixed string is what goes in the output.
- **Failure:** if no piece matches at some position, the *whole word* becomes a single `unk_token`. Pieces already found for that word are dropped. The other words are not affected.
- **Vocabulary:** `vocab` is a `dict[str, int]`. Only membership (`piece in vocab`) matters; the ids are ignored.
- **Output:** a Python `list` of `str`, the pieces of every word in order.

The default `max_word_length=100` follows the HuggingFace `BertTokenizer`; Google's original BERT code uses 200. Real BERT also splits punctuation and strips accents before WordPiece; this step leaves that out.

## Examples

**Example 1**

```
Input:  text = "unaffable"
        vocab = {"un", "##aff", "##able", "##a", "##ff", "##ble"}   (as dict keys)
Output: ["un", "##aff", "##able"]
```

Explanation: at position 0 the longest match is `"un"`. At position 2 the search tries `"##affable"`, `"##affabl"`, …, and stops at `"##aff"`, before ever reaching `"##a"`. At position 5 `"##able"` matches. A shortest-match search would give the wrong split `["un", "##a", "##ff", "##a", "##ble"]`.

**Example 2**

```
Input:  text = "known mystery"
        vocab = {"known", "my", "##ster"}
Output: ["known", "[UNK]"]
```

Explanation: `"mystery"` starts as `"my"`, then `"##ster"`, but nothing matches the final `"y"` (`"##y"` is not in the vocab). The whole word becomes one `[UNK]`. Keeping the pieces found before the failure would give the wrong output `["known", "my", "##ster", "[UNK]"]`.

**Example 3**

```
Input:  text = "He likes PLAYING  unaffable"
        vocab = {"he", "likes", "play", "##ing", "##in", "p", "##l",
                 "un", "##aff", "##able", "##a", "##ff", "##ble"}
Output: ["he", "likes", "play", "##ing", "un", "##aff", "##able"]
```

Explanation: the text is lowercased first, and the double space is just whitespace. `"playing"` is not in the vocab, so the longest match at 0 is `"play"`, then `"##ing"` (which beats `"##in"`). Skipping the lowercasing would give `["[UNK]", "likes", "[UNK]", "un", "##aff", "##able"]`, because `"He"` and `"PLAYING"` have no match.

**Example 4**

```
Input:  text = "hello helloo"
        vocab = {"hello", "##o"}
        max_word_length = 5
Output: ["hello", "[UNK]"]
```

Explanation: `"hello"` has exactly 5 characters, so it is tokenized. `"helloo"` has 6 > 5 characters, so it becomes `[UNK]` even though `"hello" + "##o"` would cover it. Using `>=` instead of `>` would give `["[UNK]", "[UNK]"]`; skipping the length check would give `["hello", "hello", "##o"]`.

## Hints

<details><summary>Hint 1</summary>

Work on one word at a time with a `start` index. Each search step produces one piece and moves `start` to where that piece ends. The word is finished when `start == len(word)`.

</details>

<details><summary>Hint 2</summary>

For the search, start `end` at `len(word)` and count it down towards `start + 1`. Build the candidate `word[start:end]`, add `"##"` in front when `start > 0`, and stop at the first candidate found in `vocab`. If the loop runs out, the piece is `None`.

</details>

<details><summary>Hint 3</summary>

```python
end = len(word)
piece = None
while end > start:
    candidate = word[start:end] if start == 0 else "##" + word[start:end]
    if candidate in vocab:
        piece = candidate
        break
    end -= 1
```

On failure, replace `pieces` with `[unk_token]` and `break` out of the `while start < len(word)` loop.

</details>

## Requirements

- [ ] Lowercase and split on whitespace only (the given code does this; keep it).
- [ ] A word longer than `max_word_length` becomes one `unk_token`. A word of exactly that length is tokenized.
- [ ] Greedy longest-match-first at every position.
- [ ] `##` on every piece except the first of each word.
- [ ] A word with any unmatched position becomes exactly one `unk_token`, with no partial pieces.
- [ ] Returns a `list` of `str`.
- [ ] Plain Python string and list operations only. Forbidden: `transformers`, `tokenizers`, `sentencepiece`, or any other tokenizer library.

## Run

```bash
uv run pytest tests/unit/tokenization/test_wordpiece.py
```
