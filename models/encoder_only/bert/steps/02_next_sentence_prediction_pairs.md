# 02 · Next Sentence Prediction Pairs

**Difficulty:** Medium · **Paper:** Section 3.1, "Task #2: Next Sentence Prediction (NSP)"

**Implement:** `training/objectives/next_sentence_prediction.py::create_nsp_pairs` TODO 1–2

## Problem

BERT's second pre-training task asks the model whether sentence B really follows sentence A. "When choosing the sentences A and B for each pre-training example, 50% of the time B is the actual next sentence that follows A (labeled as `IsNext`), and 50% of the time it is a random sentence from the corpus (labeled as `NotNext`)." The sampling is done by the caller. You get the chosen pairs as index tuples, and for each one you look up the two sentences and label the pair.

## Spec

A corpus is a list of documents, and each document is a list of sentences in reading order. For each spec $(d_a, s_a, d_b, s_b)$:

$$
A = \text{documents}[d_a][s_a], \qquad B = \text{documents}[d_b][s_b], \qquad
\text{is\_next} = \begin{cases} 1 & d_b = d_a \ \text{and}\ s_b = s_a + 1 \\ 0 & \text{otherwise} \end{cases}
$$

- `documents`: `list[list[str]]`. `pair_specs`: a list of `(doc_a, sent_a, doc_b, sent_b)` tuples of non-negative ints that are all valid indices.
- Return a `list` with one `dict` per spec, **in the same order as `pair_specs`**.
- Each dict has exactly the keys `{"sentence_a", "sentence_b", "is_next"}`.
- `sentence_a` and `sentence_b` are the sentences as stored in `documents`, not indices.
- `is_next` is a Python `int` (`1` or `0`). It is not a `bool` and not a tensor.
- Both conditions are needed. Sentences are never adjacent across a document boundary, even when they sit next to each other in the corpus: the last sentence of document 0 followed by the first sentence of document 1 is `NotNext`. Order matters too, so the *previous* sentence ($s_b = s_a - 1$) is `NotNext`, and so is the same sentence ($s_b = s_a$).
- `documents` is not modified.

## Examples

**Example 1**

```
Input:
  documents  = [["the man went to the store .", "he bought a gallon of milk ."],
                ["penguins are flightless birds ."]]
  pair_specs = [(0, 0, 0, 1), (0, 0, 1, 0)]
Output:
  [{"sentence_a": "the man went to the store .", "sentence_b": "he bought a gallon of milk .",    "is_next": 1},
   {"sentence_a": "the man went to the store .", "sentence_b": "penguins are flightless birds .", "is_next": 0}]
```

Explanation: these are the paper's own examples. The first pair is the same document with $s_b = 0 + 1$, so it is `IsNext`. The second takes B from another document, so it is `NotNext`.

**Example 2**

```
Input:
  documents  = [["i went to the park .", "the sun was shining .", "we ate ice cream ."],
                ["the stock market fell .", "investors were worried .", "analysts expect a rebound ."]]
  pair_specs = [(0, 0, 1, 1), (0, 0, 0, 2), (0, 1, 1, 1), (1, 0, 1, 1)]
Output:
  [{"sentence_a": "i went to the park .",    "sentence_b": "investors were worried .", "is_next": 0},
   {"sentence_a": "i went to the park .",    "sentence_b": "we ate ice cream .",       "is_next": 0},
   {"sentence_a": "the sun was shining .",   "sentence_b": "investors were worried .", "is_next": 0},
   {"sentence_a": "the stock market fell .", "sentence_b": "investors were worried .", "is_next": 1}]
```

Explanation: this example covers the three classic wrong answers. Pair 1 has the right index ($s_b = s_a + 1$) but the wrong document. Pair 2 is the same document but skips by 2. Pair 3 uses the same sentence index in a different document. Only pair 4 is `IsNext`. Checking only `sent_b == sent_a + 1` and forgetting the document check would wrongly give `is_next = 1` for pair 1, so the labels would be `[1, 0, 0, 1]`.

**Example 3**

```
Input:
  documents  = (same as Example 2)
  pair_specs = [(1, 2, 1, 1), (0, 1, 0, 1), (0, 2, 1, 0), (0, 1, 0, 2), (1, 1, 1, 2)]
Output:
  [{"sentence_a": "analysts expect a rebound .", "sentence_b": "investors were worried .",    "is_next": 0},
   {"sentence_a": "the sun was shining .",       "sentence_b": "the sun was shining .",       "is_next": 0},
   {"sentence_a": "we ate ice cream .",          "sentence_b": "the stock market fell .",     "is_next": 0},
   {"sentence_a": "the sun was shining .",       "sentence_b": "we ate ice cream .",          "is_next": 1},
   {"sentence_a": "investors were worried .",    "sentence_b": "analysts expect a rebound .", "is_next": 1}]
```

Explanation: pair 1 is the previous sentence, which is in the wrong order. Pair 2 pairs a sentence with itself. Pair 3 is the last sentence of document 0 followed by the first sentence of document 1: they are adjacent if you flatten the corpus into one list, but they are in different documents. Testing adjacency with `abs(sent_b - sent_a) == 1` would wrongly label pair 1 as `IsNext`. Returning `doc_a == doc_b and sent_b == sent_a + 1` directly gives `True`/`False`, which fails the "Python `int`" rule even though `True == 1`.

## Hints

<details><summary>Hint 1</summary>

The function doesn't choose anything random. Each spec already says which two sentences make the pair. Your job is to fetch them and decide whether B is the true continuation of A.

</details>

<details><summary>Hint 2</summary>

`documents[doc_a]` is a list of sentences, so a sentence is reached with two indexing steps. For the label, write down both conditions that must hold at the same time: one about documents and one about sentence indices.

</details>

<details><summary>Hint 3</summary>

`sentence_a = documents[doc_a][sent_a]`, and the same for B. Then `is_next = 1 if (doc_b == doc_a and sent_b == sent_a + 1) else 0`. Wrapping the bool in `int(...)` works too.

</details>

## Requirements

- [ ] Use ordinary Python list and string operations. No torch is needed, and none should be used.
- [ ] Return one dict per spec, in the order of `pair_specs`, with exactly the keys `sentence_a`, `sentence_b`, `is_next`.
- [ ] `is_next` is a Python `int`, `1` only for same document and `sent_b == sent_a + 1`.
- [ ] Don't sample, shuffle or draw random numbers (`random`, `torch.rand*`). The pairs are given.
- [ ] Don't modify `documents`.

## Run

```bash
uv run pytest tests/unit/training/objectives/test_next_sentence_prediction.py
```
