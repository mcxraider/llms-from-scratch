# 03 · Packing a Sentence Pair

**Difficulty:** Medium · **Paper:** Section 3, "Input/Output Representations", Figure 2

**Implement:** `data/collators/bert_inputs.py::pack_sentence_pair` TODO 1–2

## Problem

BERT handles a pair of sentences (for NSP, question answering or entailment) as one sequence: a `[CLS]` token, sentence A, `[SEP]`, sentence B, `[SEP]`. A segment id tells the model which sentence each position belongs to. Implement `pack_sentence_pair(ids_a, ids_b, max_length, cls_id=101, sep_id=102, pad_id=0)`. It builds the packed token ids and segment ids, right-pads them to a fixed length, and returns the attention mask that marks the real positions.

## Spec

With $n_a = |A|$, $n_b = |B|$ and $L$ = `max_length`, the packed sequence is

$$
\text{input\_ids} = [\texttt{CLS}]\; a_1 \dots a_{n_a}\; [\texttt{SEP}]\; b_1 \dots b_{n_b}\; [\texttt{SEP}]\; \underbrace{[\texttt{PAD}] \dots [\texttt{PAD}]}_{L - (n_a + n_b + 3)}
$$

$$
\text{segment\_ids}_i =
\begin{cases}
0 & 0 \le i \le n_a + 1 \quad ([\texttt{CLS}],\ A,\ \text{first } [\texttt{SEP}]) \\
1 & n_a + 2 \le i \le n_a + n_b + 2 \quad (B,\ \text{last } [\texttt{SEP}]) \\
0 & i > n_a + n_b + 2 \quad (\text{padding})
\end{cases}
\qquad
\text{attention\_mask}_i =
\begin{cases}
1 & i \le n_a + n_b + 2 \\
0 & \text{otherwise}
\end{cases}
$$

- **Layout:** exactly one `cls_id` at position 0 and exactly two `sep_id`s. The first `[SEP]` closes sentence A and belongs to segment 0. The last `[SEP]` closes sentence B and belongs to segment 1.
- **Padding:** on the right only. A pad position has token `pad_id`, segment id `0` and attention mask `0`. Every real position, special tokens included, has mask `1`.
- **Length check (given):** if $n_a + n_b + 3 > L$ the function raises `ValueError`. An exact fit ($n_a + n_b + 3 = L$) is valid and has no padding. No truncation is done here.
- **Special ids:** use the `cls_id`, `sep_id` and `pad_id` arguments; don't hard-code them. The defaults are the real `bert-base-uncased` ids: `[PAD]=0`, `[CLS]=101`, `[SEP]=102`. (`[MASK]=103` may appear inside `ids_a` or `ids_b` and is passed through like any other id.)
- **Output:** a `dict` with exactly the keys `"input_ids"`, `"segment_ids"`, `"attention_mask"`. Each value is a `torch.int64` tensor of shape `(max_length,)`. The input lists are not modified.

The paper describes `[CLS]`, `[SEP]` and the sentence A/B embeddings. Padding and the attention mask come from BERT's released code (HuggingFace calls the segment ids `token_type_ids`).

## Examples

**Example 1**

```
Input:  ids_a = [7592]            # "hello"
        ids_b = [2088]            # "world"
        max_length = 6
Output: input_ids      = [101, 7592, 102, 2088, 102, 0]
        segment_ids    = [  0,    0,   0,    1,   1, 0]
        attention_mask = [  1,    1,   1,    1,   1, 0]
```

Explanation: 1 + 1 + 3 = 5 real positions and one pad. The pad has segment 0, not 1. Padding on the left would give the wrong `input_ids = [0, 101, 7592, 102, 2088, 102]`.

**Example 2**

```
Input:  ids_a = [2026, 3899, 2003, 10140]   # "my dog is cute"
        ids_b = [2002, 7777, 2377, 2075]    # "he likes play ##ing"
        max_length = 11
Output: input_ids      = [101, 2026, 3899, 2003, 10140, 102, 2002, 7777, 2377, 2075, 102]
        segment_ids    = [  0,    0,    0,    0,     0,   0,    1,    1,    1,    1,   1]
        attention_mask = [  1,    1,    1,    1,     1,   1,    1,    1,    1,    1,   1]
```

Explanation: this is the input of Figure 2. 4 + 4 + 3 = 11, an exact fit, so there is no padding. The first `[SEP]` (position 5) is still segment 0. Starting segment 1 at the first `[SEP]` would give the wrong `segment_ids = [0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]`.

**Example 3**

```
Input:  ids_a = [1996, 2158, 2253, 2000, 103, 3573]   # "the man went to [MASK] store"
        ids_b = [2002, 4149, 6501]                    # "he bought milk"
        max_length = 14
Output: input_ids      = [101, 1996, 2158, 2253, 2000, 103, 3573, 102, 2002, 4149, 6501, 102, 0, 0]
        segment_ids    = [  0,    0,    0,    0,    0,   0,    0,   0,    1,    1,    1,   1, 0, 0]
        attention_mask = [  1,    1,    1,    1,    1,   1,    1,   1,    1,    1,    1,   1, 0, 0]
```

Explanation: the sentences have different lengths, so segment 1 starts right after the first `[SEP]` (position 7), not at the midpoint. `[MASK]` (103) is an ordinary id here. Padding the segment ids with 1 would give the wrong tail `[…, 1, 1, 1, 1, 1, 1]`.

## Hints

<details><summary>Hint 1</summary>

Build the real part first as two Python lists of the same length, `tokens` and `segments`. Padding is a second, separate step: everything after the last `[SEP]` is filler.

</details>

<details><summary>Hint 2</summary>

`[CLS]` + A + `[SEP]` has `len(ids_a) + 2` positions, all segment 0. B + `[SEP]` has `len(ids_b) + 1` positions, all segment 1. The number of pad positions is `max_length - len(tokens)`, which the given check guarantees is `>= 0`.

</details>

<details><summary>Hint 3</summary>

```python
tokens = [cls_id] + list(ids_a) + [sep_id] + list(ids_b) + [sep_id]
segments = [0] * (len(ids_a) + 2) + [1] * (len(ids_b) + 1)
```

Then compute `num_pad`, build `attention` as `len(tokens)` ones followed by `num_pad` zeros, and extend `tokens` with `pad_id` and `segments` with `0`.

</details>

## Requirements

- [ ] Layout `[CLS] A [SEP] B [SEP]`, then padding.
- [ ] The first `[SEP]` is segment 0; B and the last `[SEP]` are segment 1.
- [ ] Right padding with `pad_id`, segment 0 and mask 0. Every real position has mask 1.
- [ ] An exact fit has no padding; one position too few raises `ValueError` (given).
- [ ] Use the `cls_id`, `sep_id` and `pad_id` arguments, not hard-coded ids.
- [ ] Returns a dict with exactly the keys `"input_ids"`, `"segment_ids"`, `"attention_mask"`, each `torch.int64` of shape `(max_length,)`.
- [ ] Don't modify `ids_a` or `ids_b`.
- [ ] Forbidden: a library tokenizer's pair encoding (`transformers` `BertTokenizer(text_a, text_b)` and the like).

## Run

```bash
uv run pytest tests/unit/data/collators/test_bert_inputs.py tests/shape/data/collators/test_bert_inputs.py
```
