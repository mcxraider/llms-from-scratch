# 04 · Masked Language Modeling

**Difficulty:** Medium · **Paper:** Section 3.1, "Task #1: Masked LM"; Appendix A.1

**Implement:** `training/objectives/masked_language_modeling.py::apply_mlm_mask` TODO 1–3

## Problem

BERT's first pre-training task hides some input tokens and asks the model to recover them. The paper selects 15% of the WordPiece positions at random. "If the i-th token is chosen, we replace the i-th token with (1) the `[MASK]` token 80% of the time (2) a random token 10% of the time (3) the unchanged i-th token 10% of the time." Then the model predicts the original token at every selected position. You implement the corruption and the labels. The random choices are passed in, so the function itself is deterministic.

## Spec

For each position $i$, let $x_i$ be the original id, $m_i \in \{\text{True}, \text{False}\}$ the selection, $r_i \in [0, 1)$ the replacement draw and $\tilde{x}_i$ the random token:

$$
\text{masked\_ids}_i =
\begin{cases}
\texttt{mask\_token\_id} & m_i \ \text{and}\ r_i < 0.8 \\
\tilde{x}_i & m_i \ \text{and}\ 0.8 \le r_i < 0.9 \\
x_i & m_i \ \text{and}\ r_i \ge 0.9 \\
x_i & \text{not } m_i
\end{cases}
\qquad
\text{labels}_i =
\begin{cases}
x_i & m_i \\
-100 & \text{not } m_i
\end{cases}
$$

- Inputs: `token_ids` is `int64` with shape `(S,)` or `(B, S)`. `mask_positions` is `bool`, `replace_probs` is float (float32 or float64) and `random_tokens` is `int64`, all of the same shape. `mask_token_id` defaults to `103`, the `[MASK]` id in `bert-base-uncased`.
- **Each boundary belongs to the interval above it.** $r_i = 0.8$ gives the random token. $r_i = 0.9$ leaves the token unchanged.
- An unselected position keeps its original id **whatever its $r_i$**, including $r_i = 0$.
- Labels hold the original id at **every** selected position, including the 10% that were left unchanged and the 10% replaced by a random token. Everywhere else they hold `-100`, the default `ignore_index` of `torch.nn.CrossEntropyLoss`, so the loss covers only selected positions.
- Return a `dict` with exactly the keys `{"masked_ids", "labels"}`. Both are `torch.int64` tensors with the shape of `token_ids`.
- Don't modify any input in place, and don't draw random numbers.

## Examples

Ids are `bert-base-uncased`: `[CLS]=101`, `[SEP]=102`, `[MASK]=103`, `my=2026`, `dog=3899`, `is=2003`, `hairy=15892`.

**Example 1**

```
Input:
  token_ids      = [101, 2026, 3899, 2003, 15892, 102]          # [CLS] my dog is hairy [SEP]
  mask_positions = [F,   F,    F,    F,    T,     F]
  replace_probs  = [0.5, 0.5,  0.5,  0.5,  0.3,   0.5]
  random_tokens  = [1996, 1996, 1996, 1996, 1996, 1996]
Output:
  masked_ids = [101, 2026, 3899, 2003, 103, 102]
  labels     = [-100, -100, -100, -100, 15892, -100]
```

Explanation: this is the paper's "my dog is hairy → my dog is [MASK]". Only `hairy` is selected, and $0.3 < 0.8$, so it becomes `[MASK]` and its label is the original id 15892. Every other position is unselected, so its id is unchanged and its label is `-100`.

**Example 2**

```
Input:
  token_ids      = [101, 2026, 3899, 2003, 15892, 102]
  mask_positions = [F,   T,    T,    T,    F,     F]
  replace_probs  = [0.0, 0.1,  0.85, 0.95, 0.0,   0.0]
  random_tokens  = [1996, 2003, 6207, 2154, 2307, 1037]
Output:
  masked_ids = [101, 103, 6207, 2003, 15892, 102]
  labels     = [-100, 2026, 3899, 2003, -100, -100]
```

Explanation: one selected position per branch. `my` ($r=0.1$) becomes `[MASK]`, `dog` ($r=0.85$) becomes the random token 6207 (`apple`), and `is` ($r=0.95$) is kept as 2003. All three are labelled with their original ids, including `is`, which didn't change. The unselected positions have $r = 0$. Applying the 80/10/10 rule without checking `mask_positions` would wrongly give `masked_ids = [103, 103, 6207, 2003, 103, 103]`. Labelling only the positions whose id changed would wrongly give `labels = [-100, 2026, 3899, -100, -100, -100]`.

**Example 3** (batched, boundaries)

```
Input:
  token_ids      = [[101, 7592, 2088, 102],                    # [CLS] hello world [SEP]
                    [101, 2307, 2154, 102]]                    # [CLS] great day [SEP]
  mask_positions = [[F, T, T, F],
                    [F, T, T, F]]
  replace_probs  = [[0.0, 0.8,  0.9,  0.0],
                    [0.5, 0.79, 0.89, 0.2]]
  random_tokens  = [[1996, 4937, 3899, 1012],
                    [1037, 2158, 2214, 1010]]
Output:
  masked_ids = [[101, 4937, 2088, 102],
                [101, 103,  2214, 102]]
  labels     = [[-100, 7592, 2088, -100],
                [-100, 2307, 2154, -100]]
```

Explanation: in row 0, $r = 0.8$ falls in the random-token branch (4937) and $r = 0.9$ keeps `world` (2088). In row 1, $0.79 < 0.8$ gives `[MASK]` and $0.89 < 0.9$ gives the random token 2214. Using `<=` instead of `<` for the comparisons would wrongly give row 0 `masked_ids = [101, 103, 3899, 102]`.

## Hints

<details><summary>Hint 1</summary>

Split the job in three: first decide, for *every* position, what it would become if it were selected. Then use the selection to decide which positions actually change. Then build the labels from the selection alone.

</details>

<details><summary>Hint 2</summary>

Everything is elementwise on tensors of the same shape, so the code is identical for `(S,)` and `(B, S)`. `torch.where(cond, a, b)` picks from `a` where `cond` is true. Nest two of them for the three branches, and use `torch.full_like(token_ids, value)` for a constant tensor that is already `int64`.

</details>

<details><summary>Hint 3</summary>

`replacement = torch.where(replace_probs < 0.8, torch.full_like(token_ids, mask_token_id), torch.where(replace_probs < 0.9, random_tokens, token_ids))`. Then `masked_ids = torch.where(mask_positions, replacement, token_ids)`, and the labels follow the same pattern with `-100` as the fallback.

</details>

## Requirements

- [ ] No random draws: no `torch.rand`, `torch.randint`, `torch.bernoulli`, `torch.multinomial`, `Tensor.uniform_` or the `random` module. The randomness is passed in.
- [ ] Use strict `<` for both thresholds: `r == 0.8` gives the random token and `r == 0.9` keeps the original.
- [ ] Unselected positions are unchanged whatever their `r`.
- [ ] Labels hold the original id at every selected position and `-100` everywhere else.
- [ ] Both outputs are `torch.int64` with the shape of `token_ids`. Works for `(S,)` and `(B, S)`.
- [ ] Don't modify any input in place (no `token_ids[...] = ...` on the argument itself; clone first if you index-assign).

## Run

```bash
uv run pytest tests/unit/training/objectives/test_masked_language_modeling.py tests/shape/training/objectives/test_masked_language_modeling.py
```
