# 05 · BERT Embeddings

**Difficulty:** Easy · **Paper:** Section 3, "Input/Output Representations", Figure 2

**Implement:** `components/embeddings/segment_embedding.py::bert_embeddings` TODO 1

## Problem

BERT builds the input representation of every token by *summing* three learned embeddings: the token's WordPiece embedding, a learned position embedding, and a segment embedding that says whether the token belongs to sentence A or sentence B (Figure 2). Implement `bert_embeddings`, which takes the id tensors from step 03 and the three embedding tables, and returns the summed embeddings for the whole batch.

## Spec

$$
E_{b,s} = T[t_{b,s}] + P[s] + G[g_{b,s}]
$$

- `token_ids` $t$ and `segment_ids` $g$ are `int64` of shape `(B, S)`. Segment ids are `0` (sentence A) or `1` (sentence B).
- `token_embeddings` $T$ is `(V, H)`, `segment_embeddings` $G$ is `(2, H)`.
- `position_embeddings` $P$ is `(P, H)` with `P >= S`. Position `s` (0-based) uses row `s`, so a sequence of length `S` uses rows `0 … S-1` and ignores the rest.
- Positions depend on *where* a token sits, not *which* token it is. Every sequence in the batch uses the same position rows.
- Return shape `(B, S, H)`, with the dtype of the tables.
- No LayerNorm and no dropout here. BERT normalises the summed embeddings afterwards; that is wired in step 11 (`modeling.py`).

## Examples

**Example 1**

```
Input:  token_embeddings    = [[0, 0], [1, 2], [3, 4]]
        position_embeddings = [[10, 20], [30, 40], [50, 60]]
        segment_embeddings  = [[100, 100], [200, 200]]
        token_ids   = [[1, 1]]
        segment_ids = [[0, 1]]
Output: [[[111, 122], [231, 242]]]
```

Explanation: position 0 is `[1,2] + [10,20] + [100,100] = [111,122]` and position 1 is `[1,2] + [30,40] + [200,200] = [231,242]`. Token 1 appears twice but gets two different vectors because its position (and here its segment) differ. Returning the token embedding alone would give `[[1,2],[1,2]]` for both.

**Example 2**

```
Input:  token_embeddings    = [[1, 0], [0, 1], [2, 2]]
        position_embeddings = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]]
        segment_embeddings  = [[0, 0], [-1, -1]]
        token_ids   = [[2, 0], [1, 2]]
        segment_ids = [[0, 0], [1, 1]]
Output: [[[ 2.1, 2.2], [1.3, 0.4]],
         [[-0.9, 0.2], [1.3, 1.4]]]
```

Explanation: the position table has 4 rows but `S = 2`, so only rows 0 and 1 are used, and both sequences share them. Indexing the position table with the *token ids* instead of the positions would give `[[2.5, 2.6], [1.1, 0.2]]` for the first sequence.

**Example 3**

```
Input:  token_embeddings    = [[0.5, -0.5, 1.0], [0.25, 0.0, -0.25], [-1.0, 2.0, 0.5]]
        position_embeddings = [[0.01, 0.02, 0.03], [0.04, 0.05, 0.06], [0.07, 0.08, 0.09],
                               [0.10, 0.11, 0.12], [0.13, 0.14, 0.15]]
        segment_embeddings  = [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]]
        token_ids   = [[0, 2, 1]]
        segment_ids = [[0, 0, 1]]
Output: [[[0.51, -0.48, 1.03], [-0.96, 2.05, 0.56], [0.82, 0.58, 0.34]]]
```

Explanation: a packed pair where the last token is in sentence B. Its row is `[0.25,0,-0.25] + [0.07,0.08,0.09] + [0.5,0.5,0.5] = [0.82,0.58,0.34]`. Forgetting the segment embedding would give `[0.32, 0.08, -0.16]` for that row.

## Hints

<details><summary>Hint 1</summary>

Each of the three terms is a table lookup. Two are looked up by an id tensor; the third is looked up by the position index `0 … S-1`.

</details>

<details><summary>Hint 2</summary>

Indexing a `(V, H)` table with a `(B, S)` int64 tensor gives `(B, S, H)`. The first `S` rows of the position table are `(S, H)`, which broadcasts against `(B, S, H)` with no reshaping.

</details>

<details><summary>Hint 3</summary>

`embeddings = token_embeddings[token_ids] + position_embeddings[:S] + <segment lookup>`

</details>

## Requirements

- [ ] Output shape `(B, S, H)`, dtype of the tables.
- [ ] Position `s` uses row `s` of the position table; rows `S …` are ignored.
- [ ] The same position rows are added to every sequence in the batch.
- [ ] No LayerNorm, no dropout.
- [ ] Do not use `F.embedding` or `nn.Embedding`; index the tables directly.

## Run

```bash
uv run pytest tests/unit/components/embeddings/test_segment_embedding.py tests/shape/components/embeddings/test_segment_embedding.py tests/reference_parity/components/embeddings/test_segment_embedding.py
```
