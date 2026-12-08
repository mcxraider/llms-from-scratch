# 08 · BERT Pooler

**Difficulty:** Easy · **Paper:** Section 3 (the final hidden vector $C \in \mathbb{R}^H$ of `[CLS]`); the dense + tanh pooler comes from BERT's released code

**Implement:** `components/pooling/cls_pooling.py::bert_pooler` TODO 1

## Problem

Every BERT input starts with a `[CLS]` token, and the paper uses its final hidden vector $C$ as "the aggregate sequence representation for classification tasks" (Section 3). NSP and every sentence-level fine-tuning task read the sequence through $C$. Implement `bert_pooler`, which takes the encoder's output for the whole batch, keeps only the `[CLS]` position, and passes it through a dense layer with a tanh.

The paper only names $C$. The dense + tanh layer that produces it is in Google's released BERT code (`pooler` in `modeling.py`) and in every pretrained checkpoint, so it is part of the model you load.

## Spec

$$
C = \tanh\left(H_{:,0,:}\, W_{\text{pool}} + b_{\text{pool}}\right)
$$

- `hidden_states` $H$ has shape `(B, S, D)`. Position 0 is `[CLS]`; all other positions are ignored.
- `W_pool` has shape `(D, D)` and multiplies **from the right**: `x @ W_pool`, with `W_pool` laid out `(in, out)`.
- `b_pool` has shape `(D,)` and is added before the tanh.
- Return shape `(B, D)`, dtype of `hidden_states`.

## Examples

**Example 1**

```
Input:  hidden_states = [[[1.0, 0.0], [5.0, 5.0]]]
        W_pool = [[1.0, 0.0], [0.0, 1.0]]
        b_pool = [0.0, 0.0]
Output: [[0.761594, 0.000000]]
```

Explanation: the `[CLS]` vector is `[1, 0]`; with the identity weight and zero bias the output is `[tanh(1), tanh(0)]`. The second position `[5, 5]` is ignored. Mean pooling over positions would give `tanh([3.0, 2.5]) = [0.995055, 0.986614]`.

**Example 2**

```
Input:  hidden_states = [[[1.0, 2.0], [0.0, 0.0]]]
        W_pool = [[0.1, 0.2], [0.3, 0.4]]
        b_pool = [0.0, 0.0]
Output: [[0.604368, 0.761594]]
```

Explanation: `[1, 2] @ W_pool = [1·0.1 + 2·0.3, 1·0.2 + 2·0.4] = [0.7, 1.0]`, and `tanh` gives `[0.604368, 0.761594]`. Using the transpose of `W_pool` (the `nn.Linear` / `F.linear` layout) would give `[0.5, 1.1]`, i.e. `[[0.462117, 0.800499]]`.

**Example 3**

```
Input:  hidden_states = [[[ 3.0, -7.0], [1.0, 1.0]],
                         [[-2.0,  4.0], [0.0, 8.0]]]
        W_pool = [[0.0, 0.0], [0.0, 0.0]]
        b_pool = [0.5, -1.0]
Output: [[0.462117, -0.761594],
         [0.462117, -0.761594]]
```

Explanation: with `W_pool = 0` the hidden states drop out and every row is `tanh(b_pool) = [tanh(0.5), tanh(-1)]`. This isolates the bias.

**Example 4**

```
Input:  hidden_states = [[[ 0.2, -0.4, 1.0], [9.0, 9.0, 9.0], [-9.0, -9.0, -9.0]],
                         [[-1.0,  0.5, 0.3], [1.0, 1.0, 1.0], [ 2.0,  2.0,  2.0]]]
        W_pool = [[ 0.5, -0.2,  0.1],
                  [ 0.3,  0.8, -0.6],
                  [-0.1,  0.4,  0.2]]
        b_pool = [0.1, 0.0, -0.2]
Output: [[-0.019997, 0.039979,  0.254296],
         [-0.272905, 0.616909, -0.492988]]
```

Explanation: a batch of two. The pre-activations are `[-0.02, 0.04, 0.26]` and `[-0.28, 0.72, -0.54]`. Taking position `-1` (the last token) instead of position 0 would use `[-9, -9, -9]` and `[2, 2, 2]` and give completely different rows.

## Hints

<details><summary>Hint 1</summary>

The pooler only looks at one position per sequence. Which one, and why does BERT put a special token there?

</details>

<details><summary>Hint 2</summary>

`hidden_states[:, 0, :]` is `(B, D)`. `(B, D) @ (D, D)` is `(B, D)`, and the `(D,)` bias broadcasts over the batch.

</details>

<details><summary>Hint 3</summary>

`pooled = torch.tanh(hidden_states[:, 0, :] @ W_pool + <bias>)`

</details>

## Requirements

- [ ] Use only position 0 (`[CLS]`) of each sequence.
- [ ] Weights multiply from the right: `x @ W_pool`, not `x @ W_pool.T`.
- [ ] Add `b_pool` before the tanh.
- [ ] Output shape `(B, D)`, dtype of `hidden_states`.
- [ ] Do not use `F.linear` or `nn.Linear`.

## Run

```bash
uv run pytest tests/unit/components/pooling/test_cls_pooling.py tests/shape/components/pooling/test_cls_pooling.py tests/reference_parity/components/pooling/test_cls_pooling.py
```
