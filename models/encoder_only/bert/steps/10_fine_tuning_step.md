# 10 · Fine-tuning Step

**Difficulty:** Hard · **Paper:** Section 3.2, "Fine-tuning BERT"; Section 4.1, "GLUE"

**Implement:** `components/heads/sequence_classification.py::bert_fine_tuning_step` TODO 1–4

## Problem

To fine-tune BERT on a sentence-level task, the paper takes the final hidden vector $C$ of the `[CLS]` token and adds one new linear layer on top: "the only new parameters introduced during fine-tuning are classification layer weights $W \in \mathbb{R}^{K \times H}$ … We compute a standard classification loss with $C$ and $W$, i.e., $\log(\mathrm{softmax}(CW^T))$." Implement one plain gradient-descent step on that classification layer, with the softmax cross-entropy gradient written by hand. The encoder is frozen here: `hidden_states` is a fixed input and only the classifier weights and bias change.

## Spec

With $B$ sequences, $H$ hidden units and $C$ classes (the paper's $K$):

$$
h = \mathrm{hidden\_states}[:, 0, :] \in \mathbb{R}^{B \times H},
\qquad
Z = h\,W + b \in \mathbb{R}^{B \times C}
$$

$$
P_{ic} = \frac{e^{Z_{ic} - m_i}}{\sum_{c'} e^{Z_{ic'} - m_i}},\quad m_i = \max_{c} Z_{ic},
\qquad
\mathcal{L} = -\frac{1}{B}\sum_{i=1}^{B} \log P_{i, y_i}
$$

$$
G = \frac{P - Y}{B},\qquad
\nabla_W \mathcal{L} = h^{\top} G,\qquad
\nabla_b \mathcal{L} = \sum_{i=1}^{B} G_{i,:}
$$

$$
W' = W - \eta\,\nabla_W \mathcal{L},\qquad b' = b - \eta\,\nabla_b \mathcal{L}
$$

where $Y$ is the one-hot matrix of `labels` and $\eta$ is `learning_rate`.

- **Weights multiply from the right.** The paper writes $W$ as $K \times H$ and the logits as $CW^\top$. This library uses `x @ W`, so `classifier_W` has shape `(H, C)` and the logits are `h @ classifier_W + classifier_b`. Same numbers, transposed storage.
- **`[CLS]` is position 0.** Only `hidden_states[:, 0, :]` is used; the other positions have no effect on any output.
- **Bias:** `classifier_b` has shape `(C,)` and is added to every row. The paper's formula has no bias; BERT's released code (and this step) uses one.
- **Stable softmax:** subtract each row's max before `exp` (or use log-sum-exp). The tests use logits above 100 in float32 and above 700 in float64, where a plain `exp(z) / sum(exp(z))` gives `inf`/`nan`. Compute the loss from log-probabilities, not `log(P)`, so a confidently wrong prediction gives a large finite loss instead of `inf`.
- **Mean over the batch:** divide by $B$ in the loss *and* in $G$.
- **The loss is the value before the update**, computed with the incoming `classifier_W` and `classifier_b`.
- **Inputs:** `hidden_states` float `(B, S, H)`; `labels` `torch.int64` `(B,)` with values in `[0, C)`; `classifier_W` `(H, C)` and `classifier_b` `(C,)` with the dtype of `hidden_states`; `learning_rate` a Python float. None of them require grad.
- **Output:** a dict with exactly the keys `{"new_classifier_W", "new_classifier_b", "loss"}`. `new_classifier_W` has shape `(H, C)` and `new_classifier_b` shape `(C,)`, both in the input dtype. `loss` is a **0-dim** tensor in the input dtype (not shape `(1,)`). Float64 inputs give float64 outputs. The inputs are not modified in place.

## Examples

**Example 1**

```
Input:  hidden_states = [[[1.0, 0.0], [5.0, 5.0]]]     # (1, 2, 2)
        labels = [0]
        classifier_W = [[0.0, 0.0], [0.0, 0.0]]
        classifier_b = [0.0, 0.0]
        learning_rate = 1.0
Output: new_classifier_W = [[0.5, -0.5], [0.0, 0.0]]
        new_classifier_b = [0.5, -0.5]
        loss = 0.693147                                  # ln 2
```

Explanation: $h = [1, 0]$ (position 0; the `[5, 5]` at position 1 is ignored). With zero weights the logits are $[0, 0]$, so $P = [0.5, 0.5]$ and the loss is $\ln 2$. $G = [0.5 - 1, 0.5 - 0] / 1 = [-0.5, 0.5]$, $\nabla_W = [1, 0]^\top [-0.5, 0.5] = [[-0.5, 0.5], [0, 0]]$ and $\nabla_b = [-0.5, 0.5]$. Using the last token `[5, 5]` instead of `[CLS]` gives the same loss but the wrong `new_classifier_W = [[2.5, -2.5], [2.5, -2.5]]`.

**Example 2**

```
Input:  hidden_states = [[[1.0, 2.0]], [[3.0, -1.0]]]  # (2, 1, 2)
        labels = [2, 0]
        classifier_W = zeros(2, 3)
        classifier_b = [0.0, 0.0, 0.0]
        learning_rate = 0.5
Output: new_classifier_W = [[ 0.416667, -0.333333, -0.083333],
                            [-0.333333, -0.083333,  0.416667]]   # [[5/12, -1/3, -1/12], [-1/3, -1/12, 5/12]]
        new_classifier_b = [0.083333, -0.166667, 0.083333]       # [1/12, -1/6, 1/12]
        loss = 1.098612                                          # ln 3
```

Explanation: all logits are 0, so $P = 1/3$ everywhere and the loss is $\ln 3$. The rows of $G$ are $[1/3, 1/3, -2/3]/2 = [1/6, 1/6, -1/3]$ and $[-2/3, 1/3, 1/3]/2 = [-1/3, 1/6, 1/6]$. Then $\nabla_b = [-1/6, 1/3, -1/6]$ and $b' = -0.5\,\nabla_b$. Forgetting to divide $G$ by $B$ doubles the step and gives the wrong `new_classifier_b = [0.166667, -0.333333, 0.166667]`.

**Example 3**

```
Input:  hidden_states = [[[ 0.5, -1.2,  0.3], [0.9,  0.1, -0.4], [0.0, 0.7,  1.1]],
                         [[-0.8,  0.4,  1.5], [0.2, -0.3,  0.6], [1.0, 1.0, -1.0]]]   # (2, 3, 3)
        labels = [1, 0]
        classifier_W = [[0.2, -0.5], [0.7, 0.1], [-0.3, 0.4]]
        classifier_b = [0.1, -0.2]
        learning_rate = 0.1
Output: new_classifier_W = [[ 0.159455, -0.459455],
                            [ 0.740719,  0.059281],
                            [-0.250612,  0.350612]]
        new_classifier_b = [0.115707, -0.215707]
        loss = 0.963914
```

Explanation: a random-valued case that checks shapes and ordering together. Returning the loss *after* the update (recomputed with the new weights) gives the wrong `loss = 0.848330`.

## Hints

<details><summary>Hint 1</summary>

The derivative of mean softmax cross-entropy with respect to the logits is "probabilities minus one-hot targets, divided by the batch size". Everything after that is the chain rule through one matrix multiply: $Z = hW + b$.

</details>

<details><summary>Hint 2</summary>

Shapes: `h_cls` is `(B, H)` and `G` is `(B, C)`, so `h_cls.T @ G` is `(H, C)`, the shape of `classifier_W`. For the loss, compute `log_probs = shifted - log(sum(exp(shifted)))` with `shifted = logits - row max`, then pick each row's label column with `log_probs[torch.arange(B), labels]`. `F.one_hot(labels, C)` builds $Y$; cast it to the dtype of the probabilities.

</details>

<details><summary>Hint 3</summary>

```python
shifted = logits - logits.max(dim=-1, keepdim=True).values
log_probs = shifted - torch.log(torch.exp(shifted).sum(dim=-1, keepdim=True))
probs = torch.exp(log_probs)
loss = -log_probs[torch.arange(B), labels].mean()

G = (probs - F.one_hot(labels, C).to(probs.dtype)) / B
grad_W = h_cls.T @ G
grad_b = G.sum(dim=0)
```

The update is then `classifier_W - learning_rate * grad_W`, and the same for the bias. Write it out of place (no `-=`).

</details>

## Requirements

- [ ] The logits come from `hidden_states[:, 0, :]` only, as `h @ classifier_W + classifier_b`.
- [ ] The softmax is numerically stable: every output is finite for logits above 100 in float32 and above 700 in float64, including when the true class has probability that underflows to 0.
- [ ] The loss is the batch mean, computed before the update, and returned as a 0-dim tensor.
- [ ] $G$ is divided by $B$; $\nabla_W = h^\top G$, $\nabla_b = \sum_i G_{i,:}$.
- [ ] Returns a dict with exactly the keys `{"new_classifier_W", "new_classifier_b", "loss"}`; new weights keep the shape and dtype of the old ones; float64 stays float64.
- [ ] The inputs are not modified in place.
- [ ] Forbidden: `.backward()` / `torch.autograd.backward`, `torch.autograd.grad`, `F.cross_entropy`, `F.nll_loss`, and every softmax helper (`torch.softmax`, `F.softmax`, `Tensor.softmax`, `torch.special.softmax`, `torch.log_softmax`, `F.log_softmax`, `Tensor.log_softmax`, `torch.special.log_softmax`). Allowed: `torch.exp`, `torch.log`, `max`, `sum`, `torch.logsumexp`, `F.one_hot`, indexing.

## Run

```bash
uv run pytest tests/unit/components/heads/test_sequence_classification.py \
  tests/gradient/components/heads/test_sequence_classification.py \
  tests/numerical_stability/components/heads/test_sequence_classification.py \
  tests/shape/components/heads/test_sequence_classification.py \
  tests/reference_parity/components/heads/test_sequence_classification.py
```
