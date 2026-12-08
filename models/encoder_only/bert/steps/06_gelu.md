# 06 · GELU

**Difficulty:** Easy · **Paper:** Appendix A.2 ("We use a gelu activation rather than the standard relu, following OpenAI GPT"); Hendrycks & Gimpel (2016)

**Implement:** `components/activations/gelu.py::gelu` TODO 1

## Problem

The original Transformer's feed-forward network uses ReLU. BERT swaps it for the Gaussian Error Linear Unit (GELU), which weights each input by the probability that a standard normal variable is below it, so it is smooth around 0 and lets small negative values through. Implement the exact GELU elementwise for a tensor of any shape.

## Spec

$$
\mathrm{GELU}(x) = x \, \Phi(x) = \frac{x}{2}\left(1 + \mathrm{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right)
$$

- $\Phi$ is the standard normal CDF. Use the **exact erf form**, not the tanh approximation $\tfrac{x}{2}\bigl(1 + \tanh(\sqrt{2/\pi}\,(x + 0.044715x^3))\bigr)$. The two differ by up to about $5 \times 10^{-4}$ (near $|x| \approx 2.7$), which the tests detect. Google's released BERT code uses the tanh approximation; Hugging Face `BertModel` (`hidden_act="gelu"`) and `F.gelu` default to the exact form used here.
- Elementwise: any input shape, output has the same shape.
- Output dtype equals input dtype (float32 stays float32, float64 stays float64).
- Must stay finite for large $|x|$: `gelu(-1e4) = 0` and `gelu(1e4) = 1e4`, with no `nan`.

## Examples

**Example 1**

```
Input:  x = [-1.0, 0.0, 1.0]
Output: [-0.158655, 0.000000, 0.841345]
```

Explanation: $\Phi(1) = 0.841345$ and $\Phi(-1) = 1 - 0.841345 = 0.158655$, so $\mathrm{GELU}(1) = 0.841345$ and $\mathrm{GELU}(-1) = -0.158655$. ReLU would give `[0, 0, 1]`.

**Example 2**

```
Input:  x = [-3.0, 3.0]
Output: [-0.004050, 2.995950]
```

Explanation: $\Phi(3) = 0.998650$, so $\mathrm{GELU}(3) = 3 \times 0.998650 = 2.995950$. The tanh approximation would give `[-0.003637, 2.996363]`, off by about $4 \times 10^{-4}$.

**Example 3**

```
Input:  x = [[ 0.5, -0.5,  2.0 ],
             [-2.0,  1.5, -0.25]]
Output: [[ 0.345731, -0.154269,  1.954500],
         [-0.045500,  1.399789, -0.100323]]
```

Explanation: the function is elementwise, so a 2-D input gives a 2-D output of the same shape. Note $\mathrm{GELU}(x) - \mathrm{GELU}(-x) = x$ for every pair, e.g. $0.345731 - (-0.154269) = 0.5$.

## Hints

<details><summary>Hint 1</summary>

GELU is the input times a probability: how likely a standard normal sample is to be at most $x$. You only need the normal CDF.

</details>

<details><summary>Hint 2</summary>

The normal CDF can be written with the error function: $\Phi(x) = \tfrac{1}{2}(1 + \mathrm{erf}(x/\sqrt{2}))$. `torch.erf` is elementwise and keeps the dtype.

</details>

<details><summary>Hint 3</summary>

`out = 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))`

</details>

## Requirements

- [ ] Exact erf form, not the tanh approximation.
- [ ] Output has the same shape and dtype as the input.
- [ ] Finite output (no `nan`) for very large positive and negative inputs.
- [ ] Do not use `F.gelu` or `nn.GELU`.

## Run

```bash
uv run pytest tests/unit/components/activations/test_gelu.py tests/shape/components/activations/test_gelu.py tests/reference_parity/components/activations/test_gelu.py tests/numerical_stability/components/activations/test_gelu.py
```
