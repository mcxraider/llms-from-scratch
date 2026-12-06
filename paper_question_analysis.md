# Analysis: TensorTonic's "Implement ML Papers From Scratch" format

Based on two tracks:

- Transformer (Vaswani et al., 2017, "Attention Is All You Need")
- BERT (Devlin et al., 2018), covered in [its own section](#bert-track) below

## How it's structured

**Paper, then a short series of steps, then putting it together.** Each paper is split into about 8 small problems that build on each other in the order data flows through the model:

1. Tokenization (Medium)
2. Embedding Layer (Easy)
3. Positional Encoding (Medium)
4. Scaled Dot-Product Attention (Medium)
5. Multi-Head Attention (Hard)
6. Feed-Forward Network (Easy)
7. Layer Normalization (Easy)
8. Encoder Block (Medium)

The last step re-implements and combines the earlier functions, and "Assemble and train" is the final project that trains the whole thing. The architecture diagram's legend (Embedding / Position / Attention / Feed-forward / Norm / Output) maps each step onto the figure from the paper, so you always know where the current piece sits.

**Every problem has the same layout:**

| Part | What it does |
|---|---|
| Title + difficulty + number (`04/08`) | Shows where you are in the series |
| Spec | The formula from the paper in LaTeX, plus exact rules for shape, dtype and conventions |
| Interactive visual | Builds intuition (heatmap, attention graph, FFN neurons) |
| Examples (3) | Input → output with an explanation |
| Hints 1–3 | Hidden until clicked, each more specific than the last |
| Requirements | A checklist of what must hold |
| Starter signature | Just the function signature and docstring, with type hints |
| Visible testcases + hidden tests on Submit | The grading |
| Theory / Solution tabs | Deeper explanation and the reference solution, kept separate |

## What makes the problems good

1. **The specs leave no room for guessing.** Most of the text pins down conventions the paper leaves vague:
   - Weights multiply from the right (`x @ W`).
   - Use population variance, not sample variance.
   - `eps` goes inside the square root.
   - Head *i* takes columns `(i-1)d_k … i·d_k-1`.
   - Post-norm, not pre-norm.
   - No bias and no mask.
   - Return float32.

   This is what lets a single correct numerical answer exist.

2. **Some examples show the wrong answer as well.** For example: "The sample variance, 1.6667, would give [-1.16, …]" and "Statistics over the whole tensor would give …". If your output matches the wrong value, you know exactly which bug you have. This is the cleverest part of the design.

3. **Functions take weights as arguments instead of using `nn.Module`.** `multi_head_attention(Q, K, V, W_q, W_k, W_v, W_o, num_heads)` takes plain tensors, so there's no random initialisation and the tests are deterministic. The one exception is the embedding problem, which depends on a fixed `torch.manual_seed` to produce its exact numbers.

4. **Test values are chosen in layers:**
   - Tiny cases you can check by hand (identity weights, `x = [[1,0]]`, where all-equal inputs give β).
   - A case that targets one rule (e.g. "the second pair divides by 100").
   - One case with random-looking numbers to catch shape and ordering bugs.

5. **Hidden tests call the sub-functions directly.** The encoder-block problem says the tests also call `layer_norm`, `multi_head_attention` and `feed_forward` on their own. That means you can't skip a part and still pass on the end-to-end result.

6. **Shape and dtype are checked, not just values.** Comparisons use a tolerance of about 4–6 decimal places, roughly like `torch.allclose`.

7. **The difficulty labels are honest.** MHA is marked Hard because of `reshape` + `transpose(1,2)` and recombining the heads; FFN and LayerNorm are Easy.

## The traps each problem is built around

- **Tokenizer:** fixed special-token IDs (PAD=0, UNK=1, BOS=2, EOS=3), sorted vocabulary, lowercasing, UNK for unseen words and unknown IDs. There's a small gap in the tests: the spec says to lowercase, but the tests only use lowercase sentences, so a solution that never lowercases still passes. The offline version should include mixed-case tests.
- **Embedding:** forgetting to multiply by `√d_model`.
- **Positional encoding:** sin goes in even columns and cos in odd ones, and both use the same frequency. An odd `d_model` breaks the usual slice approach (`pe[:, 1::2]` has one fewer column than the frequency vector), but the tests probably only use even widths.
- **SDPA:** `.T` vs `transpose(-2,-1)` on batched tensors, which dimension softmax runs over, and that `d_k` is the per-head width.
- **MHA:** the order of `view` and `transpose`, `contiguous()` before merging the heads back, and that K and V can have a different length from Q.
- **FFN:** `F.linear` expects weights shaped `(out, in)`, which is why a solution using it needs `W1.T`.
- **LayerNorm:** `correction=0` and `keepdim=True`.
- **Encoder block:** post-norm order — `z = LN(x + MHA(x,x,x))`, then `y = LN(z + FFN(z))`.

## BERT track

### The steps

1. WordPiece Tokenization (Hard): `wordpiece_tokenize(text, vocab, unk_token="[UNK]", max_word_length=100) -> list[str]`
2. Segment Embeddings (Easy): `bert_embeddings(token_ids, segment_ids, token_embeddings, position_embeddings, segment_embeddings) -> Tensor (B, S, H)`
3. Masked Language Modeling (Medium): `apply_mlm_mask(token_ids, mask_positions, replace_probs, random_tokens, mask_token_id=103) -> {"masked_ids", "labels"}`
4. Next Sentence Prediction (Hard): `create_nsp_pairs(documents, pair_specs) -> list[{"sentence_a", "sentence_b", "is_next"}]`
5. BERT Pooler (Easy): `bert_pooler(hidden_states, W_pool, b_pool) -> Tensor (B, D)`
6. Fine-tuning Architecture (Hard): `bert_fine_tuning_step(hidden_states, labels, classifier_W, classifier_b, learning_rate) -> {"new_classifier_W", "new_classifier_b", "loss"}`

### How it differs from the Transformer track

1. **It only covers what the paper adds.** There's no attention, FFN or encoder block. The track assumes you already did the Transformer track and covers only what BERT introduces: the WordPiece input format, segment and learned position embeddings, the two pre-training objectives (MLM, NSP), and the [CLS] pooler and classification head. A track's length follows how much the paper adds, not a fixed template, which is why this one has 6 steps instead of 8.

2. **Random choices are passed in as arguments.** This is the main new technique. BERT's data preparation is random (15% selection, the 80/10/10 split, 50% random NSP pairs), so the random parts are taken out of the function and passed in:
   - MLM gets `mask_positions` (which tokens are selected), `replace_probs` (one `r_i` per position) and `random_tokens` (the replacement to use). The spec says it outright: "No random numbers are drawn inside the function."
   - NSP gets explicit `pair_specs` (`doc_a, sent_a, doc_b, sent_b`) instead of sampling negatives. The function only has to *label* the pairs correctly.

   What's left is deterministic logic that can be tested exactly. The random sampling itself isn't tested, which is a fair trade-off.

3. **The starters are empty.** Every starter is just a signature, a docstring and `pass`. The docstring states the return contract: shape, dtype, exact dict keys.

4. **Some problems use plain Python, and outputs can be structured.** WordPiece and NSP require "ordinary Python string and list operations". The return values are lists of strings, a dict with exact keys, or a list of dicts. MLM requires both outputs to be `torch.int64`. The loss in the fine-tuning problem may be a 0-dim tensor or a Python float, but explicitly *not* a tensor with one or more dimensions.

5. **Every boundary is assigned.** The MLM spec says: "Each boundary belongs to the interval above it, so `r_i = 0.8` gives the random token and `r_i = 0.9` leaves the token unchanged." Off-by-one comparisons (`<` vs `<=`) are a classic bug, and the spec rules out any doubt.

6. **Library conventions are taught on the side.** Labels use `-100` at unselected positions, PyTorch's `CrossEntropyLoss` `ignore_index`. The test IDs are real `bert-base-uncased` IDs (`[CLS]=101`, `[SEP]=102`, `[MASK]=103`), so the numbers you'd see in HuggingFace look familiar.

7. **Embedding tables are passed in as tensors.** In the Transformer track the embedding problem depended on `torch.manual_seed`. Here the token, position and segment tables are plain tensors passed as arguments, which removes that dependence on the seed. The problem is pure indexing and broadcasting.

8. **Hidden tests check numerical stability.** The fine-tuning step says hidden tests include logits above 100 in float32 and above 700 in float64. A naive `exp(z) / sum(exp(z))` overflows to `inf`/`nan` there, so you must subtract the row max (or use log-sum-exp). This kind of test goes beyond checking against the formula: the hidden tests target known numerical failures.

9. **Training is reduced to one checkable step.** Instead of a full training loop, the fine-tuning problem asks for *one* gradient-descent update with a hand-written softmax-cross-entropy gradient (`G = (P - onehot) / B`, `∇W = H_cls^T G`, `∇b = ΣG`). The spec gives the whole derivation, so the exercise is about implementing it, not deriving it. The loss must be the value *before* the update. The encoder is frozen, so only the classifier head changes.

### Per-problem traps

- **WordPiece:**
  - It's greedy longest-match-first: at each position, try the longest substring first and shrink it.
  - Every piece after the first needs the `##` prefix.
  - If *any* part of a word fails, the whole word becomes a single `[UNK]`, not a partial result. In `"known mystery"`, `my` is in the vocab but `##stery` isn't, so the result is `["known", "[UNK]"]`.
  - Words longer than `max_word_length` become `[UNK]`.
  - Lowercase first.
  - The vocab includes distractors: `##a` and `##ff` sit next to `##aff` and `##able`, so a shortest-match or left-to-right single-character approach produces the wrong split of `unaffable`.
  - Only membership in the vocab dict matters; the IDs are ignored.
- **Segment embeddings:**
  - `E = tok[t] + pos[s] + seg[g]`.
  - The position table has `P ≥ S` rows, so slice the first `S`.
  - Every sequence in the batch shares the same position rows.
  - Position depends on where a token is, not which token it is. One example has token 1 at positions 0 and 1 getting different vectors.
- **MLM:**
  - Positions that aren't selected keep their original ID *even when `r_i = 0`*. The example sets `r = 0` there to catch code that applies the rule without checking `mask_positions`.
  - Labels hold the original ID at selected positions (including the 10% kept unchanged) and `-100` everywhere else.
- **NSP:**
  - `is_next = 1` only when it's the same document *and* `sent_b == sent_a + 1`.
  - Example 3 catches the usual mistakes: the same sentence index in a different document, skipping by 2 in the same document, and the right index in the wrong document.
  - It's marked Hard, but the logic is simple, so difficulty labels are less reliable in this track than in the Transformer track.
- **Pooler:**
  - `tanh(H[:, 0, :] @ W + b)`.
  - Once again an example shows the wrong answer: "Using the transpose of W_pool would give … [0.272905, -0.119427]".
  - An example with `W = 0` isolates the bias, giving `tanh(b)`.
- **Fine-tuning:**
  - Use a stable softmax.
  - Average over the batch: divide by `B` in both the loss and the gradient.
  - Compute the loss before updating.
  - Return the loss as a 0-dim tensor or float.
  - The new W and b must keep their original shapes and dtype.

### What this adds to the offline design

- **Fixture-style inputs for anything random.** Each random draw becomes an argument, and the tests supply hand-picked values that hit every branch and boundary.
- **Boundary tests** for every threshold the spec mentions (`r = 0.8`, `r = 0.9`, word length equal to `max_word_length`).
- **Numerical-stress tests** with extreme values (large logits, values all equal, zero weights), kept hidden or marked as "stress" tests.
- **Gradient problems checked against autograd.** The tests can compute the expected update with `torch.autograd` while the exercise requires a hand-written gradient. A hidden check can also fail if `requires_grad` or `.backward()` is used, if that matters.
- **Checks on the result's structure**: exact dict keys, `type()` of each value, dtype `int64`, and 0-dim loss.
- **Tracks can depend on earlier tracks.** For example, BERT's README says "do transformer-2017 first", and each track covers only what its paper adds.

## Turning this into offline exercises

The natural equivalent is one folder per paper, with one subfolder per step:

```
transformer-2017/
  README.md                # paper overview, architecture diagram, step list
  01_tokenization/
    README.md              # spec, formulas, examples (with wrong-answer explanations), <details> hints
    exercise.py            # signatures + docstrings, raise NotImplementedError
    test_exercise.py       # pytest + torch.testing.assert_close, checks shape/dtype/values
    solution.py            # or kept on a separate branch so you can't peek
  ...
  09_assemble_and_train/   # stack N blocks, train on a toy task (copy/reverse), loss must drop
```

Running `pytest 03_*` would act like Run/Submit. The interactive visuals could become an optional `visualize.py` or notebook.

## Open decisions

- Which papers to cover.
- PyTorch only, or a NumPy-only option as well.
- Whether solutions go in the same repo or somewhere else.
- Whether each paper should end with the "assemble and train" step.
