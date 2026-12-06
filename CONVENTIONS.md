# Exercise conventions

This repo is an LLM library built from scratch as offline, LeetCode-style exercises, modelled on TensorTonic (`paper_question_analysis.md` explains why these rules exist). A human learner writes the core ideas; agents author everything else. Read this whole file before creating or changing any exercise.

## Vocabulary

- **Blank**: a region of library code that the learner fills in, marked as a numbered `TODO`.
- **Solution file**: the reference implementation of a library module with its blanks marked, kept at `solutions/<same path>`. It is the single source of truth: the library file is generated from it.
- **Step**: one small, testable piece of a paper, e.g. "Multi-Head Attention". A step points at one or more blanks.
- **Track**: the ordered steps for one paper. It lives in that model's folder.

## Where things go

The library layout in `README.md` is fixed. Exercises live inside it; nothing gets a parallel tree except `solutions/`.

| What | Where |
|---|---|
| Learner-facing code with blanks (generated) | the library path, e.g. `components/attention/multi_head.py` |
| Reference solution with TODO markers | `solutions/components/attention/multi_head.py` |
| Given code with no blanks (configs, wrappers, utilities) | the library path only, written directly |
| Tests | `tests/<kind>/<library path>/test_<module>.py`, e.g. `tests/unit/components/attention/test_multi_head.py` |
| Track overview + step table | `models/<family>/<model>/README.md` |
| Step problem statement | `models/<family>/<model>/steps/NN_<step_name>.md` |
| Images and diagrams | `assets/<model>-<year>/`, e.g. `assets/transformer-2017/` |
| Progress across all tracks | `papers/implementation_tracker.md`, one row per step |

Each paper step is placed by *what it is*, not by which paper introduced it:

| Step | Library file |
|---|---|
| WordPiece tokenization | `tokenization/wordpiece.py` |
| Token / segment embeddings | `components/embeddings/token_embedding.py`, `segment_embedding.py` |
| Sinusoidal positions | `components/positional_encoding/sinusoidal.py` |
| Scaled dot-product / multi-head attention | `components/attention/scaled_dot_product.py`, `multi_head.py` |
| Layer norm | `components/normalization/layer_norm.py` |
| Position-wise FFN | `components/feedforward/standard_ffn.py` |
| Encoder block | `blocks/transformer_encoder.py` |
| MLM masking, NSP pairs | `training/objectives/masked_language_modeling.py`, `next_sentence_prediction.py` |
| CLS pooler | `components/pooling/cls_pooling.py` |
| Classification head + gradient step | `components/heads/sequence_classification.py` |
| Assembling the full model | `models/<family>/<model>/modeling.py` |
| Training it on a toy task | `models/<family>/<model>/example.py` |

A component is written once and reused. When a later track needs an existing component (BERT reuses multi-head attention), its step table *links* the earlier step instead of adding blanks. When a later paper changes a component (a causal mask, grouped-query attention), the change goes in a new function or in the matching new file, e.g. `grouped_query.py`, with its own blanks. Blanks are never inserted into a function another track already owns.

## Authoring a step

1. Write the solution file under `solutions/`, with blanks marked (see "Blanks"). Write any given code that has no blanks directly at its library path.
2. Write the tests (see "Tests").
3. Generate the learner file: `python tools/make_exercise.py solutions/<path>.py`.
4. Write the step file `models/<family>/<model>/steps/NN_<step_name>.md` (see "Step files").
5. Add the step to the model `README.md` step table and to `papers/implementation_tracker.md`.
6. Verify. The step is done when all three of these hold:
   - `pytest --solution <test paths>`: every test passes.
   - `pytest <test paths>`: every test fails, each with `NotImplementedError: TODO n …`. If a test passes against the generated file, it tests nothing, so rewrite it.
   - `python tools/make_exercise.py --check <solution paths>` exits 0.

`make_exercise.py` never overwrites a library file that already has content, because it may hold the learner's work. To change a solution after the learner has started, apply the fix and then tell the learner which file to regenerate with `--force`, or what to patch by hand.

## Code shape

- **Functional core.** Each blanked idea is a plain function that takes every weight, table and random draw as an argument, e.g. `multi_head_attention(Q, K, V, W_q, W_k, W_v, W_o, num_heads)`. Tests target these functions.
- **Module wrapper.** Where the library needs an `nn.Module`, it is given code with no blanks: it owns the parameters and calls the functional core in `forward`.
- **Weights multiply from the right** (`x @ W`, with `W` shaped `(in, out)`), matching the paper's notation.
- **Randomness is an argument.** A function never draws random numbers. Mask positions, replacement probabilities, random token IDs and sampled pairs are parameters, so the tests can choose values that reach every branch. Only `example.py` (training) seeds and draws.
- Use absolute imports from the repo root: `from components.attention.multi_head import multi_head_attention`. Composite code (blocks, `modeling.py`) imports the components it builds on, so it runs on the learner's own earlier work.
- The only dependencies are `torch` and `pytest`. Everything runs on CPU.

## Blanks

A blank is the idea the step teaches. Everything around it is given scaffolding: imports, the signature, the docstring, unpacking input shapes, assembling the return value. The learner writes the concept and nothing else.

### Marker syntax (in the solution file)

```python
def multi_head_attention(Q, K, V, W_q, W_k, W_v, W_o, num_heads):
    """Returns shape (B, Lq, D), dtype of Q."""
    B, Lq, D = Q.shape
    Lk = K.shape[1]
    d_head = D // num_heads

    # >>> TODO 1: Project Q, K and V with their weight matrices.
    #     Shapes: (B, L, D) @ (D, D) -> (B, L, D)
    q, k, v = Q @ W_q, K @ W_k, V @ W_v
    # <<< TODO 1

    # >>> TODO 2: Split each projection into num_heads heads.
    #     Shapes: (B, L, D) -> (B, num_heads, L, d_head)
    q = q.reshape(B, Lq, num_heads, d_head).transpose(1, 2)
    k = k.reshape(B, Lk, num_heads, d_head).transpose(1, 2)
    v = v.reshape(B, Lk, num_heads, d_head).transpose(1, 2)
    # <<< TODO 2
    ...
```

`make_exercise.py` keeps the opening marker and the comment lines directly under it. It replaces the code with `raise NotImplementedError("TODO n: <instruction>")` and keeps the closing marker. The learner sees:

```python
    # >>> TODO 1: Project Q, K and V with their weight matrices.
    #     Shapes: (B, L, D) @ (D, D) -> (B, L, D)
    raise NotImplementedError("TODO 1: Project Q, K and V with their weight matrices.")
    # <<< TODO 1
```

### Rules

- **One blank, one idea.** The instruction is one imperative sentence stating the *goal* ("Split each projection into heads"). The *method* ("use `reshape` then `transpose`") goes in the step file's hints. The reference code for a blank is 1–8 lines.
- **Every blank states its contract.** The line under the instruction gives `Shapes:` (input → output) and any rule from the spec that the blank must respect, e.g. `Population variance (correction=0).` or `r == 0.8 belongs to the random-token branch.`
- **Named outputs.** A blank assigns to the variable names that the given code after it uses, so the variable name plus the `Shapes:` line is the full contract.
- **Numbering:** `TODO 1, 2, …` from top to bottom of the file, with no gaps. The tool enforces this.
- **Blanks live inside function or method bodies only**, so importing a module never raises. The tool enforces this.
- **Number of blanks per step by difficulty:** Easy has 1 blank, Medium 2–3, Hard 3–5. A step that needs more than 5 should be split into two steps.
- **Given code stays out of the blanks' territory.** The scaffolding never contains a piece of a blank's answer, such as a precomputed scale factor or a helper that does half of a blank.
- **Whole-function blanks are allowed** for Easy steps, where the function is a single idea (e.g. layer norm). Put the markers around the whole body below the docstring.
- **The blanks in a composite step are the wiring**: residual order, where the norm goes, which hidden state feeds the pooler. They don't re-blank the components being wired.

## Step files

`models/<family>/<model>/steps/NN_<step_name>.md` contains these sections in order:

1. `# NN · <Title>`, then a line with `**Difficulty:** Easy|Medium|Hard` and `**Paper:** <section or equation reference>`, then a line with `**Implement:** <library path>::<function> TODO <range>`, for every blank the step covers.
2. **Problem:** what to implement, in 2–4 sentences.
3. **Spec:** the formula as `$$ … $$` LaTeX, then every convention needed for there to be a single correct numerical answer: which side weights multiply from, population vs sample statistics, where `eps` goes, interval boundaries, output dtype and shape, the exact dict keys returned. Follow the paper's notation.
4. **Examples:** three or more `Input / Output / Explanation` blocks. The tests copy them exactly. At least one explanation gives the *wrong* output a common bug produces ("Using sample variance would give …"). Order them: one tiny case you can check by hand, one that targets a single rule, then one realistic or random-valued case.
5. **Hints:** three `<details><summary>Hint n</summary>…</details>` blocks, from a nudge toward the concept, to the shapes or method, to an almost-complete answer.
6. **Requirements:** a checklist. It includes the forbidden APIs: the library call that would make the step trivial (`F.layer_norm`, `nn.MultiheadAttention`, `F.scaled_dot_product_attention`, `.backward()` in a manual-gradient step).
7. **Run:** the exact `pytest` command for this step's tests.

The model `README.md` holds the paper summary, prerequisite tracks ("BERT assumes the Transformer track"), and a step table with these columns: number, title, difficulty, library file and TODOs, step file link. Steps follow the order data flows through the model. A track covers only what its paper adds and links reused steps from earlier tracks.

## Tests

Tests import library code normally (`from components.normalization.layer_norm import layer_norm`); `pytest --solution` reroutes those imports to `solutions/`. A test file only ever imports from the repo tree, never from `solutions/` directly.

Put each test in the folder for its kind:

| `tests/<kind>/` | What it checks |
|---|---|
| `unit/` | The step file's examples exactly (`test_example_<n>`), every boundary the spec names (`test_boundary_*`), exact return structure (dict keys as a set, Python type of each value, `torch.int64`, 0-dim scalars), and forbidden APIs (`test_forbidden_*`: monkeypatch the API to raise, then call the function) |
| `shape/` | batch > 1, unequal lengths (e.g. `Lq != Lk`), float64 input stays float64, output shape and dtype |
| `numerical_stability/` | Extreme values that break naive code: logits above 100 in float32 and above 700 in float64, all-equal inputs, zero weights |
| `gradient/` | Hand-written gradients and updates compared against `torch.autograd` computed inside the test |
| `reference_parity/` | Agreement with a torch built-in given the same weights (`F.layer_norm`, `nn.MultiheadAttention`, `F.cross_entropy`) |
| `integration/` | Composite code end to end; `example.py` training on a seeded toy task (copy, reverse or classify) reaches a stated loss threshold within a fixed number of steps, in under 30 s on CPU |
| `regression/` | A bug that was found later, pinned with the input that exposed it |

- Compare tensors with `torch.testing.assert_close(out, expected)`, using its default dtype-aware tolerances. In every tensor test, also assert `out.shape` and `out.dtype` explicitly.
- Expected values come from an independent reference: a hand calculation, or a torch built-in or autograd computed inside the test. They are never pasted from a run of the solution file, since the tests exist to check that file.

## Tooling

- `tools/make_exercise.py [--check | --force] <path>...` generates library files from `solutions/` and validates the TODO markers. It accepts solution paths or their repo-tree equivalents, either files or directories.
- `harness.py` reroutes imports to `solutions/` when `IMPL=solution` is set. `conftest.py` sets it for `pytest --solution`. Scripts can use it the same way: `IMPL=solution python models/encoder_only/bert/example.py`.
- `pytest.ini` puts the repo root on the import path and uses importlib import mode, so test files in different folders may share a name.
