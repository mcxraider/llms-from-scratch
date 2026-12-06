# everything-llms

An LLM library built from scratch, written as offline LeetCode-style exercises in the style of TensorTonic's "Implement ML Papers From Scratch". The repo owner is the **learner**: they write the core ideas by filling in TODO **blanks**. Agents author everything around the blanks: reference solutions, scaffolding, tests and problem statements.

**Status:** the layout in `README.md` exists, but almost every file is an empty placeholder. A file with content was written on purpose, and a library file that has content may hold the learner's work.

## Where to look

| Need | Read |
|---|---|
| Rules for blanks, solutions, tests, step files, tracks | `CONVENTIONS.md`. It is authoritative; read all of it before touching any exercise. |
| Why the rules are what they are (analysis of the TensorTonic Transformer and BERT tracks) | `paper_question_analysis.md` |
| Library layout | the tree in `README.md` |
| A paper's PDF, link and track | `models/<family>/<model>/`: the `*.pdf`, `paper.md`, `README.md` (track) and `steps/` |
| What has been built so far | `papers/implementation_tracker.md`, plus the `solutions/` tree |
| Images for step files | `assets/<model>-<year>/` |

## Tooling

- `python tools/make_exercise.py <solutions path>` generates the learner's library file from its solution. `--check` validates the markers and checks that the file is up to date. `--force` overwrites the learner's file, so use it only when the learner asks.
- `pytest <tests>` runs against the learner's code. `pytest --solution <tests>` runs against `solutions/`.
- Python is managed with `uv`. `pyproject.toml` is empty: the first agent that needs dependencies runs `uv add torch pytest`. After that, run tests with `uv run pytest …`.

## Creating exercises for a paper

When the learner asks for exercises for a paper ("make the GPT-2 exercises"):

1. **Read.** Read `CONVENTIONS.md`, `paper_question_analysis.md`, the paper PDF in the model's folder, and `papers/implementation_tracker.md` to see which components earlier tracks already cover.
2. **Plan the track and get approval.** Propose a step table to the learner and wait for approval before writing files. For each step give the title, difficulty, library file and function, the number of blanks, and whether it is new or links an existing step. Cover only what this paper adds, in the order data flows through the model, typically 5–9 steps. End with assembling the model (`modeling.py`) and, where it fits, a toy training run (`example.py`).
3. **Author each step** following "Authoring a step" in `CONVENTIONS.md`: write the solution with blanks, then the tests, then generate the learner's file, then write the step file and update the track table and tracker.
4. **Verify each step** against the completion criterion in `CONVENTIONS.md`. Every test passes with `--solution`. Every test fails on the generated file with a `TODO n` error. `--check` exits 0.
5. **Report.** List the steps created, the files touched, the commands the learner runs, and any verification that could not be run.

Work in order: a composite step (a block, `modeling.py`) is authored after the components it imports.

## Working with the learner

- Treat the learner's library files as theirs. Edit a blank only when they ask you to, and change solutions through `solutions/` plus a note telling them what to regenerate or patch.
- When the learner asks for help on an exercise, start with the step file's hints and give the next hint each time they ask. Show solution code only when they explicitly ask for the answer.
- When reviewing their attempt, run that step's tests and explain each failure in terms of the spec rule it breaks.
