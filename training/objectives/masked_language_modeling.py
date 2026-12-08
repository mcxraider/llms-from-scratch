# Exercise generated from solutions/training/objectives/masked_language_modeling.py by tools/make_exercise.py. Fill in the TODOs.
"""Masked language modeling (MLM) inputs, BERT (Devlin et al., 2018), Section 3.1, Task #1, and Appendix A.1.

BERT selects 15% of token positions at random. A selected token is replaced by
[MASK] 80% of the time, by a random token 10% of the time, and left unchanged 10%
of the time. The model must predict the original token at every selected position.

All randomness happens outside this function. The caller passes which positions
were selected (`mask_positions`), one uniform draw r per position
(`replace_probs`) and the random token to use if that branch is taken
(`random_tokens`). No random numbers are drawn here.
"""

import torch


def apply_mlm_mask(token_ids, mask_positions, replace_probs, random_tokens, mask_token_id=103):
    """Corrupt the selected tokens with the 80/10/10 rule and build the MLM labels.

    Args:
        token_ids: int64 tensor, shape (S,) or (B, S). The original token ids.
        mask_positions: bool tensor, same shape. True where a position was selected.
        replace_probs: float tensor, same shape. One draw r in [0, 1) per position.
        random_tokens: int64 tensor, same shape. The random replacement token per position.
        mask_token_id: id of [MASK] (103 in bert-base-uncased).

    Returns:
        dict with exactly the keys {"masked_ids", "labels"}, both torch.int64 tensors
        with the shape of token_ids:
          masked_ids: the corrupted input. At selected positions: mask_token_id if
            r < 0.8, random_tokens if 0.8 <= r < 0.9, the original id if r >= 0.9.
            Unselected positions keep the original id whatever their r.
          labels: the original id at selected positions, -100 everywhere else
            (the ignore_index of torch.nn.CrossEntropyLoss).
        The inputs are not modified in place.
    """
    # >>> TODO 1: Choose each position's 80/10/10 replacement from its draw r.
    #     Shapes: token_ids, replace_probs, random_tokens (S,) or (B, S) -> replacement, same shape, int64.
    #     r < 0.8 -> mask_token_id; 0.8 <= r < 0.9 -> random_tokens; r >= 0.9 -> original id.
    #     r == 0.8 belongs to the random-token branch; r == 0.9 keeps the original id.
    raise NotImplementedError("TODO 1: Choose each position's 80/10/10 replacement from its draw r.")
    # <<< TODO 1

    # >>> TODO 2: Apply the replacement only at the selected positions.
    #     Shapes: (S,) or (B, S) -> masked_ids, same shape, int64. Unselected positions keep their id, even when r < 0.8.
    raise NotImplementedError("TODO 2: Apply the replacement only at the selected positions.")
    # <<< TODO 2

    # >>> TODO 3: Build the labels: the original id where selected, -100 elsewhere.
    #     Shapes: (S,) or (B, S) -> labels, same shape, int64. Kept-unchanged positions (r >= 0.9) are still labelled.
    raise NotImplementedError("TODO 3: Build the labels: the original id where selected, -100 elsewhere.")
    # <<< TODO 3

    return {"masked_ids": masked_ids, "labels": labels}
