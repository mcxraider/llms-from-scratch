# Exercise generated from solutions/components/pooling/cls_pooling.py by tools/make_exercise.py. Fill in the TODOs.
"""BERT pooler: dense + tanh on the final hidden state of [CLS] (Devlin et al., 2018, Section 3; released code)."""

import torch
from torch import Tensor


def bert_pooler(hidden_states: Tensor, W_pool: Tensor, b_pool: Tensor) -> Tensor:
    """Pool a sequence into one vector from its first ([CLS]) position.

    Args:
        hidden_states: (B, S, D) final encoder outputs; position 0 is [CLS].
        W_pool: (D, D) weight, multiplied from the right (x @ W_pool).
        b_pool: (D,) bias.

    Returns:
        (B, D), same dtype as hidden_states.
    """
    # >>> TODO 1: Pass the [CLS] hidden state through the dense layer and a tanh.
    #     Shapes: (B, D) @ (D, D) + (D,) -> (B, D). Only position 0 is used; weights multiply from the right.
    raise NotImplementedError("TODO 1: Pass the [CLS] hidden state through the dense layer and a tanh.")
    # <<< TODO 1

    return pooled
