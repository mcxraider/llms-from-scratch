# Exercise generated from solutions/components/heads/sequence_classification.py by tools/make_exercise.py. Fill in the TODOs.
"""Sequence classification head and one fine-tuning step, BERT (Devlin et al., 2018), Sections 3.2 and 4.1.

For a sentence-level task (GLUE), BERT feeds the final hidden vector of the [CLS]
token, C = hidden_states[:, 0, :], into a single linear classification layer and
trains it with the standard softmax cross-entropy loss. The paper writes the
weights as W in R^{K x H} and the logits as C W^T. This library multiplies weights
from the right, so here classifier_W has shape (H, C) and the logits are
C @ classifier_W + classifier_b.

This module takes one plain gradient-descent step on the classifier only. The
encoder is frozen (hidden_states is a fixed input) and the gradient is written by
hand, without autograd.
"""

import torch
import torch.nn.functional as F


def bert_fine_tuning_step(hidden_states, labels, classifier_W, classifier_b, learning_rate):
    """Take one SGD step on the [CLS] classification head with mean softmax cross-entropy.

    Args:
        hidden_states: float tensor, shape (B, S, H). Final encoder outputs; position 0 is [CLS].
        labels: int64 tensor, shape (B,). Class index in [0, C) for each sequence.
        classifier_W: float tensor, shape (H, C), same dtype as hidden_states.
        classifier_b: float tensor, shape (C,), same dtype as hidden_states.
        learning_rate: Python float.

    Returns:
        dict with exactly the keys {"new_classifier_W", "new_classifier_b", "loss"}:
          new_classifier_W: shape (H, C), dtype of classifier_W, the weights after one step.
          new_classifier_b: shape (C,), dtype of classifier_b, the bias after one step.
          loss: 0-dim tensor, dtype of hidden_states. The mean cross-entropy over the
            batch, computed with the weights *before* the update.
        The inputs are not modified in place.
    """
    B = hidden_states.shape[0]
    C = classifier_W.shape[1]

    # >>> TODO 1: Compute the class logits from the [CLS] hidden vector.
    #     Shapes: hidden_states (B, S, H) -> h_cls (B, H); h_cls @ classifier_W (H, C) + classifier_b (C,) -> logits (B, C).
    #     [CLS] is position 0; the other positions are not used.
    raise NotImplementedError("TODO 1: Compute the class logits from the [CLS] hidden vector.")
    # <<< TODO 1

    # >>> TODO 2: Turn the logits into class probabilities and the mean cross-entropy loss, stably.
    #     Shapes: logits (B, C) -> probs (B, C), loss () 0-dim. Softmax over classes (dim=-1), mean over the batch.
    #     Must stay finite for logits above 100 (float32) and above 700 (float64).
    raise NotImplementedError("TODO 2: Turn the logits into class probabilities and the mean cross-entropy loss, stably.")
    # <<< TODO 2

    # >>> TODO 3: Compute the gradients of the loss with respect to the classifier weights and bias.
    #     Shapes: G (B, C); grad_W (H, C); grad_b (C,). Average over the batch (see Spec).
    raise NotImplementedError("TODO 3: Compute the gradients of the loss with respect to the classifier weights and bias.")
    # <<< TODO 3

    # >>> TODO 4: Take one gradient-descent step on the classifier weights and bias.
    #     Shapes: (H, C) -> new_W (H, C); (C,) -> new_b (C,). Return new tensors; do not modify the inputs in place.
    raise NotImplementedError("TODO 4: Take one gradient-descent step on the classifier weights and bias.")
    # <<< TODO 4

    return {"new_classifier_W": new_W, "new_classifier_b": new_b, "loss": loss}
