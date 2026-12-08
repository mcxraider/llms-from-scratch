"""GELU activation, exact erf form (Hendrycks & Gimpel, 2016; used by BERT, Appendix A.2)."""

import math

import torch
from torch import Tensor


def gelu(x: Tensor) -> Tensor:
    """Gaussian Error Linear Unit: x * Phi(x), with Phi the standard normal CDF.

    Args:
        x: tensor of any shape, floating dtype.

    Returns:
        Tensor with the same shape and dtype as x.
    """
    # >>> TODO 1: Scale each input by the standard normal CDF evaluated at that input.
    #     Shapes: (...) -> (...), dtype of x. Exact form Phi(x) = 0.5 * (1 + erf(x / sqrt(2))), not the tanh approximation.
    out = 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))
    # <<< TODO 1

    return out
