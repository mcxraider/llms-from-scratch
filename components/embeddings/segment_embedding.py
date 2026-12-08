# Exercise generated from solutions/components/embeddings/segment_embedding.py by tools/make_exercise.py. Fill in the TODOs.
"""BERT input embeddings: token + learned position + segment (Devlin et al., 2018, Section 3, Figure 2)."""

from torch import Tensor


def bert_embeddings(
    token_ids: Tensor,
    segment_ids: Tensor,
    token_embeddings: Tensor,
    position_embeddings: Tensor,
    segment_embeddings: Tensor,
) -> Tensor:
    """Sum the token, position and segment embeddings of every input position.

    Args:
        token_ids: (B, S) int64 WordPiece ids, each in [0, V).
        segment_ids: (B, S) int64, 0 for sentence A and 1 for sentence B.
        token_embeddings: (V, H) token table.
        position_embeddings: (P, H) learned position table, P >= S. Position s uses row s.
        segment_embeddings: (2, H) segment table.

    Returns:
        (B, S, H), same dtype as the tables. No LayerNorm or dropout is applied here.
    """
    S = token_ids.shape[1]

    # >>> TODO 1: Build each position's input embedding as the sum of its token, position and segment embeddings.
    #     Shapes: token rows (B, S, H) + position rows 0..S-1 (S, H), shared by every sequence + segment rows (B, S, H) -> (B, S, H)
    raise NotImplementedError("TODO 1: Build each position's input embedding as the sum of its token, position and segment embeddings.")
    # <<< TODO 1

    return embeddings
