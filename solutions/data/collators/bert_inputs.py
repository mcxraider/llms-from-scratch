"""Packing a sentence pair into BERT's input format (Devlin et al. 2018, Section 3, Figure 2)."""

import torch


def pack_sentence_pair(ids_a, ids_b, max_length, cls_id=101, sep_id=102, pad_id=0):
    """Pack two token-id lists as `[CLS] A [SEP] B [SEP]`, right-padded to `max_length`.

    Args:
        ids_a, ids_b: list[int], the WordPiece ids of sentence A and sentence B (no special tokens).
        max_length: int, the length of every returned tensor.
        cls_id, sep_id, pad_id: special-token ids (bert-base-uncased defaults).

    Returns:
        dict with exactly the keys "input_ids", "segment_ids", "attention_mask",
        each a torch.int64 tensor of shape (max_length,).

    Raises:
        ValueError: if len(ids_a) + len(ids_b) + 3 > max_length.
    """
    if len(ids_a) + len(ids_b) + 3 > max_length:
        raise ValueError(
            f"pair needs {len(ids_a) + len(ids_b) + 3} positions but max_length is {max_length}"
        )

    # >>> TODO 1: Build the [CLS] A [SEP] B [SEP] token list and its segment ids.
    #     Output: tokens, segments (lists of length len(ids_a) + len(ids_b) + 3).
    #     Rule: [CLS], A and the first [SEP] are segment 0; B and the last [SEP] are segment 1.
    tokens = [cls_id] + list(ids_a) + [sep_id] + list(ids_b) + [sep_id]
    segments = [0] * (len(ids_a) + 2) + [1] * (len(ids_b) + 1)
    # <<< TODO 1

    # >>> TODO 2: Right-pad tokens and segments to max_length and build the attention mask.
    #     Output: tokens, segments, attention (lists of length max_length).
    #     Rule: a pad position gets token pad_id, segment 0 and mask 0; every real position gets mask 1.
    num_pad = max_length - len(tokens)
    attention = [1] * len(tokens) + [0] * num_pad
    tokens = tokens + [pad_id] * num_pad
    segments = segments + [0] * num_pad
    # <<< TODO 2

    return {
        "input_ids": torch.tensor(tokens, dtype=torch.int64),
        "segment_ids": torch.tensor(segments, dtype=torch.int64),
        "attention_mask": torch.tensor(attention, dtype=torch.int64),
    }
