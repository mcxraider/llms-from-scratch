"""Reference parity for step 05: three nn.Embedding lookups summed, with the same tables."""

import torch
import torch.nn as nn

from components.embeddings.segment_embedding import bert_embeddings


def _reference(token_ids, segment_ids, tok, pos, seg):
    tok_emb = nn.Embedding.from_pretrained(tok)
    pos_emb = nn.Embedding.from_pretrained(pos)
    seg_emb = nn.Embedding.from_pretrained(seg)
    positions = torch.arange(token_ids.shape[1]).unsqueeze(0).expand_as(token_ids)
    return tok_emb(token_ids) + pos_emb(positions) + seg_emb(segment_ids)


def test_matches_nn_embedding_sum():
    g = torch.Generator().manual_seed(1)
    B, S, V, P, H = 2, 9, 30, 12, 8
    token_ids = torch.randint(0, V, (B, S), generator=g)
    segment_ids = (torch.arange(S) >= 5).long().expand(B, S).clone()
    tok = torch.randn(V, H, generator=g)
    pos = torch.randn(P, H, generator=g)
    seg = torch.randn(2, H, generator=g)

    expected = _reference(token_ids, segment_ids, tok, pos, seg)
    out = bert_embeddings(token_ids, segment_ids, tok, pos, seg)
    assert out.shape == (B, S, H)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, expected)
