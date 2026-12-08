# BERT (2018)

Devlin et al., *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* ([arXiv:1810.04805](https://arxiv.org/abs/1810.04805), local PDF: [BERT (2018).pdf](BERT%20(2018).pdf)).

BERT is a stack of Transformer encoder blocks pre-trained with two self-supervised objectives: **masked language modeling** (predict 15% of WordPiece tokens that were masked, replaced or kept) and **next sentence prediction** (was sentence B the real next sentence?). Its input is `[CLS] A [SEP] B [SEP]`, embedded as the sum of token, learned position and segment embeddings. The final `[CLS]` vector feeds a pooler and the classification heads used for fine-tuning.

## Prerequisites

This track covers only what BERT adds. Scaled dot-product attention, multi-head attention, layer norm and the position-wise FFN come from the **Transformer (2017)** track (`models/encoder_decoder/transformer/`), which has not been written yet. Steps 01–06, 08 and 10 stand alone. Steps 07, 09 and 11 are **deferred**: they import Transformer components and will be authored once that track exists.

## Steps

| # | Title | Difficulty | Library file :: TODOs | Step file |
|---|---|---|---|---|
| 01 | WordPiece Tokenization | Hard | `tokenization/wordpiece.py::wordpiece_tokenize` TODO 1–3 | [01](steps/01_wordpiece_tokenization.md) |
| 02 | Next Sentence Prediction Pairs | Medium | `training/objectives/next_sentence_prediction.py::create_nsp_pairs` TODO 1–2 | [02](steps/02_next_sentence_prediction_pairs.md) |
| 03 | Packing a Sentence Pair | Medium | `data/collators/bert_inputs.py::pack_sentence_pair` TODO 1–2 | [03](steps/03_packing_a_sentence_pair.md) |
| 04 | Masked Language Modeling | Medium | `training/objectives/masked_language_modeling.py::apply_mlm_mask` TODO 1–3 | [04](steps/04_masked_language_modeling.md) |
| 05 | BERT Embeddings | Easy | `components/embeddings/segment_embedding.py::bert_embeddings` TODO 1 | [05](steps/05_bert_embeddings.md) |
| 06 | GELU | Easy | `components/activations/gelu.py::gelu` TODO 1 | [06](steps/06_gelu.md) |
| — | Scaled dot-product attention, multi-head attention, layer norm, FFN | — | Transformer track (planned) | linked |
| 07 | BERT Encoder Block (padding mask) | Medium | `core/masking.py::padding_mask`, `blocks/transformer_encoder.py::bert_encoder_block` | *deferred* |
| 08 | BERT Pooler | Easy | `components/pooling/cls_pooling.py::bert_pooler` TODO 1 | [08](steps/08_bert_pooler.md) |
| 09 | Masked LM Head (tied decoder) | Medium | `components/heads/masked_lm.py::masked_lm_head` | *deferred* |
| 10 | Fine-tuning Step | Hard | `components/heads/sequence_classification.py::bert_fine_tuning_step` TODO 1–4 | [10](steps/10_fine_tuning_step.md) |
| 11 | Assemble BERT | Medium | `models/encoder_only/bert/modeling.py::bert_forward` | *deferred* |

Run every BERT test that exists so far:

```bash
uv run pytest tests -k "wordpiece or bert_inputs or next_sentence or masked_language or segment_embedding or gelu or cls_pooling or sequence_classification"
```

## Interface contract for the Transformer track

The deferred steps assume these signatures, so the Transformer track must provide them:

- `components/attention/multi_head.py::multi_head_attention(Q, K, V, W_q, W_k, W_v, W_o, num_heads, mask=None)`. `mask` is bool and broadcastable to `(B, h, Lq, Lk)`. `True` means attend.
- `components/normalization/layer_norm.py::layer_norm(x, gamma, beta, eps=1e-5)`. BERT passes `eps=1e-12`.
- `components/feedforward/standard_ffn.py::feed_forward(x, W1, b1, W2, b2, activation=relu)`. BERT passes `gelu`.

Known deviation from the released BERT: the attention projections have no biases. Hugging Face weight conversion is out of scope for now.
