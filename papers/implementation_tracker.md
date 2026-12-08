# Implementation tracker

One row per step. Status: **ready** (solution, tests, learner file and step file written and verified), **deferred** (planned, waiting on a dependency), **linked** (reused from another track).

| Track | # | Step | Library file :: TODOs | Status | Notes |
|---|---|---|---|---|---|
| BERT (2018) | 01 | WordPiece Tokenization | `tokenization/wordpiece.py::wordpiece_tokenize` TODO 1–3 | ready | |
| BERT (2018) | 02 | Next Sentence Prediction Pairs | `training/objectives/next_sentence_prediction.py::create_nsp_pairs` TODO 1–2 | ready | |
| BERT (2018) | 03 | Packing a Sentence Pair | `data/collators/bert_inputs.py::pack_sentence_pair` TODO 1–2 | ready | |
| BERT (2018) | 04 | Masked Language Modeling | `training/objectives/masked_language_modeling.py::apply_mlm_mask` TODO 1–3 | ready | |
| BERT (2018) | 05 | BERT Embeddings | `components/embeddings/segment_embedding.py::bert_embeddings` TODO 1 | ready | |
| BERT (2018) | 06 | GELU | `components/activations/gelu.py::gelu` TODO 1 | ready | |
| BERT (2018) | — | SDPA, MHA, LayerNorm, FFN | Transformer track | linked | Transformer track not yet written; see the interface contract in `models/encoder_only/bert/README.md` |
| BERT (2018) | 07 | BERT Encoder Block (padding mask) | `core/masking.py::padding_mask`, `blocks/transformer_encoder.py::bert_encoder_block` | deferred | needs MHA (with `mask`), layer norm, FFN (with `activation`) |
| BERT (2018) | 08 | BERT Pooler | `components/pooling/cls_pooling.py::bert_pooler` TODO 1 | ready | |
| BERT (2018) | 09 | Masked LM Head | `components/heads/masked_lm.py::masked_lm_head` | deferred | needs layer norm |
| BERT (2018) | 10 | Fine-tuning Step | `components/heads/sequence_classification.py::bert_fine_tuning_step` TODO 1–4 | ready | |
| BERT (2018) | 11 | Assemble BERT | `models/encoder_only/bert/modeling.py::bert_forward` | deferred | needs steps 07 and 09 |
