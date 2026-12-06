# everything-llms

Large language models built from scratch: components, architectures, training, inference, compression, kernels, evaluation and interpretability.

> **Status:** scaffolding only. Every file is an empty placeholder and nothing is implemented yet.

## Repository structure

```
everything-llms/
│
├── README.md
├── pyproject.toml
├── Makefile
├── .gitignore
│
├── components/
│   │
│   ├── attention/
│   │   ├── scaled_dot_product.py
│   │   ├── multi_head.py
│   │   ├── multi_query.py
│   │   ├── grouped_query.py
│   │   ├── multi_head_latent.py
│   │   ├── cross_attention.py
│   │   ├── sliding_window.py
│   │   ├── sparse_attention.py
│   │   ├── linear_attention.py
│   │   ├── deepseek_sparse_attention.py
│   │   └── tree_attention.py
│   │
│   ├── positional_encoding/
│   │   ├── sinusoidal.py
│   │   ├── learned_absolute.py
│   │   ├── relative_position_bias.py
│   │   ├── rope.py
│   │   ├── partial_rope.py
│   │   ├── alibi.py
│   │   └── scaling/
│   │       ├── linear_scaling.py
│   │       ├── ntk_scaling.py
│   │       └── yarn.py
│   │
│   ├── normalization/
│   │   ├── layer_norm.py
│   │   ├── rms_norm.py
│   │   ├── deep_norm.py
│   │   └── qk_norm.py
│   │
│   ├── activations/
│   │   ├── gelu.py
│   │   ├── silu.py
│   │   └── relu_squared.py
│   │
│   ├── feedforward/
│   │   ├── standard_ffn.py
│   │   ├── glu.py
│   │   ├── swiglu.py
│   │   └── geglu.py
│   │
│   ├── moe/
│   │   ├── expert.py
│   │   ├── shared_expert.py
│   │   ├── mixture_of_experts.py
│   │   ├── routing/
│   │   │   ├── top_k.py
│   │   │   ├── expert_choice.py
│   │   │   └── grouped_top_k.py
│   │   ├── load_balancing/
│   │   │   ├── auxiliary_loss.py
│   │   │   └── auxiliary_loss_free.py
│   │   └── dispatch/
│   │       ├── token_dispatch.py
│   │       └── expert_dispatch.py
│   │
│   ├── state_space/
│   │   ├── vanilla_ssm.py
│   │   ├── structured_ssm.py
│   │   ├── selective_ssm.py
│   │   ├── selective_scan.py
│   │   └── state_space_duality.py
│   │
│   ├── recurrent/
│   │   ├── delta_rule.py
│   │   ├── gated_delta_rule.py
│   │   ├── gated_delta_net.py
│   │   ├── rwkv.py
│   │   └── kimi_delta_attention.py
│   │
│   ├── embeddings/
│   │   ├── token_embedding.py
│   │   ├── segment_embedding.py
│   │   ├── patch_embedding.py
│   │   └── weight_tying.py
│   │
│   ├── residual/
│   │   ├── pre_norm.py
│   │   ├── post_norm.py
│   │   ├── parallel_residual.py
│   │   └── residual_scaling.py
│   │
│   ├── pooling/
│   │   ├── cls_pooling.py
│   │   ├── mean_pooling.py
│   │   ├── last_token_pooling.py
│   │   └── attention_pooling.py
│   │
│   └── heads/
│       ├── causal_lm.py
│       ├── masked_lm.py
│       ├── sequence_classification.py
│       ├── token_classification.py
│       ├── multi_token_prediction.py
│       ├── reward_head.py
│       └── value_head.py
│
├── blocks/
│   ├── transformer_encoder.py
│   ├── transformer_decoder.py
│   ├── causal_decoder.py
│   ├── moe_decoder.py
│   ├── mamba_block.py
│   ├── recurrent_block.py
│   └── hybrid_block.py
│
├── models/
│   │
│   ├── encoder_only/
│   │   ├── bert/
│   │   ├── roberta/
│   │   ├── deberta/
│   │   └── modernbert/
│   │
│   ├── encoder_decoder/
│   │   ├── transformer/
│   │   ├── bart/
│   │   └── t5/
│   │
│   ├── decoder_only/
│   │   ├── gpt2/
│   │   ├── gpt3/
│   │   ├── llama/
│   │   ├── mistral/
│   │   ├── qwen/
│   │   └── gemma/
│   │
│   ├── mixture_of_experts/
│   │   ├── switch_transformer/
│   │   ├── mixtral/
│   │   └── deepseek/
│   │
│   ├── state_space/
│   │   ├── s4/
│   │   ├── mamba/
│   │   └── mamba2/
│   │
│   ├── hybrid/
│   │   ├── jamba/
│   │   ├── kimi_linear/
│   │   └── qwen_hybrid/
│   │
│   ├── embedding_models/
│   │   ├── sentence_bert/
│   │   └── colbert/
│   │
│   └── multimodal/
│       ├── vit/
│       ├── clip/
│       └── llava/
│
├── tokenization/
│   ├── base.py
│   ├── byte_pair_encoding.py
│   ├── wordpiece.py
│   ├── unigram.py
│   ├── byte_level.py
│   └── pretokenization.py
│
├── training/
│   │
│   ├── objectives/
│   │   ├── causal_language_modeling.py
│   │   ├── masked_language_modeling.py
│   │   ├── next_sentence_prediction.py
│   │   ├── span_corruption.py
│   │   ├── contrastive_learning.py
│   │   └── multi_token_prediction.py
│   │
│   ├── pretraining/
│   │   ├── trainer.py
│   │   ├── data_packing.py
│   │   ├── curriculum_learning.py
│   │   └── scaling_laws.py
│   │
│   ├── post_training/
│   │   ├── sft/
│   │   │   └── trainer.py
│   │   ├── preference_optimization/
│   │   │   ├── dpo.py
│   │   │   ├── ipo.py
│   │   │   ├── kto.py
│   │   │   └── orpo.py
│   │   ├── reinforcement_learning/
│   │   │   ├── ppo.py
│   │   │   ├── grpo.py
│   │   │   ├── reinforce.py
│   │   │   ├── rewards/
│   │   │   ├── advantages/
│   │   │   └── rollouts/
│   │   └── distillation/
│   │       ├── sequence_distillation.py
│   │       ├── logit_distillation.py
│   │       ├── feature_distillation.py
│   │       └── on_policy_distillation.py
│   │
│   ├── peft/
│   │   ├── lora.py
│   │   ├── qlora.py
│   │   ├── dora.py
│   │   ├── adapters.py
│   │   └── prefix_tuning.py
│   │
│   ├── optimizers/
│   │   ├── adamw.py
│   │   ├── adafactor.py
│   │   ├── lion.py
│   │   └── muon.py
│   │
│   ├── schedulers/
│   │   ├── linear_warmup.py
│   │   ├── cosine_decay.py
│   │   └── warmup_stable_decay.py
│   │
│   ├── memory_optimization/
│   │   ├── gradient_checkpointing.py
│   │   ├── gradient_accumulation.py
│   │   ├── mixed_precision.py
│   │   └── activation_offloading.py
│   │
│   └── distributed/
│       ├── data_parallel.py
│       ├── tensor_parallel.py
│       ├── pipeline_parallel.py
│       ├── sequence_parallel.py
│       ├── context_parallel.py
│       ├── expert_parallel.py
│       ├── fsdp.py
│       └── zero.py
│
├── inference/
│   │
│   ├── generation/
│   │   ├── autoregressive.py
│   │   ├── prefill.py
│   │   └── decode.py
│   │
│   ├── sampling/
│   │   ├── greedy.py
│   │   ├── temperature.py
│   │   ├── top_k.py
│   │   ├── top_p.py
│   │   ├── min_p.py
│   │   └── beam_search.py
│   │
│   ├── cache/
│   │   ├── kv_cache.py
│   │   ├── static_cache.py
│   │   ├── dynamic_cache.py
│   │   ├── sliding_window_cache.py
│   │   ├── latent_cache.py
│   │   ├── prefix_cache.py
│   │   ├── paged_cache.py
│   │   └── recurrent_state_cache.py
│   │
│   ├── speculative_decoding/
│   │   ├── draft_target.py
│   │   ├── rejection_sampling.py
│   │   ├── medusa.py
│   │   └── eagle.py
│   │
│   ├── batching/
│   │   ├── static_batching.py
│   │   ├── dynamic_batching.py
│   │   ├── continuous_batching.py
│   │   └── chunked_prefill.py
│   │
│   ├── scheduling/
│   │   ├── request_scheduler.py
│   │   └── cache_block_manager.py
│   │
│   └── engine/
│       ├── inference_engine.py
│       ├── model_runner.py
│       └── request_manager.py
│
├── compression/
│   ├── quantization/
│   │   ├── int8.py
│   │   ├── int4.py
│   │   ├── nf4.py
│   │   ├── fp8.py
│   │   ├── gptq.py
│   │   ├── awq.py
│   │   └── smoothquant.py
│   ├── pruning/
│   │   ├── magnitude_pruning.py
│   │   ├── structured_pruning.py
│   │   └── sparsegpt.py
│   └── low_rank/
│       ├── svd.py
│       └── low_rank_approximation.py
│
├── kernels/
│   │
│   ├── reference/
│   │   ├── online_softmax.py
│   │   ├── flash_attention.py
│   │   ├── flash_attention_2.py
│   │   └── parallel_scan.py
│   │
│   ├── triton/
│   │   ├── matmul.py
│   │   ├── softmax.py
│   │   ├── rms_norm.py
│   │   ├── fused_swiglu.py
│   │   ├── flash_attention.py
│   │   ├── flash_attention_2.py
│   │   ├── paged_attention.py
│   │   └── fused_moe.py
│   │
│   └── cuda/
│       ├── matmul.cu
│       ├── softmax.cu
│       ├── reduction.cu
│       └── attention.cu
│
├── data/
│   ├── datasets/
│   ├── preprocessing/
│   ├── collators/
│   ├── samplers/
│   └── synthetic_generation/
│
├── evaluation/
│   ├── metrics/
│   │   ├── perplexity.py
│   │   ├── cross_entropy.py
│   │   ├── retrieval_metrics.py
│   │   └── generation_metrics.py
│   ├── language_understanding/
│   ├── reasoning/
│   ├── long_context/
│   ├── retrieval/
│   └── alignment/
│
├── benchmarks/
│   ├── attention/
│   ├── architectures/
│   ├── kernels/
│   ├── training/
│   ├── inference/
│   ├── quantization/
│   ├── memory/
│   └── distributed/
│
├── analysis/
│   ├── parameter_count.py
│   ├── flops_estimator.py
│   ├── memory_estimator.py
│   ├── kv_cache_estimator.py
│   ├── attention_visualization.py
│   ├── expert_utilization.py
│   ├── gradient_analysis.py
│   └── scaling_analysis.py
│
├── interpretability/
│   ├── activation_patching.py
│   ├── logit_lens.py
│   ├── probing.py
│   ├── sparse_autoencoder.py
│   └── attribution.py
│
├── integrations/
│   ├── huggingface/
│   │   ├── weight_conversion.py
│   │   ├── checkpoint_loading.py
│   │   └── parity_testing.py
│   ├── onnx/
│   └── safetensors/
│
├── serving/
│   ├── api/
│   ├── streaming/
│   └── workers/
│
├── core/
│   ├── configuration.py
│   ├── base_model.py
│   ├── base_attention.py
│   ├── base_cache.py
│   ├── outputs.py
│   ├── registry.py
│   ├── masking.py
│   ├── initialization.py
│   ├── checkpointing.py
│   └── device.py
│
├── configs/
│   ├── models/
│   ├── training/
│   ├── inference/
│   └── experiments/
│
├── experiments/
│   ├── attention_comparison/
│   ├── positional_encoding_comparison/
│   ├── normalization_comparison/
│   ├── dense_vs_moe/
│   ├── attention_vs_ssm/
│   ├── context_length_scaling/
│   └── ablation_studies/
│
├── notebooks/
│   ├── mathematical_derivations/
│   ├── tensor_shape_walkthroughs/
│   ├── architecture_exploration/
│   └── benchmark_analysis/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── gradient/
│   ├── numerical_stability/
│   ├── shape/
│   ├── reference_parity/
│   └── regression/
│
├── papers/
│   ├── README.md
│   ├── reading_list.md
│   ├── implementation_tracker.md
│   ├── foundations/
│   ├── attention/
│   ├── architectures/
│   ├── training/
│   ├── inference/
│   ├── compression/
│   └── interpretability/
│
├── docs/
│   ├── architecture_diagrams/
│   ├── mathematical_derivations/
│   ├── implementation_guides/
│   ├── design_decisions/
│   └── benchmark_results/
│
└── scripts/
    ├── train.py
    ├── evaluate.py
    ├── generate.py
    ├── benchmark.py
    ├── convert_weights.py
    └── reproduce_paper.py
```

## Model directory template

Every model in `models/` uses the same layout. Example:

```
models/decoder_only/llama/
├── README.md
├── configuration.py
├── modeling.py
├── weight_conversion.py
├── example.py
└── paper.md
```

| File | Purpose |
| --- | --- |
| `README.md` | Overview of the model and its architectural choices |
| `configuration.py` | Model config (hyperparameters, dimensions) |
| `modeling.py` | The model implementation, built from `components/` and `blocks/` |
| `weight_conversion.py` | Converts pretrained weights (e.g. Hugging Face) into this implementation |
| `example.py` | Minimal usage example |
| `paper.md` | Notes on the source paper |

## Notes

- Empty folders contain a `.gitkeep` file so git tracks them.
