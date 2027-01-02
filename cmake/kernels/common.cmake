# Both backends compile these sources. HIPify translates the shared .cu files
# for ROCm. Keep platform-specific flags and sources in cuda/ or rocm/.
set(VLLM_STABLE_EXT_SRC
  "csrc/torch_bindings.cpp"
  "csrc/cuda_view.cu"
  "csrc/cuda_utils_kernels.cu"
  "csrc/activation_kernels.cu"
  "csrc/muse_spark_mul_tanh_soft_cap_kernel.cu"
  "csrc/ngram_embedding_kernels.cu"
  "csrc/vocab_parallel_embedding_kernels.cu"
  "csrc/quantization/activation_kernels.cu"
  "csrc/quantization/w8a8/int8/scaled_quant.cu"
  "csrc/quantization/w8a8/fp8/common.cu"
  "csrc/quantization/w8a8/fp8/per_token_group_quant.cu"
  "csrc/quantization/gptq/shuffle.cu"
  "csrc/pos_encoding_kernels.cu"
  # Fused MUSE-Spark qknorm/rope/kv-insert is instantiated one unit per
  # head_dim: with the whole op in one unit it is one of the longest compiles
  # of a 9-arch build. _api keeps the public entry point and forwards on
  # head_dim.
  "csrc/fused_muse_spark_qknorm_rope_kv_insert_api.cu"
  "csrc/fused_muse_spark_qknorm_rope_kv_insert_hd64.cu"
  "csrc/fused_muse_spark_qknorm_rope_kv_insert_hd128.cu"
  "csrc/fused_muse_spark_qknorm_rope_kv_insert_hd256.cu"
  "csrc/fused_qknorm_rope_kernel.cu"
  "csrc/layernorm_kernels.cu"
  "csrc/layernorm_quant_kernels.cu"
  "csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu"
  "csrc/quantization/fused_kernels/fused_silu_mul_block_quant.cu"
  "csrc/attention/merge_attn_states.cu"
  "csrc/sampler.cu"
  "csrc/attention/dsa/topk/top_k_per_row.cu"
  "csrc/attention/dsa/topk/topk.cu"
  "csrc/cache_kernels.cu"
  "csrc/cache_kernels_fused.cu"
  "csrc/custom_all_gather_reduce_scatter.cu"
  "csrc/custom_all_gather_reduce_scatter_ops.cpp"
  "csrc/custom_all_reduce.cu"
  "csrc/fused_deepseek_v4_qnorm_rope_kv_insert_kernel.cu"
  "csrc/fused_kimi_k3_mla_key_concat_kv_cache_kernel.cu"
  "csrc/hisparse_kernels.cu")

list(APPEND VLLM_STABLE_EXT_SRC
  "csrc/moe/torch_bindings.cpp"
  "csrc/moe/moe_align_sum_kernels.cu"
  "csrc/moe/topk_softmax_kernels.cu"
  "csrc/moe/topk_softplus_sqrt.cu"
  # Split softplus-sqrt instantiations by gating and index dtype so Ninja
  # can compile the nine pairs in parallel.
  "csrc/moe/topk_softplus_sqrt_f32_int32.cu"
  "csrc/moe/topk_softplus_sqrt_f32_uint32.cu"
  "csrc/moe/topk_softplus_sqrt_f32_int64.cu"
  "csrc/moe/topk_softplus_sqrt_f16_int32.cu"
  "csrc/moe/topk_softplus_sqrt_f16_uint32.cu"
  "csrc/moe/topk_softplus_sqrt_f16_int64.cu"
  "csrc/moe/topk_softplus_sqrt_bf16_int32.cu"
  "csrc/moe/topk_softplus_sqrt_bf16_uint32.cu"
  "csrc/moe/topk_softplus_sqrt_bf16_int64.cu")
