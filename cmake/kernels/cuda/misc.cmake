# Small CUDA registrations without a dedicated generator or kernel family.
optional_cuda_sources(cuda_common
  ARCHS ALL
  SRCS
    "csrc/moe/moe_wna16.cu"
    "csrc/moe/grouped_topk_kernels.cu"
    "csrc/moe/fused_globalize_align_block_size.cu"
    "csrc/moe/permute_unpermute_kernels/moe_permute_unpermute_kernel.cu"
    "csrc/moe/moe_permute_unpermute_op.cu"
    "csrc/fused_qknorm_rope_cache_kernel.cu"
    "csrc/attention/dcp_utils/dcp_direct_a2a_lse_reduce.cu"
    "csrc/attention/dcp_utils/dcp_direct_kv_gather.cu"
    "csrc/attention/dcp_utils/dcp_direct_q_gather.cu"
    "csrc/quantization/awq/gemm_kernels.cu"
    "csrc/minimax_reduce_rms_kernel.cu"
)

# NVFP4 conversion uses family-specific instructions on SM10x/11x.
optional_cuda_sources(minimax_m3_fused
  ARCHS ALL
  PREFER_ARCHS ${SM100_ARCHS}
  SRCS "csrc/fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu"
)

# The packed f32x2 path needs an sm_103a image (see GDN_HAS_F32X2).
optional_cuda_sources(gdn_prefill_conv
  ARCHS ALL
  EXTRA_ARCHS 12.9: 10.3a
  SRCS "csrc/mamba/gdn_prefill_conv.cu"
)

optional_cuda_sources(cooperative_topk
  ARCHS ${SM90_PLUS_ARCHS}
  SRCS "csrc/attention/dsa/topk/cooperative_topk.cu"
  DEFINES VLLM_ENABLE_COOPERATIVE_TOPK=1
)

# Prefer native FP32 warp-max on the SM100 family.
optional_cuda_sources(muse_spark_routing
  ARCHS ALL
  PREFER_ARCHS 13.0: 10.0f
  SRCS "csrc/moe/muse_spark_routing.cu"
)

# Rubin LUT-B MoE GEMM; tcgen05 decompress::lut::b needs CUDA 13.4.
optional_cuda_sources(lut_b_moe
  ARCHS 13.4: 10.7f
  SRCS "csrc/moe/lut_b_moe_sm107.cu"
  DEFINES VLLM_ENABLE_LUT_B_MOE=1
)

optional_cuda_sources(dsv3_fused_a_gemm
  ARCHS ${SM90_PLUS_ARCHS}
  SRCS "csrc/dsv3_fused_a_gemm.cu"
)

# FP32 router GEMM (H=3072, E=256, M<=32).
optional_cuda_sources(fp32_router_gemm
  ARCHS ${SM90_PLUS_ARCHS}
  SRCS "csrc/fp32_router_gemm_entry.cu" "csrc/fp32_router_gemm.cu"
)

# iHC boundary (mma.sync BF16).
optional_cuda_sources(ihc_boundary
  ARCHS ${SM90_PLUS_ARCHS}
  SRCS "csrc/ihc_boundary_kernels.cu"
)

optional_cuda_sources(fused_kda_decode
  ARCHS 13.0: 9.0a 10.0f 12.0f
  SRCS "csrc/kimi_k3/fused_kda_decode_kernel.cu"
  DEFINES VLLM_ENABLE_FUSED_KDA_DECODE=1
  COMPILE_OPTIONS --use_fast_math
)

# The fused GDN decode kernel needs only cp.async and BF16 math; only its
# family-specific targets need CUDA 13.0.
optional_cuda_sources(fused_gdn_decode
  ARCHS
    8.0 8.6 8.9 9.0a
    13.0: 10.0f 11.0f 12.0f
  SRCS
    "csrc/gdn/fused_gdn_decode_kernel.cu"
    "csrc/gdn/fused_gdn_decode_16bit_kernel.cu"
  DEFINES VLLM_ENABLE_FUSED_GDN_DECODE=1
  COMPILE_OPTIONS --use_fast_math
)

# Beam's kernels use NVLink multicast and thread-block clusters. Their norms
# must not contract into FMAs to keep the FP32 boundary exact.
optional_cuda_sources(beam
  ARCHS ${NVLINK_MULTICAST_ARCHS}
  SRCS "csrc/beam/allreduce_norm.cu"
  DEFINES VLLM_ENABLE_BEAM_KERNELS=1
  COMPILE_OPTIONS --fmad=false
)

# Ergo's all-reduce fused with its sublayer boundary uses NVLink multicast.
optional_cuda_sources(ergo
  ARCHS ${NVLINK_MULTICAST_ARCHS}
  SRCS "csrc/ergo/allreduce_norm.cu"
  DEFINES VLLM_ENABLE_ERGO_KERNELS=1
)

# Inkling2's fused all-reduce uses NVLink multicast and thread-block
# clusters. The mixes and norms of its kernels must not contract into FMAs.
optional_cuda_sources(inkling2
  ARCHS ${NVLINK_MULTICAST_ARCHS} 13.0: 11.0f
  SRCS
    "csrc/inkling2/allreduce_conv_mix.cu"
    "csrc/inkling2/conv_mix.cu"
    "csrc/inkling2/seq_parallel.cu"
  DEFINES VLLM_ENABLE_INKLING2_KERNELS=1
  COMPILE_OPTIONS --fmad=false
)

optional_cuda_sources(kimi_k3_attn_res
  ARCHS 13.0: 10.0f
  SRCS "csrc/kimi_k3/attn_res_kernel.cu"
  DEFINES VLLM_ENABLE_KIMI_K3_ATTN_RES=1
  COMPILE_OPTIONS
    --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math
)

# Qwen4Exp HyperConnection up projection + gate mix (tcgen05).
optional_cuda_sources(qwen4_exp_hc
  ARCHS 13.0: 10.0f
  SRCS "csrc/qwen4_exp/hc_up_gate_mix.cu" "csrc/qwen4_exp/hc_down_silu.cu"
  DEFINES VLLM_ENABLE_QWEN4_EXP_HC_UP_GATE_MIX=1
)

optional_cuda_sources(hadacore
  ARCHS ${SM80_SM90_ARCHS}
  SRCS "csrc/quantization/hadamard/hadacore/hadamard_transform_cuda.cu"
)

# Fused MQA top-k uses DeepGEMM headers, available from CUDA 12.9.
optional_cuda_sources(fused_mqa_topk
  ARCHS 12.9: 10.0f
  SRCS "csrc/attention/dsa/fused_mqa_topk/fused_mqa_topk.cu"
  DEFINES VLLM_ENABLE_FUSED_MQA_TOPK=1
  INCLUDE_DIRECTORIES
    "${deepgemm_SOURCE_DIR}/deep_gemm/include"
    "${deepgemm_SOURCE_DIR}/third-party/cutlass/include"
)
