optional_cuda_sources(scaled_mm_entry
  ARCHS ALL
  SRCS "csrc/quantization/w8a8/cutlass/scaled_mm_entry.cu"
)

#
# CUTLASS scaled_mm kernels: c3x (CUTLASS 3.x) for Hopper and Blackwell, c2x
# (CUTLASS 2.x) for older archs (8.9 for FP8).
#
optional_cuda_sources(scaled_mm_c3x_sm90
  ARCHS 9.0a
  SRCS
    "csrc/quantization/w8a8/cutlass/scaled_mm_c3x_sm90.cu"
    "csrc/quantization/w8a8/cutlass/c3x/scaled_mm_sm90_fp8.cu"
    "csrc/quantization/w8a8/cutlass/c3x/scaled_mm_sm90_int8.cu"
    "csrc/quantization/w8a8/cutlass/c3x/scaled_mm_azp_sm90_int8.cu"
    "csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm90_fp8.cu"
  DEFINES ENABLE_SCALED_MM_SM90=1
)

optional_cuda_sources(scaled_mm_c3x_sm120
  ARCHS ${SM120_ARCHS}
  SRCS
    "csrc/quantization/w8a8/cutlass/scaled_mm_c3x_sm120.cu"
    "csrc/quantization/w8a8/cutlass/c3x/scaled_mm_sm120_fp8.cu"
    "csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm120_fp8.cu"
  DEFINES ENABLE_SCALED_MM_SM120=1
)

optional_cuda_sources(scaled_mm_c3x_sm100
  ARCHS ${SM100_ARCHS}
  SRCS
    "csrc/quantization/w8a8/cutlass/scaled_mm_c3x_sm100.cu"
    "csrc/quantization/w8a8/cutlass/c3x/scaled_mm_sm100_fp8.cu"
    "csrc/quantization/w8a8/cutlass/c3x/scaled_mm_blockwise_sm100_fp8.cu"
  DEFINES ENABLE_SCALED_MM_SM100=1
)

optional_cuda_sources(scaled_mm_c2x
  ARCHS 7.5 8.0 8.7 8.9
  SRCS "csrc/quantization/w8a8/cutlass/scaled_mm_c2x.cu"
  DEFINES ENABLE_SCALED_MM_C2X=1
)
# The SM89 kernels in scaled_mm_c2x.cu trap on any other arch, so only
# dispatch to them when that file gets an sm_89 image.
cuda_archs_for_compiler(SCALED_MM_SM89_ARCHS "${CUDA_ARCHS}" 8.9)
if(SCALED_MM_SM89_ARCHS)
  list(APPEND VLLM_STABLE_EXT_DEFINES ENABLE_SCALED_MM_SM89=1)
endif()

#
# CUTLASS MoE kernels
#
optional_cuda_sources(grouped_mm_c3x_sm90
  ARCHS 9.0a
  SRCS "csrc/quantization/w8a8/cutlass/moe/grouped_mm_c3x_sm90.cu"
  DEFINES ENABLE_CUTLASS_MOE_SM90=1
)

optional_cuda_sources(grouped_mm_c3x_sm100
  ARCHS ${SM100_ARCHS}
  SRCS "csrc/quantization/w8a8/cutlass/moe/grouped_mm_c3x_sm100.cu"
  DEFINES ENABLE_CUTLASS_MOE_SM100=1
)

# moe_data.cu is used by all CUTLASS MoE kernels.
optional_cuda_sources(moe_data
  ARCHS ${SM90_PLUS_ARCHS}
  SRCS "csrc/quantization/w8a8/cutlass/moe/moe_data.cu"
)

optional_cuda_sources(w4a8
  ARCHS 9.0a
  SRCS
    "csrc/quantization/cutlass_w4a8/w4a8_mm_entry.cu"
    "csrc/quantization/cutlass_w4a8/w4a8_grouped_mm_entry.cu"
    "csrc/quantization/cutlass_w4a8/w4a8_utils.cu"
)

# Runtime dispatch is gated in vllm/v1/attention/backends/mla/cutlass_mla.py.
optional_cuda_sources(cutlass_mla
  ARCHS ${SM100_ARCHS}
  SRCS "csrc/attention/mla/sm100_cutlass_mla_kernel.cu"
  INCLUDE_DIRECTORIES
    "${CUTLASS_DIR}/examples/77_blackwell_fmha"
    "${CUTLASS_DIR}/examples/common"
)
