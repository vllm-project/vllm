optional_cuda_sources(nvfp4_entry
  ARCHS ALL
  SRCS
    "csrc/quantization/fp4/nvfp4_quant_entry.cu"
    "csrc/quantization/fp4/nvfp4_scaled_mm_entry.cu"
)

# SM12x FP4 kernels. These share some generic NVFP4 quantization entry
# sources with the SM10x/11x kernels below, so those sources get the gencodes
# of both families when both are requested.
optional_cuda_sources(nvfp4_sm120
  ARCHS ${SM120_ARCHS}
  SRCS
    "csrc/quantization/fp4/nvfp4_quant_kernels.cu"
    "csrc/quantization/fp4/activation_nvfp4_quant_fusion_kernels.cu"
    "csrc/quantization/fp4/nvfp4_experts_quant.cu"
    "csrc/quantization/fp4/nvfp4_scaled_mm_sm120_kernels.cu"
    "csrc/quantization/fp4/nvfp4_blockwise_moe_kernel.cu"
    "csrc/nvfp4_kv_cache_kernels.cu"
  DEFINES ENABLE_NVFP4_SM120=1 ENABLE_CUTLASS_MOE_SM120=1
)

# SM10x/11x FP4 kernels. MXFP4 experts quantization is only built here, and
# only as unsupported stubs before CUDA 12.9.
optional_cuda_sources(nvfp4_mxfp4_sm100
  ARCHS ${SM100_ARCHS}
  SRCS
    "csrc/quantization/fp4/nvfp4_quant_kernels.cu"
    "csrc/quantization/fp4/activation_nvfp4_quant_fusion_kernels.cu"
    "csrc/quantization/fp4/nvfp4_experts_quant.cu"
    "csrc/quantization/fp4/nvfp4_scaled_mm_kernels.cu"
    "csrc/quantization/fp4/nvfp4_blockwise_moe_kernel.cu"
    "csrc/quantization/fp4/mxfp4_experts_quant.cu"
    "csrc/quantization/fp4/mxfp4_blockwise_moe_kernel.cu"
    "csrc/nvfp4_kv_cache_kernels.cu"
    "csrc/nvfp4_ds_mla_cache_kernels.cu"
  DEFINES ENABLE_NVFP4_SM100=1 ENABLE_CUTLASS_MOE_SM100=1
)
