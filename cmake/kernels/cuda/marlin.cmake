# Marlin is also built for 9.0, since Machete does not support all of its
# group sizes and shapes.
cuda_archs_for_compiler(MARLIN_TARGETS "${CUDA_ARCHS}" ${MARLIN_ARCHS})
if(NOT MARLIN_TARGETS)
  message(STATUS "Not building Marlin kernels: no supported archs in ${CUDA_ARCHS}")
  return()
endif()

# Sources are generated for preselected input type pairs and schedules.
list(JOIN CUDA_ARCHS "," MARLIN_ARCHS_STR)
set(MARLIN_GEN_SCRIPT
  "${CMAKE_CURRENT_SOURCE_DIR}/csrc/quantization/marlin/generate_kernels.py")
generate_cuda_sources(marlin "${MARLIN_GEN_SCRIPT}" ARGS ${MARLIN_ARCHS_STR})
set(MARLIN_COMPILE_OPTIONS "-static-global-template-stub=false")
file(GLOB MARLIN_FP16_SRCS
  "csrc/quantization/marlin/sm80_kernel_*_float16.cu")
optional_cuda_sources(marlin_fp16
  ARCHS 8.0+PTX
  SRCS ${MARLIN_FP16_SRCS}
  COMPILE_OPTIONS ${MARLIN_COMPILE_OPTIONS}
)
# BF16 output needs 9.0 for the bf16 atomicAdd PTX.
file(GLOB MARLIN_BF16_SRCS
  "csrc/quantization/marlin/sm80_kernel_*_bfloat16.cu")
optional_cuda_sources(marlin_bf16
  ARCHS ${SM80_SM90_ARCHS}
  SRCS ${MARLIN_BF16_SRCS}
  COMPILE_OPTIONS ${MARLIN_COMPILE_OPTIONS}
)
file(GLOB MARLIN_SM75_SRCS "csrc/quantization/marlin/sm75_kernel_*.cu")
optional_cuda_sources(marlin_sm75
  ARCHS 7.5
  SRCS ${MARLIN_SM75_SRCS}
  COMPILE_OPTIONS ${MARLIN_COMPILE_OPTIONS}
)
optional_cuda_sources(marlin
  ARCHS ${MARLIN_ARCHS}
  SRCS
    "csrc/quantization/marlin/marlin.cu"
    "csrc/quantization/marlin/gptq_marlin_repack.cu"
    "csrc/quantization/marlin/awq_marlin_repack.cu"
  COMPILE_OPTIONS ${MARLIN_COMPILE_OPTIONS}
)

generate_cuda_sources(moe_marlin "${MARLIN_GEN_SCRIPT}"
  ARGS ${MARLIN_ARCHS_STR} "${CMAKE_CURRENT_SOURCE_DIR}/csrc/moe/marlin_moe_wna16")
file(GLOB MARLIN_MOE_SRCS "csrc/moe/marlin_moe_wna16/sm80_kernel_*.cu")
optional_cuda_sources(marlin_moe
  ARCHS 8.0+PTX
  SRCS ${MARLIN_MOE_SRCS}
  COMPILE_OPTIONS ${MARLIN_COMPILE_OPTIONS}
)
file(GLOB MARLIN_MOE_SM75_SRCS "csrc/moe/marlin_moe_wna16/sm75_kernel_*.cu")
optional_cuda_sources(marlin_moe_sm75
  ARCHS 7.5
  SRCS ${MARLIN_MOE_SM75_SRCS}
  COMPILE_OPTIONS ${MARLIN_COMPILE_OPTIONS}
)
optional_cuda_sources(marlin_moe_ops
  ARCHS ${MARLIN_ARCHS}
  SRCS "csrc/moe/marlin_moe_wna16/ops.cu"
  COMPILE_OPTIONS ${MARLIN_COMPILE_OPTIONS}
)
