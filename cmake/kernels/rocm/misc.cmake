list(APPEND VLLM_STABLE_EXT_SRC
  "csrc/fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu"
  "csrc/rocm/quickreduce/torch_bindings.cpp"
  "csrc/rocm/quickreduce/custom_quickreduce.cu")

# The runtime gate in kda_decode.py handles unsupported devices in mixed builds.
set(FUSED_KDA_DECODE_HIP_ARCHS ${VLLM_GPU_ARCHES})
list(FILTER FUSED_KDA_DECODE_HIP_ARCHS INCLUDE REGEX "gfx942|gfx950")
if(FUSED_KDA_DECODE_HIP_ARCHS)
  set(FUSED_KDA_DECODE_HIP_SRC
    "csrc/kimi_k3/fused_kda_decode_kernel_rocm.cu")
  list(APPEND VLLM_STABLE_EXT_SRC "${FUSED_KDA_DECODE_HIP_SRC}")
  list(APPEND VLLM_STABLE_EXT_DEFINES VLLM_ENABLE_FUSED_KDA_DECODE=1)
  message(STATUS
    "Building fused KDA decode for HIP archs: ${FUSED_KDA_DECODE_HIP_ARCHS}")
endif()

set(FUSED_KDA_CHUNK_HIP_ARCHS ${VLLM_GPU_ARCHES})
list(FILTER FUSED_KDA_CHUNK_HIP_ARCHS INCLUDE REGEX "gfx950")
if(FUSED_KDA_CHUNK_HIP_ARCHS)
  set(FUSED_KDA_CHUNK_HIP_SRC
    "csrc/kimi_k3/fused_kda_chunk_kernel_rocm.cu")
  list(APPEND VLLM_STABLE_EXT_SRC "${FUSED_KDA_CHUNK_HIP_SRC}")
  list(APPEND VLLM_STABLE_EXT_DEFINES VLLM_ENABLE_FUSED_KDA_CHUNK=1)
  message(STATUS
    "Building fused KDA chunk for HIP archs: ${FUSED_KDA_CHUNK_HIP_ARCHS}")
endif()

# Gate RDNA sources and their operator registrations together.
if(VLLM_GPU_ARCHES MATCHES "gfx1100")
  list(APPEND VLLM_STABLE_EXT_DEFINES VLLM_ROCM_GFX1100)
  list(APPEND VLLM_STABLE_EXT_SRC
    "csrc/rocm/q_gemm_rdna3.cu"
    "csrc/rocm/q_gemm_rdna3_wmma.cu"
    "csrc/rocm/moe_q_gemm_rdna3.cu"
    "csrc/rocm/moe_q4_wmma_rdna3.cu"
    "csrc/rocm/mxfp4_w4a8_gemv_rdna3.cu")
endif()

if(VLLM_GPU_ARCHES MATCHES "gfx115[0-3]")
  list(APPEND VLLM_STABLE_EXT_DEFINES VLLM_ROCM_GFX115X)
  list(APPEND VLLM_STABLE_EXT_SRC
    "csrc/rocm/rdna35_gdn_chunked.cu")
endif()

# The W4A8 MoE decode kernel supports every gfx11 GPU (gfx1100-gfx1103,
# gfx1150, gfx1151), so it does not need gfx1100 in the target list.
if(VLLM_GPU_ARCHES MATCHES "gfx11[0-9]+")
  list(APPEND VLLM_STABLE_EXT_DEFINES VLLM_ROCM_GFX11)
  list(APPEND VLLM_STABLE_EXT_SRC
    "csrc/rocm/moe_w4a8_decode_rdna3.cu")
endif()

# Registrations of the ROCm ops built into _C, in the
# _rocm_C namespace.
list(APPEND VLLM_STABLE_EXT_SRC "csrc/rocm/torch_bindings.cpp")

# TopK softplus-sqrt specializes on wavefront size. ROCm exposes that
# value at runtime, so both arms are instantiated unless the build says which
# one the targeted archs can select (gfx9xx is wave64, every other supported
# arch is wave32 - that is what Utils::get_warp_size() returns). Keep the
# ^gfx9 predicate below in sync with the __GFX9__ branch of
# Utils::get_warp_size() in csrc/core/cuda_compat.h.
set(TOPK_WAVE_ONLY_DEFINE "")
set(_MOE_WAVE64_ARCHS ${VLLM_GPU_ARCHES})
list(FILTER _MOE_WAVE64_ARCHS INCLUDE REGEX "^gfx9")
set(_MOE_WAVE32_ARCHS ${VLLM_GPU_ARCHES})
list(FILTER _MOE_WAVE32_ARCHS EXCLUDE REGEX "^gfx9")
if(_MOE_WAVE64_ARCHS AND NOT _MOE_WAVE32_ARCHS)
  message(STATUS "topk softplus-sqrt: wave64 only (gfx9 archs: ${VLLM_GPU_ARCHES})")
  set(TOPK_WAVE_ONLY_DEFINE VLLM_TOPK_SOFTPLUS_SQRT_WAVE64_ONLY)
elseif(_MOE_WAVE32_ARCHS AND NOT _MOE_WAVE64_ARCHS)
  message(STATUS "topk softplus-sqrt: wave32 only (non-gfx9 archs: ${VLLM_GPU_ARCHES})")
  set(TOPK_WAVE_ONLY_DEFINE VLLM_TOPK_SOFTPLUS_SQRT_WAVE32_ONLY)
else()
  message(STATUS "topk softplus-sqrt: both wavefront sizes (archs: ${VLLM_GPU_ARCHES})")
endif()
if (TOPK_WAVE_ONLY_DEFINE)
  # Set on the whole extension rather than per source: the dispatch unit also
  # sees the launcher template body, and one definition for the target keeps
  # every unit consistent (the dispatch does not instantiate it, see the
  # extern declarations in the header).
  list(APPEND VLLM_STABLE_EXT_DEFINES ${TOPK_WAVE_ONLY_DEFINE})
endif()
