# Octave KV cache kernels for NVIDIA GPUs (extension _octave_C, libtorch
# stable ABI). Counterpart of the ROCm Octave ops in _C; the attention backend
# is CUDA_OCTAVE (vllm/v1/attention/backends/cuda_octave_attn.py).
#
# The kernels use mma.sync m16n8k16 (sm_80+) and are validated on sm_86 and
# sm_89; the backend only selects them on the capabilities listed in
# vllm/v1/attention/ops/cuda_octave.py.

cuda_archs_loose_intersection(OCTAVE_CUDA_ARCHS
  "8.0;8.6;8.9;9.0" "${CUDA_ARCHS}")

if(OCTAVE_CUDA_ARCHS)
  set(OCTAVE_CUDA_SRC
    "csrc/attention/octave_cuda/store.cu"
    "csrc/attention/octave_cuda/decode.cu"
    "csrc/attention/octave_cuda/decode_mma.cu")
  set_gencode_flags_for_srcs(
    SRCS "${OCTAVE_CUDA_SRC}"
    CUDA_ARCHS "${OCTAVE_CUDA_ARCHS}")
  # The PyTorch reference rounds every product separately; without
  # contraction the store is bit-exact to it (see store.cu).
  # APPEND: set_gencode_flags_for_srcs stores the gencode flags in the same
  # property.
  set_property(SOURCE ${OCTAVE_CUDA_SRC} APPEND
    PROPERTY COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-fmad=false>")

  message(STATUS "Building Octave CUDA kernels for archs: ${OCTAVE_CUDA_ARCHS}")
  define_extension_target(
    _octave_C
    DESTINATION vllm
    LANGUAGE ${VLLM_GPU_LANG}
    SOURCES ${OCTAVE_CUDA_SRC} "csrc/attention/octave_cuda/torch_bindings.cpp"
    COMPILE_FLAGS ${VLLM_GPU_FLAGS}
    ARCHITECTURES ${VLLM_GPU_ARCHES}
    USE_SABI 3
    WITH_SOABI)
  # Stable ABI: only C-shim APIs of PyTorch >= 2.11 (as _C_stable_libtorch).
  target_compile_definitions(_octave_C PRIVATE
    TORCH_TARGET_VERSION=0x020B000000000000ULL USE_CUDA)
else()
  message(STATUS "Not building Octave CUDA kernels: no supported archs in "
                 "${CUDA_ARCHS}")
endif()
