# Octave KV cache kernels for NVIDIA GPUs (extension _octave_C, libtorch
# stable ABI). Counterpart of the ROCm Octave ops in _C; the attention backend
# is CUDA_OCTAVE (vllm/v1/attention/backends/cuda_octave_attn.py).
#
# Architectures: the decode kernels use mma.sync.m16n8k16 (sm_80+); the store
# and the other decode kernels need nothing newer. No shared list matches
# (SM90_PLUS_ARCHS starts at 9.0a), so the generic images are listed here:
# 8.0, 8.6, 8.9 and 9.0, no family or arch-specific targets. The kernels are
# validated on sm_86 and sm_89; the backend only selects them on the
# capabilities listed in vllm/v1/attention/ops/cuda_octave.py.
#
# The PyTorch reference rounds every product separately; without contraction
# the store is bit-exact to it (see store.cu), hence --fmad=false.
optional_cuda_sources(octave_cuda
  ARCHS 8.0 8.6 8.9 9.0
  SRCS
    "csrc/attention/octave_cuda/store.cu"
    "csrc/attention/octave_cuda/decode.cu"
    "csrc/attention/octave_cuda/decode_mma.cu"
  EXT OCTAVE
  COMPILE_OPTIONS --fmad=false
)

if(OCTAVE_SRC)
  define_extension_target(
    _octave_C
    DESTINATION vllm
    LANGUAGE ${VLLM_GPU_LANG}
    SOURCES ${OCTAVE_SRC} "csrc/attention/octave_cuda/torch_bindings.cpp"
    COMPILE_FLAGS ${VLLM_GPU_FLAGS}
    ARCHITECTURES ${VLLM_GPU_ARCHES}
    USE_SABI 3
    WITH_SOABI)
  # Stable ABI: only C-shim APIs of PyTorch >= 2.11 (as _C_stable_libtorch).
  target_compile_definitions(_octave_C PRIVATE
    TORCH_TARGET_VERSION=0x020B000000000000ULL USE_CUDA)
else()
  # setup.py builds every extension target by name; an empty target keeps
  # builds without an sm_8x/sm_90 target working (_octave_C is optional).
  add_custom_target(_octave_C)
endif()
