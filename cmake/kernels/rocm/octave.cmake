# Octave KV cache (store, decode, rotation, prefill): only built for the
# validated architectures, gfx1100 (RDNA3), gfx1150/gfx1151 (RDNA3.5) and
# gfx942 (MI300).
if(VLLM_GPU_ARCHES MATCHES "gfx942|gfx1100|gfx1150|gfx1151")
  # MFMA accumulators in VGPRs: in AGPRs every online-softmax rescale of the
  # output copies it through 64 extra VGPRs and halves the occupancy.
  set_source_files_properties(
    "${CMAKE_CURRENT_BINARY_DIR}/csrc/attention/octave_decode_mfma_cdna.hip"
    PROPERTIES COMPILE_FLAGS "-mllvm -amdgpu-mfma-vgpr-form")
  list(APPEND VLLM_STABLE_EXT_SRC
    "csrc/attention/octave_torch_bindings.cpp"
    "csrc/attention/octave_attn.cu"
    "csrc/attention/octave_decode_wmma_rdna3.cu"
    "csrc/attention/octave_prefill_rdna3.cu"
    "csrc/attention/octave_prefill_cdna.cu"
    "csrc/attention/octave_decode_mfma_cdna.cu"
  )
endif()

# RDNA4 Octave ops: bindings and host code here, kernels in the
# octave_rdna4 object library below.
set(VLLM_OCTAVE_RDNA4_ARCHES)
foreach(_arch IN LISTS VLLM_GPU_ARCHES)
  if(_arch STREQUAL "gfx1200" OR _arch STREQUAL "gfx1201")
    list(APPEND VLLM_OCTAVE_RDNA4_ARCHES ${_arch})
  endif()
endforeach()
if(VLLM_OCTAVE_RDNA4_ARCHES)
  list(APPEND VLLM_STABLE_EXT_SRC
    "csrc/attention/octave_rdna4/torch_bindings.cpp"
    "csrc/attention/octave_rdna4/ops.cu")

  # Compile the native HIP kernels only for RDNA4 in multi-arch builds.
  add_library(octave_rdna4 OBJECT
    "csrc/attention/octave_rdna4/geometry.hip"
    "csrc/attention/octave_rdna4/decode.hip"
    "csrc/attention/octave_rdna4/prefill.hip"
    "csrc/attention/octave_rdna4/prefix.hip")
  set_target_properties(octave_rdna4 PROPERTIES
    HIP_STANDARD 20
    HIP_STANDARD_REQUIRED ON
    HIP_ARCHITECTURES "${VLLM_OCTAVE_RDNA4_ARCHES}"
    POSITION_INDEPENDENT_CODE ON)
  # Compressed like the rest of _C: llvm-objdump --offloading (the release
  # arch check in Dockerfile.rocm) reads only the bundles of the first one's kind.
  target_compile_options(octave_rdna4 PRIVATE --offload-compress)
  message(STATUS
    "Building RDNA4 Octave ops for ${VLLM_OCTAVE_RDNA4_ARCHES}")
endif()
