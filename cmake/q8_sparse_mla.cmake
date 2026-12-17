# The Q8KV8 prefill kernel uses SM90a GMMA and FlashMLA's CUTLASS headers.
cuda_archs_for_compiler(Q8_SPARSE_MLA_ARCHS "${CUDA_ARCHS}" 12.9: 9.0a)
if(Q8_SPARSE_MLA_ARCHS)
    set(Q8_SPARSE_MLA_SOURCE "csrc/attention/mla/q8_sparse_mla/torch_binding.cu")
    set_gencode_flags_for_srcs(
        SRCS "${Q8_SPARSE_MLA_SOURCE}"
        CUDA_ARCHS "${Q8_SPARSE_MLA_ARCHS}")

    define_extension_target(
        _q8_sparse_mla
        DESTINATION vllm
        LANGUAGE CUDA
        SOURCES "${Q8_SPARSE_MLA_SOURCE}"
        COMPILE_FLAGS ${VLLM_FLASHMLA_GPU_FLAGS}
        ARCHITECTURES ${VLLM_GPU_ARCHES}
        INCLUDE_DIRECTORIES ${FlashMLA_INCLUDES}
        USE_SABI 3
        WITH_SOABI)
    target_compile_definitions(_q8_sparse_mla PRIVATE
        TORCH_TARGET_VERSION=${VLLM_TORCH_TARGET_VERSION}
        USE_CUDA
        CUTE_USE_PACKED_TUPLE=1
        CUTLASS_ENABLE_TENSOR_CORE_MMA=1)
else()
    message(STATUS "Q8 sparse MLA prefill requires CUDA >= 12.9 and SM90a")
    add_custom_target(_q8_sparse_mla)
endif()
