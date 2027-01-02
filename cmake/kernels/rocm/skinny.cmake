# Skinny GEMMs (_rocm_C_skinny, linked into _C)
#
# The skinny GEMM launchers are split per kernel family: the kernels (and the
# device code they instantiate) are shared through skinny_gemms.cuh, but each
# family gets its own translation unit so ninja compiles them in parallel.
set(VLLM_SKINNY_SRC
  "csrc/rocm/skinny_gemms_llmm1.cu"
  "csrc/rocm/skinny_gemms_swmmac.cu"
  "csrc/rocm/skinny_gemms_wvsplitk.cu"
  "csrc/rocm/skinny_gemms_wvsplitkrc.cu"
  "csrc/rocm/skinny_gemms_wvsplitkq.cu")

# The int4 and int8 skinny GEMMs are instantiated one unit per N_in (a
# template over N_in, see skinny_gemms_int{4,8}.h), with the int4 dense and MoE
# kernels in separate units so they compile in parallel: with the whole op in
# one unit the 9-arch build spends its entire length compiling that single file.
# skinny_gemms_int{4,8}_api.cu keep the public entry points and dispatch on
# N_in, with extern template keeping the device code in the per-N_in units.
set(VLLM_SKINNY_INT4_SRC
  "csrc/rocm/skinny_gemms_int4_api.cu"
  "csrc/rocm/skinny_gemms_int4_n1.cu"
  "csrc/rocm/skinny_gemms_int4_n2.cu"
  "csrc/rocm/skinny_gemms_int4_n3.cu"
  "csrc/rocm/skinny_gemms_int4_n4.cu"
  "csrc/rocm/skinny_gemms_int4_n5.cu"
  "csrc/rocm/skinny_gemms_int4_n6.cu"
  "csrc/rocm/skinny_gemms_int4_n7.cu"
  "csrc/rocm/skinny_gemms_int4_n8.cu"
  "csrc/rocm/skinny_gemms_int4_moe_n1.cu"
  "csrc/rocm/skinny_gemms_int4_moe_n2.cu"
  "csrc/rocm/skinny_gemms_int4_moe_n4.cu")
set(VLLM_SKINNY_INT8_SRC
  "csrc/rocm/skinny_gemms_int8_api.cu"
  "csrc/rocm/skinny_gemms_int8_n1.cu"
  "csrc/rocm/skinny_gemms_int8_n2.cu"
  "csrc/rocm/skinny_gemms_int8_n3.cu"
  "csrc/rocm/skinny_gemms_int8_n4.cu"
  "csrc/rocm/skinny_gemms_int8_n5.cu")
# All families are built into _rocm_C_skinny below. Their op registrations
# are in rocm/torch_bindings.cpp, built into _C.
list(APPEND VLLM_SKINNY_SRC ${VLLM_SKINNY_INT4_SRC} ${VLLM_SKINNY_INT8_SRC})

# skinny_gemms*.cu are built on gfx9/gfx11 ISA (MFMA, dot2/dot4, legacy
# s_waitcnt asm) that gfx1250 (gfx12) does not provide. Exclude them from the
# gfx1250 build and disable their op registrations (VLLM_SKIP_SKINNY_GEMMS);
# vLLM falls back to default/Triton GEMM for those ops on gfx1250.
set(VLLM_SKINNY_ARCHES ${VLLM_GPU_ARCHES})
list(FILTER VLLM_SKINNY_ARCHES EXCLUDE REGEX "gfx1250")
if(VLLM_SKINNY_ARCHES)
  message(STATUS "Building skinny_gemms for archs: ${VLLM_SKINNY_ARCHES}")
  hipify_sources_target(VLLM_SKINNY_HIP_SRCS _rocm_C_skinny "${VLLM_SKINNY_SRC}")
  unset(_VLLM_LAST_HIPIFY_TARGET)
  add_library(_rocm_C_skinny OBJECT ${VLLM_SKINNY_HIP_SRCS})
  add_dependencies(_rocm_C_skinny hipify_all)
  set_source_files_properties(${VLLM_SKINNY_HIP_SRCS} PROPERTIES LANGUAGE ${VLLM_GPU_LANG})
  set_target_properties(_rocm_C_skinny PROPERTIES
    ${VLLM_GPU_LANG}_ARCHITECTURES "${VLLM_SKINNY_ARCHES}"
    POSITION_INDEPENDENT_CODE ON)
  target_include_directories(_rocm_C_skinny PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/csrc)
  target_compile_options(_rocm_C_skinny PRIVATE
    $<$<COMPILE_LANGUAGE:${VLLM_GPU_LANG}>:${VLLM_GPU_FLAGS}>)
  # The skinny GEMMs only use the stable ABI and are linked into
  # _C, so they build against its TORCH_TARGET_VERSION.
  target_compile_definitions(_rocm_C_skinny PRIVATE
    TORCH_TARGET_VERSION=${VLLM_TORCH_TARGET_VERSION} USE_ROCM)
  target_link_libraries(_rocm_C_skinny PRIVATE torch)
  target_link_libraries(_C PRIVATE _rocm_C_skinny)
else()
  message(STATUS "Only gfx1250, skipping skinny_gemms")
  target_compile_definitions(_C PRIVATE VLLM_SKIP_SKINNY_GEMMS)
endif()
