# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  return()
endif()

include(CheckCXXCompilerFlag)

vllm_prepare_torch_gomp_shim(VLLM_HYBRID_GOMP_SHIM_DIR)
if(VLLM_HYBRID_GOMP_SHIM_DIR)
  find_library(VLLM_HYBRID_GOMP NAMES gomp PATHS "${VLLM_HYBRID_GOMP_SHIM_DIR}" NO_DEFAULT_PATH REQUIRED)
else()
  find_library(VLLM_HYBRID_GOMP NAMES gomp REQUIRED)
endif()

set(HYBRID_COMMON_FLAGS -O3 -fopenmp -fvisibility=hidden -DVLLM_CPU_EXTENSION)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
  list(APPEND HYBRID_COMMON_FLAGS -fno-tree-pre)
endif()

set(HYBRID_BASE_SRCS
  "${CMAKE_SOURCE_DIR}/csrc/moe/hybrid_cpu_moe_worker.cpp"
  "${CMAKE_SOURCE_DIR}/csrc/cpu/cpu_fused_moe.cpp"
)

function(vllm_add_hybrid_cpu_moe_lib TARGET_NAME EXTRA_SRCS EXTRA_FLAGS EXTRA_DEFS)
  add_library(${TARGET_NAME} SHARED ${HYBRID_BASE_SRCS} ${EXTRA_SRCS})
  set_target_properties(${TARGET_NAME} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    PREFIX "lib"
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH "$ORIGIN;$ORIGIN/../torch/lib"
  )
  if(DEFINED CMAKE_LIBRARY_OUTPUT_DIRECTORY)
    set_target_properties(${TARGET_NAME} PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
    )
  endif()
  target_include_directories(${TARGET_NAME} PRIVATE
    "${CMAKE_SOURCE_DIR}/csrc"
    "${CMAKE_SOURCE_DIR}/csrc/cpu/sgl-kernels"
    ${TORCH_INCLUDE_DIRS}
  )
  target_compile_options(${TARGET_NAME} PRIVATE ${HYBRID_COMMON_FLAGS} ${EXTRA_FLAGS})
  target_compile_definitions(${TARGET_NAME} PRIVATE ${EXTRA_DEFS})
  # Link strictly against c10 + torch_cpu + gomp (accelerator-agnostic, zero CUDA libs)
  target_link_options(${TARGET_NAME} PRIVATE "-Wl,--no-undefined" "-Wl,-S")
  target_link_libraries(${TARGET_NAME} PRIVATE c10 torch_cpu "${VLLM_HYBRID_GOMP}")

  if(TARGET _C)
    add_dependencies(_C ${TARGET_NAME})
  endif()
  install(TARGETS ${TARGET_NAME} LIBRARY DESTINATION vllm COMPONENT _C)
endfunction()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|amd64")
  # 1. Universal x86_64 AVX2 target (Zen 2/3, Skylake/Ice Lake, desktop CPUs)
  vllm_add_hybrid_cpu_moe_lib(
    _C_cpu_moe_avx2
    ""
    "-mavx2;-mfma;-mf16c"
    "VLLM_HAVE_SGL_MOE=0"
  )

  # 2. AVX-512_BF16 + optional AMX target (Zen 4/5 EPYC, Sapphire/Emerald/Granite Rapids)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12.3)
    set(SGL_MOE_SRCS
      "${CMAKE_SOURCE_DIR}/csrc/cpu/cpu_isa.cpp"
      "${CMAKE_SOURCE_DIR}/csrc/cpu/sgl-kernels/moe.cpp"
      "${CMAKE_SOURCE_DIR}/csrc/cpu/sgl-kernels/moe_fp8.cpp"
      "${CMAKE_SOURCE_DIR}/csrc/cpu/sgl-kernels/moe_fp8_w8a8.cpp"
      "${CMAKE_SOURCE_DIR}/csrc/cpu/sgl-kernels/moe_int8.cpp"
      "${CMAKE_SOURCE_DIR}/csrc/cpu/sgl-kernels/moe_int4.cpp"
      "${CMAKE_SOURCE_DIR}/csrc/cpu/sgl-kernels/gemm.cpp"
      "${CMAKE_SOURCE_DIR}/csrc/cpu/sgl-kernels/gemm_fp8.cpp"
      "${CMAKE_SOURCE_DIR}/csrc/cpu/sgl-kernels/gemm_fp8_w8a8.cpp"
      "${CMAKE_SOURCE_DIR}/csrc/cpu/sgl-kernels/gemm_int8.cpp"
      "${CMAKE_SOURCE_DIR}/csrc/cpu/sgl-kernels/gemm_int4.cpp"
    )
    set(AVX512_FLAGS
      -mf16c -mavx512f -mavx512vl -mavx512bw -mavx512dq
      -mavx512bf16 -mavx512vnni -mamx-tile -mamx-bf16 -mamx-int8
      -flax-vector-conversions
    )
    check_cxx_compiler_flag("-mamx-fp8" COMPILER_HAS_AMX_FP8)
    if(COMPILER_HAS_AMX_FP8)
      list(APPEND AVX512_FLAGS -mamx-fp8)
    endif()
    vllm_add_hybrid_cpu_moe_lib(
      _C_cpu_moe_avx512
      "${SGL_MOE_SRCS}"
      "${AVX512_FLAGS}"
      "VLLM_HAVE_SGL_MOE=1"
    )
  endif()
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
  vllm_add_hybrid_cpu_moe_lib(
    _C_cpu_moe_generic
    "${CMAKE_SOURCE_DIR}/csrc/cpu/cpu_fused_moe_int8.cpp"
    "-march=armv8.2-a+bf16+dotprod+fp16+i8mm"
    "VLLM_HAVE_SGL_MOE=0;ARM_BF16_SUPPORT;ARM_I8MM_SUPPORT"
  )
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "ppc64le|powerpc64le")
  vllm_add_hybrid_cpu_moe_lib(
    _C_cpu_moe_generic
    "${CMAKE_SOURCE_DIR}/csrc/cpu/cpu_fused_moe_int8.cpp"
    "-mvsx;-mcpu=power10;-mtune=power10"
    "VLLM_HAVE_SGL_MOE=0"
  )
endif()
