include(FetchContent)

if(DEFINED ENV{FLASH_KDA_SRC_DIR})
  set(FLASH_KDA_SRC_DIR $ENV{FLASH_KDA_SRC_DIR})
endif()

if(FLASH_KDA_SRC_DIR)
  FetchContent_Declare(
    flashkda
    SOURCE_DIR ${FLASH_KDA_SRC_DIR}
  )
else()
  FetchContent_Declare(
    flashkda
    GIT_REPOSITORY https://github.com/vllm-project/FlashKDA.git
    GIT_TAG a32181e2efebb75d500912a53a98b8b2a6866e03
    GIT_PROGRESS TRUE
    GIT_SUBMODULES cutlass
  )
endif()

FetchContent_MakeAvailable(flashkda)
message(STATUS "FlashKDA is available at ${flashkda_SOURCE_DIR}")

cuda_archs_for_compiler(FLASH_KDA_ARCHS "${CUDA_ARCHS}"
  12.0: 9.0a
  12.9: 10.0a 10.3a 12.0a
  13.0: 10.0f 12.0f # overrides 10.0a 10.3a 12.0a
)

# Opt-in (off: the loose intersection above decides, as before): compile the
# 10.7a target as SM100 family code (10.0f), as the Kimi K3 in-tree JIT FlashKDA
# fork (models/kimi_k3/nvidia/ops/kda_segscan.py, compute_100f) does: FlashKDA's
# bundled CUTLASS enables setmaxnreg for the SM100 family only. E.g.
# CMAKE_ARGS="-DFLASH_KDA_SM107_AS_SM100F=ON" for an sm_107a-only build.
option(FLASH_KDA_SM107_AS_SM100F
  "Build FlashKDA's 10.7a target as SM100 family code (10.0f)" OFF)
if(FLASH_KDA_SM107_AS_SM100F AND "10.7a" IN_LIST FLASH_KDA_ARCHS)
  list(REMOVE_ITEM FLASH_KDA_ARCHS "10.7a")
  list(APPEND FLASH_KDA_ARCHS "10.0f")
  list(REMOVE_DUPLICATES FLASH_KDA_ARCHS)
endif()

if(FLASH_KDA_ARCHS)
  message(STATUS "FlashKDA CUDA architectures: ${FLASH_KDA_ARCHS}")

  set(FLASH_KDA_SOURCES
    csrc/flashkda_registration.cpp
    ${flashkda_SOURCE_DIR}/csrc/flash_kda.cpp
    ${flashkda_SOURCE_DIR}/csrc/smxx/fwd_launch.cu)
  set(FLASH_KDA_INCLUDES
    ${flashkda_SOURCE_DIR}/csrc
    ${flashkda_SOURCE_DIR}/cutlass/include
    ${flashkda_SOURCE_DIR}/cutlass/examples/common
    ${flashkda_SOURCE_DIR}/cutlass/tools/util/include)

  set_gencode_flags_for_srcs(
    SRCS "${FLASH_KDA_SOURCES}"
    CUDA_ARCHS "${FLASH_KDA_ARCHS}")

  define_extension_target(
    _flashkda_C
    DESTINATION vllm
    LANGUAGE ${VLLM_GPU_LANG}
    SOURCES ${FLASH_KDA_SOURCES}
    COMPILE_FLAGS ${VLLM_GPU_FLAGS}
    ARCHITECTURES ${VLLM_GPU_ARCHES}
    INCLUDE_DIRECTORIES ${FLASH_KDA_INCLUDES}
    USE_SABI 3
    WITH_SOABI)

  target_compile_definitions(_flashkda_C PRIVATE
    TORCH_TARGET_VERSION=0x020B000000000000ULL)
  if(VLLM_GPU_LANG STREQUAL "CUDA")
    target_compile_definitions(_flashkda_C PRIVATE USE_CUDA)
  endif()

  target_compile_options(_flashkda_C PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-UPy_LIMITED_API --expt-relaxed-constexpr --expt-extended-lambda --use_fast_math -O3>
    $<$<COMPILE_LANGUAGE:CXX>:-UPy_LIMITED_API>)
else()
  message(STATUS
    "FlashKDA will not compile: CUDA >=12.0 and a supported architecture "
    "(SM90, SM10x, or SM12x) are required")
  add_custom_target(_flashkda_C)
endif()
