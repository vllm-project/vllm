include(FetchContent)

set(CUTLASS_ENABLE_HEADERS_ONLY ON CACHE BOOL "Enable only the header library")
set(CUTLASS_REVISION "v4.8.1")

# An environment override takes precedence over a CMake cache entry.
if(DEFINED ENV{VLLM_CUTLASS_SRC_DIR})
  set(VLLM_CUTLASS_SRC_DIR "$ENV{VLLM_CUTLASS_SRC_DIR}")
endif()

if(VLLM_CUTLASS_SRC_DIR)
  get_filename_component(VLLM_CUTLASS_SRC_DIR "${VLLM_CUTLASS_SRC_DIR}" ABSOLUTE)
  message(STATUS "Using local CUTLASS source at ${VLLM_CUTLASS_SRC_DIR}")
  FetchContent_Declare(cutlass SOURCE_DIR "${VLLM_CUTLASS_SRC_DIR}")
else()
  FetchContent_Declare(
    cutlass
    GIT_REPOSITORY https://github.com/nvidia/cutlass.git
    GIT_TAG ${CUTLASS_REVISION}
    GIT_PROGRESS TRUE
    # Shallow clones require a branch or tag. Disable this for a commit hash.
    GIT_SHALLOW TRUE
  )
endif()

FetchContent_MakeAvailable(cutlass)
