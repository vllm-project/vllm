# CUDA source registration and compiler flags.
include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/cuda_archs.cmake")

# Remove Torch's global flags so each source gets its own targets.
macro(clear_cuda_gencode_flags OUT)
  string(REGEX MATCHALL "-gencode arch=[^ ]+" ${OUT} "${CMAKE_CUDA_FLAGS}")
  string(REGEX REPLACE "-gencode arch=[^ ]+ *" "" CMAKE_CUDA_FLAGS
    "${CMAKE_CUDA_FLAGS}")
endmacro()

function(warn_if_ptx_arch_requested CUDA_ARCH_FLAGS)
  foreach(_ARCH_FLAG ${CUDA_ARCH_FLAGS})
    if(_ARCH_FLAG MATCHES "code=.*compute_[0-9]+[af]?")
      message(WARNING
        "PTX code generation requested in CUDA architecture flags "
        "(${_ARCH_FLAG}), but vLLM does not preserve global PTX requests "
        "when normalizing per-source CUDA architectures. Remove '+PTX' from "
        "TORCH_CUDA_ARCH_LIST or rely on vLLM's built-in per-kernel PTX "
        "selection.")
      return()
    endif()
  endforeach()
endfunction()

# Emit SASS for each target and PTX only for entries marked +PTX.
function(set_gencode_flags_for_srcs)
  cmake_parse_arguments(gen "" "" "SRCS;CUDA_ARCHS" ${ARGN})
  foreach(_arch IN LISTS gen_CUDA_ARCHS)
    _vllm_cuda_arch_parse("${_arch}" _version _suffix _ptx)
    string(REPLACE "." "" _sm "${_version}${_suffix}")
    set(_codes "sm_${_sm}")
    if(_ptx)
      list(APPEND _codes "compute_${_sm}")
    endif()
    foreach(_code IN LISTS _codes)
      set(_flag -gencode arch=compute_${_sm},code=${_code})
      set_property(SOURCE ${gen_SRCS} APPEND PROPERTY COMPILE_OPTIONS
        "$<$<COMPILE_LANGUAGE:CUDA>:${_flag}>")
      message(DEBUG "Setting gencode flag for ${gen_SRCS}: ${_flag}")
    endforeach()
  endforeach()
endfunction()

#
# Add CUDA sources to an extension when the compiler and target architectures
# support them. See cuda_archs.cmake for selection rules and examples.
#
# optional_cuda_sources(<name>
#   ARCHS <archs>|ALL              - versioned targets or all build targets
#   [PREFER_ARCHS <archs>]         - replace matching targets with these variants
#   [EXTRA_ARCHS <archs>]          - add specializations within selected families
#   SRCS <src>...                  - built for the selected archs
#   [EXT <prefix>]                 - extension to add to (default
#                                    VLLM_STABLE_EXT): SRCS go to <prefix>_SRC,
#                                    DEFINES to <prefix>_DEFINES
#   [DEFINES <def>...]             - extension compile definitions
#   [COMPILE_OPTIONS <opt>...]     - extra CUDA compile options for SRCS
#   [INCLUDE_DIRECTORIES <dir>...] - extra include directories for SRCS
# )
#
function(optional_cuda_sources NAME)
  cmake_parse_arguments(ocs "" "EXT"
    "ARCHS;PREFER_ARCHS;EXTRA_ARCHS;SRCS;DEFINES;COMPILE_OPTIONS;INCLUDE_DIRECTORIES"
    ${ARGN})
  if(NOT ocs_ARCHS)
    message(FATAL_ERROR "${NAME} requires ARCHS <targets> or ARCHS ALL")
  endif()
  if("ALL" IN_LIST ocs_ARCHS AND NOT ocs_ARCHS STREQUAL "ALL")
    message(FATAL_ERROR "${NAME} cannot combine ARCHS ALL with explicit targets")
  endif()
  if(NOT ocs_EXT)
    set(ocs_EXT VLLM_STABLE_EXT)
  endif()
  cuda_archs_for_sources(_archs "${CUDA_ARCHS}" "${ocs_ARCHS}"
    "${ocs_PREFER_ARCHS}" "${ocs_EXTRA_ARCHS}")
  if(NOT _archs)
    message(STATUS "Not building ${NAME}: no supported archs for CUDA "
                   "${CMAKE_CUDA_COMPILER_VERSION} in ${CUDA_ARCHS}")
    return()
  endif()
  set_gencode_flags_for_srcs(SRCS "${ocs_SRCS}" CUDA_ARCHS "${_archs}")
  if(ocs_COMPILE_OPTIONS)
    set_property(SOURCE ${ocs_SRCS} APPEND PROPERTY COMPILE_OPTIONS
      "$<$<COMPILE_LANGUAGE:CUDA>:${ocs_COMPILE_OPTIONS}>")
  endif()
  if(ocs_INCLUDE_DIRECTORIES)
    set_property(SOURCE ${ocs_SRCS} APPEND PROPERTY INCLUDE_DIRECTORIES
      ${ocs_INCLUDE_DIRECTORIES})
  endif()
  set(${ocs_EXT}_SRC ${${ocs_EXT}_SRC} ${ocs_SRCS} PARENT_SCOPE)
  set(${ocs_EXT}_DEFINES ${${ocs_EXT}_DEFINES} ${ocs_DEFINES} PARENT_SCOPE)
  message(STATUS "Building ${NAME} for archs: ${_archs}")
endfunction()

#
# Run a Python kernel generator at configure time. It reruns only when the
# script or its ARGS change; its output goes to <binary dir>/<name>_generation.log.
#
function(generate_cuda_sources NAME SCRIPT)
  cmake_parse_arguments(gen "" "" "ARGS;PYTHONPATH" ${ARGN})
  file(MD5 "${SCRIPT}" _hash)
  set(_key "${_hash};${gen_ARGS}")
  string(TOUPPER "${NAME}_GEN_KEY" _cache_var)
  if("$CACHE{${_cache_var}}" STREQUAL "${_key}")
    message(STATUS "${NAME} generation script has not changed, skipping generation.")
    return()
  endif()
  set(_log "${CMAKE_CURRENT_BINARY_DIR}/${NAME}_generation.log")
  list(APPEND gen_PYTHONPATH "$ENV{PYTHONPATH}")
  list(JOIN gen_PYTHONPATH ":" _pythonpath)
  execute_process(
    COMMAND ${CMAKE_COMMAND} -E env "PYTHONPATH=${_pythonpath}"
      ${Python_EXECUTABLE} "${SCRIPT}" ${gen_ARGS}
    RESULT_VARIABLE _result
    OUTPUT_FILE "${_log}"
    ERROR_FILE "${_log}")
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "${NAME} generation failed (${_result}), see ${_log}")
  endif()
  set(${_cache_var} "${_key}" CACHE INTERNAL "")
  message(STATUS "${NAME} generation completed successfully.")
endfunction()
