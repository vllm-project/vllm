# CUDA architecture selection and source compilation helpers.
#
# Register CUDA kernels with optional_cuda_sources. Selection
# starts from CUDA_ARCHS after the build has filtered the requested targets.
# Reuse a shared list such as SM90_PLUS_ARCHS when its requirements match.
#
#   optional_cuda_sources(my_kernel
#     ARCHS 12.8: 10.0a 10.3a 13.0: 10.0f
#     SRCS "csrc/my_kernel.cu"
#     DEFINES VLLM_ENABLE_MY_KERNEL=1
#   )
#
# Each <CUDA version>: sets the minimum compiler version for the entries
# that follow it up to the next marker. Eligible groups accumulate. Here,
# CUDA 13 replaces both older architecture-specific images with one family
# image. With no match the build skips both the sources and their defines.
# Use x.y for generic code, x.yf for family features and x.ya for features
# specific to one architecture. Append +PTX to also emit PTX for that image.
#
# For kernels with a generic implementation, use ARCHS ALL to start with
# every filtered target. The following options use the same version syntax
# and apply in order. For example, given targets 9.0, 10.0 and 10.7 on CUDA 13.5:
#
#   ARCHS ALL PREFER_ARCHS 13.0: 10.0f
#     Replace each compatible target and keep the rest. Both 10.x targets
#     share 10.0f, yielding 9.0 and 10.0f. An explicit 10.7a stays specialized.
#   ARCHS ALL EXTRA_ARCHS 12.9: 10.3a
#     Keep all three targets and add 10.3a because 10.0 covers SM103.
#     Neither 10.0a nor 10.7 alone would trigger it. Extras cannot trigger
#     other extras.
include_guard(GLOBAL)

# Shared kernel targets for cuda_archs_for_compiler.
set(SM100_ARCHS
  12.8: 10.0a 10.1a 10.3a
  13.0: 10.0f 11.0f # 10.0f overrides 10.0a and 10.3a
  13.4: 10.7f
)
set(SM120_ARCHS
  12.8: 12.0a 12.1a
  13.0: 12.0f # overrides 12.0a 12.1a
)
set(SM90_PLUS_ARCHS 12.8: 9.0a ${SM100_ARCHS} ${SM120_ARCHS})
set(SM80_SM90_ARCHS 8.0 9.0+PTX)
set(NVLINK_MULTICAST_ARCHS 9.0a 10.0a 10.3a 13.0: 10.0f 10.3f)
set(MARLIN_ARCHS 7.5 8.0+PTX)

# Prefer the SASS target when Torch emits mismatched virtual and real
# architectures. PTX-only flags have just the virtual architecture.
function(extract_unique_cuda_archs_ascending OUT_ARCHES CUDA_ARCH_FLAGS)
  set(_archs)
  foreach(_flag IN LISTS CUDA_ARCH_FLAGS)
    if(_flag MATCHES "code=sm_([0-9]+)([0-9][af]?)")
      list(APPEND _archs "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}")
    elseif(_flag MATCHES "arch=compute_([0-9]+)([0-9][af]?)")
      list(APPEND _archs "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _archs)
  list(SORT _archs COMPARE NATURAL ORDER ASCENDING)
  set(${OUT_ARCHES} ${_archs} PARENT_SCOPE)
endfunction()

# Parse <major>.<minor>[a|f][+PTX].
macro(_vllm_cuda_arch_parse ARCH VER SFX PTX)
  if(NOT "${ARCH}" MATCHES "^([0-9]+)\\.([0-9]+)([af]?)(\\+PTX)?$")
    message(FATAL_ERROR "Invalid CUDA arch: '${ARCH}'")
  endif()
  set(${VER} "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}")
  set(${SFX} "${CMAKE_MATCH_3}")
  if(CMAKE_MATCH_4)
    set(${PTX} TRUE)
  else()
    set(${PTX} FALSE)
  endif()
endmacro()

# Approximate CUDA families by major and minimum minor, except sm_101
# (renamed sm_110 in CUDA 13), which belongs to a separate family.
# Remove the exception when source builds require CUDA 13 or later.
function(_vllm_cuda_family_covers OUT BASE TGT)
  string(REGEX MATCH "^[0-9]+" _bm "${BASE}")
  string(REGEX MATCH "^[0-9]+" _tm "${TGT}")
  set(_ok FALSE)
  if(_bm STREQUAL _tm AND TGT VERSION_GREATER_EQUAL BASE)
    set(_ok TRUE)
    if(NOT BASE VERSION_EQUAL TGT AND
       (BASE VERSION_EQUAL 10.1 OR TGT VERSION_EQUAL 10.1))
      set(_ok FALSE)
    endif()
  endif()
  set(${OUT} ${_ok} PARENT_SCOPE)
endfunction()

# For each TGT, prefer an exact SRC, then a family fallback, then a plain
# fallback. Within each group prefer newer SRC, stronger suffix, then PTX.
# An 'a' SRC requires the exact version; 'f' requires the same CUDA family.
# Family matches keep the declared family target. An explicit 'a' target
# specializes compatible family code for that architecture.
# Plain and family targets can reuse an already selected compatible family
# image when falling back to an earlier family source.
# Plain SRC runs on later minors of the same major (across majors with +PTX);
# emit SRC's version, taking TGT's suffix only on an exact version match.
# For a plain TGT, also retain a same-version plain SRC alongside a selected
# suffixed SRC, preserving the plain code's forward compatibility.
# Keep SRC's +PTX, deduplicate outputs and preserve TGT order.
# Example: SRC="7.5;8.0;8.6;9.0;9.0a", TGT="8.0;8.9;9.0"
# yields "8.0;8.6;9.0;9.0a". SRC="10.0f", TGT="10.7" yields "10.0f".
function(cuda_archs_loose_intersection OUT_CUDA_ARCHS SRC_CUDA_ARCHS TGT_CUDA_ARCHS)
  set(_selected)
  foreach(_tgt IN LISTS TGT_CUDA_ARCHS)
    if(_tgt STREQUAL "")
      continue()
    endif()
    _vllm_cuda_arch_parse("${_tgt}" _tv _ts _tp)
    string(REGEX MATCH "^[0-9]+" _tmaj "${_tv}")
    set(_best "")
    set(_best_priority -1)
    set(_best_v "0.0")
    set(_best_r -1)
    set(_best_ptx FALSE)
    set(_plain "")
    set(_plain_ptx FALSE)

    foreach(_src IN LISTS SRC_CUDA_ARCHS)
      if(_src STREQUAL "")
        continue()
      endif()
      _vllm_cuda_arch_parse("${_src}" _sv _ss _sp)
      string(REGEX MATCH "^[0-9]+" _smaj "${_sv}")
      if(_sv VERSION_GREATER _tv)
        continue()
      endif()

      if(_ss STREQUAL "a")
        if(NOT _sv VERSION_EQUAL _tv)
          continue()
        endif()
        set(_cand "${_tv}a")
        set(_r 2)
      elseif(_ss STREQUAL "f")
        _vllm_cuda_family_covers(_ok "${_sv}" "${_tv}")
        if(NOT _ok)
          continue()
        endif()
        if(_ts STREQUAL "a")
          set(_cand "${_tv}a")
        else()
          set(_cand "${_sv}f")
        endif()
        set(_r 1)
      else()
        if(NOT _smaj STREQUAL _tmaj AND NOT _sp)
          continue()
        endif()
        if(_sv VERSION_EQUAL _tv)
          set(_cand "${_tv}${_ts}")
        else()
          set(_cand "${_sv}")
        endif()
        set(_r 0)
      endif()

      if(_sp)
        string(APPEND _cand "+PTX")
      endif()
      if(_r EQUAL 0 AND _ts STREQUAL "" AND _sv VERSION_EQUAL _tv)
        if(_plain STREQUAL "" OR (_sp AND NOT _plain_ptx))
          set(_plain "${_cand}")
          set(_plain_ptx ${_sp})
        endif()
      endif()
      set(_priority 0)
      if(_sv VERSION_EQUAL _tv)
        set(_priority 2)
      elseif(_r EQUAL 1)
        set(_priority 1)
      endif()
      if(_priority GREATER _best_priority OR
         (_priority EQUAL _best_priority AND
          (_sv VERSION_GREATER _best_v OR
           (_sv VERSION_EQUAL _best_v AND _r GREATER _best_r) OR
           (_sv VERSION_EQUAL _best_v AND _r EQUAL _best_r AND
            _sp AND NOT _best_ptx))))
        set(_best "${_cand}")
        set(_best_priority ${_priority})
        set(_best_v "${_sv}")
        set(_best_r ${_r})
        set(_best_ptx ${_sp})
      endif()
    endforeach()

    if(_best_r GREATER 0 AND NOT _plain STREQUAL "")
      list(APPEND _selected "${_plain}")
    endif()
    if(_best_priority EQUAL 1 AND NOT _ts STREQUAL "a")
      # Keep the requested version for the later family coverage check.
      list(APPEND _selected "${_tv}:${_best}")
    elseif(NOT _best STREQUAL "")
      list(APPEND _selected "${_best}")
    endif()
  endforeach()

  # Resolve fallbacks after all direct matches, regardless of target order.
  set(_out)
  foreach(_arch IN LISTS _selected)
    if(_arch MATCHES "^([^:]+):(.+)$")
      set(_target "${CMAKE_MATCH_1}")
      set(_arch "${CMAKE_MATCH_2}")
      set(_fallback "${_arch}")
      set(_reuse_version "0.0")
      foreach(_image IN LISTS _selected)
        if(_image MATCHES "^([0-9]+[.][0-9]+)f([+]PTX)?$")
          set(_family "${CMAKE_MATCH_1}")
          set(_ptx "${CMAKE_MATCH_2}")
          _vllm_cuda_family_covers(_covered "${_family}" "${_target}")
          if(_covered AND (_ptx OR NOT _fallback MATCHES "[+]PTX$") AND
             (_family VERSION_GREATER _reuse_version OR
              (_family VERSION_EQUAL _reuse_version AND _ptx)))
            set(_arch "${_image}")
            set(_reuse_version "${_family}")
          endif()
        endif()
      endforeach()
    endif()
    list(APPEND _out "${_arch}")
  endforeach()
  if(_out)
    list(REMOVE_DUPLICATES _out)
  endif()
  set(${OUT_CUDA_ARCHS} ${_out} PARENT_SCOPE)
endfunction()

# Filter versioned declarations before matching them against build targets.
function(_vllm_cuda_supported_archs OUT)
  set(_min 0)
  set(_supported)
  foreach(_tok ${ARGN})
    if(_tok MATCHES "^([0-9]+([.][0-9]+)*):$")
      set(_min ${CMAKE_MATCH_1})
    elseif(_tok MATCHES ":$")
      message(FATAL_ERROR "Invalid CUDA version marker '${_tok}', expected e.g. 13.0:")
    elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL _min)
      list(APPEND _supported ${_tok})
      if(NOT DEFINED _min_${_tok} OR _min VERSION_GREATER _min_${_tok})
        set(_min_${_tok} "${_min}")
      endif()
    endif()
  endforeach()
  foreach(_family ${_supported})
    if(_family MATCHES "^([0-9]+[.][0-9]+)f$")
      set(_family_ver "${CMAKE_MATCH_1}")
      foreach(_arch ${_supported})
        if(_arch MATCHES "^([0-9]+[.][0-9]+)a$")
          set(_arch_ver "${CMAKE_MATCH_1}")
          if(NOT _min_${_family} VERSION_GREATER _min_${_arch})
            continue()
          endif()
          _vllm_cuda_family_covers(_covered "${_family_ver}" "${_arch_ver}")
          if(_covered)
            list(REMOVE_ITEM _supported "${_arch}")
          endif()
        endif()
      endforeach()
    endif()
  endforeach()
  set(${OUT} "${_supported}" PARENT_SCOPE)
endfunction()

#
# Select the architectures a kernel supports with the current CUDA compiler and
# take their loose intersection with `TGT_CUDA_ARCHS`.
#
# The supported architectures (ARGN) are listed after the minimum CUDA version
# that can build them, written as a `<version>:` marker; architectures before
# the first marker need no minimum version. A family target overrides covered
# arch-specific targets declared for older compilers. Lists can be concatenated.
#
# Example:
#   cuda_archs_for_compiler(OUT "9.0;10.0"
#     9.0a
#     12.8: 10.0a 10.1a 10.3a
#     13.0: 10.0f 10.7f)
#   OUT is "9.0a;10.0a" with CUDA 12.9 and "9.0a;10.0f" with CUDA 13.0.
#
function(cuda_archs_for_compiler OUT_CUDA_ARCHS TGT_CUDA_ARCHS)
  _vllm_cuda_supported_archs(_supported ${ARGN})
  cuda_archs_loose_intersection(_archs "${_supported}" "${TGT_CUDA_ARCHS}")
  set(${OUT_CUDA_ARCHS} ${_archs} PARENT_SCOPE)
endfunction()

# Select per-source images, preserving generic targets without a preferred
# variant. Extra specializations must already be covered by a base image.
function(cuda_archs_for_sources OUT TARGETS ARCHS PREFER_ARCHS EXTRA_ARCHS)
  if(ARCHS STREQUAL "ALL")
    set(_base "${TARGETS}")
  else()
    cuda_archs_for_compiler(_base "${TARGETS}" ${ARCHS})
  endif()

  if(PREFER_ARCHS)
    _vllm_cuda_supported_archs(_preferred ${PREFER_ARCHS})
    set(_images)
    foreach(_target IN LISTS _base)
      cuda_archs_loose_intersection(_image "${_preferred}" "${_target}")
      if(NOT _image)
        set(_image "${_target}")
      elseif(_target MATCHES "[+]PTX$")
        list(TRANSFORM _image APPEND "+PTX" REGEX "^[^+]+$")
      endif()
      list(APPEND _images ${_image})
    endforeach()
    set(_base "${_images}")
  endif()

  set(_result "${_base}")
  if(EXTRA_ARCHS)
    _vllm_cuda_supported_archs(_extras ${EXTRA_ARCHS})
    foreach(_extra IN LISTS _extras)
      _vllm_cuda_arch_parse("${_extra}" _version _suffix _ptx)
      foreach(_image IN LISTS _base)
        _vllm_cuda_arch_parse("${_image}" _v _s _p)
        _vllm_cuda_family_covers(_covers "${_v}" "${_version}")
        if(_covers AND (NOT _s STREQUAL "a" OR _v VERSION_EQUAL _version))
          list(APPEND _result "${_extra}")
          break()
        endif()
      endforeach()
    endforeach()
  endif()
  list(REMOVE_DUPLICATES _result)
  set(${OUT} "${_result}" PARENT_SCOPE)
endfunction()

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

# Check the toolchain before fetching dependencies or generating sources.
function(vllm_check_cuda_toolchain)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.8)
    message(FATAL_ERROR
      "Building vLLM from source requires CUDA Toolkit 12.8 or newer "
      "(found ${CMAKE_CUDA_COMPILER_VERSION}).")
  elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 12.9)
    message(DEPRECATION
      "CUDA 12.8 support will be removed in a future release. "
      "Upgrade to CUDA 12.9 or newer to build DeepGEMM, FlashMLA and DeepSelect.")
  endif()

  # DeepGEMM and DeepSelect host code uses C++20 <format>, which libstdc++
  # provides only from GCC 13 onward.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
      AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS "13")
    message(FATAL_ERROR
      "GCC >= 13 is required to build vLLM with CUDA (found ${CMAKE_CXX_COMPILER_VERSION}). "
      "The DeepGEMM and DeepSelect dependencies use C++20 <format> in host code, "
      "which libstdc++ does not provide before GCC 13. "
      "See: https://github.com/vllm-project/vllm/issues/58158")
  endif()
endfunction()

# Strip Torch's global gencode flags so each kernel builds only for the
# architectures it supports. Kernels that need PTX must request +PTX in
# their own declarations, regardless of TORCH_CUDA_ARCH_LIST.
function(vllm_configure_cuda_archs)
  set(_supported 7.5 8.0 8.6 8.7 8.9 9.0 10.0)
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.0)
    # Rubin can run SM100 family code and can also be targeted directly.
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.4)
      list(APPEND _supported 10.7)
    endif()
    list(APPEND _supported 11.0 12.0)
  else()
    list(APPEND _supported 10.1 10.3 12.0 12.1)
  endif()

  clear_cuda_gencode_flags(_flags)
  warn_if_ptx_arch_requested("${_flags}")
  extract_unique_cuda_archs_ascending(_archs "${_flags}")
  message(STATUS "CUDA target architectures: ${_archs}")
  cuda_archs_loose_intersection(_archs "${_supported}" "${_archs}")
  message(STATUS "CUDA supported target architectures: ${_archs}")
  if(NOT _archs)
    message(FATAL_ERROR
      "No supported CUDA architectures; the build would produce a binary "
      "with no usable kernels. Detected gencode flags: ${_flags}; "
      "supported: ${_supported}. "
      "Set TORCH_CUDA_ARCH_LIST for your GPU (e.g. 12.0).")
  endif()
  set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS}" PARENT_SCOPE)
  set(CUDA_ARCHS "${_archs}" PARENT_SCOPE)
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
# Add CUDA sources to _C when the compiler and target architectures
# support them. See the examples at the top of this file.
#
# optional_cuda_sources(<name>
#   ARCHS <archs>|ALL              - versioned targets or all build targets
#   [PREFER_ARCHS <archs>]         - replace matching targets with these variants
#   [EXTRA_ARCHS <archs>]          - add specializations within selected families
#   SRCS <src>...                  - built for the selected archs
#   [DEFINES <def>...]             - extension compile definitions
#   [COMPILE_OPTIONS <opt>...]     - extra CUDA compile options for SRCS
#   [INCLUDE_DIRECTORIES <dir>...] - extra include directories for SRCS
# )
#
function(optional_cuda_sources NAME)
  cmake_parse_arguments(ocs "" ""
    "ARCHS;PREFER_ARCHS;EXTRA_ARCHS;SRCS;DEFINES;COMPILE_OPTIONS;INCLUDE_DIRECTORIES"
    ${ARGN})
  if(NOT ocs_ARCHS)
    message(FATAL_ERROR "${NAME} requires ARCHS <targets> or ARCHS ALL")
  endif()
  if("ALL" IN_LIST ocs_ARCHS AND NOT ocs_ARCHS STREQUAL "ALL")
    message(FATAL_ERROR "${NAME} cannot combine ARCHS ALL with explicit targets")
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
  set(VLLM_STABLE_EXT_SRC ${VLLM_STABLE_EXT_SRC} ${ocs_SRCS} PARENT_SCOPE)
  set(VLLM_STABLE_EXT_DEFINES ${VLLM_STABLE_EXT_DEFINES} ${ocs_DEFINES} PARENT_SCOPE)
  message(STATUS "Building ${NAME} for archs: ${_archs}")
endfunction()

#
# Run a Python kernel generator at configure time, unless `STAMP` already holds
# the key for `SCRIPT`, the extra `INPUTS` (files hashed) and `ARGS`, and every
# `OUTPUTS` glob matches something. The stamp is kept next to the generated
# sources so it is shared across build directories, and removed before
# regenerating so an interrupted run is redone. Editing `SCRIPT` or `INPUTS`,
# or another build directory regenerating (rewriting `STAMP`), reruns
# configure. The output goes to <binary dir>/<name>_generation.log.
#
# generate_cuda_sources(<name> <script> STAMP <file> OUTPUTS <globs...>
#                       [INPUTS <files...>] [ARGS <args...>]
#                       [PYTHONPATH <dirs...>])
#
function(generate_cuda_sources NAME SCRIPT)
  cmake_parse_arguments(gen "" "STAMP" "ARGS;PYTHONPATH;OUTPUTS;INPUTS" ${ARGN})
  if(NOT gen_STAMP)
    message(FATAL_ERROR "generate_cuda_sources(${NAME}): STAMP is required")
  endif()
  set(_inputs "${SCRIPT}" ${gen_INPUTS})
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    ${_inputs} "${gen_STAMP}")

  set(_hashes "")
  foreach(_input IN LISTS _inputs)
    file(MD5 "${_input}" _hash)
    string(APPEND _hashes "${_hash}")
  endforeach()
  string(MD5 _key "${_hashes}")
  string(APPEND _key ";${gen_ARGS}")

  set(_last_key "")
  if(EXISTS "${gen_STAMP}")
    file(READ "${gen_STAMP}" _last_key)
  endif()
  set(_outputs_found TRUE)
  foreach(_glob IN LISTS gen_OUTPUTS)
    file(GLOB _matches "${_glob}")
    if(NOT _matches)
      set(_outputs_found FALSE)
    endif()
  endforeach()
  if("${_last_key}" STREQUAL "${_key}" AND _outputs_found)
    message(STATUS "${NAME} generation inputs have not changed, skipping generation.")
    return()
  endif()

  file(REMOVE "${gen_STAMP}")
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
  file(WRITE "${gen_STAMP}" "${_key}")
  message(STATUS "${NAME} generation completed successfully.")
endfunction()
