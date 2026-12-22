# CUDA architecture selection helpers, also usable with cmake -P.
#
# Register CUDA kernels with optional_cuda_sources in cuda.cmake. Selection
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
