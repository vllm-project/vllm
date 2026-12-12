include(FetchContent)

# If DEEPGEMM_SRC_DIR is set, DeepGEMM is built from that directory
# instead of downloading.
# It can be set as an environment variable or passed as a cmake argument.
# The environment variable takes precedence.
if (DEFINED ENV{DEEPGEMM_SRC_DIR})
  set(DEEPGEMM_SRC_DIR $ENV{DEEPGEMM_SRC_DIR})
endif()

# Local tree: set deepgemm_SOURCE_DIR directly (no FetchContent download).
# Upstream git: use FetchContent_Populate with explicit options (CMP0169 NEW
# disallows one-argument Populate(dep) after Declare; MakeAvailable would run
# DeepGEMM's top-level CMakeLists.txt, which vLLM must not load).
if(DEEPGEMM_SRC_DIR)
  # cmake_path(ABSOLUTE_PATH <var> ...) reads the path from <var>; NORMALIZE is a
  # flag (no trailing path argument). Resolve relative paths against vLLM root.
  set(_deepgemm_user_src "${DEEPGEMM_SRC_DIR}")
  cmake_path(ABSOLUTE_PATH _deepgemm_user_src
    BASE_DIRECTORY "${CMAKE_SOURCE_DIR}"
    NORMALIZE)
  set(DEEPGEMM_SRC_DIR "${_deepgemm_user_src}")
  if(NOT IS_DIRECTORY "${DEEPGEMM_SRC_DIR}")
    message(FATAL_ERROR
      "DEEPGEMM_SRC_DIR is not an existing directory: '${DEEPGEMM_SRC_DIR}'")
  endif()
  set(deepgemm_SOURCE_DIR "${DEEPGEMM_SRC_DIR}")
  message(STATUS "DeepGEMM using local DEEPGEMM_SRC_DIR: ${deepgemm_SOURCE_DIR}")
else()
  set(_DEEPGEMM_UPSTREAM_REPO "https://github.com/vllm-project/DeepGEMM.git")
  # Pinned to the fork's dev branch: upstream's 26/09/30 release (2.8.1)
  # plus the SM120 port, the SM90 paged-MQA kv_block=32/next_n=4 port,
  # configurable SwiGLU alpha/beta, SiTU for FP8/FP4 Mega MoE, and NVFP4
  # Mega MoE, plus swiglustep for BF16/FP8/NVFP4 Mega MoE and F8_128x4
  # SFs for the FP8 einsum output (vllm-project/DeepGEMM#40), plus
  # fp4_fp4_mega_moe and fused post-expert RMSNorm for Muse Spark Open
  # (vllm-project/DeepGEMM#39), and the MX MegaMoE alignment fix
  # (vllm-project/DeepGEMM#43), plus the restored FP32 MQA logits and their
  # `logits_dtype` switch (vllm-project/DeepGEMM#46) and the mega_mhc
  # CUDA-graph replay barrier fix (vllm-project/DeepGEMM#48), plus the SM90
  # FP8 x FP4 Mega MoE kernel (vllm-project/DeepGEMM#44) and the MegaMoE
  # combine-readiness fix under CUDA graph replay (vllm-project/DeepGEMM#59),
  # plus the SM90 paged-MQA metadata kernel compiled once for every batch size
  # (vllm-project/DeepGEMM#63), the SM90 mHC prenorm GEMM WGMMA register
  # reuse fix (vllm-project/DeepGEMM#64), and the SM90 FP8 Mega MoE kernel
  # with 128x128 block scales (vllm-project/DeepGEMM#57), plus the SM90 Mega
  # MoE task-group L1 warmup deadlock fix (vllm-project/DeepGEMM#66),
  # upstream's 26/11/26 release (2.9.4, vllm-project/DeepGEMM#71), the SM90
  # `__fmul2_rn` and SM120 epilogue `apply_values` build fixes
  # (vllm-project/DeepGEMM#72, #73), the fork code moved into
  # `deep_gemm/mega_moe/` (vllm-project/DeepGEMM#78), SM100 Mega MoE relu2,
  # per-expert post-expert RMSNorm and BF16 shared experts
  # (vllm-project/DeepGEMM#79), 2 KiB dispatch pulls for SM90 FP8 Mega MoE
  # (vllm-project/DeepGEMM#70), the device-only `fast_exp_ftz` fix for
  # the nvcc AOT host pass (vllm-project/DeepGEMM#82), TRT-LLM MXFP4
  # ReLU² weights for the SM100 FP8/FP4 Mega MoE extension
  # (vllm-project/DeepGEMM#84), the SM100 Mega MoE BLOCK_M hint
  # `num_tokens_for_block_m` (vllm-project/DeepGEMM#83), and FP8 shared
  # experts with TRT-LLM routed weights (vllm-project/DeepGEMM#85).
  # Targets the PyTorch 2.11 stable ABI (requires PyTorch 2.14+ headers at build time) and CPython 3.10 limited API.
  set(_DEEPGEMM_UPSTREAM_TAG "462baad06ad20b42a4b59d2f79959e5b11a08aa3")

  set(_deepgemm_fc_root "${FETCHCONTENT_BASE_DIR}")
  if(NOT _deepgemm_fc_root)
    set(_deepgemm_fc_root "${CMAKE_BINARY_DIR}/_deps")
  endif()
  set(_deepgemm_src "${_deepgemm_fc_root}/deepgemm-src")
  set(_deepgemm_bin "${_deepgemm_fc_root}/deepgemm-build")
  set(_deepgemm_sub "${_deepgemm_fc_root}/deepgemm-subbuild")

  # Reuse a checkout from an earlier configure only while it is the pinned
  # commit. One with local changes, or at a commit no remote has, is kept.
  set(_deepgemm_reuse FALSE)
  if(EXISTS "${_deepgemm_src}/deep_gemm/_C.py")
    set(_deepgemm_reuse TRUE)
    find_package(Git QUIET)
    if(GIT_FOUND AND EXISTS "${_deepgemm_src}/.git")
      set(_deepgemm_git "${GIT_EXECUTABLE}" -C "${_deepgemm_src}")
      execute_process(
        COMMAND ${_deepgemm_git} rev-parse HEAD
        OUTPUT_VARIABLE _deepgemm_head OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
      execute_process(
        COMMAND ${_deepgemm_git} rev-parse --verify --quiet
                "${_DEEPGEMM_UPSTREAM_TAG}^{commit}"
        OUTPUT_VARIABLE _deepgemm_pin OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
      if(NOT _deepgemm_head STREQUAL _deepgemm_pin)
        execute_process(
          COMMAND ${_deepgemm_git} status --porcelain --untracked-files=no
          OUTPUT_VARIABLE _deepgemm_dirty OUTPUT_STRIP_TRAILING_WHITESPACE
          ERROR_QUIET)
        execute_process(
          COMMAND ${_deepgemm_git} for-each-ref --count=1 --contains HEAD
                  refs/remotes
          OUTPUT_VARIABLE _deepgemm_remote_ref OUTPUT_STRIP_TRAILING_WHITESPACE
          ERROR_QUIET)
        if(_deepgemm_dirty OR NOT _deepgemm_remote_ref)
          message(WARNING "DeepGEMM checkout ${_deepgemm_src} is at "
            "${_deepgemm_head}, not the pinned ${_DEEPGEMM_UPSTREAM_TAG}, but "
            "has local changes or unpushed commits, so it is used as is. "
            "Remove it to fetch the pin, or set DEEPGEMM_SRC_DIR.")
        else()
          message(STATUS "DeepGEMM checkout is at ${_deepgemm_head}, "
            "fetching the pinned ${_DEEPGEMM_UPSTREAM_TAG}")
          file(REMOVE_RECURSE "${_deepgemm_src}" "${_deepgemm_sub}")
          set(_deepgemm_reuse FALSE)
        endif()
      endif()
    endif()
  endif()

  if(_deepgemm_reuse)
    set(deepgemm_SOURCE_DIR "${_deepgemm_src}")
    set(deepgemm_BINARY_DIR "${_deepgemm_bin}")
  else()
    FetchContent_Populate(
      deepgemm
      SUBBUILD_DIR "${_deepgemm_sub}"
      SOURCE_DIR "${_deepgemm_src}"
      BINARY_DIR "${_deepgemm_bin}"
      GIT_REPOSITORY "${_DEEPGEMM_UPSTREAM_REPO}"
      GIT_TAG "${_DEEPGEMM_UPSTREAM_TAG}"
      GIT_SUBMODULES "third-party/cutlass" "third-party/deep_jit"
      GIT_PROGRESS TRUE
    )
  endif()
  message(STATUS "DeepGEMM is available at ${deepgemm_SOURCE_DIR}")
endif()

# DeepGEMM requires CUDA 12.3+ for SM90, 12.9+ for SM100 (official upstream),
# and 12.8+ for SM120 / SM12x. CUDA 13+ can use the family-specific SM12x
# arch; CUDA 12.x builds the arch-specific SM120/SM121 variants.
cuda_archs_for_compiler(DEEPGEMM_ARCHS "${CUDA_ARCHS}"
  12.3: 9.0a
  12.8: 10.0a 12.0a 12.1a
  12.9: 10.0f # overrides 10.0a
  13.0: 12.0f # overrides 12.0a 12.1a
  13.4: 10.7f
)

if(DEEPGEMM_ARCHS)
  message(STATUS "DeepGEMM CUDA architectures: ${DEEPGEMM_ARCHS}")

  #
  # DeepGEMM integration notes
  # --------------------------
  # We vendor DeepGEMM into vllm/third_party/deep_gemm/ and bundle:
  #   - deep_gemm/_C.py (Python shim over torch.ops.deep_gemm)
  #   - deep_gemm/_C_extension.abi3.so (single limited-API extension)
  # The build is delegated to tools/build_deepgemm_C.py (setup.py build_ext).
  #
  # TODO: AOT-compile DeepGEMM's CUDA kernels instead of runtime JIT to drop
  # the vendored CUTLASS/CCCL headers and the CUDA-toolkit-at-runtime
  # requirement.
  #

  message(STATUS "DeepGEMM extension will be built with: ${Python_EXECUTABLE}")

  # add_custom_command does no implicit header scanning; glob explicitly so
  # header-only edits in DeepGEMM/cutlass/deep_jit re-trigger the rebuild.
  file(GLOB_RECURSE _dg_headers
    "${deepgemm_SOURCE_DIR}/csrc/*.h"
    "${deepgemm_SOURCE_DIR}/csrc/*.hpp"
    "${deepgemm_SOURCE_DIR}/deep_gemm/include/*.h"
    "${deepgemm_SOURCE_DIR}/deep_gemm/include/*.hpp"
    "${deepgemm_SOURCE_DIR}/deep_gemm/include/*.cuh"
    "${deepgemm_SOURCE_DIR}/third-party/deep_jit/include/*.h"
    "${deepgemm_SOURCE_DIR}/third-party/deep_jit/include/*.hpp")

  set(_dg_dir "${CMAKE_CURRENT_BINARY_DIR}/deepgemm_C")
  set(_dg_marker "${_dg_dir}/.built")
  add_custom_command(
    OUTPUT "${_dg_marker}"
    COMMAND "${Python_EXECUTABLE}"
            "${CMAKE_SOURCE_DIR}/tools/build_deepgemm_C.py"
            "${deepgemm_SOURCE_DIR}" "${_dg_dir}"
    COMMAND "${CMAKE_COMMAND}" -E touch "${_dg_marker}"
    DEPENDS "${CMAKE_SOURCE_DIR}/tools/build_deepgemm_C.py"
            "${deepgemm_SOURCE_DIR}/csrc/python_api.cpp"
            "${deepgemm_SOURCE_DIR}/deep_gemm/_C.py"
            "${deepgemm_SOURCE_DIR}/setup.py"
            ${_dg_headers}
    COMMENT "Building DeepGEMM _C_extension (abi3)"
    VERBATIM)
  add_custom_target(_deep_gemm_C ALL DEPENDS "${_dg_marker}")

  install(DIRECTORY "${_dg_dir}/"
    DESTINATION vllm/third_party/deep_gemm
    COMPONENT _deep_gemm_C
    FILES_MATCHING
      PATTERN "_C.py"
      PATTERN "_C_extension*.so")

  #
  # Vendor DeepGEMM Python package files
  #
  install(FILES
    "${deepgemm_SOURCE_DIR}/deep_gemm/__init__.py"
    "${deepgemm_SOURCE_DIR}/deep_gemm/locality_domain.py"
    DESTINATION vllm/third_party/deep_gemm
    COMPONENT _deep_gemm_C)

  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/utils/"
    DESTINATION vllm/third_party/deep_gemm/utils
    COMPONENT _deep_gemm_C
    FILES_MATCHING PATTERN "*.py")

  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/testing/"
    DESTINATION vllm/third_party/deep_gemm/testing
    COMPONENT _deep_gemm_C
    FILES_MATCHING PATTERN "*.py")

  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/legacy/"
    DESTINATION vllm/third_party/deep_gemm/legacy
    COMPONENT _deep_gemm_C
    FILES_MATCHING PATTERN "*.py")

  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/mega/"
    DESTINATION vllm/third_party/deep_gemm/mega
    COMPONENT _deep_gemm_C
    FILES_MATCHING PATTERN "*.py")

  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/mega_moe/"
    DESTINATION vllm/third_party/deep_gemm/mega_moe
    COMPONENT _deep_gemm_C
    FILES_MATCHING PATTERN "*.py")

  # Generate envs.py (normally generated by DeepGEMM's setup.py build step)
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/deep_gemm_envs.py"
    "# Pre-installed environment variables\npersistent_envs = dict()\n")
  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/deep_gemm_envs.py"
    DESTINATION vllm/third_party/deep_gemm
    RENAME envs.py
    COMPONENT _deep_gemm_C)

  #
  # Install include files needed for JIT compilation at runtime.
  # The JIT compiler finds these relative to the package directory.
  #

  # DeepGEMM's own CUDA headers
  install(DIRECTORY "${deepgemm_SOURCE_DIR}/deep_gemm/include/"
    DESTINATION vllm/third_party/deep_gemm/include
    COMPONENT _deep_gemm_C)

  # CUTLASS and CuTe headers (vendored for JIT, separate from vLLM's CUTLASS)
  install(DIRECTORY "${deepgemm_SOURCE_DIR}/third-party/cutlass/include/"
    DESTINATION vllm/third_party/deep_gemm/include
    COMPONENT _deep_gemm_C)

else()
  message(STATUS "DeepGEMM will not compile: "
    "unsupported CUDA architecture ${CUDA_ARCHS}")
  # Create empty target so setup.py doesn't fail on unsupported systems
  add_custom_target(_deep_gemm_C)
endif()
