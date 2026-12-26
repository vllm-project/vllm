include(FetchContent)

# If DEEPGEMM_SRC_DIR is set, DeepGEMM is built from that directory
# instead of downloading.
# It can be set as an environment variable or passed as a cmake argument.
# The environment variable takes precedence.
if (DEFINED ENV{DEEPGEMM_SRC_DIR})
  set(DEEPGEMM_SRC_DIR $ENV{DEEPGEMM_SRC_DIR})
endif()

# Kimi K3 build option, on by default on this branch: also apply
# deepgemm_nvfp4_mega_moe_situ_k31.patch (SiTU in place of SwiGLU in the NVFP4
# Mega MoE epilogue, so other NVFP4 Mega MoE models must not use the build)
# and deepgemm_nvfp4_mega_moe_fold_k31.patch,
# deepgemm_nvfp4_mega_moe_px_k31.patch and
# deepgemm_nvfp4_mega_moe_dep_k31.patch, deepgemm_nvfp4_mega_moe_wsf_k31.patch,
# deepgemm_nvfp4_mega_moe_k9_k31.patch and deepgemm_nvfp4_mega_moe_m1wide_k31.patch
# on top of it.
# It can be set as an environment variable or passed as a cmake argument.
if (DEFINED ENV{VLLM_K31_NVFP4_SITU_PATCH})
  set(VLLM_K31_NVFP4_SITU_PATCH $ENV{VLLM_K31_NVFP4_SITU_PATCH})
endif()
option(VLLM_K31_NVFP4_SITU_PATCH
  "Apply the Kimi K3 SiTU patch to DeepGEMM's NVFP4 Mega MoE kernel" ON)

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
  # with 128x128 block scales (vllm-project/DeepGEMM#57).
  # Targets the PyTorch 2.11 stable ABI (requires PyTorch 2.14+ headers at build time) and CPython 3.10 limited API.
  set(_DEEPGEMM_UPSTREAM_TAG "44cba7d28066182852005c59052f035ebc18e211")

  set(_deepgemm_fc_root "${FETCHCONTENT_BASE_DIR}")
  if(NOT _deepgemm_fc_root)
    set(_deepgemm_fc_root "${CMAKE_BINARY_DIR}/_deps")
  endif()
  set(_deepgemm_src "${_deepgemm_fc_root}/deepgemm-src")
  set(_deepgemm_bin "${_deepgemm_fc_root}/deepgemm-build")
  set(_deepgemm_sub "${_deepgemm_fc_root}/deepgemm-subbuild")

  if(EXISTS "${_deepgemm_src}/deep_gemm/_C.py")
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

  # Local changes on top of the pinned commit, applied to the fetched tree only
  # (a DEEPGEMM_SRC_DIR tree is used as is). A tree that already has a patch,
  # such as a reused _deps checkout, is left alone.
  #   deepgemm_mega_moe_situ_fixed_cost.patch: lower fixed per-call cost of the
  #   FP8/FP4 SiTU Mega MoE kernel for decode-sized launches; outputs are
  #   bitwise identical.
  #   deepgemm_mqa_logits_tmem_prefetch.patch: in the SM100 MQA logits kernel
  #   (contiguous KV, 32 heads), load the next Q token's TMEM accumulators
  #   before the current token's head reduction; logits are bitwise identical.
  #   deepgemm_mqa_logits_defer_store.patch (after the prefetch patch): store a
  #   block's Q tokens after its last head reduction; logits are bitwise
  #   identical, only the order of the global stores changes (K8: MQA
  #   logits -8..-9% at prefill sizes).
  #   deepgemm_nvfp4_mega_moe_situ_k31.patch (only with VLLM_K31_NVFP4_SITU_PATCH):
  #   Kimi K3 SiTU in the NVFP4 Mega MoE epilogue in place of SwiGLU, static
  #   checkpoint input scales and an optional pre-dispatched launch.
  #   deepgemm_nvfp4_mega_moe_fold_k31.patch (only with VLLM_K31_NVFP4_SITU_PATCH,
  #   after the SiTU patch): an optional fold launch of a pre-dispatched NVFP4
  #   Mega MoE launch (TP-sliced latent in and out) for tensor-parallel decode.
  #   deepgemm_nvfp4_mega_moe_px_k31.patch (only with VLLM_K31_NVFP4_SITU_PATCH,
  #   after the fold patch): an optional staged launch released by input-ready
  #   words, the fold combine with every top-k slice in flight, and the combine
  #   readiness of a pre-dispatched launch after the cleanup sync.
  #   deepgemm_nvfp4_mega_moe_dep_k31.patch (only with VLLM_K31_NVFP4_SITU_PATCH,
  #   after the staged-launch patch): decode-path dispatch, combine, multicast,
  #   task order and L1 epilogue changes; outputs are bitwise identical.
  #   deepgemm_nvfp4_mega_moe_wsf_k31.patch (only with VLLM_K31_NVFP4_SITU_PATCH,
  #   after the decode-path patch): optional compressed routed-weight block scales
  #   (int16 / uint8, K31_MM_WSF), re-expanded to the identical E4M3 words in the
  #   kernel; touches the host (csrc) as well as the header. int32 scales compile
  #   exactly as before.
  #   deepgemm_nvfp4_mega_moe_k9_k31.patch (only with VLLM_K31_NVFP4_SITU_PATCH,
  #   after the WSF patch): the K9 prefill header sm100_nvfp4_mega_moe_k9.cuh
  #   (packed FP4 stages, warp-specialised epilogue, 2-deep dispatch pull, PF-MOE
  #   lead schedule), compiled by the host in place of sm100_nvfp4_mega_moe.cuh
  #   only when a K9 host knob is set (DG_K9B_PACKED / DG_K9D_QWG /
  #   DG_K9_EPI_THREADS / DG_K31_K9_HEADER); bitwise identical outputs.
  #   deepgemm_nvfp4_mega_moe_m1wide_k31.patch (only with VLLM_K31_NVFP4_SITU_PATCH,
  #   after the K9 patch): the pre-dispatched (M1) launch above 32 EP ranks in the
  #   default header (K2 set 1), behind the host knob DG_K31_M1_WIDE (vLLM:
  #   K31_M1_WIDE=1); without it the generated source compiles exactly as before.
  set(_dg_patches
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_mega_moe_situ_fixed_cost.patch")
  find_package(Git REQUIRED)
  # The defer-store patch edits a line the prefetch patch adds: once it is in the
  # tree, the prefetch patch no longer reverse-applies but is in too.
  set(_dg_defer_patch
    "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_mqa_logits_defer_store.patch")
  execute_process(
    COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_dg_defer_patch}"
    WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
    RESULT_VARIABLE _dg_defer_present
    OUTPUT_QUIET ERROR_QUIET)
  if(NOT _dg_defer_present EQUAL 0)
    list(APPEND _dg_patches
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_mqa_logits_tmem_prefetch.patch")
  endif()
  list(APPEND _dg_patches "${_dg_defer_patch}")
  if(VLLM_K31_NVFP4_SITU_PATCH)
    set(_dg_situ_patch
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_situ_k31.patch")
    set(_dg_fold_patch
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_fold_k31.patch")
    set(_dg_px_patch
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_px_k31.patch")
    set(_dg_dep_patch
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_dep_k31.patch")
    set(_dg_wsf_patch
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_wsf_k31.patch")
    set(_dg_k9_patch
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_k9_k31.patch")
    set(_dg_m1wide_patch
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_m1wide_k31.patch")
    set(_dg_pxwide_patch
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_pxwide_k31.patch")
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_dg_pxwide_patch}"
      WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
      RESULT_VARIABLE _dg_pxwide_present
      OUTPUT_QUIET ERROR_QUIET)
    set(_dg_ep48_patch
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_ep48_k31.patch")
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_dg_ep48_patch}"
      WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
      RESULT_VARIABLE _dg_ep48_present
      OUTPUT_QUIET ERROR_QUIET)
    # Peer expansion changes context lines in both EP48 and E4. Once
    # installed, those two patches no longer reverse-apply independently.
    set(_dg_peer_sf_patch
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_peer_sf_k31.patch")
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_dg_peer_sf_patch}"
      WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
      RESULT_VARIABLE _dg_peer_sf_present
      OUTPUT_QUIET ERROR_QUIET)
    if(_dg_ep48_present EQUAL 0 OR _dg_peer_sf_present EQUAL 0)
      set(_dg_pxwide_present 0)
    endif()
    # Each of these patches edits lines the one before adds, so once a later
    # patch is in the tree the earlier ones no longer reverse-apply: they are in
    # too.
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_dg_m1wide_patch}"
      WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
      RESULT_VARIABLE _dg_m1wide_present
      OUTPUT_QUIET ERROR_QUIET)
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_dg_k9_patch}"
      WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
      RESULT_VARIABLE _dg_k9_present
      OUTPUT_QUIET ERROR_QUIET)
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_dg_wsf_patch}"
      WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
      RESULT_VARIABLE _dg_wsf_present
      OUTPUT_QUIET ERROR_QUIET)
    if(_dg_pxwide_present EQUAL 0)
      set(_dg_m1wide_present 0)
    endif()
    if(NOT _dg_m1wide_present EQUAL 0 AND NOT _dg_k9_present EQUAL 0 AND
       NOT _dg_wsf_present EQUAL 0)
      execute_process(
        COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_dg_dep_patch}"
        WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
        RESULT_VARIABLE _dg_dep_present
        OUTPUT_QUIET ERROR_QUIET)
      if(NOT _dg_dep_present EQUAL 0)
        execute_process(
          COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_dg_px_patch}"
          WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
          RESULT_VARIABLE _dg_px_present
          OUTPUT_QUIET ERROR_QUIET)
        if(NOT _dg_px_present EQUAL 0)
          execute_process(
            COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_dg_fold_patch}"
            WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
            RESULT_VARIABLE _dg_fold_present
            OUTPUT_QUIET ERROR_QUIET)
          if(NOT _dg_fold_present EQUAL 0)
            list(APPEND _dg_patches "${_dg_situ_patch}")
          endif()
          list(APPEND _dg_patches "${_dg_fold_patch}")
        endif()
        list(APPEND _dg_patches "${_dg_px_patch}")
      endif()
      list(APPEND _dg_patches "${_dg_dep_patch}")
    endif()
    if(NOT _dg_m1wide_present EQUAL 0 AND NOT _dg_k9_present EQUAL 0)
      list(APPEND _dg_patches "${_dg_wsf_patch}")
    endif()
    if(NOT _dg_m1wide_present EQUAL 0)
      list(APPEND _dg_patches "${_dg_k9_patch}")
    endif()
    if(NOT _dg_pxwide_present EQUAL 0)
      list(APPEND _dg_patches "${_dg_m1wide_patch}" "${_dg_pxwide_patch}")
    endif()
    if(NOT _dg_peer_sf_present EQUAL 0)
      list(APPEND _dg_patches "${_dg_ep48_patch}"
        "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_e4_k31.patch")
    endif()
    # The dual variant edits the original prefetch hunk. A rebuilt source
    # tree containing it no longer passes the prefetch reverse check.
    set(_dg_dual_patch
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_dual_k31.patch")
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_dg_dual_patch}"
      WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
      RESULT_VARIABLE _dg_dual_present
      OUTPUT_QUIET ERROR_QUIET)
    set(_dg_hint_sf_patch
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_hint_sf_k31.patch")
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_dg_hint_sf_patch}"
      WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
      RESULT_VARIABLE _dg_hint_sf_present
      OUTPUT_QUIET ERROR_QUIET)
    if(NOT _dg_dual_present EQUAL 0 AND NOT _dg_hint_sf_present EQUAL 0)
      list(APPEND _dg_patches
        "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_prefetch_k31.patch")
    endif()
    list(APPEND _dg_patches "${_dg_peer_sf_patch}")
    if(NOT _dg_hint_sf_present EQUAL 0)
      list(APPEND _dg_patches "${_dg_dual_patch}" "${_dg_hint_sf_patch}")
    endif()
    # The register epilogue extends the shared normalization patch in place.
    set(_dg_fold_reg_patch
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_fold_reg_k31.patch")
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_dg_fold_reg_patch}"
      WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
      RESULT_VARIABLE _dg_fold_reg_present
      OUTPUT_QUIET ERROR_QUIET)
    if(NOT _dg_fold_reg_present EQUAL 0)
      list(APPEND _dg_patches
        "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_fold_norm_k31.patch"
        "${_dg_fold_reg_patch}")
    endif()
    list(APPEND _dg_patches
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_fold_small_k31.patch"
      "${CMAKE_SOURCE_DIR}/cmake/patches/deepgemm_nvfp4_mega_moe_cohort_k31.patch")
  endif()
  foreach(_dg_patch ${_dg_patches})
    execute_process(
      COMMAND "${GIT_EXECUTABLE}" apply --reverse --check "${_dg_patch}"
      WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
      RESULT_VARIABLE _dg_patch_present
      OUTPUT_QUIET ERROR_QUIET)
    if(NOT _dg_patch_present EQUAL 0)
      message(STATUS "DeepGEMM: applying ${_dg_patch}")
      execute_process(
        COMMAND "${GIT_EXECUTABLE}" apply "${_dg_patch}"
        WORKING_DIRECTORY "${deepgemm_SOURCE_DIR}"
        COMMAND_ERROR_IS_FATAL ANY)
    endif()
  endforeach()
endif()

cuda_archs_for_compiler(DEEPGEMM_ARCHS "${CUDA_ARCHS}"
  12.9: 9.0a 10.0f 12.0a 12.1a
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
