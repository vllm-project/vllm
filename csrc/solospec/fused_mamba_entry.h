// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Declarations of the SoloSpec fused Mamba-2 mixer kernel: its arguments, the
// list of its variants and the entries of each variant. The kernel is in
// fused_mamba_kernel.cuh. One unit for each variant instantiates it
// (fused_mamba_rows<n>.cu), and fused_mamba_api.cu, which holds the ops, only
// needs this header.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace vllm::solospec::mamba {

struct Args {
  const __nv_bfloat16* proj;
  int64_t s_proj;  // [R, IN_W] in_proj output (row stride)
  const __nv_bfloat16* win;
  int64_t s_wblk, s_wtok,
      s_wdim;  // conv state: block, token and channel strides
  int slen;    // conv state length in tokens
  const __nv_bfloat16* conv_w;
  const __nv_bfloat16* conv_b;  // [CONV, 4] contiguous, [CONV]
  const float* A;
  const void* D;
  const void* dt_bias;
  int d_bf16, dtb_bf16;
  const float* ssm;
  int64_t s_sblk, s_shead, s_sp;  // [NB, NH, P, NS] fp32, NS contiguous
  const int* rows;
  int64_t s_rows;  // [b, >= 1] int32: column 0 is the conv state block
  const int* srows;
  int64_t s_srows, s_scol;  // [b, ROWS] int32: the SSM state blocks
  const int* na;            // [b] int32
  const __nv_bfloat16* norm_w;
  float eps;
  __nv_bfloat16* y;
  int64_t s_y;  // [b ROWS, INTER] BF16 output
};

// The variants: X(heads, channels of a head, state size, groups, convolution
// width, rows of a draft block). The declarations below, the dispatch arms of
// fused_mamba_api.cu and the check of each variant unit come from this list.
// `_SHAPES` and `_BLOCK_LENS` of
// vllm/models/nemotron_h/nvidia/solospec_fused_mamba.py name the same
// variants: the mixers of Nemotron-3.5-Lightning (64 heads) and of
// Nemotron-3.5-Super (128 heads).
#define VLLM_SOLOSPEC_FUSED_MAMBA_VARIANTS(X) \
  X(64, 64, 128, 8, 4, 8)                     \
  X(64, 64, 128, 8, 4, 12)                    \
  X(64, 64, 128, 8, 4, 16)                    \
  X(128, 64, 128, 8, 4, 8)                    \
  X(128, 64, 128, 8, 4, 12)                   \
  X(128, 64, 128, 8, 4, 16)

// Launches the kernel for `num_blocks` draft blocks with thread blocks of
// `threads` threads (256 or 320).
template <int NH, int P, int NS, int NG, int KW, int ROWS>
cudaError_t launch(const Args& a, int num_blocks, int threads,
                   cudaStream_t stream);

// Clusters of the kernel that can be resident at once for thread blocks of
// `threads` threads (host query, no device work).
template <int NH, int P, int NS, int NG, int KW, int ROWS>
cudaError_t max_active_clusters(int threads, int* clusters);

// The entries of one variant; EXT is `extern` to name instantiations that
// another unit provides, and empty in the unit that provides them.
#define VLLM_SOLOSPEC_FUSED_MAMBA_ENTRY(EXT, NH, P, NS, NG, KW, ROWS)          \
  EXT template cudaError_t launch<NH, P, NS, NG, KW, ROWS>(const Args&, int,   \
                                                           int, cudaStream_t); \
  EXT template cudaError_t max_active_clusters<NH, P, NS, NG, KW, ROWS>(int,   \
                                                                        int*);

#define VLLM_SOLOSPEC_FUSED_MAMBA_EXTERN(...) \
  VLLM_SOLOSPEC_FUSED_MAMBA_ENTRY(extern, __VA_ARGS__)
VLLM_SOLOSPEC_FUSED_MAMBA_VARIANTS(VLLM_SOLOSPEC_FUSED_MAMBA_EXTERN)
#undef VLLM_SOLOSPEC_FUSED_MAMBA_EXTERN

constexpr bool is_variant(int nh, int p, int ns, int ng, int kw, int rows) {
#define VLLM_SOLOSPEC_FUSED_MAMBA_MATCH(NH, P, NS, NG, KW, ROWS)              \
  if (nh == NH && p == P && ns == NS && ng == NG && kw == KW && rows == ROWS) \
    return true;
  VLLM_SOLOSPEC_FUSED_MAMBA_VARIANTS(VLLM_SOLOSPEC_FUSED_MAMBA_MATCH)
#undef VLLM_SOLOSPEC_FUSED_MAMBA_MATCH
  return false;
}

// A variant unit instantiates its variant with this. A variant that is not in
// the list has no dispatch arm, so it does not compile.
#define VLLM_SOLOSPEC_FUSED_MAMBA_INSTANTIATE(...)                        \
  static_assert(vllm::solospec::mamba::is_variant(__VA_ARGS__),           \
                "add the variant to VLLM_SOLOSPEC_FUSED_MAMBA_VARIANTS"); \
  namespace vllm::solospec::mamba {                                       \
  VLLM_SOLOSPEC_FUSED_MAMBA_ENTRY(, __VA_ARGS__)                          \
  }

}  // namespace vllm::solospec::mamba
