// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The ops of the SoloSpec fused Mamba-2 mixer kernel. The kernel is
// instantiated one unit for each variant (see fused_mamba_rows<n>.cu); this
// unit checks the arguments and dispatches, so it includes the declaration
// header and not the kernel header.
#include <optional>

#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "../core/registration.h"
#include "../torch_utils.h"

#include "fused_mamba_entry.h"

namespace {

using torch::headeronly::ScalarType;
using vllm::solospec::mamba::Args;

// proj bf16 [b rows_per_req][z | xBC | dt]: the output of the input
// projection. conv_state bf16 with the strides of a block, a token and a
// channel, and slen tokens. conv_w bf16 [channels][width], conv_b bf16
// [channels]. ssm fp32 [blocks][heads][channels of a head][state size]. rows
// int32 [b][rows_per_req]: the state blocks of each request. na int32 [b]: its
// accepted tokens. y bf16 [b rows_per_req][heads x channels of a head] receives
// the output of the gated norm. The layer shape comes from ssm and conv_w.
// ssm_rows, when not null, int32 [b][rows_per_req] with any strides: the SSM
// state blocks in place of rows (same column, na - 1); then rows needs only its
// column 0, the conv state block.
void fused_mamba_mixer(
    torch::stable::Tensor const& proj, torch::stable::Tensor const& conv_state,
    int64_t s_wblk, int64_t s_wtok, int64_t s_wdim, int64_t slen,
    torch::stable::Tensor const& conv_w, torch::stable::Tensor const& conv_b,
    torch::stable::Tensor const& A, torch::stable::Tensor const& D,
    torch::stable::Tensor const& dt_bias, torch::stable::Tensor const& ssm,
    torch::stable::Tensor const& rows, torch::stable::Tensor const& na,
    torch::stable::Tensor const& norm_w, double eps, torch::stable::Tensor& y,
    int64_t b, int64_t rows_per_req, int64_t threads,
    torch::stable::Tensor const* ssm_rows) {
  STD_TORCH_CHECK(ssm.scalar_type() == ScalarType::Float && ssm.dim() == 4 &&
                      ssm.stride(3) == 1 && ssm.stride(0) % 4 == 0 &&
                      ssm.stride(1) % 4 == 0 && ssm.stride(2) % 4 == 0 &&
                      ((uintptr_t)ssm.data_ptr() & 15) == 0,
                  "SoloSpec fused Mamba: SSM state layout");
  STD_TORCH_CHECK(conv_w.scalar_type() == ScalarType::BFloat16 &&
                      conv_w.dim() == 2 && conv_w.is_contiguous() &&
                      ((uintptr_t)conv_w.data_ptr() & 7) == 0,
                  "SoloSpec fused Mamba: conv weights");
  const int64_t NH = ssm.size(1), P = ssm.size(2), NS = ssm.size(3);
  const int64_t CONV = conv_w.size(0), KW = conv_w.size(1);
  const int64_t INTER = NH * P;
  STD_TORCH_CHECK(NS > 0 && CONV > INTER,
                  "SoloSpec fused Mamba: conv channels");
  const int64_t NG = (CONV - INTER) / (2 * NS);
  const int64_t DTC = INTER + CONV;  // proj column of dt (after z | xBC)
  const int64_t R = b * rows_per_req;
  STD_TORCH_CHECK(CONV == INTER + 2 * NG * NS,
                  "SoloSpec fused Mamba: conv channels");
  STD_TORCH_CHECK(proj.scalar_type() == ScalarType::BFloat16 &&
                      proj.dim() == 2 && proj.stride(1) == 1 &&
                      proj.size(0) == R && proj.size(1) == DTC + NH,
                  "SoloSpec fused Mamba: proj");
  STD_TORCH_CHECK(conv_state.scalar_type() == ScalarType::BFloat16,
                  "SoloSpec fused Mamba: conv state dtype");
  STD_TORCH_CHECK(conv_b.scalar_type() == ScalarType::BFloat16 &&
                      conv_b.is_contiguous() && conv_b.numel() == CONV,
                  "SoloSpec fused Mamba: conv bias");
  STD_TORCH_CHECK(A.scalar_type() == ScalarType::Float && A.is_contiguous() &&
                      A.numel() == NH,
                  "SoloSpec fused Mamba: A");
  STD_TORCH_CHECK(D.is_contiguous() && dt_bias.is_contiguous() &&
                      D.numel() == NH && dt_bias.numel() == NH &&
                      (D.scalar_type() == ScalarType::BFloat16 ||
                       D.scalar_type() == ScalarType::Float) &&
                      (dt_bias.scalar_type() == ScalarType::BFloat16 ||
                       dt_bias.scalar_type() == ScalarType::Float),
                  "SoloSpec fused Mamba: D / dt_bias");
  STD_TORCH_CHECK(rows.scalar_type() == ScalarType::Int && rows.dim() == 2 &&
                      rows.stride(1) == 1 && rows.size(0) >= b &&
                      (ssm_rows != nullptr ? rows.size(1) >= 1
                                           : rows.size(1) == rows_per_req),
                  "SoloSpec fused Mamba: rows");
  const torch::stable::Tensor& srows = ssm_rows != nullptr ? *ssm_rows : rows;
  STD_TORCH_CHECK(srows.scalar_type() == ScalarType::Int && srows.dim() == 2 &&
                      srows.stride(0) >= 0 && srows.stride(1) >= 0 &&
                      srows.size(0) >= b && srows.size(1) == rows_per_req,
                  "SoloSpec fused Mamba: ssm_state_indices");
  STD_TORCH_CHECK(na.scalar_type() == ScalarType::Int && na.numel() >= b &&
                      na.is_contiguous(),
                  "SoloSpec fused Mamba: na");
  STD_TORCH_CHECK(norm_w.scalar_type() == ScalarType::BFloat16 &&
                      norm_w.is_contiguous() && norm_w.numel() == INTER,
                  "SoloSpec fused Mamba: norm weight");
  STD_TORCH_CHECK(y.scalar_type() == ScalarType::BFloat16 && y.dim() == 2 &&
                      y.stride(1) == 1 && y.size(0) >= R && y.size(1) == INTER,
                  "SoloSpec fused Mamba: y");
  STD_TORCH_CHECK(slen >= KW - 1, "SoloSpec fused Mamba: slen");
  STD_TORCH_CHECK(threads == 256 || threads == 320,
                  "SoloSpec fused Mamba: threads must be 256 or 320");
  Args a;
  a.proj = reinterpret_cast<const __nv_bfloat16*>(proj.data_ptr());
  a.s_proj = proj.stride(0);
  a.win = reinterpret_cast<const __nv_bfloat16*>(conv_state.data_ptr());
  a.s_wblk = s_wblk;
  a.s_wtok = s_wtok;
  a.s_wdim = s_wdim;
  a.slen = (int)slen;
  a.conv_w = reinterpret_cast<const __nv_bfloat16*>(conv_w.data_ptr());
  a.conv_b = reinterpret_cast<const __nv_bfloat16*>(conv_b.data_ptr());
  a.A = reinterpret_cast<const float*>(A.data_ptr());
  a.D = D.data_ptr();
  a.dt_bias = dt_bias.data_ptr();
  a.d_bf16 = D.scalar_type() == ScalarType::BFloat16;
  a.dtb_bf16 = dt_bias.scalar_type() == ScalarType::BFloat16;
  a.ssm = reinterpret_cast<const float*>(ssm.data_ptr());
  a.s_sblk = ssm.stride(0);
  a.s_shead = ssm.stride(1);
  a.s_sp = ssm.stride(2);
  a.rows = reinterpret_cast<const int*>(rows.data_ptr());
  a.s_rows = rows.stride(0);
  a.srows = reinterpret_cast<const int*>(srows.data_ptr());
  a.s_srows = srows.stride(0);
  a.s_scol = srows.stride(1);
  a.na = reinterpret_cast<const int*>(na.data_ptr());
  a.norm_w = reinterpret_cast<const __nv_bfloat16*>(norm_w.data_ptr());
  a.eps = (float)eps;
  a.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  a.s_y = y.stride(0);
  const torch::stable::accelerator::DeviceGuard device_guard(
      proj.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(proj.get_device_index());
#define VLLM_SOLOSPEC_FUSED_MAMBA_ARM(NH_, P_, NS_, NG_, KW_, ROWS_)           \
  if (NH == NH_ && P == P_ && NS == NS_ && NG == NG_ && KW == KW_ &&           \
      rows_per_req == ROWS_) {                                                 \
    cudaError_t e =                                                            \
        vllm::solospec::mamba::launch<NH_, P_, NS_, NG_, KW_, ROWS_>(          \
            a, (int)b, (int)threads, stream);                                  \
    STD_TORCH_CHECK(e == cudaSuccess, "SoloSpec fused Mamba: launch failed: ", \
                    cudaGetErrorString(e));                                    \
    return;                                                                    \
  }
  VLLM_SOLOSPEC_FUSED_MAMBA_VARIANTS(VLLM_SOLOSPEC_FUSED_MAMBA_ARM)
#undef VLLM_SOLOSPEC_FUSED_MAMBA_ARM
  STD_TORCH_CHECK(false, "SoloSpec fused Mamba: no kernel for ", NH,
                  " heads of ", P, " channels, state size ", NS, ", ", NG,
                  " groups, conv width ", KW, " and blocks of ", rows_per_req,
                  " rows");
}

void solospec_fused_mamba_mixer(
    torch::stable::Tensor const& proj, torch::stable::Tensor const& conv_state,
    int64_t s_wblk, int64_t s_wtok, int64_t s_wdim, int64_t slen,
    torch::stable::Tensor const& conv_w, torch::stable::Tensor const& conv_b,
    torch::stable::Tensor const& A, torch::stable::Tensor const& D,
    torch::stable::Tensor const& dt_bias, torch::stable::Tensor const& ssm,
    torch::stable::Tensor const& rows, torch::stable::Tensor const& na,
    torch::stable::Tensor const& norm_w, double eps, torch::stable::Tensor& y,
    int64_t b, int64_t rows_per_req, int64_t threads,
    std::optional<torch::stable::Tensor> const& ssm_rows) {
  fused_mamba_mixer(proj, conv_state, s_wblk, s_wtok, s_wdim, slen, conv_w,
                    conv_b, A, D, dt_bias, ssm, rows, na, norm_w, eps, y, b,
                    rows_per_req, threads,
                    ssm_rows.has_value() ? &ssm_rows.value() : nullptr);
}

// Clusters of the kernel (the heads of one norm group) that can be resident at
// once for thread blocks of `threads` threads (host query, no device work).
int64_t solospec_fused_mamba_max_active_clusters(
    int64_t num_heads, int64_t head_dim, int64_t state_size, int64_t n_groups,
    int64_t conv_width, int64_t rows_per_req, int64_t threads) {
  STD_TORCH_CHECK(threads == 256 || threads == 320,
                  "SoloSpec fused Mamba: threads must be 256 or 320");
#define VLLM_SOLOSPEC_FUSED_MAMBA_ARM(NH_, P_, NS_, NG_, KW_, ROWS_)       \
  if (num_heads == NH_ && head_dim == P_ && state_size == NS_ &&           \
      n_groups == NG_ && conv_width == KW_ && rows_per_req == ROWS_) {     \
    int clusters = -1;                                                     \
    cudaError_t e =                                                        \
        vllm::solospec::mamba::max_active_clusters<NH_, P_, NS_, NG_, KW_, \
                                                   ROWS_>((int)threads,    \
                                                          &clusters);      \
    STD_TORCH_CHECK(                                                       \
        e == cudaSuccess,                                                  \
        "SoloSpec fused Mamba: cudaOccupancyMaxActiveClusters failed: ",   \
        cudaGetErrorString(e));                                            \
    return clusters;                                                       \
  }
  VLLM_SOLOSPEC_FUSED_MAMBA_VARIANTS(VLLM_SOLOSPEC_FUSED_MAMBA_ARM)
#undef VLLM_SOLOSPEC_FUSED_MAMBA_ARM
  STD_TORCH_CHECK(false, "SoloSpec fused Mamba: no kernel for ", num_heads,
                  " heads of ", head_dim, " channels, state size ", state_size,
                  ", ", n_groups, " groups, conv width ", conv_width,
                  " and blocks of ", rows_per_req, " rows");
  return -1;
}

}  // namespace

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("solospec_fused_mamba_mixer", TORCH_BOX(&solospec_fused_mamba_mixer));
}

// This op has no tensor argument, so it has no device to dispatch on.
STABLE_TORCH_LIBRARY_IMPL(_C, CompositeExplicitAutograd, m) {
  m.impl("solospec_fused_mamba_max_active_clusters",
         TORCH_BOX(&solospec_fused_mamba_max_active_clusters));
}
