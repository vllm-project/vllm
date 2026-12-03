// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The op of the SoloSpec fused MoE kernels. The kernels are instantiated one
// unit for each variant (see fused_moe_nvfp4_cg<n>.cu); this unit checks the
// arguments and dispatches, so it includes the declaration header and not the
// kernel header.
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "../core/registration.h"
#include "../torch_utils.h"

#include "fused_moe_nvfp4_entry.h"

namespace {

using torch::headeronly::ScalarType;
using vllm::solospec::moe::MAX_ITEMS;
using vllm::solospec::moe::Params;

// x bf16 [rows * nb][hidden], ids int32 and w fp32 [rows * nb][top-k] (the ids
// of a block's first row are read). The weight tensors are the layer's own, in
// the Marlin NVFP4 layouts. act, pu, pd, pp and ctrl are scratch (ctrl is zero
// at rest). out and out_shared bf16 [rows * nb][hidden] receive the routed sum
// and the shared expert's output. The layer shape comes from x, ids and s13.
void solospec_fused_moe(
    torch::stable::Tensor const& x, torch::stable::Tensor const& ids,
    torch::stable::Tensor const& w, int64_t rows, int64_t nb,
    torch::stable::Tensor const& w13, torch::stable::Tensor const& s13,
    torch::stable::Tensor const& g13, torch::stable::Tensor const& wsu,
    torch::stable::Tensor const& ssu, torch::stable::Tensor const& gsu,
    torch::stable::Tensor const& w2, torch::stable::Tensor const& s2,
    torch::stable::Tensor const& g2, torch::stable::Tensor const& wsd,
    torch::stable::Tensor const& ssd, torch::stable::Tensor const& gsd,
    torch::stable::Tensor& act, torch::stable::Tensor& pu,
    torch::stable::Tensor& pd, torch::stable::Tensor& pp,
    torch::stable::Tensor& ctrl, torch::stable::Tensor& out,
    torch::stable::Tensor& out_shared, int64_t grid, int64_t wu, int64_t wd) {
  const int cg = rows <= 8 ? 1 : 2;
  const int rp = 8 * cg;
  const int spl = cg == 1 ? 1 : 2;
  STD_TORCH_CHECK(rows >= 1 && rows <= 16, "SoloSpec fused MoE: rows ", rows,
                  " outside 1..16");
  STD_TORCH_CHECK(nb >= 1, "SoloSpec fused MoE: nb < 1");
  STD_TORCH_CHECK(x.dim() == 2 && ids.dim() == 2 && w.dim() == 2 &&
                      s13.dim() == 3 && out.dim() == 2 && out_shared.dim() == 2,
                  "SoloSpec fused MoE: dimensions");
  STD_TORCH_CHECK(x.size(0) == rows * nb && ids.size(0) == rows * nb &&
                      w.size(0) == rows * nb && out.size(0) == rows * nb &&
                      out_shared.size(0) == rows * nb,
                  "SoloSpec fused MoE: row counts");
  STD_TORCH_CHECK(out.stride(0) == out_shared.stride(0),
                  "SoloSpec fused MoE: output strides");
  STD_TORCH_CHECK(grid >= 1 && wu >= 1 && wu <= 16 && wd >= 1 && wd <= 18,
                  "SoloSpec fused MoE: grid / warps");

  // The variant of the layer shape, and the sizes of that shape.
  const int64_t hidden = x.size(1), topk = ids.size(1), width = s13.size(2);
  cudaError_t (*launch)(const Params&, int, int, int, cudaStream_t) = nullptr;
  int64_t IPB1 = 0, NCH = 0, NT2 = 0, NPART = 0, KTA = 0;
#define VLLM_SOLOSPEC_FUSED_MOE_ARM(HIDDEN, TOPK, WIDTH, CG)            \
  if (hidden == HIDDEN && topk == TOPK && width == WIDTH && cg == CG) { \
    using SH = vllm::solospec::moe::Shape<HIDDEN, TOPK, WIDTH>;         \
    launch = &vllm::solospec::moe::launch<HIDDEN, TOPK, WIDTH, CG>;     \
    IPB1 = SH::IPB1, NCH = SH::NCH, NT2 = SH::NT2, NPART = SH::NPART;   \
    KTA = SH::KTA;                                                      \
  }
  VLLM_SOLOSPEC_FUSED_MOE_VARIANTS(VLLM_SOLOSPEC_FUSED_MOE_ARM)
#undef VLLM_SOLOSPEC_FUSED_MOE_ARM
  STD_TORCH_CHECK(launch != nullptr,
                  "SoloSpec fused MoE: no kernels for hidden size ", hidden,
                  ", ", topk, " experts of width ", width, " and blocks of ",
                  rows, " rows");
  // The kernels index ids, w and the weights as dense arrays, and load x in
  // words of 4 bytes, the weights in words of 16 and the scales in words of 8.
  STD_TORCH_CHECK(x.scalar_type() == ScalarType::BFloat16 && x.stride(1) == 1 &&
                      x.stride(0) % 2 == 0 &&
                      ((uintptr_t)x.data_ptr() & 3) == 0,
                  "SoloSpec fused MoE: x");
  STD_TORCH_CHECK(ids.scalar_type() == ScalarType::Int && ids.is_contiguous() &&
                      w.scalar_type() == ScalarType::Float &&
                      w.is_contiguous() && w.size(1) == topk,
                  "SoloSpec fused MoE: ids / w");
  STD_TORCH_CHECK(out.scalar_type() == ScalarType::BFloat16 &&
                      out_shared.scalar_type() == ScalarType::BFloat16 &&
                      out.stride(1) == 1 && out_shared.stride(1) == 1 &&
                      out.size(1) == hidden && out_shared.size(1) == hidden,
                  "SoloSpec fused MoE: outputs");
  for (const torch::stable::Tensor* t : {&w13, &wsu, &w2, &wsd}) {
    STD_TORCH_CHECK(t->scalar_type() == ScalarType::Int && t->is_contiguous() &&
                        t->stride(0) % 4 == 0 &&
                        ((uintptr_t)t->data_ptr() & 15) == 0,
                    "SoloSpec fused MoE: weights");
  }
  for (const torch::stable::Tensor* t : {&s13, &ssu, &s2, &ssd}) {
    STD_TORCH_CHECK(t->scalar_type() == ScalarType::Float8_e4m3fn &&
                        t->is_contiguous() && t->stride(0) % 8 == 0 &&
                        ((uintptr_t)t->data_ptr() & 7) == 0,
                    "SoloSpec fused MoE: scales");
  }
  for (const torch::stable::Tensor* t : {&g13, &gsu, &g2, &gsd}) {
    STD_TORCH_CHECK(t->scalar_type() == ScalarType::Float && t->is_contiguous(),
                    "SoloSpec fused MoE: global scales");
  }

  // items overlapping one CTA's chain range must fit MAX_ITEMS
  STD_TORCH_CHECK(
      (nb * IPB1 * NCH + grid - 1) / grid <= 8 * (MAX_ITEMS - 2) &&
          (nb * NT2 * NPART * NCH + grid - 1) / grid <= 8 * (MAX_ITEMS - 2),
      "SoloSpec fused MoE: too many chains per CTA");
  STD_TORCH_CHECK(act.numel() >= nb * KTA * rp * 16 &&
                      act.scalar_type() == ScalarType::BFloat16,
                  "SoloSpec fused MoE: act");
  STD_TORCH_CHECK(pu.numel() >= nb * IPB1 * NCH * 512 * cg &&
                      pu.scalar_type() == ScalarType::Float,
                  "SoloSpec fused MoE: pu");
  STD_TORCH_CHECK(pd.numel() >= nb * NT2 * NPART * NCH * 512 * cg &&
                      pd.scalar_type() == ScalarType::Float,
                  "SoloSpec fused MoE: pd");
  STD_TORCH_CHECK(pp.numel() >= nb * NT2 * NPART * spl * rp * 64 &&
                      pp.scalar_type() == ScalarType::Float,
                  "SoloSpec fused MoE: pp");
  STD_TORCH_CHECK(ctrl.numel() >= nb * (IPB1 + NT2 * NPART + NT2) &&
                      ctrl.scalar_type() == ScalarType::Int,
                  "SoloSpec fused MoE: ctrl");
  Params p;
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  p.ldx = x.stride(0);
  p.ids = reinterpret_cast<const int*>(ids.data_ptr());
  p.w = reinterpret_cast<const float*>(w.data_ptr());
  p.rows = (int)rows;
  p.nb = (int)nb;
  p.ne = (int)w13.size(0);
  STD_TORCH_CHECK(w2.size(0) == w13.size(0) && g13.numel() >= w13.size(0) &&
                      g2.numel() >= w13.size(0),
                  "SoloSpec fused MoE: experts");
  p.w13 = reinterpret_cast<const int4*>(w13.data_ptr());
  p.s13 = reinterpret_cast<const uint8_t*>(s13.data_ptr());
  p.g13 = reinterpret_cast<const float*>(g13.data_ptr());
  p.w13_es = w13.stride(0) / 4;
  p.s13_es = s13.stride(0);
  p.wsu = reinterpret_cast<const int4*>(wsu.data_ptr());
  p.ssu = reinterpret_cast<const uint8_t*>(ssu.data_ptr());
  p.gsu = reinterpret_cast<const float*>(gsu.data_ptr());
  p.w2 = reinterpret_cast<const int4*>(w2.data_ptr());
  p.s2 = reinterpret_cast<const uint8_t*>(s2.data_ptr());
  p.g2 = reinterpret_cast<const float*>(g2.data_ptr());
  p.w2_es = w2.stride(0) / 4;
  p.s2_es = s2.stride(0);
  p.wsd = reinterpret_cast<const int4*>(wsd.data_ptr());
  p.ssd = reinterpret_cast<const uint8_t*>(ssd.data_ptr());
  p.gsd = reinterpret_cast<const float*>(gsd.data_ptr());
  p.act = reinterpret_cast<__nv_bfloat16*>(act.data_ptr());
  p.pu = reinterpret_cast<float*>(pu.data_ptr());
  p.pd = reinterpret_cast<float*>(pd.data_ptr());
  p.pp = reinterpret_cast<float*>(pp.data_ptr());
  int* cb = reinterpret_cast<int*>(ctrl.data_ptr());
  p.cnt_u = cb;
  p.cnt_d = cb + nb * IPB1;
  p.cnt_o = p.cnt_d + nb * NT2 * NPART;
  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  p.out_sh = reinterpret_cast<__nv_bfloat16*>(out_shared.data_ptr());
  p.ldo = out.stride(0);
  const torch::stable::accelerator::DeviceGuard device_guard(
      x.get_device_index());
  cudaStream_t stream = get_current_cuda_stream(x.get_device_index());
  const cudaError_t err = launch(p, (int)grid, (int)wu, (int)wd, stream);
  STD_TORCH_CHECK(err == cudaSuccess, "SoloSpec fused MoE: launch failed: ",
                  cudaGetErrorString(err));
}

}  // namespace

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("solospec_fused_moe", TORCH_BOX(&solospec_fused_moe));
}
