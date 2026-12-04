// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// PCLB per-layer routing op for data-parallel EP, where every rank routes its
// own tokens. pclb_route_dp exchanges the layer's expert histogram with the
// peers over the symmetric boards, splits each replica's global move quota
// exactly across the ranks and rewrites the expert ids to physical slots.

#include <torch/csrc/stable/library.h>

#include <algorithm>

#include "dispatch_utils.h"
#include "router_dp.cuh"
#include "torch_utils.h"

namespace vllm::pclb {
namespace {

using host::ScalarType;

// Water-fill sweeps of the data-parallel quota step. Each sweep moves every
// replica's quota halfway towards balancing its home and replica ranks; the
// sweeps stop early once no quota moves by half a block (block_m / 2) or more.
constexpr int32_t kWaterFillIters = 4;

// Divisor parameter of fast_divmod_u32 for division by d.
inline FastDivU32 make_fast_div(uint32_t d) {
  FastDivU32 fd{d > 0u ? d : 1u, 0u, 0u, 0xFFFFFFFFu};
  if (fd.d == 1u) {
    fd.shift = 0u;
    fd.mask = 0u;
    return fd;
  }
  if ((fd.d & (fd.d - 1u)) == 0u) {
    uint32_t s = 0u;
    while ((1u << s) < fd.d) ++s;
    fd.shift = s;
    fd.mask = fd.d - 1u;
    return fd;
  }
  uint32_t k = 0u;
  while ((1ULL << k) < fd.d) ++k;
  const uint32_t sh = k - 1u;
  const uint64_t m31 = ((1ULL << (31u + sh)) + fd.d - 1ULL) / fd.d;
  fd.mul = static_cast<uint32_t>(m31);
  fd.shift = sh;
  fd.mask = 0xFFFFFFFFu;
  return fd;
}

void pclb_route_dp(torch::stable::Tensor& topk_ids,
                   const torch::stable::Tensor& board_ptrs,
                   torch::stable::Tensor& split_row,
                   torch::stable::Tensor& cnt_row,
                   torch::stable::Tensor& workspace, int64_t rank,
                   int64_t layer, int64_t num_layers, int64_t board_epoch,
                   int64_t dir_epoch, int64_t block_m, int64_t min_quota,
                   int64_t timeout_us) {
  const int32_t device = host::check_topk_ids(topk_ids, "pclb_route_dp");
  const int64_t ep_size = board_ptrs.numel();
  const int64_t num_phys = split_row.numel();
  int64_t slots_per_rank = 0;
  int64_t num_experts = -1;
  for (const int64_t cand_k : {int64_t{2}, int64_t{1}}) {
    const int64_t cand_e = num_phys - cand_k * ep_size;
    if (host::is_supported_topology(ep_size, cand_e)) {
      slots_per_rank = cand_k;
      num_experts = cand_e;
      break;
    }
  }
  STD_TORCH_CHECK(slots_per_rank > 0, "pclb_route_dp: PCLB is not built for ",
                  ep_size, " EP ranks with ", num_phys, " physical slots");
  STD_TORCH_CHECK(
      0 <= rank && rank < ep_size && 0 <= layer && layer < num_layers,
      "pclb_route_dp: rank ", rank, " or layer ", layer, " out of range");
  host::check_buffer(board_ptrs, "board_ptrs", ScalarType::Long, ep_size,
                     device);
  host::check_buffer(split_row, "split_row", ScalarType::Int, num_phys, device);
  host::check_buffer(cnt_row, "cnt_row", ScalarType::Int, num_phys, device);
  host::check_buffer(workspace, "workspace", ScalarType::Int,
                     host::router_workspace_numel(num_experts, ep_size),
                     device);

  const torch::stable::accelerator::DeviceGuard device_guard(device);
  const cudaStream_t stream = get_current_cuda_stream(device);
  host::check_not_capturing(stream, "pclb_route_dp");
  const int64_t num_tokens = topk_ids.size(0);
  const int64_t top_k = topk_ids.size(1);
  const int64_t n_ids = num_tokens * top_k;
  // About 1024 ids per CTA in chunks of a multiple of 4 ids. An empty batch
  // still runs one CTA: the peers wait for this rank's histogram stamp.
  const uint32_t grid = n_ids > 0
                            ? static_cast<uint32_t>(std::clamp<int64_t>(
                                  (n_ids + 1023) / 1024, 1, kDpRouteMaxGrid))
                            : 1u;
  const int64_t chunk_elems =
      n_ids > 0 ? (((n_ids + 3) / 4 + grid - 1) / grid) * 4 : 0;

  void* const ids = topk_ids.data_ptr();
  auto* const ws = static_cast<int32_t*>(workspace.data_ptr());
  DpQuotaParams params{};
  params.ids = ids;
  params.boards = static_cast<const int64_t*>(board_ptrs.data_ptr());
  params.split = static_cast<int32_t*>(split_row.data_ptr());
  params.split_exact = ws;
  params.blk_hist = ws + 2 * num_experts + 4;
  params.blk_quota = ws + 34 * num_experts + 4;
  params.hist_scratch = ws + num_experts;
  params.bar_dev = ws + 2 * num_experts;
  params.cnt_out = static_cast<int32_t*>(cnt_row.data_ptr());
  params.n_ids = n_ids;
  params.chunk_elems = chunk_elems;
  params.me = static_cast<int32_t>(rank);
  params.layer = static_cast<int32_t>(layer);
  params.num_layers = static_cast<int32_t>(num_layers);
  params.board_epoch = static_cast<int32_t>(board_epoch & 0x7FFFFFFF);
  params.dir_epoch = static_cast<int32_t>(dir_epoch & 0x7FFFFFFF);
  params.block_m = static_cast<int32_t>(block_m > 0 ? block_m : 1);
  params.min_quota = static_cast<int32_t>(min_quota > 0 ? min_quota : 1);
  params.iters = kWaterFillIters;
  params.dp_spin_us = static_cast<int32_t>(timeout_us > 0 ? timeout_us : 0);
  host::dispatch_topology_k(
      ep_size, num_experts, slots_per_rank, "pclb_route_dp",
      [&]<int kR, int kE, int kK>() {
        constexpr int kEH = kE / kR;
        static_assert(kE <= kMaxExactE && kR * kK <= kMaxExactNRep);
        static const FastDivU32 home_div =
            make_fast_div(static_cast<uint32_t>(kEH));
        const ExactRouteParams route_params{
            .ids = ids,
            .split_exact = ws,
            .blk_quota = params.blk_quota,
            .n_ids = n_ids,
            .chunk_elems = chunk_elems,
            .num_logical = static_cast<uint32_t>(kE),
            .num_local = static_cast<uint32_t>(kEH + kK),
            .n_rep = static_cast<uint32_t>(kR * kK),
            .home_div = home_div,
        };
        VLLM_STABLE_DISPATCH_IDX_TYPES(
            topk_ids.scalar_type(), "pclb_route_dp", [&] {
              // The quota kernel runs without programmatic dependent launch:
              // it never waits on the kernel before it, which writes topk_ids.
              // The exact route waits for it before reading the quotas.
              host::launch(
                  pclb_assign_dp_quotas_kernel<kR, kE, kK, idx_t, true>,
                  dim3(grid), dim3(kBlock), stream,
                  /*pdl=*/false, params);
              if (n_ids > 0) {
                host::launch(pclb_route_exact_kernel<idx_t, true>, dim3(grid),
                             dim3(kBlock), stream,
                             /*pdl=*/true, route_params);
              }
            });
      });
}

}  // namespace
}  // namespace vllm::pclb

STABLE_TORCH_LIBRARY_FRAGMENT(_moe_C, pclb_router_dp_ops) {
  pclb_router_dp_ops.def(
      "pclb_route_dp(Tensor! topk_ids, Tensor board_ptrs, Tensor! split_row, "
      "Tensor! cnt_row, Tensor! workspace, int rank, int layer, int "
      "num_layers, int board_epoch, int dir_epoch, int block_m, int min_quota, "
      "int timeout_us) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_moe_C, CUDA, pclb_router_dp_ops) {
  pclb_router_dp_ops.impl("pclb_route_dp",
                          TORCH_BOX(&vllm::pclb::pclb_route_dp));
}
