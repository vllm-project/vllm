// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// PCLB per-layer routing ops for tensor-parallel EP, where every rank sees the
// same tokens. pclb_route_tp counts the layer's expert histogram, solves the
// replica split from it alone and rewrites the expert ids to physical slots,
// so all ranks route identically. pclb_route_home maps every id to the home
// slot of its expert.

#include <torch/csrc/stable/library.h>

#include <algorithm>
#include <atomic>

#include "dispatch_utils.h"
#include "router_tp.cuh"
#include "torch_utils.h"

namespace vllm::pclb {
namespace {

using host::ScalarType;

// Smallest number of tokens the TP router moves to a replica.
constexpr int32_t kTpMinMoveTokens = 16;
// Water-fill iterations of the TP router.
constexpr int32_t kWaterFillIters = 6;
// The only topology the TP router is built for.
constexpr int kTpEpSize = 8;
constexpr int kTpNumExperts = 256;

// The home route runs at most this many CTAs.
constexpr int64_t kHomeRouteMaxGrid = 192;

// Generation tag of the TP router's in-kernel barrier. The CTAs of a launch
// wait for the last one to publish (generation << 2) | flags in the shared
// workspace, so consecutive launches need different tags; [1, 2^29 - 1] keeps
// the published word positive.
int32_t next_sync_gen() {
  static std::atomic<uint32_t> counter{0u};
  const uint32_t raw = counter.fetch_add(1u, std::memory_order_relaxed);
  return static_cast<int32_t>(raw % 0x1FFFFFFFu + 1u);
}

void pclb_route_home(torch::stable::Tensor& topk_ids,
                     const torch::stable::Tensor& home_map) {
  const int32_t device = host::check_topk_ids(topk_ids, "pclb_route_home");
  const int64_t num_experts = home_map.numel();
  host::check_buffer(home_map, "home_map", ScalarType::Int, num_experts,
                     device);
  STD_TORCH_CHECK(num_experts == 256 || num_experts == 384,
                  "pclb_route_home: PCLB is not built for ", num_experts,
                  " routed experts");
  const int64_t n_ids = topk_ids.numel();
  if (n_ids == 0) {
    return;
  }

  const torch::stable::accelerator::DeviceGuard device_guard(device);
  const cudaStream_t stream = get_current_cuda_stream(device);
  void* const ids = topk_ids.data_ptr();
  const auto* const map = static_cast<const int32_t*>(home_map.data_ptr());
  VLLM_STABLE_DISPATCH_IDX_TYPES(
      topk_ids.scalar_type(), "pclb_route_home", [&] {
        // One 16-byte vector per thread.
        const int64_t vecs =
            sizeof(idx_t) == 8 ? (n_ids + 1) >> 1 : (n_ids + 3) >> 2;
        const dim3 grid(static_cast<uint32_t>(std::clamp<int64_t>(
            (vecs + kBlock - 1) / kBlock, 1, kHomeRouteMaxGrid)));
        if (num_experts == 256) {
          host::launch(pclb_route_home_kernel<256, idx_t>, grid, dim3(kBlock),
                       stream, /*pdl=*/false, ids, map, n_ids);
        } else {
          host::launch(pclb_route_home_kernel<384, idx_t>, grid, dim3(kBlock),
                       stream, /*pdl=*/false, ids, map, n_ids);
        }
      });
}

void pclb_route_tp_decode(torch::stable::Tensor& topk_ids,
                          const torch::stable::Tensor& cur_all_row,
                          torch::stable::Tensor& cnt_row,
                          int64_t active_weight) {
  const char* const op = "pclb_route_tp_decode";
  const int32_t device = host::check_topk_ids(topk_ids, op);
  const int64_t num_replica_slots = cur_all_row.numel();
  const int64_t slots_per_rank = num_replica_slots / kTpEpSize;
  const int64_t num_experts = cnt_row.numel() - num_replica_slots;
  STD_TORCH_CHECK(num_replica_slots % kTpEpSize == 0 &&
                      host::is_supported_slots_per_rank(slots_per_rank) &&
                      num_experts == kTpNumExperts,
                  op, ": PCLB is not built for ", num_replica_slots,
                  " replica slots and ", num_experts, " routed experts");
  STD_TORCH_CHECK(0 <= active_weight && active_weight <= INT32_MAX, op,
                  ": active_weight must be in [0, 2^31), got ", active_weight);
  host::check_buffer(cur_all_row, "cur_all_row", ScalarType::Int,
                     num_replica_slots, device);
  host::check_buffer(cnt_row, "cnt_row", ScalarType::Int,
                     num_experts + num_replica_slots, device);
  const int64_t n_ids = topk_ids.numel();
  if (n_ids == 0) {
    return;
  }

  const torch::stable::accelerator::DeviceGuard device_guard(device);
  const cudaStream_t stream = get_current_cuda_stream(device);
  void* const ids = topk_ids.data_ptr();
  const auto* const cur = static_cast<const int32_t*>(cur_all_row.data_ptr());
  auto* const cnt = static_cast<int32_t*>(cnt_row.data_ptr());
  const auto weight = static_cast<int32_t>(active_weight);
  VLLM_STABLE_DISPATCH_IDX_TYPES(
      topk_ids.scalar_type(), "pclb_route_tp_decode", [&] {
        if (slots_per_rank == 2) {
          host::launch(
              pclb_route_tp_decode_kernel<kTpEpSize, kTpNumExperts, 2, idx_t>,
              dim3(1), dim3(kBlock), stream, /*pdl=*/false, ids, cur, cnt,
              n_ids, weight);
        } else {
          host::launch(
              pclb_route_tp_decode_kernel<kTpEpSize, kTpNumExperts, 1, idx_t>,
              dim3(1), dim3(kBlock), stream, /*pdl=*/false, ids, cur, cnt,
              n_ids, weight);
        }
      });
}

void pclb_route_tp(torch::stable::Tensor& topk_ids,
                   const torch::stable::Tensor& cur_all_row,
                   torch::stable::Tensor& cnt_row,
                   torch::stable::Tensor& workspace, int64_t block_m,
                   bool mtile) {
  const int32_t device = host::check_topk_ids(topk_ids, "pclb_route_tp");
  const int64_t num_replica_slots = cur_all_row.numel();
  const int64_t slots_per_rank = num_replica_slots / kTpEpSize;
  const int64_t ep_size = kTpEpSize;
  const int64_t num_experts = cnt_row.numel() - num_replica_slots;
  STD_TORCH_CHECK(num_replica_slots % kTpEpSize == 0 &&
                      host::is_supported_slots_per_rank(slots_per_rank) &&
                      num_experts == kTpNumExperts,
                  "pclb_route_tp: PCLB is not built for ", num_replica_slots,
                  " replica slots and ", num_experts, " routed experts");
  host::check_buffer(cur_all_row, "cur_all_row", ScalarType::Int,
                     num_replica_slots, device);
  host::check_buffer(cnt_row, "cnt_row", ScalarType::Int,
                     num_experts + num_replica_slots, device);
  host::check_buffer(workspace, "workspace", ScalarType::Int,
                     host::router_workspace_numel(num_experts, ep_size),
                     device);

  const torch::stable::accelerator::DeviceGuard device_guard(device);
  const cudaStream_t stream = get_current_cuda_stream(device);
  host::check_not_capturing(stream, "pclb_route_tp");
  const int64_t n_ids = topk_ids.numel();
  if (n_ids == 0) {
    return;
  }

  // About 1024 ids per CTA in chunks of a multiple of 4 ids. The CTA count is
  // capped because all CTAs must be co-resident for the in-kernel barrier.
  const uint32_t grid = static_cast<uint32_t>(
      std::clamp<int64_t>((n_ids + 1023) / 1024, 1, kTpRouteMaxGrid));
  TpRouteParams params{};
  params.chunk_elems = (((n_ids + 3) / 4 + grid - 1) / grid) * 4;
  auto* const ws = static_cast<int32_t*>(workspace.data_ptr());
  params.ids = topk_ids.data_ptr();
  params.local_cur_all = static_cast<const int32_t*>(cur_all_row.data_ptr());
  params.replica_table = ws;
  params.hist_scratch = ws + num_experts;
  params.bar_dev = ws + 2 * num_experts;
  params.cnt_out = static_cast<int32_t*>(cnt_row.data_ptr());
  params.n_ids = n_ids;
  params.block_m = static_cast<int32_t>(block_m > 0 ? block_m : 1);
  params.local_min_quota = kTpMinMoveTokens;
  params.iters = kWaterFillIters;
  params.mtile_mode = mtile ? 1 : 0;
  params.sync_gen = next_sync_gen();
  VLLM_STABLE_DISPATCH_IDX_TYPES(topk_ids.scalar_type(), "pclb_route_tp", [&] {
    if (slots_per_rank == 2) {
      host::launch(pclb_route_tp_kernel<kTpEpSize, kTpNumExperts, 2, idx_t>,
                   dim3(grid), dim3(kBlock), stream, /*pdl=*/false, params);
    } else {
      host::launch(pclb_route_tp_kernel<kTpEpSize, kTpNumExperts, 1, idx_t>,
                   dim3(grid), dim3(kBlock), stream, /*pdl=*/false, params);
    }
  });
}

}  // namespace
}  // namespace vllm::pclb

STABLE_TORCH_LIBRARY_FRAGMENT(_moe_C, pclb_router_tp_ops) {
  pclb_router_tp_ops.def(
      "pclb_route_home(Tensor! topk_ids, Tensor home_map) -> ()");
  pclb_router_tp_ops.def(
      "pclb_route_tp_decode(Tensor! topk_ids, Tensor cur_all_row, Tensor! "
      "cnt_row, int active_weight) -> ()");
  pclb_router_tp_ops.def(
      "pclb_route_tp(Tensor! topk_ids, Tensor cur_all_row, Tensor! cnt_row, "
      "Tensor! workspace, int block_m, bool mtile) -> ()");
}

STABLE_TORCH_LIBRARY_IMPL(_moe_C, CUDA, pclb_router_tp_ops) {
  pclb_router_tp_ops.impl("pclb_route_home",
                          TORCH_BOX(&vllm::pclb::pclb_route_home));
  pclb_router_tp_ops.impl("pclb_route_tp_decode",
                          TORCH_BOX(&vllm::pclb::pclb_route_tp_decode));
  pclb_router_tp_ops.impl("pclb_route_tp",
                          TORCH_BOX(&vllm::pclb::pclb_route_tp));
}
