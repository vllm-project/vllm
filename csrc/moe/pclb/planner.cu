// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// PCLB end-of-step op: updates forecasts, re-places replicas, and pulls
// weights over NVLink.

#include <torch/csrc/stable/library.h>

#include <algorithm>

#include "planner.cuh"
#include "torch_utils.h"

namespace vllm::pclb {
namespace {

using host::ScalarType;

// CTAs launched for the NVLink replica pull kernel.
constexpr uint32_t kPullBlocks = 128;

bool pclb_supported(int64_t ep_size, int64_t num_experts) {
  return host::is_supported_topology(ep_size, num_experts);
}

void pclb_plan_and_pull(
    torch::stable::Tensor& cnt, torch::stable::Tensor& ema,
    torch::stable::Tensor& own_cur, torch::stable::Tensor& cur_all,
    torch::stable::Tensor& plan, torch::stable::Tensor& stats,
    torch::stable::Tensor& own_dir, const torch::stable::Tensor& mirror_ptrs,
    const torch::stable::Tensor& dst_ptrs,
    const torch::stable::Tensor& slot_nbytes, int64_t rank,
    int64_t active_layers, int64_t next_dir_epoch, int64_t block_m, bool mtile,
    bool whole_expert, int64_t min_quota, int64_t swap_cost,
    int64_t swap_cost_floor, double ema_decay) {
  const char* const op = "pclb_plan_and_pull";
  STD_TORCH_CHECK(cur_all.is_cuda() && cur_all.dim() == 2 &&
                      own_cur.dim() == 2 && cnt.dim() == 2 &&
                      mirror_ptrs.dim() == 3,
                  op,
                  ": cur_all, own_cur and cnt must be 2-D CUDA tensors and "
                  "mirror_ptrs 3-D");
  const int64_t slots_per_rank = own_cur.size(1);
  STD_TORCH_CHECK(host::is_supported_slots_per_rank(slots_per_rank), op,
                  ": PCLB is not built for ", slots_per_rank,
                  " replica slots per EP rank (supported: 1 or 2)");
  const int32_t device = cur_all.get_device_index();
  const int64_t num_layers = cur_all.size(0);
  const int64_t ep_size = cur_all.size(1) / slots_per_rank;
  const int64_t num_phys = cnt.size(1);
  const int64_t num_experts = num_phys - cur_all.size(1);
  const int64_t num_tensors = mirror_ptrs.size(2);
  STD_TORCH_CHECK(cur_all.size(1) % slots_per_rank == 0 &&
                      host::is_supported_topology(ep_size, num_experts),
                  op, ": PCLB is not built for ", ep_size, " EP ranks with ",
                  num_experts, " routed experts");
  host::check_tensor(cnt, "cnt", ScalarType::Int, {num_layers, num_phys},
                     device);
  host::check_tensor(ema, "ema", ScalarType::Float, {num_layers, num_experts},
                     device);
  host::check_tensor(own_cur, "own_cur", ScalarType::Int,
                     {num_layers, slots_per_rank}, device);
  host::check_tensor(cur_all, "cur_all", ScalarType::Int,
                     {num_layers, slots_per_rank * ep_size}, device);
  host::check_tensor(plan, "plan", ScalarType::Int, {num_layers, 8}, device);
  host::check_tensor(stats, "stats", ScalarType::Int, {8}, device);
  host::check_tensor(own_dir, "own_dir", ScalarType::Long,
                     {2, num_layers, slots_per_rank}, device);
  host::check_tensor(mirror_ptrs, "mirror_ptrs", ScalarType::Long,
                     {num_layers, ep_size, num_tensors}, device);
  host::check_tensor(dst_ptrs, "dst_ptrs", ScalarType::Long,
                     {num_layers, slots_per_rank, num_tensors}, device);
  host::check_tensor(slot_nbytes, "slot_nbytes", ScalarType::Long,
                     {num_tensors}, device);
  STD_TORCH_CHECK(1 <= active_layers && active_layers <= num_layers &&
                      slots_per_rank * active_layers <= kPullMaxTasks,
                  op, ": active_layers must be in [1, ",
                  std::min<int64_t>(num_layers, kPullMaxTasks / slots_per_rank),
                  "], got ", active_layers);
  STD_TORCH_CHECK(0 <= rank && rank < ep_size, op, ": rank ", rank,
                  " out of range for ", ep_size, " EP ranks");

  const torch::stable::accelerator::DeviceGuard device_guard(device);
  const cudaStream_t stream = get_current_cuda_stream(device);
  host::check_not_capturing(stream, op);

  const PlanParams plan_params{
      .cnt = static_cast<int32_t*>(cnt.data_ptr()),
      .ema = static_cast<float*>(ema.data_ptr()),
      .own_cur = static_cast<int32_t*>(own_cur.data_ptr()),
      .cur_all = static_cast<int32_t*>(cur_all.data_ptr()),
      .plan = static_cast<int32_t*>(plan.data_ptr()),
      .stats = static_cast<int32_t*>(stats.data_ptr()),
      .own_dir = static_cast<int64_t*>(own_dir.data_ptr()),
      .me = static_cast<int32_t>(rank),
      .num_layers = static_cast<int32_t>(num_layers),
      .next_dir_epoch = static_cast<int32_t>(next_dir_epoch & 0x7FFFFFFF),
      .block_m = static_cast<int32_t>(block_m),
      .min_quota = static_cast<int32_t>(min_quota),
      .swap_cost = static_cast<int32_t>(swap_cost > 0 ? swap_cost : 0),
      .swap_cost_floor =
          static_cast<int32_t>(swap_cost_floor > 0 ? swap_cost_floor : 0),
      .ema_decay = static_cast<float>(ema_decay),
      .mtile = mtile,
      .whole_expert = whole_expert,
  };
  const PullParams pull_params{
      .plan = plan_params.plan,
      .mirror_ptrs = static_cast<const int64_t*>(mirror_ptrs.data_ptr()),
      .dst_ptrs = static_cast<const int64_t*>(dst_ptrs.data_ptr()),
      .slot_nbytes = static_cast<const int64_t*>(slot_nbytes.data_ptr()),
      .active_layers = static_cast<int32_t>(active_layers),
      .num_tensors = static_cast<int32_t>(num_tensors),
  };
  host::dispatch_topology_k(
      ep_size, num_experts, slots_per_rank, op, [&]<int kR, int kE, int kK>() {
        host::launch(pclb_plan_replicas_kernel<kR, kE, kK>,
                     dim3(static_cast<uint32_t>(active_layers)), dim3(kBlock),
                     stream, /*pdl=*/false, plan_params);
        host::launch(pclb_pull_replica_weights_kernel<kR, kK>,
                     dim3(kPullBlocks), dim3(kBlock), stream, /*pdl=*/false,
                     pull_params);
      });
}

}  // namespace
}  // namespace vllm::pclb

STABLE_TORCH_LIBRARY_FRAGMENT(_moe_C, pclb_planner_ops) {
  pclb_planner_ops.def(
      "pclb_plan_and_pull(Tensor! cnt, Tensor! ema, Tensor! own_cur, Tensor! "
      "cur_all, Tensor! plan, Tensor! stats, Tensor(a!) own_dir, Tensor "
      "mirror_ptrs, Tensor dst_ptrs, Tensor slot_nbytes, int rank, int "
      "active_layers, int next_dir_epoch, int block_m, bool mtile, bool "
      "whole_expert, int min_quota, int swap_cost, int swap_cost_floor, float "
      "ema_decay) -> ()");
  pclb_planner_ops.def("pclb_supported(int ep_size, int num_experts) -> bool");
}

STABLE_TORCH_LIBRARY_IMPL(_moe_C, CUDA, pclb_planner_ops) {
  pclb_planner_ops.impl("pclb_plan_and_pull",
                        TORCH_BOX(&vllm::pclb::pclb_plan_and_pull));
}

STABLE_TORCH_LIBRARY_IMPL(_moe_C, CompositeExplicitAutograd, pclb_planner_ops) {
  pclb_planner_ops.impl("pclb_supported",
                        TORCH_BOX(&vllm::pclb::pclb_supported));
}
