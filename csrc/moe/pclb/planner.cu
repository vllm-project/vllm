// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// PCLB end-of-step ops: pclb_plan_and_pull updates forecasts, re-places

#include <torch/csrc/stable/library.h>

#include <algorithm>
#include <optional>

#include "planner.cuh"
#include "torch_utils.h"

namespace vllm::pclb {
namespace {

using host::ScalarType;

// Water-fill iterations of the planner's fractional model.
constexpr int32_t kWaterFillIters = 16;
// Swaps per balanced layer and step.
constexpr int32_t kMaxSwapsPerLayer = 4;
// Swaps per layer that copy experts of the same owner rank.
constexpr int32_t kMaxSwapsPerOwner = 2;
// CTAs of the pull kernel.
constexpr uint32_t kPullBlocks = 128;

// Bits of the planner's mtile_mode word.
constexpr int32_t kModeTileLoads = 1 << 0;    // loads in block_m tiles
constexpr int32_t kModeWholeExpert = 1 << 2;  // also model whole-expert moves

bool pclb_supported(int64_t ep_size, int64_t num_experts) {
  return host::is_supported_topology(ep_size, num_experts);
}

struct PlanShape {
  int32_t device;
  int64_t num_layers;
  int64_t ep_size;
  int64_t slots_per_rank;
  int64_t num_experts;
  int64_t num_tensors;
};

// Checks the tensors both planner ops take and returns their shape.
PlanShape check_plan_inputs(const char* op, const torch::stable::Tensor& cnt,
                            const torch::stable::Tensor& ema,
                            const torch::stable::Tensor& own_cur,
                            const torch::stable::Tensor& cur_all,
                            const torch::stable::Tensor& plan,
                            const torch::stable::Tensor& stats,
                            const torch::stable::Tensor& scratch,
                            const std::optional<torch::stable::Tensor>& own_dir,
                            const torch::stable::Tensor& mirror_ptrs,
                            const torch::stable::Tensor& dst_ptrs,
                            const torch::stable::Tensor& slot_nbytes,
                            int64_t rank, int64_t active_layers) {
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
  const int64_t ep_size = cur_all.size(1) / slots_per_rank;
  PlanShape shape{
      .device = cur_all.get_device_index(),
      .num_layers = cur_all.size(0),
      .ep_size = ep_size,
      .slots_per_rank = slots_per_rank,
      .num_experts = cnt.size(1) - cur_all.size(1),
      .num_tensors = mirror_ptrs.size(2),
  };
  const int32_t device = shape.device;
  const int64_t num_layers = shape.num_layers;
  const int64_t num_phys = cnt.size(1);
  STD_TORCH_CHECK(cur_all.size(1) % slots_per_rank == 0 &&
                      host::is_supported_topology(ep_size, shape.num_experts),
                  op, ": PCLB is not built for ", ep_size, " EP ranks with ",
                  shape.num_experts, " routed experts");
  host::check_tensor(cnt, "cnt", ScalarType::Int, {num_layers, num_phys},
                     device);
  host::check_tensor(ema, "ema", ScalarType::Float,
                     {num_layers, shape.num_experts}, device);
  host::check_tensor(own_cur, "own_cur", ScalarType::Int,
                     {num_layers, slots_per_rank}, device);
  host::check_tensor(cur_all, "cur_all", ScalarType::Int,
                     {num_layers, slots_per_rank * ep_size}, device);
  host::check_tensor(plan, "plan", ScalarType::Int, {num_layers, 8}, device);
  host::check_tensor(stats, "stats", ScalarType::Int, {8}, device);
  host::check_tensor(scratch, "scratch", ScalarType::Int, {num_layers}, device);
  if (own_dir.has_value()) {
    host::check_tensor(*own_dir, "own_dir", ScalarType::Long,
                       {2, num_layers, slots_per_rank}, device);
  }
  host::check_tensor(mirror_ptrs, "mirror_ptrs", ScalarType::Long,
                     {num_layers, ep_size, shape.num_tensors}, device);
  host::check_tensor(dst_ptrs, "dst_ptrs", ScalarType::Long,
                     {num_layers, slots_per_rank, shape.num_tensors}, device);
  host::check_tensor(slot_nbytes, "slot_nbytes", ScalarType::Long,
                     {shape.num_tensors}, device);
  STD_TORCH_CHECK(1 <= active_layers && active_layers <= num_layers &&
                      slots_per_rank * active_layers <= kPullMaxTasks,
                  op, ": active_layers must be in [1, ",
                  std::min<int64_t>(num_layers, kPullMaxTasks / slots_per_rank),
                  "], got ", active_layers);
  STD_TORCH_CHECK(0 <= rank && rank < ep_size, op, ": rank ", rank,
                  " out of range for ", ep_size, " EP ranks");
  return shape;
}

// One planner CTA per balanced layer, then the pull of the planned copies.
void launch_plan_and_pull(const char* op, const PlanShape& shape,
                          const PlanParams& plan_params,
                          const torch::stable::Tensor& mirror_ptrs,
                          const torch::stable::Tensor& dst_ptrs,
                          const torch::stable::Tensor& slot_nbytes,
                          int64_t active_layers, cudaStream_t stream) {
  const PullParams pull_params{
      .plan = plan_params.plan,
      .mirror_ptrs = static_cast<const int64_t*>(mirror_ptrs.data_ptr()),
      .dst_ptrs = static_cast<const int64_t*>(dst_ptrs.data_ptr()),
      .slot_nbytes = static_cast<const int64_t*>(slot_nbytes.data_ptr()),
      .active_layers = static_cast<int32_t>(active_layers),
      .num_tensors = static_cast<int32_t>(shape.num_tensors),
  };
  host::dispatch_topology_k(
      shape.ep_size, shape.num_experts, shape.slots_per_rank, op,
      [&]<int kR, int kE, int kK>() {
        host::launch(pclb_plan_replicas_kernel<kR, kE, kK>,
                     dim3(static_cast<uint32_t>(active_layers)), dim3(kBlock),
                     stream, /*pdl=*/false, plan_params);
        host::launch(pclb_pull_replica_weights_kernel<kR, kK>,
                     dim3(kPullBlocks), dim3(kBlock), stream, /*pdl=*/false,
                     pull_params);
      });
}

void pclb_plan_and_pull(torch::stable::Tensor& cnt, torch::stable::Tensor& ema,
                        torch::stable::Tensor& own_cur,
                        torch::stable::Tensor& cur_all,
                        torch::stable::Tensor& plan,
                        torch::stable::Tensor& stats,
                        torch::stable::Tensor& scratch,
                        const std::optional<torch::stable::Tensor>& own_dir,
                        const torch::stable::Tensor& mirror_ptrs,
                        const torch::stable::Tensor& dst_ptrs,
                        const torch::stable::Tensor& slot_nbytes, int64_t rank,
                        int64_t active_layers, int64_t next_dir_epoch,
                        int64_t block_m, bool mtile, bool whole_expert,
                        int64_t min_quota, int64_t swap_cost,
                        int64_t swap_cost_floor, double ema_decay) {
  const char* const op = "pclb_plan_and_pull";
  const PlanShape shape = check_plan_inputs(
      op, cnt, ema, own_cur, cur_all, plan, stats, scratch, own_dir,
      mirror_ptrs, dst_ptrs, slot_nbytes, rank, active_layers);

  const torch::stable::accelerator::DeviceGuard device_guard(shape.device);
  const cudaStream_t stream = get_current_cuda_stream(shape.device);
  host::check_not_capturing(stream, op);

  const PlanParams plan_params{
      .cnt = static_cast<int32_t*>(cnt.data_ptr()),
      .ema = static_cast<float*>(ema.data_ptr()),
      .own_cur = static_cast<int32_t*>(own_cur.data_ptr()),
      .cur_all = static_cast<int32_t*>(cur_all.data_ptr()),
      .plan = static_cast<int32_t*>(plan.data_ptr()),
      .scratch = static_cast<int32_t*>(scratch.data_ptr()),
      .stats = static_cast<int32_t*>(stats.data_ptr()),
      .own_dir = own_dir.has_value()
                     ? static_cast<int64_t*>(own_dir->data_ptr())
                     : nullptr,
      .me = static_cast<int32_t>(rank),
      .num_layers = static_cast<int32_t>(shape.num_layers),
      .next_dir_epoch = static_cast<int32_t>(next_dir_epoch & 0x7FFFFFFF),
      .mtile_mode =
          (mtile ? kModeTileLoads : 0) | (whole_expert ? kModeWholeExpert : 0),
      .block_m = static_cast<int32_t>(block_m),
      .min_quota = static_cast<int32_t>(min_quota),
      .iters = kWaterFillIters,
      .max_swaps = kMaxSwapsPerLayer,
      .max_fanout = kMaxSwapsPerOwner,
      .swap_cost = static_cast<int32_t>(swap_cost > 0 ? swap_cost : 0),
      .swap_cost_floor =
          static_cast<int32_t>(swap_cost_floor > 0 ? swap_cost_floor : 0),
      .ema_decay = static_cast<float>(ema_decay),
  };
  launch_plan_and_pull(op, shape, plan_params, mirror_ptrs, dst_ptrs,
                       slot_nbytes, active_layers, stream);
}

}  // namespace
}  // namespace vllm::pclb

STABLE_TORCH_LIBRARY_FRAGMENT(_moe_C, pclb_planner_ops) {
  pclb_planner_ops.def(
      "pclb_plan_and_pull(Tensor! cnt, Tensor! ema, Tensor! own_cur, Tensor! "
      "cur_all, Tensor! plan, Tensor! stats, Tensor! scratch, Tensor(a!)? "
      "own_dir, Tensor mirror_ptrs, Tensor dst_ptrs, Tensor slot_nbytes, int "
      "rank, int active_layers, int next_dir_epoch, int block_m, bool mtile, "
      "bool whole_expert, int min_quota, int swap_cost, int swap_cost_floor, "
      "float ema_decay) -> ()");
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
