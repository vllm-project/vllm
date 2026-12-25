// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Torch entry points of the Muse Spark fused all-reduces: argument checks and
// the dispatch on the world size (the kernels are in fused_allreduce_rocm.cuh).
// The caller owns the inboxes and the per-row state; every rank must issue the
// same sequence of calls. An inbox is device memory of one rank mapped into
// every peer's address space (torch symmetric memory or a CUDA/HIP IPC
// mapping); the kernels reach it with system-scope, cache-bypassing accesses,
// so it may be fine- or coarse-grained. It must be 16-byte aligned and filled
// with the empty patterns before the first call.

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/Exception.h>

#include <hip/hip_runtime.h>

#include <optional>
#include <vector>

#include "fused_allreduce_rocm.h"
#include "../rocm/ops.h"
#include "../torch_utils.h"

using torch::headeronly::ScalarType;

namespace {

using vllm::muse_far::BoundaryArgs;
using vllm::muse_far::Comm;
using vllm::muse_far::FinalizeArgs;
using vllm::muse_far::L2Prefetch;
using vllm::muse_far::MAX_NR;
using vllm::muse_far::Mode;

// `hidden`: the row width of the op; `fp8_hop`: its inbox region also holds
// the FP8 second-hop records.
Comm make_comm(const std::vector<int64_t>& inboxes,
               torch::stable::Tensor& state,
               const torch::stable::Device& device, int64_t rank,
               int64_t max_rows, int64_t rows, int64_t mode, int64_t hidden,
               bool fp8_hop) {
  const int64_t world = static_cast<int64_t>(inboxes.size());
  STD_TORCH_CHECK(world == 4 || world == 8, "world size must be 4 or 8, got ",
                  world);
  STD_TORCH_CHECK(0 <= rank && rank < world, "rank out of range");
  STD_TORCH_CHECK(Mode::TWO_HOP <= mode && mode <= Mode::TWO_HOP_INT8,
                  "unknown communication mode ", mode);
  STD_TORCH_CHECK(0 < rows && rows <= max_rows,
                  "rows must be in [1, max_rows]");
  // The kernels address an op's region with 32-bit buffer offsets.
  const int64_t region = 3 * (world + 1) * max_rows * hidden * 2 +
                         (fp8_hop ? 3 * max_rows * (hidden + 16) : 0);
  STD_TORCH_CHECK(region < (int64_t{1} << 31), "max_rows too large: the inbox ",
                  "region of ", region, " bytes exceeds 2 GiB");
  for (const int64_t p : inboxes)
    STD_TORCH_CHECK(p != 0 && p % 16 == 0, "inboxes must be 16-byte aligned");
  // One-block-per-row kernels: [max_rows][2]; multi-block: [3][max_rows].
  const int64_t per_row = mode == Mode::MULTI_BLOCK ? 3 : 2;
  STD_TORCH_CHECK(
      state.scalar_type() == ScalarType::Int && state.is_contiguous() &&
          state.numel() == per_row * max_rows,
      "state must be ", per_row * max_rows, " contiguous int32 for this mode");
  STD_TORCH_CHECK(state.device() == device, "state must be on ",
                  device_str(device));
  Comm c{};
  for (int64_t i = 0; i < world; ++i)
    c.inbox[i] = reinterpret_cast<uint8_t*>(inboxes[i]);
  c.state = state.mutable_data_ptr<int32_t>();
  c.rank = static_cast<int32_t>(rank);
  c.max_rows = static_cast<uint32_t>(max_rows);
  c.rows = static_cast<int32_t>(rows);
  c.mode = static_cast<int32_t>(mode);
  return c;
}

void check_vector(const torch::stable::Tensor& t, ScalarType dtype, int64_t n,
                  const char* name) {
  STD_TORCH_CHECK(
      t.scalar_type() == dtype && t.is_contiguous() && t.numel() == n, name,
      " must be a contiguous ", dtype, " tensor of ", n, " elements");
}

// `prefetch`: (tile_rows, splits, n_tiles, workgroups, xcd_major, blocks,
// delay) of the GEMM that reads `weight` next (see L2Prefetch); no weight: no
// prefetch.
L2Prefetch make_prefetch(const std::optional<torch::stable::Tensor>& weight,
                         const std::vector<int64_t>& prefetch,
                         const torch::stable::Device& device) {
  L2Prefetch p{};
  if (!weight.has_value()) return p;
  const torch::stable::Tensor& w = *weight;
  STD_TORCH_CHECK(w.dim() == 2 && w.is_contiguous() && w.device() == device,
                  "the prefetch weight must be a contiguous 2-D tensor on ",
                  device_str(device));
  STD_TORCH_CHECK(prefetch.size() == 7, "prefetch takes 7 parameters");
  const int64_t row_bytes = w.size(1) * w.element_size();
  const int64_t tile_rows = prefetch[0], splits = prefetch[1],
                n_tiles = prefetch[2], workgroups = prefetch[3],
                xcd_major = prefetch[4], blocks = prefetch[5],
                delay = prefetch[6];
  STD_TORCH_CHECK(tile_rows > 0 && splits > 0 && n_tiles > 0 &&
                      workgroups > 0 && blocks > 0 && blocks % 8 == 0 &&
                      delay >= 0,
                  "invalid prefetch parameters");
  const int64_t split_bytes = (row_bytes + splits - 1) / splits;
  STD_TORCH_CHECK(row_bytes % 16 == 0 && split_bytes % 16 == 0 &&
                      row_bytes < (int64_t{1} << 31),
                  "prefetch rows must split into 16-byte chunks");
  p.w = reinterpret_cast<const uint8_t*>(w.const_data_ptr());
  p.row_bytes = static_cast<uint32_t>(row_bytes);
  p.rows = static_cast<int32_t>(w.size(0));
  p.tile_rows = static_cast<int32_t>(tile_rows);
  p.split_bytes = static_cast<uint32_t>(split_bytes);
  p.splits = static_cast<int32_t>(splits);
  p.n_tiles = static_cast<int32_t>(n_tiles);
  p.workgroups = static_cast<int32_t>(workgroups);
  p.xcd_major = xcd_major != 0;
  p.blocks = static_cast<int32_t>(blocks);
  p.delay = static_cast<int32_t>(delay);
  return p;
}

template <class T>
T* data_or_null(const std::optional<torch::stable::Tensor>& t) {
  return t.has_value() ? reinterpret_cast<T*>(t->data_ptr()) : nullptr;
}

__global__ void fill_kernel(uint4* p, uint64_t n16, uint32_t pattern) {
  const uint4 s = make_uint4(pattern, pattern, pattern, pattern);
  for (uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x; i < n16;
       i += (uint64_t)gridDim.x * blockDim.x)
    p[i] = s;
}

}  // namespace

void muse_fused_allreduce_finalize(
    const torch::stable::Tensor& routes, const torch::stable::Tensor& weight,
    const torch::stable::Tensor& topk_weights,
    const torch::stable::Tensor& topk_ids,
    const torch::stable::Tensor& expert_map,
    const std::optional<torch::stable::Tensor>& out,
    const std::optional<torch::stable::Tensor>& q,
    const std::optional<torch::stable::Tensor>& q_scale, double eps,
    double gain, const std::vector<int64_t>& inboxes,
    torch::stable::Tensor& state, int64_t rank, int64_t max_rows, int64_t mode,
    bool read_all, const std::optional<torch::stable::Tensor>& prefetch_weight,
    const std::vector<int64_t>& prefetch) {
  constexpr int64_t H = 4096, K = 8;
  const int64_t m = topk_ids.size(0);
  STD_TORCH_CHECK(routes.scalar_type() == ScalarType::BFloat16 &&
                      routes.is_contiguous() && routes.dim() == 3 &&
                      routes.size(0) == m && routes.size(1) == K &&
                      routes.size(2) == H,
                  "routes must be a contiguous bf16 [M, 8, 4096] tensor");
  check_vector(weight, ScalarType::BFloat16, H, "weight");
  check_vector(topk_weights, ScalarType::Float, m * K, "topk_weights");
  check_vector(topk_ids, ScalarType::Int, m * K, "topk_ids");
  STD_TORCH_CHECK(
      expert_map.scalar_type() == ScalarType::Int && expert_map.is_contiguous(),
      "expert_map must be contiguous int32");
  STD_TORCH_CHECK(out.has_value() != q.has_value(),
                  "exactly one of out and q must be given");
  STD_TORCH_CHECK(q.has_value() == q_scale.has_value(), "q needs q_scale");
  if (out.has_value()) check_vector(*out, ScalarType::BFloat16, m * H, "out");
  if (q.has_value()) {
    check_vector(*q, ScalarType::Float8_e4m3fn, m * H, "q");
    check_vector(*q_scale, ScalarType::Float, m, "q_scale");
  }
  const torch::stable::accelerator::DeviceGuard guard(
      routes.get_device_index());
  FinalizeArgs a{};
  a.y = reinterpret_cast<const uint16_t*>(routes.const_data_ptr());
  a.gamma = reinterpret_cast<const uint16_t*>(weight.const_data_ptr());
  a.tw = topk_weights.const_data_ptr<float>();
  a.ids = topk_ids.const_data_ptr<int32_t>();
  a.emap = expert_map.const_data_ptr<int32_t>();
  a.out = data_or_null<uint16_t>(out);
  a.q = data_or_null<uint8_t>(q);
  a.qs = data_or_null<float>(q_scale);
  a.eps = static_cast<float>(eps);
  a.gain = static_cast<float>(gain);
  a.comm = make_comm(inboxes, state, routes.device(), rank, max_rows, m, mode,
                     H, /*fp8_hop=*/mode != Mode::MULTI_BLOCK);
  a.pf = make_prefetch(prefetch_weight, prefetch, routes.device());
  const cudaStream_t stream = get_current_cuda_stream();
  if (inboxes.size() == 4)
    vllm::muse_far::launch_finalize<4>(a, read_all, stream);
  else
    vllm::muse_far::launch_finalize<8>(a, read_all, stream);
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

void muse_fused_allreduce_boundary(
    const torch::stable::Tensor& partial,
    const torch::stable::Tensor& stream_in, const torch::stable::Tensor& alpha,
    const torch::stable::Tensor& beta, const torch::stable::Tensor& post_weight,
    const torch::stable::Tensor& pre_weight, torch::stable::Tensor& new_stream,
    const std::optional<torch::stable::Tensor>& out, torch::stable::Tensor& q,
    torch::stable::Tensor& q_scale, double post_eps, double pre_eps,
    double post_gain, double pre_gain, bool post_input_scale,
    bool pre_input_scale, const std::vector<int64_t>& inboxes,
    torch::stable::Tensor& state, int64_t rank, int64_t max_rows, int64_t mode,
    const std::optional<torch::stable::Tensor>& prefetch_weight,
    const std::vector<int64_t>& prefetch) {
  constexpr int64_t H = 8192;
  const int64_t m = partial.size(0);
  STD_TORCH_CHECK(mode != vllm::muse_far::Mode::TWO_HOP_CHUNKED,
                  "the boundary has no chunked two-hop mode");
  check_vector(partial, ScalarType::BFloat16, m * H, "partial");
  check_vector(stream_in, ScalarType::Float, m * H, "stream");
  check_vector(alpha, ScalarType::Float, H, "alpha");
  check_vector(beta, ScalarType::Float, H, "beta");
  check_vector(post_weight, ScalarType::BFloat16, H, "post_weight");
  check_vector(pre_weight, ScalarType::BFloat16, H, "pre_weight");
  check_vector(new_stream, ScalarType::Float, m * H, "new_stream");
  if (out.has_value()) check_vector(*out, ScalarType::BFloat16, m * H, "out");
  check_vector(q, ScalarType::Float8_e4m3fn, m * H, "q");
  check_vector(q_scale, ScalarType::Float, m, "q_scale");
  const torch::stable::accelerator::DeviceGuard guard(
      partial.get_device_index());
  BoundaryArgs a{};
  a.partial = reinterpret_cast<const uint16_t*>(partial.const_data_ptr());
  a.stream = stream_in.const_data_ptr<float>();
  a.alpha = alpha.const_data_ptr<float>();
  a.beta = beta.const_data_ptr<float>();
  a.post_w = reinterpret_cast<const uint16_t*>(post_weight.const_data_ptr());
  a.pre_w = reinterpret_cast<const uint16_t*>(pre_weight.const_data_ptr());
  a.new_stream = new_stream.mutable_data_ptr<float>();
  a.out = data_or_null<uint16_t>(out);
  a.q = reinterpret_cast<uint8_t*>(q.data_ptr());
  a.qs = q_scale.mutable_data_ptr<float>();
  a.post_eps = static_cast<float>(post_eps);
  a.pre_eps = static_cast<float>(pre_eps);
  a.post_gain = static_cast<float>(post_gain);
  a.pre_gain = static_cast<float>(pre_gain);
  a.post_input_scale = post_input_scale;
  a.pre_input_scale = pre_input_scale;
  a.comm = make_comm(inboxes, state, partial.device(), rank, max_rows, m, mode,
                     H, /*fp8_hop=*/false);
  a.pf = make_prefetch(prefetch_weight, prefetch, partial.device());
  const cudaStream_t stream = get_current_cuda_stream();
  if (inboxes.size() == 4)
    vllm::muse_far::launch_boundary<4>(a, stream);
  else
    vllm::muse_far::launch_boundary<8>(a, stream);
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

void muse_fused_allreduce_fill(int64_t ptr, int64_t nbytes, int64_t pattern,
                               int64_t device) {
  STD_TORCH_CHECK(ptr != 0 && ptr % 16 == 0 && nbytes % 16 == 0 && nbytes >= 0,
                  "fill needs a 16-byte aligned range");
  if (nbytes == 0) return;
  const torch::stable::accelerator::DeviceGuard guard(
      static_cast<int32_t>(device));
  const cudaStream_t stream = get_current_cuda_stream();
  fill_kernel<<<1024, 256, 0, stream>>>(reinterpret_cast<uint4*>(ptr),
                                        static_cast<uint64_t>(nbytes / 16),
                                        static_cast<uint32_t>(pattern));
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}
