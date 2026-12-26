# SPDX-License-Identifier: Apache-2.0
"""K10 (opt-in `K31_K10_TOPK=1`): fused router top-k + MegaMoE route stage for the hybrid decode front.

The hybrid MoE front runs, per MoE layer, `fused_grouped_topk` (vLLM's `single_group_topk_block_kernel`, one
256-thread CTA with 7 KB of shared memory per row) and then the M1 route stage (Triton
`_prepare_megamoe_nvfp4_inputs_kernel`, stage "route": int64 ids, EPLB replica map + load record, padding) before the
1-CTA pre-dispatch. In the server both launches wait for SMs behind the front's GEMMs (router / latent-down split-K,
side-stream shared expert): 6.0 / 11.2 us after the router at 96 / 192 group rows (EP8 profile), for ~1 us of work.

This kernel does both in one launch: one 128-thread CTA per row (512 B static smem). Each warp takes 224 of the 896
experts (7 per lane) as packed (TwiddleIn(score) << 32 | 65535 - expert) keys (the stock total order: score, then the
smaller expert id), sorts them per lane, and runs 16 rounds of the stock two-`redux.sync` warp max with the winner lane
popping its head; warp 0 merges the 4 x 16 candidates the same way. Then the stock `write_outputs` arithmetic verbatim
(cg::reduce sum of the selected unbiased scores, renormalize, scale) and the route stage verbatim (padding -> id -1 /
weight 0, EPLB `logical_to_physical[id, hash(row) % replicas]` with the Knuth hash, atomic int32 load record gated on
`should_record` and the unpadded-row count). 2.9 us vs 4.1-4.3 us for the stock pair (GB300, 6-48 rows).

Exactness: bitwise vs `fused_grouped_topk` + `prepare_megamoe_nvfp4_inputs(stage="route")` for every input with at
least 16 finite scores per row. With fewer than 16 finite scores
the -inf slots may name different (zero-weight) experts: the stock path picks them per 256-expert worker warp.
"""

import functools
import os

import torch

ENABLED = os.environ.get("K31_K10_TOPK", "0") == "1"
NUM_EXPERTS = 896
TOP_K = 16

_CPP = r"""
#include <torch/extension.h>
std::vector<torch::Tensor> k10_topk_route(torch::Tensor logits, torch::Tensor bias, torch::Tensor w_out,
    torch::Tensor i_out, torch::Tensor idx_out, torch::Tensor wt_out, c10::optional<torch::Tensor> is_padding,
    c10::optional<torch::Tensor> l2p, c10::optional<torch::Tensor> replicas, c10::optional<torch::Tensor> load,
    c10::optional<torch::Tensor> record, c10::optional<torch::Tensor> unpadded, bool renormalize, double scale,
    bool pdl);
"""

_CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>  // not ATen/cuda/CUDAContext.h: the image has no cusparse.h
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda/std/cmath>
#include <cstdint>

namespace cg = cooperative_groups;

namespace k10 {
constexpr int kExperts = 896;
constexpr int kTopK = 16;
constexpr int kPerLane = kExperts / 32;  // 28
constexpr float kInvalid = -INFINITY;

__device__ __forceinline__ float sigmoid_accurate(float x) { return 0.5f * tanhf(0.5f * x) + 0.5f; }

// stock preprocess_score<float, float, SCORING_SIGMOID>
__device__ __forceinline__ void preprocess(float input, float bias, float& unbiased_score, float& selection) {
  unbiased_score = 0.0F;
  selection = kInvalid;
  if (!cuda::std::isfinite(input) || !cuda::std::isfinite(bias)) return;
  float const unbiased = sigmoid_accurate(input);
  float const biased = unbiased + bias;
  unbiased_score = unbiased;
  selection = biased == 0.0F ? 0.0F : biased;
}

// cub::Traits<float>::TwiddleIn / TwiddleOut
__device__ __forceinline__ uint32_t twiddle_in(uint32_t b) { return (b & 0x80000000u) ? ~b : (b | 0x80000000u); }
__device__ __forceinline__ uint32_t twiddle_out(uint32_t b) { return (b & 0x80000000u) ? (b & 0x7fffffffu) : ~b; }

__device__ __forceinline__ uint64_t make_key(float v, int idx) {
  uint64_t t = twiddle_in(__float_as_uint(v));
  return (t << 32) | (uint64_t)(0xFFFF & (65535 - idx));
}

// stock TopKRedType<float>::reduce on sm100 (two redux.sync.max.u32)
__device__ __forceinline__ uint64_t warp_max(uint64_t v) {
  uint32_t hi = (uint32_t)(v >> 32), lo = (uint32_t)(v & 0xffffffffu), mhi, mlo;
  asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(mhi) : "r"(hi));
  uint32_t lc = hi == mhi ? lo : 0u;
  asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(mlo) : "r"(lc));
  return ((uint64_t)mhi << 32) | (uint64_t)mlo;
}

// sort n keys descending in registers (odd-even transposition: n rounds of independent compare-exchanges)
template <int N>
__device__ __forceinline__ void sort_desc(uint64_t (&k)[N]) {
#pragma unroll
  for (int r = 0; r < N; ++r) {
#pragma unroll
    for (int i = r & 1; i + 1 < N; i += 2) {
      uint64_t const a = k[i], b = k[i + 1];
      k[i] = a > b ? a : b;
      k[i + 1] = a > b ? b : a;
    }
  }
}

// top-16 of the warp's N-per-lane keys (each lane's keys sorted descending): 16 rounds of the stock two-redux max,
// the winner lane pops its head. Lane kk ends with the kk-th largest key (0 for lanes >= 16).
template <int N>
__device__ __forceinline__ uint64_t warp_top16(uint64_t (&k)[N], int lane) {
  uint64_t mine = 0;
#pragma unroll
  for (int kk = 0; kk < kTopK; ++kk) {
    uint64_t const m = warp_max(k[0]);
    mine = lane == kk ? m : mine;
    bool const pop = k[0] == m;
#pragma unroll
    for (int i = 0; i + 1 < N; ++i) k[i] = pop ? k[i + 1] : k[i];
    k[N - 1] = pop ? 0ull : k[N - 1];
  }
  return mine;
}

constexpr int kWarps = 4;                              // one 128-thread CTA per row
constexpr int kPerWarp = kExperts / kWarps;            // 224 experts per warp
constexpr int kPerLaneW = kPerWarp / 32;               // 7 per lane

__global__ void __launch_bounds__(32 * kWarps) topk_route_kernel(
    float const* __restrict__ logits, float const* __restrict__ bias, float* __restrict__ w_out,
    int32_t* __restrict__ i_out, int64_t* __restrict__ idx_out, int64_t idx_s0, int64_t idx_s1,
    float* __restrict__ wt_out, int64_t wt_s0, int64_t wt_s1, bool const* __restrict__ is_padding,
    int64_t const* __restrict__ l2p, int64_t map_stride, int64_t num_logical, int64_t const* __restrict__ replicas,
    int32_t* __restrict__ load, int64_t num_physical, bool const* __restrict__ record,
    int32_t const* __restrict__ unpadded, int num_tokens, bool renormalize, float scale, bool pdl) {
  __shared__ uint64_t cand[kWarps * kTopK];
  int const lane = threadIdx.x & 31;
  int const wid = threadIdx.x >> 5;
  int const token = blockIdx.x;
  // the bias does not depend on the previous kernel: load it before the PDL wait
  float bv[kPerLaneW];
#pragma unroll
  for (int j = 0; j < kPerLaneW; ++j) bv[j] = __ldg(bias + wid * kPerWarp + j * 32 + lane);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (pdl) cudaGridDependencySynchronize();
#endif
  auto warp = cg::tiled_partition<32>(cg::this_thread_block());
  float const* row = logits + (int64_t)token * kExperts;
  float lv[kPerLaneW];
#pragma unroll
  for (int j = 0; j < kPerLaneW; ++j) lv[j] = row[wid * kPerWarp + j * 32 + lane];
  uint64_t key[kPerLaneW];
#pragma unroll
  for (int j = 0; j < kPerLaneW; ++j) {
    float u, s;
    preprocess(lv[j], bv[j], u, s);
    key[j] = make_key(s, wid * kPerWarp + j * 32 + lane);
  }
  sort_desc(key);
  uint64_t const top = warp_top16(key, lane);
  if (lane < kTopK) cand[wid * kTopK + lane] = top;
  __syncthreads();
  if (wid != 0) return;
  uint64_t m2[2] = {cand[lane], cand[32 + lane]};
  sort_desc(m2);
  uint64_t const mine = warp_top16(m2, lane);
  // unpack (stock TopKRedType::unpack)
  int32_t lane_expert = -1;
  float lane_score = kInvalid;
  if (lane < kTopK) {
    lane_expert = 65535 - (int32_t)(mine & 0xFFFF);
    lane_score = __uint_as_float(twiddle_out((uint32_t)(mine >> 32)));
  }
  float lane_unbiased = 0.0F;
  if (lane < kTopK && lane_expert >= 0 && lane_expert < kExperts) {
    float s;
    preprocess(row[lane_expert], __ldg(bias + lane_expert), lane_unbiased, s);
  }
  // stock write_outputs (topk == 16, no padding mask on the top-k itself)
  bool const finite_selection = lane < kTopK && lane_score != kInvalid;
  lane_unbiased = finite_selection ? lane_unbiased : 0.0F;
  unsigned const finite_mask = __ballot_sync(0xffffffffu, finite_selection);
  float const sum = cg::reduce(warp, lane_unbiased, cg::plus<float>{});
  if (lane < kTopK) {
    float output = 0.0F;
    if (finite_mask == 0) {
      if (renormalize) output = 1.0F / static_cast<float>(kTopK);
    } else if (finite_selection) {
      float sc = scale;
      if (renormalize) sc /= sum + 1e-20F;
      output = lane_unbiased * sc;
    }
    int64_t const o = (int64_t)token * kTopK + lane;
    w_out[o] = output;
    i_out[o] = lane_expert;
    // route stage (prepare_megamoe _store_topk + eplb_map_and_record)
    bool const pad = is_padding != nullptr && is_padding[token];
    int64_t id = pad ? -1 : (int64_t)lane_expert;
    if (l2p != nullptr) {
      bool const valid = id >= 0 && id < num_logical;
      int64_t phys = -1;
      if (valid) {
        int64_t const r = replicas[id];
        int64_t const h = ((int64_t)token * 2654435769LL) & 0xFFFFFFFFLL;
        phys = l2p[id * map_stride + h % r];
      }
      bool rec = (*record) && phys >= 0 && phys < num_physical;
      if (unpadded != nullptr) rec = rec && token < *unpadded;
      if (rec) atomicAdd(load + phys, 1);
      id = phys;
    }
    idx_out[(int64_t)token * idx_s0 + lane * idx_s1] = id;
    wt_out[(int64_t)token * wt_s0 + lane * wt_s1] = pad ? 0.0F : output;
  }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  if (pdl) cudaTriggerProgrammaticLaunchCompletion();
#endif
}
}  // namespace k10

std::vector<torch::Tensor> k10_topk_route(torch::Tensor logits, torch::Tensor bias, torch::Tensor w_out,
    torch::Tensor i_out, torch::Tensor idx_out, torch::Tensor wt_out, c10::optional<torch::Tensor> is_padding,
    c10::optional<torch::Tensor> l2p, c10::optional<torch::Tensor> replicas, c10::optional<torch::Tensor> load,
    c10::optional<torch::Tensor> record, c10::optional<torch::Tensor> unpadded, bool renormalize, double scale,
    bool pdl) {
  TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kFloat && logits.is_contiguous());
  TORCH_CHECK(logits.size(1) == k10::kExperts && bias.numel() == k10::kExperts && bias.scalar_type() == at::kFloat);
  TORCH_CHECK(idx_out.scalar_type() == at::kLong && wt_out.scalar_type() == at::kFloat);
  int const n = (int)logits.size(0);
  c10::cuda::CUDAGuard guard(logits.device());
  cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
  bool const eplb = l2p.has_value();
  if (eplb) {
    TORCH_CHECK(l2p->scalar_type() == at::kLong && replicas->scalar_type() == at::kLong);
    TORCH_CHECK(load->scalar_type() == at::kInt && record->scalar_type() == at::kBool);
  }
  if (n > 0) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(n);
    cfg.blockDim = dim3(32 * k10::kWarps);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, k10::topk_route_kernel, (float const*)logits.data_ptr<float>(),
        (float const*)bias.data_ptr<float>(), w_out.data_ptr<float>(), i_out.data_ptr<int32_t>(),
        idx_out.data_ptr<int64_t>(), (int64_t)idx_out.stride(0), (int64_t)idx_out.stride(1),
        wt_out.data_ptr<float>(), (int64_t)wt_out.stride(0), (int64_t)wt_out.stride(1),
        is_padding.has_value() ? (bool const*)is_padding->data_ptr<bool>() : nullptr,
        eplb ? (int64_t const*)l2p->data_ptr<int64_t>() : nullptr, eplb ? (int64_t)l2p->stride(0) : 0,
        eplb ? (int64_t)l2p->size(0) : 0, eplb ? (int64_t const*)replicas->data_ptr<int64_t>() : nullptr,
        eplb ? load->data_ptr<int32_t>() : nullptr, eplb ? (int64_t)load->numel() : 0,
        eplb ? (bool const*)record->data_ptr<bool>() : nullptr,
        (eplb && unpadded.has_value()) ? (int32_t const*)unpadded->data_ptr<int32_t>() : nullptr, n, renormalize,
        (float)scale, pdl);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {w_out, i_out};
}
"""


_XFLAGS = os.environ.get("K31_K10_XFLAGS", "").split()


@functools.cache
def _module():
    from torch.utils.cpp_extension import load_inline

    major, minor = torch.cuda.get_device_capability()
    old = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}a" if major >= 9 else f"{major}.{minor}"
    try:
        return load_inline(name="k31_k10_topk_v3" + ("_x%08x" % (hash(tuple(_XFLAGS)) & 0xffffffff) if _XFLAGS else ""), cpp_sources=_CPP, cuda_sources=_CUDA,
                           functions=["k10_topk_route"], extra_cuda_cflags=["-O3"] + _XFLAGS, verbose=bool(_XFLAGS))
    finally:
        if old is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = old


_WARM: list = []


def warmup():
    """Build the module and run it once eagerly (outside any graph capture), once per process."""
    if _WARM:
        return
    lg = torch.zeros(1, NUM_EXPERTS, device="cuda", dtype=torch.float32)
    b = torch.zeros(NUM_EXPERTS, device="cuda", dtype=torch.float32)
    idx = torch.empty(1, TOP_K, device="cuda", dtype=torch.long)
    wt = torch.empty(1, TOP_K, device="cuda", dtype=torch.float32)
    topk_route(lg, b, True, 1.0, idx, wt)
    torch.cuda.synchronize()
    from vllm.logger import init_logger

    init_logger(__name__).info("K31_K10_TOPK: fused router top-k + route stage on (896 experts, top-16)")
    _WARM.append(True)


def supported(num_experts: int, top_k: int, scoring: str, num_expert_group, topk_group) -> bool:
    return (num_experts == NUM_EXPERTS and top_k == TOP_K and scoring == "sigmoid"
            and (num_expert_group in (None, 0, 1)) and (topk_group in (None, 0, 1)))


def _eplb_args(eplb_state):
    if eplb_state is None or getattr(eplb_state, "logical_to_physical_map", None) is None:
        return None, None, None, None, None
    from vllm.v1.worker.ubatching import dbo_current_ubatch_id

    unp = eplb_state.num_unpadded_tokens_tensors
    return (eplb_state.logical_to_physical_map, eplb_state.logical_replica_count, eplb_state.expert_load_view,
            eplb_state.should_record_tensor, None if unp is None else unp[dbo_current_ubatch_id()])


def topk_route(logits: torch.Tensor, bias: torch.Tensor, renormalize: bool, scale: float, idx_out: torch.Tensor,
               wt_out: torch.Tensor, is_padding: torch.Tensor | None = None, eplb_state=None, pdl: bool = False,
               w_out: torch.Tensor | None = None, i_out: torch.Tensor | None = None):
    """(weights FP32 [S, 16], ids int32 [S, 16]) = fused_grouped_topk(...) and, in the same launch,
    idx_out[:S] / wt_out[:S] = the MegaMoE route stage of them (int64 EPLB-physical ids, padding unrouted)."""
    n = logits.shape[0]
    if w_out is None:
        w_out = torch.empty(n, TOP_K, device=logits.device, dtype=torch.float32)
    if i_out is None:
        i_out = torch.empty(n, TOP_K, device=logits.device, dtype=torch.int32)
    l2p, rep, load, rec, unp = _eplb_args(eplb_state)
    _module().k10_topk_route(logits, bias, w_out, i_out, idx_out, wt_out, is_padding, l2p, rep, load, rec, unp,
                             bool(renormalize), float(scale), bool(pdl))
    return w_out, i_out
