// Ergo's TP all-reduce fused with its sublayer boundary: one-shot MNNVL
// Lamport all-reduce of the branch (and the shared expert's) partial rows,
// then the shared-expert norm, the branch post-norm, the gated FP32 residual
// mix and the next projection's input norm. One CTA per token.

#include "../torch_utils.h"
#include "../mnnvl_lamport.cuh"

#include <torch/headeronly/core/ScalarType.h>

namespace vllm {
namespace ergo {

namespace ar = vllm::mnnvl;
using T = __nv_bfloat16;
using Vec = ar::utils::PackedVec<float4, T>;
constexpr int kElts = 8;

struct Params {
  T const* branch;
  T const* shared;
  float const* sharedScale;
  float const* postWeight;
  float const* branchCoef;
  float const* residualCoef;
  float const* residual;
  float const* nextWeight;
  float* residualOut;
  T* nextInput;
  T** inputPtrs;
  T* mcastPtr;
  uint32_t* flags;
  int rank;
  int numTokens;
  int dim;
  float eps;
};

struct Floats {
  float v[kElts];
};

__device__ Floats loadFloats(float const* ptr) {
  Floats f;
  *reinterpret_cast<float4*>(f.v) = reinterpret_cast<float4 const*>(ptr)[0];
  *reinterpret_cast<float4*>(f.v + 4) = reinterpret_cast<float4 const*>(ptr)[1];
  return f;
}

// The approximate division and square roots of the unfused Triton boundary.
__device__ float divFull(float a, float b) {
  float r;
  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ float sqrtApprox(float a) {
  float r;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ float rsqrtApprox(float a) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}

__device__ float blockSumSquares(float const (&v)[kElts]) {
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < kElts; ++i) sum += v[i] * v[i];
  sum = ar::utils::blockReduceSum<float, true>(sum);
  // The reduction's shared memory is reused by the next call.
  __syncthreads();
  return sum;
}

template <int World, int Rank, int Rows>
__device__ Vec reduceRow(Vec value, T* buffer, int token, int dim,
                         int packedIdx) {
  Vec remote[World];
  ar::utils::waitOneshotRemoteRanks<World, Rank, T, float4, kElts>(
      remote, buffer, token, Rows * dim, packedIdx);
  return ar::utils::reduceOneshotDeterministic<World, Rank, T, float4, kElts>(
      remote, value);
}

template <int World, bool HasShared>
__global__ void __launch_bounds__(1024) oneshot(Params p) {
  constexpr int Rows = HasShared ? 2 : 1;
  int const packedIdx = threadIdx.x;
  int const token = blockIdx.x;
  int64_t const offset = int64_t(token) * p.dim + packedIdx * kElts;
  int const stride = Rows * p.dim;
  cudaGridDependencySynchronize();
  ar::utils::LamportFlags<float4> flag(p.flags, 1);
  auto multicast = static_cast<T*>(flag.getCurLamportBuf(p.mcastPtr, 0)) +
                   int64_t(token) * stride * World + p.rank * stride;
  auto local = static_cast<T*>(flag.getCurLamportBuf(p.inputPtrs[p.rank], 0));

  Vec branch, shared;
  branch.packed = ar::utils::loadPacked<float4>(p.branch + offset);
  ar::utils::sanitizeLamportPayload<float4, T>(branch);
  reinterpret_cast<float4*>(multicast)[packedIdx] = branch.packed;
  if constexpr (HasShared) {
    shared.packed = ar::utils::loadPacked<float4>(p.shared + offset);
    ar::utils::sanitizeLamportPayload<float4, T>(shared);
    reinterpret_cast<float4*>(multicast + p.dim)[packedIdx] = shared.packed;
  }
  // Overlap the epilogue inputs with the peer payloads in flight.
  int const col = packedIdx * kElts;
  Floats sharedScale;
  if constexpr (HasShared) sharedScale = loadFloats(p.sharedScale + col);
  Floats const postWeight = loadFloats(p.postWeight + col);
  Floats const branchCoef = loadFloats(p.branchCoef + col);
  Floats const residualCoef = loadFloats(p.residualCoef + col);
  Floats const nextWeight = loadFloats(p.nextWeight + col);
  Floats residual = loadFloats(p.residual + offset);
  flag.ctaArrive();
  flag.clearDirtyLamportBuf(p.inputPtrs[p.rank], 0);

  int const sharedIdx = packedIdx + p.dim / kElts;
#define REDUCE(R)                                                              \
  case R:                                                                      \
    if constexpr (World > R) {                                                 \
      branch =                                                                 \
          reduceRow<World, R, Rows>(branch, local, token, p.dim, packedIdx);   \
      if constexpr (HasShared)                                                 \
        shared =                                                               \
            reduceRow<World, R, Rows>(shared, local, token, p.dim, sharedIdx); \
    }                                                                          \
    break
  switch (p.rank) {
    REDUCE(0);
    REDUCE(1);
    REDUCE(2);
    REDUCE(3);
    REDUCE(4);
    REDUCE(5);
    REDUCE(6);
    REDUCE(7);
  }
#undef REDUCE
  cudaTriggerProgrammaticLaunchCompletion();

  float x[kElts];
#pragma unroll
  for (int i = 0; i < kElts; ++i)
    x[i] = ar::utils::toFloat<T>(branch.elements[i]);
  if constexpr (HasShared) {
    float s[kElts];
#pragma unroll
    for (int i = 0; i < kElts; ++i)
      s[i] = ar::utils::toFloat<T>(shared.elements[i]);
    float const rms = sqrtApprox(divFull(blockSumSquares(s), p.dim) + p.eps);
#pragma unroll
    for (int i = 0; i < kElts; ++i) {
      float const sn = ar::utils::toFloat<T>(
          ar::utils::fromFloat<T>(divFull(s[i], rms) * sharedScale.v[i]));
      x[i] = ar::utils::toFloat<T>(ar::utils::fromFloat<T>(x[i] + sn));
    }
  }
  float rstd = rsqrtApprox(divFull(blockSumSquares(x), p.dim) + p.eps);
#pragma unroll
  for (int i = 0; i < kElts; ++i)
    residual.v[i] = branchCoef.v[i] * (x[i] * rstd * postWeight.v[i]) +
                    residualCoef.v[i] * residual.v[i];
  reinterpret_cast<float4*>(p.residualOut + offset)[0] =
      *reinterpret_cast<float4*>(residual.v);
  reinterpret_cast<float4*>(p.residualOut + offset)[1] =
      *reinterpret_cast<float4*>(residual.v + 4);
  rstd = rsqrtApprox(divFull(blockSumSquares(residual.v), p.dim) + p.eps);
  Vec out;
#pragma unroll
  for (int i = 0; i < kElts; ++i)
    out.elements[i] =
        ar::utils::fromFloat<T>(residual.v[i] * rstd * nextWeight.v[i]);
  reinterpret_cast<float4*>(p.nextInput + offset)[0] = out.packed;

  flag.waitAndUpdate(
      {static_cast<uint32_t>(p.numTokens * stride * World * sizeof(T)), 0, 0,
       0});
}

void checkCuda(cudaError_t status) {
  STD_TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
}

float const* floatPtr(torch::stable::Tensor const& t, int64_t numel) {
  STD_TORCH_CHECK(t.scalar_type() == torch::headeronly::ScalarType::Float &&
                      t.is_contiguous() && t.numel() == numel,
                  "Ergo all-reduce norm: expected a contiguous fp32 tensor");
  return static_cast<float const*>(t.data_ptr());
}

}  // namespace ergo
}  // namespace vllm

void ergo_allreduce_norm(torch::stable::Tensor const& branch,
                         std::optional<torch::stable::Tensor> shared,
                         std::optional<torch::stable::Tensor> shared_scale,
                         torch::stable::Tensor const& post_weight,
                         torch::stable::Tensor const& branch_coef,
                         torch::stable::Tensor const& residual_coef,
                         torch::stable::Tensor const& residual,
                         torch::stable::Tensor const& next_weight, double eps,
                         torch::stable::Tensor& residual_out,
                         torch::stable::Tensor& next_input, int64_t buffer_ptrs,
                         torch::stable::Tensor& flags, int64_t multicast_ptr,
                         int64_t world, int64_t rank) {
  using namespace vllm::ergo;
  STD_TORCH_CHECK(
      branch.scalar_type() == torch::headeronly::ScalarType::BFloat16 &&
          branch.dim() == 2 && branch.is_contiguous(),
      "Ergo all-reduce norm requires a contiguous BF16 [tokens, hidden] input");
  int64_t const tokens = branch.size(0), dim = branch.size(1);
  STD_TORCH_CHECK(dim % (kElts * 32) == 0 && dim / kElts <= 1024,
                  "Ergo all-reduce norm: unsupported hidden size");
  STD_TORCH_CHECK(world == 2 || world == 4 || world == 8,
                  "Ergo all-reduce norm supports TP2/4/8");
  STD_TORCH_CHECK(shared.has_value() == shared_scale.has_value());
  int const device = branch.get_device_index();
  torch::stable::accelerator::DeviceGuard const device_guard(device);
  Params p{};
  p.branch = static_cast<T const*>(branch.data_ptr());
  if (shared.has_value()) {
    STD_TORCH_CHECK(shared->scalar_type() == branch.scalar_type() &&
                    shared->is_contiguous() &&
                    shared->numel() == branch.numel());
    p.shared = static_cast<T const*>(shared->data_ptr());
    p.sharedScale = floatPtr(*shared_scale, dim);
  }
  p.postWeight = floatPtr(post_weight, dim);
  p.branchCoef = floatPtr(branch_coef, dim);
  p.residualCoef = floatPtr(residual_coef, dim);
  p.nextWeight = floatPtr(next_weight, dim);
  p.residual = floatPtr(residual, tokens * dim);
  STD_TORCH_CHECK(
      residual_out.scalar_type() == torch::headeronly::ScalarType::Float &&
          residual_out.is_contiguous() && residual_out.numel() == tokens * dim,
      "Ergo all-reduce norm: bad residual_out");
  STD_TORCH_CHECK(next_input.scalar_type() == branch.scalar_type() &&
                      next_input.is_contiguous() &&
                      next_input.numel() == tokens * dim,
                  "Ergo all-reduce norm: bad next_input");
  p.residualOut = static_cast<float*>(residual_out.data_ptr());
  p.nextInput = static_cast<T*>(next_input.data_ptr());
  p.inputPtrs = reinterpret_cast<T**>(buffer_ptrs);
  p.mcastPtr = reinterpret_cast<T*>(multicast_ptr);
  p.flags = static_cast<uint32_t*>(flags.data_ptr());
  p.rank = rank;
  p.numTokens = tokens;
  p.dim = dim;
  p.eps = eps;
  if (tokens == 0) return;
  cudaLaunchAttribute attrs[1]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(tokens);
  config.blockDim = dim3(dim / kElts);
  config.stream = get_current_cuda_stream(device);
  config.attrs = attrs;
  config.numAttrs = 1;
#define LAUNCH(W)                                                             \
  case W:                                                                     \
    checkCuda(p.shared ? cudaLaunchKernelEx(&config, &oneshot<W, true>, p)    \
                       : cudaLaunchKernelEx(&config, &oneshot<W, false>, p)); \
    break
  switch (world) {
    LAUNCH(2);
    LAUNCH(4);
    LAUNCH(8);
  }
#undef LAUNCH
}
