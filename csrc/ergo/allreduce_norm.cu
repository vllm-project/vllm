// Ergo's TP all-reduce fused with its sublayer boundary: the MNNVL Lamport
// all-reduce of the branch (and the shared expert's) partial rows, then the
// shared-expert norm, the branch post-norm, the gated FP32 residual mix and
// the next projection's input norm, optionally also quantized to MXFP8.
// One-shot reduces every token on every rank; two-shot reduces each token on
// its owner rank, multicasts it and runs the boundary in a second kernel. A
// token's row spans a thread-block cluster (launch geometry follows
// FlashInfer's MNNVL all-reduce).

#include "../torch_utils.h"
#include "../mnnvl_lamport.cuh"

#include <cuda_fp8.h>
#include <torch/headeronly/core/ScalarType.h>

namespace vllm {
namespace ergo {

namespace ar = vllm::mnnvl;
namespace cg = cooperative_groups;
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
  uint8_t* nextQ;
  uint8_t* nextScale;
  uint8_t* nextScaleSwizzled;
  T** inputPtrs;
  T* mcastPtr;
  T* localPtr;
  uint32_t* flags;
  int world;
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

// FlashInfer's MXFP8 quantization: a UE8M0 scale per 32 columns, rounded up
// from amax / 448, and saturating E4M3 values. The four threads of a 32-column
// block share its amax.
__device__ uint32_t toUe8m0(float v) {
  uint32_t const bits = __float_as_uint(v);
  uint32_t const exponent = (bits >> 23) & 0xff, mantissa = bits & 0x7fffff;
  bool const bump = mantissa != 0 && !(exponent == 0 && mantissa <= 0x400000);
  return v <= 0.f ? 0 : min(exponent + bump, 254u);
}

__device__ void storeMxfp8(Params const& p, Vec const& v, int token, int col,
                           int64_t offset) {
  float x[kElts], amax = 0.f;
#pragma unroll
  for (int i = 0; i < kElts; ++i) {
    x[i] = ar::utils::toFloat<T>(v.elements[i]);
    amax = fmaxf(amax, fabsf(x[i]));
  }
  amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(~0u, amax, 2));
  uint32_t const scale = toUe8m0(amax * static_cast<float>(1.0 / 448.0));
  float const inv =
      scale == 0 ? 0.f
                 : __uint_as_float(uint32_t(max(254 - int(scale), 0)) << 23);
  __nv_fp8x2_storage_t q[kElts / 2];
#pragma unroll
  for (int i = 0; i < kElts / 2; ++i) {
    float2 const f{fmaxf(fminf(x[2 * i] * inv, 448.f), -448.f),
                   fmaxf(fminf(x[2 * i + 1] * inv, 448.f), -448.f)};
    q[i] = __nv_cvt_float2_to_fp8x2(f, __NV_SATFINITE, __NV_E4M3);
  }
  *reinterpret_cast<uint2*>(p.nextQ + offset) = *reinterpret_cast<uint2*>(q);
  if (col % 32) return;
  int const k = col / 32, cols = p.dim / 32;
  p.nextScale[int64_t(token) * cols + k] = scale;
  // FlashInfer's 128x4 swizzled layout.
  if (p.nextScaleSwizzled)
    p.nextScaleSwizzled[int64_t(token / 128) * 128 * cols + k / 4 * 512 +
                        token % 32 * 16 + token % 128 / 32 * 4 + k % 4] = scale;
}

template <bool UseCGA>
__device__ int packedIndex() {
  if constexpr (UseCGA) return cg::this_cluster().thread_rank();
  return threadIdx.x;
}

// Each call site needs its own `Stage` for the cluster partials.
template <bool UseCGA, int Stage>
__device__ float rowSumSquares(float const (&v)[kElts]) {
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < kElts; ++i) sum += v[i] * v[i];
  sum = ar::utils::blockReduceSum<float, true>(sum);
  if constexpr (UseCGA) {
    auto cluster = cg::this_cluster();
    __shared__ float partial[ar::utils::kMaxClusterSize];
    if (threadIdx.x < cluster.num_blocks())
      cluster.map_shared_rank(partial, threadIdx.x)[cluster.block_rank()] = sum;
    cluster.sync();
    sum = 0.f;
    for (int i = 0; i < cluster.num_blocks(); ++i) sum += partial[i];
  }
  // The block reduction's shared memory is reused by the next call.
  __syncthreads();
  return sum;
}

// The boundary of one token, one thread per 8 columns of its row.
template <bool HasShared, bool UseCGA>
struct Boundary {
  Floats sharedScale, postWeight, branchCoef, residualCoef, nextWeight,
      residual;

  // Issued before the reduced rows are awaited to overlap their latency.
  __device__ void load(Params const& p, int64_t offset, int col) {
    if constexpr (HasShared) sharedScale = loadFloats(p.sharedScale + col);
    postWeight = loadFloats(p.postWeight + col);
    branchCoef = loadFloats(p.branchCoef + col);
    residualCoef = loadFloats(p.residualCoef + col);
    nextWeight = loadFloats(p.nextWeight + col);
    residual = loadFloats(p.residual + offset);
  }

  __device__ void store(Params const& p, Vec const& branch, Vec const& shared,
                        int token, int col) {
    int64_t const offset = int64_t(token) * p.dim + col;
    float x[kElts];
#pragma unroll
    for (int i = 0; i < kElts; ++i)
      x[i] = ar::utils::toFloat<T>(branch.elements[i]);
    if constexpr (HasShared) {
      float s[kElts];
#pragma unroll
      for (int i = 0; i < kElts; ++i)
        s[i] = ar::utils::toFloat<T>(shared.elements[i]);
      float const rms =
          sqrtApprox(divFull(rowSumSquares<UseCGA, 0>(s), p.dim) + p.eps);
#pragma unroll
      for (int i = 0; i < kElts; ++i) {
        float const sn = ar::utils::toFloat<T>(
            ar::utils::fromFloat<T>(divFull(s[i], rms) * sharedScale.v[i]));
        x[i] = ar::utils::toFloat<T>(ar::utils::fromFloat<T>(x[i] + sn));
      }
    }
    float rstd =
        rsqrtApprox(divFull(rowSumSquares<UseCGA, 1>(x), p.dim) + p.eps);
#pragma unroll
    for (int i = 0; i < kElts; ++i)
      residual.v[i] = branchCoef.v[i] * (x[i] * rstd * postWeight.v[i]) +
                      residualCoef.v[i] * residual.v[i];
    reinterpret_cast<float4*>(p.residualOut + offset)[0] =
        *reinterpret_cast<float4*>(residual.v);
    reinterpret_cast<float4*>(p.residualOut + offset)[1] =
        *reinterpret_cast<float4*>(residual.v + 4);
    rstd = rsqrtApprox(divFull(rowSumSquares<UseCGA, 2>(residual.v), p.dim) +
                       p.eps);
    Vec out;
#pragma unroll
    for (int i = 0; i < kElts; ++i)
      out.elements[i] =
          ar::utils::fromFloat<T>(residual.v[i] * rstd * nextWeight.v[i]);
    reinterpret_cast<float4*>(p.nextInput + offset)[0] = out.packed;
    if (p.nextQ) storeMxfp8(p, out, token, col, offset);
  }
};

template <int World, int Rank, int Rows>
__device__ Vec reduceRow(Vec value, T* buffer, int token, int dim,
                         int packedIdx) {
  Vec remote[World];
  ar::utils::waitOneshotRemoteRanks<World, Rank, T, float4, kElts>(
      remote, buffer, token, Rows * dim, packedIdx);
  return ar::utils::reduceOneshotDeterministic<World, Rank, T, float4, kElts>(
      remote, value);
}

// A cluster splits a row over at least two blocks, so at most 512 threads.
constexpr int maxThreads(bool useCGA) { return useCGA ? 512 : 1024; }

template <int World, bool HasShared, bool UseCGA>
__global__ void __launch_bounds__(maxThreads(UseCGA)) oneshot(Params p) {
  constexpr int Rows = HasShared ? 2 : 1;
  int const packedIdx = packedIndex<UseCGA>();
  int const token = blockIdx.x;
  int const col = packedIdx * kElts;
  int64_t const offset = int64_t(token) * p.dim + col;
  int const stride = Rows * p.dim;
  cudaGridDependencySynchronize();
  ar::utils::LamportFlags<float4, UseCGA> flag(p.flags, 1);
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
  Boundary<HasShared, UseCGA> epilogue;
  epilogue.load(p, offset, col);
  flag.ctaArrive();
  // Both stages, as the previous call may have been two-shot. Constant
  // indices keep the Lamport state out of local memory.
  flag.clearDirtyLamportBuf(p.inputPtrs[p.rank], 0);
  flag.clearDirtyLamportBuf(p.inputPtrs[p.rank], 1);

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
  epilogue.store(p, branch, shared, token, col);

  flag.waitAndUpdate(
      {static_cast<uint32_t>(p.numTokens * stride * World * sizeof(T)), 0, 0,
       0});
}

// Two-shot stage 1: each token's rows go to their owner rank (token % World),
// which reduces them in rank order and multicasts the sums.
template <int World, bool HasShared>
__global__ void __launch_bounds__(128) scatter(Params p) {
  constexpr int Rows = HasShared ? 2 : 1;
  int const tokenDim = Rows * p.dim;
  int const packedIdx = blockIdx.y * blockDim.x + threadIdx.x;
  int const token = blockIdx.x;
  int const col = packedIdx * kElts;
  bool const inBounds = col < tokenDim;
  int const destRank = token % World;
  int const localToken = token / World;
  cudaGridDependencySynchronize();
  ar::utils::LamportFlags<float4> flag(p.flags, ar::NUM_STAGES);
  auto local =
      static_cast<T*>(flag.getCurLamportBuf(p.inputPtrs[p.rank], ar::SCATTER));
  auto dest = static_cast<T*>(
      flag.getCurLamportBuf(p.inputPtrs[destRank], ar::SCATTER));
  auto broadcast =
      static_cast<T*>(flag.getCurLamportBuf(p.mcastPtr, ar::BROADCAST));
  if (inBounds) {
    T const* src = col < p.dim
                       ? p.branch + int64_t(token) * p.dim + col
                       : p.shared + int64_t(token) * p.dim + col - p.dim;
    Vec value;
    value.packed = ar::utils::loadPacked<float4>(src);
    ar::utils::sanitizeLamportPayload<float4, T>(value);
    reinterpret_cast<float4*>(dest + int64_t(localToken) * tokenDim * World +
                              p.rank * tokenDim)[packedIdx] = value.packed;
  }
  cudaTriggerProgrammaticLaunchCompletion();
  flag.clearDirtyLamportBuf(p.inputPtrs[p.rank], ar::SCATTER);
  if (inBounds && destRank == p.rank) {
    Vec value =
        ar::utils::reduceLamportRanksChunked<World, World, T, float4, kElts>(
            local, localToken, tokenDim, col);
    // A sum can round to the sentinel.
    ar::utils::sanitizeLamportPayload<float4, T>(value);
    reinterpret_cast<float4*>(
        broadcast + int64_t(token) * tokenDim)[packedIdx] = value.packed;
  }
  flag.clearDirtyLamportBuf(p.inputPtrs[p.rank], ar::BROADCAST);
}

__device__ Vec awaitRow(T const* ptr) {
  auto loaded = ar::utils::loadPackedVolatile<float4>(ptr);
  while (ar::utils::isLamportDirty(loaded))
    loaded = ar::utils::loadPackedVolatile<float4>(ptr);
  return Vec{.packed = loaded.packed};
}

// Two-shot stage 2: the boundary of each multicast token.
template <bool HasShared, bool UseCGA>
__global__ void __launch_bounds__(maxThreads(UseCGA)) finishTwoshot(Params p) {
  constexpr int Rows = HasShared ? 2 : 1;
  int const tokenDim = Rows * p.dim;
  int const token = blockIdx.x;
  int const col = packedIndex<UseCGA>() * kElts;
  int64_t const offset = int64_t(token) * p.dim + col;
  cudaTriggerProgrammaticLaunchCompletion();
  ar::utils::LamportFlags<float4, UseCGA> flag(p.flags, ar::NUM_STAGES);
  auto input =
      static_cast<T*>(flag.getCurLamportBuf(p.localPtr, ar::BROADCAST)) +
      int64_t(token) * tokenDim + col;
  Boundary<HasShared, UseCGA> epilogue;
  epilogue.load(p, offset, col);
  flag.ctaArrive();
  Vec const branch = awaitRow(input);
  Vec shared;
  if constexpr (HasShared) shared = awaitRow(input + p.dim);
  epilogue.store(p, branch, shared, token, col);
  cudaGridDependencySynchronize();
  flag.waitAndUpdate({static_cast<uint32_t>(ar::round_up(p.numTokens, p.world) *
                                            tokenDim * sizeof(T)),
                      static_cast<uint32_t>(p.numTokens * tokenDim * sizeof(T)),
                      0, 0});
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

template <int World, bool HasShared, bool UseCGA>
void launch(cudaLaunchConfig_t const& config,
            cudaLaunchConfig_t const& scatterConfig, Params const& p,
            bool oneShot) {
  if (oneShot) {
    checkCuda(
        cudaLaunchKernelEx(&config, &oneshot<World, HasShared, UseCGA>, p));
    return;
  }
  checkCuda(cudaLaunchKernelEx(&scatterConfig, &scatter<World, HasShared>, p));
  checkCuda(cudaLaunchKernelEx(&config, &finishTwoshot<HasShared, UseCGA>, p));
}

template <int World>
void launch(cudaLaunchConfig_t const& config,
            cudaLaunchConfig_t const& scatterConfig, Params const& p,
            bool oneShot, bool useCGA) {
  if (p.shared)
    useCGA ? launch<World, true, true>(config, scatterConfig, p, oneShot)
           : launch<World, true, false>(config, scatterConfig, p, oneShot);
  else
    useCGA ? launch<World, false, true>(config, scatterConfig, p, oneShot)
           : launch<World, false, false>(config, scatterConfig, p, oneShot);
}

}  // namespace ergo
}  // namespace vllm

void ergo_allreduce_norm(
    torch::stable::Tensor const& branch,
    std::optional<torch::stable::Tensor> shared,
    std::optional<torch::stable::Tensor> shared_scale,
    torch::stable::Tensor const& post_weight,
    torch::stable::Tensor const& branch_coef,
    torch::stable::Tensor const& residual_coef,
    torch::stable::Tensor const& residual,
    torch::stable::Tensor const& next_weight, double eps,
    torch::stable::Tensor& residual_out, torch::stable::Tensor& next_input,
    std::optional<torch::stable::Tensor> next_q,
    std::optional<torch::stable::Tensor> next_scale,
    std::optional<torch::stable::Tensor> next_scale_swizzled,
    int64_t buffer_ptrs, torch::stable::Tensor& flags, int64_t multicast_ptr,
    int64_t local_ptr, int64_t world, int64_t rank, bool one_shot) {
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
  STD_TORCH_CHECK(next_q.has_value() == next_scale.has_value() &&
                  (next_q.has_value() || !next_scale_swizzled.has_value()));
  if (next_q.has_value()) {
    STD_TORCH_CHECK(
        next_q->scalar_type() == torch::headeronly::ScalarType::Float8_e4m3fn &&
            next_q->is_contiguous() && next_q->numel() == tokens * dim,
        "Ergo all-reduce norm: bad next_q");
    STD_TORCH_CHECK(next_scale->element_size() == 1 &&
                        next_scale->is_contiguous() &&
                        next_scale->numel() == tokens * dim / 32,
                    "Ergo all-reduce norm: bad next_scale");
    p.nextQ = static_cast<uint8_t*>(next_q->data_ptr());
    p.nextScale = static_cast<uint8_t*>(next_scale->data_ptr());
  }
  if (next_scale_swizzled.has_value()) {
    STD_TORCH_CHECK(
        next_scale_swizzled->element_size() == 1 &&
            next_scale_swizzled->is_contiguous() &&
            next_scale_swizzled->numel() >=
                vllm::mnnvl::round_up(tokens, int64_t(128)) * dim / 32,
        "Ergo all-reduce norm: bad next_scale_swizzled");
    p.nextScaleSwizzled =
        static_cast<uint8_t*>(next_scale_swizzled->data_ptr());
  }
  p.inputPtrs = reinterpret_cast<T**>(buffer_ptrs);
  p.mcastPtr = reinterpret_cast<T*>(multicast_ptr);
  p.localPtr = reinterpret_cast<T*>(local_ptr);
  p.flags = static_cast<uint32_t*>(flags.data_ptr());
  p.world = world;
  p.rank = rank;
  p.numTokens = tokens;
  p.dim = dim;
  p.eps = eps;
  if (tokens == 0) return;
  auto [threads, clusters, loads] = vllm::mnnvl::utils::adjustGridConfig(
      tokens, dim, kElts, true, get_device_prop()->multiProcessorCount);
  STD_TORCH_CHECK(loads == 1 && threads * clusters * kElts == dim,
                  "Ergo all-reduce norm: unsupported launch geometry");
  cudaStream_t const stream = get_current_cuda_stream(device);
  cudaLaunchAttribute attrs[2]{};
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim = {1, static_cast<unsigned>(clusters), 1};
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(tokens, clusters);
  config.blockDim = dim3(threads);
  config.stream = stream;
  config.attrs = attrs;
  config.numAttrs = clusters > 1 ? 2 : 1;
  cudaLaunchConfig_t scatterConfig = config;
  scatterConfig.gridDim = dim3(
      tokens,
      vllm::mnnvl::ceil_div((p.shared ? 2 : 1) * dim / kElts, int64_t(128)));
  scatterConfig.blockDim = dim3(128);
  scatterConfig.numAttrs = 1;
  bool const useCGA = clusters > 1;
  switch (world) {
    case 2:
      launch<2>(config, scatterConfig, p, one_shot, useCGA);
      break;
    case 4:
      launch<4>(config, scatterConfig, p, one_shot, useCGA);
      break;
    case 8:
      launch<8>(config, scatterConfig, p, one_shot, useCGA);
      break;
  }
}
