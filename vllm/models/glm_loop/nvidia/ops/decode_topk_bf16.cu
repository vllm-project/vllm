// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// GLM-5.4 indexer decode top-k on BF16 logits (decode_topk_bf16.py explains
// the algorithm and the output contract).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>

namespace cg = cooperative_groups;

#ifdef GLM_DTK_DISPATCH
  // cooperative_topk's device code (csrc/attention/dsa/topk), for its body.
  #include "cooperative_topk.cuh"
namespace ct = vllm::cooperative;
#endif

namespace glm_dtk {

constexpr int BINS = 256;
constexpr int COPIES = 8;  // histogram copies a CTA: lane l counts into l % 8

struct Shared {
  uint32_t hist[COPIES][BINS];
  uint32_t total[2][BINS];  // cluster totals (CTA 0's are the cluster's)
  uint32_t scan[2][32];
  uint32_t sel[4];           // bin, remain
  unsigned long long slots;  // CTA 0: (gt, eq) reserved so far, packed
  unsigned long long base;   // this CTA's first (gt, eq) slots
};

__device__ __forceinline__ uint32_t key_of(uint32_t bits) {
  // Order-preserving key of BF16 bits; NaNs outside the numbers.
  return bits ^ (0x8000u | ((0u - (bits >> 15)) & 0x7FFFu));
}

__device__ __forceinline__ uint32_t elem_key(const uint4& v, int e) {
  const uint32_t w = e < 2 ? v.x : e < 4 ? v.y : e < 6 ? v.z : v.w;
  return key_of((w >> (16 * (e & 1))) & 0xFFFFu);
}

__device__ __forceinline__ void st_out(int32_t* p, int32_t v) {
  asm volatile("st.global.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// Warp 0: the bin of `h` (descending) holding the q-th largest entry, and q
// minus the entries in the bins above it.
__device__ __forceinline__ void select_bin(const uint32_t* h, uint32_t q,
                                           uint32_t* sel, int lane) {
  uint32_t c[8];
  uint32_t local = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    c[i] = h[BINS - 1 - 8 * lane - i];
    local += c[i];
  }
  uint32_t inc = local;
#pragma unroll
  for (int s = 1; s < 32; s <<= 1) {
    const uint32_t o = __shfl_up_sync(0xffffffffu, inc, s);
    if (lane >= s) inc += o;
  }
  uint32_t above = inc - local;
  if (above < q && inc >= q) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (above < q && above + c[i] >= q) {
        sel[0] = BINS - 1 - 8 * lane - i;
        sel[1] = q - above;
      }
      above += c[i];
    }
  }
}

// Exclusive block scan of (a, b) over the threads; also the totals.
template <int THREADS>
__device__ __forceinline__ void scan2(uint32_t a, uint32_t b, uint32_t& ea,
                                      uint32_t& eb, uint32_t& ta, uint32_t& tb,
                                      Shared& sh) {
  constexpr int WARPS = THREADS / 32;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  uint32_t ia = a, ib = b;
#pragma unroll
  for (int s = 1; s < 32; s <<= 1) {
    const uint32_t oa = __shfl_up_sync(0xffffffffu, ia, s);
    const uint32_t ob = __shfl_up_sync(0xffffffffu, ib, s);
    if (lane >= s) {
      ia += oa;
      ib += ob;
    }
  }
  if (lane == 31) {
    sh.scan[0][warp] = ia;
    sh.scan[1][warp] = ib;
  }
  __syncthreads();
  uint32_t wa = 0, wb = 0, sa = 0, sb = 0;
#pragma unroll
  for (int w = 0; w < WARPS; ++w) {
    const uint32_t xa = sh.scan[0][w], xb = sh.scan[1][w];
    if (w < warp) {
      wa += xa;
      wb += xb;
    }
    sa += xa;
    sb += xb;
  }
  ea = wa + ia - a;
  eb = wb + ib - b;
  ta = sa;
  tb = sb;
}

// Row `row` of `n` logits on the CLUSTER CTAs of a cluster (this one is
// `rank`); rows of at most `short_n` logits on CTA 0 alone (the others exit).
template <int THREADS, int VPT, int CLUSTER>
__device__ __forceinline__ void topk_row(
    Shared& sh, const __nv_bfloat16* __restrict__ logits, int64_t row_stride,
    int32_t* __restrict__ out, int64_t out_stride, int row, int rank, int n,
    int k, int short_n) {
  const int tid = threadIdx.x, lane = tid & 31;
  int32_t* orow = out + (int64_t)row * out_stride;

  if (n <= k) {
    if (rank == 0) {
      for (int i = tid; i < k; i += THREADS) st_out(orow + i, i < n ? i : -1);
    }
    return;
  }
  const bool alone = n <= short_n || CLUSTER == 1;
  if (alone && rank != 0) return;
  const int parts = alone ? 1 : CLUSTER;
  // Chunks start on a 16-byte vector.
  const int chunk = ((n + parts - 1) / parts + 7) / 8 * 8;
  const int start = alone ? 0 : rank * chunk;
  const int length = max(min(n - start, chunk), 0);
  const __nv_bfloat16* base = logits + (int64_t)row * row_stride + start;

  for (int i = tid; i < COPIES * BINS; i += THREADS) (&sh.hist[0][0])[i] = 0;
  if (tid < BINS) {
    sh.total[0][tid] = 0;
    sh.total[1][tid] = 0;
  }
  if (tid == 0) sh.slots = 0;
  uint4 vec[VPT];
#pragma unroll
  for (int j = 0; j < VPT; ++j) {
    const int first = (j * THREADS + tid) * 8;
    vec[j] = first < length
                 ? __ldg(reinterpret_cast<const uint4*>(base + first))
                 : make_uint4(0, 0, 0, 0);
  }
  cg::cluster_group cluster = cg::this_cluster();
  if (!alone)
    cluster.sync();  // every CTA's totals are zero
  else
    __syncthreads();

  uint32_t* mine = sh.hist[lane & (COPIES - 1)];
  uint32_t high = 0, remain = (uint32_t)k;
#pragma unroll
  for (int level = 0; level < 2; ++level) {
#pragma unroll
    for (int j = 0; j < VPT; ++j) {
      const int first = (j * THREADS + tid) * 8;
      if (first < length) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const uint32_t key = elem_key(vec[j], e);
          if (first + e < length) {
            if (level == 0) {
              atomicAdd(&mine[key >> 8], 1u);
            } else if ((key >> 8) == high) {
              atomicAdd(&mine[key & 0xFFu], 1u);
            }
          }
        }
      }
    }
    __syncthreads();
    uint32_t* target =
        alone ? sh.total[level] : cluster.map_shared_rank(sh.total[level], 0);
    if (tid < BINS) {
      uint32_t c = 0;
#pragma unroll
      for (int i = 0; i < COPIES; ++i) {
        c += sh.hist[i][tid];
        sh.hist[i][tid] = 0;
      }
      if (c) atomicAdd(&target[tid], c);
    }
    if (!alone)
      cluster.sync();
    else
      __syncthreads();
    if (!alone && rank != 0 && tid < BINS) sh.total[level][tid] = target[tid];
    __syncthreads();
    if (tid < 32) select_bin(sh.total[level], remain, sh.sel, lane);
    __syncthreads();
    high = level == 0 ? sh.sel[0] : ((high << 8) | sh.sel[0]);
    remain = sh.sel[1];
    __syncthreads();
  }
  const uint32_t tau = high;
  const uint32_t need = remain;  // keys equal to tau to take

  // This thread's keys above and equal to tau; slots by a CTA scan and, in a
  // cluster, one reservation at CTA 0.
  uint32_t gt = 0, eq = 0;
#pragma unroll
  for (int j = 0; j < VPT; ++j) {
    const int first = (j * THREADS + tid) * 8;
    if (first < length) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const uint32_t key = elem_key(vec[j], e);
        if (first + e < length) {
          gt += key > tau;
          eq += key == tau;
        }
      }
    }
  }
  uint32_t sgt, seq, tgt, teq;
  scan2<THREADS>(gt, eq, sgt, seq, tgt, teq, sh);
  if (!alone) {
    if (tid == 0) {
      unsigned long long* slots = cluster.map_shared_rank(&sh.slots, 0);
      sh.base = atomicAdd(
          slots, (unsigned long long)tgt | ((unsigned long long)teq << 32));
    }
    __syncthreads();
    sgt += (uint32_t)(sh.base & 0xffffffffull);
    seq += (uint32_t)(sh.base >> 32);
  }
  const uint32_t above = (uint32_t)k - need;
  if (gt | eq) {
#pragma unroll
    for (int j = 0; j < VPT; ++j) {
      const int first = (j * THREADS + tid) * 8;
      if (first < length) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const uint32_t key = elem_key(vec[j], e);
          if (first + e < length) {
            const int32_t index = start + first + e;
            if (key > tau) st_out(orow + sgt++, index);
            if (key == tau) {
              if (seq < need) st_out(orow + above + seq, index);
              ++seq;
            }
          }
        }
      }
    }
  }
  // CTA 0's shared memory lives until every peer is done with it.
  if (!alone) cluster.sync();
}

// One row a cluster of CLUSTER CTAs along x.
template <int THREADS, int VPT, int CLUSTER>
__global__ void __launch_bounds__(THREADS)
    topk_kernel(const __nv_bfloat16* __restrict__ logits, int64_t row_stride,
                const int32_t* __restrict__ lengths, int32_t* __restrict__ out,
                int64_t out_stride, int width, int k, int short_n) {
  const int row = blockIdx.x / CLUSTER;
  const int rank = (int)(blockIdx.x % CLUSTER);
  const int n = max(min(lengths[row], width), 0);
  __shared__ Shared sh;
  topk_row<THREADS, VPT, CLUSTER>(sh, logits, row_stride, out, out_stride, row,
                                  rank, n, k, short_n);
}

#ifdef GLM_DTK_DISPATCH
// Per row, on the device: rows of [lo, hi) logits on topk_row (512 of the
// 1024 threads; its shared state in the dynamic shared memory the other
// branch uses), the others on cooperative_topk's own body, in one launch with
// cooperative_topk's shape (a cluster of CS CTAs of 1024 threads along y, its
// dynamic shared memory). The choice reads only the row's length, so it is
// the same on every rank and in every replay of a captured graph whatever the
// lengths are then; every CTA of a row's cluster takes the same branch.
constexpr int DISPATCH_ROW_THREADS = 512;

template <uint32_t CS, int VPT>
__global__ void __launch_bounds__(ct::hist4096::kBlockSize, 1)
    __cluster_dims__(1, CS, 1)
        dispatch_kernel(ct::CooperativeTopKParams<2048, __nv_bfloat16> params,
                        int64_t out_stride, int width, int lo, int hi) {
  const int row = blockIdx.x, rank = blockIdx.y;
  const int len = params.lengths[row];
  const int n = max(min(len, width), 0);
  if (n > 2048 && n >= lo && n < hi) {
    // Exited threads leave the CTA and cluster barriers.
    if (threadIdx.x >= DISPATCH_ROW_THREADS) return;
    extern __shared__ __align__(128) uint8_t dyn[];
    topk_row<DISPATCH_ROW_THREADS, VPT, CS>(
        *reinterpret_cast<Shared*>(dyn), params.input, (int64_t)params.stride,
        params.output, out_stride, row, rank, n, 2048, 0);
  } else {
    ct::cooperative_topk_body<2048, CS, __nv_bfloat16>(params);
  }
}
#endif

template <int THREADS, int VPT, int CLUSTER>
void launch(const torch::Tensor& logits, const torch::Tensor& lengths,
            const torch::Tensor& out, int64_t k, int64_t short_n, int rows,
            cudaStream_t stream) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(rows * CLUSTER);
  cfg.blockDim = dim3(THREADS);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = CLUSTER;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  auto* kernel = topk_kernel<THREADS, VPT, CLUSTER>;
  if (CLUSTER > 8) {
    // Once a kernel (and device: the extension serves one device a process).
    static const bool allowed =
        cudaFuncSetAttribute(kernel,
                             cudaFuncAttributeNonPortableClusterSizeAllowed,
                             1) == cudaSuccess;
    TORCH_CHECK(allowed, "decode_topk_bf16: no cluster of 16 CTAs");
  }
  const cudaError_t err = cudaLaunchKernelEx(
      &cfg, kernel, reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr()),
      (int64_t)logits.stride(0), lengths.data_ptr<int32_t>(),
      out.data_ptr<int32_t>(), (int64_t)out.stride(0), (int)logits.size(1),
      (int)k, (int)short_n);
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

// Vectors a thread for rows of `width` over `cluster` CTAs of `threads`.
int vpt_for(int64_t width, int cluster, int threads) {
  const int64_t per = (width + cluster - 1) / cluster;
  return (int)((per + 8LL * threads - 1) / (8LL * threads));
}

#define GLM_DTK_VPT(cl, th, ...)                            \
  switch (vpt_for(width, cl, th)) {                         \
    case 1:                                                 \
      launch<th, 1, cl>(__VA_ARGS__);                       \
      break;                                                \
    case 2:                                                 \
      launch<th, 2, cl>(__VA_ARGS__);                       \
      break;                                                \
    case 3:                                                 \
      launch<th, 3, cl>(__VA_ARGS__);                       \
      break;                                                \
    case 4:                                                 \
      launch<th, 4, cl>(__VA_ARGS__);                       \
      break;                                                \
    case 5:                                                 \
      launch<th, 5, cl>(__VA_ARGS__);                       \
      break;                                                \
    case 6:                                                 \
      launch<th, 6, cl>(__VA_ARGS__);                       \
      break;                                                \
    case 7:                                                 \
      launch<th, 7, cl>(__VA_ARGS__);                       \
      break;                                                \
    case 8:                                                 \
      launch<th, 8, cl>(__VA_ARGS__);                       \
      break;                                                \
    default:                                                \
      TORCH_CHECK(false, "decode_topk_bf16: row too wide"); \
  }

void topk(const torch::Tensor& logits, const torch::Tensor& lengths,
          const torch::Tensor& out, int64_t k, int64_t cluster, int64_t threads,
          int64_t short_n) {
  TORCH_CHECK(logits.scalar_type() == torch::kBFloat16 &&
              logits.stride(1) == 1);
  TORCH_CHECK(logits.stride(0) % 8 == 0 &&
              logits.data_ptr<at::BFloat16>() != nullptr);
  TORCH_CHECK(lengths.scalar_type() == torch::kInt32 &&
              lengths.is_contiguous());
  TORCH_CHECK(out.scalar_type() == torch::kInt32 && out.stride(1) == 1);
  const int rows = (int)logits.size(0);
  if (rows == 0) return;
  const int64_t width = logits.size(1);
  const at::cuda::CUDAGuard guard(logits.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(threads == 512, "decode_topk_bf16: 512 threads a CTA");
  if (cluster == 16) {
    GLM_DTK_VPT(16, 512, logits, lengths, out, k, short_n, rows, stream);
  } else if (cluster == 8) {
    GLM_DTK_VPT(8, 512, logits, lengths, out, k, short_n, rows, stream);
  } else {
    TORCH_CHECK(false, "decode_topk_bf16: clusters of 8 or 16 CTAs");
  }
}

#ifdef GLM_DTK_DISPATCH
template <uint32_t CS, int VPT>
void launch_dispatch(ct::CooperativeTopKParams<2048, __nv_bfloat16>& params,
                     int64_t out_stride, int width, int lo, int hi, int rows,
                     cudaStream_t stream) {
  auto* kernel = dispatch_kernel<CS, VPT>;
  constexpr size_t smem = ct::kSmemSize8<__nv_bfloat16>;
  static const bool configured = [&] {
    bool ok = true;
    if (CS > 8)
      ok &= cudaFuncSetAttribute(kernel,
                                 cudaFuncAttributeNonPortableClusterSizeAllowed,
                                 1) == cudaSuccess;
    ok &= cudaFuncSetAttribute(kernel,
                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                               (int)smem) == cudaSuccess;
    return ok;
  }();
  TORCH_CHECK(configured, "decode_topk_bf16: dispatch kernel attributes");
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(rows, CS);
  cfg.blockDim = dim3(ct::hist4096::kBlockSize);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  const cudaError_t err =
      cudaLaunchKernelEx(&cfg, kernel, params, out_stride, width, lo, hi);
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}

// `logits` rows of [lo, hi) logits on topk_row, the others as cooperative_topk
// (k = 2048, clusters of 16 CTAs up to 4 rows, else 8, as cooperative_topk).
void dispatch(const torch::Tensor& logits, const torch::Tensor& lengths,
              const torch::Tensor& out, const torch::Tensor& workspace,
              int64_t lo, int64_t hi) {
  TORCH_CHECK(logits.scalar_type() == torch::kBFloat16 &&
              logits.stride(1) == 1);
  TORCH_CHECK(logits.stride(0) % 8 == 0);
  TORCH_CHECK(lengths.scalar_type() == torch::kInt32 &&
              lengths.is_contiguous());
  TORCH_CHECK(out.scalar_type() == torch::kInt32 && out.stride(1) == 1 &&
              out.stride(0) == 2048 && out.size(1) >= 2048);
  TORCH_CHECK(workspace.scalar_type() == torch::kUInt8);
  const int rows = (int)logits.size(0);
  TORCH_CHECK(rows >= 1 && rows <= 8);
  TORCH_CHECK(workspace.numel() >= (int64_t)rows * ct::kCoarseTieCapacity *
                                       (int64_t)sizeof(ct::hist4096::Tie));
  const at::cuda::CUDAGuard guard(logits.device());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  ct::CooperativeTopKParams<2048, __nv_bfloat16> params;
  params.input = reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr());
  params.output = out.data_ptr<int32_t>();
  params.lengths = lengths.data_ptr<int32_t>();
  params.num_rows = (uint32_t)rows;
  params.stride = (uint32_t)logits.stride(0);
  params.tie_ws = reinterpret_cast<ct::hist4096::Tie*>(workspace.data_ptr());
  const int64_t width = logits.size(1);
  const int cs = rows <= 4 ? 16 : 8;
  const int per = (int)((width + cs - 1) / cs);
  const int vpt =
      (per + 8 * DISPATCH_ROW_THREADS - 1) / (8 * DISPATCH_ROW_THREADS);
  static_assert(sizeof(Shared) <= ct::kSmemSize8<__nv_bfloat16>);
  const int w = (int)width;
  #define GLM_DTK_DISPATCH_VPT(CS_)                                     \
    switch (vpt) {                                                      \
      case 1:                                                           \
        launch_dispatch<CS_, 1>(params, out.stride(0), w, lo, hi, rows, \
                                stream);                                \
        break;                                                          \
      case 2:                                                           \
        launch_dispatch<CS_, 2>(params, out.stride(0), w, lo, hi, rows, \
                                stream);                                \
        break;                                                          \
      case 3:                                                           \
        launch_dispatch<CS_, 3>(params, out.stride(0), w, lo, hi, rows, \
                                stream);                                \
        break;                                                          \
      case 4:                                                           \
        launch_dispatch<CS_, 4>(params, out.stride(0), w, lo, hi, rows, \
                                stream);                                \
        break;                                                          \
      case 5:                                                           \
        launch_dispatch<CS_, 5>(params, out.stride(0), w, lo, hi, rows, \
                                stream);                                \
        break;                                                          \
      default:                                                          \
        TORCH_CHECK(false, "decode_topk_bf16: row too wide");           \
    }
  if (cs == 16) {
    GLM_DTK_DISPATCH_VPT(16);
  } else {
    GLM_DTK_DISPATCH_VPT(8);
  }
}
#endif

}  // namespace glm_dtk

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("topk", &glm_dtk::topk);
#ifdef GLM_DTK_DISPATCH
  m.def("dispatch", &glm_dtk::dispatch);
#endif
}
