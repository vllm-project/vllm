// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// DeepSeek V4.1 Flash prefill. All peers must agree on the bypass bit.
#include <cuda_runtime.h>
#include <cstdint>

#include "moe_ops.h"
#include "torch_utils.h"

namespace vllm::moe::symm_eplb {
constexpr int M = 240;
constexpr int R = 8, E = 384, K = 16, Local = 50, Cap = 9600, Top = 6;
constexpr int B = 32, Threads = 512, Items = (Cap * Top + B - 1) / B;
static_assert(Cap * Top == 57600 && Cap * Top < (1 << 16));
static_assert(K == (1 << 4) && Items == 1800 && Items < (1 << 12));
static_assert(Threads == 32 * K && B == 2 * K && E + K == R * Local);
static_assert(R * Cap * Top / M + R * Local < (1 << 16));

struct alignas(16) Slot {
  uint16_t rows[R][E];
  uint64_t tags[R];
};

struct Scratch {
  int local_total[E];  // Zero once at allocation, then cleared by reduce_solve.
  uint16_t split_counts[B][K];
  int chunk_n_splits[B], quota[K];
  uint32_t split_list[B][Items];
};
static_assert(2 * sizeof(Slot) == 12416 &&
              sizeof(Scratch) == 58288 * sizeof(int));

struct Input {
  const void* ids;
  const bool* pad;
  const unsigned* cfg;
  int64_t* out;
  Slot* const* peers;
  uint64_t* seq;
  Scratch* ws;
  int64_t stride0, stride1, pad_stride;
  int size, rank;
  bool wide;
};

__device__ int expert(Input in, int i) {
  int row = i / Top;
  if (in.pad[row * in.pad_stride]) return -1;
  int64_t j = row * in.stride0 + (i % Top) * in.stride1;
  int64_t e = in.wide ? static_cast<const int64_t*>(in.ids)[j]
                      : static_cast<const int*>(in.ids)[j];
  return uint64_t(e) < E ? int(e) : -1;
}

__device__ void primary(Input in, int first, int end) {
#pragma unroll 1
  for (int i = first + threadIdx.x; i < end; i += Threads) {
    int e = expert(in, i), dst = -1;
    if (e >= 0) {
      unsigned route = in.cfg[e];
      int k = int(route >> 18) - 1;
      bool right = k >= 0 && (in.cfg[E + k] & (1u << 18));
      dst = (route >> (right ? 9 : 0)) & 511;
    }
    in.out[i] = dst;
  }
}

__global__ void chunk_hist(Input in) {
  int b = blockIdx.x, t = threadIdx.x, width = (in.size + B - 1) / B;
  int first = b * width, end = min(first + width, in.size);
  if (in.cfg[E] >> 24 == 255) return primary(in, first, end);

  __shared__ int counts[E], splits[K], n_splits;
  if (t < E) counts[t] = 0;
  if (t < K) splits[t] = 0;
  if (!t) n_splits = 0;
  __syncthreads();
#pragma unroll 1
  for (int i = first + t; i < end; i += Threads) {
    int e = expert(in, i);
    if (e < 0) {
      in.out[i] = -1;
      continue;
    }
    atomicAdd(&counts[e], 1);
    unsigned route = in.cfg[e];
    int k = int(route >> 18) - 1;
    if (k < 0) {
      in.out[i] = route & 511;
    } else {
      int ord = atomicAdd(&splits[k], 1);
      int pos = atomicAdd(&n_splits, 1);
      in.ws->split_list[b][pos] =
          uint32_t(i) | (uint32_t(k) << 16) | (uint32_t(ord) << 20);
    }
  }
  __syncthreads();
  if (!t) in.ws->chunk_n_splits[b] = n_splits;
  if (t < K) in.ws->split_counts[b][t] = splits[t];
  if (t < E && counts[t]) atomicAdd(&in.ws->local_total[t], counts[t]);
}

struct Solver {
  alignas(16) uint16_t row[E];
  unsigned tiles[R * Local];  // primary in high half, S2 seed in low half
  int base[R], load[R];
  int2 ranks[K];
  int n[K], before[K], local[K], h[K], a[K], b[K], diff[K];
  uint64_t epoch;
  unsigned pairs[K];
};

// Unused pair slots have h=a=b=0 and a sentinel right ID.
template <bool Last>
__device__ __forceinline__ void sweep(Solver& s) {
#pragma unroll 1
  for (int k = 0; k < K; ++k) {
    int x = s.ranks[k].x, y = s.ranks[k].y;
    int lx = s.load[x] - s.a[k], ly = s.load[y] - s.b[k];
    int d = x == y ? 0 : ly - lx, h = s.h[k];
    int a = min(h, max(0, (h + d + 1) >> 1)), b = h - a;
    s.load[x] = lx + a;
    s.load[y] = x == y ? ly - s.a[k] + h : ly + b;
    s.a[k] = a;
    s.b[k] = b;
    if constexpr (Last) s.diff[k] = d;
  }
}

// Warps 1..8 each replace two columns of chunk counts with exclusive prefixes.
__device__ __forceinline__ void scan_splits(Scratch& ws, int w, int lane) {
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    int k = w - 1 + i * (K / 2);
    int count = ws.split_counts[lane][k], sum = count;
#pragma unroll
    for (int d = 1; d < B; d *= 2) {
      int prior = __shfl_up_sync(0xffffffff, sum, d);
      if (lane >= d) sum += prior;
    }
    ws.split_counts[lane][k] = sum - count;
  }
}

__global__ void reduce_solve(Input in) {
  if (in.cfg[E] >> 24 == 255) return;
  __shared__ Solver s;
  int t = threadIdx.x, w = t / 32, lane = t % 32;
  if (t < E) s.row[t] = in.ws->local_total[t];
  if (!t) s.epoch = ++*in.seq;
  __syncthreads();
  uint64_t epoch = s.epoch;
  int slot = epoch & 1;
  constexpr int Vec = E / 8;
  if (t < R * Vec) {
    int v = t % Vec;
    uint4 a = reinterpret_cast<const uint4*>(s.row)[v];
    auto dst = &in.peers[t / Vec][slot].rows[in.rank][8 * v];
    asm volatile("st.relaxed.sys.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst),
                 "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w)
                 : "memory");
  }
  __syncthreads();  // Collect all vector writes before the eight releases.
  Slot& self = in.peers[in.rank][slot];
  if (t < R) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(
                     &in.peers[t][slot].tags[in.rank]),
                 "l"(epoch)
                 : "memory");
    __syncwarp(0xff);
    uint64_t seen;
    do {
      asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                   : "=l"(seen)
                   : "l"(&self.tags[t])
                   : "memory");
    } while (seen != epoch);
  } else if (w) {
    // The row is already staged. Overlap independent work with warp 0's poll.
    int j = t - 32;
    if (j < E) in.ws->local_total[j] = 0;
    if (j < R * Local) s.tiles[j] = 0;
    if (j < K) {
      unsigned pair = in.cfg[E + j];
      s.pairs[j] = pair;
      s.ranks[j] = make_int2((pair & 511) / Local,
                             min(int((pair >> 9) & 511) / Local, R - 1));
      s.n[j] = s.h[j] = s.a[j] = s.b[j] = 0;
    }
    if (w <= K / 2) scan_splits(*in.ws, w, lane);
  }
  __syncthreads();  // All acquires and setup precede ordinary peer row loads.
  if (t < E) {
    int n = 0, before = 0;
#pragma unroll
    for (int r = 0; r < R; ++r) {
      int c = self.rows[r][t];
      n += c;
      before += r < in.rank ? c : 0;
    }
    unsigned route = in.cfg[t];
    int lo = route & 511, k = int(route >> 18) - 1;
    int h = (n + M - 1) / M;
    if (k < 0) {
      s.tiles[lo] = h * 65537u;
    } else {
      int hi = (route >> 9) & 511;
      bool right = s.pairs[k] & (1u << 18);
      int a = (h + 1) >> 1, b = a - (n == (a - 1) * 2 * M + 1);
      s.tiles[lo] = a | (right ? 0 : h << 16);
      s.tiles[hi] = b | (right ? h << 16 : 0);
      s.n[k] = n;
      s.before[k] = before;
      s.local[k] = s.row[t];
      s.h[k] = h;
      s.a[k] = a;
      s.b[k] = b;
    }
  }
  __syncthreads();
  if (w < R) {
    unsigned v = s.tiles[w * Local + lane];
    if (lane + 32 < Local) v += s.tiles[w * Local + lane + 32];
    v = __reduce_add_sync(0xffffffff, v);
    if (!lane) {
      s.base[w] = v >> 16;
      s.load[w] = v & 65535;
    }
  }
  __syncthreads();
  if (t < K) {
    if (!t) {
      sweep<false>(s);
      sweep<true>(s);
    }
    __syncwarp(0xffff);
    int base = __reduce_max_sync(0xffff, t < R ? s.base[t] : 0);
    int peak = __reduce_max_sync(0xffff, t < R ? s.load[t] : 0);
    int n = s.n[t], margin = in.cfg[E] >> 24;
    int quota = 0;
    if (n) {
      int q = min(min(n, M * s.a[t]),
                  max(max(0, n - M * s.b[t]), (n + M * s.diff[t] + 1) >> 1));
      if (margin && base - peak < margin) q = (s.pairs[t] & (1u << 18)) ? 0 : n;
      uint64_t start = uint64_t(s.before[t]) * q;
      quota = int((start + uint64_t(s.local[t]) * q) / n - start / n);
    }
    in.ws->quota[t] = quota;
  }
}

__global__ void chunk_remap(Input in) {
  if (in.cfg[E] >> 24 == 255) return;
  __shared__ unsigned pairs[K];
  __shared__ int quota[K];
  __shared__ uint16_t prefix[K];
  int b = blockIdx.x, t = threadIdx.x;
  if (t < K) {
    pairs[t] = in.cfg[E + t];
    quota[t] = in.ws->quota[t];
    prefix[t] = in.ws->split_counts[b][t];
  }
  __syncthreads();
  int n = in.ws->chunk_n_splits[b];
#pragma unroll 1
  for (int p = t; p < n; p += blockDim.x) {
    uint32_t rec = in.ws->split_list[b][p];
    int i = rec & 65535, k = (rec >> 16) & 15;
    int ord = (rec >> 20) + prefix[k];
    in.out[i] = (pairs[k] >> (ord >= quota[k] ? 9 : 0)) & 511;
  }
}
}  // namespace vllm::moe::symm_eplb

bool eplb_symm_split_check_peers() {
  using namespace vllm::moe::symm_eplb;
  int count, rank;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count != R ||
      cudaGetDevice(&rank) != cudaSuccess)
    return false;
  for (int peer = 0; peer < R; ++peer) {
    if (peer == rank) continue;
    int supported;
    auto status = cudaDeviceGetP2PAttribute(
        &supported, cudaDevP2PAttrNativeAtomicSupported, rank, peer);
    if (status != cudaSuccess || !supported) return false;
  }
  return true;
}

void eplb_symm_split_dispatch(torch::stable::Tensor ids,
                              torch::stable::Tensor is_padding,
                              torch::stable::Tensor cfg,
                              torch::stable::Tensor out_ids,
                              torch::stable::Tensor peers,
                              torch::stable::Tensor seq,
                              torch::stable::Tensor scratch, int64_t ep_rank) {
  using torch::headeronly::ScalarType;
  using namespace vllm::moe::symm_eplb;
  const auto device = ids.device();
  const bool wide = ids.scalar_type() == ScalarType::Long;
  STD_TORCH_CHECK(device.is_cuda() && ep_rank >= 0 && ep_rank < R &&
                      ids.get_device_index() == ep_rank && ids.dim() == 2 &&
                      ids.size(0) <= Cap && ids.size(1) == Top &&
                      (wide || ids.scalar_type() == ScalarType::Int) &&
                      ids.sizes() == out_ids.sizes() &&
                      is_padding.device() == device && is_padding.dim() == 1 &&
                      is_padding.numel() == ids.size(0),
                  "Expected EP8 CUDA IDs [tokens, 6] and padding [tokens]");
  STD_TORCH_CHECK(cfg.numel() == E + K && peers.numel() == R &&
                      seq.numel() == 1 &&
                      scratch.numel() == sizeof(Scratch) / sizeof(int),
                  "Invalid EP8 split dispatch workspace");
  for (const auto* tensor : {&cfg, &out_ids, &peers, &seq, &scratch}) {
    STD_TORCH_CHECK(tensor->device() == device && tensor->is_contiguous(),
                    "Expected contiguous workspace on the input device");
  }

  const torch::stable::accelerator::DeviceGuard guard(ids.get_device_index());
  Input in{ids.const_data_ptr(),
           is_padding.const_data_ptr<bool>(),
           reinterpret_cast<const unsigned*>(cfg.const_data_ptr<int>()),
           out_ids.mutable_data_ptr<int64_t>(),
           reinterpret_cast<Slot* const*>(peers.const_data_ptr<int64_t>()),
           seq.mutable_data_ptr<uint64_t>(),
           reinterpret_cast<Scratch*>(scratch.mutable_data_ptr<int>()),
           ids.stride(0),
           ids.stride(1),
           is_padding.stride(0),
           int(ids.numel()),
           int(ep_rank),
           wide};
  auto stream = get_current_cuda_stream(ids.get_device_index());
  chunk_hist<<<B, Threads, 0, stream>>>(in);
  reduce_solve<<<1, Threads, 0, stream>>>(in);
  chunk_remap<<<B, 256, 0, stream>>>(in);
  STD_CUDA_CHECK(cudaGetLastError());
}
