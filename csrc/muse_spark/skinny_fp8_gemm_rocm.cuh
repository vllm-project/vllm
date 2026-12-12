// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Skinny FP8 GEMM for gfx950 decode batches (M up to a few hundred rows):
//   Y[M, N] (bf16) = (X[M, K] * xs[M]) @ (W[N, K] * ws[N])^T, X and W FP8 e4m3.
//
// Grid: exactly one workgroup per CU, (N / NT) * SK workgroups; workgroup g
// multiplies weight rows [tile * NT, +NT) by K bytes [split * KT, +KT) with
// tile = (g / 8 / SK) * 8 + g % 8 and split = (g / 8) % SK. Workgroups are
// dispatched to the XCDs round robin (g on XCD g % 8), so the SK splits of a
// tile run on one XCD and hand their partials over in that XCD's L2.
//
// Main loop, per 128-byte K stage: the weight tile (NT rows) and the
// activation slice (MB * 16 rows) are copied global -> LDS with
// `buffer_load ... lds` (16 bytes per lane, the 16-byte chunk index of a row
// XOR-swizzled with (row >> 1) & 7 so that fragment reads hit distinct banks)
// into two rings of SW and SX slots, filled cooperatively by all NWV = WM * WN
// waves. Wave (wm, wn) owns MB / WM row blocks of X and NT / 16 / WN row blocks
// of W for the whole K slice, so there is no cross-wave K reduction. One
// s_barrier per stage publishes a stage and frees the slot read one stage
// earlier; the fragments of stage s + 1 are read while the MFMAs of stage s
// run. The MFMA operands are swapped (A = W, B = X): a lane holds 4 consecutive
// output columns of one row.
//
// SK == 1: scale and store through LDS (16-byte stores). SK > 1: every split
// stores its partial in BF16 in the MFMA lane layout, waits for the stores,
// and takes a ticket (an L2 atomic on the tile's own 128-byte line); the split
// that takes the last ticket adds the SK BF16 partials in split order (its own
// rounded the same way, so the result does not depend on the arrival order),
// scales, stores and resets the ticket for the next call. All splits of a tile
// run on one XCD, so the ticket and the partials stay in that XCD's L2.
//
// The device code is built for gfx950 only; on other targets the kernel traps.

#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

#include <type_traits>

namespace vllm::muse_skinny {

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef float v4f __attribute__((ext_vector_type(4)));
typedef __attribute__((address_space(3))) void* lds_ptr;

// The workspace holds MAX_TILES ticket lines of 128 bytes, then the partials,
// so that calls of any shape can share it.
constexpr int MAX_TILES = 256;

struct Args {
  const uint8_t* x;   // [m, k] FP8
  const float* xs;    // [m]
  const uint8_t* w;   // [n, k] FP8
  const float* ws;    // [n]
  uint16_t* y;        // [m, n] bf16
  uint32_t* tickets;  // SK > 1: one 128-byte line per N tile, zeroed once
  uint32_t* part;     // SK > 1: (N / NT) * SK * MB * NT * 32 bytes
  int m;
  int n;
  int k;
};

#if defined(__gfx950__)

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(const void* p,
                                                       uint32_t bytes) {
  return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), (short)0,
                                           (int)bytes, 0x00020000);
}

// A buffer offset past any resource's size: loads read zeros, no traffic.
constexpr uint32_t OOB = 0x80000000u;

// `p` from the first lane: the buffer resource built from it stays in scalar
// registers instead of being rebuilt per lane in a loop.
template <typename T>
__device__ __forceinline__ T* uniform(T* p) {
  const uint64_t u = reinterpret_cast<uint64_t>(p);
  const uint64_t hi = __builtin_amdgcn_readfirstlane((uint32_t)(u >> 32));
  const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t)u);
  return reinterpret_cast<T*>(hi << 32 | lo);
}

template <int N>
__device__ __forceinline__ void wait_vm() {
  constexpr int n = N < 0 ? 0 : N > 63 ? 63 : N;
  __builtin_amdgcn_s_waitcnt((n & 15) | ((n >> 4) << 14) | (0x7 << 4) |
                             (0xf << 8));
}

__device__ __forceinline__ uint32_t bf16x2(float a, float b) {
  uint32_t u = __builtin_bit_cast(uint32_t, a),
           v = __builtin_bit_cast(uint32_t, b);
  u += 0x7fff + ((u >> 16) & 1);
  v += 0x7fff + ((v >> 16) & 1);
  return (u >> 16) | (v & 0xffff0000u);
}
__device__ __forceinline__ float bf_lo(uint32_t u) {
  return __builtin_bit_cast(float, u << 16);
}
__device__ __forceinline__ float bf_hi(uint32_t u) {
  return __builtin_bit_cast(float, u & 0xffff0000u);
}

template <int I, int N, typename Fn>
__device__ __forceinline__ void static_for(Fn&& fn) {
  if constexpr (I < N) {
    fn(std::integral_constant<int, I>{});
    static_for<I + 1, N>(fn);
  }
}

// Issue order of the two rings (W: prefetch distance SW - 1 stages, X: SX - 1):
// the prologue issues W(0..SW-2) and X(0..SX-2) interleaved by stage, iteration
// j issues W(j + SW - 1) then X(j + SX - 1). allowed(t, j) is the number of
// copies issued after the later of W(t) and X(t) once j iterations have issued
// theirs: waiting for vmcnt <= allowed(t, j) means stage t has landed (copies
// complete in issue order). EX loads issued right after the prologue count
// against the stages the prologue issued.
template <int SW, int SX, int NS, int LW, int LX, int EX = 0>
struct Schedule {
  static constexpr int allowed(int target, int iters) {
    int total = 0, end = 0, extra = 0;
    const int pro = (SW > SX ? SW : SX) - 1;
    for (int t = 0; t < pro; t++) {
      if (t < SW - 1 && t < NS) {
        total += LW;
        if (t == target) end = total, extra = EX;
      }
      if (t < SX - 1 && t < NS) {
        total += LX;
        if (t == target) end = total, extra = EX;
      }
    }
    for (int j = 0; j < iters; j++) {
      const int w = j + SW - 1, x = j + SX - 1;
      if (w < NS) {
        total += LW;
        if (w == target) end = total, extra = 0;
      }
      if (x < NS) {
        total += LX;
        if (x == target) end = total, extra = 0;
      }
    }
    return total - end + extra;
  }
};

// The main loop of a workgroup: acc += X[0 .. MB * 16) @ W[row0 .. row0 + NT)^T
// over the K bytes [k0, k0 + 128 * len), in NS >= len stages (stages past len
// copy nothing and multiply zeros). Wave (wm, wn) holds acc[i][j] =
// C[m][n .. n + 3] with m = (wm * MBW + i) * 16 + lane % 16 and
// n = row0 + (wn * NBW + j) * 16 + 4 * (lane / 16). `after_prologue` runs once
// the prologue's copies are issued and must issue exactly EX loads per lane.
template <int NT, int MB, int SX, int SW, int WM, int WN, int NS, int EX = 0>
struct MainLoop {
  static constexpr int NWV = WM * WN, NB = NT / 16, MBW = MB / WM,
                       NBW = NB / WN;
  static constexpr int WSTG = NT * 128, XSTG = MB * 16 * 128, XOFF = SW * WSTG;
  static constexpr int LDS_BYTES = SW * WSTG + SX * XSTG;
  static constexpr int BW = NT / 8, BX = MB * 16 / 8;  // 1 KB copies per stage
  static constexpr int LW = BW / NWV, LX = BX / NWV;   // per lane per stage
  static_assert(MB % WM == 0 && NB % WN == 0, "tile");
  static_assert(BW % NWV == 0 && BX % NWV == 0, "copies per wave");
  static_assert(SW >= 3 && SX >= 3, "stage s + 1 is read during stage s");
  using Q = Schedule<SW, SX, NS, LW, LX, EX>;

  template <typename AfterPrologue>
  __device__ __forceinline__ static void run(uint8_t* lds, const uint8_t* w,
                                             uint32_t w_bytes, const uint8_t* x,
                                             int m, int k, int row0, int k0,
                                             int len, v4f (&acc)[MBW][NBW],
                                             AfterPrologue&& after_prologue) {
    const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
    const int wm = wave / WN, wn = wave % WN;
    const auto wr = rsrc(w, w_bytes);
    const auto xr = rsrc(x, (uint32_t)m * k);
    // Copy i of a lane fills 1 KB block i * NWV + wave of the stage's slot.
    // Rows past M read zeros (OOB).
    uint32_t wsrc[LW], xsrc[LX];
  #pragma unroll
    for (int i = 0; i < LW; i++) {
      const int c = (i * NWV + wave) * 64 + lane, row = c / 8,
                ch = (c % 8) ^ ((row >> 1) & 7);
      wsrc[i] = (uint32_t)(row0 + row) * k + k0 + ch * 16;
    }
  #pragma unroll
    for (int i = 0; i < LX; i++) {
      const int c = (i * NWV + wave) * 64 + lane, row = c / 8,
                ch = (c % 8) ^ ((row >> 1) & 7);
      xsrc[i] = row < m ? (uint32_t)row * k + k0 + ch * 16 : OOB;
    }
    auto issue_w = [&](int t) {
      uint8_t* st = lds + (t % SW) * WSTG;
  #pragma unroll
      for (int i = 0; i < LW; i++)
        __builtin_amdgcn_raw_ptr_buffer_load_lds(
            wr, (lds_ptr)(st + (i * NWV + wave) * 1024), 16,
            t < len ? wsrc[i] + t * 128 : OOB, 0, 0, 3);
    };
    auto issue_x = [&](int t) {
      uint8_t* st = lds + XOFF + (t % SX) * XSTG;
  #pragma unroll
      for (int i = 0; i < LX; i++)
        __builtin_amdgcn_raw_ptr_buffer_load_lds(
            xr, (lds_ptr)(st + (i * NWV + wave) * 1024), 16,
            t < len && xsrc[i] != OOB ? xsrc[i] + t * 128 : OOB, 0, 0, 0);
    };

    // A fragment is 32 bytes per lane: chunks q and q + 4 of row r16.
    const int r16 = lane % 16, q = lane / 16, sw = (r16 >> 1) & 7;
    const int o0 = r16 * 128 + (q ^ sw) * 16,
              o1 = r16 * 128 + ((q + 4) ^ sw) * 16;
    v8i fw[2][NBW], fx[2][MBW];
    auto read = [&](int t, v8i* w_, v8i* x_) {
      const uint8_t* sw_ = lds + (t % SW) * WSTG + (wn * NBW) * 2048;
      const uint8_t* sx_ = lds + XOFF + (t % SX) * XSTG + (wm * MBW) * 2048;
  #pragma unroll
      for (int j = 0; j < NBW; j++) {
        const v4i lo = *(const v4i*)(sw_ + j * 2048 + o0),
                  hi = *(const v4i*)(sw_ + j * 2048 + o1);
        w_[j] = (v8i){lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
      }
  #pragma unroll
      for (int i = 0; i < MBW; i++) {
        const v4i lo = *(const v4i*)(sx_ + i * 2048 + o0),
                  hi = *(const v4i*)(sx_ + i * 2048 + o1);
        x_[i] = (v8i){lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
      }
    };

  #pragma unroll
    for (int t = 0; t < (SW > SX ? SW : SX) - 1; t++) {
      if (t < SW - 1 && t < NS) issue_w(t);
      if (t < SX - 1 && t < NS) issue_x(t);
    }
    after_prologue();
    wait_vm<Q::allowed(0, 0)>();
    __builtin_amdgcn_s_barrier();
    read(0, fw[0], fx[0]);
    static_for<0, NS>([&](auto sc) {
      constexpr int s = decltype(sc)::value;
      if constexpr (s + 1 < NS) {
        wait_vm<Q::allowed(s + 1, s)>();  // this wave's copies of stage s + 1
        __builtin_amdgcn_s_barrier();     // everyone's; stage s - 1 is free
        if constexpr (s + SW - 1 < NS) issue_w(s + SW - 1);
        if constexpr (s + SX - 1 < NS) issue_x(s + SX - 1);
        read(s + 1, fw[(s + 1) & 1], fx[(s + 1) & 1]);
      }
  #pragma unroll
      for (int i = 0; i < MBW; i++)
  #pragma unroll
        for (int j = 0; j < NBW; j++)
          acc[i][j] = __builtin_amdgcn_mfma_scale_f32_16x16x128_f8f6f4(
              fw[s & 1][j], fx[s & 1][i], acc[i][j], 0, 0, 0, 0, 0, 0);
    });
  }
};

template <int NT, int KT, int MB, int SX, int SW, int SK, int WM, int WN>
__device__ __forceinline__ void gemm(const Args& a) {
  using L = MainLoop<NT, MB, SX, SW, WM, WN, KT / 128>;
  constexpr int NWV = L::NWV, NB = L::NB, MBW = L::MBW, NBW = L::NBW;
  constexpr int F = MB * NB;
  constexpr int RS = NT + 4;  // LDS row stride of the C tile
  constexpr int TILE = SK == 1 ? MB * 16 * RS * 4 : 0;
  constexpr int LDSB = L::LDS_BYTES > TILE ? L::LDS_BYTES : TILE;
  static_assert(KT % 128 == 0 && LDSB <= 163840, "LDS");
  __shared__ __attribute__((aligned(16))) uint8_t lds[LDSB];

  const int tid = threadIdx.x, wave = tid / 64, lane = tid % 64;
  const int wm = wave / WN, wn = wave % WN;
  const int r16 = lane % 16, q = lane / 16;
  const int g = blockIdx.x;
  const int tile = SK > 1 ? (g / 8 / SK) * 8 + g % 8 : g;
  const int split = SK > 1 ? (g / 8) % SK : 0;
  v4f acc[MBW][NBW];
  #pragma unroll
  for (int i = 0; i < MBW; i++)
  #pragma unroll
    for (int j = 0; j < NBW; j++) acc[i][j] = (v4f){0, 0, 0, 0};
  L::run(lds, a.w, (uint32_t)a.n * a.k, a.x, a.m, a.k, tile * NT, split * KT,
         KT / 128, acc, [] {});

  // A lane holds C[m][n .. n + 3] with m = (wm * MBW + i) * 16 + r16 and
  // n = tile * NT + (wn * NBW + j) * 16 + 4 * q.
  __syncthreads();  // every wave is done with the rings
  if constexpr (SK == 1) {
    // Stage the FP32 tile in LDS, then scale and store 8 columns per lane.
    float* red = (float*)lds;
  #pragma unroll
    for (int i = 0; i < MBW; i++)
  #pragma unroll
      for (int j = 0; j < NBW; j++)
        *(v4f*)&red[((wm * MBW + i) * 16 + r16) * RS + (wn * NBW + j) * 16 +
                    4 * q] = acc[i][j];
    __syncthreads();
    constexpr int UPR = NT / 8;
    for (int u = tid; u < a.m * UPR; u += 64 * NWV) {
      const int row = u / UPR, col = tile * NT + (u % UPR) * 8;
      const float* p = red + row * RS + (u % UPR) * 8;
      const float xsc = a.xs[row];
      const v4f lo = *(const v4f*)p * *(const v4f*)&a.ws[col] * xsc;
      const v4f hi = *(const v4f*)(p + 4) * *(const v4f*)&a.ws[col + 4] * xsc;
      *(v4i*)&a.y[(size_t)row * a.n + col] =
          (v4i){(int)bf16x2(lo[0], lo[1]), (int)bf16x2(lo[2], lo[3]),
                (int)bf16x2(hi[0], hi[1]), (int)bf16x2(hi[2], hi[3])};
    }
    return;
  } else {
    // Partials: [tile][split][F fragments][64 lanes] x 8 bytes (4 bf16).
    uint32_t* pt = a.part + (size_t)tile * SK * F * 128;
    auto pidx = [&](int s2, int i, int j) {
      return (uint32_t)(((s2 * F + (wm * MBW + i) * NB + wn * NBW + j) * 64 +
                         lane) *
                        8);
    };
    uint32_t own[MBW][NBW][2];
  #pragma unroll
    for (int i = 0; i < MBW; i++)
  #pragma unroll
      for (int j = 0; j < NBW; j++) {
        own[i][j][0] = bf16x2(acc[i][j][0], acc[i][j][1]);
        own[i][j][1] = bf16x2(acc[i][j][2], acc[i][j][3]);
        *(v2i*)((uint8_t*)pt + pidx(split, i, j)) =
            (v2i){(int)own[i][j][0], (int)own[i][j][1]};
      }
    v4f wsc[NBW];
    float xsc[MBW];
  #pragma unroll
    for (int j = 0; j < NBW; j++)
      wsc[j] = *(const v4f*)&a.ws[tile * NT + (wn * NBW + j) * 16 + 4 * q];
  #pragma unroll
    for (int i = 0; i < MBW; i++) {
      const int row = (wm * MBW + i) * 16 + r16;
      xsc[i] = row < a.m ? a.xs[row] : 0.f;
    }
    // The partial stores must reach the L2 before the ticket.
    wait_vm<0>();
    __syncthreads();
    uint32_t* last = (uint32_t*)lds;  // the rings are no longer read
    if (tid == 0) {
      // Global atomics execute in the L2, which the tile's splits share.
      uint32_t* ticket = a.tickets + tile * 32;
      const uint32_t old = __hip_atomic_fetch_add(ticket, 1u, __ATOMIC_RELAXED,
                                                  __HIP_MEMORY_SCOPE_WORKGROUP);
      *last = old == SK - 1;
      if (old == SK - 1)
        __hip_atomic_store(ticket, 0u, __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_WORKGROUP);
    }
    __syncthreads();
    if (!*last) return;
    // Non-temporal loads miss the CU's L1 (which may hold a stale copy from an
    // earlier call) and are served by the XCD's L2. All are issued before the
    // first is used; the own split's read nothing (OOB).
    const auto prs = rsrc(uniform(pt), SK * F * 512);
    v2i part[SK][MBW][NBW];
  #pragma unroll
    for (int s2 = 0; s2 < SK; s2++)
  #pragma unroll
      for (int i = 0; i < MBW; i++)
  #pragma unroll
        for (int j = 0; j < NBW; j++)
          part[s2][i][j] = __builtin_bit_cast(
              v2i, __builtin_amdgcn_raw_buffer_load_b64(
                       prs, s2 != split ? pidx(s2, i, j) : OOB, 0, 2));
  #pragma unroll
    for (int i = 0; i < MBW; i++)
  #pragma unroll
      for (int j = 0; j < NBW; j++) {
        v4f t = {0, 0, 0, 0};
  #pragma unroll
        for (int s2 = 0; s2 < SK; s2++) {
          const v2i u = s2 != split
                            ? part[s2][i][j]
                            : (v2i){(int)own[i][j][0], (int)own[i][j][1]};
          t += (v4f){bf_lo(u[0]), bf_hi(u[0]), bf_lo(u[1]), bf_hi(u[1])};
        }
        const int row = (wm * MBW + i) * 16 + r16;
        const int col = tile * NT + (wn * NBW + j) * 16 + 4 * q;
        t = t * wsc[j] * xsc[i];
        if (row < a.m)
          *(v2i*)&a.y[(size_t)row * a.n + col] =
              (v2i){(int)bf16x2(t[0], t[1]), (int)bf16x2(t[2], t[3])};
      }
  }
}

#endif  // defined(__gfx950__)

template <int NT, int KT, int MB, int SX, int SW, int SK, int WM, int WN>
__global__ void __launch_bounds__(64 * WM * WN, 1) gemm_kernel(Args a) {
#if defined(__gfx950__)
  gemm<NT, KT, MB, SX, SW, SK, WM, WN>(a);
#else
  __builtin_trap();
#endif
}

}  // namespace vllm::muse_skinny
