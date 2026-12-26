// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <cuda_bf16.h>
#include <cute/tensor.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cutlass/arch/reg_reconfig.h>
#include <cutlass/pipeline/sm90_pipeline.hpp>

namespace vllm::sm90_gate_up {
using namespace cute;
using Fp8 = cutlass::float_e4m3_t;
using Bf16 = cutlass::bfloat16_t;
using InputLayout = decltype(tile_to_shape(GMMA::Layout_K_SW128_Atom<Fp8>{},
                                           Shape<_128, _128, _4>{}));
using Mma = decltype(make_tiled_mma(SM90_64x128x32_F32E4M3E4M3_SS_TN<>{},
                                    cute::Layout<Shape<_2, _1, _1>>{}));
struct Tile {
  int m, n;
};

// D=4096: exactly 32 quantization groups. Keep both N128 accumulators in
// registers, and give each math WG its own 64x128 BF16 output tile.
struct StreamStorage {
  alignas(1024) Fp8 x[4][128 * 128];
  alignas(1024) Fp8 w[2][4][128 * 128];
  alignas(128) float sx[4][128], sg[2][32], su[2][32];
  cutlass::arch::ClusterTransactionBarrier full[4];
  cutlass::arch::ClusterBarrier empty[4];
  alignas(1024) Bf16 h[2][64 * 128];
};
static_assert(sizeof(StreamStorage) <= 227 * 1024);

template <class Part, size_t... I>
CUTE_DEVICE void mma(uint64_t const& a_desc, uint64_t const& b_desc, Part& part,
                     bool accumulate, cute::index_sequence<I...>) {
  SM90::GMMA::MMA_64x128x32_F32E4M3E4M3_SS_TN<>::fma(
      a_desc, b_desc, part(I)...,
      accumulate ? GMMA::ScaleOut::One : GMMA::ScaleOut::Zero);
}

CUTE_DEVICE float load_scale(float const* ptr) {
  float value;
  asm volatile("ld.shared.f32 %0, [%1];"
               : "=f"(value)
               : "l"(__cvta_generic_to_shared(ptr)));
  return value;
}

// After clamp, -g*log2(e) >= -14.43, so ex2 has no tiny-result path.
__device__ __forceinline__ float silu(float g) {
  float e;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(-1.4426950408889634f * g));
  return __fdividef(g, 1.f + e);
}

template <bool RoundSilu>
__device__ __forceinline__ uint32_t swiglu_pair(float a, float b, float c,
                                                float d) {
  const auto hi = __float2bfloat162_rn(10.f);
  const auto lo = __float2bfloat162_rn(-10.f);
  float2 g = __bfloat1622float2(__hmin2(__floats2bfloat162_rn(a, b), hi));
  auto u = __hmax2(__hmin2(__floats2bfloat162_rn(c, d), hi), lo);
  // Both backends see BF16 projections. The CUDA activation rounds SiLU
  // to BF16 before multiplication. Inductor keeps that intermediate in FP32.
  __nv_bfloat162 h;
  if constexpr (RoundSilu) {
    h = __hmul2(__floats2bfloat162_rn(silu(g.x), silu(g.y)), u);
  } else {
    float2 uf = __bfloat1622float2(u);
    h = __floats2bfloat162_rn(silu(g.x) * uf.x, silu(g.y) * uf.y);
  }
  return __bfloat16_as_ushort(h.x) |
         (uint32_t(__bfloat16_as_ushort(h.y)) << 16);
}

// One producer warp and two math warpgroups. Each X tile feeds both GEMMs.
// The two projections share a TMA descriptor for the stacked [2N, K] weight.
template <bool RoundSilu>
__global__ __launch_bounds__(384) void gate_up_kernel(
    int m, int n_cols, const float* weight_scale,
    __grid_constant__ const CUtensorMap tx,
    __grid_constant__ const CUtensorMap tw,
    __grid_constant__ const CUtensorMap ts,
    __grid_constant__ const CUtensorMap oh) {
  extern __shared__ __align__(1024) unsigned char buf[];
  // Each CTA restarts k at zero on every task. A full pass advances
  // each stage through eight phases, returning to its initial parity.
  auto& sm = *reinterpret_cast<StreamStorage*>(buf);
  const int wg = __shfl_sync(0xffffffff, int(threadIdx.x) / 128, 0);
  const int tid = threadIdx.x % 128;
  const int mm = (m + 127) / 128, nn = n_cols / 128, nt = mm * nn;
  // Group up to 16 adjacent M tiles on each weight tile. The largest
  // such power of two dividing mm gives equal-size groups even for ragged M.
  const int shift = min(__ffs(mm) - 1, 4);
  auto coord_of = [&](int t) {
    const int row = t & ((1 << shift) - 1);
    const unsigned col = unsigned(t) >> shift;
    const unsigned group = col / unsigned(nn);
    return Tile{int(group << shift) + row, int(col - group * nn)};
  };
  if (threadIdx.x == 256) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      sm.full[s].init(1);
      sm.empty[s].init(256);
    }
    cutlass::arch::fence_barrier_init();
  }
  __syncthreads();
  if (wg == 2) {
    cutlass::arch::warpgroup_reg_dealloc<40>();
    if (tid >= 32 || !elect_one_sync()) return;
    constexpr uint64_t hint = uint64_t(TMA::CacheHintSm90::EVICT_NORMAL);
    int bank = 0;
    for (int t = blockIdx.x; t < nt; t += gridDim.x, bank ^= 1) {
      auto tile = coord_of(t);
#pragma unroll 4
      for (int k = 0; k < 32; ++k) {
        int s = k % 4;
        sm.empty[s].wait(((k / 4) & 1) ^ 1);
        auto* bar = reinterpret_cast<uint64_t*>(&sm.full[s]);
        // One full phase for X, Gate, Up and SX. At k=0 it also covers
        // both 128-byte scale rows. A bank is reused two tasks later:
        // even four stages of producer lookahead cannot reach live data.
        if (k == 0) {
          SM90_BULK_COPY_G2S::copy(weight_scale + tile.n * 32, bar, sm.sg[bank],
                                   128);
          SM90_BULK_COPY_G2S::copy(weight_scale + (nn + tile.n) * 32, bar,
                                   sm.su[bank], 128);
        }
        SM90_TMA_LOAD_2D::copy(&tx, bar, hint, sm.x[s], k * 128, tile.m * 128);
        SM90_TMA_LOAD_2D::copy(&tw, bar, hint, sm.w[0][s], k * 128,
                               tile.n * 128);
        SM90_TMA_LOAD_2D::copy(&tw, bar, hint, sm.w[1][s], k * 128,
                               n_cols + tile.n * 128);
        SM90_TMA_LOAD_2D::copy(&ts, bar, hint, sm.sx[s], tile.m * 128, k);
        sm.full[s].arrive_and_expect_tx(3 * 16384 + 512 + (k == 0 ? 256 : 0));
      }
    }
    return;
  }

  cutlass::arch::warpgroup_reg_alloc<232>();
  auto thr = Mma{}.get_slice(threadIdx.x);
  auto a_layout = make_tensor(make_smem_ptr(&sm.x[0][0]), InputLayout{});
  auto b_layout = make_tensor(make_smem_ptr(&sm.w[0][0][0]), InputLayout{});
  auto da = thr.make_fragment_A(thr.partition_A(a_layout)).data().desc_;
  auto db = thr.make_fragment_B(thr.partition_B(b_layout)).data().desc_;
  const auto ax = __shfl_sync(0xffffffff, da.reg32_[0], 0);
  const auto bg = __shfl_sync(0xffffffff, db.reg32_[0], 0);
  da.reg32_[1] = __shfl_sync(0xffffffff, da.reg32_[1], 0);
  db.reg32_[1] = __shfl_sync(0xffffffff, db.reg32_[1], 0);
  auto coord = thr.partition_C(make_identity_tensor(Shape<_128, _128>{}));
  auto part = thr.make_fragment_C(coord);
  static_assert(size(part) == 64);
  auto gate = thr.make_fragment_C(coord), up = thr.make_fragment_C(coord);
  int bank = 0;
  for (int t = blockIdx.x; t < nt; t += gridDim.x, bank ^= 1) {
    clear(gate);
    clear(up);
#pragma unroll 2
    for (int k = 0; k < 32; ++k) {
      const int s = k % 4;
      sm.full[s].wait((k / 4) & 1);
      const float x0 = load_scale(&sm.sx[s][get<0>(coord(0))]);
      const float x1 = load_scale(&sm.sx[s][get<0>(coord(2))]);
      const float g = load_scale(&sm.sg[bank][k]);
      const float u = load_scale(&sm.su[bank][k]);
#pragma unroll
      for (int n = 0; n < 2; ++n) {
        warpgroup_fence_operand(part);
        warpgroup_arrive();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          // WGMMA descriptors use 16-byte units. One stage is 16 KiB,
          // one K32 step is 32 bytes and Up follows four Gate stages.
          da.reg32_[0] = ax + s * 1024 + j * 2;
          db.reg32_[0] = bg + (n * 4 + s) * 1024 + j * 2;
          mma(da, db, part, j != 0, cute::make_index_sequence<64>{});
        }
        warpgroup_commit_batch();
        warpgroup_wait<0>();
        warpgroup_fence_operand(part);
        if (n == 1) sm.empty[s].arrive();
        float s0 = x0 * (n ? u : g), s1 = x1 * (n ? u : g);
        auto& acc = n ? up : gate;
#pragma unroll
        for (int i = 0; i < 64; ++i)
          acc(i) = fmaf(part(i), (i & 2) ? s1 : s0, acc(i));
      }
    }
    // Only the issuing lanes wait on the previous store. Their WG must
    // observe source release before writing the same shared tile again.
    if (tid < 2) tma_store_wait<0>();
    cutlass::arch::NamedBarrier::sync(128, wg);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      int j = 4 * i;
      uint32_t h0 =
          swiglu_pair<RoundSilu>(gate(j), gate(j + 1), up(j), up(j + 1));
      uint32_t h1 = swiglu_pair<RoundSilu>(gate(j + 2), gate(j + 3), up(j + 2),
                                           up(j + 3));
      // STSM.x2 writes two adjacent 8-row matrices. TMA stores two
      // swizzled 64-column boxes per WG, each with a 128-byte row.
      int row = (tid / 32) * 16 + tid % 16;
      int index = (i / 8) * 4096 + row * 64 + ((i % 8) ^ (row % 8)) * 8;
      auto& dst = *reinterpret_cast<cute::uint128_t*>(&sm.h[wg][index]);
      SM90_U32x2_STSM_N::copy(h0, h1, dst);
    }
    tma_store_fence();
    cutlass::arch::NamedBarrier::sync(128, wg);
    if (tid < 2) {
      auto tile = coord_of(t);
      SM90_TMA_STORE_2D::copy(&oh, &sm.h[wg][tid * 4096],
                              tile.n * 128 + tid * 64, tile.m * 128 + wg * 64);
      tma_store_arrive();
    }
    __syncwarp();
  }
  if (tid < 2) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
}

}  // namespace vllm::sm90_gate_up
