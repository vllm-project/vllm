// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Declarations of the SoloSpec fused MoE kernels: their arguments, the sizes
// that follow from a layer shape, the list of the variants and the entry of
// each variant. The kernels are in fused_moe_nvfp4_kernel.cuh. One unit for
// each variant instantiates them (fused_moe_nvfp4_cg<n>.cu), and
// fused_moe_nvfp4_api.cu, which holds the op, only needs this header.

#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace vllm::solospec::moe {

struct Params {
  const __nv_bfloat16* x;  // h [M][ldx]
  long long ldx;
  const int* ids;  // [M][6] (block-shared: row 0 of each block is read)
  const float* w;  // [M][6]
  int rows;        // rows per request block (1..16)
  int nb;          // request blocks
  int ne;  // routed experts (ids are clamped to [0, ne): a padded / garbage id
           // never reads out of bounds)
  const int4* w13;
  const uint8_t* s13;
  const float* g13;
  long long w13_es, s13_es;  // per-expert strides (int4 / B)
  const int4* wsu;
  const uint8_t* ssu;
  const float* gsu;
  const int4* w2;
  const uint8_t* s2;
  const float* g2;
  long long w2_es, s2_es;
  const int4* wsd;
  const uint8_t* ssd;
  const float* gsd;
  __nv_bfloat16* act;  // [nb][928][RP][16] (k-permuted: pos(k) = 4 ((k & 7) >>
                       // 1) + 2 (k >> 3) + (k & 1))
  float* pu;   // up chain partials   [nb * 1856][32][16 CG]   (chain k = 8 *
               // item + c)
  float* pd;   // down chain partials [nb * 2688][32][16 CG]   (chain k = 8 * (8
               // * (42 blk + nt) + part) + c)
  float* pp;   // down part partials P [nb][42][8][S][RP][64]
  int* cnt_u;  // [nb * 232] CTA arrivals per up item that spans CTAs
  int* cnt_d;  // [nb * 336] CTA arrivals per down part item that spans CTAs
  int* cnt_o;  // [nb * 42] part-item completions per down n-tile
  __nv_bfloat16*
      out;  // [M][ldo] routed experts, without the routed scaling factor
  __nv_bfloat16* out_sh;  // [M][ldo] shared expert
  long long ldo;
};

// The sizes that follow from a layer shape: hidden size HIDDEN, TOPK routed
// experts of width WIDTH for each block and one shared expert of width
// 2 WIDTH. The comments give the values for (2688, 6, 1856).
template <int HIDDEN, int TOPK, int WIDTH>
struct Shape {
  static constexpr int NCH = 8;           // chains per item (both phases)
  static constexpr int NT1 = WIDTH / 64;  // routed up N -> 29 n-tiles of 64
  static constexpr int NROUTED1 = TOPK * NT1;  // 174
  // up items per block: 6 x 29 routed + 58 shared = 232
  static constexpr int IPB1 = NROUTED1 + 2 * NT1;
  static constexpr int KT2 = WIDTH / 16;   // down K per part -> 116 k-tiles
  static constexpr int NT2 = HIDDEN / 64;  // down N -> 42 n-tiles of 64
  static constexpr int NPART = TOPK + 2;   // 6 routed slots + 2 shared K halves
  static constexpr int KTA = NPART * KT2;  // act k-tiles per row (14848 / 16)
  static constexpr int CH1_TILES = HIDDEN / 16 / NCH;  // up chain length
  // int4 / byte strides of the Marlin layouts
  // int4 per k-tile row of a routed w13 matrix (3712 int32 / 4)
  static constexpr int W13_KT = WIDTH / 2;
  // scale bytes per k-tile row of a routed s13 matrix
  static constexpr int S13_KT = WIDTH;
  static constexpr int WSU_KT = WIDTH;  // shared up: int4 per k-tile row
  static constexpr int SSU_KT = 2 * WIDTH;
  // routed / shared down: int4 per k-tile row (5376 / 4)
  static constexpr int W2_KT = HIDDEN / 2;
  static constexpr int S2_KT = HIDDEN;
  // The kernels find a chain's item and a down item's part with shifts by 3.
  static_assert(HIDDEN % (16 * NCH) == 0 && WIDTH % 64 == 0 && NPART == 8,
                "the chain layout does not hold this shape");
};

// items overlapping one CTA's range (host guarantees: chains per CTA <= 8 *
// 62)
constexpr int MAX_ITEMS = 64;

// The variants: X(hidden size, routed experts of a block, width of a routed
// expert, groups of 8 rows of a block). The declarations below, the dispatch
// arms of fused_moe_nvfp4_api.cu and the check of each variant unit come from
// this list. `_HIDDEN`, `_TOP_K`, `_ROUTED_WIDTH` and `_MAX_BLOCK_LEN` of
// vllm/models/nemotron_h/nvidia/solospec_fused_moe.py name the same variants.
#define VLLM_SOLOSPEC_FUSED_MOE_VARIANTS(X) \
  X(2688, 6, 1856, 1)                       \
  X(2688, 6, 1856, 2)

// The up and the down launch on `grid` CTAs of `up_warps` and `down_warps`
// warps.
template <int HIDDEN, int TOPK, int WIDTH, int CG>
cudaError_t launch(const Params& p, int grid, int up_warps, int down_warps,
                   cudaStream_t stream);

// The entry of one variant; EXT is `extern` to name an instantiation that
// another unit provides, and empty in the unit that provides it.
#define VLLM_SOLOSPEC_FUSED_MOE_ENTRY(EXT, HIDDEN, TOPK, WIDTH, CG) \
  EXT template cudaError_t launch<HIDDEN, TOPK, WIDTH, CG>(         \
      const Params&, int, int, int, cudaStream_t);

#define VLLM_SOLOSPEC_FUSED_MOE_EXTERN(...) \
  VLLM_SOLOSPEC_FUSED_MOE_ENTRY(extern, __VA_ARGS__)
VLLM_SOLOSPEC_FUSED_MOE_VARIANTS(VLLM_SOLOSPEC_FUSED_MOE_EXTERN)
#undef VLLM_SOLOSPEC_FUSED_MOE_EXTERN

constexpr bool is_variant(int hidden, int topk, int width, int cg) {
#define VLLM_SOLOSPEC_FUSED_MOE_MATCH(HIDDEN, TOPK, WIDTH, CG)        \
  if (hidden == HIDDEN && topk == TOPK && width == WIDTH && cg == CG) \
    return true;
  VLLM_SOLOSPEC_FUSED_MOE_VARIANTS(VLLM_SOLOSPEC_FUSED_MOE_MATCH)
#undef VLLM_SOLOSPEC_FUSED_MOE_MATCH
  return false;
}

// A variant unit instantiates its variant with this. A variant that is not in
// the list has no dispatch arm, so it does not compile.
#define VLLM_SOLOSPEC_FUSED_MOE_INSTANTIATE(...)                        \
  static_assert(vllm::solospec::moe::is_variant(__VA_ARGS__),           \
                "add the variant to VLLM_SOLOSPEC_FUSED_MOE_VARIANTS"); \
  namespace vllm::solospec::moe {                                       \
  VLLM_SOLOSPEC_FUSED_MOE_ENTRY(, __VA_ARGS__)                          \
  }

}  // namespace vllm::solospec::moe
