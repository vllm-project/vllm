/*
 * SPDX-License-Identifier: Apache-2.0
 * SPDX-FileCopyrightText: Copyright contributors to the vLLM project
 *
 * Kernel arguments and launchers of the Muse Spark fused all-reduces, one
 * instantiation per world size. The kernels live in fused_allreduce_rocm.cuh,
 * instantiated by fused_allreduce_w<NR>_rocm.cu; fused_allreduce_rocm.cu holds
 * the torch entry points and dispatches on the world size.
 */

#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace vllm::muse_far {

// Room for the inbox pointers of the largest world, so that the argument
// layout does not depend on the world size.
constexpr int MAX_NR = 8;

// Communication modes. MULTI_BLOCK selects the kernels that serve each row
// with three blocks; the one-block-per-row kernels take the others.
// TWO_HOP_INT8 is TWO_HOP with the first hop's partials sent as INT8 with
// per-64-value scales (the kernels see TWO_HOP; see fused_allreduce_rocm.cuh).
enum Mode : int32_t {
  TWO_HOP = 0,
  ONE_HOP = 1,
  TWO_HOP_CHUNKED = 2,
  MULTI_BLOCK = 3,
  TWO_HOP_INT8 = 4,
};

struct Comm {
  // This op's inbox region on every rank (the first NR entries).
  uint8_t* inbox[MAX_NR];
  // One-block-per-row kernels: [max_rows][2] (inbox slot of the row's next
  // call in [0, 3), owner of the previous row-call | OWNER_FP8, -1 before the
  // first). Multi-block kernels: [3][max_rows] (sender, owner and row block of
  // every row): the slot of the row's next call, plus 3 after the first call.
  int32_t* state;
  int32_t rank;
  uint32_t max_rows;
  int32_t rows;
  int32_t mode;
};

// L2 prefetch of the weight of the GEMM that runs after the all-reduce, by
// blocks appended after the all-reduce's own blocks: while the rows wait on
// their peers, HBM is idle. The GEMM is a grid of `workgroups` workgroups that
// the hardware assigns to the XCDs round robin (workgroup g on XCD g % 8);
// workgroup g reads the weight rows [n * tile_rows, +tile_rows) and the bytes
// [k * split_bytes, +split_bytes) of each, with k = g % splits and
// n = (g / splits) % n_tiles, or with xcd_major (the splits of a tile on one
// XCD) k = (g / 8) % splits and n = (g / 8 / splits) * 8 + g % 8. Each
// prefetch block reads the tiles of the GEMM workgroups of its own XCD, so
// they sit in that XCD's L2 when the GEMM runs.
struct L2Prefetch {
  const uint8_t* w;    // [rows, row_bytes] weight; null: no prefetch
  uint32_t row_bytes;  // a multiple of 16
  int32_t rows;
  int32_t tile_rows;
  uint32_t split_bytes;  // a multiple of 16
  int32_t splits;
  int32_t n_tiles;
  int32_t workgroups;
  int32_t xcd_major;
  int32_t blocks;  // prefetch blocks, a multiple of 8
  int32_t delay;   // realtime ticks (10 ns) to wait first, so that the
                   // all-reduce's own loads are issued ahead of the prefetch
};

struct FinalizeArgs {
  const uint16_t* y;      // [M * 8, 4096] bf16 per-route expert rows
  const uint16_t* gamma;  // [4096] bf16 post-expert norm weight
  const float* tw;        // [M, 8] fp32 route weights
  const int32_t* ids;     // [M, 8] global expert ids
  const int32_t* emap;    // [E] global -> local expert, -1 on other ranks
  uint16_t* out;          // [M, 4096] bf16, or null
  uint8_t* q;             // [M, 4096] fp8 e4m3fn, or null
  float* qs;              // [M] fp32 per-token scales (with q)
  float eps;
  float gain;
  Comm comm;
  L2Prefetch pf;
};

struct BoundaryArgs {
  const uint16_t* partial;  // [M, 8192] bf16 this rank's o_proj output
  const float* stream;      // [M, 8192] fp32
  const float* alpha;       // [8192] fp32
  const float* beta;        // [8192] fp32
  const uint16_t* post_w;   // [8192] bf16 (ones and gain 0 for no weight)
  const uint16_t* pre_w;    // [8192] bf16 (ones and gain 0 for no weight)
  float* new_stream;        // [M, 8192] fp32
  uint16_t* out;            // [M, 8192] bf16, or null
  uint8_t* q;               // [M, 8192] fp8 e4m3fn, or null
  float* qs;                // [M] fp32
  float post_eps;
  float pre_eps;
  float post_gain;
  float pre_gain;
  int32_t post_input_scale;
  int32_t pre_input_scale;
  Comm comm;
  L2Prefetch pf;
};

template <int NR>
void launch_finalize(const FinalizeArgs& a, bool read_all, cudaStream_t stream);
template <int NR>
void launch_boundary(const BoundaryArgs& a, cudaStream_t stream);

// EXT is `extern` to name an instantiation that another unit provides, and
// empty in the unit that provides it.
#define VLLM_MUSE_FAR_DECLARE(EXT, NR)                             \
  EXT template void launch_finalize<NR>(const FinalizeArgs&, bool, \
                                        cudaStream_t);             \
  EXT template void launch_boundary<NR>(const BoundaryArgs&, cudaStream_t)

VLLM_MUSE_FAR_DECLARE(extern, 4);
VLLM_MUSE_FAR_DECLARE(extern, 8);

}  // namespace vllm::muse_far
