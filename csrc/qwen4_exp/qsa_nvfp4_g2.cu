// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// SM89+ NVFP4 (E2M1 data + E4M3 block-16 scales) G<=2 block-union ping-pong
// QSA sparse attention kernels (LibTorch Stable ABI):
//   1. qsa_union_g2_kernel: 8 KiB SMEM hash-table block union across adjacent
//      same-request token pairs (G<=2).
//   2. qsa_nvfp4_g2_pingpong_kernel: 28.9 KiB double-buffered cp.async K/V
//      staging (3 CTAs/SM), E2M1->FP16 conversion (native on SM100+, exact
//      branchless integer unpack on SM89/SM90), m16n8k16 MMA, and fused gate
//      for single-split runs (multi-split merges reuse
//      _qsa_merge_splitk_kernel).

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include "../torch_utils.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080
  #include <cuda_fp4.h>
  #define VLLM_HAS_CUDA_FP4 1
#else
  #define VLLM_HAS_CUDA_FP4 0
#endif

namespace {

constexpr int kHeadDim = 256;
constexpr int kTileBlocks = 16;  // 16 compressed blocks = 64 KV tokens
constexpr int kTileTokens = 64;
constexpr int kKVRowBytes = 144;  // 128B E2M1 + 16B E4M3
constexpr int kHashSize = 2048;   // 8 KiB SMEM for <=1026 unique entries
constexpr int kHashMask = kHashSize - 1;
constexpr int kMaxUnionG2 = 1040;               // >= 2 * 512 + 2
constexpr int32_t kMaxBlockId = (1 << 22) - 2;  // Avoids 0xFFFFFFFF sentinel.

__device__ __forceinline__ float approx_exp2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float approx_rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ uint32_t cvt_e2m1x2_to_f16x2(uint8_t byte) {
#if VLLM_HAS_CUDA_FP4 && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
  __half2 h = __nv_cvt_fp4x2_to_halfraw2(
      static_cast<__nv_fp4x2_storage_t>(byte), __NV_E2M1);
  return *reinterpret_cast<const uint32_t*>(&h);
#else
  auto nibble_to_f16 = [](uint32_t nib) -> uint32_t {
    uint32_t sign = (nib & 8u) << 12;
    uint32_t mag = nib & 7u;
    uint32_t fp16_mag =
        (mag == 0u) ? 0u : (0x3800u + ((mag >= 2u) ? (mag << 9) : 0u));
    return sign | fp16_mag;
  };
  return nibble_to_f16(byte & 0x0Fu) |
         (nibble_to_f16((byte >> 4) & 0x0Fu) << 16);
#endif
}

__device__ __forceinline__ uint32_t cvt_e4m3x2_to_f16x2(uint16_t pair) {
  // Strip E4M3fn NaN encodings (0x7F, 0xFF) -> 0x00 to prevent 0.0 * NaN.
  uint32_t lo = pair & 0x00FFu, hi = pair >> 8;
  lo = ((lo & 0x7Fu) == 0x7Fu) ? 0u : lo;
  hi = ((hi & 0x7Fu) == 0x7Fu) ? 0u : hi;
  __half2 h = __nv_cvt_fp8x2_to_halfraw2(
      static_cast<__nv_fp8x2_storage_t>(lo | (hi << 8)), __NV_E4M3);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t mul_f16x2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b,
                                             uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}

__device__ __forceinline__ void mma_m16n8k16_f16(float d[4], uint4 a,
                                                 uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t bf2) {
  float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
  f.x = fminf(fmaxf(f.x, -65504.0f), 65504.0f);
  f.y = fminf(fmaxf(f.y, -65504.0f), 65504.0f);
  __half2 h = __float22half2_rn(f);
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ uint32_t f32x2_to_f16x2(float a, float b) {
  __half2 h = __float22half2_rn(make_float2(a, b));
  return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void cp_async_16(uint32_t smem_addr,
                                            const void* gmem_ptr,
                                            uint32_t src_bytes) {
  asm volatile(
      "cp.async.cg.shared::cta.global [%0], [%1], 16, %2;" ::"r"(smem_addr),
      "l"(gmem_ptr), "r"(src_bytes));
}

__device__ __forceinline__ uint32_t pack_gated_bf16_pair(float a, float b,
                                                         float inv,
                                                         uint32_t gp_u) {
  auto sig = [](float x) {
    return approx_rcp(1.0f + approx_exp2(-x * 1.4426950408889634f));
  };
  float2 gf =
      __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gp_u));
  float va = __bfloat162float(__float2bfloat16(a * inv)) * sig(gf.x);
  float vb = __bfloat162float(__float2bfloat16(b * inv)) * sig(gf.y);
  __nv_bfloat162 ob = __floats2bfloat162_rn(va, vb);
  return *reinterpret_cast<const uint32_t*>(&ob);
}

// Kernel 1: G<=2 exact block union (8 KiB SMEM hash table, static 2*pairs
// slots)
__global__ void __launch_bounds__(128, 8) qsa_union_g2_kernel(
    const int32_t* __restrict__ block_ids,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req,
    uint32_t* __restrict__ union_entries, int32_t* __restrict__ group_row_start,
    int32_t* __restrict__ group_len, int32_t* __restrict__ group_req,
    int32_t* __restrict__ union_counts, int64_t stride_blocks_row, int rows,
    int num_requests, int block_topk, int num_pairs) {
  constexpr int kNumWarps = 128 / 32;
  const int p = blockIdx.x, tid = threadIdx.x;
  __shared__ uint32_t ht[kHashSize];
  __shared__ uint32_t s_warp_miss[kNumWarps];

  auto ht_insert = [&](int32_t blk, int32_t out_idx) -> bool {
    uint32_t key_hi = static_cast<uint32_t>(blk) << 10;
    uint32_t val = key_hi | static_cast<uint32_t>(out_idx);
    uint32_t slot = (static_cast<uint32_t>(blk) * 2654435761u) & kHashMask;
    for (int probes = 0; probes < kHashSize; ++probes) {
      uint32_t prev = atomicCAS(&ht[slot], 0xFFFFFFFFu, val);
      if (prev == 0xFFFFFFFFu) return true;
      if ((prev & 0xFFFFFC00u) == key_hi) return false;
      slot = (slot + 1u) & kHashMask;
    }
    return false;
  };

  auto insert_base_row = [&](int slot_idx, int r) -> int32_t {
#pragma unroll
    for (int i = tid; i < kHashSize; i += 128) ht[i] = 0xFFFFFFFFu;
    __syncthreads();
    int32_t seq =
        (positions[r] + 1 > 0) ? static_cast<int32_t>(positions[r] + 1) : 0;
    int32_t vis = seq >> 2;
    int32_t n_c = (vis < block_topk) ? vis : block_topk;
    int32_t has_tail = ((seq & 3) > 0) ? 1 : 0;
    const int32_t* brow =
        block_ids + static_cast<int64_t>(r) * stride_blocks_row;
    uint32_t* out_row =
        union_entries + static_cast<int64_t>(slot_idx) * kMaxUnionG2;
    for (int c = tid; c < n_c; c += 128) {
      int32_t blk = brow[c];
      out_row[c] =
          (blk >= 0 && blk < vis && blk <= kMaxBlockId && ht_insert(blk, c))
              ? ((static_cast<uint32_t>(blk) << 2) | 1u)
              : 0xFFFFFFFFu;
    }
    if (tid == 0 && has_tail) {
      out_row[n_c] = (vis <= kMaxBlockId && ht_insert(vis, n_c))
                         ? ((static_cast<uint32_t>(vis) << 2) | 1u)
                         : 0xFFFFFFFFu;
    }
    __syncthreads();
    return n_c + has_tail;
  };

  auto emit_single = [&](int slot_idx, int r, int req_id) {
    if (tid == 0) {
      group_row_start[slot_idx] = r;
      group_len[slot_idx] = 1;
      group_req[slot_idx] = req_id;
    }
    int32_t cnt = (req_id >= 0) ? insert_base_row(slot_idx, r) : 0;
    if (tid == 0) union_counts[slot_idx] = cnt;
  };

  const int r0 = p * 2, r1 = r0 + 1, ov_slot = num_pairs + p;
  const int req0_raw = token_to_req[r0];
  const int req0 = (req0_raw >= 0 && req0_raw < num_requests) ? req0_raw : -1;
  const int req1_raw = (r1 < rows) ? token_to_req[r1] : -1;
  const int req1 = (req1_raw >= 0 && req1_raw < num_requests) ? req1_raw : -1;

  if (r1 >= rows || req0 < 0 || req0 != req1) {
    emit_single(p, r0, req0);
    if (r1 < rows) {
      emit_single(ov_slot, r1, req1);
    } else if (tid == 0) {
      group_row_start[ov_slot] = 0;
      group_len[ov_slot] = 0;
      group_req[ov_slot] = -1;
      union_counts[ov_slot] = 0;
    }
    return;
  }

  int32_t n0_tot = insert_base_row(p, r0);
  if (tid == 0) {
    group_row_start[p] = r0;
    group_len[p] = 2;
    group_req[p] = req0;
    group_row_start[ov_slot] = 0;
    group_len[ov_slot] = 0;
    group_req[ov_slot] = -1;
    union_counts[ov_slot] = 0;
  }

  int32_t seq1 =
      (positions[r1] + 1 > 0) ? static_cast<int32_t>(positions[r1] + 1) : 0;
  int32_t vis1 = seq1 >> 2;
  int32_t n1 = (vis1 < block_topk) ? vis1 : block_topk;
  int32_t tail1 = ((seq1 & 3) > 0) ? vis1 : -1;
  const int32_t* b1 = block_ids + static_cast<int64_t>(r1) * stride_blocks_row;
  uint32_t* out_row = union_entries + static_cast<int64_t>(p) * kMaxUnionG2;
  const int lane = tid & 31, warp = tid >> 5;
  const int n1_tot = n1 + (tail1 >= 0 ? 1 : 0);

  // Second-token-only blocks are appended in candidate order: each warp's
  // base is the miss count of the warps (and iterations) before it, not an
  // atomicAdd, so the tile order and the output are run-to-run deterministic.
  // `total` is block-uniform.
  uint32_t total = static_cast<uint32_t>(n0_tot);
  for (int base = 0; base < ((n1_tot + 127) & ~127); base += 128) {
    int c = base + tid;
    int32_t blk = -1;
    if (c < n1) {
      int32_t cand = b1[c];
      if (cand >= 0 && cand < vis1 && cand <= kMaxBlockId) blk = cand;
    } else if (c == n1 && tail1 >= 0 && tail1 <= kMaxBlockId) {
      blk = tail1;
    }

    bool is_miss = false;
    if (blk >= 0) {
      uint32_t key_hi = static_cast<uint32_t>(blk) << 10;
      uint32_t claim = key_hi | 0x3FFu;
      uint32_t slot = (static_cast<uint32_t>(blk) * 2654435761u) & kHashMask;
      for (int probes = 0; probes < kHashSize; ++probes) {
        uint32_t prev = atomicCAS(&ht[slot], 0xFFFFFFFFu, claim);
        if (prev == 0xFFFFFFFFu) {
          is_miss = true;
          break;
        }
        if ((prev & 0xFFFFFC00u) == key_hi) {
          uint32_t idx = prev & 0x3FFu;
          if (idx < 0x3FFu) atomicOr(&out_row[idx], 2u);
          break;
        }
        slot = (slot + 1u) & kHashMask;
      }
    }
    uint32_t ballot = __ballot_sync(0xFFFFFFFFu, is_miss);
    if (lane == 0) s_warp_miss[warp] = static_cast<uint32_t>(__popc(ballot));
    __syncthreads();
    uint32_t wbase = total;
#pragma unroll
    for (int w = 0; w < kNumWarps; ++w) {
      uint32_t warp_miss = s_warp_miss[w];
      wbase += (w < warp) ? warp_miss : 0u;
      total += warp_miss;
    }
    if (is_miss) {
      uint32_t dst =
          wbase + static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
      if (dst < static_cast<uint32_t>(kMaxUnionG2)) {
        out_row[dst] = (static_cast<uint32_t>(blk) << 2) | 2u;
      }
    }
    // s_warp_miss is rewritten next iteration; this also orders iterations.
    __syncthreads();
  }
  if (tid == 0) {
    union_counts[p] = static_cast<int32_t>(
        total < static_cast<uint32_t>(kMaxUnionG2) ? total : kMaxUnionG2);
  }
}

// Kernel 2: NVFP4 G<=2 ping-pong QSA attention (128t, 28.9 KiB SMEM, 3 CTAs/SM)
struct SmemG2PingPong {
  uint8_t kv_k[kTileTokens][kKVRowBytes];
  uint8_t kv_v[kTileTokens][kKVRowBytes];
  __align__(16) uint4 q_frag[16][32];
  __align__(16) uint4 p_frag[4][32];
  float row_max[16][4];
  float row_sum[16][4];
  int32_t blk_pos[2][kTileBlocks];
  uint8_t blk_mask[2][kTileBlocks];
  uint64_t blk_off[2][kTileBlocks];
  uint32_t blk_valid_mask[2];
  int32_t q_pos[2];
};
static_assert(sizeof(SmemG2PingPong) <= 48 * 1024,
              "SmemG2PingPong must fit within 48 KiB default dynamic SMEM");

__global__ void __launch_bounds__(128, 3) qsa_nvfp4_g2_pingpong_kernel(
    const __nv_bfloat16* __restrict__ q, const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const uint32_t* __restrict__ union_entries,
    const int32_t* __restrict__ group_row_start,
    const int32_t* __restrict__ group_len,
    const int32_t* __restrict__ group_req,
    const int32_t* __restrict__ union_counts,
    const int32_t* __restrict__ block_table,
    const int64_t* __restrict__ positions,
    const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_out, float* __restrict__ partial_lse,
    int64_t q_stride_row, int64_t q_stride_head, int64_t kv_stride_block,
    int64_t kv_stride_token, int64_t kv_stride_head, int64_t table_stride_req,
    int64_t out_stride_row, int64_t out_stride_head, int64_t gate_stride_row,
    int64_t gate_stride_head, float score_scale_log2e, int rows, int num_blocks,
    int table_width, int blk_per_page, int num_qo_heads, int num_splits) {
  const int g_idx = blockIdx.x, kv_head = blockIdx.y, split = blockIdx.z;
  const int tid = threadIdx.x;
  const int glen = group_len[g_idx];
  if (glen <= 0) return;

  const int r0 = group_row_start[g_idx], req = group_req[g_idx];
  const int u_count = union_counts[g_idx], first_head = kv_head * 8;
  const int warp = tid >> 5, lane = tid & 31, grp = lane >> 2, thr = lane & 3;
  const int num_tiles = (u_count + kTileBlocks - 1) / kTileBlocks;

  if (req < 0 || u_count <= 0 || split >= num_tiles) {
    if (num_splits == 1 && split == 0) {
      for (int idx = tid; idx < glen * 8 * 64; idx += 128) {
        int tok = idx >> 9, rem = idx & 511, h = rem >> 6, c4 = (rem & 63) * 4;
        *reinterpret_cast<uint2*>(
            out + static_cast<int64_t>(r0 + tok) * out_stride_row +
            static_cast<int64_t>(first_head + h) * out_stride_head + c4) =
            make_uint2(0u, 0u);
      }
    } else if (num_splits > 1) {
      // Zero partial_out so _qsa_merge_splitk_kernel never multiplies dirty
      // NaNs by 0.
      int64_t split_pitch = static_cast<int64_t>(rows) * num_qo_heads;
      for (int idx = tid; idx < glen * 8 * 64; idx += 128) {
        int tok = idx >> 9, rem = idx & 511, h = rem >> 6, c4 = (rem & 63) * 4;
        int64_t rh =
            static_cast<int64_t>(r0 + tok) * num_qo_heads + (first_head + h);
        *reinterpret_cast<float4*>(
            partial_out +
            (static_cast<int64_t>(split) * split_pitch + rh) * kHeadDim + c4) =
            make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
      if (tid < glen * 8) {
        int64_t rh = static_cast<int64_t>(r0 + (tid >> 3)) * num_qo_heads +
                     (first_head + (tid & 7));
        partial_lse[static_cast<int64_t>(split) * split_pitch + rh] =
            -CUDART_INF_F;
      }
    }
    return;
  }

  extern __shared__ __align__(128) unsigned char smem_raw[];
  auto* sm = reinterpret_cast<SmemG2PingPong*>(smem_raw);
  const uint8_t* k_h = k_cache + static_cast<int64_t>(kv_head) * kv_stride_head;
  const uint8_t* v_h = v_cache + static_cast<int64_t>(kv_head) * kv_stride_head;
  const int32_t* req_table =
      block_table + static_cast<int64_t>(req) * table_stride_req;
  const uint32_t* u_row =
      union_entries + static_cast<int64_t>(g_idx) * kMaxUnionG2;

  auto resolve_tile_addrs = [&](int tile_id, int stg) {
    if (tid < kTileBlocks) {
      int bi = tile_id * kTileBlocks + tid;
      bool vld = false;
      uint64_t off = 0;
      int32_t bpos = -1;
      uint8_t bmask = 0;
      if (bi < u_count) {
        uint32_t entry = u_row[bi];
        if (entry != 0xFFFFFFFFu) {
          int32_t blk = static_cast<int32_t>(entry >> 2);
          bmask = static_cast<uint8_t>(entry & 3u);
          bpos = blk << 2;
          int32_t page = blk / blk_per_page;
          int32_t local_tok = (blk - page * blk_per_page) << 2;
          if (page >= 0 && page < table_width) {
            int32_t phys = req_table[page];
            if (phys >= 0 && phys < num_blocks) {
              vld = true;
              off = static_cast<uint64_t>(phys) * kv_stride_block +
                    static_cast<uint64_t>(local_tok) * kv_stride_token;
            }
          }
        }
      }
      sm->blk_pos[stg][tid] = bpos;
      sm->blk_mask[stg][tid] = vld ? bmask : 0;
      sm->blk_off[stg][tid] = off;
      uint32_t m = __ballot_sync(0x0000FFFFu, vld);
      if (tid == 0) sm->blk_valid_mask[stg] = m;
    }
  };

  auto issue_cp_async_half = [&](int stg, uint8_t (*dst_buf)[kKVRowBytes],
                                 const uint8_t* base_ptr) {
    const uint32_t bvm = sm->blk_valid_mask[stg];
    const uint32_t smem_base =
        static_cast<uint32_t>(__cvta_generic_to_shared(&dst_buf[0][0]));
    const int col16 = (lane & 7) << 4, sub_lane = lane >> 3;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      int tok = warp * 16 + r * 4 + sub_lane, blk_i = warp * 4 + r;
      uint32_t nbytes = ((bvm >> blk_i) & 1u) << 4;
      uint64_t off = sm->blk_off[stg][blk_i] +
                     static_cast<uint64_t>(sub_lane) * kv_stride_token + col16;
      cp_async_16(smem_base + static_cast<uint32_t>(tok * kKVRowBytes + col16),
                  base_ptr + off, nbytes);
    }
    if (lane < 16) {
      int tok = warp * 16 + lane, blk_i = tok >> 2;
      uint32_t nbytes = ((bvm >> blk_i) & 1u) << 4;
      uint64_t off = sm->blk_off[stg][blk_i] +
                     static_cast<uint64_t>(tok & 3) * kv_stride_token + 128;
      cp_async_16(smem_base + static_cast<uint32_t>(tok * kKVRowBytes + 128),
                  base_ptr + off, nbytes);
    }
    asm volatile("cp.async.commit_group;");
  };

  resolve_tile_addrs(split, 0);
  const int64_t q_row0 = static_cast<int64_t>(r0) * q_stride_row;
  const int64_t q_row1 = static_cast<int64_t>(r0 + 1) * q_stride_row;
#pragma unroll
  for (int iter = 0; iter < 4; ++iter) {
    int e = tid + iter * 128;
    int e_step = e >> 5, e_lane = e & 31, e_g = e_lane >> 2, e_t = e_lane & 3;
    int64_t h_off = static_cast<int64_t>(first_head + e_g) * q_stride_head +
                    (64 * e_t + 4 * e_step);
    uint2 b_lo = *reinterpret_cast<const uint2*>(q + q_row0 + h_off);
    uint32_t w0 = bf16x2_to_f16x2(b_lo.x), w2 = bf16x2_to_f16x2(b_lo.y);
    uint32_t w1 = 0u, w3 = 0u;
    if (glen > 1) {
      uint2 b_hi = *reinterpret_cast<const uint2*>(q + q_row1 + h_off);
      w1 = bf16x2_to_f16x2(b_hi.x);
      w3 = bf16x2_to_f16x2(b_hi.y);
    }
    sm->q_frag[e_step][e_lane] = make_uint4(w0, w1, w2, w3);
  }
  if (tid < 2) {
    sm->q_pos[tid] =
        (tid < glen) ? static_cast<int32_t>(positions[r0 + tid]) : -1;
  }
  __syncthreads();

  issue_cp_async_half(0, sm->kv_k, k_h);
  if (split + num_splits < num_tiles) resolve_tile_addrs(split + num_splits, 1);

  float o[8][4] = {};
  float m_lo = -CUDART_INF_F, m_hi = -CUDART_INF_F, l_lo = 0.0f, l_hi = 0.0f;
  const int32_t qpos_lo = sm->q_pos[0], qpos_hi = sm->q_pos[1];

  int stg = 0;
  for (int tile = split; tile < num_tiles; tile += num_splits) {
    const int next_tile = tile + num_splits, next_stg = stg ^ 1;
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    issue_cp_async_half(stg, sm->kv_v, v_h);

    // Phase A: S = Q * K^T (reads kv_k)
    float sa[4] = {}, sb[4] = {};
    const uint8_t* k0_ptr = &sm->kv_k[warp * 16 + grp][0];
    const uint8_t* k1_ptr = &sm->kv_k[warp * 16 + grp + 8][0];
    uint32_t sf0_w = *reinterpret_cast<const uint32_t*>(k0_ptr + 128 + 4 * thr);
    uint32_t sf1_w = *reinterpret_cast<const uint32_t*>(k1_ptr + 128 + 4 * thr);

#pragma unroll
    for (int kc = 0; kc < 2; ++kc) {
      uint32_t sf0_p =
          cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(sf0_w >> (kc * 16)));
      uint32_t sf1_p =
          cvt_e4m3x2_to_f16x2(static_cast<uint16_t>(sf1_w >> (kc * 16)));
      uint32_t sf0_s[2] = {prmt_b32(sf0_p, sf0_p, 0x1010u),
                           prmt_b32(sf0_p, sf0_p, 0x3232u)};
      uint32_t sf1_s[2] = {prmt_b32(sf1_p, sf1_p, 0x1010u),
                           prmt_b32(sf1_p, sf1_p, 0x3232u)};
      uint4 r0_v = *reinterpret_cast<const uint4*>(k0_ptr + 32 * thr + 16 * kc);
      uint4 r1_v = *reinterpret_cast<const uint4*>(k1_ptr + 32 * thr + 16 * kc);
      uint32_t r0_a[4] = {r0_v.x, r0_v.y, r0_v.z, r0_v.w};
      uint32_t r1_a[4] = {r1_v.x, r1_v.y, r1_v.z, r1_v.w};
#pragma unroll
      for (int w = 0; w < 4; ++w) {
        uint32_t sc0 = sf0_s[w >> 1], sc1 = sf1_s[w >> 1];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          int sh = half * 16;
          uint4 qa = sm->q_frag[kc * 8 + w * 2 + half][lane];
          uint32_t b0_lo = mul_f16x2(
              cvt_e2m1x2_to_f16x2(static_cast<uint8_t>(r0_a[w] >> sh)), sc0);
          uint32_t b0_hi = mul_f16x2(
              cvt_e2m1x2_to_f16x2(static_cast<uint8_t>(r0_a[w] >> (sh + 8))),
              sc0);
          uint32_t b1_lo = mul_f16x2(
              cvt_e2m1x2_to_f16x2(static_cast<uint8_t>(r1_a[w] >> sh)), sc1);
          uint32_t b1_hi = mul_f16x2(
              cvt_e2m1x2_to_f16x2(static_cast<uint8_t>(r1_a[w] >> (sh + 8))),
              sc1);
          mma_m16n8k16_f16(sa, qa, b0_lo, b0_hi);
          mma_m16n8k16_f16(sb, qa, b1_lo, b1_hi);
        }
      }
    }

    // Phase B: Causal + membership mask and online softmax
    const int col_a = warp * 16 + 2 * thr;
    const int blk_a = col_a >> 2, blk_b = (col_a + 8) >> 2, sub_a = col_a & 3;
    const int32_t pos_a = sm->blk_pos[stg][blk_a],
                  pos_b = sm->blk_pos[stg][blk_b];
    const uint8_t msk_a = sm->blk_mask[stg][blk_a],
                  msk_b = sm->blk_mask[stg][blk_b];

    auto apply_mask = [&](float v, uint8_t msk, uint8_t bit, int32_t bpos,
                          int sub, int32_t qpos) {
      return ((msk & bit) && bpos >= 0 && (bpos + sub) <= qpos)
                 ? (v * score_scale_log2e)
                 : -CUDART_INF_F;
    };
    sa[0] = apply_mask(sa[0], msk_a, 1u, pos_a, sub_a, qpos_lo);
    sa[1] = apply_mask(sa[1], msk_a, 1u, pos_a, sub_a + 1, qpos_lo);
    sb[0] = apply_mask(sb[0], msk_b, 1u, pos_b, sub_a, qpos_lo);
    sb[1] = apply_mask(sb[1], msk_b, 1u, pos_b, sub_a + 1, qpos_lo);
    sa[2] = apply_mask(sa[2], msk_a, 2u, pos_a, sub_a, qpos_hi);
    sa[3] = apply_mask(sa[3], msk_a, 2u, pos_a, sub_a + 1, qpos_hi);
    sb[2] = apply_mask(sb[2], msk_b, 2u, pos_b, sub_a, qpos_hi);
    sb[3] = apply_mask(sb[3], msk_b, 2u, pos_b, sub_a + 1, qpos_hi);

    float wmax_lo = fmaxf(fmaxf(sa[0], sa[1]), fmaxf(sb[0], sb[1]));
    float wmax_hi = fmaxf(fmaxf(sa[2], sa[3]), fmaxf(sb[2], sb[3]));
    for (int off : {1, 2}) {
      wmax_lo = fmaxf(wmax_lo, __shfl_xor_sync(0xFFFFFFFFu, wmax_lo, off));
      wmax_hi = fmaxf(wmax_hi, __shfl_xor_sync(0xFFFFFFFFu, wmax_hi, off));
    }
    if (thr == 0) {
      sm->row_max[grp][warp] = wmax_lo;
      sm->row_max[grp + 8][warp] = wmax_hi;
    }
    __syncthreads();
    if (tile + 2 * num_splits < num_tiles) {
      resolve_tile_addrs(tile + 2 * num_splits, stg);
    }

    float tmax_lo = fmaxf(fmaxf(sm->row_max[grp][0], sm->row_max[grp][1]),
                          fmaxf(sm->row_max[grp][2], sm->row_max[grp][3]));
    float tmax_hi =
        fmaxf(fmaxf(sm->row_max[grp + 8][0], sm->row_max[grp + 8][1]),
              fmaxf(sm->row_max[grp + 8][2], sm->row_max[grp + 8][3]));
    float new_m_lo = fmaxf(m_lo, tmax_lo), new_m_hi = fmaxf(m_hi, tmax_hi);
    float alpha_lo = (m_lo > -CUDART_INF_F && new_m_lo > -CUDART_INF_F)
                         ? approx_exp2(m_lo - new_m_lo)
                         : 0.0f;
    float alpha_hi = (m_hi > -CUDART_INF_F && new_m_hi > -CUDART_INF_F)
                         ? approx_exp2(m_hi - new_m_hi)
                         : 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      o[k][0] *= alpha_lo;
      o[k][1] *= alpha_lo;
      o[k][2] *= alpha_hi;
      o[k][3] *= alpha_hi;
    }

    auto exp_p = [](float s, float m) {
      return (s > -CUDART_INF_F) ? approx_exp2(s - m) : 0.0f;
    };
    float pa0 = exp_p(sa[0], new_m_lo), pa1 = exp_p(sa[1], new_m_lo);
    float pb0 = exp_p(sb[0], new_m_lo), pb1 = exp_p(sb[1], new_m_lo);
    float pa2 = exp_p(sa[2], new_m_hi), pa3 = exp_p(sa[3], new_m_hi);
    float pb2 = exp_p(sb[2], new_m_hi), pb3 = exp_p(sb[3], new_m_hi);
    sm->p_frag[warp][lane] =
        make_uint4(f32x2_to_f16x2(pa0, pa1), f32x2_to_f16x2(pa2, pa3),
                   f32x2_to_f16x2(pb0, pb1), f32x2_to_f16x2(pb2, pb3));

    float wsum_lo = (pa0 + pa1) + (pb0 + pb1);
    float wsum_hi = (pa2 + pa3) + (pb2 + pb3);
    for (int off : {1, 2}) {
      wsum_lo += __shfl_xor_sync(0xFFFFFFFFu, wsum_lo, off);
      wsum_hi += __shfl_xor_sync(0xFFFFFFFFu, wsum_hi, off);
    }
    if (thr == 0) {
      sm->row_sum[grp][warp] = wsum_lo;
      sm->row_sum[grp + 8][warp] = wsum_hi;
    }
    asm volatile("cp.async.wait_group 0;");
    __syncthreads();
    if (next_tile < num_tiles) {
      issue_cp_async_half(next_stg, sm->kv_k, k_h);
    }

    l_lo = l_lo * alpha_lo + (sm->row_sum[grp][0] + sm->row_sum[grp][1]) +
           (sm->row_sum[grp][2] + sm->row_sum[grp][3]);
    l_hi = l_hi * alpha_hi +
           (sm->row_sum[grp + 8][0] + sm->row_sum[grp + 8][1]) +
           (sm->row_sum[grp + 8][2] + sm->row_sum[grp + 8][3]);
    m_lo = new_m_lo;
    m_hi = new_m_hi;

    // Phase C: O += P * V (reads kv_v)
    const int v_byte_col = warp * 32 + grp * 4;
    const int v_sf_col = 128 + warp * 4 + (grp >> 1);
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      uint4 pa = sm->p_frag[ks][lane];
      const int t0 = ks * 16 + 2 * thr;
      uint32_t vw0 =
          *reinterpret_cast<const uint32_t*>(&sm->kv_v[t0][v_byte_col]);
      uint32_t vw1 =
          *reinterpret_cast<const uint32_t*>(&sm->kv_v[t0 + 1][v_byte_col]);
      uint32_t vw8 =
          *reinterpret_cast<const uint32_t*>(&sm->kv_v[t0 + 8][v_byte_col]);
      uint32_t vw9 =
          *reinterpret_cast<const uint32_t*>(&sm->kv_v[t0 + 9][v_byte_col]);
      uint32_t sf01 = cvt_e4m3x2_to_f16x2(
          static_cast<uint16_t>(sm->kv_v[t0][v_sf_col]) |
          (static_cast<uint16_t>(sm->kv_v[t0 + 1][v_sf_col]) << 8));
      uint32_t sf89 = cvt_e4m3x2_to_f16x2(
          static_cast<uint16_t>(sm->kv_v[t0 + 8][v_sf_col]) |
          (static_cast<uint16_t>(sm->kv_v[t0 + 9][v_sf_col]) << 8));
      uint32_t s_t0 = prmt_b32(sf01, sf01, 0x1010u);
      uint32_t s_t1 = prmt_b32(sf01, sf01, 0x3232u);
      uint32_t s_t8 = prmt_b32(sf89, sf89, 0x1010u);
      uint32_t s_t9 = prmt_b32(sf89, sf89, 0x3232u);
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        int sh = b * 8;
        uint32_t h0 = mul_f16x2(
            cvt_e2m1x2_to_f16x2(static_cast<uint8_t>(vw0 >> sh)), s_t0);
        uint32_t h1 = mul_f16x2(
            cvt_e2m1x2_to_f16x2(static_cast<uint8_t>(vw1 >> sh)), s_t1);
        uint32_t h8 = mul_f16x2(
            cvt_e2m1x2_to_f16x2(static_cast<uint8_t>(vw8 >> sh)), s_t8);
        uint32_t h9 = mul_f16x2(
            cvt_e2m1x2_to_f16x2(static_cast<uint8_t>(vw9 >> sh)), s_t9);
        mma_m16n8k16_f16(o[b * 2], pa, prmt_b32(h0, h1, 0x5410u),
                         prmt_b32(h8, h9, 0x5410u));
        mma_m16n8k16_f16(o[b * 2 + 1], pa, prmt_b32(h0, h1, 0x7632u),
                         prmt_b32(h8, h9, 0x7632u));
      }
    }
    stg = next_stg;
  }

  const int d_col = warp * 64 + thr * 16;
  const float inv_lo = (l_lo > 0.0f) ? approx_rcp(l_lo) : 0.0f;
  const float inv_hi = (l_hi > 0.0f) ? approx_rcp(l_hi) : 0.0f;

  if (num_splits == 1) {
    auto store_row = [&](int tok, float inv_l, int c_a, int c_b) {
      if (tok >= glen) return;
      int64_t r = r0 + tok, h = first_head + grp;
      const __nv_bfloat16* gp =
          gate + r * gate_stride_row + h * gate_stride_head + d_col;
      __nv_bfloat16* op =
          out + r * out_stride_row + h * out_stride_head + d_col;
      for (int half = 0; half < 2; ++half) {
        int c = (half == 0) ? c_a : c_b;
        uint4 g8 = *reinterpret_cast<const uint4*>(gp + half * 8);
        uint4 res = {pack_gated_bf16_pair(o[0][c], o[1][c], inv_l, g8.x),
                     pack_gated_bf16_pair(o[2][c], o[3][c], inv_l, g8.y),
                     pack_gated_bf16_pair(o[4][c], o[5][c], inv_l, g8.z),
                     pack_gated_bf16_pair(o[6][c], o[7][c], inv_l, g8.w)};
        *reinterpret_cast<uint4*>(op + half * 8) = res;
      }
    };
    store_row(0, inv_lo, 0, 1);
    store_row(1, inv_hi, 2, 3);
  } else {
    const int64_t split_pitch = static_cast<int64_t>(rows) * num_qo_heads;
    auto store_partial = [&](int tok, float inv_l, float m_v, float l_v,
                             int c_a, int c_b) {
      if (tok >= glen) return;
      int64_t rh =
          static_cast<int64_t>(r0 + tok) * num_qo_heads + (first_head + grp);
      int64_t s_rh = static_cast<int64_t>(split) * split_pitch + rh;
      float* po = partial_out + s_rh * kHeadDim + d_col;
      for (int half = 0; half < 2; ++half) {
        int c = (half == 0) ? c_a : c_b;
        *reinterpret_cast<float4*>(po + half * 8 + 0) = make_float4(
            o[0][c] * inv_l, o[1][c] * inv_l, o[2][c] * inv_l, o[3][c] * inv_l);
        *reinterpret_cast<float4*>(po + half * 8 + 4) = make_float4(
            o[4][c] * inv_l, o[5][c] * inv_l, o[6][c] * inv_l, o[7][c] * inv_l);
      }
      if (warp == 0 && thr == 0) {
        partial_lse[s_rh] = (l_v > 0.0f && m_v > -CUDART_INF_F)
                                ? (m_v + log2f(l_v))
                                : -CUDART_INF_F;
      }
    };
    store_partial(0, inv_lo, m_lo, l_lo, 0, 1);
    store_partial(1, inv_hi, m_hi, l_hi, 2, 3);
  }
}

void qwen4_exp_qsa_nvfp4_g2(
    const torch::stable::Tensor& q, const torch::stable::Tensor& k_cache,
    const torch::stable::Tensor& v_cache,
    const torch::stable::Tensor& block_ids,
    const torch::stable::Tensor& block_table,
    const torch::stable::Tensor& token_to_req,
    const torch::stable::Tensor& positions, const torch::stable::Tensor& gate,
    torch::stable::Tensor& out, torch::stable::Tensor& ws_u32,
    torch::stable::Tensor& ws_meta, torch::stable::Tensor& partial_out,
    torch::stable::Tensor& partial_lse, int64_t num_splits) {
  STD_TORCH_CHECK(q.is_cuda(), "q must be a CUDA tensor");
  const int32_t dev_idx = q.get_device_index();
  const torch::stable::accelerator::DeviceGuard device_guard(dev_idx);
  const cudaDeviceProp* props = get_device_prop();
  STD_TORCH_CHECK(props->major > 8 || (props->major == 8 && props->minor >= 9),
                  "qwen4_exp_qsa_nvfp4_g2 requires SM89+");

  using ST = torch::headeronly::ScalarType;
  const torch::stable::Tensor* tensors[] = {
      &k_cache,      &v_cache,   &block_ids,   &block_table,
      &token_to_req, &positions, &gate,        &out,
      &ws_u32,       &ws_meta,   &partial_out, &partial_lse};
  for (const auto* t : tensors) {
    STD_TORCH_CHECK(t->is_cuda() && t->get_device_index() == dev_idx,
                    "all tensors must be on the same CUDA device as q");
  }
  STD_TORCH_CHECK(
      q.scalar_type() == ST::BFloat16 && gate.scalar_type() == ST::BFloat16 &&
          out.scalar_type() == ST::BFloat16 &&
          k_cache.scalar_type() == ST::Byte &&
          v_cache.scalar_type() == ST::Byte &&
          block_ids.scalar_type() == ST::Int &&
          block_table.scalar_type() == ST::Int &&
          token_to_req.scalar_type() == ST::Int &&
          positions.scalar_type() == ST::Long &&
          ws_u32.scalar_type() == ST::Int && ws_meta.scalar_type() == ST::Int &&
          partial_out.scalar_type() == ST::Float &&
          partial_lse.scalar_type() == ST::Float,
      "unexpected tensor dtype");

  const int64_t rows64 = q.size(0);
  if (rows64 <= 0) return;
  auto aligned = [](const torch::stable::Tensor& t, uintptr_t mask) {
    return (reinterpret_cast<uintptr_t>(t.data_ptr()) & mask) == 0;
  };
  STD_TORCH_CHECK(
      q.dim() == 3 && rows64 <= 65535 && q.size(2) == kHeadDim &&
          out.dim() == 3 && gate.dim() == 3 && out.size(0) == rows64 &&
          out.size(1) == q.size(1) && out.size(2) == kHeadDim &&
          gate.size(0) == rows64 && gate.size(1) == q.size(1) &&
          gate.size(2) == kHeadDim && q.stride(2) == 1 && out.stride(2) == 1 &&
          gate.stride(2) == 1 && (q.stride(0) & 3) == 0 &&
          (q.stride(1) & 3) == 0 && (out.stride(0) & 7) == 0 &&
          (out.stride(1) & 7) == 0 && (gate.stride(0) & 7) == 0 &&
          (gate.stride(1) & 7) == 0 && aligned(q, 7) && aligned(out, 15) &&
          aligned(gate, 15) && token_to_req.dim() == 1 &&
          positions.dim() == 1 && token_to_req.size(0) == rows64 &&
          positions.size(0) == rows64 && token_to_req.is_contiguous() &&
          positions.is_contiguous() && block_ids.dim() == 2 &&
          block_ids.size(0) == rows64 && block_ids.stride(1) == 1 &&
          block_table.dim() == 2 && block_table.stride(1) == 1,
      "invalid shape, alignment, or contiguity for q/out/gate/metadata");
  STD_TORCH_CHECK(
      k_cache.dim() == 4 && v_cache.dim() == 4 &&
          k_cache.size(0) == v_cache.size(0) &&
          k_cache.size(1) == v_cache.size(1) &&
          k_cache.size(2) == v_cache.size(2) &&
          k_cache.size(3) == kKVRowBytes && v_cache.size(3) == kKVRowBytes &&
          k_cache.stride(3) == 1 && v_cache.stride(3) == 1 &&
          k_cache.stride(0) == v_cache.stride(0) &&
          k_cache.stride(1) == v_cache.stride(1) &&
          k_cache.stride(2) == v_cache.stride(2) &&
          (k_cache.stride(0) & 15) == 0 && (k_cache.stride(1) & 15) == 0 &&
          (k_cache.stride(2) & 15) == 0 && aligned(k_cache, 15) &&
          aligned(v_cache, 15),
      "invalid KV cache layout or 16-byte alignment");

  const int rows = static_cast<int>(rows64);
  const int num_qo_heads = static_cast<int>(q.size(1));
  const int num_blocks = static_cast<int>(k_cache.size(0));
  const int page_size = static_cast<int>(k_cache.size(1));
  const int num_kv_heads = static_cast<int>(k_cache.size(2));
  const int block_topk = static_cast<int>(block_ids.size(1));
  const int num_requests = static_cast<int>(block_table.size(0));
  const int table_width = static_cast<int>(block_table.size(1));
  const int splits = static_cast<int>(num_splits);
  const int num_pairs = (rows + 1) / 2, num_slots = 2 * num_pairs;
  STD_TORCH_CHECK(
      num_kv_heads > 0 && num_qo_heads == num_kv_heads * 8 && page_size > 0 &&
          page_size % 4 == 0 && block_topk > 0 && block_topk <= 512 &&
          static_cast<int64_t>(table_width) * (page_size / 4) <= kMaxBlockId &&
          splits >= 1 && splits <= 32 && ws_u32.is_contiguous() &&
          ws_u32.size(0) >= num_slots && ws_u32.size(1) == kMaxUnionG2 &&
          ws_meta.is_contiguous() && ws_meta.numel() >= num_slots * 4,
      "invalid QSA NVFP4 geometry or workspace");
  if (splits > 1) {
    STD_TORCH_CHECK(
        partial_out.is_contiguous() &&
            partial_out.numel() >=
                static_cast<int64_t>(splits) * rows * num_qo_heads * kHeadDim &&
            partial_lse.is_contiguous() &&
            partial_lse.numel() >=
                static_cast<int64_t>(splits) * rows * num_qo_heads,
        "undersized split-K partial buffers");
  }

  const cudaStream_t stream = get_current_cuda_stream(dev_idx);
  int32_t* meta = static_cast<int32_t*>(ws_meta.data_ptr());
  int32_t *g_start = meta, *g_len = meta + num_slots,
          *g_req = meta + 2 * num_slots, *u_cnt = meta + 3 * num_slots;

  // clang-format off
  qsa_union_g2_kernel<<<dim3(num_pairs), dim3(128), 0, stream>>>(
      static_cast<const int32_t*>(block_ids.data_ptr()),
      static_cast<const int64_t*>(positions.data_ptr()),
      static_cast<const int32_t*>(token_to_req.data_ptr()),
      static_cast<uint32_t*>(ws_u32.data_ptr()), g_start, g_len, g_req, u_cnt,
      block_ids.stride(0), rows, num_requests, block_topk, num_pairs);

  qsa_nvfp4_g2_pingpong_kernel<<<dim3(num_slots, num_kv_heads, splits), dim3(128),
                                 sizeof(SmemG2PingPong), stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),
      static_cast<const uint8_t*>(k_cache.data_ptr()),
      static_cast<const uint8_t*>(v_cache.data_ptr()),
      static_cast<const uint32_t*>(ws_u32.data_ptr()), g_start, g_len, g_req,
      u_cnt, static_cast<const int32_t*>(block_table.data_ptr()),
      static_cast<const int64_t*>(positions.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
      static_cast<float*>(partial_out.data_ptr()),
      static_cast<float*>(partial_lse.data_ptr()), q.stride(0), q.stride(1),
      k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
      block_table.stride(0), out.stride(0), out.stride(1), gate.stride(0),
      gate.stride(1), (1.0f / 16.0f) * 1.4426950408889634f, rows, num_blocks,
      table_width, page_size >> 2, num_qo_heads, splits);
  // clang-format on

  cudaError_t err = cudaGetLastError();
  STD_TORCH_CHECK(err == cudaSuccess, "qwen4_exp_qsa_nvfp4_g2 launch failed: ",
                  cudaGetErrorString(err));
}

STABLE_TORCH_LIBRARY_IMPL(_C, CUDA, m) {
  m.impl("qwen4_exp_qsa_nvfp4_g2", TORCH_BOX(&qwen4_exp_qsa_nvfp4_g2));
}

}  // namespace
