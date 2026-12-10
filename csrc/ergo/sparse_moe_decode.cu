// Ergo's low-batch (at most VLLM_ERGO_SPARSE_DECODE_MAX_TOKENS tokens) routed
// expert path, written as one fused op:
//
//   sort the (token, local expert) pairs by expert -> expert-major MXFP8 GEMM1
//   reading each active expert's W1 rows once -> ReLU^2 + MXFP8 rounding with
//   the zero rows compacted out -> selective-row-gather MXFP4 W_down over the
//   retained rows -> per-expert output RMSNorm + top-k combine.
//
// W1 is read in place from the hybrid experts' TRT-LLM-layout tensor: the
// loader permutes output rows, so the kernel indexes natural row `i` through
// `w1_perm_inv[i]` and reads the natural-order scale copy.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <mutex>
#include <optional>

#include "../torch_utils.h"

namespace vllm {
namespace ergo {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kThreads = 256;
constexpr int kSortThreads = 256;
constexpr int kMaxLocalExperts = 256;
constexpr int kGemm1TileK = 32;   // output rows per CTA
constexpr int kGemm1Pairs = 8;    // pairs reusing one W1 row per pass
constexpr int kCompactThreads = 256;
constexpr int kGemvThreads = 128;  // 2 outputs/thread -> kTileD (128 B MXFP4)
constexpr int kTileD = 256;
constexpr int kChunkNnz = 64;

// Exact OCP MX UE8M0 -> IEEE-754 FP32 power-of-two conversion: 2^(u - 127).
__device__ __forceinline__ float ue8m0_to_fp32(uint8_t u) {
  uint32_t bits = (u == 0) ? 0x00400000u : (static_cast<uint32_t>(u) << 23);
  return __int_as_float(bits);
}

// OCP E2M1 code -> FP32, branch-free. Codes 0..7 are
// {0, .5, 1, 1.5, 2, 3, 4, 6}; bit 3 is the sign.
__device__ __forceinline__ float e2m1_to_fp32(uint32_t code) {
  const uint32_t c = code & 0xFu;
  uint32_t bits;
  if (c < 2u) {
    bits = (c == 0u) ? 0u : 0x3F000000u;  // 0.0 / 0.5
  } else {
    // (1 + 0.5 * (c & 1)) * 2^(c / 2 - 1)
    bits = ((c >> 1) + 126u) << 23;
    bits |= (c & 1u) ? 0x400000u : 0u;
  }
  return __uint_as_float(bits | ((c & 8u) << 28));
}

// FP8 E4M3 -> FP32. Every E4M3 value is exactly representable in FP16.
__device__ __forceinline__ float fp8_to_fp32(uint8_t q) {
  __half_raw raw =
      __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(q), __NV_E4M3);
  return __half2float(__ushort_as_half(raw.x));
}

// ceil(log2(x)) + 127 for x > 0, as a biased FP32 exponent.
__device__ __forceinline__ int ceil_log2_biased(float x) {
  const uint32_t bits = __float_as_uint(x);
  const int exponent = static_cast<int>((bits >> 23) & 0xFFu);
  const uint32_t mantissa = bits & 0x7FFFFFu;
  return exponent == 0 ? 0 : exponent + (mantissa != 0u ? 1 : 0);
}

// -----------------------------------------------------------------------------
// Local-pair sorting: counting sort of `local_ids` by local expert.
// Grid: (1), Block: (kSortThreads). `offsets` is the exclusive prefix sum.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kSortThreads) ergo_sort_local_pairs_kernel(
    const int32_t* __restrict__ local_ids,  // [pairs]
    int32_t* __restrict__ pair_order,       // [pairs]
    int32_t* __restrict__ offsets,          // [experts + 1]
    int pairs,
    int experts) {
  __shared__ int s_count[kMaxLocalExperts + 1];
  __shared__ int s_write[kMaxLocalExperts + 1];
  const int tid = threadIdx.x;

  for (int e = tid; e <= experts; e += kSortThreads) {
    s_count[e] = 0;
  }
  __syncthreads();

  for (int i = tid; i < pairs; i += kSortThreads) {
    const int e = local_ids[i];
    if (e >= 0) {
      atomicAdd(&s_count[e], 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int sum = 0;
    for (int e = 0; e < experts; ++e) {
      offsets[e] = sum;
      s_write[e] = sum;
      sum += s_count[e];
    }
    offsets[experts] = sum;
  }
  __syncthreads();

  for (int i = tid; i < pairs; i += kSortThreads) {
    const int e = local_ids[i];
    if (e >= 0) {
      pair_order[atomicAdd(&s_write[e], 1)] = i;
    }
  }
}

// -----------------------------------------------------------------------------
// Expert-major MXFP8 GEMM1. Grid: (inter / kGemm1TileK, experts), Block:
// (kThreads). Each CTA owns kGemm1TileK output rows of one expert and reuses
// each W1 row across the pairs routed to that expert.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads) ergo_mxfp4_gemm1_kernel(
    const uint8_t* __restrict__ xq,        // [tokens, hidden] E4M3
    const uint8_t* __restrict__ xs,        // [tokens, hidden / 32] UE8M0
    const int32_t* __restrict__ pair_order,  // [pairs]
    const int32_t* __restrict__ offsets,     // [experts + 1]
    const uint8_t* __restrict__ w1,          // [experts, inter, hidden / 2]
    const int32_t* __restrict__ w1_perm_inv, // [inter]
    const uint8_t* __restrict__ w1_scale,    // [experts, inter, hidden / 32]
    bf16* __restrict__ a,                    // [max_pairs, inter]
    int topk,
    int hidden,
    int inter) {
  const int tile = blockIdx.x;
  const int expert = blockIdx.y;
  const int start = offsets[expert];
  const int end = offsets[expert + 1];
  if (start == end) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_begin = tile * kGemm1TileK;
  const int row_end = min(inter, row_begin + kGemm1TileK);

  extern __shared__ uint8_t smem[];
  uint8_t* s_x = smem;                                  // [kGemm1Pairs, hidden]
  uint8_t* s_xs = smem + kGemm1Pairs * hidden;          // [kGemm1Pairs, hidden/32]
  const int x_scales = hidden / 32;

  const uint8_t* w_expert =
      w1 + static_cast<int64_t>(expert) * inter * (hidden / 2);
  const uint8_t* s_expert =
      w1_scale + static_cast<int64_t>(expert) * inter * (hidden / 32);

  for (int chunk = start; chunk < end; chunk += kGemm1Pairs) {
    const int pc = min(kGemm1Pairs, end - chunk);
    for (int p = 0; p < pc; ++p) {
      const int token = pair_order[chunk + p] / topk;
      const uint8_t* src_x = xq + static_cast<int64_t>(token) * hidden;
      uint8_t* dst_x = s_x + p * hidden;
      const uint8_t* src_s = xs + static_cast<int64_t>(token) * x_scales;
      uint8_t* dst_s = s_xs + p * x_scales;
      for (int h = tid; h < hidden; h += kThreads) {
        dst_x[h] = src_x[h];
      }
      for (int h = tid; h < x_scales; h += kThreads) {
        dst_s[h] = src_s[h];
      }
    }
    __syncthreads();

    for (int row = row_begin + warp; row < row_end; row += kThreads / 32) {
      const uint8_t* wrow =
          w_expert + static_cast<int64_t>(w1_perm_inv[row]) * (hidden / 2);
      const uint8_t* srow =
          s_expert + static_cast<int64_t>(row) * (hidden / 32);

      float acc[kGemm1Pairs];
#pragma unroll
      for (int p = 0; p < kGemm1Pairs; ++p) {
        acc[p] = 0.0f;
      }

      // One warp per output row; lane `l` covers the h blocks l, l + 32, ...
      for (int hb = lane; hb < x_scales; hb += 32) {
        const int h = hb * 32;
        const uint4 packed = *reinterpret_cast<const uint4*>(wrow + (h >> 1));
        const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
        const float w_scale = ue8m0_to_fp32(srow[hb]);

        float x_scale[kGemm1Pairs];
#pragma unroll
        for (int p = 0; p < kGemm1Pairs; ++p) {
          x_scale[p] = p < pc
                           ? ue8m0_to_fp32(s_xs[p * x_scales + hb])
                           : 0.0f;
        }

#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t word = words[j];
#pragma unroll
          for (int b = 0; b < 8; ++b) {
            const float w = e2m1_to_fp32((word >> (4 * b)) & 0xFu) * w_scale;
            const int hi = j * 8 + b;
#pragma unroll
            for (int p = 0; p < kGemm1Pairs; ++p) {
              if (p < pc) {
                const float xv =
                    fp8_to_fp32(s_x[p * hidden + h + hi]) * x_scale[p];
                acc[p] = fmaf(w, xv, acc[p]);
              }
            }
          }
        }
      }

#pragma unroll
      for (int p = 0; p < kGemm1Pairs; ++p) {
        if (p < pc) {
          float sum = acc[p];
#pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
          }
          if (lane == 0) {
            a[static_cast<int64_t>(pair_order[chunk + p]) * inter + row] =
                __float2bfloat16(sum);
          }
        }
      }
    }
    __syncthreads();
  }
}

// -----------------------------------------------------------------------------
// ReLU^2 + MXFP8 rounding + warp-aggregated non-zero compaction.
// Grid: (pairs), Block: (kCompactThreads). One warp covers 32 consecutive K
// columns, i.e. exactly one MXFP8 block.
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kCompactThreads)
    ergo_relu2_compact_mxfp8_kernel(
        const bf16* __restrict__ a,        // [pairs, inter]
        const int32_t* __restrict__ local_ids,  // [pairs]
        int32_t* __restrict__ nz_indices,  // [pairs, inter]
        float* __restrict__ nz_values,     // [pairs, inter], dequantized MXFP8
        int32_t* __restrict__ nnz_counts,  // [pairs]
        float* __restrict__ sq_sums,       // [pairs]
        int inter) {
  __shared__ int s_nnz;
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid & 31;

  if (tid == 0) {
    s_nnz = 0;
    sq_sums[m] = 0.0f;
  }
  __syncthreads();

  // A remote expert's route was never computed; it contributes nothing.
  if (local_ids[m] < 0) {
    if (tid == 0) {
      nnz_counts[m] = 0;
    }
    return;
  }

  const bf16* a_row = a + static_cast<int64_t>(m) * inter;
  int32_t* idx_row = nz_indices + static_cast<int64_t>(m) * inter;
  float* val_row = nz_values + static_cast<int64_t>(m) * inter;

  // The loop bound is uniform across the block, so every lane reaches the
  // ballot; out-of-range lanes contribute zeros.
  for (int base = 0; base < inter; base += kCompactThreads) {
    const int k = base + tid;
    const bool in_range = k < inter;
    const float v = in_range ? __bfloat162float(a_row[k]) : 0.0f;
    float v2 = v > 0.0f ? v * v : 0.0f;
    // The reference squares in BF16 before quantizing.
    v2 = __bfloat162float(__float2bfloat16(v2));

    float amax = fabsf(v2);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset));
    }
    const int scale_biased =
        amax > 0.0f ? ceil_log2_biased(amax * (1.0f / 448.0f)) : 0;
    const int u = min(max(scale_biased, 0), 254);
    const float descale =
        u == 0 ? __uint_as_float(0x00400000u)
               : __uint_as_float(static_cast<uint32_t>(u) << 23);
    const __nv_fp8_storage_t q =
        __nv_cvt_float_to_fp8(v2 / descale, __NV_SATFINITE, __NV_E4M3);
    const float dq = fp8_to_fp32(static_cast<uint8_t>(q)) * descale;

    const bool active = in_range && v > 0.0f;
    const uint32_t mask = __ballot_sync(0xffffffffu, active);
    if (mask == 0u) continue;

    const int first_lane = __ffs(mask) - 1;
    int warp_base = 0;
    if (lane == first_lane) {
      warp_base = atomicAdd(&s_nnz, __popc(mask));
    }
    warp_base = __shfl_sync(0xffffffffu, warp_base, first_lane);

    if (active) {
      const int offset = warp_base + __popc(mask & ((1u << lane) - 1u));
      idx_row[offset] = k;
      val_row[offset] = dq;
    }
  }

  __syncthreads();
  if (tid == 0) {
    nnz_counts[m] = s_nnz;
  }
}

// -----------------------------------------------------------------------------
// Selective-row-gather SpMV over MXFP4 experts.
// W_down: [experts, inter, hidden / 2] (low nibble = 2t, high nibble = 2t+1)
// scales: [experts, inter, hidden / 32] (UE8M0 along D)
// Grid: (hidden / kTileD, pairs), Block: (kGemvThreads).
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(kGemvThreads)
    ergo_sparse_wdown_mxfp4_kernel(
        const int32_t* __restrict__ nz_indices,     // [pairs, inter]
        const float* __restrict__ nz_values,        // [pairs, inter]
        const int32_t* __restrict__ nnz_counts,     // [pairs]
        const int32_t* __restrict__ pair_expert_id, // [pairs]
        const uint8_t* __restrict__ w_down,         // [experts, inter, hidden/2]
        const uint8_t* __restrict__ w_down_scale,   // [experts, inter, hidden/32]
        float* __restrict__ v_raw,                  // [pairs, hidden]
        float* __restrict__ sq_sums,                // [pairs]
        int inter,
        int hidden) {
  __shared__ int32_t s_idx[kChunkNnz];
  __shared__ float s_val[kChunkNnz];
  __shared__ float s_warp_sq[kGemvThreads / 32];

  const int tile_d = blockIdx.x;
  const int m = blockIdx.y;
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp_id = tid / 32;

  const int e = pair_expert_id[m];
  const int d0 = tile_d * kTileD + 2 * tid;
  if (e < 0) {
    v_raw[static_cast<int64_t>(m) * hidden + d0] = 0.0f;
    v_raw[static_cast<int64_t>(m) * hidden + d0 + 1] = 0.0f;
    return;
  }

  const int nnz = nnz_counts[m];

  // 64-bit offsets: 256 experts * 4096 * 4096 bytes == 4 GiB.
  const int64_t w_stride_k = hidden / 2;
  const int64_t s_stride_k = hidden / 32;
  const uint8_t* w_expert =
      w_down + static_cast<int64_t>(e) * inter * w_stride_k +
      tile_d * (kTileD / 2);
  const uint8_t* s_expert =
      w_down_scale + static_cast<int64_t>(e) * inter * s_stride_k +
      tile_d * (kTileD / 32);

  const int32_t* idx_row = nz_indices + static_cast<int64_t>(m) * inter;
  const float* val_row = nz_values + static_cast<int64_t>(m) * inter;
  const int scale_subidx = tid >> 4;  // 16 threads (32 FP4 outputs) per scale

  float acc0 = 0.0f;
  float acc1 = 0.0f;

  for (int base = 0; base < nnz; base += kChunkNnz) {
    const int chunk = min(kChunkNnz, nnz - base);
    if (tid < chunk) {
      s_idx[tid] = idx_row[base + tid];
      s_val[tid] = val_row[base + tid];
    }
    __syncthreads();

#pragma unroll 4
    for (int i = 0; i < chunk; ++i) {
      const int64_t k = s_idx[i];
      const float z = s_val[i];

      // One 128 B coalesced load across the block + an L1-broadcast scale.
      const uint8_t packed_byte = __ldg(&w_expert[k * w_stride_k + tid]);
      const uint8_t u_scale = __ldg(&s_expert[k * s_stride_k + scale_subidx]);

      const float w0 = e2m1_to_fp32(packed_byte & 0xFu);
      const float w1 = e2m1_to_fp32(packed_byte >> 4);
      const float z_scaled = z * ue8m0_to_fp32(u_scale);

      acc0 = fmaf(z_scaled, w0, acc0);
      acc1 = fmaf(z_scaled, w1, acc1);
    }
    __syncthreads();
  }

  const int64_t out_idx = static_cast<int64_t>(m) * hidden + d0;
  v_raw[out_idx] = acc0;
  v_raw[out_idx + 1] = acc1;

  // Block reduction of the row's sum of squares -> one FP32 atomic per CTA.
  float sq = acc0 * acc0 + acc1 * acc1;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    sq += __shfl_down_sync(0xffffffffu, sq, offset);
  }
  if (lane == 0) s_warp_sq[warp_id] = sq;
  __syncthreads();

  if (warp_id == 0) {
    float block_sq = (lane < (kGemvThreads / 32)) ? s_warp_sq[lane] : 0.0f;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      block_sq += __shfl_down_sync(0xffffffffu, block_sq, offset);
    }
    if (lane == 0) {
      atomicAdd(&sq_sums[m], block_sq);
    }
  }
}

// -----------------------------------------------------------------------------
// Per-expert FP32 RMSNorm + routing weight + top-k combine.
// Grid: (hidden / 256, tokens), Block: (256).
// `norm_weights` is indexed by the local expert slot; entries for remote
// experts are negative and skipped.
// -----------------------------------------------------------------------------
__global__ void ergo_rmsnorm_combine_kernel(
    const float* __restrict__ v_raw,         // [pairs, hidden]
    const float* __restrict__ sq_sums,       // [pairs]
    const int32_t* __restrict__ topk_ids,    // [tokens, topk]
    const float* __restrict__ topk_weights,  // [tokens, topk]
    const float* __restrict__ norm_weights,  // [experts, hidden]
    bf16* __restrict__ out,                  // [tokens, hidden]
    int hidden,
    int topk,
    float eps,
    bool round_routes) {
  const int d = blockIdx.x * 256 + threadIdx.x;
  const int b = blockIdx.y;
  if (d >= hidden) return;

  const float inv_d = 1.0f / static_cast<float>(hidden);
  float sum = 0.0f;

  for (int r = 0; r < topk; ++r) {
    const int m = b * topk + r;
    const int e = topk_ids[m];
    if (e < 0) continue;

    float v = v_raw[static_cast<int64_t>(m) * hidden + d];
    const float inv_rms = rsqrtf(sq_sums[m] * inv_d + eps);
    const float gamma = norm_weights[static_cast<int64_t>(e) * hidden + d];
    v = v * inv_rms * gamma;
    if (round_routes) {
      // Matches the reference's per-route BF16 rounding before the sum.
      v = __bfloat162float(__float2bfloat16(v));
    }
    sum = fmaf(topk_weights[m], v, sum);
  }

  out[static_cast<int64_t>(b) * hidden + d] = __float2bfloat16(sum);
}

constexpr size_t kAlign = 256;

inline uint8_t* carve(uint8_t* base, size_t& offset, size_t bytes) {
  offset = (offset + kAlign - 1) & ~(kAlign - 1);
  uint8_t* ptr = base + offset;
  offset += bytes;
  return ptr;
}

inline size_t workspace_bytes(int64_t max_pairs, int64_t inter, int64_t hidden,
                              int64_t experts) {
  size_t offset = 0;
  auto take = [&](size_t bytes) {
    offset = (offset + kAlign - 1) & ~(kAlign - 1);
    offset += bytes;
  };
  take(static_cast<size_t>(experts + 1) * sizeof(int32_t));  // offsets
  take(static_cast<size_t>(max_pairs) * sizeof(int32_t));    // pair order
  take(static_cast<size_t>(max_pairs * inter) * sizeof(bf16));  // A
  take(static_cast<size_t>(max_pairs * inter) * sizeof(int32_t));  // indices
  take(static_cast<size_t>(max_pairs * inter) * sizeof(float));  // values
  take(static_cast<size_t>(max_pairs * hidden) * sizeof(float));  // V_raw
  take(static_cast<size_t>(max_pairs) * sizeof(int32_t));  // nnz
  take(static_cast<size_t>(max_pairs) * sizeof(float));    // sq_sums
  return offset;
}

}  // namespace
}  // namespace ergo
}  // namespace vllm

int64_t ergo_sparse_moe_decode_workspace_bytes(int64_t max_pairs,
                                               int64_t inter, int64_t hidden,
                                               int64_t experts) {
  return static_cast<int64_t>(vllm::ergo::workspace_bytes(
      max_pairs, inter, hidden, experts));
}

void ergo_sparse_moe_decode(
    torch::stable::Tensor& out, torch::stable::Tensor const& xq,
    torch::stable::Tensor const& xs,
    torch::stable::Tensor const& local_ids,
    torch::stable::Tensor const& topk_weights,
    torch::stable::Tensor const& w1,
    torch::stable::Tensor const& w1_perm_inv,
    torch::stable::Tensor const& w1_scale,
    torch::stable::Tensor const& w_down,
    torch::stable::Tensor const& w_down_scale,
    torch::stable::Tensor const& norm_weights,
    torch::stable::Tensor& workspace, int64_t max_pairs,
    int64_t num_local_experts, int64_t topk, double eps,
    bool round_routes) {
  using torch::headeronly::ScalarType;
  const int device = out.get_device_index();
  torch::stable::accelerator::DeviceGuard const device_guard(device);
  const cudaStream_t stream = get_current_cuda_stream(device);

  STD_TORCH_CHECK(out.dim() == 2 && out.is_contiguous() &&
                      out.scalar_type() == ScalarType::BFloat16,
                  "ergo_sparse_moe_decode: out must be contiguous BF16");
  STD_TORCH_CHECK(xq.dim() == 2 && xq.is_contiguous() &&
                      xq.scalar_type() == ScalarType::Byte,
                  "ergo_sparse_moe_decode: xq must be contiguous uint8 E4M3");
  STD_TORCH_CHECK(xs.dim() == 2 && xs.is_contiguous() &&
                      xs.scalar_type() == ScalarType::Byte,
                  "ergo_sparse_moe_decode: xs must be contiguous uint8 UE8M0");
  STD_TORCH_CHECK(local_ids.dim() == 2 && local_ids.is_contiguous() &&
                      local_ids.scalar_type() == ScalarType::Int,
                  "ergo_sparse_moe_decode: local_ids must be contiguous int32");
  STD_TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.is_contiguous() &&
                      topk_weights.scalar_type() == ScalarType::Float,
                  "ergo_sparse_moe_decode: topk_weights must be float32");
  STD_TORCH_CHECK(w1.dim() == 3 && w1.is_contiguous() &&
                      w1.scalar_type() == ScalarType::Byte,
                  "ergo_sparse_moe_decode: w1 must be contiguous uint8");
  STD_TORCH_CHECK(w1_perm_inv.dim() == 1 &&
                      w1_perm_inv.scalar_type() == ScalarType::Int,
                  "ergo_sparse_moe_decode: w1_perm_inv must be int32");
  STD_TORCH_CHECK(w1_scale.dim() == 3 && w1_scale.is_contiguous() &&
                      w1_scale.scalar_type() == ScalarType::Byte,
                  "ergo_sparse_moe_decode: w1_scale must be contiguous uint8");
  STD_TORCH_CHECK(w_down.dim() == 3 && w_down.is_contiguous() &&
                      w_down.scalar_type() == ScalarType::Byte,
                  "ergo_sparse_moe_decode: w_down must be contiguous uint8");
  STD_TORCH_CHECK(w_down_scale.dim() == 3 && w_down_scale.is_contiguous() &&
                      w_down_scale.scalar_type() == ScalarType::Byte,
                  "ergo_sparse_moe_decode: w_down_scale must be uint8");
  STD_TORCH_CHECK(norm_weights.dim() == 2 && norm_weights.is_contiguous() &&
                      norm_weights.scalar_type() == ScalarType::Float,
                  "ergo_sparse_moe_decode: norm_weights must be float32");
  STD_TORCH_CHECK(workspace.is_contiguous() &&
                      workspace.scalar_type() == ScalarType::Byte,
                  "ergo_sparse_moe_decode: workspace must be uint8");

  const int64_t tokens = local_ids.size(0);
  const int64_t pairs = tokens * topk;
  const int64_t hidden = xq.size(1);
  const int64_t inter = w1.size(1);
  const int64_t experts = w1.size(0);

  STD_TORCH_CHECK(topk == local_ids.size(1) && topk_weights.size(0) == tokens &&
                      topk_weights.size(1) == topk,
                  "ergo_sparse_moe_decode: routing shape mismatch");
  STD_TORCH_CHECK(num_local_experts == experts &&
                      experts <= vllm::ergo::kMaxLocalExperts,
                  "ergo_sparse_moe_decode: unsupported local expert count");
  STD_TORCH_CHECK(pairs <= max_pairs,
                  "ergo_sparse_moe_decode: pair count exceeds the workspace");
  STD_TORCH_CHECK(hidden % 32 == 0 && hidden % vllm::ergo::kTileD == 0 &&
                      inter % 32 == 0,
                  "ergo_sparse_moe_decode: H must be a multiple of 256 and "
                  "H, K multiples of 32");
  STD_TORCH_CHECK(xq.size(0) == tokens && xs.size(0) == tokens &&
                      xs.size(1) == hidden / 32,
                  "ergo_sparse_moe_decode: activation shape mismatch");
  STD_TORCH_CHECK(w1.size(2) == hidden / 2 && w1_scale.size(1) == inter &&
                      w1_scale.size(2) == hidden / 32 &&
                      w1_perm_inv.numel() == inter,
                  "ergo_sparse_moe_decode: W1 shape mismatch");
  STD_TORCH_CHECK(w_down.size(1) == inter && w_down.size(2) == hidden / 2 &&
                      w_down_scale.size(1) == inter &&
                      w_down_scale.size(2) == hidden / 32,
                  "ergo_sparse_moe_decode: W_down shape mismatch");
  STD_TORCH_CHECK(norm_weights.size(1) == hidden &&
                      out.size(0) == tokens && out.size(1) == hidden,
                  "ergo_sparse_moe_decode: output shape mismatch");

  const int64_t required = static_cast<int64_t>(vllm::ergo::workspace_bytes(
      max_pairs, inter, hidden, experts));
  STD_TORCH_CHECK(workspace.numel() >= required,
                  "ergo_sparse_moe_decode: workspace too small");
  if (pairs == 0) return;

  using namespace vllm::ergo;
  uint8_t* base = static_cast<uint8_t*>(workspace.data_ptr());
  size_t offset = 0;
  int32_t* expert_offsets =
      reinterpret_cast<int32_t*>(carve(base, offset, (experts + 1) * 4));
  int32_t* pair_order =
      reinterpret_cast<int32_t*>(carve(base, offset, max_pairs * 4));
  bf16* a = reinterpret_cast<bf16*>(
      carve(base, offset, max_pairs * inter * sizeof(bf16)));
  int32_t* nz_indices = reinterpret_cast<int32_t*>(
      carve(base, offset, max_pairs * inter * sizeof(int32_t)));
  float* nz_values = reinterpret_cast<float*>(
      carve(base, offset, max_pairs * inter * sizeof(float)));
  float* v_raw = reinterpret_cast<float*>(
      carve(base, offset, max_pairs * hidden * sizeof(float)));
  int32_t* nnz = reinterpret_cast<int32_t*>(
      carve(base, offset, max_pairs * sizeof(int32_t)));
  float* sq_sums =
      reinterpret_cast<float*>(carve(base, offset, max_pairs * sizeof(float)));
  STD_TORCH_CHECK(offset <= static_cast<size_t>(workspace.numel()),
                  "ergo_sparse_moe_decode: workspace carve overflow");

  const int64_t smem = static_cast<int64_t>(kGemm1Pairs) *
                       (hidden + hidden / 32) * sizeof(uint8_t);
  STD_TORCH_CHECK(smem <= 96 * 1024,
                  "ergo_sparse_moe_decode: activation too wide for the GEMM1 "
                  "shared-memory staging");
  static std::once_flag gemm1_smem_flag;
  std::call_once(gemm1_smem_flag, [] {
    STD_TORCH_CHECK(
        cudaFuncSetAttribute(vllm::ergo::ergo_mxfp4_gemm1_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             96 * 1024) == cudaSuccess,
        "ergo_sparse_moe_decode: failed to raise the GEMM1 shared-memory "
        "limit");
  });

  ergo_sort_local_pairs_kernel<<<1, kSortThreads, 0, stream>>>(
      static_cast<int32_t const*>(local_ids.data_ptr()), pair_order,
      expert_offsets, static_cast<int>(pairs), static_cast<int>(experts));

  dim3 const gemm1_grid(static_cast<unsigned>(inter / kGemm1TileK),
                        static_cast<unsigned>(experts));
  ergo_mxfp4_gemm1_kernel<<<gemm1_grid, kThreads, smem, stream>>>(
      static_cast<uint8_t const*>(xq.data_ptr()),
      static_cast<uint8_t const*>(xs.data_ptr()), pair_order, expert_offsets,
      static_cast<uint8_t const*>(w1.data_ptr()),
      static_cast<int32_t const*>(w1_perm_inv.data_ptr()),
      static_cast<uint8_t const*>(w1_scale.data_ptr()), a,
      static_cast<int>(topk), static_cast<int>(hidden), static_cast<int>(inter));

  ergo_relu2_compact_mxfp8_kernel<<<static_cast<unsigned>(pairs),
                                    kCompactThreads, 0, stream>>>(
      a, static_cast<int32_t const*>(local_ids.data_ptr()), nz_indices,
      nz_values, nnz, sq_sums, static_cast<int>(inter));

  dim3 const gemv_grid(static_cast<unsigned>(hidden / kTileD),
                       static_cast<unsigned>(pairs));
  ergo_sparse_wdown_mxfp4_kernel<<<gemv_grid, kGemvThreads, 0, stream>>>(
      nz_indices, nz_values, nnz,
      static_cast<int32_t const*>(local_ids.data_ptr()),
      static_cast<uint8_t const*>(w_down.data_ptr()),
      static_cast<uint8_t const*>(w_down_scale.data_ptr()), v_raw, sq_sums,
      static_cast<int>(inter), static_cast<int>(hidden));

  dim3 const combine_grid(static_cast<unsigned>(hidden / 256),
                          static_cast<unsigned>(tokens));
  ergo_rmsnorm_combine_kernel<<<combine_grid, 256, 0, stream>>>(
      v_raw, sq_sums, static_cast<int32_t const*>(local_ids.data_ptr()),
      static_cast<float const*>(topk_weights.data_ptr()),
      static_cast<float const*>(norm_weights.data_ptr()),
      static_cast<bf16*>(out.data_ptr()), static_cast<int>(hidden),
      static_cast<int>(topk), static_cast<float>(eps), round_routes);
  STD_TORCH_CHECK(cudaGetLastError() == cudaSuccess,
                  "ergo_sparse_moe_decode launch failed");
}
