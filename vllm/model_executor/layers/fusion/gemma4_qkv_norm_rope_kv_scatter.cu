// SPDX-License-Identifier: Apache-2.0
// Vectorized Blackwell (SM100+) CUDA kernel fusing Gemma 4 QKV post-projection:
//   - Q: RMSNorm (with q_norm_w) + NeoX proportional partial RoPE + FP8 E4M3 (or BF16) store
//   - K: RMSNorm (with k_norm_w) + NeoX proportional partial RoPE + FP8 E4M3 paged KV scatter
//   - V: RMSNorm (weightless) + FP8 E4M3 paged KV scatter
//
// On full-attention k_eq_v layers (attention_k_eq_v=True), qkv_proj omits the duplicate
// k_proj slice ([T, (H_q + H_kv) * D] instead of [T, (H_q + 2*H_kv) * D]); one warp per
// KV head loads the raw vector once, computes rsqrt once, writes FP8 V, then applies
// k_norm_w + partial RoPE and writes FP8 K.
//
// Also supports optional scratch K/V output (FP8 E4M3) for tree-tail tokens
// in [tree_token_start, tree_token_end), matching the paged FP8 KV cache bit-for-bit.
//
// Single-store mode (k_eq_v layers, head_dim 512, launch_..._single_store_v1):
// with r = rope_angles, R = {0..r-1, 256..256+r-1} the rotated dims and U the
// other 512 - 2r, each KV head and token is one FP8 row of 512 + 2r bytes, all
// at scale 1.0:
//   [u[R] | u[U] | RoPE(u)[R]],  u = bf16(x * inv_rms)
// V reads row[0:512] = u[P_V] with P_V = R ++ U, and K reads row[2r:512+2r] =
// RoPE(u)[P_K] with P_K = U ++ R; the layer's k_norm weight, constant per
// layer, is applied as the attention's k_scale instead. Q is stored in P_K
// order so q.k is unchanged. Scratch K/V get the K and V views of that row.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

namespace {

static bool gemma4_pdl_enabled() {
    static const bool enabled = []() {
        const char* env = getenv("VLLM_GEMMA4_PDL");
        return env == nullptr || env[0] != '0';
    }();
    return enabled;
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ uint32_t pack_fp8x4(float a, float b, float c, float d) {
    uint32_t r0 = static_cast<uint32_t>(__nv_cvt_float_to_fp8(a, __NV_SATFINITE, __NV_E4M3));
    uint32_t r1 = static_cast<uint32_t>(__nv_cvt_float_to_fp8(b, __NV_SATFINITE, __NV_E4M3));
    uint32_t r2 = static_cast<uint32_t>(__nv_cvt_float_to_fp8(c, __NV_SATFINITE, __NV_E4M3));
    uint32_t r3 = static_cast<uint32_t>(__nv_cvt_float_to_fp8(d, __NV_SATFINITE, __NV_E4M3));
    return r0 | (r1 << 8) | (r2 << 16) | (r3 << 24);
}

__device__ __forceinline__ float rcp_approx_ftz(float a) {
    float b;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(b) : "f"(a));
    return b;
}

__device__ __forceinline__ uint16_t pack_fp4x4(float a, float b, float c, float d) {
    uint32_t out;
    asm volatile(
        "{\n"
        ".reg .b8 b0;\n"
        ".reg .b8 b1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "mov.b32 %0, {b0, b1, b0, b1};\n"
        "}"
        : "=r"(out)
        : "f"(a), "f"(b), "f"(c), "f"(d));
    return static_cast<uint16_t>(out & 0xffffu);
}

// Match csrc/nvfp4_kv_cache_kernels.cu::swizzle_scale_offset for SM100 trtllm-gen V scales.
__device__ __forceinline__ int swizzle_nvfp4_v_scale_offset(
    int t, int s, int scale_dim) {
    const int s_group = scale_dim / 4;
    const int swizzled_t = (t / 4) * 4 + (s / s_group);
    const int swizzled_s = (s % s_group) * 4 + (t % 4);
    return swizzled_t * scale_dim + swizzled_s;
}

template <int HEAD_DIM, bool K_EQ_V, bool Q_OUT_FP8, bool COS_SIN_FP32,
          bool SINGLE_STORE = false, bool KV_NVFP4 = false>
__global__ void gemma4_qkv_norm_rope_kv_scatter_kernel(
    const __nv_bfloat16* __restrict__ qkv_ptr,
    const int64_t* __restrict__ positions_ptr,
    const void* __restrict__ cos_sin_ptr,
    const __nv_bfloat16* __restrict__ q_norm_w_ptr,
    const __nv_bfloat16* __restrict__ k_norm_w_ptr,
    const int64_t* __restrict__ slot_mapping_ptr,
    const float* __restrict__ q_scale_ptr,
    const float* __restrict__ k_scale_ptr,
    const float* __restrict__ v_scale_ptr,
    void* __restrict__ q_out_ptr,
    uint8_t* __restrict__ kv_cache_ptr,
    uint8_t* __restrict__ k_scratch_ptr,
    uint8_t* __restrict__ v_scratch_ptr,
    int64_t num_tokens,
    int64_t num_slot_tokens,
    int64_t tree_token_start,
    int64_t tree_token_end,
    int num_q_heads,
    int num_kv_heads,
    int rope_angles,
    int block_size,
    int64_t kv_stride_block,
    int64_t kv_stride_head,
    int64_t kv_stride_tok,
    float eps) {
    // 1 warp (32 lanes) per head; 4 warps per CTA.
    // HEAD_DIM is 256 (P=4 pairs/lane) or 512 (P=8 pairs/lane).
    constexpr int HALF = HEAD_DIM / 2;
    constexpr int P = HALF / 32;  // 4 for D=256, 8 for D=512

    const int lane = static_cast<int>(threadIdx.x);
    const int head_global = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.y)
                          + static_cast<int>(threadIdx.y);
    const int64_t tok = static_cast<int64_t>(blockIdx.y);

    const int total_work_heads = K_EQ_V ? (num_q_heads + num_kv_heads)
                                        : (num_q_heads + 2 * num_kv_heads);
    if (tok >= num_tokens || head_global >= total_work_heads) {
        return;
    }

    const int64_t qkv_stride = static_cast<int64_t>(total_work_heads) * HEAD_DIM;
    const __nv_bfloat16* head_src = qkv_ptr + tok * qkv_stride
                                  + static_cast<int64_t>(head_global) * HEAD_DIM;

    const int col_base = lane * P;
    float x0[P];
    float x1[P];
    float sum_sq = 0.0f;

    // PDL: wait for upstream qkv_proj GEMM before reading qkv_ptr.
    pdl_wait();

    // Vectorized load of [col_base .. col_base + P) and [HALF + col_base .. HALF + col_base + P).
    if constexpr (P == 4) {
        const uint2 v0 = *reinterpret_cast<const uint2*>(head_src + col_base);
        const uint2 v1 = *reinterpret_cast<const uint2*>(head_src + HALF + col_base);
        const uint32_t r0[2] = {v0.x, v0.y};
        const uint32_t r1[2] = {v1.x, v1.y};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0[i]));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1[i]));
            x0[2 * i] = f0.x;
            x0[2 * i + 1] = f0.y;
            x1[2 * i] = f1.x;
            x1[2 * i + 1] = f1.y;
            sum_sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        }
    } else {
        const uint4 v0 = *reinterpret_cast<const uint4*>(head_src + col_base);
        const uint4 v1 = *reinterpret_cast<const uint4*>(head_src + HALF + col_base);
        const uint32_t r0[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t r1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0[i]));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1[i]));
            x0[2 * i] = f0.x;
            x0[2 * i + 1] = f0.y;
            x1[2 * i] = f1.x;
            x1[2 * i + 1] = f1.y;
            sum_sq += f0.x * f0.x + f0.y * f0.y + f1.x * f1.x + f1.y * f1.y;
        }
    }

    sum_sq = warp_reduce_sum(sum_sq);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(HEAD_DIM)) + eps);

    // Helper lambda to load cos/sin for this lane if col_base < rope_angles.
    auto load_cos_sin = [&](int64_t pos, float cos_v[P], float sin_v[P]) {
        if constexpr (COS_SIN_FP32) {
            const float* cs = reinterpret_cast<const float*>(cos_sin_ptr) + pos * HEAD_DIM;
#pragma unroll
            for (int p = 0; p < P; ++p) {
                cos_v[p] = __ldg(cs + col_base + p);
                sin_v[p] = __ldg(cs + HALF + col_base + p);
            }
        } else {
            const __nv_bfloat16* cs =
                reinterpret_cast<const __nv_bfloat16*>(cos_sin_ptr) + pos * HEAD_DIM;
#pragma unroll
            for (int p = 0; p < P; ++p) {
                cos_v[p] = __bfloat162float(__ldg(cs + col_base + p));
                sin_v[p] = __bfloat162float(__ldg(cs + HALF + col_base + p));
            }
        }
    };

    auto load_weight = [&](const __nv_bfloat16* w_ptr, float w0[P], float w1[P]) {
        if constexpr (P == 4) {
            const uint2 u0 = *reinterpret_cast<const uint2*>(w_ptr + col_base);
            const uint2 u1 = *reinterpret_cast<const uint2*>(w_ptr + HALF + col_base);
            const uint32_t r0[2] = {u0.x, u0.y};
            const uint32_t r1[2] = {u1.x, u1.y};
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0[i]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1[i]));
                w0[2 * i] = f0.x; w0[2 * i + 1] = f0.y;
                w1[2 * i] = f1.x; w1[2 * i + 1] = f1.y;
            }
        } else {
            const uint4 u0 = *reinterpret_cast<const uint4*>(w_ptr + col_base);
            const uint4 u1 = *reinterpret_cast<const uint4*>(w_ptr + HALF + col_base);
            const uint32_t r0[4] = {u0.x, u0.y, u0.z, u0.w};
            const uint32_t r1[4] = {u1.x, u1.y, u1.z, u1.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r0[i]));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r1[i]));
                w0[2 * i] = f0.x; w0[2 * i + 1] = f0.y;
                w1[2 * i] = f1.x; w1[2 * i + 1] = f1.y;
            }
        }
    };

    auto store_fp8_halves = [&](uint8_t* dst, const float y0[P], const float y1[P], float inv_sc) {
        if constexpr (P == 4) {
            *reinterpret_cast<uint32_t*>(dst + col_base) =
                pack_fp8x4(y0[0] * inv_sc, y0[1] * inv_sc, y0[2] * inv_sc, y0[3] * inv_sc);
            *reinterpret_cast<uint32_t*>(dst + HALF + col_base) =
                pack_fp8x4(y1[0] * inv_sc, y1[1] * inv_sc, y1[2] * inv_sc, y1[3] * inv_sc);
        } else {
            uint32_t a0 = pack_fp8x4(y0[0] * inv_sc, y0[1] * inv_sc, y0[2] * inv_sc, y0[3] * inv_sc);
            uint32_t a1 = pack_fp8x4(y0[4] * inv_sc, y0[5] * inv_sc, y0[6] * inv_sc, y0[7] * inv_sc);
            uint32_t b0 = pack_fp8x4(y1[0] * inv_sc, y1[1] * inv_sc, y1[2] * inv_sc, y1[3] * inv_sc);
            uint32_t b1 = pack_fp8x4(y1[4] * inv_sc, y1[5] * inv_sc, y1[6] * inv_sc, y1[7] * inv_sc);
            *reinterpret_cast<uint2*>(dst + col_base) = make_uint2(a0, a1);
            *reinterpret_cast<uint2*>(dst + HALF + col_base) = make_uint2(b0, b1);
        }
    };

    auto store_bf16_halves = [&](__nv_bfloat16* dst, const float y0[P], const float y1[P]) {
        if constexpr (P == 4) {
            uint2 o0, o1;
            __nv_bfloat162 p00 = __floats2bfloat162_rn(y0[0], y0[1]);
            __nv_bfloat162 p01 = __floats2bfloat162_rn(y0[2], y0[3]);
            __nv_bfloat162 p10 = __floats2bfloat162_rn(y1[0], y1[1]);
            __nv_bfloat162 p11 = __floats2bfloat162_rn(y1[2], y1[3]);
            o0.x = *reinterpret_cast<const uint32_t*>(&p00);
            o0.y = *reinterpret_cast<const uint32_t*>(&p01);
            o1.x = *reinterpret_cast<const uint32_t*>(&p10);
            o1.y = *reinterpret_cast<const uint32_t*>(&p11);
            *reinterpret_cast<uint2*>(dst + col_base) = o0;
            *reinterpret_cast<uint2*>(dst + HALF + col_base) = o1;
        } else {
            uint4 o0, o1;
            __nv_bfloat162 a0 = __floats2bfloat162_rn(y0[0], y0[1]);
            __nv_bfloat162 a1 = __floats2bfloat162_rn(y0[2], y0[3]);
            __nv_bfloat162 a2 = __floats2bfloat162_rn(y0[4], y0[5]);
            __nv_bfloat162 a3 = __floats2bfloat162_rn(y0[6], y0[7]);
            __nv_bfloat162 b0 = __floats2bfloat162_rn(y1[0], y1[1]);
            __nv_bfloat162 b1 = __floats2bfloat162_rn(y1[2], y1[3]);
            __nv_bfloat162 b2 = __floats2bfloat162_rn(y1[4], y1[5]);
            __nv_bfloat162 b3 = __floats2bfloat162_rn(y1[6], y1[7]);
            o0 = make_uint4(
                *reinterpret_cast<const uint32_t*>(&a0), *reinterpret_cast<const uint32_t*>(&a1),
                *reinterpret_cast<const uint32_t*>(&a2), *reinterpret_cast<const uint32_t*>(&a3));
            o1 = make_uint4(
                *reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
            *reinterpret_cast<uint4*>(dst + col_base) = o0;
            *reinterpret_cast<uint4*>(dst + HALF + col_base) = o1;
        }
    };

    // Store a BF16-rounded head vector into an NVFP4 paged KV cache
    // ([K_data | K_scale | V_data | V_scale], matching reshape_and_cache_nvfp4).
    // Valid for HEAD_DIM == 256 (P == 4 elements/lane => 4 lanes = 16-elt group).
    auto store_nvfp4_halves = [&](bool is_k_side, int kv_head_idx,
                                  int64_t block_idx, int64_t block_off,
                                  const float y0[P], const float y1[P],
                                  float sf_scale_val) {
        if constexpr (KV_NVFP4 && P == 4) {
            constexpr int DATA_DIM = HEAD_DIM / 2;
            constexpr int SCALE_DIM = HEAD_DIM / 16;
            constexpr int FULL_DIM = DATA_DIM + SCALE_DIM;
            const int64_t side_bytes =
                static_cast<int64_t>(num_kv_heads) * block_size * FULL_DIM;
            const int64_t data_per_kv =
                static_cast<int64_t>(num_kv_heads) * block_size * DATA_DIM;
            const bool is_hnd = (kv_stride_head > kv_stride_tok);
            const int64_t data_head_stride =
                is_hnd ? static_cast<int64_t>(block_size) * DATA_DIM : DATA_DIM;
            const int64_t data_tok_stride =
                is_hnd ? DATA_DIM : static_cast<int64_t>(num_kv_heads) * DATA_DIM;
            const int64_t scale_head_stride =
                is_hnd ? static_cast<int64_t>(block_size) * SCALE_DIM : SCALE_DIM;
            const int64_t scale_tok_stride =
                is_hnd ? SCALE_DIM : static_cast<int64_t>(num_kv_heads) * SCALE_DIM;

            uint8_t* side_base = kv_cache_ptr + block_idx * kv_stride_block
                               + (is_k_side ? 0 : side_bytes);
            uint8_t* data_dst = side_base
                              + static_cast<int64_t>(kv_head_idx) * data_head_stride
                              + block_off * data_tok_stride;
            uint8_t* scale_head_base = side_base + data_per_kv
                                     + static_cast<int64_t>(kv_head_idx) * scale_head_stride;

            const int group_in_half = lane >> 2;
            const int sub = lane & 3;
            const float inv_six = rcp_approx_ftz(6.0f);
            const float inv_sf_scale = rcp_approx_ftz(sf_scale_val);

            auto quant_and_store_half = [&](const float y[P], int group_idx) {
                float vec_max = fmaxf(
                    fmaxf(fabsf(y[0]), fabsf(y[1])),
                    fmaxf(fabsf(y[2]), fabsf(y[3])));
                vec_max = fmaxf(vec_max, __shfl_xor_sync(0xffffffffu, vec_max, 1));
                vec_max = fmaxf(vec_max, __shfl_xor_sync(0xffffffffu, vec_max, 2));

                const float sf_raw = sf_scale_val * (vec_max * inv_six);
                const __nv_fp8_e4m3 sf_e4m3 = __nv_fp8_e4m3(sf_raw);
                uint8_t sf_byte;
                reinterpret_cast<__nv_fp8_e4m3&>(sf_byte) = sf_e4m3;
                const float sf_q = float(sf_e4m3);
                const float out_scale = (sf_q != 0.0f)
                    ? rcp_approx_ftz(sf_q * inv_sf_scale)
                    : 0.0f;

                const uint16_t packed = pack_fp4x4(
                    y[0] * out_scale, y[1] * out_scale,
                    y[2] * out_scale, y[3] * out_scale);
                *reinterpret_cast<uint16_t*>(data_dst + group_idx * 8 + sub * 2) = packed;

                if (sub == 0) {
                    if (is_k_side) {
                        scale_head_base[block_off * scale_tok_stride + group_idx] = sf_byte;
                    } else {
                        const int sw = swizzle_nvfp4_v_scale_offset(
                            static_cast<int>(block_off), group_idx, SCALE_DIM);
                        const int sw_t = sw / SCALE_DIM;
                        const int sw_s = sw % SCALE_DIM;
                        scale_head_base[static_cast<int64_t>(sw_t) * scale_tok_stride + sw_s] =
                            sf_byte;
                    }
                }
            };

            quant_and_store_half(y0, group_in_half);
            quant_and_store_half(y1, (SCALE_DIM / 2) + group_in_half);
        }
    };

    // One lane's P contiguous values, stored at dst.
    auto store_fp8_chunk = [&](uint8_t* dst, const float y[P], float inv_sc) {
        if constexpr (P == 4) {
            *reinterpret_cast<uint32_t*>(dst) =
                pack_fp8x4(y[0] * inv_sc, y[1] * inv_sc, y[2] * inv_sc, y[3] * inv_sc);
        } else {
            *reinterpret_cast<uint2*>(dst) = make_uint2(
                pack_fp8x4(y[0] * inv_sc, y[1] * inv_sc, y[2] * inv_sc, y[3] * inv_sc),
                pack_fp8x4(y[4] * inv_sc, y[5] * inv_sc, y[6] * inv_sc, y[7] * inv_sc));
        }
    };

    auto store_bf16_chunk = [&](__nv_bfloat16* dst, const float y[P]) {
        uint32_t w[P / 2];
#pragma unroll
        for (int i = 0; i < P / 2; ++i) {
            __nv_bfloat162 pr = __floats2bfloat162_rn(y[2 * i], y[2 * i + 1]);
            w[i] = *reinterpret_cast<const uint32_t*>(&pr);
        }
        if constexpr (P == 4) {
            *reinterpret_cast<uint2*>(dst) = make_uint2(w[0], w[1]);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
        }
    };

    // Single-store lanes: lane dims [c, c+P) and [HALF+c, HALF+c+P) are rotated
    // when c < r. Positions of those two chunks in P_K (q, K view) and in the
    // row (u). Every boundary is a multiple of P, so each chunk stays whole.
    const bool rot_lane = col_base < rope_angles;
    const int q0_pos = rot_lane ? HEAD_DIM - 2 * rope_angles + col_base
                                : col_base - rope_angles;
    const int q1_pos = rot_lane ? HEAD_DIM - rope_angles + col_base
                                : HALF - 2 * rope_angles + col_base;
    const int u0_byte = rot_lane ? col_base : rope_angles + col_base;
    const int u1_byte = rot_lane ? rope_angles + col_base : HALF + col_base;

    // Case 1: Q head
    if (head_global < num_q_heads) {
        float w0[P], w1[P];
        load_weight(q_norm_w_ptr, w0, w1);
        float y0[P], y1[P];
#pragma unroll
        for (int p = 0; p < P; ++p) {
            y0[p] = __bfloat162float(__float2bfloat16(x0[p] * inv_rms * w0[p]));
            y1[p] = __bfloat162float(__float2bfloat16(x1[p] * inv_rms * w1[p]));
        }
        if (col_base < rope_angles) {
            int64_t pos = __ldg(positions_ptr + tok);
            if (pos < 0) pos = 0;
            float cos_v[P], sin_v[P];
            load_cos_sin(pos, cos_v, sin_v);
#pragma unroll
            for (int p = 0; p < P; ++p) {
                if (col_base + p < rope_angles) {
                    float a = y0[p];
                    float b = y1[p];
                    y0[p] = __bfloat162float(__float2bfloat16(a * cos_v[p] - b * sin_v[p]));
                    y1[p] = __bfloat162float(__float2bfloat16(b * cos_v[p] + a * sin_v[p]));
                }
            }
        }
        const int64_t q_off = (tok * num_q_heads + head_global) * HEAD_DIM;
        if constexpr (SINGLE_STORE) {
            if constexpr (Q_OUT_FP8) {
                const float inv_q_scale = 1.0f / __ldg(q_scale_ptr);
                uint8_t* q_dst = reinterpret_cast<uint8_t*>(q_out_ptr) + q_off;
                store_fp8_chunk(q_dst + q0_pos, y0, inv_q_scale);
                store_fp8_chunk(q_dst + q1_pos, y1, inv_q_scale);
            } else {
                __nv_bfloat16* q_dst = reinterpret_cast<__nv_bfloat16*>(q_out_ptr) + q_off;
                store_bf16_chunk(q_dst + q0_pos, y0);
                store_bf16_chunk(q_dst + q1_pos, y1);
            }
            pdl_trigger();
            return;
        }
        if constexpr (Q_OUT_FP8) {
            const float inv_q_scale = 1.0f / __ldg(q_scale_ptr);
            store_fp8_halves(reinterpret_cast<uint8_t*>(q_out_ptr) + q_off, y0, y1, inv_q_scale);
        } else {
            store_bf16_halves(reinterpret_cast<__nv_bfloat16*>(q_out_ptr) + q_off, y0, y1);
        }
        pdl_trigger();
        return;
    }

    // KV heads: resolve paged slot if within num_slot_tokens.
    int64_t slot = -1;
    if (slot_mapping_ptr != nullptr && tok < num_slot_tokens) {
        slot = __ldg(slot_mapping_ptr + tok);
    }
    const bool write_cache = (slot >= 0 && kv_cache_ptr != nullptr);
    const bool write_scratch = (
        k_scratch_ptr != nullptr
        && v_scratch_ptr != nullptr
        && tok >= tree_token_start
        && tok < tree_token_end);
    if (!write_cache && !write_scratch) {
        pdl_trigger();
        return;
    }

    // Case 2: k_eq_v KV head (writes BOTH V and K from one load + one rsqrt)
    if constexpr (K_EQ_V) {
        const int kv_head = head_global - num_q_heads;
        float v0[P], v1[P];
        float v0_bf[P], v1_bf[P];
#pragma unroll
        for (int p = 0; p < P; ++p) {
            v0[p] = x0[p] * inv_rms;
            v1[p] = x1[p] * inv_rms;
            v0_bf[p] = __bfloat162float(__float2bfloat16(v0[p]));
            v1_bf[p] = __bfloat162float(__float2bfloat16(v1[p]));
        }

        if constexpr (SINGLE_STORE) {
            // RoPE(u) on the rotated lanes, with the same bf16 rounding as K.
            float r0[P], r1[P];
            if (rot_lane) {
                int64_t pos = __ldg(positions_ptr + tok);
                if (pos < 0) pos = 0;
                float cos_v[P], sin_v[P];
                load_cos_sin(pos, cos_v, sin_v);
#pragma unroll
                for (int p = 0; p < P; ++p) {
                    const float a = v0_bf[p];
                    const float b = v1_bf[p];
                    r0[p] = __bfloat162float(__float2bfloat16(a * cos_v[p] - b * sin_v[p]));
                    r1[p] = __bfloat162float(__float2bfloat16(b * cos_v[p] + a * sin_v[p]));
                }
            }
            if (write_cache) {
                const int64_t block_idx = slot / block_size;
                const int64_t block_off = slot - block_idx * block_size;
                uint8_t* row = kv_cache_ptr + block_idx * kv_stride_block
                             + static_cast<int64_t>(kv_head) * kv_stride_head
                             + block_off * kv_stride_tok;
                store_fp8_chunk(row + u0_byte, v0_bf, 1.0f);
                store_fp8_chunk(row + u1_byte, v1_bf, 1.0f);
                if (rot_lane) {
                    store_fp8_chunk(row + HEAD_DIM + col_base, r0, 1.0f);
                    store_fp8_chunk(row + HEAD_DIM + rope_angles + col_base, r1, 1.0f);
                }
            }
            if (write_scratch) {
                // V scratch = row[0:HEAD_DIM]; K scratch = row[2r:2r+HEAD_DIM].
                const int64_t sc_off = ((tok - tree_token_start) * num_kv_heads + kv_head) * HEAD_DIM;
                store_fp8_chunk(v_scratch_ptr + sc_off + u0_byte, v0_bf, 1.0f);
                store_fp8_chunk(v_scratch_ptr + sc_off + u1_byte, v1_bf, 1.0f);
                if (rot_lane) {
                    store_fp8_chunk(k_scratch_ptr + sc_off + q0_pos, r0, 1.0f);
                    store_fp8_chunk(k_scratch_ptr + sc_off + q1_pos, r1, 1.0f);
                } else {
                    store_fp8_chunk(k_scratch_ptr + sc_off + q0_pos, v0_bf, 1.0f);
                    store_fp8_chunk(k_scratch_ptr + sc_off + q1_pos, v1_bf, 1.0f);
                }
            }
            pdl_trigger();
            return;
        }

        // Compute K: multiply by k_norm_w + partial RoPE
        float kw0[P], kw1[P];
        load_weight(k_norm_w_ptr, kw0, kw1);
        float k0[P], k1[P];
#pragma unroll
        for (int p = 0; p < P; ++p) {
            k0[p] = __bfloat162float(__float2bfloat16(v0[p] * kw0[p]));
            k1[p] = __bfloat162float(__float2bfloat16(v1[p] * kw1[p]));
        }
        if (col_base < rope_angles) {
            int64_t pos = __ldg(positions_ptr + tok);
            if (pos < 0) pos = 0;
            float cos_v[P], sin_v[P];
            load_cos_sin(pos, cos_v, sin_v);
#pragma unroll
            for (int p = 0; p < P; ++p) {
                if (col_base + p < rope_angles) {
                    float a = k0[p];
                    float b = k1[p];
                    k0[p] = __bfloat162float(__float2bfloat16(a * cos_v[p] - b * sin_v[p]));
                    k1[p] = __bfloat162float(__float2bfloat16(b * cos_v[p] + a * sin_v[p]));
                }
            }
        }

        const float inv_v_scale = 1.0f / __ldg(v_scale_ptr);
        const float inv_k_scale = 1.0f / __ldg(k_scale_ptr);
        if (write_cache) {
            const int64_t block_idx = slot / block_size;
            const int64_t block_off = slot - block_idx * block_size;
            if constexpr (KV_NVFP4) {
                store_nvfp4_halves(false, kv_head, block_idx, block_off, v0_bf, v1_bf, inv_v_scale);
                store_nvfp4_halves(true, kv_head, block_idx, block_off, k0, k1, inv_k_scale);
            } else {
                uint8_t* kv_dst = kv_cache_ptr + block_idx * kv_stride_block
                                + static_cast<int64_t>(kv_head) * kv_stride_head
                                + block_off * kv_stride_tok;
                store_fp8_halves(kv_dst + HEAD_DIM, v0_bf, v1_bf, inv_v_scale);
                store_fp8_halves(kv_dst, k0, k1, inv_k_scale);
            }
        }
        if constexpr (!KV_NVFP4) {
            if (write_scratch) {
                const int64_t sc_off = ((tok - tree_token_start) * num_kv_heads + kv_head) * HEAD_DIM;
                store_fp8_halves(v_scratch_ptr + sc_off, v0_bf, v1_bf, inv_v_scale);
                store_fp8_halves(k_scratch_ptr + sc_off, k0, k1, inv_k_scale);
            }
        }
        pdl_trigger();
        return;
    }

    // Case 3: Separate K or V head (sliding layers)
    const bool is_k = (head_global < num_q_heads + num_kv_heads);
    const int kv_head = is_k ? (head_global - num_q_heads)
                             : (head_global - num_q_heads - num_kv_heads);

    float y0[P], y1[P];
    if (is_k) {
        float kw0[P], kw1[P];
        load_weight(k_norm_w_ptr, kw0, kw1);
#pragma unroll
        for (int p = 0; p < P; ++p) {
            y0[p] = __bfloat162float(__float2bfloat16(x0[p] * inv_rms * kw0[p]));
            y1[p] = __bfloat162float(__float2bfloat16(x1[p] * inv_rms * kw1[p]));
        }
        if (col_base < rope_angles) {
            int64_t pos = __ldg(positions_ptr + tok);
            if (pos < 0) pos = 0;
            float cos_v[P], sin_v[P];
            load_cos_sin(pos, cos_v, sin_v);
#pragma unroll
            for (int p = 0; p < P; ++p) {
                if (col_base + p < rope_angles) {
                    float a = y0[p];
                    float b = y1[p];
                    y0[p] = __bfloat162float(__float2bfloat16(a * cos_v[p] - b * sin_v[p]));
                    y1[p] = __bfloat162float(__float2bfloat16(b * cos_v[p] + a * sin_v[p]));
                }
            }
        }
    } else {
#pragma unroll
        for (int p = 0; p < P; ++p) {
            y0[p] = __bfloat162float(__float2bfloat16(x0[p] * inv_rms));
            y1[p] = __bfloat162float(__float2bfloat16(x1[p] * inv_rms));
        }
    }

    const float inv_scale = 1.0f / __ldg(is_k ? k_scale_ptr : v_scale_ptr);
    if (write_cache) {
        const int64_t block_idx = slot / block_size;
        const int64_t block_off = slot - block_idx * block_size;
        if constexpr (KV_NVFP4) {
            store_nvfp4_halves(is_k, kv_head, block_idx, block_off, y0, y1, inv_scale);
        } else {
            uint8_t* kv_dst = kv_cache_ptr + block_idx * kv_stride_block
                            + static_cast<int64_t>(kv_head) * kv_stride_head
                            + block_off * kv_stride_tok
                            + (is_k ? 0 : HEAD_DIM);
            store_fp8_halves(kv_dst, y0, y1, inv_scale);
        }
    }
    if constexpr (!KV_NVFP4) {
        if (write_scratch) {
            const int64_t sc_off = ((tok - tree_token_start) * num_kv_heads + kv_head) * HEAD_DIM;
            store_fp8_halves((is_k ? k_scratch_ptr : v_scratch_ptr) + sc_off, y0, y1, inv_scale);
        }
    }
    pdl_trigger();
}

template <int HEAD_DIM, bool K_EQ_V, bool Q_OUT_FP8, bool COS_SIN_FP32,
          bool SINGLE_STORE, bool KV_NVFP4>
static void launch_qkv_scatter_impl(
    const dim3& grid,
    const dim3& block,
    cudaStream_t stream,
    const __nv_bfloat16* qkv_ptr,
    const int64_t* positions_ptr,
    const void* cos_sin_ptr,
    const __nv_bfloat16* q_norm_w_ptr,
    const __nv_bfloat16* k_norm_w_ptr,
    const int64_t* slot_mapping_ptr,
    const float* q_scale_ptr,
    const float* k_scale_ptr,
    const float* v_scale_ptr,
    void* q_out_ptr,
    uint8_t* kv_cache_ptr,
    uint8_t* k_scratch_ptr,
    uint8_t* v_scratch_ptr,
    int64_t num_tokens,
    int64_t num_slot_tokens,
    int64_t tree_token_start,
    int64_t tree_token_end,
    int num_q_heads,
    int num_kv_heads,
    int rope_angles,
    int block_size,
    int64_t kv_stride_block,
    int64_t kv_stride_head,
    int64_t kv_stride_tok,
    float eps) {
    if (gemma4_pdl_enabled()) {
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = block;
        config.dynamicSmemBytes = 0;
        config.stream = stream;
        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        config.attrs = attrs;
        config.numAttrs = 1;
        cudaLaunchKernelEx(
            &config,
            gemma4_qkv_norm_rope_kv_scatter_kernel<
                HEAD_DIM, K_EQ_V, Q_OUT_FP8, COS_SIN_FP32, SINGLE_STORE, KV_NVFP4>,
            qkv_ptr, positions_ptr, cos_sin_ptr,
            q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
            q_scale_ptr, k_scale_ptr, v_scale_ptr,
            q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
            num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
            num_q_heads, num_kv_heads, rope_angles, block_size,
            kv_stride_block, kv_stride_head, kv_stride_tok, eps);
    } else {
        gemma4_qkv_norm_rope_kv_scatter_kernel<
            HEAD_DIM, K_EQ_V, Q_OUT_FP8, COS_SIN_FP32, SINGLE_STORE, KV_NVFP4>
            <<<grid, block, 0, stream>>>(
                qkv_ptr, positions_ptr, cos_sin_ptr,
                q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
                q_scale_ptr, k_scale_ptr, v_scale_ptr,
                q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
                num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
                num_q_heads, num_kv_heads, rope_angles, block_size,
                kv_stride_block, kv_stride_head, kv_stride_tok, eps);
    }
}

template <int HEAD_DIM, bool K_EQ_V, bool Q_OUT_FP8, bool SINGLE_STORE = false,
          bool KV_NVFP4 = false>
void dispatch_cs(
    const void* qkv_ptr,
    const int64_t* positions_ptr,
    const void* cos_sin_ptr,
    int cos_sin_is_fp32,
    const void* q_norm_w_ptr,
    const void* k_norm_w_ptr,
    const int64_t* slot_mapping_ptr,
    const float* q_scale_ptr,
    const float* k_scale_ptr,
    const float* v_scale_ptr,
    void* q_out_ptr,
    void* kv_cache_ptr,
    void* k_scratch_ptr,
    void* v_scratch_ptr,
    int64_t num_tokens,
    int64_t num_slot_tokens,
    int64_t tree_token_start,
    int64_t tree_token_end,
    int num_q_heads,
    int num_kv_heads,
    int rope_angles,
    int block_size,
    int64_t kv_stride_block,
    int64_t kv_stride_head,
    int64_t kv_stride_tok,
    float eps,
    cudaStream_t stream) {
    const int total_work_heads = K_EQ_V ? (num_q_heads + num_kv_heads)
                                        : (num_q_heads + 2 * num_kv_heads);
    const dim3 block(32, 4, 1);
    const dim3 grid(static_cast<unsigned int>((total_work_heads + 3) / 4),
                    static_cast<unsigned int>(num_tokens),
                    1);
    if (cos_sin_is_fp32) {
        launch_qkv_scatter_impl<HEAD_DIM, K_EQ_V, Q_OUT_FP8, true, SINGLE_STORE, KV_NVFP4>(
            grid, block, stream,
            reinterpret_cast<const __nv_bfloat16*>(qkv_ptr),
            positions_ptr, cos_sin_ptr,
            reinterpret_cast<const __nv_bfloat16*>(q_norm_w_ptr),
            reinterpret_cast<const __nv_bfloat16*>(k_norm_w_ptr),
            slot_mapping_ptr, q_scale_ptr, k_scale_ptr, v_scale_ptr,
            q_out_ptr,
            reinterpret_cast<uint8_t*>(kv_cache_ptr),
            reinterpret_cast<uint8_t*>(k_scratch_ptr),
            reinterpret_cast<uint8_t*>(v_scratch_ptr),
            num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
            num_q_heads, num_kv_heads, rope_angles, block_size,
            kv_stride_block, kv_stride_head, kv_stride_tok, eps);
    } else {
        launch_qkv_scatter_impl<HEAD_DIM, K_EQ_V, Q_OUT_FP8, false, SINGLE_STORE, KV_NVFP4>(
            grid, block, stream,
            reinterpret_cast<const __nv_bfloat16*>(qkv_ptr),
            positions_ptr, cos_sin_ptr,
            reinterpret_cast<const __nv_bfloat16*>(q_norm_w_ptr),
            reinterpret_cast<const __nv_bfloat16*>(k_norm_w_ptr),
            slot_mapping_ptr, q_scale_ptr, k_scale_ptr, v_scale_ptr,
            q_out_ptr,
            reinterpret_cast<uint8_t*>(kv_cache_ptr),
            reinterpret_cast<uint8_t*>(k_scratch_ptr),
            reinterpret_cast<uint8_t*>(v_scratch_ptr),
            num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
            num_q_heads, num_kv_heads, rope_angles, block_size,
            kv_stride_block, kv_stride_head, kv_stride_tok, eps);
    }
}

}  // namespace

extern "C" int launch_gemma4_qkv_norm_rope_kv_scatter(
    const void* qkv_ptr,
    const int64_t* positions_ptr,
    const void* cos_sin_ptr,
    int cos_sin_is_fp32,
    const void* q_norm_w_ptr,
    const void* k_norm_w_ptr,
    const int64_t* slot_mapping_ptr,
    const float* q_scale_ptr,
    const float* k_scale_ptr,
    const float* v_scale_ptr,
    void* q_out_ptr,
    void* kv_cache_ptr,
    void* k_scratch_ptr,
    void* v_scratch_ptr,
    int64_t num_tokens,
    int64_t num_slot_tokens,
    int64_t tree_token_start,
    int64_t tree_token_end,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rope_angles,
    int k_eq_v,
    int q_out_fp8,
    int block_size,
    int64_t kv_stride_block,
    int64_t kv_stride_head,
    int64_t kv_stride_tok,
    float eps,
    void* stream_ptr) {
    if (num_tokens <= 0) {
        return 0;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (head_dim == 256) {
        if (k_eq_v) {
            if (q_out_fp8) {
                dispatch_cs<256, true, true>(
                    qkv_ptr, positions_ptr, cos_sin_ptr, cos_sin_is_fp32,
                    q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
                    q_scale_ptr, k_scale_ptr, v_scale_ptr,
                    q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
                    num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
                    num_q_heads, num_kv_heads,
                    rope_angles, block_size, kv_stride_block, kv_stride_head,
                    kv_stride_tok, eps, stream);
            } else {
                dispatch_cs<256, true, false>(
                    qkv_ptr, positions_ptr, cos_sin_ptr, cos_sin_is_fp32,
                    q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
                    q_scale_ptr, k_scale_ptr, v_scale_ptr,
                    q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
                    num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
                    num_q_heads, num_kv_heads,
                    rope_angles, block_size, kv_stride_block, kv_stride_head,
                    kv_stride_tok, eps, stream);
            }
        } else {
            if (q_out_fp8) {
                dispatch_cs<256, false, true>(
                    qkv_ptr, positions_ptr, cos_sin_ptr, cos_sin_is_fp32,
                    q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
                    q_scale_ptr, k_scale_ptr, v_scale_ptr,
                    q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
                    num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
                    num_q_heads, num_kv_heads,
                    rope_angles, block_size, kv_stride_block, kv_stride_head,
                    kv_stride_tok, eps, stream);
            } else {
                dispatch_cs<256, false, false>(
                    qkv_ptr, positions_ptr, cos_sin_ptr, cos_sin_is_fp32,
                    q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
                    q_scale_ptr, k_scale_ptr, v_scale_ptr,
                    q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
                    num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
                    num_q_heads, num_kv_heads,
                    rope_angles, block_size, kv_stride_block, kv_stride_head,
                    kv_stride_tok, eps, stream);
            }
        }
        return 0;
    }
    if (head_dim == 512) {
        if (k_eq_v) {
            if (q_out_fp8) {
                dispatch_cs<512, true, true>(
                    qkv_ptr, positions_ptr, cos_sin_ptr, cos_sin_is_fp32,
                    q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
                    q_scale_ptr, k_scale_ptr, v_scale_ptr,
                    q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
                    num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
                    num_q_heads, num_kv_heads,
                    rope_angles, block_size, kv_stride_block, kv_stride_head,
                    kv_stride_tok, eps, stream);
            } else {
                dispatch_cs<512, true, false>(
                    qkv_ptr, positions_ptr, cos_sin_ptr, cos_sin_is_fp32,
                    q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
                    q_scale_ptr, k_scale_ptr, v_scale_ptr,
                    q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
                    num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
                    num_q_heads, num_kv_heads,
                    rope_angles, block_size, kv_stride_block, kv_stride_head,
                    kv_stride_tok, eps, stream);
            }
        } else {
            if (q_out_fp8) {
                dispatch_cs<512, false, true>(
                    qkv_ptr, positions_ptr, cos_sin_ptr, cos_sin_is_fp32,
                    q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
                    q_scale_ptr, k_scale_ptr, v_scale_ptr,
                    q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
                    num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
                    num_q_heads, num_kv_heads,
                    rope_angles, block_size, kv_stride_block, kv_stride_head,
                    kv_stride_tok, eps, stream);
            } else {
                dispatch_cs<512, false, false>(
                    qkv_ptr, positions_ptr, cos_sin_ptr, cos_sin_is_fp32,
                    q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
                    q_scale_ptr, k_scale_ptr, v_scale_ptr,
                    q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
                    num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
                    num_q_heads, num_kv_heads,
                    rope_angles, block_size, kv_stride_block, kv_stride_head,
                    kv_stride_tok, eps, stream);
            }
        }
        return 0;
    }
    return -1;
}

// Single-store k_eq_v mode (see the header): same arguments as
// launch_gemma4_qkv_norm_rope_kv_scatter, for head_dim 512 and k_eq_v layers
// only. kv_cache rows are 512 + 2 * rope_angles bytes; k/v scales are not
// applied (every byte is stored at scale 1.0). Returns -1 on unsupported
// arguments.
extern "C" int launch_gemma4_qkv_norm_rope_kv_single_store_v1(
    const void* qkv_ptr,
    const int64_t* positions_ptr,
    const void* cos_sin_ptr,
    int cos_sin_is_fp32,
    const void* q_norm_w_ptr,
    const void* k_norm_w_ptr,
    const int64_t* slot_mapping_ptr,
    const float* q_scale_ptr,
    const float* k_scale_ptr,
    const float* v_scale_ptr,
    void* q_out_ptr,
    void* kv_cache_ptr,
    void* k_scratch_ptr,
    void* v_scratch_ptr,
    int64_t num_tokens,
    int64_t num_slot_tokens,
    int64_t tree_token_start,
    int64_t tree_token_end,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rope_angles,
    int k_eq_v,
    int q_out_fp8,
    int block_size,
    int64_t kv_stride_block,
    int64_t kv_stride_head,
    int64_t kv_stride_tok,
    float eps,
    void* stream_ptr) {
    // Lane chunks are 8 dims wide (head_dim 512), so r must be a multiple of 8.
    if (head_dim != 512 || !k_eq_v || rope_angles <= 0 || rope_angles >= 256
        || rope_angles % 8 != 0) {
        return -1;
    }
    if (num_tokens <= 0) {
        return 0;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (q_out_fp8) {
        dispatch_cs<512, true, true, true>(
            qkv_ptr, positions_ptr, cos_sin_ptr, cos_sin_is_fp32,
            q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
            q_scale_ptr, k_scale_ptr, v_scale_ptr,
            q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
            num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
            num_q_heads, num_kv_heads,
            rope_angles, block_size, kv_stride_block, kv_stride_head,
            kv_stride_tok, eps, stream);
    } else {
        dispatch_cs<512, true, false, true>(
            qkv_ptr, positions_ptr, cos_sin_ptr, cos_sin_is_fp32,
            q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
            q_scale_ptr, k_scale_ptr, v_scale_ptr,
            q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
            num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
            num_q_heads, num_kv_heads,
            rope_angles, block_size, kv_stride_block, kv_stride_head,
            kv_stride_tok, eps, stream);
    }
    return 0;
}

// NVFP4 KV-cache mode (head_dim 256, SM100 trtllm-gen page layout
// [K_data | K_scale | V_data | V_scale] with linear K scales and swizzled V
// scales, matching reshape_and_cache_nvfp4 DEFAULT). Same 30-arg ABI.
extern "C" int launch_gemma4_qkv_norm_rope_kv_nvfp4_v1(
    const void* qkv_ptr,
    const int64_t* positions_ptr,
    const void* cos_sin_ptr,
    int cos_sin_is_fp32,
    const void* q_norm_w_ptr,
    const void* k_norm_w_ptr,
    const int64_t* slot_mapping_ptr,
    const float* q_scale_ptr,
    const float* k_scale_ptr,
    const float* v_scale_ptr,
    void* q_out_ptr,
    void* kv_cache_ptr,
    void* k_scratch_ptr,
    void* v_scratch_ptr,
    int64_t num_tokens,
    int64_t num_slot_tokens,
    int64_t tree_token_start,
    int64_t tree_token_end,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int rope_angles,
    int k_eq_v,
    int q_out_fp8,
    int block_size,
    int64_t kv_stride_block,
    int64_t kv_stride_head,
    int64_t kv_stride_tok,
    float eps,
    void* stream_ptr) {
    if (head_dim != 256 || k_scratch_ptr != nullptr || v_scratch_ptr != nullptr) {
        return -1;
    }
    if (kv_cache_ptr != nullptr && (block_size <= 0 || block_size % 4 != 0)) {
        return -1;
    }
    if (num_tokens <= 0) {
        return 0;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (k_eq_v) {
        if (q_out_fp8) {
            dispatch_cs<256, true, true, false, true>(
                qkv_ptr, positions_ptr, cos_sin_ptr, cos_sin_is_fp32,
                q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
                q_scale_ptr, k_scale_ptr, v_scale_ptr,
                q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
                num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
                num_q_heads, num_kv_heads,
                rope_angles, block_size, kv_stride_block, kv_stride_head,
                kv_stride_tok, eps, stream);
        } else {
            dispatch_cs<256, true, false, false, true>(
                qkv_ptr, positions_ptr, cos_sin_ptr, cos_sin_is_fp32,
                q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
                q_scale_ptr, k_scale_ptr, v_scale_ptr,
                q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
                num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
                num_q_heads, num_kv_heads,
                rope_angles, block_size, kv_stride_block, kv_stride_head,
                kv_stride_tok, eps, stream);
        }
    } else {
        if (q_out_fp8) {
            dispatch_cs<256, false, true, false, true>(
                qkv_ptr, positions_ptr, cos_sin_ptr, cos_sin_is_fp32,
                q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
                q_scale_ptr, k_scale_ptr, v_scale_ptr,
                q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
                num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
                num_q_heads, num_kv_heads,
                rope_angles, block_size, kv_stride_block, kv_stride_head,
                kv_stride_tok, eps, stream);
        } else {
            dispatch_cs<256, false, false, false, true>(
                qkv_ptr, positions_ptr, cos_sin_ptr, cos_sin_is_fp32,
                q_norm_w_ptr, k_norm_w_ptr, slot_mapping_ptr,
                q_scale_ptr, k_scale_ptr, v_scale_ptr,
                q_out_ptr, kv_cache_ptr, k_scratch_ptr, v_scratch_ptr,
                num_tokens, num_slot_tokens, tree_token_start, tree_token_end,
                num_q_heads, num_kv_heads,
                rope_angles, block_size, kv_stride_block, kv_stride_head,
                kv_stride_tok, eps, stream);
        }
    }
    return 0;
}
