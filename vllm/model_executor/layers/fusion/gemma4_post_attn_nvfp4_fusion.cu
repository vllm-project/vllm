// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// SM100+ CUDA+PDL kernel for Gemma 4's attention-to-MLP boundary:
//   post_attention_layernorm(attn_out) + residual_in -> residual_out
//   pre_feedforward_layernorm(residual_out) -> NVFP4 (packed E2M1 + 128x4 swizzled E4M3 SF)
//
// Eliminates the separate scaled_fp4_quant launch and the [M, H] BF16 round-trip
// between pre_feedforward_layernorm and gate_up_proj while matching unfused BF16
// rounding and nvfp4_utils.cuh quantization arithmetic bit-for-bit.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdlib.h>

namespace {

static bool pdl_enabled() {
    static const bool enabled = []() {
        const char* env = getenv("VLLM_GEMMA4_PDL");
        return !(env != nullptr && env[0] == '0' && env[1] == '\0');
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

__device__ __forceinline__ float rcp_approx(float x) {
    float out;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ uint32_t cvt_e2m1x8_f32(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t out;
    asm volatile(
        "{ .reg .b8 b0, b1, b2, b3;"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;"
        "  mov.b32 %0, {b0, b1, b2, b3}; }"
        : "=r"(out)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7));
    return out;
#else
    (void)f0; (void)f1; (void)f2; (void)f3;
    (void)f4; (void)f5; (void)f6; (void)f7;
    return 0u;
#endif
}

template <int NUM_WARPS>
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();
    if (wid == 0) {
        float w = (lane < NUM_WARPS) ? smem[lane] : 0.0f;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            w += __shfl_xor_sync(0xffffffffu, w, offset);
        }
        if (lane == 0) {
            smem[0] = w;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void load_bf16x16(
    const __nv_bfloat16* ptr, float out[16]) {
    const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
    const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
    const uint32_t raw[8] = {
        v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float2 f = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(&raw[i]));
        out[2 * i] = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ void store_bf16x16(
    __nv_bfloat16* ptr, const float in[16]) {
    uint32_t raw[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const __nv_bfloat162 b = __floats2bfloat162_rn(in[2 * i], in[2 * i + 1]);
        raw[i] = *reinterpret_cast<const uint32_t*>(&b);
    }
    *reinterpret_cast<uint4*>(ptr) = make_uint4(raw[0], raw[1], raw[2], raw[3]);
    *reinterpret_cast<uint4*>(ptr + 8) = make_uint4(raw[4], raw[5], raw[6], raw[7]);
}

template <int H, int BLOCK_THREADS, int MIN_BLOCKS>
__global__ void __launch_bounds__(BLOCK_THREADS, MIN_BLOCKS)
gemma4_post_attn_pre_ff_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ attn_out_ptr,
    const __nv_bfloat16* __restrict__ residual_in_ptr,
    const __nv_bfloat16* __restrict__ post_w_ptr,
    const __nv_bfloat16* __restrict__ pre_w_ptr,
    const float* __restrict__ global_scale_ptr,
    __nv_bfloat16* __restrict__ residual_out_ptr,
    uint8_t* __restrict__ fp4_out_ptr,
    uint8_t* __restrict__ sf_out_ptr,
    int64_t num_rows,
    float post_eps,
    float pre_eps) {
    static_assert(H % 64 == 0, "H must be a multiple of 64");
    constexpr int N_GROUPS = H / 16;
    constexpr int NUM_K_TILES = N_GROUPS / 4;
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    // One dedicated padding CTA (blockIdx.x == num_rows) zeroes all padded scale
    // rows in [num_rows, round_up(num_rows, 128)) instead of launching up to 127
    // dummy CTAs at small decode batch sizes. All BLOCK_THREADS cooperate across
    // the single trailing 128-row m_tile with coalesced within-tile writes.
    // Independent of predecessor outputs, so no PDL wait is needed.
    if (row == num_rows) {
        const int64_t m_tile = num_rows >> 7;
        const int base_r = static_cast<int>(num_rows & 127);
        const int lane = tid & 31;
        const int wid = tid >> 5;
        const int first_inner = base_r >> 5;
        for (int k_tile = wid; k_tile < NUM_K_TILES; k_tile += NUM_WARPS) {
            const int64_t tile_base = (m_tile * NUM_K_TILES + k_tile) << 9;
            for (int inner_m = first_inner; inner_m < 4; ++inner_m) {
                const int r_in_tile = (inner_m << 5) | lane;
                if (r_in_tile >= base_r) {
                    *reinterpret_cast<uint32_t*>(
                        sf_out_ptr + tile_base + (lane << 4) + (inner_m << 2)) = 0u;
                }
            }
        }
        pdl_trigger();
        return;
    }

    // Prefetch static post_w before PDL wait so loads overlap the predecessor
    // o_proj epilogue. Load global_scale after PDL wait so dynamically computed
    // scales in tests cannot race. Reuse w[16] for pre_w later to keep peak
    // register pressure low (32 live floats vs 80).
    float w[16];
    if (tid < N_GROUPS) {
        load_bf16x16(post_w_ptr + tid * 16, w);
    }

    pdl_wait();

    const float global_scale = __ldg(global_scale_ptr);
    const float rcp_global_scale = rcp_approx(global_scale);
    const float rcp_6 = rcp_approx(6.0f);

    __shared__ float smem[NUM_WARPS];
    float x[16];
    float sum_sq = 0.0f;
    if (tid < N_GROUPS) {
        load_bf16x16(attn_out_ptr + row * H + tid * 16, x);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            sum_sq += x[i] * x[i];
        }
    }
    const float inv_rms1 = rsqrtf(
        block_reduce_sum<NUM_WARPS>(sum_sq, smem) *
            (1.0f / static_cast<float>(H)) +
        post_eps);

    float sum_sq2 = 0.0f;
    if (tid < N_GROUPS) {
        const __nv_bfloat16* rptr = residual_in_ptr + row * H + tid * 16;
        const uint4 rv0 = *reinterpret_cast<const uint4*>(rptr);
        const uint4 rv1 = *reinterpret_cast<const uint4*>(rptr + 8);
        const uint32_t rraw[8] = {
            rv0.x, rv0.y, rv0.z, rv0.w, rv1.x, rv1.y, rv1.z, rv1.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float2 rf = __bfloat1622float2(
                *reinterpret_cast<const __nv_bfloat162*>(&rraw[i]));
            const float p0 =
                __bfloat162float(__float2bfloat16(x[2 * i] * inv_rms1 * w[2 * i]));
            const float p1 = __bfloat162float(
                __float2bfloat16(x[2 * i + 1] * inv_rms1 * w[2 * i + 1]));
            const float r0 = __bfloat162float(__float2bfloat16(p0 + rf.x));
            const float r1 = __bfloat162float(__float2bfloat16(p1 + rf.y));
            x[2 * i] = r0;
            x[2 * i + 1] = r1;
            sum_sq2 += r0 * r0 + r1 * r1;
        }
        store_bf16x16(residual_out_ptr + row * H + tid * 16, x);
        // Overlap L1/L2 read of pre_w with the upcoming block reduction.
        load_bf16x16(pre_w_ptr + tid * 16, w);
    }
    const float inv_rms2 = rsqrtf(
        block_reduce_sum<NUM_WARPS>(sum_sq2, smem) *
            (1.0f / static_cast<float>(H)) +
        pre_eps);

    uint32_t sf_byte = 0u;
    if (tid < N_GROUPS) {
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float v = __bfloat162float(__float2bfloat16(x[i] * inv_rms2 * w[i]));
            x[i] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        const __nv_fp8_storage_t sf_storage = __nv_cvt_float_to_fp8(
            global_scale * (amax * rcp_6), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8_e4m3 sf_fp8;
        sf_fp8.__x = sf_storage;
        const float sf_f32 = static_cast<float>(sf_fp8);
        const float out_scale =
            (sf_f32 != 0.0f) ? rcp_approx(sf_f32 * rcp_global_scale) : 0.0f;

        const uint32_t p0 = cvt_e2m1x8_f32(
            x[0] * out_scale, x[1] * out_scale, x[2] * out_scale, x[3] * out_scale,
            x[4] * out_scale, x[5] * out_scale, x[6] * out_scale, x[7] * out_scale);
        const uint32_t p1 = cvt_e2m1x8_f32(
            x[8] * out_scale, x[9] * out_scale, x[10] * out_scale, x[11] * out_scale,
            x[12] * out_scale, x[13] * out_scale, x[14] * out_scale, x[15] * out_scale);
        *reinterpret_cast<uint2*>(fp4_out_ptr + row * (H >> 1) + (tid << 3)) =
            make_uint2(p0, p1);
        sf_byte = static_cast<uint32_t>(sf_storage);
    }

    // Pack 4 contiguous group scales into one coalesced uint32 store in the
    // 128x4 swizzled blockscale layout.
    const uint32_t b0 = sf_byte;
    const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
    const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
    const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b1, 2);
    if (tid < N_GROUPS && (tid & 3) == 0) {
        const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const int64_t m_tile = row >> 7;
        const int outer_m = static_cast<int>(row & 31);
        const int inner_m = static_cast<int>((row >> 5) & 3);
        const int k_tile = tid >> 2;
        const int64_t sf_off = ((m_tile * NUM_K_TILES + k_tile) << 9) |
                               (outer_m << 4) | (inner_m << 2);
        *reinterpret_cast<uint32_t*>(sf_out_ptr + sf_off) = packed;
    }

    pdl_trigger();
}

template <int H, int BLOCK_THREADS, int MIN_BLOCKS>
int dispatch_h(
    const void* attn_out_ptr,
    const void* residual_in_ptr,
    const void* post_w_ptr,
    const void* pre_w_ptr,
    const float* global_scale_ptr,
    void* residual_out_ptr,
    void* fp4_out_ptr,
    void* sf_out_ptr,
    int64_t num_rows,
    float post_eps,
    float pre_eps,
    cudaStream_t stream) {
    const int64_t sf_m = ((num_rows + 127) >> 7) << 7;
    const int64_t grid_x = num_rows + (sf_m > num_rows ? 1 : 0);
    const dim3 grid(static_cast<unsigned int>(grid_x), 1, 1);
    const dim3 block(BLOCK_THREADS, 1, 1);
    auto kernel = gemma4_post_attn_pre_ff_nvfp4_kernel<H, BLOCK_THREADS, MIN_BLOCKS>;

    cudaError_t err;
    if (pdl_enabled()) {
        cudaLaunchConfig_t config{};
        config.gridDim = grid;
        config.blockDim = block;
        config.stream = stream;
        cudaLaunchAttribute attrs[1];
        attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[0].val.programmaticStreamSerializationAllowed = 1;
        config.attrs = attrs;
        config.numAttrs = 1;
        err = cudaLaunchKernelEx(
            &config,
            kernel,
            reinterpret_cast<const __nv_bfloat16*>(attn_out_ptr),
            reinterpret_cast<const __nv_bfloat16*>(residual_in_ptr),
            reinterpret_cast<const __nv_bfloat16*>(post_w_ptr),
            reinterpret_cast<const __nv_bfloat16*>(pre_w_ptr),
            global_scale_ptr,
            reinterpret_cast<__nv_bfloat16*>(residual_out_ptr),
            reinterpret_cast<uint8_t*>(fp4_out_ptr),
            reinterpret_cast<uint8_t*>(sf_out_ptr),
            num_rows,
            post_eps,
            pre_eps);
    } else {
        kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(attn_out_ptr),
            reinterpret_cast<const __nv_bfloat16*>(residual_in_ptr),
            reinterpret_cast<const __nv_bfloat16*>(post_w_ptr),
            reinterpret_cast<const __nv_bfloat16*>(pre_w_ptr),
            global_scale_ptr,
            reinterpret_cast<__nv_bfloat16*>(residual_out_ptr),
            reinterpret_cast<uint8_t*>(fp4_out_ptr),
            reinterpret_cast<uint8_t*>(sf_out_ptr),
            num_rows,
            post_eps,
            pre_eps);
        err = cudaGetLastError();
    }
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

}  // namespace

extern "C" int launch_gemma4_post_attn_pre_ff_nvfp4_v1(
    const void* attn_out_ptr,
    const void* residual_in_ptr,
    const void* post_w_ptr,
    const void* pre_w_ptr,
    const float* global_scale_ptr,
    void* residual_out_ptr,
    void* fp4_out_ptr,
    void* sf_out_ptr,
    int64_t num_rows,
    int hidden_size,
    float post_eps,
    float pre_eps,
    void* stream_ptr) {
    if (num_rows <= 0) {
        return 0;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    switch (hidden_size) {
        case 1024:
            return dispatch_h<1024, 64, 4>(
                attn_out_ptr, residual_in_ptr, post_w_ptr, pre_w_ptr,
                global_scale_ptr, residual_out_ptr, fp4_out_ptr, sf_out_ptr,
                num_rows, post_eps, pre_eps, stream);
        case 1536:
            return dispatch_h<1536, 96, 4>(
                attn_out_ptr, residual_in_ptr, post_w_ptr, pre_w_ptr,
                global_scale_ptr, residual_out_ptr, fp4_out_ptr, sf_out_ptr,
                num_rows, post_eps, pre_eps, stream);
        case 2560:
            return dispatch_h<2560, 160, 4>(
                attn_out_ptr, residual_in_ptr, post_w_ptr, pre_w_ptr,
                global_scale_ptr, residual_out_ptr, fp4_out_ptr, sf_out_ptr,
                num_rows, post_eps, pre_eps, stream);
        case 2816:
            return dispatch_h<2816, 192, 4>(
                attn_out_ptr, residual_in_ptr, post_w_ptr, pre_w_ptr,
                global_scale_ptr, residual_out_ptr, fp4_out_ptr, sf_out_ptr,
                num_rows, post_eps, pre_eps, stream);
        case 5376:
            return dispatch_h<5376, 352, 3>(
                attn_out_ptr, residual_in_ptr, post_w_ptr, pre_w_ptr,
                global_scale_ptr, residual_out_ptr, fp4_out_ptr, sf_out_ptr,
                num_rows, post_eps, pre_eps, stream);
        default:
            return -1;
    }
}
