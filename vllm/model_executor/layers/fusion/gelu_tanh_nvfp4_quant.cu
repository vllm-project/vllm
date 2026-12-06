// SPDX-License-Identifier: Apache-2.0
// Vectorized Blackwell (SM100+) CUDA kernel for Gemma 4 GeGLU (tanh) + NVFP4 quantization.
//
// Reads [num_rows, 2 * d] BF16 gate/up rows once with 128-bit evict-first loads,
// either stacked (gate | up) or interleaved in 16-column blocks [gate_16, up_16, ...],
// writes packed E2M1 nibbles [num_rows, d / 2] uint8 with 64-bit coalesced stores,
// and writes 128x4-swizzled E4M3 block scales with 128-bit (uint4) coalesced stores
// covering an entire 512-byte scale tile per CTA.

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

__device__ __forceinline__ float rcp_approx(float x) {
    float out;
    asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ float tanh_approx_f32(float x) {
    float out;
    asm volatile("tanh.approx.f32 %0, %1;" : "=f"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ uint4 ld_global_cs_v4(const uint4* ptr) {
    uint4 val;
    asm volatile("ld.global.nc.L1::evict_first.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w)
                 : "l"(ptr));
    return val;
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

template <bool APPROX_TANH>
__global__ void gelu_tanh_mul_nvfp4_quant_kernel(
    const __nv_bfloat16* __restrict__ x_ptr,
    uint8_t* __restrict__ packed_ptr,
    uint8_t* __restrict__ sf_ptr,
    const float* __restrict__ global_scale_ptr,
    int64_t num_rows,
    int64_t d,
    int64_t num_k_tiles,
    bool gate_up_interleaved) {
    const int64_t k_tile = static_cast<int64_t>(blockIdx.x);
    const int64_t m_tile = static_cast<int64_t>(blockIdx.y);
    const int tx = static_cast<int>(threadIdx.x);  // 0..3 (4 groups per k_tile)
    const int ty = static_cast<int>(threadIdx.y);  // 0..31 (row % 32)

    const int64_t group = (k_tile << 2) + tx;
    const int64_t num_groups = d >> 4;
    const bool valid_group = group < num_groups;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif

    const float global_scale = __ldg(global_scale_ptr);
    const float rcp_global_scale = rcp_approx(global_scale);
    const float rcp_6 = rcp_approx(6.0f);

    uint32_t sf_words[4];

#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int64_t row = (m_tile << 7) + (q << 5) + ty;
        uint32_t sf_byte = 0u;

        if (row < num_rows && valid_group) {
            const int64_t row_off = row * (d << 1);
            const int64_t gate_off = gate_up_interleaved ? (group << 5) : (group << 4);
            const int64_t up_off = gate_up_interleaved ? gate_off + 16 : d + gate_off;
            const uint4* gate_v4 =
                reinterpret_cast<const uint4*>(x_ptr + row_off + gate_off);
            const uint4* up_v4 =
                reinterpret_cast<const uint4*>(x_ptr + row_off + up_off);

            const uint4 g0 = ld_global_cs_v4(gate_v4);
            const uint4 g1 = ld_global_cs_v4(gate_v4 + 1);
            const uint4 u0 = ld_global_cs_v4(up_v4);
            const uint4 u1 = ld_global_cs_v4(up_v4 + 1);

            const uint32_t g_raw[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
            const uint32_t u_raw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};

            float act[16];
            float amax = 0.0f;

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                __nv_bfloat162 gb = *reinterpret_cast<const __nv_bfloat162*>(&g_raw[i]);
                __nv_bfloat162 ub = *reinterpret_cast<const __nv_bfloat162*>(&u_raw[i]);
                float2 gf = __bfloat1622float2(gb);
                float2 uf = __bfloat1622float2(ub);

                float g_lo = gf.x;
                float in_lo = 0.7978845608028654f * (g_lo + 0.044715f * (g_lo * g_lo * g_lo));
                float t_lo = APPROX_TANH ? tanh_approx_f32(in_lo) : tanhf(in_lo);
                float a_lo = __bfloat162float(__float2bfloat16(0.5f * g_lo * (1.0f + t_lo) * uf.x));

                float g_hi = gf.y;
                float in_hi = 0.7978845608028654f * (g_hi + 0.044715f * (g_hi * g_hi * g_hi));
                float t_hi = APPROX_TANH ? tanh_approx_f32(in_hi) : tanhf(in_hi);
                float a_hi = __bfloat162float(__float2bfloat16(0.5f * g_hi * (1.0f + t_hi) * uf.y));

                act[2 * i] = a_lo;
                act[2 * i + 1] = a_hi;
                amax = fmaxf(amax, fmaxf(fabsf(a_lo), fabsf(a_hi)));
            }

            const __nv_fp8_storage_t sf_storage =
                __nv_cvt_float_to_fp8(global_scale * (amax * rcp_6), __NV_SATFINITE, __NV_E4M3);
            __nv_fp8_e4m3 sf_fp8;
            sf_fp8.__x = sf_storage;
            const float sf_f32 = static_cast<float>(sf_fp8);
            const float out_scale =
                (sf_f32 != 0.0f) ? rcp_approx(sf_f32 * rcp_global_scale) : 0.0f;

            const uint32_t p0 = cvt_e2m1x8_f32(
                act[0] * out_scale, act[1] * out_scale, act[2] * out_scale, act[3] * out_scale,
                act[4] * out_scale, act[5] * out_scale, act[6] * out_scale, act[7] * out_scale);
            const uint32_t p1 = cvt_e2m1x8_f32(
                act[8] * out_scale, act[9] * out_scale, act[10] * out_scale, act[11] * out_scale,
                act[12] * out_scale, act[13] * out_scale, act[14] * out_scale, act[15] * out_scale);

            uint2* out_v2 = reinterpret_cast<uint2*>(packed_ptr + row * (d >> 1) + (group << 3));
            *out_v2 = make_uint2(p0, p1);
            sf_byte = static_cast<uint32_t>(sf_storage);
        }

        // Pack 4 contiguous group scales (tx=0..3) into one uint32 on tx==0.
        const uint32_t b0 = sf_byte;
        const uint32_t b1 = __shfl_xor_sync(0xffffffffu, b0, 1);
        const uint32_t b2 = __shfl_xor_sync(0xffffffffu, b0, 2);
        const uint32_t b3 = __shfl_xor_sync(0xffffffffu, b1, 2);
        if (tx == 0) {
            sf_words[q] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }

    if (tx == 0) {
        uint8_t* tile_ptr = sf_ptr + ((m_tile * num_k_tiles + k_tile) << 9);
        reinterpret_cast<uint4*>(tile_ptr)[ty] =
            make_uint4(sf_words[0], sf_words[1], sf_words[2], sf_words[3]);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

template <bool APPROX_TANH>
static void launch_gelu_impl(
    const dim3& grid,
    const dim3& block,
    cudaStream_t stream,
    const __nv_bfloat16* x_ptr,
    uint8_t* packed_ptr,
    uint8_t* sf_ptr,
    const float* global_scale_ptr,
    int64_t num_rows,
    int64_t d,
    int64_t num_k_tiles,
    bool gate_up_interleaved) {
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
            gelu_tanh_mul_nvfp4_quant_kernel<APPROX_TANH>,
            x_ptr,
            packed_ptr,
            sf_ptr,
            global_scale_ptr,
            num_rows,
            d,
            num_k_tiles,
            gate_up_interleaved);
    } else {
        gelu_tanh_mul_nvfp4_quant_kernel<APPROX_TANH><<<grid, block, 0, stream>>>(
            x_ptr,
            packed_ptr,
            sf_ptr,
            global_scale_ptr,
            num_rows,
            d,
            num_k_tiles,
            gate_up_interleaved);
    }
}

}  // namespace

extern "C" void launch_gelu_tanh_mul_nvfp4_quant_v2(
    const void* x_ptr,
    void* packed_ptr,
    void* sf_ptr,
    const float* global_scale_ptr,
    int64_t num_rows,
    int64_t d,
    int64_t num_k_tiles,
    int approx_tanh,
    int gate_up_interleaved,
    void* stream_ptr) {
    if (num_rows <= 0) {
        return;
    }
    const dim3 block(4, 32, 1);
    const dim3 grid(static_cast<unsigned int>(num_k_tiles),
                    static_cast<unsigned int>((num_rows + 127) >> 7),
                    1);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (approx_tanh) {
        launch_gelu_impl<true>(
            grid, block, stream,
            reinterpret_cast<const __nv_bfloat16*>(x_ptr),
            reinterpret_cast<uint8_t*>(packed_ptr),
            reinterpret_cast<uint8_t*>(sf_ptr),
            global_scale_ptr,
            num_rows, d, num_k_tiles, gate_up_interleaved != 0);
    } else {
        launch_gelu_impl<false>(
            grid, block, stream,
            reinterpret_cast<const __nv_bfloat16*>(x_ptr),
            reinterpret_cast<uint8_t*>(packed_ptr),
            reinterpret_cast<uint8_t*>(sf_ptr),
            global_scale_ptr,
            num_rows, d, num_k_tiles, gate_up_interleaved != 0);
    }
}
