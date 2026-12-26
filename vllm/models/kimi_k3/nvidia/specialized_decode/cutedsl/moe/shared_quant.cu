// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include <cuda_runtime.h>
#include <cstdint>
#include <cuda_bf16.h>

// Same expression as vLLM's situ_activation (csrc/activation_kernels.cu)
__device__ __forceinline__ float situ_tanh(float x) { return tanhf(x); }
__device__ __forceinline__ float situ_activation(float g, float u, float beta,
                                                 float linear_beta,
                                                 bool clamp_up, float inv_beta,
                                                 float inv_linear_beta) {
  const float gate_out =
      (0.5f * beta) * situ_tanh(g * inv_beta) * (1.0f + situ_tanh(g * 0.5f));
  const float up_out =
      clamp_up ? linear_beta * situ_tanh(u * inv_linear_beta) : u;
  return gate_out * up_out;
}

// FlashInfer quantization_cute_dsl_utils.float_to_ue8m0_fast
__device__ __forceinline__ uint32_t float_to_ue8m0(float value) {
  uint32_t r;
  asm("{\n"
      ".reg .pred p_zero, p_has_mant, p_exp_zero, p_tiny_sub, p_ovf;\n"
      ".reg .u32 bits, exp_biased, mantissa, bump, result;\n"
      "setp.le.f32 p_zero, %1, 0f00000000;\n"
      "mov.b32 bits, %1;\n"
      "shr.b32 exp_biased, bits, 23;\n"
      "and.b32 exp_biased, exp_biased, 255;\n"
      "and.b32 mantissa, bits, 0x7FFFFF;\n"
      "setp.ne.u32 p_has_mant, mantissa, 0;\n"
      "selp.u32 bump, 1, 0, p_has_mant;\n"
      "setp.eq.u32 p_exp_zero, exp_biased, 0;\n"
      "setp.le.u32 p_tiny_sub, mantissa, 0x400000;\n"
      "and.pred p_tiny_sub, p_exp_zero, p_tiny_sub;\n"
      "@p_tiny_sub mov.u32 bump, 0;\n"
      "add.u32 result, exp_biased, bump;\n"
      "setp.gt.u32 p_ovf, result, 254;\n"
      "selp.u32 result, 254, result, p_ovf;\n"
      "selp.u32 %0, 0, result, p_zero;\n"
      "}\n"
      : "=r"(r)
      : "f"(value));
  return r;
}

// FlashInfer ue8m0_to_inv_scale_fast
__device__ __forceinline__ float ue8m0_to_inv_scale(uint32_t e) {
  float r;
  asm("{\n"
      ".reg .s32 new_exp;\n"
      ".reg .b32 float_bits;\n"
      ".reg .pred p_zero;\n"
      "setp.eq.u32 p_zero, %1, 0;\n"
      "sub.s32 new_exp, 254, %1;\n"
      "max.s32 new_exp, new_exp, 0;\n"
      "shl.b32 float_bits, new_exp, 23;\n"
      "mov.b32 %0, float_bits;\n"
      "@p_zero mov.b32 %0, 0;\n"
      "}\n"
      : "=f"(r)
      : "r"(e));
  return r;
}

// FlashInfer bfloat2_to_fp8x2_scaled (two BF16 in one word, low half first)
__device__ __forceinline__ uint32_t bf16x2_to_fp8x2(uint32_t bf2,
                                                    float inv_scale) {
  uint32_t r;
  asm("{\n"
      ".reg .b32 lo, hi;\n"
      ".reg .f32 f0, f1;\n"
      ".reg .b16 fp8_pair;\n"
      "and.b32 lo, %1, 0xFFFF;\n"
      "shr.b32 hi, %1, 16;\n"
      "shl.b32 lo, lo, 16;\n"
      "shl.b32 hi, hi, 16;\n"
      "mov.b32 f0, lo;\n"
      "mov.b32 f1, hi;\n"
      "mul.f32 f0, f0, %2;\n"
      "mul.f32 f1, f1, %2;\n"
      "min.f32 f0, f0, 0f43E00000;\n"
      "max.f32 f0, f0, 0fC3E00000;\n"
      "min.f32 f1, f1, 0f43E00000;\n"
      "max.f32 f1, f1, 0fC3E00000;\n"
      "cvt.rn.satfinite.e4m3x2.f32 fp8_pair, f1, f0;\n"
      "cvt.u32.u16 %0, fp8_pair;\n"
      "}\n"
      : "=r"(r)
      : "r"(bf2), "f"(inv_scale));
  return r;
}

// FlashInfer compute_sf_index_swizzled_128x4_gpu
__device__ __forceinline__ int sf_index_128x4(int row, int col,
                                              int padded_cols) {
  return (col % 4) + (col / 4) * 512 + (row % 32) * 16 +
         ((row % 128) / 32) * 4 + (row / 128) * (128 * padded_cols);
}

static __global__ void __launch_bounds__(256)
    shared_quant(const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ y,
                 uint8_t* __restrict__ sf, int m, int padded) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < (padded - m) * 6)
    *reinterpret_cast<uint32_t*>(
        sf + sf_index_128x4(m + i / 6, (i % 6) * 4, 24)) = 0;
  if (i >= m * 768) return;
  int row = i / 768;
  const auto p = x + i + row * 768;
  float gate = __bfloat162float(p[0]), up = __bfloat162float(p[768]);
  auto a = __float2bfloat16(
      situ_activation(gate, up, 4.f, 25.f, true, 0.25f, 1.f / 25.f));
  unsigned raw = __bfloat16_as_ushort(a);
  unsigned mag = raw & 0x7fff;
  if (mag > 0x7f80) mag = 0;
  unsigned peak = __reduce_max_sync(0xffffffffu, mag);
  float norm = __uint_as_float(peak << 16) * __uint_as_float(0x3b124925u);
  uint32_t e = float_to_ue8m0(norm);
  if (!(i & 31))
    sf[sf_index_128x4(row, (i % 768) / 32, 24)] = static_cast<uint8_t>(e);
  unsigned both = raw | (__shfl_xor_sync(0xffffffffu, raw, 1) << 16);
  if (!(i & 1))
    *reinterpret_cast<uint16_t*>(y + i) =
        bf16x2_to_fp8x2(both, ue8m0_to_inv_scale(e));
}

// A warp owns a 32-element scale group. The first threads also clear the
// unused scale rows in the single 128-row swizzle tile.
extern "C" int k31_shared_quant(const __nv_bfloat16* x, uint8_t* q,
                                uint8_t* scales, int rows,
                                cudaStream_t stream) {
  shared_quant<<<rows * 3, 256, 0, stream>>>(x, q, scales, rows, 128);
  return static_cast<int>(cudaGetLastError());
}
