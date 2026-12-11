// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// CUDA port of csrc/attention/octave_format.cuh: __builtin_amdgcn_perm
// (v_perm_b32, byte selectors) replaced by __byte_perm (nibble selectors);
// scalar codebook tables and the codebook midpoints added for the store kernel.
//
// Byte layout of one Octave slot (one token, one KV head). The PyTorch
// reference in vllm/v1/attention/ops/rocm_octave.py is the source of truth.
//
//   [0, OFF_KN)       K RoPE block (dims 0-63), rotated, 4-bit codes
//   [OFF_KN, OFF_V)   K NoPE blocks (dims 64-255), rotated, 3-bit codes
//   [OFF_V, OFF_SC)   V, rotated, VBITS-bit codes
//   [OFF_SC, ...)     fp16 scales: K block 0..3, V
//
// Compact K (KC): K rotated over all 256 dims like V, 3-bit codes for every
// dim (OFF_KN = 0), one K scale; slots pad to 4 bytes instead of 8.
//
// 4-bit codes: dims 8i..8i+7 in one dword, low nibbles = dims 0-3, high
// nibbles = dims 4-7. 3-bit codes: a 2-bit plane (16 dims per dword, dims
// 4k..4k+3 at bit 2k of bytes 0-3) followed by a 1-bit plane (32 dims per
// dword, dims 4k..4k+3 at bit k of bytes 0-3). A code c of a block with
// scale s stands for LUT[c] * s / LUT_ONE, LUT being the int8 Lloyd-Max
// codebook of its width.

#pragma once

#include <cstdint>

#include <cuda_fp16.h>

namespace octave {

constexpr int D = 256;       // head size
constexpr int R = 64;        // RoPE dims (K block 0)
constexpr int N = D - R;     // NoPE dims (K blocks 1-3)
constexpr int NKB = D / 64;  // K Hadamard blocks
constexpr float LUT_ONE = 64.0f;

template <int VBITS, bool KC = false>
struct Format {
  static constexpr int KR = KC ? 0 : R;  // K dims with 4-bit codes
  static constexpr int KN = D - KR;      // K dims with 3-bit codes
  static constexpr int OFF_KN = KR * 4 / 8;
  static constexpr int OFF_V = OFF_KN + KN * 3 / 8;
  static constexpr int OFF_SC = OFF_V + D * VBITS / 8;
  static constexpr int NUM_KSC = KC ? 1 : NKB;
  static constexpr int NUM_SC = NUM_KSC + 1;
  static constexpr int ALIGN = KC ? 4 : 8;
  static constexpr int SLOT = (OFF_SC + 2 * NUM_SC + ALIGN - 1) / ALIGN * ALIGN;
};

static_assert(Format<3, true>::SLOT == 196, "compact K3V3 slot");
static_assert(Format<3, false>::SLOT == 216, "K3V3 slot");
static_assert(Format<4, false>::SLOT == 248, "K3V4 slot");

// Format id passed by the host: V bits, plus 16 for compact K.
constexpr int kCompactFlag = 16;

// int8 Lloyd-Max codebooks as perm tables: byte c of the table is LUT[c].
//   3-bit: -127 -79 -45 -14 14 45 79 127
//   4-bit: -126 -95 -74 -58 -43 -30 -18 -6 6 18 30 43 58 74 95 126
constexpr uint32_t LUT3_LO = 0xF2D3B181u, LUT3_HI = 0x7F4F2D0Eu;
constexpr uint32_t LUT4_0 = 0xC6B6A182u, LUT4_1 = 0xFAEEE2D5u;
constexpr uint32_t LUT4_2 = 0x2B1E1206u, LUT4_3 = 0x7E5F4A3Au;

// Four byte codes (each < 8) -> the __byte_perm selector picking byte c of
// {hi:lo} for every result byte (one nibble per result byte).
__device__ __forceinline__ uint32_t perm_selector(uint32_t codes) {
  return (codes & 0x7u) | ((codes >> 4) & 0x70u) | ((codes >> 8) & 0x700u) |
         ((codes >> 12) & 0x7000u);
}

// Four 3-bit codes (one per byte) -> their four int8 codebook values.
__device__ __forceinline__ uint32_t lut3(uint32_t codes) {
  return __byte_perm(LUT3_LO, LUT3_HI, perm_selector(codes));
}
// Four 4-bit codes (one per byte) -> their four int8 codebook values.
__device__ __forceinline__ uint32_t lut4(uint32_t codes) {
  const uint32_t sel = perm_selector(codes & 0x07070707u);
  const uint32_t lo = __byte_perm(LUT4_0, LUT4_1, sel);
  const uint32_t hi = __byte_perm(LUT4_2, LUT4_3, sel);
  const uint32_t m = ((codes >> 3) & 0x01010101u) * 0xFFu;
  return (hi & m) | (lo & ~m);
}

// Scalar codebooks (same values) and their midpoints, which are exactly the
// bucketize boundaries of the reference: (LUT[1:] + LUT[:-1]) / 2.
__device__ constexpr float kLut3[8] = {-127.f, -79.f, -45.f, -14.f,
                                       14.f,   45.f,  79.f,  127.f};
__device__ constexpr float kLut4[16] = {
    -126.f, -95.f, -74.f, -58.f, -43.f, -30.f, -18.f, -6.f,
    6.f,    18.f,  30.f,  43.f,  58.f,  74.f,  95.f,  126.f};
__device__ constexpr float kThr3[7] = {-103.f, -62.f, -29.5f, 0.f,
                                       29.5f,  62.f,  103.f};
__device__ constexpr float kThr4[15] = {-110.5f, -84.5f, -66.f, -50.5f, -36.5f,
                                        -24.f,   -12.f,  0.f,   12.f,   24.f,
                                        36.5f,   50.5f,  66.f,  84.5f,  110.5f};

// fp16 scale i of a slot (little endian, any alignment) as float.
__device__ __forceinline__ float scale_at(const uint8_t* sc, int i) {
  const unsigned short b = (unsigned short)(sc[2 * i] | (sc[2 * i + 1] << 8));
  return __half2float(__ushort_as_half(b));
}

}  // namespace octave
