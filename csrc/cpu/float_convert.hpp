#pragma once

#include <bit>
#include <cstdint>

inline float bf16_to_float(uint16_t bf16) {
  uint32_t bits = static_cast<uint32_t>(bf16) << 16;
  return std::bit_cast<float>(bits);
}

inline uint16_t float_to_bf16(float fp32) {
  uint32_t bits = std::bit_cast<uint32_t>(fp32);
  return static_cast<uint16_t>(bits >> 16);
}

/************************************************
 * Copyright (c) 2015 Princeton Vision Group
 * Licensed under the MIT license.
 * Codes below copied from
 * https://github.com/PrincetonVision/marvin/tree/master/tools/tensorIO_matlab
 *************************************************/
inline uint16_t float_to_fp16(float fp32) {
  uint16_t fp16;

  unsigned u, remainder, shift, lsb, lsb_s1, lsb_m1;
  unsigned sign, exponent, mantissa;

  uint32_t x = std::bit_cast<uint32_t>(fp32);
  u = (x & 0x7fffffff);

  // Get rid of +NaN/-NaN case first.
  if (u > 0x7f800000) {
    fp16 = 0x7fffU;
    return fp16;
  }

  sign = ((x >> 16) & 0x8000);

  // Get rid of +Inf/-Inf, +0/-0.
  if (u > 0x477fefff) {
    fp16 = sign | 0x7c00U;
    return fp16;
  }
  if (u < 0x33000001) {
    fp16 = (sign | 0x0000);
    return fp16;
  }

  exponent = ((u >> 23) & 0xff);
  mantissa = (u & 0x7fffff);

  if (exponent > 0x70) {
    shift = 13;
    exponent -= 0x70;
  } else {
    shift = 0x7e - exponent;
    exponent = 0;
    mantissa |= 0x800000;
  }
  lsb = (1 << shift);
  lsb_s1 = (lsb >> 1);
  lsb_m1 = (lsb - 1);

  // Round to nearest even.
  remainder = (mantissa & lsb_m1);
  mantissa >>= shift;
  if (remainder > lsb_s1 || (remainder == lsb_s1 && (mantissa & 0x1))) {
    ++mantissa;
    if (!(mantissa & 0x3ff)) {
      ++exponent;
      mantissa = 0;
    }
  }

  fp16 = (sign | (exponent << 10) | mantissa);

  return fp16;
}

inline float fp16_to_float(uint16_t fp16) {
  uint32_t sign = (static_cast<uint32_t>(fp16) & 0x8000u) << 16;
  uint32_t abs_h = fp16 & 0x7fffu;
  uint32_t normal = (abs_h << 13) + 0x38000000u;
  // Reinterpret (1 + man * 2^-10) * 2^-14 and subtract 2^-14 so subnormals
  // stay normal in binary32 (exact in all rounding modes and FTZ/DAZ-safe).
  constexpr uint32_t denorm_magic = 0x38800000u;
  uint32_t denorm = std::bit_cast<uint32_t>(
      std::bit_cast<float>(denorm_magic | (abs_h << 13)) -
      std::bit_cast<float>(denorm_magic));
  // Clear sign bit produced by 2^-14 - 2^-14 under FE_DOWNWARD.
  denorm &= 0x7fffffffu;
  uint32_t finite = (abs_h < 0x0400u) ? denorm : normal;
  uint32_t res = (abs_h >= 0x7c00u) ? 0x7f800000u : finite;
  return std::bit_cast<float>((abs_h > 0x7c00u) ? 0x7fffffffu : (sign | res));
}
