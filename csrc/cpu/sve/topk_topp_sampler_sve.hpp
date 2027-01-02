// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <arm_sve.h>

#include "../cpu_types.hpp"

namespace topk_topp_sve {
namespace {

struct ExpAccumulator {
  typedef svfloat64_t Float64Vector
      __attribute__((arm_sve_vector_bits(__ARM_FEATURE_SVE_BITS)));
  static constexpr int kRegisters = vec_op::FP32Vec16::VEC_REG_NUM;
  Float64Vector even[kRegisters] = {};
  Float64Vector odd[kRegisters] = {};

  inline void add(const vec_op::FP32Vec16& v) {
    const svbool_t pg = svptrue_b64();
    for (int i = 0; i < kRegisters; ++i) {
      const auto x = static_cast<svfloat32_t>(v.reg.val[i]);
      // Widening takes the even lanes. Move the odd lanes into position too.
      even[i] = svadd_f64_x(pg, even[i], svcvt_f64_f32_x(pg, x));
      odd[i] = svadd_f64_x(pg, odd[i], svcvt_f64_f32_x(pg, svtrn2_f32(x, x)));
    }
  }

  inline double reduce() const {
    const svbool_t pg = svptrue_b64();
    svfloat64_t sum = svadd_f64_x(pg, even[0], odd[0]);
    for (int i = 1; i < kRegisters; ++i) {
      sum = svadd_f64_x(pg, sum, svadd_f64_x(pg, even[i], odd[i]));
    }
    return svaddv_f64(pg, sum);
  }
};

inline vec_op::FP32Vec16 zero_pad_lanes(const vec_op::FP32Vec16& v,
                                        const vec_op::FP32Vec16& e,
                                        float pad_sentinel) {
  const svbool_t pg = svptrue_b32();
  const svfloat32_t zero = svdup_n_f32(0.0f);
  vec_op::FP32Vec16 out(vec_op::uninit);
  for (int i = 0; i < vec_op::FP32Vec16::VEC_REG_NUM; ++i) {
    const auto xv = static_cast<svfloat32_t>(v.reg.val[i]);
    const auto xe = static_cast<svfloat32_t>(e.reg.val[i]);
    const svbool_t keep = svcmpgt_n_f32(pg, xv, pad_sentinel);
    out.reg.val[i] = vec_op::FP32Vec16::VectorizedT(svsel_f32(keep, xe, zero));
  }
  return out;
}

}  // namespace
}  // namespace topk_topp_sve
