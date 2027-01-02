// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once

#include <arm_neon.h>

#include <limits>

#include "../cpu_types.hpp"

namespace topk_topp_neon {
namespace {

// FP64 accumulation avoids losing precision in softmax sums over long rows.
struct Fp64Acc16 {
  float64x2_t acc[8] = {vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0),
                        vdupq_n_f64(0.0), vdupq_n_f64(0.0), vdupq_n_f64(0.0),
                        vdupq_n_f64(0.0), vdupq_n_f64(0.0)};
  inline void add(float32x4_t x, int i) {
    acc[2 * i] = vaddq_f64(acc[2 * i], vcvt_f64_f32(vget_low_f32(x)));
    acc[2 * i + 1] = vaddq_f64(acc[2 * i + 1], vcvt_f64_f32(vget_high_f32(x)));
  }

  inline double reduce() const {
    float64x2_t sum = acc[0];
    for (int i = 1; i < 8; ++i) sum = vaddq_f64(sum, acc[i]);
    return vaddvq_f64(sum);
  }
};

#if !defined(CPU_CAPABILITY_SVE128) && !defined(CPU_CAPABILITY_SVE256)
struct ExpAccumulator : Fp64Acc16 {
  inline void add(const vec_op::FP32Vec16& v) {
    for (int i = 0; i < 4; ++i) {
      Fp64Acc16::add(v.reg.val[i], i);
    }
  }
};

inline vec_op::FP32Vec16 zero_pad_lanes(const vec_op::FP32Vec16& v,
                                        const vec_op::FP32Vec16& e,
                                        float pad_sentinel) {
  const float32x4_t pad = vdupq_n_f32(pad_sentinel);
  const float32x4_t zero = vdupq_n_f32(0.0f);
  vec_op::FP32Vec16 out(vec_op::uninit);
  for (int i = 0; i < 4; ++i) {
    out.reg.val[i] = vec_op::FP32Vec16::VectorizedT(
        vbslq_f32(vcgtq_f32(v.reg.val[i], pad), e.reg.val[i], zero));
  }
  return out;
}
#endif

inline double sum_gt_to_double(const float* buf, int n, float threshold,
                               int& j) {
  Fp64Acc16 acc;
  const float32x4_t thr = vdupq_n_f32(threshold);
  const float32x4_t zero = vdupq_n_f32(0.0f);
  for (; j + 16 <= n; j += 16) {
    for (int r = 0; r < 4; ++r) {
      const float32x4_t v = vld1q_f32(buf + j + 4 * r);
      acc.add(vbslq_f32(vcgtq_f32(v, thr), v, zero), r);
    }
  }
  return acc.reduce();
}

inline int count_within_tol(const float* row, int V, float center, float tol,
                            int& i) {
  int n = 0;
  const float32x4_t c = vdupq_n_f32(center);
  const float32x4_t t = vdupq_n_f32(tol);
  for (; i + 16 <= V; i += 16) {
    for (int r = 0; r < 4; ++r) {
      const float32x4_t v = vld1q_f32(row + i + 4 * r);
      const uint32x4_t mask = vcltq_f32(vabsq_f32(vsubq_f32(v, c)), t);
      n += (int)vaddvq_u32(vshrq_n_u32(mask, 31));
    }
  }
  return n;
}

inline void mask_write_below(float* row, int V, float threshold, float fill,
                             int& i) {
  const float32x4_t thr = vdupq_n_f32(threshold);
  const float32x4_t fv = vdupq_n_f32(fill);
  for (; i + 16 <= V; i += 16) {
    for (int r = 0; r < 4; ++r) {
      float32x4_t v = vld1q_f32(row + i + 4 * r);
      v = vbslq_f32(vcgtq_f32(v, thr), v, fv);
      vst1q_f32(row + i + 4 * r, v);
    }
  }
}

inline void vec_max_min_with_pad_blend(const float* row, int V,
                                       float pad_sentinel, float& max_l,
                                       float& min_l, int& n_finite, int& i) {
  const float32x4_t neg_inf =
      vdupq_n_f32(-std::numeric_limits<float>::infinity());
  const float32x4_t pos_inf =
      vdupq_n_f32(std::numeric_limits<float>::infinity());
  const float32x4_t pad = vdupq_n_f32(pad_sentinel);
  float32x4_t maxv[4] = {neg_inf, neg_inf, neg_inf, neg_inf};
  float32x4_t minv[4] = {pos_inf, pos_inf, pos_inf, pos_inf};
  for (; i + 16 <= V; i += 16) {
    for (int r = 0; r < 4; ++r) {
      const float32x4_t x = vld1q_f32(row + i + 4 * r);
      const uint32x4_t fin = vcgtq_f32(x, pad);
      n_finite += (int)vaddvq_u32(vshrq_n_u32(fin, 31));
      maxv[r] = vmaxq_f32(maxv[r], vbslq_f32(fin, x, neg_inf));
      minv[r] = vminq_f32(minv[r], vbslq_f32(fin, x, pos_inf));
    }
  }
  max_l = vmaxvq_f32(
      vmaxq_f32(vmaxq_f32(maxv[0], maxv[1]), vmaxq_f32(maxv[2], maxv[3])));
  min_l = vminvq_f32(
      vminq_f32(vminq_f32(minv[0], minv[1]), vminq_f32(minv[2], minv[3])));
}

inline void scan_pivot_stats(const float* buf, int n, float pivot, float& ma,
                             int& na, int& i) {
  const float32x4_t vpivot = vdupq_n_f32(pivot);
  const float32x4_t pos_inf =
      vdupq_n_f32(std::numeric_limits<float>::infinity());
  float32x4_t vmin = pos_inf;
  for (; i + 16 <= n; i += 16) {
    for (int r = 0; r < 4; ++r) {
      const float32x4_t values = vld1q_f32(buf + i + 4 * r);
      const uint32x4_t above = vcgtq_f32(values, vpivot);
      na += (int)vaddvq_u32(vshrq_n_u32(above, 31));
      vmin = vminq_f32(vmin, vbslq_f32(above, values, pos_inf));
    }
  }
  ma = vminvq_f32(vmin);
}

}  // namespace
}  // namespace topk_topp_neon
