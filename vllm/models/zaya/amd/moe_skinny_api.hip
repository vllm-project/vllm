// C launch API of moe_skinny.hip, loaded with ctypes by moe_skinny.py (which
// checks shapes, dtypes and alignment); returns the launch's hipError_t.
#include "moe_skinny.hip"

using namespace zaya_skinny;

namespace {
constexpr int H = 2048;  // hidden size
constexpr int I = 2048;  // expert intermediate size

int launch_stage2(const void* h, const void* w2, const int* ids, const float* weights, void* out, long h_stride,
                  long w2_stride, long out_stride, int M, hipStream_t stream) {
  stage2<H, I><<<M * (H / 16), THREADS, 0, stream>>>(reinterpret_cast<const bf16_t*>(h),
                                                     reinterpret_cast<const bf16_t*>(w2), ids, weights,
                                                     reinterpret_cast<bf16_t*>(out), h_stride, w2_stride,
                                                     out_stride);
  return hipGetLastError();
}
}  // namespace

extern "C" {

// out [M, H] = top-1 MoE of hidden [M, H] with expert ids and route weights
// [M] (int32, FP32), over BF16 experts w1 [E, 2I, H] and w2 [E, H, I]
// preshuffled for AITER (`shuffle_weight(w, layout=(16, 16))`, per-expert
// strides w1_stride, w2_stride); h [M, I] is scratch. Row strides in elements.
int zaya_moe_skinny_forward(const void* hidden, long hidden_stride, const int* ids, const float* weights,
                            const void* w1, long w1_stride, const void* w2, long w2_stride, void* h, long h_stride,
                            void* out, long out_stride, int M, hipStream_t stream) {
  if (M <= 0) return hipSuccess;
  stage1<H, I><<<M * (I / 16), THREADS, 0, stream>>>(reinterpret_cast<const bf16_t*>(hidden),
                                                     reinterpret_cast<const bf16_t*>(w1),
                                                     reinterpret_cast<bf16_t*>(h), ids, hidden_stride, w1_stride,
                                                     h_stride);
  return launch_stage2(h, w2, ids, weights, out, h_stride, w2_stride, out_stride, M, stream);
}

// As zaya_moe_skinny_forward, with the routing computed in stage 1 from the router's split-path fc2 slices
// (router_tail.hip `router_head_row`; partial [SPLITS, SPLIT_MAX_ROWS, R] fp32), its fc2 bias b2 [R], out_proj
// weight wo [C, R] (BF16) and balancing biases [C]: stage 1 writes the route weights and ids [M] (ids as
// int32 bits), which stage 2 then reads. At most SPLIT_MAX_ROWS rows.
int zaya_moe_skinny_head_forward(const void* hidden, long hidden_stride, float* ids, float* weights,
                                 const void* w1, long w1_stride, const void* w2, long w2_stride, void* h,
                                 long h_stride, void* out, long out_stride, int M, const float* partial,
                                 const void* b2, const void* wo, const float* bias, int C, hipStream_t stream) {
  if (M <= 0) return hipSuccess;
  if (M > zaya_router::SPLIT_MAX_ROWS || C > zaya_router::CMAX) return hipErrorInvalidValue;
  const RouterHead rh{partial, reinterpret_cast<const unsigned short*>(b2),
                      reinterpret_cast<const unsigned short*>(wo), bias, C, weights, ids};
  stage1<H, I, true><<<M * (I / 16), THREADS, 0, stream>>>(reinterpret_cast<const bf16_t*>(hidden),
                                                           reinterpret_cast<const bf16_t*>(w1),
                                                           reinterpret_cast<bf16_t*>(h), nullptr, hidden_stride,
                                                           w1_stride, h_stride, rh);
  return launch_stage2(h, w2, reinterpret_cast<const int*>(ids), weights, out, h_stride, w2_stride, out_stride, M,
                       stream);
}

}  // extern "C"
