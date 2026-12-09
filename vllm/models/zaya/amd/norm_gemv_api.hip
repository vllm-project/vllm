// C launch API of norm_gemv.hip, loaded with ctypes by norm_gemv.py (which
// checks shapes, dtypes and contiguity); returns the launch's hipError_t.
#include "norm_gemv.hip"

using namespace zaya_norm_gemv;

extern "C" {

long zaya_norm_gemv_max_rows() { return MAX_ROWS; }
long zaya_norm_gemv_hidden() { return H; }

// out [M, N] = RMSNorm(r) @ weight^T (+ bias) and residual_out [M, H] = r for
// r = (x + x_bias) * x_scale + (residual + residual_bias) * residual_scale;
// x BF16 rows at x_stride, residual FP32 [M, H], the per-column parameters and
// norm weight BF16 [H], weight BF16 [N, H], bias BF16 [N] or null; given
// normed_out (BF16 rows at normed_stride), the normed rows are stored too.
int zaya_norm_gemv_forward(const void* x, long x_stride, const float* residual, const void* x_bias,
                           const void* x_scale, const void* residual_bias, const void* residual_scale,
                           const void* norm_weight, float eps, const void* weight, const void* bias, int N, void* out,
                           long out_stride, float* residual_out, void* normed_out, long normed_stride, int M,
                           hipStream_t stream) {
  if (M <= 0) return hipSuccess;
  auto u = [](const void* p) { return reinterpret_cast<const unsigned short*>(p); };
  const dim3 grid((N + COLS_PER_GROUP - 1) / COLS_PER_GROUP);
#define LAUNCH(MM)                                                                                              \
  norm_gemv<MM><<<grid, THREADS, 0, stream>>>(u(x), x_stride, residual, u(x_bias), u(x_scale), u(residual_bias), \
                                              u(residual_scale), u(norm_weight), eps, u(weight), u(bias), N,      \
                                              reinterpret_cast<unsigned short*>(out), out_stride, residual_out,  \
                                              reinterpret_cast<unsigned short*>(normed_out), normed_stride)
  switch (M) {
    case 1: LAUNCH(1); break;
    case 2: LAUNCH(2); break;
    case 3: LAUNCH(3); break;
    case 4: LAUNCH(4); break;
    default: return hipErrorInvalidValue;
  }
#undef LAUNCH
  return hipGetLastError();
}

}  // extern "C"
