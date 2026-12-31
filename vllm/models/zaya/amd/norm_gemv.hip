// ZAYA1's residual scaling + RMSNorm folded into the GEMV that consumes the
// normed rows (the CCA input projection), for decode steps of up to MAX_ROWS
// rows on gfx950: one launch instead of the norm kernel and a skinny GEMM.
//
// Every workgroup issues its weight loads, then recomputes the new residual
//   r = (x + x_bias) * x_scale + (residual + residual_bias) * residual_scale
// (fp32) and its RMSNorm in the model dtype for every row into LDS, so the
// weights' HBM latency hides under the norm; workgroup 0 also stores r (and,
// given normed_out, the normed rows, for a consumer besides the GEMV). Each
// wave then computes ROWS_PER_WAVE output columns: lane l holds 8 consecutive
// K elements of each 512-element chunk, FP32 FMAs, a butterfly over the wave.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace zaya_norm_gemv {

typedef unsigned int u4v __attribute__((ext_vector_type(4)));

constexpr int H = 2048;  // hidden size
constexpr int WAVES = 4;
constexpr int THREADS = 64 * WAVES;
constexpr int ROWS_PER_WAVE = 1;  // fastest for single-request decode
constexpr int COLS_PER_GROUP = WAVES * ROWS_PER_WAVE;
constexpr int CHUNKS = H / 512;
constexpr int MAX_ROWS = 4;

__device__ __forceinline__ float bf2f(unsigned short b) { return __uint_as_float((unsigned)b << 16); }
// f32 -> bf16, round to nearest even
__device__ __forceinline__ unsigned short f2bf(float x) {
  unsigned b = __float_as_uint(x);
  if (((b & 0x7f800000u) == 0x7f800000u) && (b & 0x007fffffu)) return 0x7fffu;
  return (unsigned short)((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float round_bf16(float x) { return bf2f(f2bf(x)); }

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
  for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o);
  return v;
}

template <int M>
__global__ void __launch_bounds__(THREADS)
    norm_gemv(const unsigned short* __restrict__ x, long x_stride, const float* __restrict__ residual,
              const unsigned short* __restrict__ x_bias, const unsigned short* __restrict__ x_scale,
              const unsigned short* __restrict__ residual_bias, const unsigned short* __restrict__ residual_scale,
              const unsigned short* __restrict__ norm_weight, float eps, const unsigned short* __restrict__ weight,
              const unsigned short* __restrict__ bias, int N, unsigned short* __restrict__ out, long out_stride,
              float* __restrict__ residual_out, unsigned short* __restrict__ normed_out, long normed_stride) {
  __shared__ float normed[M][H];
  __shared__ float partial[M][WAVES];
  const int t = threadIdx.x, lane = t & 63, wave = t >> 6;
  const int col0 = blockIdx.x * COLS_PER_GROUP + wave * ROWS_PER_WAVE;

  // Weights first: ROWS_PER_WAVE columns x CHUNKS pieces of 16 bytes per lane
  u4v w[ROWS_PER_WAVE][CHUNKS];
#pragma unroll
  for (int r = 0; r < ROWS_PER_WAVE; ++r) {
    const int col = min(col0 + r, N - 1);
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c)
      w[r][c] = __builtin_nontemporal_load((const u4v*)(weight + (long)col * H + c * 512 + lane * 8));
  }

  // Residual update and RMSNorm: thread t owns elements 8 t .. 8 t + 7
  constexpr int PER = H / THREADS;
  static_assert(PER == 8, "one 16-byte piece per thread");
  const int e0 = t * PER;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const u4v xv = *(const u4v*)(x + (long)m * x_stride + e0);
    const float4 r0 = *(const float4*)(residual + (long)m * H + e0);
    const float4 r1 = *(const float4*)(residual + (long)m * H + e0 + 4);
    const float rv[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
    float s = 0.f, out_r[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int e = e0 + j;
      const float xe = __uint_as_float(j & 1 ? xv[j >> 1] & 0xffff0000u : xv[j >> 1] << 16);
      const float r = (xe + bf2f(x_bias[e])) * bf2f(x_scale[e]) + (rv[j] + bf2f(residual_bias[e])) * bf2f(residual_scale[e]);
      out_r[j] = r;
      const float rb = round_bf16(r);
      normed[m][e] = rb;
      s += rb * rb;
    }
    if (blockIdx.x == 0) {
      *(float4*)(residual_out + (long)m * H + e0) = make_float4(out_r[0], out_r[1], out_r[2], out_r[3]);
      *(float4*)(residual_out + (long)m * H + e0 + 4) = make_float4(out_r[4], out_r[5], out_r[6], out_r[7]);
    }
    s = wave_sum(s);
    if (lane == 0) partial[m][wave] = s;
  }
  __syncthreads();
#pragma unroll
  for (int m = 0; m < M; ++m) {
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < WAVES; ++i) s += partial[m][i];
    const float inv = rsqrtf(s / H + eps);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int e = e0 + j;
      normed[m][e] = round_bf16(round_bf16(normed[m][e] * inv) * bf2f(norm_weight[e]));
    }
    if (normed_out && blockIdx.x == 0) {
      u4v packed;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        packed[j] = (unsigned)f2bf(normed[m][e0 + 2 * j]) | ((unsigned)f2bf(normed[m][e0 + 2 * j + 1]) << 16);
      *(u4v*)(normed_out + (long)m * normed_stride + e0) = packed;
    }
  }
  __syncthreads();

  // GEMV over the normed rows
#pragma unroll
  for (int r = 0; r < ROWS_PER_WAVE; ++r) {
    float acc[M];
#pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
#pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
      const int k = c * 512 + lane * 8;
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float wf = __uint_as_float(j & 1 ? w[r][c][j >> 1] & 0xffff0000u : w[r][c][j >> 1] << 16);
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = __builtin_fmaf(wf, normed[m][k + j], acc[m]);
      }
    }
    const int col = col0 + r;
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float s = wave_sum(acc[m]);
      if (lane == 0 && col < N) out[(long)m * out_stride + col] = f2bf(s + (bias ? bf2f(bias[col]) : 0.f));
    }
  }
}

}  // namespace zaya_norm_gemv
