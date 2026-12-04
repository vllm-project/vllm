// Fused HyperConnection combine+mix for qwen4_exp decode on gfx1100 (HC=4,
// (H, lora R) = (2560, 320) or (2048, 256)).
//
// Reference (vllm/models/qwen4_exp/amd/hyperconnection.py, combine_and_mix with
// use_combine):
//   h'  = fp16(h + block_out * 2*sigmoid(inj/HC))           per stream
//   xn  = fp16(rms(h') per stream * (1 + w))                  Gemma RMSNorm
//   dl  = fp16(xn @ Wd^T)                Wd: [R + HC (+pad), HC*H]
//   s   = fp16(silu(dl[:R] / HC)),  inj' = dl[R:R+HC]
//   g   = fp16(s @ Wu^T)                 Wu: [HC*H, R]
//   out = fp16(sum_b sigmoid(g_b) * xn_b / HC)
//
// The unfused path is five kernels per call and ~30 us at M=1 on a 7900 XTX
// (13 MB of weights, replicated on every TP rank, 96 calls per decode step).
// Here:
//   down: block i owns Wd rows [4i, 4i+4) over the whole K. Wave w covers half
//         a stream, so the stream RMS is two waves exchanging sums through
//         LDS, and the cross-wave sum of the dot products is a fixed-order LDS
//         reduction (deterministic, no split-K partials).
//   up:   each wave produces DPW outputs d from the HC rows b*H+d of Wu (8
//         lanes per row) and applies the gate mix in registers.
// Valid for 1 <= M <= 8 tokens; prefill keeps the unfused path.
#include <torch/all.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

namespace {

constexpr int HC = 4;
constexpr int RPB = 4;   // Wd rows per block
constexpr int T1 = 256;  // 8 waves: wave w covers half a stream of K
constexpr int MMAX = 8;

// Per-shape constants; the values in the comments are for H=2560, R=320.
template <int H_, int R_>
struct Shape {
  static constexpr int H = H_;
  static constexpr int R = R_;
  static constexpr int D = HC * H;  // 10240
  // Rows of Wd actually used (the rest is alignment padding).
  static constexpr int RO = R + HC;
  static constexpr int NB = (RO + RPB - 1) / RPB;  // 81 blocks
  static constexpr int KW = D / (T1 / 32);         // 1280 = half a stream
  static constexpr int CPL = KW / (32 * 8);  // 5 chunks of 8 halves per lane
  static constexpr int CPR = R / 64;  // up kernel: 5 chunks of 8 per lane
  static_assert(KW % (32 * 8) == 0 && R % 64 == 0);
};

using half8 = __attribute__((__vector_size__(8 * sizeof(_Float16)))) _Float16;
using half2v = __attribute__((__vector_size__(2 * sizeof(_Float16)))) _Float16;

__device__ __forceinline__ float sigm(float x) {
  return 1.f / (1.f + __expf(-x));
}

// Lane xor within a row of 16 via DPP row_xmask (gfx10+), and across the two
// rows via v_permlanex16: ~1-2 cycles each instead of an LDS round trip for
// ds_bpermute.
template <int X>
__device__ __forceinline__ float xor_lane(float v) {
  if constexpr (X == 16) {
    const int i = __float_as_int(v);
    return __int_as_float(__builtin_amdgcn_permlanex16(
        i, i, 0x76543210, 0xfedcba98, false, false));
  } else {
    return __int_as_float(__builtin_amdgcn_update_dpp(
        0, __float_as_int(v), 0x160 + X, 0xf, 0xf, false));
  }
}

__device__ __forceinline__ float wave_sum(float v) {
  v += xor_lane<1>(v);
  v += xor_lane<2>(v);
  v += xor_lane<4>(v);
  v += xor_lane<8>(v);
  v += xor_lane<16>(v);
  return v;
}

__device__ __forceinline__ float dot8(const half8& a, const half8& b,
                                      float acc) {
#pragma unroll
  for (int e = 0; e < 8; e += 2) {
    half2v x = {a[e], a[e + 1]};
    half2v y = {b[e], b[e + 1]};
    acc = __builtin_amdgcn_fdot2(x, y, acc, false);
  }
  return acc;
}

// Down half: Wd rows [RPB*i, RPB*i + RPB) of block i over the whole K. The
// weights are requested first; the combine + RMSNorm overlaps with their
// arrival. Without xn_in, pass 1 only sums squares and pass 2 rebuilds h' token
// by token, which keeps register use flat in M. Each block writes h' and xn for
// the 8-column chunks g with g % NB == i.
template <class S, int M>
__global__ void __launch_bounds__(T1)
    hc_down_kernel(const _Float16* __restrict__ h,
                   const _Float16* __restrict__ bo,
                   const _Float16* __restrict__ inj,
                   const _Float16* __restrict__ nw, const int nw_shared,
                   const _Float16* __restrict__ wd, const int64_t ldw,
                   _Float16* __restrict__ out_h, _Float16* __restrict__ out_xn,
                   _Float16* __restrict__ s_out, _Float16* __restrict__ inj_out,
                   const float eps, const int Mr,
                   const _Float16* __restrict__ xn_in) {
  constexpr int H = S::H, D = S::D, R = S::R, RO = S::RO, NB = S::NB,
                KW = S::KW, CPL = S::CPL;
  __shared__ float lds[(T1 / 32) * M * (1 + RPB)];
  float (*sq)[M] = reinterpret_cast<float (*)[M]>(lds);
  float (*red)[RPB][M] =
      reinterpret_cast<float (*)[RPB][M]>(lds + (T1 / 32) * M);
  const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
  const int b = wv >> 1;  // stream of this wave
  const int r0 = blockIdx.x * RPB;

  half8 wr[RPB][CPL];
#pragma unroll
  for (int p = 0; p < RPB; ++p) {
    const int r = min(r0 + p, RO - 1);
#pragma unroll
    for (int u = 0; u < CPL; ++u)
      wr[p][u] = *reinterpret_cast<const half8*>(
          &wd[r * ldw + wv * KW + (lane + 32 * u) * 8]);
  }

  // Pass 1 (no xn_in): sum of squares of h' per token, nothing kept in
  // registers.
  float acc[RPB][M];
#pragma unroll
  for (int p = 0; p < RPB; ++p)
#pragma unroll
    for (int m = 0; m < M; ++m) acc[p][m] = 0.f;
  float cc[M];
  if (!xn_in) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float ss = 0.f;
      cc[m] = 0.f;
      if (m < Mr) {
        cc[m] = 2.f * sigm((float)inj[m * HC + b] / HC);
#pragma unroll
        for (int u = 0; u < CPL; ++u) {
          const int k = wv * KW + (lane + 32 * u) * 8;
          const half8 hh = *reinterpret_cast<const half8*>(&h[m * D + k]);
          const half8 bb =
              *reinterpret_cast<const half8*>(&bo[m * H + (k - b * H)]);
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            const float v =
                (float)(_Float16)((float)hh[e] + (float)bb[e] * cc[m]);
            ss += v * v;
          }
        }
      }
      ss = wave_sum(ss);
      if (lane == 0) sq[wv][m] = ss;
    }
    __syncthreads();
  }
  // Pass 2, one token at a time: rebuild h' (L2-hot), normalize, write the
  // owned chunks and accumulate the dot products straight away.
  half8 ww[CPL];
  if (!xn_in) {
#pragma unroll
    for (int u = 0; u < CPL; ++u) {
      const int k = wv * KW + (lane + 32 * u) * 8;
      ww[u] = *reinterpret_cast<const half8*>(&nw[nw_shared ? (k - b * H) : k]);
    }
  }
#pragma unroll
  for (int m = 0; m < M; ++m) {
    if (m >= Mr) break;
    const float rr =
        xn_in ? 0.f : rsqrtf((sq[2 * b][m] + sq[2 * b + 1][m]) / H + eps);
#pragma unroll
    for (int u = 0; u < CPL; ++u) {
      const int k = wv * KW + (lane + 32 * u) * 8;
      half8 xo;
      if (xn_in) {
        xo = *reinterpret_cast<const half8*>(&xn_in[m * D + k]);
      } else {
        const half8 hh = *reinterpret_cast<const half8*>(&h[m * D + k]);
        const half8 bb =
            *reinterpret_cast<const half8*>(&bo[m * H + (k - b * H)]);
        half8 hv;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          hv[e] = (_Float16)((float)hh[e] + (float)bb[e] * cc[m]);
          float y = (float)hv[e] * rr;
          y += y * (float)ww[u][e];
          xo[e] = (_Float16)y;
        }
        if ((k >> 3) % NB ==
            (int)blockIdx.x) {  // each 8-column chunk has one owner
          *reinterpret_cast<half8*>(&out_h[m * D + k]) = hv;
          *reinterpret_cast<half8*>(&out_xn[m * D + k]) = xo;
        }
      }
#pragma unroll
      for (int p = 0; p < RPB; ++p) acc[p][m] = dot8(wr[p][u], xo, acc[p][m]);
    }
  }
#pragma unroll
  for (int p = 0; p < RPB; ++p) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float a = wave_sum(acc[p][m]);
      if (lane == 0) red[wv][p][m] = a;
    }
  }
  __syncthreads();
  if (t < RPB * M) {
    const int p = t / M, m = t % M, r = r0 + p;
    if (m < Mr && r < RO) {
      float v = 0.f;
#pragma unroll
      for (int w = 0; w < T1 / 32; ++w) v += red[w][p][m];
      const _Float16 dl = (_Float16)v;
      if (r < R) {
        const float x = (float)dl / HC;
        s_out[m * R + r] = (_Float16)(x * sigm(x));
      } else {
        inj_out[m * HC + (r - R)] = dl;
      }
    }
  }
}

constexpr int T2 = 256;               // threads per block, kernel 2 (8 waves)
constexpr int DPW = 4;                // outputs d per wave
constexpr int DPB = DPW * (T2 / 32);  // 32 outputs per block -> 80 blocks

// Up half: gate = s @ Wu^T and the gate mix, DPB outputs per block.
template <class S, int M>
__global__ void __launch_bounds__(T2)
    hc_up_kernel(const _Float16* __restrict__ s,
                 const _Float16* __restrict__ wu,
                 const _Float16* __restrict__ xn, _Float16* __restrict__ out,
                 const int Mr) {
  constexpr int H = S::H, D = S::D, R = S::R, CPR = S::CPR;
  static_assert(H % DPB == 0);
  __shared__ __attribute__((aligned(16))) _Float16 ss[M][R];
  const int t = threadIdx.x, lane = t & 31, wv = t >> 5;
  const int bstream = lane >> 3,
            q = lane & 7;  // 8 lanes per Wu row, one row per stream
  const int d0 = blockIdx.x * DPB + wv * DPW;
  // Weights first (R/8 chunks of 8 halves per row: lane q takes chunks q,
  // q+8, ...), then the xn values of the gate mix, then s into LDS: the three
  // latencies overlap.
  half8 wr[DPW][CPR];
#pragma unroll
  for (int p = 0; p < DPW; ++p) {
    const _Float16* row = wu + (size_t)(bstream * H + d0 + p) * R;
#pragma unroll
    for (int u = 0; u < CPR; ++u)
      wr[p][u] = *reinterpret_cast<const half8*>(&row[(q + 8 * u) * 8]);
  }
  float xnv[DPW][M];
#pragma unroll
  for (int p = 0; p < DPW; ++p)
#pragma unroll
    for (int m = 0; m < M; ++m)
      xnv[p][m] =
          (q == 0 && m < Mr) ? (float)xn[m * D + bstream * H + d0 + p] : 0.f;
  for (int i = t; i < M * R; i += T2)
    ss[i / R][i % R] = i < Mr * R ? s[i] : (_Float16)0.f;
  __syncthreads();
#pragma unroll
  for (int m = 0; m < M; ++m) {
    if (m >= Mr) break;
    half8 sv[CPR];
#pragma unroll
    for (int u = 0; u < CPR; ++u)
      sv[u] = *reinterpret_cast<const half8*>(&ss[m][(q + 8 * u) * 8]);
#pragma unroll
    for (int p = 0; p < DPW; ++p) {
      float a = 0.f;
#pragma unroll
      for (int u = 0; u < CPR; ++u) a = dot8(wr[p][u], sv[u], a);
      a += xor_lane<4>(a);
      a += xor_lane<2>(a);
      a += xor_lane<1>(a);
      const float g = (float)(_Float16)a;
      float mix = (q == 0) ? sigm(g) * xnv[p][m] : 0.f;
      mix += xor_lane<8>(mix);
      mix += xor_lane<16>(mix);
      if (lane == 0) out[m * H + d0 + p] = (_Float16)(mix / HC);
    }
  }
}

template <class S, int M>
void launch(const at::Tensor& h, const at::Tensor& bo, const at::Tensor& inj,
            const at::Tensor& nw, const at::Tensor& wd, const at::Tensor& wu,
            at::Tensor& out_h, at::Tensor& xn, at::Tensor& s,
            at::Tensor& inj_out, at::Tensor& out, float eps, hipStream_t st,
            const _Float16* xn_in = nullptr) {
  auto P = [](const at::Tensor& x) {
    return reinterpret_cast<const _Float16*>(x.data_ptr());
  };
  auto W = [](at::Tensor& x) {
    return reinterpret_cast<_Float16*>(x.data_ptr());
  };
  hc_down_kernel<S, M><<<S::NB, T1, 0, st>>>(
      P(h), P(bo), P(inj), P(nw), nw.numel() == S::H, P(wd), wd.stride(0),
      W(out_h), W(xn), W(s), W(inj_out), eps, (int)h.size(0), xn_in);
  hc_up_kernel<S, M><<<S::H / DPB, T2, 0, st>>>(
      P(s), P(wu), xn_in ? xn_in : P(xn), W(out), (int)h.size(0));
}

template <class S, typename... Args>
void dispatch_m(int M, Args&&... args) {
  if (M == 1)
    launch<S, 1>(args...);
  else if (M == 2)
    launch<S, 2>(args...);
  else if (M <= 4)
    launch<S, 4>(args...);
  else
    launch<S, 8>(args...);
}

using Shape2560 = Shape<2560, 320>;
using Shape2048 = Shape<2048, 256>;

// Calls f(S{}) with the Shape matching (H, R); fails on any other shape.
template <typename F>
void with_shape(int H, int R, F&& f) {
  if (H == Shape2560::H && R == Shape2560::R)
    f(Shape2560{});
  else if (H == Shape2048::H && R == Shape2048::R)
    f(Shape2048{});
  else
    TORCH_CHECK(false, "qwen4_hc: unsupported (hidden, lora rank) (", H, ", ",
                R, ")");
}

template <class S>
void check_weights(const torch::Tensor& wd, const torch::Tensor& wu) {
  TORCH_CHECK(wd.dim() == 2 && wd.size(1) == S::D && wd.size(0) >= S::RO,
              "qwen4_hc: bad down weight");
  TORCH_CHECK(wu.dim() == 2 && wu.size(0) == S::D && wu.size(1) == S::R,
              "qwen4_hc: bad up weight");
  TORCH_CHECK(wd.stride(1) == 1 && wd.stride(0) % 8 == 0 &&
                  wd.scalar_type() == at::kHalf,
              "qwen4_hc: down weight fp16, unit column stride, rows 16-byte "
              "aligned");
  TORCH_CHECK(wu.is_contiguous() && wu.scalar_type() == at::kHalf,
              "qwen4_hc: up weight fp16 contiguous");
}

// ---------------------------------------------------------------------------
// up + gate mix for 1 <= M <= 32 tokens (decode with several sequences and
// speculative tokens), from the down projection dl and the normalized xn:
//   s   = fp16(silu(dl[:R] / HC)),  g = fp16(s @ Wu^T),
//   out = fp16(sum_b sigmoid(g_b) * xn_b / HC)
// One kernel instead of SiLU, a skinny GEMM and the gate mix. Block j owns
// output channels [16j, 16j + 16): waves b and b + HC multiply the 16 rows
// b*H + d of Wu by up to 32 tokens with v_wmma_f32_16x16x16_f16, each over
// half of K (its weights loaded up front), s sits in LDS, and the gate mix
// sums the two halves of the four streams' tiles through LDS.

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || !defined(__HIP_DEVICE_COMPILE__)
  #define QWEN4_HC_WMMA 1
#endif

constexpr int UM_CH = 16;          // output channels per block
constexpr int UM_T = 2 * HC * 32;  // two waves per stream, one per K half
constexpr int UM_MMAX = 32;

typedef _Float16 um_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 um_h8 __attribute__((ext_vector_type(8)));
typedef float um_f8 __attribute__((ext_vector_type(8)));

template <class S, int NT>
__global__ void __launch_bounds__(UM_T)
    hc_up_mix_kernel(const _Float16* __restrict__ dl, const int ld_dl,
                     const _Float16* __restrict__ wu,
                     const _Float16* __restrict__ xn,
                     _Float16* __restrict__ out, _Float16* __restrict__ inj_out,
                     const int M) {
#ifdef QWEN4_HC_WMMA
  constexpr int H = S::H, D = S::D, R = S::R;
  constexpr int UM_KC = R / 16 / 2;  // 10 K chunks of 16 per wave
  constexpr int UM_SLD = R + 8;      // padded LDS row of s
  static_assert(UM_KC % 2 == 0);
  __shared__ _Float16 s_lds[NT * 16][UM_SLD];
  __shared__ float g_lds[2][HC][UM_CH][NT * 16 + 1];
  const int tid = threadIdx.x, lane = tid & 31;
  const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
  const int b = wave % HC, kh = wave / HC;
  const int c0 = blockIdx.x * UM_CH;
  const int r = lane & 15;

  // Lanes l and l + 16 hold the same row of the A operand: lanes 0-15 load
  // even chunks, 16-31 odd ones, and v_permlanex16 swaps them.
  const _Float16* wrow = wu + (int64_t)(b * H + c0 + r) * R + kh * UM_KC * 16;
  const bool hi = lane >= 16;
  um_h16 a[UM_KC];
  #pragma unroll
  for (int c = 0; c < UM_KC; c += 2) {
    const _Float16* p = wrow + (c + (hi ? 1 : 0)) * 16;
    const um_h8 lo8 = *reinterpret_cast<const um_h8*>(p);
    const um_h8 hi8 = *reinterpret_cast<const um_h8*>(p + 8);
    a[c] = __builtin_shufflevector(lo8, hi8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                   11, 12, 13, 14, 15);
  }

  // The injection logits dl[:, R:R+HC], contiguous for the next combine.
  if (blockIdx.x == 0 && tid < M * HC)
    inj_out[tid] = dl[(int64_t)(tid / HC) * ld_dl + R + tid % HC];

  // s = silu(dl / HC) for the M tokens (zeros for the padding rows), 8
  // halves per load.
  constexpr int VPR = R / 8;
  #pragma unroll
  for (int i = tid; i < NT * 16 * VPR; i += UM_T) {
    const int m = i / VPR, k = (i - m * VPR) * 8;
    um_h8 v = {};
    if (m < M) {
      const um_h8 x8 =
          *reinterpret_cast<const um_h8*>(dl + (int64_t)m * ld_dl + k);
  #pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float x = (float)x8[j] / HC;
        v[j] = (_Float16)(x * sigm(x));
      }
    }
    *reinterpret_cast<um_h8*>(&s_lds[m][k]) = v;
  }

  typedef int um_i8 __attribute__((ext_vector_type(8)));
  #pragma unroll
  for (int c = 0; c < UM_KC; c += 2) {
    const um_i8 mine = __builtin_bit_cast(um_i8, a[c]);
    um_i8 other;
  #pragma unroll
    for (int i = 0; i < 8; ++i)
      other[i] = __builtin_amdgcn_permlanex16(mine[i], mine[i], 0x76543210,
                                              0xfedcba98, false, false);
    const um_h16 o = __builtin_bit_cast(um_h16, other);
    a[c + 1] = hi ? a[c] : o;
    a[c] = hi ? o : a[c];
  }
  __syncthreads();

  um_f8 acc[NT];
  #pragma unroll
  for (int t = 0; t < NT; ++t) acc[t] = (um_f8){};
  #pragma unroll
  for (int c = 0; c < UM_KC; ++c) {
  #pragma unroll
    for (int t = 0; t < NT; ++t) {
      const _Float16* p = &s_lds[t * 16 + r][(kh * UM_KC + c) * 16];
      const um_h8 lo8 = *reinterpret_cast<const um_h8*>(p);
      const um_h8 hi8 = *reinterpret_cast<const um_h8*>(p + 8);
      const um_h16 bt = __builtin_shufflevector(
          lo8, hi8, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[c], bt, acc[t]);
    }
  }

  // acc[t][i] of lane l: channel c0 + 2i + (l >> 4), token 16t + (l & 15).
  #pragma unroll
  for (int t = 0; t < NT; ++t)
  #pragma unroll
    for (int i = 0; i < 8; ++i)
      g_lds[kh][b][2 * i + (lane >> 4)][t * 16 + r] = acc[t][i];
  __syncthreads();

  const int ch = tid & (UM_CH - 1);
  for (int m = tid / UM_CH; m < M; m += UM_T / UM_CH) {
    const _Float16* xr = xn + (int64_t)m * D + c0 + ch;
    float v = 0.f;
  #pragma unroll
    for (int bb = 0; bb < HC; ++bb)
      v += sigm((float)(_Float16)(g_lds[0][bb][ch][m] + g_lds[1][bb][ch][m])) *
           (float)xr[bb * H];
    out[(int64_t)m * H + c0 + ch] = (_Float16)(v / HC);
  }
#endif
}

template <class S>
std::vector<torch::Tensor> up_mix(const torch::Tensor& dl,
                                  const torch::Tensor& xn,
                                  const torch::Tensor& wu, const int M) {
  constexpr int H = S::H, D = S::D, R = S::R;
  TORCH_CHECK(
      dl.dim() == 2 && dl.size(0) == M && dl.size(1) >= R + HC &&
          dl.stride(1) == 1 && dl.scalar_type() == at::kHalf,
      "qwen4_hc_up_mix: dl [M, >= R + HC] fp16 with unit column stride");
  TORCH_CHECK(
      xn.size(1) == D && xn.is_contiguous() && xn.scalar_type() == at::kHalf,
      "qwen4_hc_up_mix: xn [M, HC*H] fp16 contiguous");
  TORCH_CHECK(wu.dim() == 2 && wu.size(0) == D && wu.size(1) == R &&
                  wu.is_contiguous() && wu.scalar_type() == at::kHalf,
              "qwen4_hc_up_mix: bad up weight");
  auto out = torch::empty({M, H}, xn.options());
  auto inj = torch::empty({M, HC}, xn.options());
  auto* ip = reinterpret_cast<_Float16*>(inj.data_ptr());
  auto st = at::cuda::getCurrentCUDAStream().stream();
  const auto* dp = reinterpret_cast<const _Float16*>(dl.data_ptr());
  const auto* wp = reinterpret_cast<const _Float16*>(wu.data_ptr());
  const auto* xp = reinterpret_cast<const _Float16*>(xn.data_ptr());
  auto* op = reinterpret_cast<_Float16*>(out.data_ptr());
  const int ld = dl.stride(0);
  TORCH_CHECK(ld % 8 == 0 && dl.data_ptr<at::Half>() != nullptr &&
                  reinterpret_cast<uintptr_t>(dl.data_ptr()) % 16 == 0,
              "qwen4_hc_up_mix: dl rows must be 16-byte aligned");
  if (M <= 16)
    hc_up_mix_kernel<S, 1>
        <<<H / UM_CH, UM_T, 0, st>>>(dp, ld, wp, xp, op, ip, M);
  else
    hc_up_mix_kernel<S, 2>
        <<<H / UM_CH, UM_T, 0, st>>>(dp, ld, wp, xp, op, ip, M);
  return {out, inj};
}


}  // namespace

// HyperConnection combine_and_mix (use_combine) for 1 <= M <= 8 decode tokens.
// Returns (residual h', block input, injection logits).
std::vector<torch::Tensor> qwen4_hc_combine_mix(
    const torch::Tensor& h, const torch::Tensor& block_out,
    const torch::Tensor& inj, const torch::Tensor& norm_w,
    const torch::Tensor& wd, const torch::Tensor& wu, double eps) {
  const int M = h.size(0);
  TORCH_CHECK(M >= 1 && M <= MMAX, "qwen4_hc_combine_mix: 1 <= M <= 8");
  for (auto* x : {&h, &block_out, &inj, &norm_w})
    TORCH_CHECK(x->is_contiguous() && x->scalar_type() == at::kHalf,
                "qwen4_hc: fp16 contiguous");
  const at::cuda::OptionalCUDAGuard guard(device_of(h));
  std::vector<torch::Tensor> res;
  with_shape(block_out.size(1), wu.size(1), [&](auto shape) {
    using S = decltype(shape);
    TORCH_CHECK(h.size(1) == S::D && inj.size(1) == HC);
    TORCH_CHECK(norm_w.numel() == S::H || norm_w.numel() == S::D);
    check_weights<S>(wd, wu);
    auto out_h = torch::empty_like(h);
    auto xn = torch::empty_like(h);
    auto s = torch::empty({M, S::R}, h.options());
    auto inj_out = torch::empty({M, HC}, h.options());
    auto out = torch::empty({M, S::H}, h.options());
    dispatch_m<S>(M, h, block_out, inj, norm_w, wd, wu, out_h, xn, s, inj_out,
                  out, (float)eps, at::cuda::getCurrentCUDAStream(), nullptr);
    res = {out_h, out, inj_out};
  });
  return res;
}

// The same mix from a precomputed normalized input xn (the combine + RMSNorm
// already ran). Returns (block input, injection logits).
std::vector<torch::Tensor> qwen4_hc_mix_xn(const torch::Tensor& xn,
                                           const torch::Tensor& wd,
                                           const torch::Tensor& wu) {
  const int M = xn.size(0);
  TORCH_CHECK(M >= 1 && M <= MMAX, "qwen4_hc_mix_xn: 1 <= M <= 8");
  TORCH_CHECK(xn.is_contiguous() && xn.scalar_type() == at::kHalf);
  const at::cuda::OptionalCUDAGuard guard(device_of(xn));
  std::vector<torch::Tensor> res;
  with_shape(xn.size(1) / HC, wu.size(1), [&](auto shape) {
    using S = decltype(shape);
    TORCH_CHECK(xn.size(1) == S::D);
    check_weights<S>(wd, wu);
    auto s = torch::empty({M, S::R}, xn.options());
    auto inj_out = torch::empty({M, HC}, xn.options());
    auto out = torch::empty({M, S::H}, xn.options());
    const auto* x = reinterpret_cast<const _Float16*>(xn.data_ptr());
    // h/block_out/inj/norm_w/out_h/xn are not touched on this path.
    torch::Tensor unused = xn;
    dispatch_m<S>(M, xn, xn, xn, xn, wd, wu, unused, unused, s, inj_out, out,
                  0.f, at::cuda::getCurrentCUDAStream(), x);
    res = {out, inj_out};
  });
  return res;
}

// up + gate mix from the down projection dl [M, >= R + HC] (row stride
// allowed) and xn [M, HC*H], for 1 <= M <= 32. Returns (block input [M, H],
// injection logits dl[:, R:R+HC] made contiguous).
std::vector<torch::Tensor> qwen4_hc_up_mix(const torch::Tensor& dl,
                                           const torch::Tensor& xn,
                                           const torch::Tensor& wu) {
  const int M = xn.size(0);
  TORCH_CHECK(M >= 1 && M <= UM_MMAX, "qwen4_hc_up_mix: 1 <= M <= 32");
  const at::cuda::OptionalCUDAGuard guard(device_of(xn));
  std::vector<torch::Tensor> res;
  with_shape(xn.size(1) / HC, wu.size(1), [&](auto shape) {
    using S = decltype(shape);
    res = up_mix<S>(dl, xn, wu, M);
  });
  return res;
}

