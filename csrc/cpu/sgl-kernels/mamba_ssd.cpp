// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

// Chunked Mamba2 SSD prefill on AMX, structured like fla.cpp: bf16 GEMMs with
// fp32 accumulation through at::native::cpublas::brgemm and an fp32 running
// state.
//
// For chunk c, head h (group g) and token i of the chunk:
//   dt_i = softplus(dt_raw_i + dt_bias_h), clamped to [dt_min, dt_max]
//   s_i  = sum_{k <= i} A_h * dt_k
//   y_i  = sum_{j <= i} (C_i . B_j) exp(s_i - s_j) dt_j x_j
//          + exp(s_i) C_i . S_prev + D_h x_i
//   S    = exp(s_last) S_prev + sum_j exp(s_last - s_j) dt_j x_j (x) B_j
//
// Three passes, so that parallelism scales with chunks rather than sequences:
//   1. per (chunk, group): dt, s, and the chunk-local state term of each head
//   2. per (sequence, head): sequential state passing over the chunks
//   3. per (chunk, group): C . B^T once, then the outputs of each head

// clang-format off

#include "common.h"
#include "gemm.h"
#include "vec.h"
#include "vec_pack.h"

namespace {

using fVec = at::vec::Vectorized<float>;
using bVec = at::vec::Vectorized<at::BFloat16>;

inline float softplus(float x) {
  return x > 20.f ? x : std::log1p(std::exp(x));
}

struct SSDDims {
  int64_t H, G, P, N, Q, Qpad;
  int64_t x_sT, x_sH, b_sT, b_sG, c_sT, c_sG, dt_sT, dt_sH, o_sT, o_sH;
};

struct ChunkInfo {
  int64_t start;
  int64_t len;
};

template <typename T>
inline T* thread_scratch(const at::Tensor& scratch) {
  return reinterpret_cast<T*>(scratch.data_ptr<uint8_t>() + at::get_thread_num() * scratch.size(1));
}

inline int64_t pad_k(int64_t k) {
  return div_up(k, int64_t(TILE_K)) * TILE_K;
}

// dst[p, j] = x[j, p] * w[j] for j < L, 0 for L <= j < Lpad; dst is [P, Lpad].
inline void scale_transpose(
    at::BFloat16* __restrict__ dst,
    const at::BFloat16* __restrict__ x,
    const float* __restrict__ w,
    int64_t L,
    int64_t Lpad,
    int64_t P,
    int64_t ld_x) {
  __m256i v[16];
  for (int64_t j0 = 0; j0 < Lpad; j0 += 16) {
    for (int64_t p0 = 0; p0 < P; p0 += 16) {
      for (int64_t r = 0; r < 16; ++r) {
        const int64_t j = j0 + r;
        if (j < L) {
          const __m512 f = CVT_BF16_TO_FP32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j * ld_x + p0)));
          v[r] = (__m256i)_mm512_cvtneps_pbh(_mm512_mul_ps(f, _mm512_set1_ps(w[j])));
        } else {
          v[r] = _mm256_setzero_si256();
        }
      }
      transpose_16x16_16bit(v);
      for (int64_t r = 0; r < 16; ++r) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + (p0 + r) * Lpad + j0), v[r]);
      }
    }
  }
}

// Pass 1: dt, cumsum and the chunk-local state of each head of group g:
//   S_local[p, n] = sum_j exp(s_last - s_j) dt_j x_j[p] B_j[n]
// as brgemm(M = P, N = N, K = L) with A = (scaled x)^T and B = B_chunk.
void ssd_chunk_state_pass(
    const SSDDims& d,
    const std::vector<ChunkInfo>& chunks,
    const at::BFloat16* __restrict__ x,
    const at::BFloat16* __restrict__ B,
    const at::BFloat16* __restrict__ dt,
    const float* __restrict__ A,
    const float* __restrict__ dt_bias,
    bool dt_softplus,
    float dt_min,
    float dt_max,
    float* __restrict__ dts,
    float* __restrict__ cums,
    float* __restrict__ states_local,
    const at::Tensor& scratch) {
  const int64_t NC = chunks.size();
  const int64_t H = d.H, P = d.P, N = d.N, Qpad = d.Qpad;
  const int64_t heads_per_group = H / d.G;

  at::parallel_for(0, NC * d.G, 0, [&](int64_t begin, int64_t end) {
    at::BFloat16* __restrict__ b_packed = thread_scratch<at::BFloat16>(scratch);
    at::BFloat16* __restrict__ xw_t = b_packed + Qpad * N;
    float* __restrict__ w = reinterpret_cast<float*>(xw_t + P * Qpad);

    for (int64_t i = begin; i < end; ++i) {
      const int64_t c = i / d.G;
      const int64_t g = i % d.G;
      const ChunkInfo& chunk = chunks[c];
      const int64_t L = chunk.len;
      const int64_t Lpad = pad_k(L);
      const int64_t L2 = div_up(L, int64_t(2)) * 2;

      // B_chunk [L, N] -> [Lpad/2, N, 2], zero rows past L
      pack_vnni2<at::BFloat16>(b_packed, B + chunk.start * d.b_sT + g * d.b_sG, L, N, d.b_sT, N);
      std::memset(b_packed + L2 * N, 0, (Lpad - L2) * N * sizeof(at::BFloat16));

      for (int64_t h = g * heads_per_group; h < (g + 1) * heads_per_group; ++h) {
        float* __restrict__ dt_c = dts + (c * H + h) * Qpad;
        float* __restrict__ cum_c = cums + (c * H + h) * Qpad;
        float cum = 0.f;
        for (int64_t j = 0; j < L; ++j) {
          float v = static_cast<float>(dt[(chunk.start + j) * d.dt_sT + h * d.dt_sH]);
          if (dt_bias != nullptr) v += dt_bias[h];
          if (dt_softplus) v = softplus(v);
          v = std::min(std::max(v, dt_min), dt_max);
          cum += A[h] * v;
          dt_c[j] = v;
          cum_c[j] = cum;
        }

        // xw_t[p, j] = x_j[p] * exp(s_last - s_j) * dt_j, zero for j >= L
        const float cum_last = cum_c[L - 1];
        for (int64_t j = 0; j < L; ++j) {
          w[j] = std::exp(cum_last - cum_c[j]) * dt_c[j];
        }
        scale_transpose(xw_t, x + chunk.start * d.x_sT + h * d.x_sH, w, L, Lpad, P, d.x_sT);

        at::native::cpublas::brgemm(
            /*     M */ P,
            /*     N */ N,
            /*     K */ Lpad,
            /*   lda */ Lpad,
            /*   ldb */ N,
            /*   ldc */ N,
            /* add_C */ false,
            /*     A */ xw_t,
            /*     B */ b_packed,
            /*     C */ states_local + (c * H + h) * P * N);
      }
    }
    at::native::cpublas::brgemm_release();
  });
}

template <typename state_t>
inline void load_state(float* __restrict__ dst, const state_t* __restrict__ src, int64_t size) {
  if (src == nullptr) {
    std::memset(dst, 0, size * sizeof(float));
    return;
  }
  for (int64_t k = 0; k < size; ++k) {
    dst[k] = static_cast<float>(src[k]);
  }
}

template <typename state_t>
inline void store_state(state_t* __restrict__ dst, const float* __restrict__ src, int64_t size) {
  if constexpr (std::is_same_v<state_t, float>) {
    std::memcpy(dst, src, size * sizeof(float));
  } else {
    // size is a multiple of 32 * 32
    for (int64_t k = 0; k < size; k += 2 * fVec::size()) {
      convert_from_float_ext<state_t>(fVec::loadu(src + k), fVec::loadu(src + k + fVec::size())).store(dst + k);
    }
  }
}

// Pass 2: per (sequence, head), walk the chunks in order. Before each chunk,
// keep S_prev (packed for pass 3); then S = exp(s_last) S + S_local.
template <typename state_t>
void ssd_state_passing_pass(
    const SSDDims& d,
    const std::vector<ChunkInfo>& chunks,
    const std::vector<int64_t>& seq_first_chunk,
    const state_t* __restrict__ initial_states,
    const float* __restrict__ cums,
    const float* __restrict__ states_local,
    at::BFloat16* __restrict__ states_prev_packed,
    state_t* __restrict__ chunk_states,
    state_t* __restrict__ final_states,
    const int32_t* __restrict__ final_state_indices,
    int64_t final_state_stride,
    const at::Tensor& scratch) {
  const int64_t batch = seq_first_chunk.size() - 1;
  const int64_t H = d.H, P = d.P, N = d.N, Qpad = d.Qpad;
  const int64_t PN = P * N;
  // Rows of the state evolve independently; split them for parallelism.
  constexpr int64_t ROWS = 16;
  const int64_t RB = P / ROWS;
  const int64_t RN = ROWS * N;

  at::parallel_for(0, batch * H * RB, 0, [&](int64_t begin, int64_t end) {
    float* __restrict__ state = thread_scratch<float>(scratch);
    at::BFloat16* __restrict__ state_bf16 = reinterpret_cast<at::BFloat16*>(state + RN);

    for (int64_t i = begin; i < end; ++i) {
      const int64_t b = i / (H * RB);
      const int64_t h = (i / RB) % H;
      const int64_t row = (i % RB) * ROWS;
      const int64_t offset = h * PN + row * N;
      load_state<state_t>(state, initial_states == nullptr ? nullptr : initial_states + b * H * PN + offset, RN);

      for (int64_t c = seq_first_chunk[b]; c < seq_first_chunk[b + 1]; ++c) {
        // S_prev [P, N] -> [N/2, P, 2], the B operand of C . S_prev^T
        store_state<at::BFloat16>(state_bf16, state, RN);
        pack_vnni<at::BFloat16>(states_prev_packed + (c * H + h) * PN + row * 2, state_bf16, ROWS, N, N, P);

        const fVec decay(std::exp(cums[(c * H + h) * Qpad + chunks[c].len - 1]));
        const float* __restrict__ local = states_local + c * H * PN + offset;
        for (int64_t k = 0; k < RN; k += fVec::size()) {
          (fVec::loadu(state + k) * decay + fVec::loadu(local + k)).store(state + k);
        }
        if (chunk_states != nullptr) {
          store_state<state_t>(chunk_states + c * H * PN + offset, state, RN);
        }
      }
      store_state<state_t>(final_states + final_state_indices[b] * final_state_stride + offset, state, RN);
    }
  });
}

// Pass 3: CB = C_chunk . B_chunk^T once per group, then per head
//   Y   = (CB * exp(s_i - s_j) * dt_j, causal) . X     brgemm(L, P, L)
//   Y2  = C_chunk . S_prev^T                           brgemm(L, P, N)
//   out = Y + exp(s_i) Y2 + D x
void ssd_chunk_scan_pass(
    const SSDDims& d,
    const std::vector<ChunkInfo>& chunks,
    const at::BFloat16* __restrict__ x,
    const at::BFloat16* __restrict__ B,
    const at::BFloat16* __restrict__ C,
    const float* __restrict__ D,
    const float* __restrict__ dts,
    const float* __restrict__ cums,
    const at::BFloat16* __restrict__ states_prev_packed,
    at::BFloat16* __restrict__ out,
    const at::Tensor& scratch) {
  const int64_t NC = chunks.size();
  const int64_t H = d.H, P = d.P, N = d.N, Q = d.Q, Qpad = d.Qpad;
  const int64_t heads_per_group = H / d.G;

  at::parallel_for(0, NC * d.G, 0, [&](int64_t begin, int64_t end) {
    float* __restrict__ cb = thread_scratch<float>(scratch);
    float* __restrict__ y = cb + Q * Qpad;
    float* __restrict__ y2 = y + Q * P;
    at::BFloat16* __restrict__ b_packed = reinterpret_cast<at::BFloat16*>(y2 + Q * P);
    at::BFloat16* __restrict__ m = b_packed + N * Qpad;
    at::BFloat16* __restrict__ x_packed = m + Q * Qpad;

    for (int64_t i = begin; i < end; ++i) {
      const int64_t c = i / d.G;
      const int64_t g = i % d.G;
      const ChunkInfo& chunk = chunks[c];
      const int64_t L = chunk.len;
      const int64_t Lpad = pad_k(L);
      const int64_t L2 = div_up(L, int64_t(2)) * 2;
      const at::BFloat16* __restrict__ c_chunk = C + chunk.start * d.c_sT + g * d.c_sG;

      // B_chunk [L, N] -> [N/2, L, 2]
      pack_vnni<at::BFloat16>(b_packed, B + chunk.start * d.b_sT + g * d.b_sG, L, N, d.b_sT, Qpad);
      at::native::cpublas::brgemm(
          /*     M */ L,
          /*     N */ L,
          /*     K */ N,
          /*   lda */ d.c_sT,
          /*   ldb */ Qpad,
          /*   ldc */ Qpad,
          /* add_C */ false,
          /*     A */ c_chunk,
          /*     B */ b_packed,
          /*     C */ cb);

      for (int64_t h = g * heads_per_group; h < (g + 1) * heads_per_group; ++h) {
        const float* __restrict__ dt_c = dts + (c * H + h) * Qpad;
        const float* __restrict__ cum_c = cums + (c * H + h) * Qpad;
        const at::BFloat16* __restrict__ x_c = x + chunk.start * d.x_sT + h * d.x_sH;

        // m[r, j] = CB[r, j] * exp(s_r - s_j) * dt_j for j <= r, else 0.
        // Lanes past r may overflow; they are overwritten with zeros.
        for (int64_t r = 0; r < L; ++r) {
          const fVec cum_r(cum_c[r]);
          const float* __restrict__ cb_r = cb + r * Qpad;
          at::BFloat16* __restrict__ m_r = m + r * Lpad;
          for (int64_t j = 0; j <= r; j += 2 * fVec::size()) {
            const fVec m0 = fVec::loadu(cb_r + j) * (cum_r - fVec::loadu(cum_c + j)).exp_u20() * fVec::loadu(dt_c + j);
            const fVec m1 = fVec::loadu(cb_r + j + fVec::size()) *
                (cum_r - fVec::loadu(cum_c + j + fVec::size())).exp_u20() * fVec::loadu(dt_c + j + fVec::size());
            convert_from_float_ext<at::BFloat16>(m0, m1).store(m_r + j);
          }
          std::memset(m_r + r + 1, 0, (Lpad - r - 1) * sizeof(at::BFloat16));
        }

        // X_chunk [L, P] -> [Lpad/2, P, 2], zero rows past L
        pack_vnni2<at::BFloat16>(x_packed, x_c, L, P, d.x_sT, P);
        std::memset(x_packed + L2 * P, 0, (Lpad - L2) * P * sizeof(at::BFloat16));

        at::native::cpublas::brgemm(
            /*     M */ L,
            /*     N */ P,
            /*     K */ Lpad,
            /*   lda */ Lpad,
            /*   ldb */ P,
            /*   ldc */ P,
            /* add_C */ false,
            /*     A */ m,
            /*     B */ x_packed,
            /*     C */ y);
        at::native::cpublas::brgemm(
            /*     M */ L,
            /*     N */ P,
            /*     K */ N,
            /*   lda */ d.c_sT,
            /*   ldb */ P,
            /*   ldc */ P,
            /* add_C */ false,
            /*     A */ c_chunk,
            /*     B */ states_prev_packed + (c * H + h) * P * N,
            /*     C */ y2);

        const fVec D_h(D == nullptr ? 0.f : D[h]);
        at::BFloat16* __restrict__ out_c = out + chunk.start * d.o_sT + h * d.o_sH;
        for (int64_t r = 0; r < L; ++r) {
          const fVec decay(std::exp(cum_c[r]));
          const float* __restrict__ y_r = y + r * P;
          const float* __restrict__ y2_r = y2 + r * P;
          for (int64_t p = 0; p < P; p += bVec::size()) {
            fVec x0, x1;
            std::tie(x0, x1) = at::vec::convert_to_float(bVec::loadu(x_c + r * d.x_sT + p));
            const fVec o0 = fVec::loadu(y_r + p) + decay * fVec::loadu(y2_r + p) + D_h * x0;
            const fVec o1 = fVec::loadu(y_r + p + fVec::size()) +
                decay * fVec::loadu(y2_r + p + fVec::size()) + D_h * x1;
            convert_from_float_ext<at::BFloat16>(o0, o1).store(out_c + r * d.o_sT + p);
          }
        }
      }
    }
    at::native::cpublas::brgemm_release();
  });
}

}  // anonymous namespace

// x: [T, H, P], dt: [T, H], B/C: [T, G, N], out: [T, H, P], all bf16; token
// and head strides may be arbitrary but the last dim must be contiguous.
// A: [H] float32. D, dt_bias: [H].
// initial_states (optional): [batch, H, P, N] contiguous.
// chunk_states (optional): [num_chunks, H, P, N], the state after each chunk.
// final_states: [slots, H, P, N] (slots may be padded), written at
// final_state_indices[b] for each sequence b.
void mamba_chunk_scan_fwd_ssd_cpu(
    at::Tensor& out,
    const at::Tensor& x,
    const at::Tensor& dt,
    const at::Tensor& A,
    const at::Tensor& B,
    const at::Tensor& C,
    const std::optional<at::Tensor>& D,
    const std::optional<at::Tensor>& dt_bias,
    const std::optional<at::Tensor>& initial_states,
    const at::Tensor& cu_seqlens,
    const at::Tensor& cu_chunk_seqlens,
    int64_t chunk_size,
    const std::optional<at::Tensor>& chunk_states,
    at::Tensor& final_states,
    const at::Tensor& final_state_indices,
    bool dt_softplus,
    double dt_min,
    double dt_max) {
  TORCH_CHECK(brgemm_supported(), "mamba_chunk_scan_fwd_ssd_cpu: requires AMX-BF16");
  CHECK_EQ(x.scalar_type(), at::kBFloat16);
  CHECK_EQ(B.scalar_type(), at::kBFloat16);
  CHECK_EQ(C.scalar_type(), at::kBFloat16);
  CHECK_EQ(dt.scalar_type(), at::kBFloat16);
  CHECK_EQ(out.scalar_type(), at::kBFloat16);
  CHECK_EQ(A.scalar_type(), at::kFloat);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(x);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(B);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(C);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(out);

  SSDDims d;
  d.H = x.size(1);
  d.P = x.size(2);
  d.G = B.size(1);
  d.N = B.size(2);
  d.Q = chunk_size;
  d.Qpad = pad_k(chunk_size);
  TORCH_CHECK(d.H % d.G == 0, "mamba_chunk_scan_fwd_ssd_cpu: heads must be a multiple of groups");
  TORCH_CHECK(d.P % 32 == 0 && d.N % 32 == 0,
              "mamba_chunk_scan_fwd_ssd_cpu: head_dim and dstate must be multiples of 32");
  CHECK_EQ(final_states.size(1), d.H);
  CHECK_EQ(final_states.size(2), d.P);
  CHECK_EQ(final_states.size(3), d.N);
  TORCH_CHECK(final_states.stride(3) == 1 && final_states.stride(2) == d.N && final_states.stride(1) == d.P * d.N,
              "mamba_chunk_scan_fwd_ssd_cpu: each final_states slot must be contiguous");
  d.x_sT = x.stride(0);
  d.x_sH = x.stride(1);
  d.b_sT = B.stride(0);
  d.b_sG = B.stride(1);
  d.c_sT = C.stride(0);
  d.c_sG = C.stride(1);
  d.dt_sT = dt.stride(0);
  d.dt_sH = dt.stride(1);
  d.o_sT = out.stride(0);
  d.o_sH = out.stride(1);

  // Chunks never straddle sequences; map them to sequences on the host.
  const at::Tensor cu_seq = cu_seqlens.to(at::kLong).contiguous();
  const at::Tensor cu_chunk = cu_chunk_seqlens.to(at::kLong).contiguous();
  const int64_t* cu_seq_ptr = cu_seq.data_ptr<int64_t>();
  const int64_t* cu_chunk_ptr = cu_chunk.data_ptr<int64_t>();
  const int64_t batch = cu_seq.numel() - 1;
  const int64_t NC = cu_chunk.numel() - 1;
  std::vector<ChunkInfo> chunks(NC);
  std::vector<int64_t> seq_first_chunk(batch + 1);
  int64_t c = 0;
  for (int64_t b = 0; b < batch; ++b) {
    seq_first_chunk[b] = c;
    while (c < NC && cu_chunk_ptr[c] < cu_seq_ptr[b + 1]) {
      const int64_t len = cu_chunk_ptr[c + 1] - cu_chunk_ptr[c];
      TORCH_CHECK(cu_chunk_ptr[c] >= cu_seq_ptr[b] && cu_chunk_ptr[c + 1] <= cu_seq_ptr[b + 1] && len > 0 &&
                      len <= chunk_size,
                  "mamba_chunk_scan_fwd_ssd_cpu: invalid chunk ", c);
      chunks[c] = {cu_chunk_ptr[c], len};
      ++c;
    }
  }
  seq_first_chunk[batch] = c;
  TORCH_CHECK(c == NC, "mamba_chunk_scan_fwd_ssd_cpu: chunks exceed the sequences");

  const at::Tensor A_f = A.contiguous();
  const at::Tensor D_f = D.has_value() ? D->to(at::kFloat).contiguous() : at::Tensor();
  const at::Tensor dt_bias_f = dt_bias.has_value() ? dt_bias->to(at::kFloat).contiguous() : at::Tensor();
  const at::Tensor indices = final_state_indices.to(at::kInt).contiguous();
  CHECK_EQ(indices.numel(), batch);
  for (int64_t b = 0; b < batch; ++b) {
    const int32_t slot = indices.data_ptr<int32_t>()[b];
    TORCH_CHECK(
        slot >= 0 && slot < final_states.size(0),
        "mamba_chunk_scan_fwd_ssd_cpu: final_state_indices[",
        b,
        "] = ",
        slot,
        " is out of range");
  }
  const auto float_opts = x.options().dtype(at::kFloat);

  const int64_t H = d.H, P = d.P, N = d.N, Q = d.Q, Qpad = d.Qpad;
  at::Tensor dts = at::empty({NC, H, Qpad}, float_opts);
  at::Tensor cums = at::empty({NC, H, Qpad}, float_opts);
  at::Tensor states_local = at::empty({NC, H, P, N}, float_opts);
  at::Tensor states_prev_packed = at::empty({NC, H, P, N}, x.options());

  const int64_t pass1_bytes = (Qpad * N + P * Qpad) * 2 + Qpad * 4;
  const int64_t pass2_bytes = P * N * (4 + 2);
  const int64_t pass3_bytes = (Q * Qpad + 2 * Q * P) * 4 + (N * Qpad + Q * Qpad + Qpad * P) * 2;
  const int64_t per_thread = div_up(std::max({pass1_bytes, pass2_bytes, pass3_bytes}), int64_t(64)) * 64;
  at::Tensor scratch = at::empty({at::get_num_threads(), per_thread}, x.options().dtype(at::kByte));

  using bf16 = at::BFloat16;
  ssd_chunk_state_pass(
      d, chunks, x.data_ptr<bf16>(), B.data_ptr<bf16>(), dt.data_ptr<bf16>(), A_f.data_ptr<float>(),
      dt_bias_f.defined() ? dt_bias_f.data_ptr<float>() : nullptr, dt_softplus, static_cast<float>(dt_min),
      static_cast<float>(dt_max), dts.data_ptr<float>(), cums.data_ptr<float>(), states_local.data_ptr<float>(),
      scratch);

  auto run_state_passing = [&](auto* state_type_tag) {
    using state_t = std::remove_pointer_t<decltype(state_type_tag)>;
    const state_t* init_ptr = nullptr;
    if (initial_states.has_value()) {
      CHECK_EQ(initial_states->scalar_type(), final_states.scalar_type());
      TORCH_CHECK(initial_states->is_contiguous(), "initial_states must be contiguous");
      init_ptr = initial_states->data_ptr<state_t>();
    }
    state_t* chunk_states_ptr = nullptr;
    if (chunk_states.has_value()) {
      CHECK_EQ(chunk_states->scalar_type(), final_states.scalar_type());
      TORCH_CHECK(chunk_states->is_contiguous(), "chunk_states must be contiguous");
      CHECK_EQ(chunk_states->size(0), NC);
      chunk_states_ptr = chunk_states->data_ptr<state_t>();
    }
    ssd_state_passing_pass<state_t>(
        d, chunks, seq_first_chunk, init_ptr, cums.data_ptr<float>(), states_local.data_ptr<float>(),
        states_prev_packed.data_ptr<bf16>(), chunk_states_ptr, final_states.data_ptr<state_t>(),
        indices.data_ptr<int32_t>(), final_states.stride(0), scratch);
  };
  if (final_states.scalar_type() == at::kFloat) {
    run_state_passing(static_cast<float*>(nullptr));
  } else if (final_states.scalar_type() == at::kBFloat16) {
    run_state_passing(static_cast<bf16*>(nullptr));
  } else {
    TORCH_CHECK(false, "mamba_chunk_scan_fwd_ssd_cpu: SSM state must be float32 or bfloat16");
  }

  ssd_chunk_scan_pass(
      d, chunks, x.data_ptr<bf16>(), B.data_ptr<bf16>(), C.data_ptr<bf16>(),
      D_f.defined() ? D_f.data_ptr<float>() : nullptr, dts.data_ptr<float>(), cums.data_ptr<float>(),
      states_prev_packed.data_ptr<bf16>(), out.data_ptr<bf16>(), scratch);
}
