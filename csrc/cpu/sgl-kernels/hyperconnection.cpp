// Fused Qwen4Exp HyperConnection (gated residual) combine + mix for CPU.
//
// One call replaces the HC glue around a decoder block: combine the pending
// block output into the multi-stream state, grouped GemmaRMSNorm, the merged
// low-rank down (+ injection) projection, SiLU, the up projection and the
// sigmoid-gated mean over the streams. Both projections read weights packed
// once by convert_weight_packed: single-row (decode) calls run VNNI BF16 GEMVs,
// larger batches AMX brgemm tiles. Narrow projections split K across threads.
// Intermediate roundings to BF16 match the PyTorch reference in
// vllm/models/qwen4_exp/cpu/hyperconnection.py.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>

#include "common.h"
#include "gemm.h"
#include "vec.h"

namespace {

// Rows handled by the VNNI GEMV; larger batches use AMX brgemm tiles.
constexpr int64_t kMaxGemvRows = 1;
// Target tasks per thread when K is split, for load balance.
constexpr int64_t kTasksPerThread = 4;

inline __m512 load_bf16x16(const at::BFloat16* p) {
  __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v), 16));
}

inline void store_bf16x16(at::BFloat16* p, __m512 v) {
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(p),
                      (__m256i)_mm512_cvtneps_pbh(v));
}

inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

using fVec = at::vec::Vectorized<float>;

inline fVec sigmoid(const fVec& x) {
  const fVec one(1.f);
  return one / (one + x.neg().exp());
}

inline fVec load_fvec(const at::BFloat16* p) { return fVec(load_bf16x16(p)); }

inline void store_fvec(at::BFloat16* p, const fVec& v) {
  store_bf16x16(p, __m512(v));
}

// Combine (optional) and grouped GemmaRMSNorm, one (row, stream) per task. The
// norm weight is either per stream ([streams * hidden_size]) or shared.
void combine_and_norm(const at::BFloat16* hidden,
                      const at::BFloat16* block_output,
                      const at::BFloat16* injection,
                      const at::BFloat16* norm_weight, bool per_stream_weight,
                      at::BFloat16* combined, at::BFloat16* normed,
                      int64_t rows, int64_t streams, int64_t hidden_size,
                      float eps) {
  const int64_t width = streams * hidden_size;
  at::parallel_for(0, rows * streams, 1, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t m = task / streams;
      const int64_t s = task % streams;
      const int64_t offset = m * width + s * hidden_size;
      const at::BFloat16* src = hidden + offset;
      if (block_output != nullptr) {
        const float scale =
            injection == nullptr
                ? 1.f
                : 2.f * sigmoid(static_cast<float>(injection[m * streams + s]) /
                                streams);
        const __m512 vscale = _mm512_set1_ps(scale);
        const at::BFloat16* block_row = block_output + m * hidden_size;
        for (int64_t c = 0; c < hidden_size; c += 16) {
          store_bf16x16(combined + offset + c,
                        _mm512_fmadd_ps(load_bf16x16(block_row + c), vscale,
                                        load_bf16x16(src + c)));
        }
        src = combined + offset;
      }
      __m512 sum_sq = _mm512_setzero_ps();
      for (int64_t c = 0; c < hidden_size; c += 16) {
        const __m512 v = load_bf16x16(src + c);
        sum_sq = _mm512_fmadd_ps(v, v, sum_sq);
      }
      const __m512 rrms = _mm512_set1_ps(
          1.f / std::sqrt(_mm512_reduce_add_ps(sum_sq) / hidden_size + eps));
      const at::BFloat16* weight =
          norm_weight + (per_stream_weight ? s * hidden_size : 0);
      for (int64_t c = 0; c < hidden_size; c += 16) {
        const __m512 y = _mm512_mul_ps(load_bf16x16(src + c), rrms);
        store_bf16x16(normed + offset + c,
                      _mm512_fmadd_ps(y, load_bf16x16(weight + c), y));
      }
    }
  });
}

// convert_weight_packed stores w[N, K] as 32-column blocks, each
// [K / 2][block_n][2] with block_n = min(32, N - block start).
inline const at::BFloat16* packed_block(const at::BFloat16* w, int64_t n,
                                        int64_t k, int64_t block,
                                        int64_t& block_n) {
  const int64_t start = block * block_size_n();
  block_n = std::min<int64_t>(block_size_n(), n - start);
  return w + start * k;
}

// Splits of K that give about kTasksPerThread tasks per thread.
inline int64_t num_k_splits(int64_t tasks, int64_t k, int64_t min_split_k) {
  return std::min(at::divup(at::get_num_threads() * kTasksPerThread, tasks),
                  std::max<int64_t>(1, k / min_split_k));
}

// Sum the FP32 partial results of each K split into out.
void reduce_splits(const float* partial, at::BFloat16* out, int64_t rows,
                   int64_t n, int64_t splits) {
  at::parallel_for(0, rows * n / 16, 64, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin * 16; i < end * 16; i += 16) {
      __m512 sum = _mm512_loadu_ps(partial + i);
      for (int64_t split = 1; split < splits; ++split) {
        sum =
            _mm512_add_ps(sum, _mm512_loadu_ps(partial + split * rows * n + i));
      }
      store_bf16x16(out + i, sum);
    }
  });
}

// out[0, :] = x[0, :] @ w.T: one dot-product instruction per 16 outputs.
void gemv(const at::BFloat16* x, const at::BFloat16* w, at::BFloat16* out,
          int64_t n, int64_t k) {
  const int64_t blocks = at::divup(n, block_size_n());
  const int64_t pairs = k / 2;
  const int64_t split_pairs =
      at::divup(pairs, num_k_splits(blocks, pairs, 256));
  const int64_t splits = at::divup(pairs, split_pairs);
  // FP32 partial sums of each K split (uninitialized; every split writes).
  const at::Tensor partial_buffer =
      at::empty({splits > 1 ? splits * n : 0}, at::kFloat);
  float* partial = partial_buffer.data_ptr<float>();
  at::parallel_for(0, blocks * splits, 0, [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t block = task / splits;
      const int64_t split = task % splits;
      int64_t block_n;
      const at::BFloat16* wb = packed_block(w, n, k, block, block_n);
      const bool full = block_n == block_size_n();
      __m512 acc0 = _mm512_setzero_ps();
      __m512 acc1 = _mm512_setzero_ps();
      const int64_t pair_end = std::min(pairs, (split + 1) * split_pairs);
      for (int64_t pair = split * split_pairs; pair < pair_end; ++pair) {
        int32_t xv;
        std::memcpy(&xv, x + 2 * pair, sizeof(xv));
        const __m512bh xb = (__m512bh)_mm512_set1_epi32(xv);
        const at::BFloat16* wp = wb + pair * block_n * 2;
        acc0 = _mm512_dpbf16_ps(acc0, xb, (__m512bh)_mm512_loadu_si512(wp));
        if (full) {
          acc1 =
              _mm512_dpbf16_ps(acc1, xb, (__m512bh)_mm512_loadu_si512(wp + 32));
        }
      }
      const int64_t col = block * block_size_n();
      for (int64_t half = 0; half < block_n / 16; ++half) {
        const __m512 acc = half == 0 ? acc0 : acc1;
        if (splits == 1) {
          store_bf16x16(out + col + half * 16, acc);
        } else {
          _mm512_storeu_ps(partial + split * n + col + half * 16, acc);
        }
      }
    }
  });
  if (splits > 1) {
    reduce_splits(partial, out, 1, n, splits);
  }
}

// out = x @ w.T with one AMX brgemm per (column block, K split, row block).
// Row blocks are innermost so a thread reuses each weight block from cache.
void gemm(const at::BFloat16* x, const at::BFloat16* w, at::BFloat16* out,
          int64_t rows, int64_t n, int64_t k) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t mb = at::divup(rows, BLOCK_M);
  const int64_t nb = at::divup(n, BLOCK_N);
  // convert_weight_packed guarantees K is a multiple of TILE_K. Recount the
  // splits after rounding their size up so that none is empty.
  const int64_t k_tiles = k / TILE_K;
  const int64_t split_tiles =
      at::divup(k_tiles, num_k_splits(mb * nb, k_tiles, 16));
  const int64_t splits = at::divup(k_tiles, split_tiles);
  const int64_t split_k = split_tiles * TILE_K;
  const at::Tensor partial_buffer =
      at::empty({splits > 1 ? splits * rows * n : 0}, at::kFloat);
  float* partial = partial_buffer.data_ptr<float>();
  at::parallel_for(0, nb * splits * mb, 0, [&](int64_t begin, int64_t end) {
    alignas(64) float tile[BLOCK_M * BLOCK_N];
    for (int64_t task = begin; task < end; ++task) {
      const int64_t m0 = task % mb * BLOCK_M;
      const int64_t split = task / mb % splits;
      const int64_t block = task / mb / splits;
      const int64_t m_size = std::min(BLOCK_M, rows - m0);
      const int64_t k0 = split * split_k;
      const int64_t k_size = std::min(split_k, k - k0);
      int64_t block_n;
      const at::BFloat16* wb = packed_block(w, n, k, block, block_n);
      at::native::cpublas::brgemm(m_size, block_n, k_size, k, block_n, BLOCK_N,
                                  /*add_C=*/false, x + m0 * k + k0,
                                  wb + k0 * block_n, tile);
      const int64_t n0 = block * BLOCK_N;
      for (int64_t m = 0; m < m_size; ++m) {
        for (int64_t c = 0; c < block_n; c += 16) {
          const __m512 v = _mm512_loadu_ps(tile + m * BLOCK_N + c);
          const int64_t offset = (m0 + m) * n + n0 + c;
          if (splits == 1) {
            store_bf16x16(out + offset, v);
          } else {
            _mm512_storeu_ps(partial + split * rows * n + offset, v);
          }
        }
      }
    }
    at::native::cpublas::brgemm_release();
  });
  if (splits > 1) {
    reduce_splits(partial, out, rows, n, splits);
  }
}

at::Tensor project(const at::Tensor& x, const at::Tensor& packed_weight) {
  const int64_t rows = x.size(0);
  const int64_t n = packed_weight.size(0);
  const int64_t k = packed_weight.size(1);
  at::Tensor out = at::empty({rows, n}, x.options());
  const auto* x_ptr = x.data_ptr<at::BFloat16>();
  const auto* w_ptr = packed_weight.data_ptr<at::BFloat16>();
  auto* out_ptr = out.data_ptr<at::BFloat16>();
  if (rows <= kMaxGemvRows) {
    gemv(x_ptr, w_ptr, out_ptr, n, k);
  } else {
    gemm(x_ptr, w_ptr, out_ptr, rows, n, k);
  }
  return out;
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> hc_gated_residual_mix_cpu(
    const at::Tensor& hidden, const std::optional<at::Tensor>& block_output,
    const std::optional<at::Tensor>& injection, const at::Tensor& norm_weight,
    const at::Tensor& packed_down_weight, const at::Tensor& packed_up_weight,
    int64_t hc_count, int64_t lowrank, double eps, int64_t num_injection) {
  CHECK_INPUT(hidden);
  CHECK_INPUT(norm_weight);
  CHECK_INPUT(packed_down_weight);
  CHECK_INPUT(packed_up_weight);
  CHECK_DIM(2, hidden);
  CHECK_DIM(2, packed_down_weight);
  CHECK_DIM(2, packed_up_weight);
  TORCH_CHECK(hidden.scalar_type() == at::kBFloat16, "hidden must be bfloat16");
  const int64_t rows = hidden.size(0);
  const int64_t width = hidden.size(1);
  TORCH_CHECK(hc_count > 0 && width % hc_count == 0, "invalid hc_count");
  const int64_t hidden_size = width / hc_count;
  TORCH_CHECK(hidden_size % 16 == 0, "hidden size must be a multiple of 16");
  TORCH_CHECK(
      norm_weight.numel() == width || norm_weight.numel() == hidden_size,
      "norm_weight must cover one stream or all streams");
  TORCH_CHECK(lowrank % 16 == 0, "lowrank must be a multiple of 16");
  const int64_t down_size = packed_down_weight.size(0);
  CHECK_EQ(packed_down_weight.size(1), width);
  CHECK_EQ(packed_up_weight.size(0), width);
  CHECK_EQ(packed_up_weight.size(1), lowrank);
  TORCH_CHECK(down_size % 16 == 0 && down_size >= lowrank + num_injection,
              "down projection must be 16-aligned and cover its outputs");

  const at::BFloat16* block_ptr = nullptr;
  if (block_output.has_value()) {
    const at::Tensor& block = block_output.value();
    CHECK_INPUT(block);
    CHECK_EQ(block.size(0), rows);
    CHECK_EQ(block.size(1), hidden_size);
    block_ptr = block.data_ptr<at::BFloat16>();
  }
  const at::BFloat16* injection_ptr = nullptr;
  if (injection.has_value()) {
    TORCH_CHECK(block_output.has_value(), "injection requires block_output");
    const at::Tensor& inj = injection.value();
    CHECK_INPUT(inj);
    CHECK_EQ(inj.size(0), rows);
    CHECK_EQ(inj.size(1), hc_count);
    injection_ptr = inj.data_ptr<at::BFloat16>();
  }

  const auto options = hidden.options();
  at::Tensor combined = block_output.has_value()
                            ? at::empty({rows, width}, options)
                            : at::empty({0}, options);
  at::Tensor normed = at::empty({rows, width}, options);
  combine_and_norm(
      hidden.data_ptr<at::BFloat16>(), block_ptr, injection_ptr,
      norm_weight.data_ptr<at::BFloat16>(), norm_weight.numel() == width,
      block_output.has_value() ? combined.data_ptr<at::BFloat16>() : nullptr,
      normed.data_ptr<at::BFloat16>(), rows, hc_count, hidden_size,
      static_cast<float>(eps));

  const at::Tensor down = project(normed, packed_down_weight);
  at::Tensor activated = at::empty({rows, lowrank}, options);
  {
    const at::BFloat16* down_ptr = down.data_ptr<at::BFloat16>();
    at::BFloat16* act_ptr = activated.data_ptr<at::BFloat16>();
    const fVec inv_count(1.f / hc_count);
    const int64_t chunks = lowrank / 16;
    at::parallel_for(0, rows * chunks, 16, [&](int64_t begin, int64_t end) {
      for (int64_t task = begin; task < end; ++task) {
        const int64_t m = task / chunks;
        const int64_t r = (task % chunks) * 16;
        const fVec x = load_fvec(down_ptr + m * down_size + r) * inv_count;
        store_fvec(act_ptr + m * lowrank + r, x * sigmoid(x));
      }
    });
  }
  const at::Tensor gate = project(activated, packed_up_weight);

  at::Tensor block_input = at::empty({rows, hidden_size}, options);
  {
    const at::BFloat16* normed_ptr = normed.data_ptr<at::BFloat16>();
    const at::BFloat16* gate_ptr = gate.data_ptr<at::BFloat16>();
    at::BFloat16* out_ptr = block_input.data_ptr<at::BFloat16>();
    const int64_t chunks = hidden_size / 16;
    at::parallel_for(0, rows * chunks, 1, [&](int64_t begin, int64_t end) {
      for (int64_t task = begin; task < end; ++task) {
        const int64_t m = task / chunks;
        const int64_t c = (task % chunks) * 16;
        fVec acc(0.f);
        for (int64_t s = 0; s < hc_count; ++s) {
          const int64_t offset = m * width + s * hidden_size + c;
          acc = at::vec::fmadd(load_fvec(normed_ptr + offset),
                               sigmoid(load_fvec(gate_ptr + offset)), acc);
        }
        store_fvec(out_ptr + m * hidden_size + c, acc * fVec(1.f / hc_count));
      }
    });
  }
  at::Tensor new_injection =
      down.narrow(1, lowrank, num_injection).contiguous();
  return {combined, block_input, new_injection};
}
