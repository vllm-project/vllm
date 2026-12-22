// GEMV and GEMM over BF16 weights packed by convert_weight_packed, shared by
// the CPU kernels that call them directly instead of through linear layers.
// Single-row calls run VNNI dot-product GEMVs; larger batches AMX brgemm
// tiles. Narrow outputs split K across threads.

#pragma once

#include <algorithm>

#include "common.h"
#include "gemm.h"
#include "vec.h"

namespace packed_linear {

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
inline void reduce_splits(const float* partial, at::BFloat16* out, int64_t rows,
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
inline void gemv(const at::BFloat16* x, const at::BFloat16* w,
                 at::BFloat16* out, int64_t n, int64_t k) {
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
inline void gemm(const at::BFloat16* x, const at::BFloat16* w,
                 at::BFloat16* out, int64_t rows, int64_t n, int64_t k) {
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

inline at::Tensor project(const at::Tensor& x,
                          const at::Tensor& packed_weight) {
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

}  // namespace packed_linear
