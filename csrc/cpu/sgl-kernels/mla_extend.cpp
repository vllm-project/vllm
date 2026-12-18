// vLLM-native: MLA prefill (extend) attention in the per-head form, reading
// the latent KV cache. `extend_attention_cpu` attends in the latent form: the
// query is absorbed into one 576-wide KV head, 1,088 multiply-adds per query,
// key and head. This kernel up-projects each key block of the latent cache for
// one head instead (K = [kv_c @ W_UK^T | k_pe], V = kv_c @ W_UV^T) and runs
// extend.cpp's attention loop on it: 320 multiply-adds per query, key and head,
// plus 512 x 256 per key and head for the up-projection. No temporary grows
// with the context.

#include "common.h"
#include "flash_attn.h"
#include "gemm.h"

#include <vector>

namespace {

// Up-projects `n_size` latent rows for one head into row layout:
//   k_row [n_size, nope + rope], v_row [n_size, head_size_v].
// The GEMM runs as bmm_cpu runs it (32 x 32 output blocks, fp32 accumulation
// over kv_lora_rank, one rounding to bf16), so the values equal bmm_cpu's.
template <typename scalar_t, typename index_t>
inline void up_project_block(
    scalar_t* __restrict__ k_row, scalar_t* __restrict__ v_row,
    scalar_t* __restrict__ a_tmp, float* __restrict__ c_tmp,
    const scalar_t* __restrict__ kv_buffer, const index_t* __restrict__ ind,
    const scalar_t* __restrict__ w_kc, const scalar_t* __restrict__ w_vc,
    int n_size, int kv_lora_rank, int qk_nope_head_dim, int qk_rope_head_dim,
    int head_size_v, int64_t kv_strideN) {
  constexpr int BLOCK_M = block_size_m();
  constexpr int BLOCK_N = block_size_n();
  const int head_size = qk_nope_head_dim + qk_rope_head_dim;

  for (int m = 0; m < n_size; m += BLOCK_M) {
    const int m_size = std::min(BLOCK_M, n_size - m);
    bool contiguous = true;
    for (int r = 1; r < m_size; ++r) {
      contiguous &= ind[m + r] == ind[m] + r;
    }
    const scalar_t* A = kv_buffer + ind[m] * kv_strideN;
    int64_t lda = kv_strideN;
    if (!contiguous) {
      for (int r = 0; r < m_size; ++r) {
        std::memcpy(a_tmp + r * kv_lora_rank,
                    kv_buffer + ind[m + r] * kv_strideN,
                    kv_lora_rank * sizeof(scalar_t));
      }
      A = a_tmp;
      lda = kv_lora_rank;
    }
    for (int r = 0; r < m_size; ++r) {
      std::memcpy(k_row + (m + r) * head_size + qk_nope_head_dim,
                  kv_buffer + ind[m + r] * kv_strideN + kv_lora_rank,
                  qk_rope_head_dim * sizeof(scalar_t));
    }
    for (int nb = 0; nb < qk_nope_head_dim; nb += BLOCK_N) {
      at::native::cpublas::brgemm(m_size, BLOCK_N, kv_lora_rank, lda, BLOCK_N,
                                  BLOCK_N, false, A, w_kc + nb * kv_lora_rank,
                                  c_tmp);
      for (int r = 0; r < m_size; ++r) {
        copy_stub<scalar_t>(k_row + (m + r) * head_size + nb,
                            c_tmp + r * BLOCK_N, 1.f, BLOCK_N);
      }
    }
    for (int nb = 0; nb < head_size_v; nb += BLOCK_N) {
      at::native::cpublas::brgemm(m_size, BLOCK_N, kv_lora_rank, lda, BLOCK_N,
                                  BLOCK_N, false, A, w_vc + nb * kv_lora_rank,
                                  c_tmp);
      for (int r = 0; r < m_size; ++r) {
        copy_stub<scalar_t>(v_row + (m + r) * head_size_v + nb,
                            c_tmp + r * BLOCK_N, 1.f, BLOCK_N);
      }
    }
  }
}

// Not inlined: in the task loop below GCC would leave the running-sum update
// s' = s' * exp(m' - m) + sum unfused, which it fuses in extend.cpp, and the
// outputs would differ from extend_attention_cpu's in the last bit.
template <typename scalar_t, int BLOCK_M, int BLOCK_N>
__attribute__((noinline)) void softmax_row(float* s_i, scalar_t* s_delta,
                                           float* v_prime, float* s_prime,
                                           float* m_prime, int m_size,
                                           int n_size, int padded_n_size,
                                           int head_size_v, float sm_scale,
                                           int row) {
  flash_attn_softmax<scalar_t, BLOCK_M, BLOCK_N>::apply(
      s_i, s_delta, v_prime, s_prime, m_prime, m_size, n_size, padded_n_size,
      head_size_v, sm_scale, row);
}

// Tasks are (sequence, head, group of query blocks); thread t runs tasks
// [cuts[t], cuts[t + 1]). A task walks the sequence's keys in the key blocks
// extend_attention_kernel_impl uses (the prefix, then the new tokens),
// up-projects each block once for its head and runs every query block of its
// group against it, so each query block sees the same blocks in the same order
// and with the same arithmetic as extend_attention_kernel_impl on per-head K
// and V.
template <typename scalar_t, typename index_t, int BLOCK_M, int BLOCK_N>
void mla_extend_kernel_impl(
    scalar_t* __restrict__ o_extend, const scalar_t* __restrict__ q_extend,
    const scalar_t* __restrict__ kv_buffer, const scalar_t* __restrict__ w_kc,
    const scalar_t* __restrict__ w_vc, const index_t* __restrict__ req_to_token,
    const int64_t* __restrict__ req_pool_indices,
    const int64_t* __restrict__ seq_lens,
    const index_t* __restrict__ extend_seq_lens,
    const index_t* __restrict__ extend_start_loc, char* __restrict__ buffer,
    const int* __restrict__ cuts, int num_threads, int batches, int num_heads,
    int num_groups, int kv_lora_rank, int qk_nope_head_dim,
    int qk_rope_head_dim, int head_size_v, int64_t q_strideM, int64_t q_strideH,
    int64_t o_strideM, int64_t o_strideH, int64_t kv_strideN, float sm_scale,
    int max_num_reqs, int max_context_len, int max_len_extend,
    int64_t buffer_size_per_thread) {
  const int head_size = qk_nope_head_dim + qk_rope_head_dim;
  const int MB = div_up(max_len_extend, BLOCK_M);
  const int MBG = div_up(MB, num_groups);

  at::parallel_for(0, num_threads, 0, [&](int64_t t_begin, int64_t t_end) {
    char* scratch = buffer + at::get_thread_num() * buffer_size_per_thread;
    auto carve = [&](int64_t bytes) {
      char* p = scratch;
      scratch += bytes;
      return p;
    };
    // s_i, s_delta: [BLOCK_M, BLOCK_N]; v_prime: [MBG * BLOCK_M, head_size_v]
    float* s_i = reinterpret_cast<float*>(carve(BLOCK_M * BLOCK_N * 4));
    float* v_prime = reinterpret_cast<float*>(
        carve(int64_t(MBG) * BLOCK_M * head_size_v * 4));
    float* s_prime = reinterpret_cast<float*>(carve(MBG * BLOCK_M * 4));
    float* m_prime = reinterpret_cast<float*>(carve(MBG * BLOCK_M * 4));
    float* c_tmp =
        reinterpret_cast<float*>(carve(block_size_m() * block_size_n() * 4));
    scalar_t* s_delta =
        reinterpret_cast<scalar_t*>(carve(BLOCK_M * BLOCK_N * 2));
    // k_packed: [head_size / 2, BLOCK_N, 2]; v_packed: [BLOCK_N / 2, DV, 2]
    scalar_t* k_packed =
        reinterpret_cast<scalar_t*>(carve(BLOCK_N * head_size * 2));
    scalar_t* v_packed =
        reinterpret_cast<scalar_t*>(carve(BLOCK_N * head_size_v * 2));
    scalar_t* k_row =
        reinterpret_cast<scalar_t*>(carve(BLOCK_N * head_size * 2));
    scalar_t* v_row =
        reinterpret_cast<scalar_t*>(carve(BLOCK_N * head_size_v * 2));
    scalar_t* a_tmp =
        reinterpret_cast<scalar_t*>(carve(block_size_m() * kv_lora_rank * 2));

    // the rows of v_packed past n_size meet zero weights: keep them finite
    fill_stub(v_packed, 0.f, BLOCK_N * head_size_v);
    fill_stub(s_delta, 0.f, BLOCK_M * BLOCK_N);

    for (int64_t t = t_begin; t < t_end; ++t) {
      int bs{0}, head_id{0}, group{0};
      data_index_init(cuts[t], bs, batches, head_id, num_heads, group,
                      num_groups);
      for (int i = cuts[t]; i < cuts[t + 1]; ++i) {
        const int seq_len = seq_lens[bs];
        const int seq_len_extend = extend_seq_lens[bs];
        const int seq_len_prefix = seq_len - seq_len_extend;
        const int64_t seq_extend_start_loc = extend_start_loc[bs];
        const int req_pool_id = req_pool_indices[bs];
        TORCH_CHECK(seq_len_prefix >= 0, "prefix len < 0!");
        TORCH_CHECK(seq_len <= max_context_len, "seq_len out of scope!");
        TORCH_CHECK(req_pool_id < max_num_reqs, "req_pool_id out of scope!");

        const int mb_begin = group * MBG;
        const int mb_end =
            std::min(mb_begin + MBG, div_up(seq_len_extend, BLOCK_M));
        if (mb_begin < mb_end) {
          const index_t* ind =
              req_to_token + int64_t(req_pool_id) * max_context_len;
          const scalar_t* w_kc_h =
              w_kc + int64_t(head_id) * qk_nope_head_dim * kv_lora_rank;
          const scalar_t* w_vc_h =
              w_vc + int64_t(head_id) * head_size_v * kv_lora_rank;
          const int rows =
              std::min(seq_len_extend, mb_end * BLOCK_M) - mb_begin * BLOCK_M;
          fill_stub(v_prime, 0.f, rows * head_size_v);
          fill_stub(s_prime, 0.f, rows);
          fill_stub(m_prime, -std::numeric_limits<scalar_t>::infinity(), rows);

          auto load_block = [&](const index_t* block_ind, int n_size) {
            up_project_block<scalar_t, index_t>(
                k_row, v_row, a_tmp, c_tmp, kv_buffer, block_ind, w_kc_h,
                w_vc_h, n_size, kv_lora_rank, qk_nope_head_dim,
                qk_rope_head_dim, head_size_v, kv_strideN);
            pack_vnni<scalar_t>(k_packed, k_row, n_size, head_size, head_size,
                                BLOCK_N);
            pack_vnni2<scalar_t>(v_packed, v_row, n_size, head_size_v,
                                 head_size_v, head_size_v);
          };

          // query block mb against keys [n, n + n_size) of the loaded block
          auto attend = [&](int mb, int n, int n_size, bool causal) {
            const int m = mb * BLOCK_M;
            const int m_size = std::min(BLOCK_M, seq_len_extend - m);
            const int padded_n_size = div_up(n_size, TILE_K) * TILE_K;
            const int r0 = m - mb_begin * BLOCK_M;
            const scalar_t* q_ptr = q_extend +
                                    (seq_extend_start_loc + m) * q_strideM +
                                    head_id * q_strideH;
            at::native::cpublas::brgemm(m_size, n_size, head_size, q_strideM,
                                        BLOCK_N, BLOCK_N, false, q_ptr,
                                        k_packed, s_i);
            if (causal && n + n_size - 1 > m) {
              for (int row = 0; row < m_size; ++row) {
                const int last_col = std::max(m + row - n, -1);
                fill_stub(s_i + row * BLOCK_N + last_col + 1,
                          -std::numeric_limits<float>::infinity(),
                          n_size - last_col - 1);
              }
            }
            for (int row = 0; row < m_size; ++row) {
              softmax_row<scalar_t, BLOCK_M, BLOCK_N>(
                  s_i, s_delta, v_prime + r0 * head_size_v, s_prime + r0,
                  m_prime + r0, m_size, n_size, padded_n_size, head_size_v,
                  sm_scale, row);
            }
            at::native::cpublas::brgemm(m_size, head_size_v, padded_n_size,
                                        BLOCK_N, head_size_v, head_size_v, true,
                                        s_delta, v_packed,
                                        v_prime + r0 * head_size_v);
          };

          // stage 1: the prefix
          for (int n = 0; n < seq_len_prefix; n += BLOCK_N) {
            const int n_size = std::min(BLOCK_N, seq_len_prefix - n);
            load_block(ind + n, n_size);
            for (int mb = mb_begin; mb < mb_end; ++mb) {
              attend(mb, n, n_size, false);
            }
          }
          // stage 2: the new tokens; query block mb attends keys
          // [0, min(extend, (mb + 1) * BLOCK_M))
          const int keys = std::min(seq_len_extend, mb_end * BLOCK_M);
          for (int n = 0; n < keys; n += BLOCK_N) {
            load_block(ind + seq_len_prefix + n, std::min(BLOCK_N, keys - n));
            for (int mb = mb_begin; mb < mb_end; ++mb) {
              const int mb_keys = std::min(seq_len_extend, (mb + 1) * BLOCK_M);
              if (n < mb_keys) {
                attend(mb, n, std::min(BLOCK_N, mb_keys - n), true);
              }
            }
          }

          scalar_t* out_ptr =
              o_extend +
              (seq_extend_start_loc + mb_begin * BLOCK_M) * o_strideM +
              head_id * o_strideH;
          for (int row = 0; row < rows; ++row) {
            copy_stub<scalar_t>(out_ptr + row * o_strideM,
                                v_prime + row * head_size_v, 1 / s_prime[row],
                                head_size_v);
          }
        }
        data_index_step(bs, batches, head_id, num_heads, group, num_groups);
      }
    }
    at::native::cpublas::brgemm_release();
  });
}

// Up-projecting one key for one head (gather, GEMM, packs) costs about as much
// as attending this many query rows to it (measured: 280 to 330 for the
// DeepSeek-V2/V3 shapes).
constexpr int64_t kUpProjCost = 320;

// A task's work in (query row, key) pairs: kUpProjCost per key it up-projects
// plus the pairs its query blocks [mb_begin, mb_end) attend.
inline int64_t task_work(int prefix, int extend, int mb_begin, int mb_end,
                         int block_m) {
  mb_end = std::min(mb_end, div_up(extend, block_m));
  if (mb_begin >= mb_end) {
    return 0;
  }
  int64_t work = kUpProjCost * (prefix + std::min(extend, mb_end * block_m));
  for (int mb = mb_begin; mb < mb_end; ++mb) {
    work += int64_t(std::min(block_m, extend - mb * block_m)) *
            (prefix + std::min(extend, (mb + 1) * block_m));
  }
  return work;
}

// Cuts the [batches, num_heads, num_groups] tasks into one contiguous range
// per thread: thread t takes the tasks whose midpoint of running work lies in
// [t * W / T, (t + 1) * W / T). `work` is [batches, num_groups], the same for
// every head. Returns the busiest thread's work.
inline int64_t split_tasks(const std::vector<int64_t>& work, int batches,
                           int num_heads, int num_groups, int num_threads,
                           std::vector<int>& cuts) {
  int64_t total = 0;
  for (int64_t w : work) {
    total += w;
  }
  total *= num_heads;
  const int num_tasks = batches * num_heads * num_groups;
  cuts.assign(num_threads + 1, num_tasks);
  cuts[0] = 0;
  int64_t run = 0, start = 0, busiest = 0;
  int t = 1;
  for (int i = 0; i < num_tasks && t < num_threads; ++i) {
    const int64_t w =
        work[i / (num_heads * num_groups) * num_groups + i % num_groups];
    while (t < num_threads && (2 * run + w) * num_threads >= 2 * t * total) {
      cuts[t++] = i;
      busiest = std::max(busiest, run - start);
      start = run;
    }
    run += w;
  }
  return std::max(busiest, total - start);
}

// Picks the group count with the least work on the busiest thread and fills
// `cuts` for it. Every group up-projects its sequence's keys again, so the
// total work grows with the group count and the search stops once total /
// threads cannot beat the best found.
template <typename index_t>
inline int plan_tasks(const int64_t* seq_lens, const index_t* extend_seq_lens,
                      int batches, int num_heads, int MB, int block_m,
                      int num_threads, std::vector<int>& cuts) {
  std::vector<int64_t> work;
  std::vector<int> trial;
  int best_g = 0;
  int64_t best = 0;
  for (int g = 1; g <= MB; ++g) {
    const int MBG = div_up(MB, g);
    if (g > 1 && MBG == div_up(MB, g - 1)) {
      continue;  // the same groups as g - 1
    }
    work.assign(int64_t(batches) * g, 0);
    int64_t total = 0;
    for (int bs = 0; bs < batches; ++bs) {
      const int extend = extend_seq_lens[bs];
      const int prefix = seq_lens[bs] - extend;
      for (int gi = 0; gi < g; ++gi) {
        work[bs * g + gi] =
            task_work(prefix, extend, gi * MBG, (gi + 1) * MBG, block_m);
        total += work[bs * g + gi];
      }
    }
    if (best_g > 0 && total * num_heads >= best * num_threads) {
      break;
    }
    const int64_t busiest =
        split_tasks(work, batches, num_heads, g, num_threads, trial);
    if (best_g == 0 || busiest < best) {
      best_g = g;
      best = busiest;
      cuts.swap(trial);
    }
  }
  return best_g;
}

template <int BLOCK_M, int BLOCK_N>
inline int64_t resize_buffer(at::Tensor& buffer, int num_threads, int MBG,
                             int head_size, int head_size_v, int kv_lora_rank) {
  const int64_t size_per_thread =
      /* s_i      */ BLOCK_M * BLOCK_N * 4 +
      /* v_prime  */ int64_t(MBG) * BLOCK_M * head_size_v * 4 +
      /* s_prime  */ MBG * BLOCK_M * 4 +
      /* m_prime  */ MBG * BLOCK_M * 4 +
      /* c_tmp    */ block_size_m() * block_size_n() * 4 +
      /* s_delta  */ BLOCK_M * BLOCK_N * 2 +
      /* k_packed */ BLOCK_N * head_size * 2 +
      /* v_packed */ BLOCK_N * head_size_v * 2 +
      /* k_row    */ BLOCK_N * head_size * 2 +
      /* v_row    */ BLOCK_N * head_size_v * 2 +
      /* a_tmp    */ block_size_m() * kv_lora_rank * 2;
  buffer.resize_({num_threads, size_per_thread});
  return size_per_thread;
}

}  // anonymous namespace

#define LAUNCH_MLA_EXTEND_KERNEL(BLOCK_M, BLOCK_N)                             \
  do {                                                                         \
    const int MB = div_up(int(max_len_extend), BLOCK_M);                       \
    std::vector<int> cuts;                                                     \
    const int num_groups = plan_tasks<index_t>(                                \
        seq_lens.data_ptr<int64_t>(), extend_seq_lens.data_ptr<index_t>(),     \
        num_seqs, num_heads, MB, BLOCK_M, num_threads, cuts);                  \
    const int64_t sz = resize_buffer<BLOCK_M, BLOCK_N>(                        \
        buffer, num_threads, div_up(MB, num_groups), head_size, head_size_v,   \
        kv_lora_rank);                                                         \
    mla_extend_kernel_impl<scalar_t, index_t, BLOCK_M, BLOCK_N>(               \
        o_extend.data_ptr<scalar_t>(), q_extend.data_ptr<scalar_t>(),          \
        kv_buffer.data_ptr<scalar_t>(), w_kc.data_ptr<scalar_t>(),             \
        w_vc.data_ptr<scalar_t>(), req_to_token.data_ptr<index_t>(),           \
        req_pool_indices.data_ptr<int64_t>(), seq_lens.data_ptr<int64_t>(),    \
        extend_seq_lens.data_ptr<index_t>(),                                   \
        extend_start_loc.data_ptr<index_t>(),                                  \
        static_cast<char*>(buffer.data_ptr()), cuts.data(), num_threads,       \
        num_seqs, num_heads, num_groups, kv_lora_rank, qk_nope_head_dim,       \
        qk_rope_head_dim, head_size_v, q_extend.stride(0), q_extend.stride(1), \
        o_extend.stride(0), o_extend.stride(1), kv_buffer.stride(0), sm_scale, \
        max_num_reqs, max_context_len, max_len_extend, sz);                    \
  } while (0)

// q_extend:  [num_tokens, num_heads, qk_nope_head_dim + qk_rope_head_dim]
// o_extend:  [num_tokens, num_heads, v_head_dim]
// kv_buffer: [max_total_num_tokens, 1, kv_lora_rank + qk_rope_head_dim], the
//            latent cache, holding the new tokens' rows too
// w_kc:      [num_heads, qk_nope_head_dim, kv_lora_rank], convert_weight_packed
// w_vc:      [num_heads, v_head_dim, kv_lora_rank], convert_weight_packed
// req_to_token, req_pool_indices, seq_lens, extend_seq_lens,
// extend_start_loc, max_len_extend: as for extend_attention_cpu
void mla_extend_attention_cpu(at::Tensor& q_extend, at::Tensor& o_extend,
                              at::Tensor& kv_buffer, at::Tensor& w_kc,
                              at::Tensor& w_vc, at::Tensor& req_to_token,
                              at::Tensor& req_pool_indices,
                              at::Tensor& seq_lens, at::Tensor& extend_seq_lens,
                              at::Tensor& extend_start_loc,
                              int64_t max_len_extend, double sm_scale) {
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(q_extend);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(o_extend);
  CHECK_LAST_DIM_CONTIGUOUS_INPUT(kv_buffer);
  CHECK_INPUT(w_kc);
  CHECK_INPUT(w_vc);
  CHECK_DIM(3, q_extend);
  CHECK_DIM(3, o_extend);
  CHECK_DIM(3, w_kc);
  CHECK_DIM(3, w_vc);
  TORCH_CHECK(q_extend.scalar_type() == at::kBFloat16,
              "mla_extend_attention_cpu: expect bfloat16");

  const int num_seqs = seq_lens.size(0);
  const int max_num_reqs = req_to_token.size(0);
  const int max_context_len = req_to_token.size(1);
  const int num_heads = q_extend.size(1);
  const int head_size = q_extend.size(2);
  const int qk_nope_head_dim = w_kc.size(1);
  const int kv_lora_rank = w_kc.size(2);
  const int qk_rope_head_dim = head_size - qk_nope_head_dim;
  const int head_size_v = w_vc.size(1);

  CHECK_EQ(kv_buffer.size(-1), kv_lora_rank + qk_rope_head_dim);
  CHECK_EQ(kv_buffer.numel(), kv_buffer.size(0) * kv_buffer.size(-1));
  CHECK_EQ(w_kc.size(0), num_heads);
  CHECK_EQ(w_vc.size(0), num_heads);
  CHECK_EQ(w_vc.size(2), kv_lora_rank);
  CHECK_EQ(o_extend.size(0), q_extend.size(0));
  CHECK_EQ(o_extend.size(1), num_heads);
  CHECK_EQ(o_extend.size(2), head_size_v);
  CHECK_EQ(req_pool_indices.size(0), num_seqs);
  CHECK_EQ(extend_seq_lens.size(0), num_seqs);
  CHECK_EQ(extend_start_loc.size(0), num_seqs);

  const auto index_dtype = req_to_token.scalar_type();
  TORCH_CHECK(index_dtype == at::kInt || index_dtype == at::kLong,
              "mla_extend_attention_cpu: expect req_to_token to be int32 or "
              "int64, got ",
              index_dtype);
  TORCH_CHECK(seq_lens.scalar_type() == at::kLong,
              "mla_extend_attention_cpu: expect seq_lens to be int64, got ",
              seq_lens.scalar_type());
  TORCH_CHECK(
      req_pool_indices.scalar_type() == at::kLong,
      "mla_extend_attention_cpu: expect req_pool_indices to be int64, got ",
      req_pool_indices.scalar_type());
  TORCH_CHECK(extend_seq_lens.scalar_type() == index_dtype &&
                  extend_start_loc.scalar_type() == index_dtype,
              "mla_extend_attention_cpu: expect extend_seq_lens and "
              "extend_start_loc to have same dtype as req_to_token.");
  // the packs transpose by 512-bit lanes and the up-projection writes 32-wide
  // output blocks
  TORCH_CHECK(head_size % 32 == 0, "invalid head_size ", head_size);
  TORCH_CHECK(qk_nope_head_dim % 32 == 0, "invalid qk_nope_head_dim ",
              qk_nope_head_dim);
  TORCH_CHECK(head_size_v % 32 == 0, "invalid head_size_v ", head_size_v);
  TORCH_CHECK(kv_lora_rank % 32 == 0, "invalid kv_lora_rank ", kv_lora_rank);

  const int num_threads = at::get_num_threads();
  auto buffer = at::empty({}, q_extend.options().dtype(at::kChar));

  using scalar_t = at::BFloat16;
  AT_DISPATCH_INDEX_TYPES(index_dtype, "mla_extend_attention_cpu", [&] {
    if (max_len_extend <= 256) {
      LAUNCH_MLA_EXTEND_KERNEL(32, 64);
    } else if (max_len_extend <= 1024) {
      LAUNCH_MLA_EXTEND_KERNEL(128, 256);
    } else if (max_len_extend <= 4096) {
      LAUNCH_MLA_EXTEND_KERNEL(256, 768);
    } else {
      LAUNCH_MLA_EXTEND_KERNEL(512, 768);
    }
  });
}
