// C launch API of moe_fp8.hip, loaded with ctypes by moe_fp8.py (which checks
// shapes, dtypes and layouts); returns the launch's hipError_t.
#include "moe_fp8.hip"

using namespace zaya_moe;

namespace {
constexpr int K = 2048;  // hidden size and expert intermediate size
}

extern "C" {

long zaya_moe_fp8_max_rows() { return MAX_ROWS; }
// Zeroed once: the route kernel leaves its counters (acc, done) cleared for the next call.
long zaya_moe_fp8_route_workspace_ints() { return E + (long)E * MAX_ROWS + 4L * MAXB + 1 + E + 1; }
long zaya_moe_fp8_act_workspace_bytes() { return 2L * MAX_ROWS * (K + K / SBLK); }

// out [M, K] = top-1 MoE of hidden [M, K] (BF16 rows at x_stride) with expert
// ids and route weights [M] (int32, FP32), FP8 fragment-layout experts w1q
// [E, 2K * K], w2q [E, K * K] and FP32 column scales w1s [E, 2K], w2s [E, K].
int zaya_moe_fp8_forward(const void* hidden, long x_stride, const int* ids, const float* weights,
                         const unsigned char* w1q, const float* w1s, const unsigned char* w2q, const float* w2s,
                         int* route_ws, unsigned char* act_ws, void* out, long out_stride, int M,
                         hipStream_t stream) {
  if (M <= 0) return hipSuccess;
  int* counts = route_ws;
  int* rows = counts + E;
  Block* blocks = reinterpret_cast<Block*>(rows + (long)E * MAX_ROWS);
  int* num_blocks = reinterpret_cast<int*>(blocks + MAXB);
  int* acc = num_blocks + 1;
  unsigned* done = reinterpret_cast<unsigned*>(acc + E);
  unsigned char* x8 = act_ws;
  unsigned char* xs = x8 + (long)MAX_ROWS * K;
  unsigned char* a2_8 = xs + (long)MAX_ROWS * (K / SBLK);
  unsigned char* a2s = a2_8 + (long)MAX_ROWS * K;
  const bf16* x = reinterpret_cast<const bf16*>(hidden);
  // Up to BLOCK_ROWS rows the stages take each expert's rows from the ids (grid row = expert) and stage 1 quantizes
  // them, saving the route kernel's launch
  const bool local = M <= BLOCK_ROWS;
  if (!local) {
    route_quant<K><<<M + (M + THREADS - 1) / THREADS, THREADS, 0, stream>>>(x, x_stride, x8, xs, ids, M, acc, done,
                                                                            counts, rows, blocks, num_blocks);
  }
  // Upper bound of the block count: the route kernel's grid must not depend on it
  const unsigned max_blocks = local ? E : (M + BLOCK_ROWS - 1) / BLOCK_ROWS + E - 1 + 8;
  const int* local_ids = local ? ids : nullptr;
  Stage1Args s1{x, x_stride, local_ids, x8, xs, a2_8, a2s, w1q, w1s, rows, M, blocks, num_blocks, K};
  moe_stage1<K><<<dim3(K / S1_COLS, max_blocks), THREADS, 0, stream>>>(s1);
  Stage2Args s2{a2_8, a2s, w2q, w2s, local_ids, rows, M, blocks, num_blocks, weights, reinterpret_cast<bf16*>(out),
                out_stride, K};
  moe_stage2<K><<<dim3(K / S2_COLS, max_blocks), 64 * S2_WAVES, 0, stream>>>(s2);
  return hipGetLastError();
}

}  // extern "C"
