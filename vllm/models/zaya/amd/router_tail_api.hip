// C launch API of router_tail.hip, loaded with ctypes by router_tail.py (which
// checks shapes, dtypes and contiguity); returns the launch's hipError_t.
#include "router_tail.hip"

using namespace zaya_router;

extern "C" {

long zaya_router_tail_hidden() { return R; }
long zaya_router_tail_max_classes() { return CMAX; }

// Routing [2, M] (weights, then expert ids as int32 bits) and router_hidden
// [M, R] of the M rows of hidden [M, R]; states and scale may be null
// together. Every tensor is contiguous; fc1 / fc2 are packed (router_tail.py).
int zaya_router_tail_forward(const void* hidden, const void* states, const void* scale, const void* norm,
                             const void* fc1, const void* fc1_bias, const void* fc2, const void* fc2_bias,
                             const void* out_weight, const float* biases, float* routing, void* router_hidden,
                             float eps, int M, int C, int rows_per_workgroup, hipStream_t stream) {
  if (M <= 0) return hipSuccess;
  auto bf = [](const void* p) { return reinterpret_cast<const uint16_t*>(p); };
  Args a{};
  a.hidden = bf(hidden);
  a.states = bf(states);
  a.scale = bf(scale);
  a.norm = bf(norm);
  a.w1 = bf(fc1);
  a.b1 = bf(fc1_bias);
  a.w2 = bf(fc2);
  a.b2 = bf(fc2_bias);
  a.wo = bf(out_weight);
  a.bias = biases;
  a.routing = routing;
  a.router_hidden = reinterpret_cast<uint16_t*>(router_hidden);
  a.eps = eps;
  a.M = M;
  a.C = C;
  const dim3 grid((unsigned)((M + rows_per_workgroup - 1) / rows_per_workgroup));
  if (rows_per_workgroup == 4)
    router_tail_kernel<4><<<grid, THREADS, 0, stream>>>(a);
  else if (rows_per_workgroup == 16)
    router_tail_kernel<16><<<grid, THREADS, 0, stream>>>(a);
  else
    return hipErrorInvalidValue;
  return hipGetLastError();
}

// The SPLITS-workgroup path for at most SPLIT_MAX_ROWS rows: fc1 / fc2 unpacked [R, R] row-major, partial
// [SPLITS, SPLIT_MAX_ROWS, R] fp32 scratch; two launches (slices, then the head).
long zaya_router_tail_split_partial_floats() { return (long)SPLITS * SPLIT_MAX_ROWS * R; }

int zaya_router_tail_split_forward(const void* hidden, const void* states, const void* scale, const void* norm,
                                   const void* fc1, const void* fc1_bias, const void* fc2, const void* fc2_bias,
                                   const void* out_weight, const float* biases, float* routing, void* router_hidden,
                                   float* partial, float eps, int M, int C, int run_head, hipStream_t stream) {
  if (M <= 0) return hipSuccess;
  if (M > SPLIT_MAX_ROWS) return hipErrorInvalidValue;
  auto bf = [](const void* p) { return reinterpret_cast<const uint16_t*>(p); };
  SplitArgs sa{};
  sa.a.hidden = bf(hidden);
  sa.a.states = bf(states);
  sa.a.scale = bf(scale);
  sa.a.norm = bf(norm);
  sa.a.b1 = bf(fc1_bias);
  sa.a.b2 = bf(fc2_bias);
  sa.a.wo = bf(out_weight);
  sa.a.bias = biases;
  sa.a.routing = routing;
  sa.a.router_hidden = reinterpret_cast<uint16_t*>(router_hidden);
  sa.a.eps = eps;
  sa.a.M = M;
  sa.a.C = C;
  sa.w1 = bf(fc1);
  sa.w2 = bf(fc2);
  sa.partial = partial;
  router_tail_split_kernel<<<SPLITS, SPLIT_THREADS, 0, stream>>>(sa);
  // Without run_head the head runs in the consumer's kernel (moe_skinny.hip stage 1), routing unwritten here
  if (run_head) router_tail_head_kernel<<<1, SPLIT_THREADS, 0, stream>>>(sa);
  return hipGetLastError();
}

}  // extern "C"
