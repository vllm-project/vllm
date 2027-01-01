// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace gdn_ring {
using bf = __nv_bfloat16;
using I = int64_t;
// Slot strides are in elements. The caller supplies distinct non-padding
// slots, B=16, R>=B+8 and a cu_seqlens vector with lengths in [0,8].
// start and committed are read-only. Only the runner advances them after
// sampling. A padded request never changes the page.
struct Args {
  const bf *x, *a, *b;
  const float* a_log;
  const void* bias;
  float *state, *d, *k, *g;
  const int *start, *committed, *slot, *cu;
  bf* out;
  const bf* gate;
  const void* weight;
  I xs, as, bs, ss, ds, ks, gs, rs, cs, is, zs;
  int H, V, R, B, pad, bias16, w16;
  float scale, eps;
};
cudaError_t launch(const Args*, int, cudaStream_t);
}  // namespace gdn_ring
