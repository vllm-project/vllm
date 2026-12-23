// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "d128_wmma.cuh"

namespace octave_rdna4::geometry {
namespace {
namespace d128 {
template <class T>
__global__ void finish_prefill(float* out, Activation query, Activation key,
                               Activation value, PagedCache cache,
                               const int32_t* table, int64_t stride,
                               const int32_t* starts, const int32_t* lengths,
                               int requests, const uint32_t* sgn, float scale) {
  int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  float v[4];
  bool safe = rotate<T>(v, query, row, sgn, scale);
#pragma unroll
  for (int i = 0; i < 4; i++) v[i] = out[int64_t(row) * Head + lane + i * 32];
  if (!safe || !safe_output(v))
    scalar_row<Layout, T, true>(out, nullptr, query, key, value, cache, table,
                                stride, starts, lengths, requests, sgn, scale,
                                row / Heads, row % Heads, 0, Heads, 1, lane);
}

__device__ __forceinline__ int visible_start(int window, int prefix) {
  return window ? max(0, prefix + 1 - window) : 0;
}

// Stage the visible K/V once per attention call. Prefix rows are restored
// to their original basis so the live chunk can be copied without rotation.
// Packs of 16 keys are written directly in the two WMMA operand layouts.
template <class T>
__global__ __launch_bounds__(256) void expand(
    H8* data, Activation key, Activation value, PagedCache cache,
    const int32_t* table, int64_t stride, const int32_t* starts,
    const int32_t* lengths, const uint32_t* sgn, int capacity, int first_req) {
  const int req = first_req + blockIdx.z, kv = blockIdx.y;
  const int start = starts[req], chunk = starts[req + 1] - start;
  const int n = lengths[req], prefix = n - chunk;
  const int low = visible_start(cache.window, prefix);
  const int pos0 = low + 16 * blockIdx.x;
  if (chunk <= 0 || prefix < 0 || pos0 - low >= ((n - low + 31) / 32) * 32 ||
      n - low > capacity)
    return;
  const int tid = threadIdx.x, lane = tid % 32, wave = tid / 32;
  __shared__ alignas(16) _Float16 staged[2][16][Head + 8];
#pragma unroll
  for (int z = 0; z < 2; z++) {
    int t = wave + 8 * z, pos = pos0 + t;
    float k[4] = {}, v[4] = {};
    if (pos < prefix) {
      const int page = table[req * stride + pos / cache.page_size];
      const uint8_t* slot = cache.at(page, kv, pos % cache.page_size);
#pragma unroll
      for (int d = 0; d < 4; d++) {
        k[d] = kval<Layout>(slot, lane + d * 32);
        v[d] = vval<Layout>(slot, lane + d * 32);
      }
      transform<Layout, false>(k, lane);
      transform<Layout, true>(v, lane);
      signs<Layout>(k, sgn, lane);
      signs<Layout>(v, sgn, lane);
    } else if (pos < n) {
      load<Layout, T>(k, key, start + pos - prefix, kv, lane);
      load<Layout, T>(v, value, start + pos - prefix, kv, lane);
    }
#pragma unroll
    for (int d = 0; d < 4; d++) {
      staged[0][t][lane + d * 32] = (_Float16)k[d];
      staged[1][t][lane + d * 32] = (_Float16)v[d];
    }
  }
  matrix_lds_barrier();
  H8* ptr =
      data + ((int64_t(blockIdx.z) * 2 + kv) * capacity + 16 * blockIdx.x) * 32;
  const int dim = wave * 16 + lane % 16;
  H8 v;
#pragma unroll
  for (int i = 0; i < 8; i++) v[i] = staged[1][i + 8 * (lane / 16)][dim];
  ptr[tid] = *reinterpret_cast<const H8*>(
      &staged[0][lane % 16][wave * 16 + (lane / 16) * 8]);
  ptr[tid + 256] = v;
}

template <class T, int Waves>
__global__ __launch_bounds__(Waves * 32) void prefill(
    float* out, Activation query, const H8* data, const int32_t* starts,
    const int32_t* lengths, int requests, int capacity, int window,
    int first_req, int active, int tokens, float scale) {
  // A non-aligned request owns its first partial tile, and regular
  // tiles end at the next boundary. No query is computed twice.
  int base = blockIdx.x * Waves;
  int req, limit;
  if (base < tokens) {
    req = request_for(starts, requests, base);
    limit = starts[req + 1];
  } else {
    req = first_req + blockIdx.x - (tokens + Waves - 1) / Waves;
    base = starts[req];
    if (base % Waves == 0 || base == starts[req + 1]) return;
    limit = min(starts[req + 1], base + Waves - base % Waves);
  }
  if (req < first_req || req >= first_req + active) return;
  const int start = starts[req], n = lengths[req];
  const int prefix = n - (starts[req + 1] - start),
            low = visible_start(window, prefix);
  const int tid = threadIdx.x, lane = tid % 32, kv = blockIdx.y;
  const int wave = __builtin_amdgcn_readfirstlane(tid / 32);
  const int q = min(base + wave, limit - 1);
  const int head = kv * 16 + lane % 16, row = q * Heads + head;
  if (prefix < 0 || n - low > capacity) {
    if (base + wave < limit) {
      for (int d = lane / 16; d < Head; d += 2)
        out[int64_t(row) * Head + d] = __builtin_nanf("");
    }
    return;
  }
  const int end = prefix + q - start + 1 - low;
  const int begin = window ? max(0, end - window) : 0;
  const int qend = prefix + base - start + 1 - low;
  const int k0 = window ? max(0, qend - window) / 32 * 32 : 0;
  const int k1 = qend + min(Waves, limit - base) - 1;
  Wave state;
  const T* src = static_cast<const T*>(query.data) + q * query.token_stride +
                 head * query.head_stride;
#pragma unroll
  for (int i = 0; i < 8; i++) {
#pragma unroll
    for (int a = 0; a < 8; a++)
      state.query[i][a] = (_Float16)float(src[i * 16 + (lane / 16) * 8 + a]);
  }
  __shared__ H8 staged[1024];
  const H8* ptr = data + (int64_t(req - first_req) * 2 + kv) * capacity * 32;
  // A fixed trip count lets the compiler issue all tile loads before
  // waiting for the first one, without a per-lane bounds check.
  constexpr int Threads = Waves * 32;
  static_assert(1024 % Threads == 0);
  for (int pos = k0; pos < k1; pos += 32) {
#pragma unroll
    for (int i = 0; i < 1024; i += Threads)
      staged[tid + i] = ptr[pos * 32 + tid + i];
    matrix_lds_barrier();
    state.step<2, false>(staged, pos, begin, end, scale * Log2e);
    matrix_lds_barrier();
  }
  if (base + wave < limit) state.write<false>(out + int64_t(row) * Head);
}
}  // namespace d128
}  // namespace

template <int Waves>
int TiledPrefill<Waves>::launch(float* out, _Float16* tiles, Activation query,
                                Activation key, Activation value,
                                PagedCache cache, const int32_t* table,
                                int64_t stride, const int32_t* starts,
                                const int32_t* lengths, const uint32_t* signs,
                                int requests, int tokens, int buffers,
                                int capacity, float scale, int dtype,
                                hipStream_t stream) {
  auto* data = reinterpret_cast<H8*>(tiles);
  auto launch = [&]<class T>() {
    // Bound transient storage independently of the number of prompts.
    for (int first = 0; first < requests; first += buffers) {
      const int active = std::min(buffers, requests - first);
      d128::expand<T><<<dim3(capacity / 16, 2, active), 256, 0, stream>>>(
          data, key, value, cache, table, stride, starts, lengths, signs,
          capacity, first);
      int blocks = (tokens + Waves - 1) / Waves + (requests > 1 ? active : 0);
      d128::prefill<T, Waves><<<dim3(blocks, 2), Waves * 32, 0, stream>>>(
          out, query, data, starts, lengths, requests, capacity, cache.window,
          first, active, tokens, scale);
    }
    d128::finish_prefill<T><<<tokens * 8, 128, 0, stream>>>(
        out, query, key, value, cache, table, stride, starts, lengths, requests,
        signs, scale);
  };
  if (dtype)
    launch.template operator()<hip_bfloat16>();
  else
    launch.template operator()<__half>();
  return hipGetLastError();
}

template struct TiledPrefill<4>;
template struct TiledPrefill<8>;
}  // namespace octave_rdna4::geometry
