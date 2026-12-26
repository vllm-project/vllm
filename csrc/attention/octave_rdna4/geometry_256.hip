// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "geometry.hip"

template struct octave_rdna4::geometry::Dense<256>;

namespace {
// One wave owns a complete shadow row while holding its entry lock. A
// collision evicts a whole row; the tag makes readers fall back to packed KV.
template <class T>
__global__ __launch_bounds__(32) void window_store(
    Activation key, Activation value, const int64_t* slots,
    const int32_t* positions, Shadow recent, Shadow sinks, int heads) {
  const int token = blockIdx.x, lane = threadIdx.x;
  const int64_t slot = slots[token];
  if (slot < 0) return;
  auto put = [&](Shadow table) {
    const int entry = slot & (table.entries - 1);
    if (lane == 0) {
      while (atomicCAS(table.locks + entry, 0, 1) != 0) {
      }
      atomicExch(table.tags + entry, -1);
    }
    __threadfence();
    for (int head = 0; head < heads; ++head) {
      T* row = static_cast<T*>(table.data) +
               (int64_t(entry) * heads + head) * (2 * LD);
      const T* k = static_cast<const T*>(key.data) + token * key.token_stride +
                   head * key.head_stride;
      const T* v = static_cast<const T*>(value.data) +
                   token * value.token_stride + head * value.head_stride;
      for (int d = lane; d < LD; d += 32) {
        row[d] = k[d];
        row[LD + d] = v[d];
      }
    }
    __threadfence();
    if (lane == 0) {
      atomicExch(table.tags + entry, int(slot));
      __threadfence();
      atomicExch(table.locks + entry, 0);
    }
  };
  put(recent);
  if (positions[token] >= 0 && positions[token] < 4) put(sinks);
}

// QSA selects logical positions, including holes. Exact recent/sink hits
// share one online softmax with packed KV; an evicted tag uses packed KV.
template <class F, class T>
__device__ __forceinline__ void sparse_row(
    float* out, float* partial, Activation query, PagedCache cache,
    const int32_t* table, int64_t table_stride, int columns, int requests,
    int pages, const int32_t* mapping, const int32_t* indices,
    int64_t index_stride, int topk, const uint32_t* sgn,
    const int32_t* positions, Shadow recent, Shadow sinks, int heads,
    float scale, int q, int head, int split, int splits, int lane) {
  const int req = mapping[q], kv = head / (heads / cache.heads),
            width = (topk + splits - 1) / splits, begin = split * width,
            end = min(topk, begin + width);
  float qr[F::VL], qt[F::VL], packed[F::VL] = {}, raw[F::VL] = {};
  float m = -INFINITY, mass = 0;
  load<F, T>(qr, query, q, head, lane);
#pragma unroll
  for (int i = 0; i < F::VL; ++i) qt[i] = qr[i];
  signs<F>(qt, sgn, lane);
  transform<F, F::compact>(qt, lane);
  if (req >= 0 && req < requests) {
    for (int index = begin; index < end; ++index) {
      const int pos = indices[int64_t(q) * index_stride + index];
      if (pos < 0 || pos / cache.page_size >= columns) continue;
      const int page =
          table[int64_t(req) * table_stride + pos / cache.page_size];
      if (page < 0 || page >= pages) continue;
      const int slot_id = page * cache.page_size + pos % cache.page_size;
      const uint8_t* slot = cache.at(page, kv, pos % cache.page_size);
      const T* exact = nullptr;
      if (positions && positions[q] >= pos) {
        const int r = slot_id & (recent.entries - 1),
                  s = slot_id & (sinks.entries - 1);
        if (positions[q] - pos < 64 && recent.tags[r] == slot_id)
          exact = static_cast<const T*>(recent.data) +
                  (int64_t(r) * cache.heads + kv) * (2 * LD);
        else if (pos < 4 && sinks.tags[s] == slot_id)
          exact = static_cast<const T*>(sinks.data) +
                  (int64_t(s) * cache.heads + kv) * (2 * LD);
      }
      float dot = 0;
#pragma unroll
      for (int i = 0; i < F::VL; ++i) {
        const int d = lane + 32 * i, logical = F::logical(d);
        const float k = exact ? (logical >= 0 ? float(exact[logical]) : 0.f)
                              : kval<F>(slot, d);
        dot = fmaf(exact ? qr[i] : qt[i], k, dot);
      }
      const float score = sum(dot) * scale, nm = fmaxf(m, score),
                  rescale = mass > 0 ? __expf(m - nm) : 0.f,
                  weight = __expf(score - nm);
      mass = fmaf(mass, rescale, weight);
      m = nm;
#pragma unroll
      for (int i = 0; i < F::VL; ++i) {
        const int d = lane + 32 * i, logical = F::logical(d);
        packed[i] *= rescale;
        raw[i] *= rescale;
        if (exact) {
          if (logical >= 0)
            raw[i] = fmaf(weight, float(exact[LD + logical]), raw[i]);
        } else
          packed[i] = fmaf(weight, vval<F>(slot, d), packed[i]);
      }
    }
  }
  transform<F, F::VWhole>(packed, lane);
  signs<F>(packed, sgn, lane);
  float* dst =
      splits == 1
          ? out + (int64_t(q) * heads + head) * LD
          : partial + ((int64_t(q) * heads + head) * splits + split) * Partial;
#pragma unroll
  for (int i = 0; i < F::VL; ++i) {
    const int logical = F::logical(lane + 32 * i);
    if (logical >= 0)
      dst[logical] = (packed[i] + raw[i]) *
                     (splits == 1 ? (mass > 0 ? 1.f / mass : 0.f) : 1.f);
  }
  if (splits > 1 && lane == 0) {
    dst[LD] = m;
    dst[LD + 1] = mass;
  }
}

template <class F, class T>
__global__ __launch_bounds__(32) void sparse(
    float* out, float* partial, Activation query, PagedCache cache,
    const int32_t* table, int64_t table_stride, int columns, int requests,
    int pages, const int32_t* mapping, const int32_t* indices,
    int64_t index_stride, int topk, const uint32_t* sgn,
    const int32_t* positions, Shadow recent, Shadow sinks, int heads,
    float scale, bool repair) {
  const int64_t row = int64_t(blockIdx.x) * heads + blockIdx.y;
  const float* dst = gridDim.z == 1
                         ? out + row * LD
                         : partial + (row * gridDim.z + blockIdx.z) * Partial;
  if (repair && __builtin_isfinite(dst[0])) return;
  sparse_row<F, T>(out, partial, query, cache, table, table_stride, columns,
                   requests, pages, mapping, indices, index_stride, topk, sgn,
                   positions, recent, sinks, heads, scale, blockIdx.x,
                   blockIdx.y, blockIdx.z, gridDim.z, threadIdx.x);
}
// A sparse row's selected slots are shared by every query head of a KV head.
// Keep the QK/PV accumulators and softmax in FP32, and stage one FP16 tile.
template <class F, class T>
__global__ __launch_bounds__(128) void sparse_wmma(
    float* out, float* partial, Activation query, PagedCache cache,
    const int32_t* table, int64_t table_stride, int columns, int requests,
    int pages, const int32_t* mapping, const int32_t* indices,
    int64_t index_stride, int topk, const uint32_t* sgn,
    const int32_t* positions, Shadow recent, Shadow sinks, int heads,
    float scale) {
  static_assert(F::D == 256 && F::Waves == 4 && F::Tile == 16);
  __shared__ Shared<F> s;
  // A wave can stage KV while another wave still reads the query vote.
  __shared__ int live_cols[16], query_unsafe[4], kv_unsafe[4];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid / 32,
            col = lane & 15, half = lane / 16;
  const int q = blockIdx.x, kv = blockIdx.y, split = blockIdx.z,
            splits = gridDim.z, group = heads / cache.heads;
  const int req = mapping[q], width = (topk + splits - 1) / splits,
            begin = split * width, end = min(topk, begin + width);
  // The following scalar launch repairs marked rows. Inlining sparse_row
  // here keeps both algorithms' cache metadata live and spills SGPRs on 7.2.
  auto mark = [&](int h) {
    const int64_t row = int64_t(q) * heads + kv * group + h;
    float* dst = splits == 1 ? out + row * LD
                             : partial + (row * splits + split) * Partial;
    if (lane == 0) dst[0] = __builtin_nanf("");
  };
  auto fallback = [&] {
    for (int h = wave; h < group; h += 4) mark(h);
  };
  if (req < 0 || req >= requests || begin >= end) {
    fallback();
    return;
  }
  const int qpos = positions ? positions[q] : -1;
  bool q_safe = true;
  for (int h = wave; h < 16; h += 4) {
    float x[F::VL] = {};
    if (h < group) load<F, T>(x, query, q, kv * group + h, lane);
#pragma unroll
    for (int i = 0; i < F::VL; ++i) q_safe &= fabsf(x[i]) * fabsf(scale) <= 2.f;
    signs<F>(x, sgn, lane);
    transform<F, F::compact>(x, lane);
#pragma unroll
    for (int i = 0; i < F::VL; ++i) {
      q_safe &= fabsf(x[i]) * fabsf(scale) <= 2.f && fabsf(x[i]) <= 65504.f;
      s.data.input.q[h][lane + 32 * i] = (_Float16)x[i];
    }
  }
  const bool all_q_safe = __all(q_safe);
  if (lane == 0) query_unsafe[wave] = !all_q_safe;
  matrix_lds_barrier();
  if (query_unsafe[0] | query_unsafe[1] | query_unsafe[2] | query_unsafe[3]) {
    fallback();
    return;
  }

  F8 accum[4] = {}, running_mass = {}, running_max;
#pragma unroll
  for (int e = 0; e < 8; ++e) running_max[e] = -INFINITY;
  const int32_t* row = indices + int64_t(q) * index_stride;
  const int32_t* pages_for_request = table + int64_t(req) * table_stride;
  for (int base = begin; base < end; base += 16) {
    bool kv_safe = true;
    for (int t = wave; t < 16; t += 4) {
      const int pos = base + t < end ? row[base + t] : -1;
      int page = -1, offset = 0;
      if (pos >= 0) {
        const int logical_page = pos / cache.page_size;
        offset = pos - logical_page * cache.page_size;
        if (logical_page < columns) page = pages_for_request[logical_page];
      }
      const bool live = page >= 0 && page < pages;
      if (lane == 0) live_cols[t] = live;
      float k[F::VL] = {}, v[F::VL] = {};
      if (live) {
        const int slot_id = page * cache.page_size + offset;
        const T* exact = nullptr;
        if (qpos >= pos) {
          const int r = slot_id & (recent.entries - 1),
                    h = slot_id & (sinks.entries - 1);
          if (qpos - pos < 64 && recent.tags[r] == slot_id)
            exact = static_cast<const T*>(recent.data) +
                    (int64_t(r) * cache.heads + kv) * (2 * LD);
          else if (pos < 4 && sinks.tags[h] == slot_id)
            exact = static_cast<const T*>(sinks.data) +
                    (int64_t(h) * cache.heads + kv) * (2 * LD);
        }
        if (exact) {
#pragma unroll
          for (int i = 0; i < F::VL; ++i) {
            const int d = lane + 32 * i;
            k[i] = float(exact[d]);
            v[i] = float(exact[LD + d]);
          }
          signs<F>(k, sgn, lane);
          transform<F, F::compact>(k, lane);
          signs<F>(v, sgn, lane);
          transform<F, F::VWhole>(v, lane);
        } else {
          const uint8_t* slot = cache.at(page, kv, offset);
#pragma unroll
          for (int i = 0; i < F::VL; ++i) {
            const int d = lane + 32 * i;
            k[i] = kval<F>(slot, d);
            v[i] = vval<F>(slot, d);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < F::VL; ++i) {
        kv_safe &= fabsf(k[i]) <= 65504.f && fabsf(v[i]) <= 65504.f;
        s.data.input.k[t][lane + 32 * i] = (_Float16)k[i];
        s.data.input.v[lane + 32 * i][t] = (_Float16)v[i];
      }
    }
    const bool all_kv_safe = __all(kv_safe);
    if (lane == 0) kv_unsafe[wave] = !all_kv_safe;
    matrix_lds_barrier();
    if (kv_unsafe[0] | kv_unsafe[1] | kv_unsafe[2] | kv_unsafe[3]) {
      fallback();
      return;
    }
    F8 score = {};
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const int dim = wave * 16 + 64 * d + half * 8;
      H8 a = *reinterpret_cast<const H8*>(&s.data.input.q[col][dim]);
      H8 b = *reinterpret_cast<const H8*>(&s.data.input.k[col][dim]);
      score = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, score);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) s.partial[wave][half * 8 + e][col] = score[e];
    matrix_lds_barrier();
    if (wave == 0) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int h = half * 8 + e;
        const bool live = h < group && live_cols[col];
        const float score_total =
            (score[e] + s.partial[1][h][col] + s.partial[2][h][col] +
             s.partial[3][h][col]) *
            scale;
        const float x = live ? score_total : -INFINITY;
        float m = x;
#pragma unroll
        for (int d = 8; d; d >>= 1) m = fmaxf(m, sx(m, d));
        const float nm = fmaxf(running_max[e], m);
        const float rs =
            running_mass[e] > 0 ? __expf(running_max[e] - nm) : 0.f;
        const float p = live ? __expf(x - nm) : 0.f;
        float sum_p = p;
#pragma unroll
        for (int d = 8; d; d >>= 1) sum_p += sx(sum_p, d);
        running_max[e] = nm;
        running_mass[e] = fmaf(running_mass[e], rs, sum_p);
        s.prob[h][col] = (_Float16)p;
        if (col == 0) {
          s.rs[h] = rs;
          s.mx[h] = nm;
          s.mass[h] = running_mass[e];
        }
      }
    }
    matrix_lds_barrier();
    const H8 p = *reinterpret_cast<const H8*>(&s.prob[col][half * 8]);
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      const int dim = wave * 64 + d * 16 + col;
      const H8 v = *reinterpret_cast<const H8*>(&s.data.input.v[dim][half * 8]);
#pragma unroll
      for (int e = 0; e < 8; ++e) accum[d][e] *= s.rs[half * 8 + e];
      accum[d] =
          __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(p, v, accum[d]);
    }
    matrix_lds_barrier();
  }
#pragma unroll
  for (int d = 0; d < 4; ++d)
#pragma unroll
    for (int e = 0; e < 8; ++e)
      s.data.output[half * 8 + e][wave * 64 + d * 16 + col] = accum[d][e];
  matrix_lds_barrier();
  for (int h = wave; h < group; h += 4) {
    float v[F::VL];
#pragma unroll
    for (int i = 0; i < F::VL; ++i) v[i] = s.data.output[h][lane + 32 * i];
    transform<F, F::VWhole>(v, lane);
    signs<F>(v, sgn, lane);
    const float mass = s.mass[h];
    const float inv = mass > 0 ? 1.f / mass : 0.f;
    float largest = 0.f;
    bool finite = __builtin_isfinite(mass);
#pragma unroll
    for (int i = 0; i < F::VL; ++i) {
      finite &= __builtin_isfinite(v[i]);
      largest = fmaxf(largest, fabsf(v[i] * inv));
    }
    if (!__all(finite) || (mass > 0 && maximum(largest) < 1.e-4f)) {
      mark(h);
      continue;
    }
    const int64_t output_row = int64_t(q) * heads + kv * group + h;
    float* dst = splits == 1
                     ? out + output_row * LD
                     : partial + (output_row * splits + split) * Partial;
#pragma unroll
    for (int i = 0; i < F::VL; ++i)
      dst[lane + 32 * i] = v[i] * (splits == 1 ? inv : 1.f);
    if (splits > 1 && lane == 0) {
      dst[LD] = s.mx[h];
      dst[LD + 1] = mass;
    }
  }
}
}  // namespace

int octave_rdna4::geometry::launch_window_store(
    Activation key, Activation value, const int64_t* slots,
    const int32_t* positions, Shadow recent, Shadow sinks, int tokens,
    int heads, int dtype, hipStream_t stream) {
  if (tokens == 0) return hipSuccess;
  if (dtype == 0)
    window_store<__half><<<tokens, 32, 0, stream>>>(
        key, value, slots, positions, recent, sinks, heads);
  else if (dtype == 1)
    window_store<hip_bfloat16><<<tokens, 32, 0, stream>>>(
        key, value, slots, positions, recent, sinks, heads);
  else
    return hipErrorInvalidValue;
  return hipGetLastError();
}

int octave_rdna4::geometry::launch_decode_sparse(
    float* out, float* partial, Activation q, PagedCache cache,
    const int32_t* table, int64_t table_stride, int columns, int requests,
    int pages, const int32_t* mapping, const int32_t* indices,
    int64_t index_stride, int topk, const uint32_t* sgn,
    const int32_t* positions, Shadow recent, Shadow sinks, int tokens,
    int heads, int splits, float scale, int dtype, int format,
    hipStream_t stream) {
  if (tokens == 0) return hipSuccess;
  const int group = heads / cache.heads;
  const bool use_wmma = group >= 8 && group <= 16;
  int rc = dispatch(dtype, format, [&](auto t, auto f) {
    if (use_wmma)
      sparse_wmma<decltype(f), decltype(t)>
          <<<dim3(tokens, cache.heads, splits), 128, 0, stream>>>(
              out, partial, q, cache, table, table_stride, columns, requests,
              pages, mapping, indices, index_stride, topk, sgn, positions,
              recent, sinks, heads, scale);
    sparse<decltype(f), decltype(t)>
        <<<dim3(tokens, heads, splits), 32, 0, stream>>>(
            out, partial, q, cache, table, table_stride, columns, requests,
            pages, mapping, indices, index_stride, topk, sgn, positions, recent,
            sinks, heads, scale, use_wmma);
  });
  if (rc != hipSuccess || splits == 1) return rc;
  launch_merge(out, partial, tokens, heads, splits, stream);
  return hipGetLastError();
}
