// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "d128_wmma.cuh"

namespace octave_rdna4::geometry {
namespace {
namespace d128 {
using B4 = signed char __attribute__((ext_vector_type(4)));
using H4 = _Float16 __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));

// A vector contains four low nibbles followed by four high nibbles.
__device__ __forceinline__ H4 dequantize_four(uint32_t codes, float scale) {
  const uint32_t index = codes & 0x07070707u;
  const uint32_t mask = ((codes >> 3) & 0x01010101u) * 0xffu;
  uint32_t r =
      (lower_centroids(index) & ~mask) | (upper_centroids(index) & mask);
  F4 f = __builtin_convertvector(__builtin_bit_cast(B4, r), F4);
  return __builtin_convertvector(f * scale, H4);
}

__device__ __forceinline__ H8 dequantize(uint32_t word, float scale) {
  H4 a = dequantize_four(word, scale);
  H4 b = dequantize_four(word >> 4, scale);
  return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7);
}

// The output is free until split merge, so it can hold all rotated Q.
template <class T>
__global__ void rotate_queries(_Float16* rotated, Activation query,
                               const uint32_t* signs_ptr, float scale) {
  int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  float v[4];
  bool safe = rotate<T>(v, query, row, signs_ptr, scale);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    rotated[row * Head + lane + 32 * i] =
        safe ? (_Float16)v[i] : (_Float16)__builtin_nanf("");
}

// Each wave reduces four splits at a time. Only the first wave needs to
// exchange results, normalize, and invert the V rotation.
struct Reduction {
  float values[4] = {};
  float maximum = -INFINITY, mass = 0.f;

  __device__ __forceinline__ void add(const float* src, int count, int lane) {
    constexpr int Stride = Head + 2;
    float next = maximum;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (i < count) next = fmaxf(next, src[i * Stride + Head]);
    float alpha = mass > 0.f ? __expf(maximum - next) : 0.f;
    mass *= alpha;
    maximum = next;
#pragma unroll
    for (int i = 0; i < 4; i++) values[i] *= alpha;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i >= count) break;
      const auto* p = src + i * Stride;
      const float l = p[Head + 1];
      const float w = l > 0.f ? __expf(p[Head] - next) : 0.f;
      mass = fmaf(w, l, mass);
#pragma unroll
      for (int j = 0; j < 4; j++)
        values[j] = fmaf(w, p[lane + 32 * j], values[j]);
    }
  }
};

// A captured single-token decode can reserve 256 splits for a long prefix.
// Limit the work on short prefixes without a host read or a graph change.
__device__ __forceinline__ int live_splits(int reserved, int length) {
  return min(reserved, max(64, (length + 127) / 128));
}

template <class T>
__global__ __launch_bounds__(256) void finish_decode(
    float* out, const float* partials, int splits, Activation query,
    PagedCache cache, const int32_t* table, int64_t stride, const int32_t* map,
    const int32_t* lengths, const uint32_t* sgn, float scale, bool direct) {
  constexpr int Stride = Head + 2;
  const int row = blockIdx.x, lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32, waves = blockDim.x / 32;
  const float* src = partials + int64_t(row) * splits * Stride;
  if (direct && splits > 64) splits = live_splits(splits, lengths[row / Heads]);
  Reduction r;
  for (int i = 4 * wave; i < splits; i += 4 * waves)
    r.add(src + i * Stride, splits - i, lane);
  if (waves > 1) {
    extern __shared__ float shared[];
    float* dst = shared + wave * Stride;
#pragma unroll
    for (int j = 0; j < 4; j++) dst[lane + 32 * j] = r.values[j];
    if (!lane) {
      dst[Head] = r.maximum;
      dst[Head + 1] = r.mass;
    }
    matrix_lds_barrier();
    if (wave) return;
    r = {};
    for (int i = 0; i < waves; i += 4)
      r.add(shared + i * Stride, waves - i, lane);
  }
  float inv = r.mass > 0.f ? 1.f / r.mass : 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) r.values[i] *= inv;
  transform<Layout, true>(r.values, lane);
  signs<Layout>(r.values, sgn, lane);
  if (!safe_output(r.values)) {
    scalar_row<Layout, T, false>(out, nullptr, query, {}, {}, cache, table,
                                 stride, map, lengths, 0, sgn, scale,
                                 row / Heads, row % Heads, 0, Heads, 1, lane);
    return;
  }
#pragma unroll
  for (int i = 0; i < 4; i++)
    out[int64_t(row) * Head + lane + 32 * i] = r.values[i];
}

// A causal wave covers one position. A bidirectional wave covers
// four. Small decode batches can use a single wave per workgroup.
template <int Waves, bool Bidirectional>
__device__ __forceinline__ void verify_range(
    float* partials, const H8* rotated, PagedCache cache, const int32_t* table,
    int64_t stride, int base, int count, int req, int initial, float scale) {
  constexpr int Group = Bidirectional ? 4 : 16;
  const int tid = threadIdx.x, lane = tid % 32;
  const int wave = __builtin_amdgcn_readfirstlane(tid / 32);
  const int kv = blockIdx.y;
  const int local = wave * (16 / Group) + (lane % 16) / Group;
  const int q = base + min(count - 1, local);
  const int row = q * Heads + kv * Group + lane % Group;
  bool valid = initial > 0;
  int first = cache.window ? max(0, initial - cache.window) : 0;
  int last = initial + count - 1;
  int length = initial + local;
  int lo = cache.window ? max(0, length - cache.window) : 0;
  int hi = length;
  if constexpr (Bidirectional) {
    if (valid) {
      const int end = cache.non_causal_lens[req];
      valid = end >= last;
      last = cache.window ? last + min(end - last, cache.window - 1) : end;
      hi = cache.window ? length + min(end - length, cache.window - 1) : end;
    }
  }
  constexpr bool Direct = Waves == 1;
  const int split = blockIdx.z;
  const int splits = Direct ? live_splits(gridDim.z, initial) : gridDim.z;
  if constexpr (Direct)
    if (split >= splits) return;
  // Split in units of whole tiles. A page contains an integral number
  // of tiles, so all lanes can use the same page lookup.
  const int tiles = valid ? (last + 15) / 16 - first / 16 : 0;
  const int begin = (first / 16 + tiles * split / splits) * 16;
  const int end = (first / 16 + tiles * (split + 1) / splits) * 16;
  lo = max(lo, begin);
  hi = min(hi, end);
  Wave state;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    const int x = Direct ? i + 8 * (lane / 16) : 2 * i + lane / 16;
    state.query[i] = rotated[row * 16 + x];
  }
  __shared__ H8 tile[Direct ? 256 : 512];
  auto* values = Direct ? tile : tile + 256;
  const int shift = __ffs(cache.page_size) - 1;
  if (begin < end) {
    // Overlap global reads with the previous WMMA steps. Each wave that
    // handles more keys has fewer registers available for prefetching.
    constexpr int Count = 16 / Waves;
    constexpr int Ahead = Waves >= 8 ? 2 : Waves / 4;
    struct Word {
      uint32_t codes;
      _Float16 scale;
    };
    struct Block {
      Word words[Count];
    };
    // A 16-wave block assigns eight waves each to K and V. Smaller
    // blocks load alternating K and V words in each lane.
    auto value_word = [=](int j) {
      return Waves == 16 ? wave >= 8 : j % 2 != 0;
    };
    auto position = [=](int j) {
      return Direct ? lane % 16 : (tid % 256) / 16 + (j / 2) * Waves * 2;
    };
    auto channel = [=](int j) {
      return Direct ? (lane / 16) * 8 + j / 2 : lane % 16;
    };
    auto read = [&](int pos) {
      Block block;
      const int page = table[req * stride + (pos >> shift)];
#pragma unroll
      for (int j = 0; j < Count; j++) {
        const int x = channel(j);
        int p = max(first, min(pos + position(j), last - 1));
        const auto* slot = cache.at(page, kv, p & (cache.page_size - 1));
        const auto* scales =
            reinterpret_cast<const _Float16*>(slot + Layout::SOff);
        const bool v = value_word(j);
        const auto* codes = slot + (v ? Layout::VOff : 0);
        block.words[j] = {reinterpret_cast<const uint32_t*>(codes)[x],
                          scales[v ? 2 : x / 8]};
      }
      return block;
    };
    Block pending[Ahead + 1];
#pragma unroll
    for (int i = 0; i < Ahead; i++)
      pending[i] = read(min(end - 16, begin + 16 * i));
    for (int pos = begin; pos < end; pos += 16) {
      pending[Ahead] = read(min(end - 16, pos + 16 * Ahead));
      if constexpr (Direct) __builtin_amdgcn_sched_barrier(0);
      F8 dot[1] = {};
#pragma unroll
      for (int j = 0; j < Count; j++) {
        const int t = position(j), x = channel(j);
        Word w = pending[0].words[j];
        H8 data = dequantize(w.codes, float(w.scale) / 64.f);
        // Swizzle the two operands so adjacent lanes read distinct
        // 16-byte vectors from different LDS banks in both WMMAs.
        if (value_word(j)) {
#pragma unroll
          for (int i = 0; i < 8; i++) {
            const int vector = x * 16 + ((i + 8 * (t / 8)) ^ x);
            reinterpret_cast<_Float16*>(values)[vector * 8 + t % 8] = data[i];
          }
        } else if constexpr (Direct) {
          dot[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
              data, state.query[j / 2], dot[0]);
        } else {
          tile[t * 16 + (x ^ t)] = data;
        }
      }
      matrix_lds_barrier();
#pragma unroll
      for (int i = 0; i < Ahead; i++) pending[i] = pending[i + 1];
      if constexpr (Direct)
        state.accumulate<1, true>(values, dot, pos, lo, hi, scale * Log2e);
      else if (wave * (16 / Group) < count)
        state.step<1, true>(tile, pos, lo, hi, scale * Log2e);
      matrix_lds_barrier();
    }
  }
  if (local < count)
    state.write<true>(partials +
                      (int64_t(row) * gridDim.z + split) * (Head + 2));
}

template <int Waves, bool Bidirectional>
__global__ __launch_bounds__(Waves * 32) void verify(
    float* partials, const H8* rotated, PagedCache cache, const int32_t* table,
    int64_t stride, const int32_t* map, const int32_t* lengths, int tokens,
    float scale) {
  constexpr int Queries = Waves * (Bidirectional ? 4 : 1);
  static_assert(Queries < 32, "Ballot must include a stop bit");
  int base = blockIdx.x * Queries;
  const int limit = min(tokens, base + Queries);
  // Consume each consecutive run separately. Every wave finds the same
  // boundary, including in a partially filled graph bucket. A zero-length
  // run produces empty partials without looking up a page or sequence.
  do {
    const int initial = lengths[base], req = map[base];
    int count = limit - base;
    if constexpr (Queries > 1) {
      const int i = threadIdx.x % 32;
      bool stop =
          i >= count || (initial > 0 ? map[base + i] != req ||
                                           lengths[base + i] != initial + i
                                     : lengths[base + i] > 0);
      count = __ffs(__builtin_amdgcn_ballot_w32(stop)) - 1;
    }
    verify_range<Waves, Bidirectional>(partials, rotated, cache, table, stride,
                                       base, count, req, initial, scale);
    base += count;
  } while (Queries > 1 && base < limit);
}

}  // namespace d128
}  // namespace

template <int Waves, bool Bidirectional>
int GroupedDecode<Waves, Bidirectional>::launch(
    float* out, float* partials, Activation query, PagedCache cache,
    const int32_t* table, int64_t stride, const int32_t* map,
    const int32_t* lengths, const uint32_t* signs, int tokens, int splits,
    float scale, int dtype, hipStream_t stream) {
  constexpr int heads = d128::Heads;
  auto launch = [&]<class T>() {
    auto* rotated = reinterpret_cast<_Float16*>(out);
    d128::rotate_queries<T>
        <<<tokens * 8, 128, 0, stream>>>(rotated, query, signs, scale);
    constexpr int tile = Waves * (Bidirectional ? 4 : 1);
    const dim3 grid((tokens + tile - 1) / tile, cache.heads, splits);
    d128::verify<Waves, Bidirectional><<<grid, Waves * 32, 0, stream>>>(
        partials, reinterpret_cast<H8*>(rotated), cache, table, stride, map,
        lengths, tokens, scale);
    const int waves = std::min(8, (splits + 3) / 4);
    int bytes = waves > 1 ? waves * (d128::Head + 2) * sizeof(float) : 0;
    d128::finish_decode<T><<<tokens * heads, waves * 32, bytes, stream>>>(
        out, partials, splits, query, cache, table, stride, map, lengths, signs,
        scale, Waves == 1);
  };
  if (dtype)
    launch.template operator()<hip_bfloat16>();
  else
    launch.template operator()<__half>();
  return hipGetLastError();
}

template struct GroupedDecode<1>;
template struct GroupedDecode<8>;
template struct GroupedDecode<16>;
template struct GroupedDecode<4, true>;
}  // namespace octave_rdna4::geometry
