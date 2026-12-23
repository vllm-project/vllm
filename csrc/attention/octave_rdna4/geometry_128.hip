// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "glimmer.cuh"

template struct octave_rdna4::geometry::Dense<128>;

namespace octave_rdna4::geometry {

int launch_grouped_decode(float* out, float* partials, Activation query,
                          PagedCache cache, const int32_t* table,
                          int64_t stride, const int32_t* map,
                          const int32_t* lengths, const uint32_t* signs,
                          int tokens, int requests, int splits, float scale,
                          int dtype, hipStream_t stream) {
  constexpr int heads = glimmer::Heads;
  auto launch = [&]<class T>() {
    auto* rotated = reinterpret_cast<_Float16*>(out);
    glimmer::rotate_queries<T>
        <<<tokens * 8, 128, 0, stream>>>(rotated, query, signs, scale);
    auto run = [&]<int Waves, bool Draft = false>() {
      constexpr int tile = Waves * (Draft ? 4 : 1);
      const dim3 grid((tokens + tile - 1) / tile, cache.heads, splits);
      glimmer::verify<Waves, Draft><<<grid, Waves * 32, 0, stream>>>(
          partials, reinterpret_cast<H8*>(rotated), cache, table, stride, map,
          lengths, tokens, scale);
    };
    const bool direct = !cache.non_causal_lens && tokens < 8LL * requests;
    // Prefer 16-position tiles when the grid fills a multiple of 32
    // workgroups on gfx1201. Narrower tiles avoid underfilled tails.
    const int64_t blocks = int64_t(requests) * cache.heads * splits;
    if (cache.non_causal_lens)
      run.template operator()<4, true>();
    else if (direct)
      run.template operator()<1>();
    else if (tokens == 16LL * requests && blocks % 32 == 0)
      run.template operator()<16>();
    else
      run.template operator()<8>();
    const int waves = std::min(8, (splits + 3) / 4);
    int bytes = waves > 1 ? waves * (glimmer::Head + 2) * sizeof(float) : 0;
    glimmer::finish_decode<T><<<tokens * heads, waves * 32, bytes, stream>>>(
        out, partials, splits, query, cache, table, stride, map, lengths, signs,
        scale, direct);
  };
  if (dtype)
    launch.template operator()<hip_bfloat16>();
  else
    launch.template operator()<__half>();
  return hipGetLastError();
}

int launch_tiled_prefill(float* out, _Float16* tiles, Activation query,
                         Activation key, Activation value, PagedCache cache,
                         const int32_t* table, int64_t stride,
                         const int32_t* starts, const int32_t* lengths,
                         const uint32_t* signs, int requests, int tokens,
                         int buffers, int capacity, float scale, int dtype,
                         hipStream_t stream) {
  auto* data = reinterpret_cast<H8*>(tiles);
  auto launch = [&]<class T>() {
    // Bound transient storage independently of the number of prompts.
    for (int first = 0; first < requests; first += buffers) {
      const int active = std::min(buffers, requests - first);
      glimmer::expand<T><<<dim3(capacity / 16, 2, active), 256, 0, stream>>>(
          data, key, value, cache, table, stride, starts, lengths, signs,
          capacity, first);
      auto run = [&]<int Waves>() {
        int blocks = (tokens + Waves - 1) / Waves + (requests > 1 ? active : 0);
        glimmer::prefill<T, Waves><<<dim3(blocks, 2), Waves * 32, 0, stream>>>(
            out, query, data, starts, lengths, requests, capacity, cache.window,
            first, active, tokens, scale);
      };
      if (cache.window || tokens <= 128)
        run.template operator()<4>();
      else
        run.template operator()<8>();
    }
    glimmer::finish_prefill<T><<<tokens * 8, 128, 0, stream>>>(
        out, query, key, value, cache, table, stride, starts, lengths, requests,
        signs, scale);
  };
  if (dtype)
    launch.template operator()<hip_bfloat16>();
  else
    launch.template operator()<__half>();
  return hipGetLastError();
}
}  // namespace octave_rdna4::geometry
