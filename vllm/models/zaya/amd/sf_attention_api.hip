// C launch API of sf_attention.hip, loaded with ctypes by sf_attention.py
// (which checks shapes, dtypes and strides); returns the launch's hipError_t.
#include "sf_attention.hip"

namespace {

constexpr float L2E = 1.442695041f;

// Fold each canvas row's 2 x splits partials (log2-domain LSE) into BF16 output: one block per row, 8 heads x 32
// lanes, a lane owns 4 dims; eight streams w fold slots w + 8 i, rescaled to the batch max, then merge in order.
// Up to 8 slots (the common short-context plan) issue every load up front.
template <int NI>
__device__ __forceinline__ void combine_small(const float* __restrict__ L, const bf16* __restrict__ P, int nslots,
                                              float (&sm)[8], float (&sd)[8], float (&s0)[8], float (&s1)[8],
                                              float (&s2)[8], float (&s3)[8]) {
  constexpr int D = 128;
  float l[8 * NI];
  uint2 bits[8 * NI];
#pragma unroll
  for (int j = 0; j < 8 * NI; ++j) {
    l[j] = j < nslots ? L[j] : -__builtin_inff();
    bits[j] = *reinterpret_cast<const uint2*>(P + (size_t)min(j, nslots - 1) * D);
  }
  // k8's loop shape for one 64-slot batch (per stream: batch max and rescale, then its slots i ascending).
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    float mb = sm[w];
#pragma unroll
    for (int i = 0; i < 8; ++i) mb = fmaxf(mb, i < NI ? l[w + 8 * i] : -__builtin_inff());
    const float resc = (sm[w] > -1e29f) ? exp2f(sm[w] - mb) : 0.f;
    sd[w] *= resc; s0[w] *= resc; s1[w] *= resc; s2[w] *= resc; s3[w] *= resc; sm[w] = mb;
#pragma unroll
    for (int i = 0; i < NI; ++i) {
      const int j = w + 8 * i;
      const bool live = l[j] != -__builtin_inff();
      const uint2 bv = bits[j];
      const float px = live ? __uint_as_float(bv.x << 16) : 0.f, py = live ? __uint_as_float(bv.x & 0xffff0000u) : 0.f;
      const float pz = live ? __uint_as_float(bv.y << 16) : 0.f, pw = live ? __uint_as_float(bv.y & 0xffff0000u) : 0.f;
      const float wgt = live ? exp2f(l[j] - sm[w]) : 0.f;
      sd[w] += wgt; s0[w] += wgt * px; s1[w] += wgt * py; s2[w] += wgt * pz; s3[w] += wgt * pw;
    }
  }
}

__global__ void __launch_bounds__(256) combine_splits(const bf16* __restrict__ partial, const float* __restrict__ lse,
                                  bf16* __restrict__ output, bf16* __restrict__ output_m,
                                  int num_slots, int sq, int sqw, int vl, const int* __restrict__ pool_counts) {
  constexpr int D = 128;
  constexpr int H = 8;
  const int slot_capacity = num_slots;
  const int lane32 = threadIdx.x & 31, h = threadIdx.x >> 5;
  const int row = blockIdx.x, r = row / sq, q = row % sq;
  const size_t row_head = (size_t)(r * sqw + q) * H + h;
  const int nslots = 2 * pool_counts[r];
  const float* L = lse + row_head * slot_capacity;
  const bf16* P = partial + row_head * slot_capacity * D + lane32 * 4;
  float sm[8], sd[8], s0[8], s1[8], s2[8], s3[8];
#pragma unroll
  for (int w = 0; w < 8; ++w) { sm[w] = -1e30f; sd[w] = 0.f; s0[w] = 0.f; s1[w] = 0.f; s2[w] = 0.f; s3[w] = 0.f; }
  if (nslots <= 8) combine_small<1>(L, P, nslots, sm, sd, s0, s1, s2, s3);
  else {
    for (int b0 = 0; b0 < nslots; b0 += 64) {
      float l[64];
#pragma unroll
      for (int j = 0; j < 64; ++j) l[j] = b0 + j < nslots ? L[b0 + j] : -__builtin_inff();
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        if (b0 + 32 * half >= nslots) break;
        uint2 bits[32];
#pragma unroll
        for (int j = 0; j < 32; ++j) {
          const int sl = b0 + 32 * half + j;
          bits[j] = sl < nslots ? *reinterpret_cast<const uint2*>(P + (size_t)sl * D) : make_uint2(0u, 0u);
        }
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          if (half == 0) {
            float mb = sm[w];
#pragma unroll
            for (int i = 0; i < 8; ++i) mb = fmaxf(mb, l[w + 8 * i]);
            const float resc = (sm[w] > -1e29f) ? exp2f(sm[w] - mb) : 0.f;
            sd[w] *= resc; s0[w] *= resc; s1[w] *= resc; s2[w] *= resc; s3[w] *= resc; sm[w] = mb;
          }
#pragma unroll
          for (int i = 4 * half; i < 4 * half + 4; ++i) {
            const int j = w + 8 * i;
            const bool live = l[j] != -__builtin_inff();
            const uint2 bv = bits[j - 32 * half];
            const float px = live ? __uint_as_float(bv.x << 16) : 0.f, py = live ? __uint_as_float(bv.x & 0xffff0000u) : 0.f;
            const float pz = live ? __uint_as_float(bv.y << 16) : 0.f, pw = live ? __uint_as_float(bv.y & 0xffff0000u) : 0.f;
            const float wgt = live ? exp2f(l[j] - sm[w]) : 0.f;
            sd[w] += wgt; s0[w] += wgt * px; s1[w] += wgt * py; s2[w] += wgt * pz; s3[w] += wgt * pw;
          }
        }
      }
    }
  }
  float mm = -1e30f;
#pragma unroll
  for (int w = 0; w < 8; ++w) mm = fmaxf(mm, sm[w]);
  float dd = 0.f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const float sc = (sm[w] > -1e29f) ? exp2f(sm[w] - mm) : 0.f;
    dd += sc * sd[w];
    o0 += sc * s0[w]; o1 += sc * s1[w]; o2 += sc * s2[w]; o3 += sc * s3[w];
  }
  const float inv = dd > 0.f ? 1.f / dd : 0.f;
  bf16* dst = (q < vl ? output + ((size_t)(r * vl + q) * H + h) * D : output_m + ((size_t)(r * (sq - vl) + q - vl) * H + h) * D) + lane32 * 4;
  dst[0] = (bf16)(o0 * inv); dst[1] = (bf16)(o1 * inv); dst[2] = (bf16)(o2 * inv); dst[3] = (bf16)(o3 * inv);
}

// combine_splits for small batches (at most WIDE_COMBINE_MAX_REQS requests): one workgroup per (row, head) instead
// of one per row, the head's split slots spread over its 8 warps (slot j to warp j % 8) and merged through LDS, so a
// single request's 24 rows x 8 heads fill 192 workgroups rather than 24. Same base-2 online softmax merge. Below 32
// requests the plan gives a request more than 4 splits (past combine_small's 8 slots), where this kernel beats
// combine_splits; from 32 requests combine_splits wins.
constexpr int WIDE_COMBINE_MAX_REQS = 31;

__global__ void __launch_bounds__(256) combine_splits_wide(const bf16* __restrict__ partial, const float* __restrict__ lse,
                                       bf16* __restrict__ output, bf16* __restrict__ output_m,
                                       int num_slots, int sq, int sqw, int vl, const int* __restrict__ pool_counts) {
  constexpr int D = 128;
  constexpr int H = 8;
  const int lane32 = threadIdx.x & 31, g = threadIdx.x >> 5;
  const int h = blockIdx.x % H, row = blockIdx.x / H, r = row / sq, q = row % sq;
  const size_t row_head = (size_t)(r * sqw + q) * H + h;
  const int nslots = 2 * pool_counts[r];
  const float* L = lse + row_head * num_slots;
  const bf16* P = partial + row_head * num_slots * D + lane32 * 4;
  float m = -1e30f, d = 0.f, s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
  for (int b0 = 0; b0 < nslots; b0 += 64) {  // warp g: slots b0 + g + 8 i, every load issued before the merge
    float l[8];
    uint2 bv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int sl = b0 + g + 8 * i;
      l[i] = sl < nslots ? L[sl] : -__builtin_inff();
      bv[i] = sl < nslots ? *reinterpret_cast<const uint2*>(P + (size_t)sl * D) : make_uint2(0u, 0u);
    }
    float mn = m;
#pragma unroll
    for (int i = 0; i < 8; ++i) mn = fmaxf(mn, l[i]);
    const float resc = (m > -1e29f) ? exp2f(m - mn) : 0.f;
    d *= resc; s0 *= resc; s1 *= resc; s2 *= resc; s3 *= resc; m = mn;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float wgt = l[i] == -__builtin_inff() ? 0.f : exp2f(l[i] - m);
      d += wgt;
      s0 += wgt * __uint_as_float(bv[i].x << 16); s1 += wgt * __uint_as_float(bv[i].x & 0xffff0000u);
      s2 += wgt * __uint_as_float(bv[i].y << 16); s3 += wgt * __uint_as_float(bv[i].y & 0xffff0000u);
    }
  }
  __shared__ float gm[8], gd[8];
  __shared__ float4 gs[8][32];
  if (lane32 == 0) { gm[g] = m; gd[g] = d; }
  gs[g][lane32] = make_float4(s0, s1, s2, s3);
  __syncthreads();
  if (g != 0) return;
  float mm = -1e30f;
#pragma unroll
  for (int w = 0; w < 8; ++w) mm = fmaxf(mm, gm[w]);
  float dd = 0.f, o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const float sc = (gm[w] > -1e29f) ? exp2f(gm[w] - mm) : 0.f;
    const float4 v = gs[w][lane32];
    dd += sc * gd[w]; o0 += sc * v.x; o1 += sc * v.y; o2 += sc * v.z; o3 += sc * v.w;
  }
  const float inv = dd > 0.f ? 1.f / dd : 0.f;
  bf16* dst = (q < vl ? output + ((size_t)(r * vl + q) * H + h) * D : output_m + ((size_t)(r * (sq - vl) + q - vl) * H + h) * D) + lane32 * 4;
  dst[0] = (bf16)(o0 * inv); dst[1] = (bf16)(o1 * inv); dst[2] = (bf16)(o2 * inv); dst[3] = (bf16)(o3 * inv);
}

}  // namespace

extern "C" {

// Whether a page table of `pages` 16-token pages fits the kernel's page
// staging at `num_splits` splits per request.
int zaya_sf_pages_fit(long pages, long num_splits) {
  return sf_pages::required_split_tiles(pages * 16, sf8::SQ, sf8::KN, num_splits) <=
         sf8::PAGE_SPLIT_TILES;
}

// Single-forward decode attention: per request, VL verify rows (causal) and SQ - VL canvas rows (the prefix through the
// first verify row, plus every canvas row) over the paged prefix plus this step's inline K/V. The split-KV work
// plan (pool_plan [num_slots, 2] / pool_counts [num_reqs]) comes from the Triton planner; partials fold in
// combine_splits. The paged cache is addressed in 16-token pages: page p of a request is page_table[r, p]
// ([num_reqs, pages]), and the K (V) row of token t of KV head h in that page is cache_k (cache_v) +
// page * page_stride + t * token_stride + h * head_stride. zero_row is 128 BF16 zeros (keys past a request's rows).
// Strides are in elements.
int zaya_sf_attention_forward(const void* query, const void* query_m, const void* cache_k, const void* cache_v,
                              int page_stride, int token_stride, int head_stride, const void* inline_k,
                              const void* inline_k_m, const void* inline_v, const void* inline_v_m,
                              const void* zero_row, const int* page_table, int pages, const int* prefix_lens,
                              void* partial, float* lse, void* output, void* output_m, int q_stride,
                              int qm_stride, int q_head_stride, int k_stride, int km_stride, int k_head_stride,
                              int v_stride, int vm_stride, int v_head_stride, float softmax_scale, int num_splits,
                              int sliding_window, int num_reqs, const int* pool_plan, int num_slots,
                              const int* pool_counts, hipStream_t stream) {
  static bool lds_attr_set = false;
  if (!lds_attr_set) {
    const hipError_t error = hipFuncSetAttribute(reinterpret_cast<const void*>(&sf_decode_v8),
                                                 hipFuncAttributeMaxDynamicSharedMemorySize, sf8::LDS_BYTES);
    if (error != hipSuccess) return error;
    lds_attr_set = true;
  }
  auto bf = [](const void* p) { return const_cast<bf16*>(reinterpret_cast<const bf16*>(p)); };
  sf_decode_v8<<<dim3((unsigned)num_slots, sf8::H / sf8::HPW), sf8::THREADS, sf8::LDS_BYTES,
                       stream>>>(
      bf(query), bf(query_m), bf(inline_k), bf(inline_k_m), bf(inline_v), bf(inline_v_m), bf(cache_k),
      bf(cache_v), bf(zero_row), page_table, prefix_lens, bf(partial), lse, pages, page_stride, token_stride,
      head_stride, q_stride, qm_stride, q_head_stride, k_stride, km_stride, k_head_stride, v_stride, vm_stride,
      v_head_stride, softmax_scale * L2E, num_splits, sliding_window, num_reqs, pool_plan, pool_counts);
  const bool wide = num_reqs <= WIDE_COMBINE_MAX_REQS;  // one workgroup per (row, head), else per row
  (wide ? combine_splits_wide : combine_splits)<<<(unsigned)(num_reqs * sf8::SQ * (wide ? 8 : 1)), 256, 0,
                                                 stream>>>(bf(partial), lse, bf(output), bf(output_m),
                                                           2 * num_splits, sf8::SQ, sf8::SQW, sf8::VL,
                                                           pool_counts);
  return hipGetLastError();
}

}  // extern "C"
