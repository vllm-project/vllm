// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// The DSpark drafter's 8 Markov draws on 8 GPUs, for one group of 8 requests
// after the other. A request's draft token t is the argmax over the vocabulary:
//   base[t] + w2 @ w1[token t-1] + temperature * Gumbel noise.
//
// Each CTA keeps its 256 rows of w2 in registers for all tokens and groups.
// mma.sync multiplies them with a group at once; FMAs, for up to
// FMA_REQUESTS requests, with one request at a time. Per token, a group shares
// one exchange, where warp q handles its request q: the best entry goes warp ->
// cluster (st.async to CTA 0) -> all GPUs (multicast, one word per cluster),
// and every CTA takes the maximum of all words.
//
// All GPUs must run the kernel for the same steps, since each waits for the
// others' words. The launch is cooperative because the CTAs wait for each
// other.
//
// A word holds its call's tag and its payload in one 64-bit store, so a reader
// that sees the tag has the payload. The next call reuses the slots: a GPU gets
// there only after every cluster's last word, which that cluster sends after
// reading the earlier ones, and writes the last slot only after all GPUs' words
// of that next call. Calls are counted per request slot, because a call only
// writes the slots of its own requests. So a slot holds either this call's word
// or the one from the last call that used it, and the 14-bit tag may wrap.
#include "../torch_utils.h"

#include <cuda_runtime.h>
#include <stdint.h>

#define DEVI __device__ __forceinline__

namespace ergo_draft_sampler_impl {

// 8 CTAs per cluster don't all fit on the GPU; 2 send twice the words.
constexpr int CTAS = 128, CLUSTER = 4, CLUSTERS = CTAS / CLUSTER;
constexpr int WARPS = 8, LANES = 32;
constexpr int THREADS = WARPS * LANES;  // and as many vocabulary entries
static_assert(CLUSTER * WARPS == LANES, "a lane reads one warp's word");
// A warp exchanges the words of one request.
constexpr int GROUP_REQUESTS = WARPS;
// Crossover of draft_sampler_fma and draft_sampler_mma at TP8 on GB300 and
// B300, by the time of the slowest GPU.
constexpr int FMA_REQUESTS = 3;
constexpr int STEPS = 8, GPUS = 8;
constexpr int RANK = 256;               // columns of w1 and w2
constexpr int SHARD = 32768;            // vocabulary entries per GPU
constexpr int WORDS = GPUS * CLUSTERS;  // per request and step
static_assert(GROUP_REQUESTS == GPUS, "warp q's request is verified by GPU q");
static_assert(RANK == 8 * LANES, "an element of w1 or w2 has 8 columns");
static_assert(SHARD == CTAS * THREADS, "a warp takes one entry per lane");
static_assert(WORDS % (2 * LANES) == 0, "a lane polls whole pairs of words");

// Exchange word: tag of the call, ordered key, inverted token id. The largest
// word is the largest key and, on ties, the lowest token.
constexpr int TOKEN_BITS = 18, TAG_SHIFT = TOKEN_BITS + 32;
constexpr uint64_t TOKEN_MASK = (1ull << TOKEN_BITS) - 1;
constexpr int64_t NOISE_SALT = 1ll << 30;  // _DRAFT_NOISE_SALT

struct Params {
  const int32_t* input_ids;
  // 8 BF16 values per element, LANES elements per vocabulary entry.
  const uint4* w1;     // whole vocabulary
  const uint4* w2;     // this GPU's entries
  const float* base;   // [requests, STEPS, SHARD]
  float* cache[GPUS];  // [groups, STEPS, vocabulary] of the verifying rank
  const int64_t* request;
  const int64_t* pos;
  const float* temperature;
  const int64_t* seeds;
  int64_t* calls;       // [requests]
  const uint64_t* box;  // [requests, STEPS, GPUS, CLUSTERS]
  uint64_t* multicast;  // the box of all GPUs at once
  int64_t* tokens;      // [requests, STEPS]
  int gpu, requests;
  int query_per_req;  // input_ids per request, the anchor first
};

struct Request {
  int64_t seed;
  float temperature;
  // Without a request (graph capture, a dummy step), sample greedily and store
  // no logits, but exchange: the other GPUs wait for the words.
  bool active;
};
DEVI uint32_t shared_address(const void* p) {
  return uint32_t(__cvta_generic_to_shared(p));
}
// Where CTA 0 of the cluster has what this CTA has at p.
DEVI uint32_t mapa_leader(const void* p) {
  uint32_t v;
  asm("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(v) : "r"(shared_address(p)));
  return v;
}
DEVI void st_async(uint32_t p, uint64_t v, uint32_t mbar) {
  asm volatile(
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.u64 [%0], %1, "
      "[%2];"
      :
      : "r"(p), "l"(v), "r"(mbar)
      : "memory");
}
DEVI void mbarrier_init(uint64_t* mbar, int arrivals) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               :
               : "r"(shared_address(mbar)), "r"(arrivals)
               : "memory");
}
DEVI void mbarrier_arrive_expect_tx(uint64_t* mbar, int bytes) {
  asm volatile(
      "mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;"
      :
      : "r"(shared_address(mbar)), "r"(bytes)
      : "memory");
}
DEVI void mbarrier_wait(const uint64_t* mbar, int parity) {
  asm volatile(
      "{ .reg .pred done; WAIT_%=:"
      " mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 done, [%0], %1;"
      " @!done bra WAIT_%=; }"
      :
      : "r"(shared_address(mbar)), "r"(parity)
      : "memory");
}
// Two words per load, for half the loads per poll. The box is in this GPU's
// memory, so GPU scope sees what the others store there.
DEVI void ld_relaxed_gpu(const uint64_t* p, uint64_t& a, uint64_t& b) {
  asm volatile("ld.relaxed.gpu.global.L1::no_allocate.v2.u64 {%0, %1}, [%2];"
               : "=l"(a), "=l"(b)
               : "l"(p)
               : "memory");
}
DEVI void multimem_st_relaxed_sys(uint64_t* p, uint64_t v) {
  asm volatile("multimem.st.relaxed.sys.global.b64 [%0], %1;"
               :
               : "l"(p), "l"(v)
               : "memory");
}
DEVI void load_embed(uint4* embed, const uint4* w1, int64_t token, int lane) {
  embed[lane] = (w1 + token * LANES)[lane];
}
// FP32 += BF16 * BF16. In C++, the operands would first convert to FP32, which
// takes more registers than there are.
DEVI float fma_bf16(uint16_t a, uint16_t b, float acc) {
  float v;
  asm("fma.rn.f32.bf16 %0, %1, %2, %3;" : "=f"(v) : "h"(a), "h"(b), "f"(acc));
  return v;
}
// Adds the products of two BF16 pairs.
DEVI float dot2(uint32_t a, uint32_t b, float acc) {
  return fma_bf16(a >> 16, b >> 16, fma_bf16(uint16_t(a), uint16_t(b), acc));
}
// FP32 += BF16 @ BF16. The warp has 16 rows of a, 8 columns of b and of the
// sum.
DEVI void mma_m16n8k16(float (&sum)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                       uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
      : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// True on one lane of the warp.
DEVI bool elect_one() {
  int elected;
  asm("{ .reg .pred p; elect.sync _|p, 0xffffffff; "
      "selp.b32 %0, 1, 0, p; }"
      : "=r"(elected));
  return elected;
}

DEVI uint64_t warp_max(uint64_t v) {
#pragma unroll
  for (int m = 16; m; m >>= 1) v = max(v, __shfl_xor_sync(0xffffffff, v, m));
  return v;
}

DEVI uint32_t rotl(uint32_t v, int s) { return (v << s) | (v >> (32 - s)); }
DEVI uint32_t mix(uint32_t h, uint32_t k) {
  return rotl(h ^ (rotl(k * 0xCC9E2D51u, 15) * 0x1B873593u), 13) * 5 +
         0xE6546B64u;
}
// The Gumbel noise is -log of this. Same arithmetic as murmur3_uniform32 and
// _log1p_neg_stable in sample/gumbel.py, so that the tokens match the other
// sampling paths.
DEVI float gumbel_arg(int64_t seed, int64_t pos, uint32_t token) {
  uint32_t h = mix(0, uint32_t(seed));
  h = mix(h, uint32_t(seed >> 32));
  h = mix(mix(h, uint32_t(pos)), token) ^ 16;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  const float u = float(h >> 16) * 1.52587890625e-05f +
                  (float(h & 0xFFFF) + 0.5f) * 2.3283064365386963e-10f;
  float p = 1.f / 8.f;
#pragma unroll
  for (int i = 7; i >= 1; i--) p = 1.f / float(i) + u * p;
  return u < 0.25f ? u * p : -logf(fmaxf(1.f - u, 5.960464477539063e-08f));
}
// Order of the FP32 keys as unsigned integers. Adding 0 makes -0 tie with +0.
DEVI uint64_t key_order(float key) {
  const uint32_t bits = __float_as_uint(key + 0.f);
  return bits >> 31 ? ~bits : bits | 0x80000000u;
}

struct Lane {
  int lane, warp, cta, member;  // member: CTA of the cluster
  int first_entry;              // of the warp's 32
  bool leader;                  // one per warp
};
DEVI Lane this_lane() {
  Lane me;
  me.lane = threadIdx.x % LANES;
  // The shuffle shows the compiler that the whole warp has one value.
  me.warp = __shfl_sync(0xffffffff, threadIdx.x / LANES, 0);
  me.cta = blockIdx.x;
  me.member = me.cta % CLUSTER;
  me.first_entry = (me.cta * WARPS + me.warp) * LANES;
  me.leader = elect_one();
  return me;
}
DEVI Request read_request(const Params& p, int q) {
  const int64_t request = p.request[q * STEPS];
  return request >= 0 ? Request{p.seeds[request], p.temperature[request], true}
                      : Request{0, 0.f, false};
}
DEVI float noise(const Params& p, const Lane& me, const Request& r, int q,
                 int t) {
  return r.temperature == 0.f
             ? 0.f
             : -logf(gumbel_arg(r.seed ^ (int64_t(t) << 32),
                                p.pos[q * STEPS + t] - 1 + NOISE_SALT,
                                p.gpu * SHARD + me.first_entry + me.lane));
}
DEVI float base_logit(const Params& p, const Lane& me, int q, int t) {
  return p.base[int64_t(q * STEPS + t) * SHARD + me.first_entry + me.lane];
}
// Stores an entry's logit and returns its exchange word. Request q of the group
// that starts at `first`. next: the base logit and the noise.
DEVI uint64_t store_logit(const Params& p, const Request& r, float2 next,
                          int first, int q, int t, int entry, float product) {
  const float logit = next.x + product;
  // The verifying rank is done with the old logits: it verified before it sent
  // its words of this draft forward. It reads the new ones after the target
  // logits of the next step, which every GPU sends after this kernel, so no
  // fence here.
  if (r.active)
    p.cache[q][int64_t((first / GROUP_REQUESTS * STEPS + t) * GPUS + p.gpu) *
                   SHARD +
               entry] = logit;
  const float key = fmaf(r.temperature, next.y, logit);
  return key_order(key) << TOKEN_BITS | (TOKEN_MASK - (p.gpu * SHARD + entry));
}
// Waits for the cluster's CTAs and the LM head. best_full: CTA 0's mbarrier.
DEVI void wait_for_lm_head(const Lane& me, uint64_t* best_full) {
  // CTA 0's mbarrier must be ready before another CTA stores to it.
  if (me.warp == 0 && me.leader) {
    mbarrier_init(best_full, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;" : : : "memory");
  cudaGridDependencySynchronize();
  asm volatile("barrier.cluster.wait.acquire.aligned;" : : : "memory");
}
// CTA 0: waits for the group's words of the cluster's warps, which come to
// `best` by st.async, and sends the largest of request q to all GPUs.
DEVI void send_cluster_best(const Params& p, const Lane& me,
                            const uint64_t (*best)[LANES], uint64_t* best_full,
                            int requests, int q, int t, uint64_t tag) {
  if (me.warp == 0 && me.leader)
    mbarrier_arrive_expect_tx(best_full, requests * sizeof(best[0]));
  mbarrier_wait(best_full, t & 1);
  const uint64_t word = warp_max(best[me.warp][me.lane]);
  if (me.leader)
    multimem_st_relaxed_sys(p.multicast +
                                ((q * STEPS + t) * GPUS + p.gpu) * CLUSTERS +
                                me.cta / CLUSTER,
                            tag | word);
}
// Waits for request q's words of all GPUs' clusters and returns its token.
DEVI int64_t receive_token(const Params& p, const Lane& me, int q, int t,
                           uint64_t tag) {
  const uint64_t* words = p.box + (q * STEPS + t) * WORDS + 2 * me.lane;
  uint64_t best;
  uint64_t stale;  // zero tag bits if all words are this call's
  do {
    stale = best = 0;
#pragma unroll
    for (int i = 0; i < WORDS; i += 2 * LANES) {
      uint64_t a, b;
      ld_relaxed_gpu(words + i, a, b);
      stale |= (a ^ tag) | (b ^ tag);
      best = max(best, max(a, b));
    }
  } while (!__all_sync(0xffffffff, stale >> TAG_SHIFT == 0));
  const int64_t token = TOKEN_MASK - (warp_max(best) & TOKEN_MASK);
  if (me.cta == 0 && me.leader) p.tokens[q * STEPS + t] = token;
  return token;
}

// 1 to FMA_REQUESTS requests.
__global__ void __launch_bounds__(THREADS, 1) draft_sampler_fma(Params p) {
  __shared__ struct {
    uint4 embed[FMA_REQUESTS][LANES];  // w1 of the previous token
    Request request[FMA_REQUESTS];
    // Each entry's base logit (x) and noise (y) for the coming token.
    float2 next[FMA_REQUESTS][THREADS];
    uint64_t best[FMA_REQUESTS][LANES];  // CTA 0: of each warp of the cluster
    uint64_t best_full;                  // CTA 0: mbarrier, the bytes of `best`
  } sm;
  const Lane me = this_lane();
  const int lane = me.lane, warp = me.warp;
  // Only the LM head's logits need the wait for it. The rest is constant or
  // written before the draft forward.
  uint4 w[LANES];  // 8 values of each of the warp's rows
#pragma unroll
  for (int r = 0; r < LANES; r++)
    w[r] = (p.w2 + int64_t(me.first_entry + r) * LANES)[lane];
  const uint32_t leader_best =
      mapa_leader(&sm.best[0][me.member * WARPS + warp]);
  const uint32_t leader_best_full = mapa_leader(&sm.best_full);
  // Warp q gets request q ready.
  const bool exchanges = warp < p.requests;
  const int64_t call = exchanges ? p.calls[warp] : 0;
  if (exchanges) {
    load_embed(sm.embed[warp], p.w1, p.input_ids[warp * p.query_per_req], lane);
    const Request r = read_request(p, warp);
    if (me.leader) sm.request[warp] = r;
  }
  // Unrolled, so that the requests' loads don't wait for each other.
  const auto for_requests = [&](const auto& body) {
#pragma unroll
    for (int q = 0; q < FMA_REQUESTS; q++)
      if (q < p.requests) body(q);
  };
  const auto load_base = [&](int t) {
    for_requests(
        [&](int q) { sm.next[q][threadIdx.x].x = base_logit(p, me, q, t); });
  };
  // The noise doesn't need the LM head either. Reading the requests again
  // instead of sm.request lets it start before the sync.
  for_requests([&](int q) {
    sm.next[q][threadIdx.x].y = noise(p, me, read_request(p, q), q, 0);
  });
  __syncthreads();
  wait_for_lm_head(me, &sm.best_full);
  load_base(0);
  // Tags start at 1, because the box starts as zeros.
  const uint64_t tag = uint64_t(call + 1) << TAG_SHIFT;
#pragma unroll 1
  for (int t = 0; t < STEPS; t++) {
#pragma unroll 1
    for (int q = 0; q < p.requests; q++) {
      // Each lane multiplies its 8 columns with all 32 rows.
      const uint4 e = sm.embed[q][lane];
      float acc[LANES];
#pragma unroll
      for (int r = 0; r < LANES; r++) {
        acc[r] = dot2(w[r].x, e.x, 0.f);
        acc[r] = dot2(w[r].y, e.y, acc[r]);
        acc[r] = dot2(w[r].z, e.z, acc[r]);
        acc[r] = dot2(w[r].w, e.w, acc[r]);
      }
      // Sum over the lanes. Each keeps half its rows, down to its own.
#pragma unroll
      for (int half = LANES / 2; half; half >>= 1) {
        const bool upper = lane & half;
#pragma unroll
        for (int i = 0; i < half; i++) {
          const float keep = upper ? acc[i + half] : acc[i];
          const float give = upper ? acc[i] : acc[i + half];
          acc[i] = keep + __shfl_xor_sync(0xffffffff, give, half);
        }
      }
      const uint64_t best = warp_max(
          store_logit(p, sm.request[q], sm.next[q][warp * LANES + lane], 0, q,
                      t, me.first_entry + lane, acc[0]));
      if (me.leader)
        st_async(leader_best + q * sizeof(sm.best[0]), best, leader_best_full);
    }
    if (me.member == 0 && exchanges)
      send_cluster_best(p, me, sm.best, &sm.best_full, p.requests, warp, t,
                        tag);
    // While the words travel. In one loop, the noise would delay the loads.
    if (t + 1 < STEPS) {
      load_base(t + 1);
      for_requests([&](int q) {
        sm.next[q][threadIdx.x].y = noise(p, me, sm.request[q], q, t + 1);
      });
    }
    if (exchanges) {
      const int64_t token = receive_token(p, me, warp, t, tag);
      // All warps have read the old one: the token depends on their words.
      if (t + 1 < STEPS) load_embed(sm.embed[warp], p.w1, token, lane);
    }
    __syncthreads();
  }
  // Every CTA has read it: the last token depends on words of all CTAs.
  if (me.cta == 0 && exchanges && me.leader) p.calls[warp] = call + 1;
}

// Any number of requests, in groups of 8.
__global__ void __launch_bounds__(THREADS, 1) draft_sampler_mma(Params p) {
  __shared__ struct {
    // w1 of the previous token. The lanes read element i of all requests at
    // once: one element of padding puts them in different banks.
    uint4 embed[GROUP_REQUESTS][LANES + 1];
    Request request[GROUP_REQUESTS];
    // Each entry's base logit (x) and noise (y) for the coming token.
    float2 next[GROUP_REQUESTS][THREADS];
    uint64_t best[GROUP_REQUESTS][LANES];  // CTA 0: of each warp of the cluster
    uint64_t best_full;  // CTA 0: mbarrier, the bytes of `best`
  } sm;
  const Lane me = this_lane();
  const int lane = me.lane, warp = me.warp;
  // Only the LM head's logits need the wait for it. The rest is constant or
  // written before the draft forward.
  // 64 values of each of rows lane / 4, + 8, + 16 and + 24. The order of the
  // columns is free, so they are contiguous.
  uint4 w[LANES];
#pragma unroll
  for (int i = 0; i < LANES; i++)
    w[i] = (p.w2 + int64_t(me.first_entry + lane / 4 + i / 8 * 8) *
                       LANES)[lane % 4 * 8 + i % 8];
  const uint32_t leader_best =
      mapa_leader(&sm.best[0][me.member * WARPS + warp]);
  const uint32_t leader_best_full = mapa_leader(&sm.best_full);
  int first = 0;  // the first request of the group
  // There is always a group. Checking that first, as a `for` does, is slower.
  do {
    const int requests = min(p.requests - first, GROUP_REQUESTS);
    // Warp q gets request q of the group ready.
    const bool exchanges = warp < requests;
    const int64_t call = exchanges ? p.calls[first + warp] : 0;
    if (exchanges) {
      load_embed(sm.embed[warp], p.w1,
                 p.input_ids[(first + warp) * p.query_per_req], lane);
      const Request r = read_request(p, first + warp);
      if (me.leader) sm.request[warp] = r;
    }
    // Unrolled, so that the requests' loads don't wait for each other.
    const auto for_requests = [&](const auto& body) {
#pragma unroll
      for (int q = 0; q < GROUP_REQUESTS; q++)
        if (q < requests) body(q);
    };
    const auto load_base = [&](int t) {
      for_requests([&](int q) {
        sm.next[q][threadIdx.x].x = base_logit(p, me, first + q, t);
      });
    };
    // The noise doesn't need the LM head either. Reading the requests again
    // instead of sm.request lets it start before the sync.
    for_requests([&](int q) {
      sm.next[q][threadIdx.x].y =
          noise(p, me, read_request(p, first + q), first + q, 0);
    });
    __syncthreads();
    if (first == 0) wait_for_lm_head(me, &sm.best_full);
    load_base(0);
    __syncwarp();  // a lane reads the entries of others
    // Tags start at 1, because the box starts as zeros.
    const uint64_t tag = uint64_t(call + 1) << TAG_SHIFT;
#pragma unroll 1
    for (int t = 0; t < STEPS; t++) {
      // The warp's 32 rows times all requests. This lane feeds columns of
      // request lane / 4 and gets 4 rows of 2 requests. Products of absent
      // requests are garbage and dropped.
      float acc[2][4] = {};
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const uint4 e = sm.embed[lane / 4][lane % 4 * 8 + i];
#pragma unroll
        for (int half = 0; half < 2; half++) {
          const uint4 a = w[half * 16 + i], b = w[half * 16 + 8 + i];
          mma_m16n8k16(acc[half], a.x, b.x, a.y, b.y, e.x, e.y);
          mma_m16n8k16(acc[half], a.z, b.z, a.w, b.w, e.z, e.w);
        }
      }
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const int q = lane % 4 * 2 + i;
        uint64_t best = 0;
        if (q < requests) {
#pragma unroll
          for (int r = 0; r < 4; r++) {
            const int row = lane / 4 + 8 * r;
            best = max(best, store_logit(p, sm.request[q],
                                         sm.next[q][warp * LANES + row], first,
                                         q, t, me.first_entry + row,
                                         acc[r / 2][r % 2 * 2 + i]));
          }
        }
        // Over the 8 lanes with the same requests.
#pragma unroll
        for (int m = 16; m >= 4; m >>= 1)
          best = max(best, __shfl_xor_sync(0xffffffff, best, m));
        if (lane < 4 && q < requests)
          st_async(leader_best + q * sizeof(sm.best[0]), best,
                   leader_best_full);
      }
      if (me.member == 0 && exchanges)
        send_cluster_best(p, me, sm.best, &sm.best_full, requests, first + warp,
                          t, tag);
      // While the words travel. In one loop, the noise would delay the loads.
      if (t + 1 < STEPS) {
        load_base(t + 1);
        for_requests([&](int q) {
          sm.next[q][threadIdx.x].y =
              noise(p, me, sm.request[q], first + q, t + 1);
        });
      }
      if (exchanges) {
        const int64_t token = receive_token(p, me, first + warp, t, tag);
        // All warps have read the old one: the token depends on their words.
        if (t + 1 < STEPS) load_embed(sm.embed[warp], p.w1, token, lane);
      }
      __syncthreads();
    }
    // Every CTA has read it: the last token depends on words of all CTAs.
    if (me.cta == 0 && exchanges && me.leader) p.calls[first + warp] = call + 1;
    first += GROUP_REQUESTS;
  } while (first < p.requests);
}

}  // namespace ergo_draft_sampler_impl

void ergo_draft_sampler(
    torch::stable::Tensor const& input_ids, torch::stable::Tensor const& w1,
    torch::stable::Tensor const& w2, torch::stable::Tensor const& base,
    const std::vector<int64_t>& cache, torch::stable::Tensor const& request,
    torch::stable::Tensor const& pos, torch::stable::Tensor const& temperature,
    torch::stable::Tensor const& seeds, torch::stable::Tensor& calls,
    torch::stable::Tensor& box, int64_t multicast,
    torch::stable::Tensor& tokens, int64_t gpu, int64_t query_per_req) {
  using namespace ergo_draft_sampler_impl;
  int const device = base.get_device_index();
  torch::stable::accelerator::DeviceGuard const guard(device);
  int const requests = base.numel() / (STEPS * SHARD);
  STD_TORCH_CHECK(1 <= requests && requests <= calls.numel() &&
                      base.numel() == requests * STEPS * SHARD &&
                      base.is_contiguous() && w2.size(0) == SHARD &&
                      w2.size(1) == RANK && w1.size(1) == RANK &&
                      box.numel() == calls.numel() * STEPS * WORDS &&
                      cache.size() == GPUS && tokens.size(0) >= requests &&
                      tokens.size(1) == STEPS,
                  "Ergo draft sampler: wrong shape");
  using torch::headeronly::ScalarType;
  STD_TORCH_CHECK(base.scalar_type() == ScalarType::Float &&
                      w1.scalar_type() == ScalarType::BFloat16 &&
                      w2.scalar_type() == ScalarType::BFloat16,
                  "Ergo draft sampler: wrong dtype");
  cudaLaunchAttribute attributes[3];
  attributes[0].id = cudaLaunchAttributeClusterDimension;
  attributes[0].val.clusterDim.x = CLUSTER;
  attributes[0].val.clusterDim.y = attributes[0].val.clusterDim.z = 1;
  attributes[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attributes[1].val.programmaticStreamSerializationAllowed = 1;
  attributes[2].id = cudaLaunchAttributeCooperative;
  attributes[2].val.cooperative = 1;
  cudaLaunchConfig_t config = {};
  config.gridDim = dim3(CTAS);
  config.blockDim = dim3(THREADS);
  config.stream = get_current_cuda_stream(device);
  config.attrs = attributes;
  config.numAttrs = 3;
  Params p;
  p.input_ids = static_cast<const int32_t*>(input_ids.data_ptr());
  p.w1 = static_cast<const uint4*>(w1.data_ptr());
  p.w2 = static_cast<const uint4*>(w2.data_ptr());
  p.base = static_cast<const float*>(base.data_ptr());
  for (int q = 0; q < GPUS; q++)
    p.cache[q] = reinterpret_cast<float*>(cache[q]);
  p.request = static_cast<const int64_t*>(request.data_ptr());
  p.pos = static_cast<const int64_t*>(pos.data_ptr());
  p.temperature = static_cast<const float*>(temperature.data_ptr());
  p.seeds = static_cast<const int64_t*>(seeds.data_ptr());
  p.calls = static_cast<int64_t*>(calls.data_ptr());
  p.box = static_cast<const uint64_t*>(box.data_ptr());
  p.multicast = reinterpret_cast<uint64_t*>(multicast);
  p.tokens = static_cast<int64_t*>(tokens.data_ptr());
  p.gpu = static_cast<int>(gpu);
  p.requests = requests;
  p.query_per_req = static_cast<int>(query_per_req);
  auto const kernel =
      requests <= FMA_REQUESTS ? draft_sampler_fma : draft_sampler_mma;
  cudaError_t const error = cudaLaunchKernelEx(&config, kernel, p);
  STD_TORCH_CHECK(error == cudaSuccess,
                  "Ergo draft sampler: launch: ", cudaGetErrorString(error));
}
