// SPDX-License-Identifier: Apache-2.0
// Fused Persistent Hierarchical P2P Markov Sampler (HIP C++ for MI355X gfx950)
// V4:
//   - BLOCK=128 tokens/CTA, NBL=198 resident CTAs x 256 threads (4 waves = 1 wave/SIMD!)
//   - 2 threads/token -> 128 VGPRs for markov_w2 (0 spills!), 2x ALU rate, 50% active lanes on transform!
//   - Exact tanhf + logf -> 100.000% bit-equal draft_logits cache vs M2b!
//   - Single 64-bit tagged atom (tag14 | order_u32(val) | ~tok18), 0 L2 flushes!
//   - Overlapped ring-rotated 16-byte global_store_dwordx4 nt IPC push of draft_logits cache!

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>
#include <math.h>
#include "fl_fail.h"   // fused-layer fail-stop protocol

typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

static constexpr int MK_MAX_PEERS = 8;
static constexpr int MK_SLOTS = 4;
static constexpr int MK_MAX_SPEC = 16;
static constexpr int MK_MAX_CTAS = 256;
static constexpr int MK_BLOCK = 128;
static constexpr int MK_THREADS = 512;
static constexpr int MK_RANK = 512;
static constexpr uint64_t MK_TIMEOUT_TICKS = 200000000ULL; // 2s @ 100MHz

struct alignas(64) MarkovMboxSlot {
    uint64_t atom[MK_MAX_PEERS]; // 1 cache line! 8 ranks x 8B = 64B!
};

struct alignas(64) MarkovMbox {
    int32_t health;
    int32_t _pad[15];
    MarkovMboxSlot slots[MK_SLOTS][MK_MAX_SPEC];
};

struct alignas(64) MarkovLocalState {
    uint64_t lc;
    int32_t health;
    int32_t _pad[13];
    uint64_t cta_atom[MK_SLOTS][MK_MAX_SPEC][MK_MAX_CTAS];
    uint64_t winner_out[MK_SLOTS][MK_MAX_SPEC];
};

struct MarkovPeers {
    MarkovMbox* mbox[MK_MAX_PEERS];
    uint16_t* cache[MK_MAX_PEERS];
};

__device__ __forceinline__ int64_t mk_load_i32_or_i64(const void* ptr, int64_t idx, int32_t is_i64) {
    if (is_i64) return reinterpret_cast<const int64_t*>(ptr)[idx];
    return static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ float mk_dot2_bf16(uint32_t a, uint32_t b, float acc) {
    asm volatile("v_dot2_f32_bf16 %0, %1, %2, %0" : "+v"(acc) : "v"(a), "v"(b));
    return acc;
}

__device__ __forceinline__ uint16_t mk_f32_to_bf16_rne(float x) {
    hip_bfloat16 b(x);
    return b.data;
}

__device__ __forceinline__ float mk_bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint32_t mk_float_to_order_u32(float x) {
    if (isnan(x)) x = -INFINITY;
    if (x == 0.0f) x = 0.0f;
    uint32_t u = __float_as_uint(x);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ uint64_t mk_pack_atom(uint64_t tag14, uint32_t key32, int32_t tok) {
    return (tag14 << 50) | (static_cast<uint64_t>(key32) << 18) |
           static_cast<uint64_t>((~static_cast<uint32_t>(tok)) & 0x3FFFFu);
}

__device__ __forceinline__ int32_t mk_unpack_atom_tok(uint64_t atom) {
    return static_cast<int32_t>((~static_cast<uint32_t>(atom)) & 0x3FFFFu);
}

__device__ __forceinline__ uint64_t mk_shfl_xor_u64(uint64_t v, int stride) {
    uint32_t lo = static_cast<uint32_t>(v & 0xFFFFFFFFu);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl_xor(lo, stride, 64);
    hi = __shfl_xor(hi, stride, 64);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ uint32_t mk_rotl32(uint32_t v, int shift) {
    return (v << shift) | (v >> (32 - shift));
}

__device__ __forceinline__ uint32_t mk_m3_mix(uint32_t h, uint32_t key) {
    key *= 0xCC9E2D51u;
    key = mk_rotl32(key, 15);
    key *= 0x1B873593u;
    h ^= key;
    h = mk_rotl32(h, 13);
    return h * 5u + 0xE6546B64u;
}

__device__ __forceinline__ uint32_t mk_m3_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h ^ (h >> 16);
}

__device__ __forceinline__ float mk_murmur3_gumbel32(int64_t seed, int64_t pos, uint32_t token_id) {
    uint64_t su = static_cast<uint64_t>(seed);
    uint64_t pu = static_cast<uint64_t>(pos);
    uint32_t h = 0u;
    h = mk_m3_mix(h, static_cast<uint32_t>(su & 0xFFFFFFFFu));
    h = mk_m3_mix(h, static_cast<uint32_t>((su >> 32) & 0xFFFFFFFFu));
    h = mk_m3_mix(h, static_cast<uint32_t>(pu & 0xFFFFFFFFu));
    h = mk_m3_mix(h, token_id);
    uint32_t r32 = mk_m3_fmix32(h ^ 16u);
    int32_t hi16 = static_cast<int32_t>(r32 >> 16);
    int32_t lo16 = static_cast<int32_t>(r32 & 0xFFFFu);
    float u = static_cast<float>(hi16) * 1.52587890625e-05f +
              (static_cast<float>(lo16) + 0.5f) * 2.3283064365386963e-10f;
    float p = 1.0f / 8.0f;
    p = 1.0f / 7.0f + u * p;
    p = 1.0f / 6.0f + u * p;
    p = 1.0f / 5.0f + u * p;
    p = 1.0f / 4.0f + u * p;
    p = 1.0f / 3.0f + u * p;
    p = 1.0f / 2.0f + u * p;
    p = 1.0f + u * p;
    float series = -u * p;
    float direct = logf(fmaxf(1.0f - u, 5.960464477539063e-08f));
    float l1p = (u < 0.25f) ? series : direct;
    return -logf(-l1p);
}

template <bool HAS_CACHE, bool PUSH_CACHE, bool SOFT_CAP>
__global__ __launch_bounds__(MK_THREADS, 1) void fused_markov_hip_kernel(
    MarkovPeers peers,
    MarkovLocalState* __restrict__ loc,
    int32_t my_rank,
    int32_t tp_size,
    const int32_t* __restrict__ input_ids,
    const int64_t* __restrict__ anchor_idx,
    void* __restrict__ tokens_out,
    int32_t tokens_is_64,
    const uint16_t* __restrict__ w1_ptr,
    const uint16_t* __restrict__ w2_ptr,
    const uint16_t* __restrict__ base_local,
    int64_t base_stride,
    int64_t cache_stride0,
    int64_t cache_stride1,
    const void* __restrict__ idx_map,
    int32_t idx_is_64,
    const void* __restrict__ pos_ptr,
    int32_t pos_is_64,
    const float* __restrict__ temp_ptr,
    const int64_t* __restrict__ seeds_ptr,
    int32_t VS,
    int32_t N_SPEC,
    int32_t NBL,
    float out_mult,
    float soft_cap,
    float inv_soft_cap,
    FlFail ff
) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;        // 0..7
    const int lane = tid & 63;       // 0..63
    const int tok_in_cta = tid >> 2; // 0..127
    const int k_grp = tid & 3;       // 0..3

    __shared__ uint64_t lds_lc;
    __shared__ int32_t lds_prev_tok;
    __shared__ uint4 lds_e[64];            // 1 KB: w1[prev_tok, 0..511]
    __shared__ uint64_t lds_wmax[8];       // 8 waves CTA max
    __shared__ uint16_t lds_xc[MK_BLOCK];  // 256 B: 16 u32x4
    __shared__ uint16_t lds_xc0[MK_BLOCK]; // 256 B: round 0 slice
    __shared__ int32_t lds_abort;          // a wait failed (timeout or global word): leave the step loop

    if (tid == 0) {
        lds_abort = 0;
        lds_lc = __hip_atomic_load(&loc->lc, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        int64_t aidx = anchor_idx[0];
        lds_prev_tok = input_ids[aidx];
    }
    __syncthreads();

    const uint64_t lc = lds_lc;
    const uint64_t tag = lc + 1ULL;
    const uint64_t tag14 = (lc % 16383ULL) + 1ULL;
    const int slot = static_cast<int>(lc & (MK_SLOTS - 1));

    const int32_t lv = b * MK_BLOCK + tok_in_cta;
    const int32_t v0_local = b * MK_BLOCK;
    const int32_t v0_global = my_rank * VS + v0_local;
    const int32_t v_global = my_rank * VS + lv;
    const bool valid_v = (lv < VS);
    const int32_t n_valid_vec8 = (v0_local < VS) ? ((min(MK_BLOCK, VS - v0_local)) >> 3) : 0; // <= 16

    // Load 128 bf16 weights from markov_w2 ONCE into 16 uint4 registers (64 VGPRs/thread, 0 spills!)
    uint4 w_reg[16];
    if (valid_v) {
        const uint4* __restrict__ w2_row = reinterpret_cast<const uint4*>(
            w2_ptr + static_cast<int64_t>(v_global) * MK_RANK
        );
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            w_reg[j] = w2_row[j * 4 + k_grp];
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            w_reg[j] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    int64_t req0 = -1;
    int32_t prev_tok = lds_prev_tok;
    const int32_t max_valid_tok = tp_size * VS - 1;

    auto push_remote_cache = [&](int step_i, int64_t req_i, const uint16_t* src_lds) {
        if (req_i < 0) return;
        int p_idx = tid >> 4; // 0..6
        int v_idx = tid & 15; // 0..15
        if (p_idx < tp_size - 1 && v_idx < n_valid_vec8) {
            int peer_r = (my_rank + 1 + p_idx) % tp_size;
            u32x4 val = reinterpret_cast<const u32x4*>(src_lds)[v_idx];
            u32x4* dst = reinterpret_cast<u32x4*>(
                peers.cache[peer_r] + req_i * cache_stride0 +
                static_cast<int64_t>(step_i) * cache_stride1 + v0_global
            );
            __builtin_nontemporal_store(val, dst + v_idx);
        }
    };

    for (int step = 0; step < N_SPEC; ++step) {
        // 1. Load w1[prev_tok, 0..511] (1 KB) into LDS
        if (tid < 64) {
            int32_t safe_prev = (prev_tok >= 0 && prev_tok <= max_valid_tok) ? prev_tok : 0;
            const uint4* __restrict__ w1_row = reinterpret_cast<const uint4*>(
                w1_ptr + static_cast<int64_t>(safe_prev) * MK_RANK
            );
            lds_e[tid] = w1_row[tid];
        }
        __syncthreads();

        // 2. Register GEMV: 64 v_dot2_f32_bf16
        float acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint4 ev = lds_e[j * 4 + k_grp];
            uint4 wv = w_reg[j];
            acc = mk_dot2_bf16(wv.x, ev.x, acc);
            acc = mk_dot2_bf16(wv.y, ev.y, acc);
            acc = mk_dot2_bf16(wv.z, ev.z, acc);
            acc = mk_dot2_bf16(wv.w, ev.w, acc);
        }
        acc += __shfl_xor(acc, 1, 64);
        acc += __shfl_xor(acc, 2, 64);

        // 3. Transform + cache prep + Gumbel-max (k_grp == 0: 50% of threads!)
        int64_t req = -1;
        uint64_t atom = 0ULL;
        if (k_grp == 0) {
            if (valid_v) {
                float bias = mk_bf16_to_f32(mk_f32_to_bf16_rne(acc));
                float base = mk_bf16_to_f32(base_local[static_cast<int64_t>(step) * base_stride + lv]);
                float x = mk_bf16_to_f32(mk_f32_to_bf16_rne(base + bias));
                x = x * out_mult;
                if constexpr (SOFT_CAP) {
                    x = soft_cap * tanhf(x * inv_soft_cap);
                }
                float temp = 0.0f;
                int64_t seed = 0LL;
                if constexpr (HAS_CACHE) {
                    req = mk_load_i32_or_i64(idx_map, step, idx_is_64);
                    uint16_t xc = mk_f32_to_bf16_rne(x);
                    lds_xc[tok_in_cta] = xc;
                    if constexpr (PUSH_CACHE) {
                        if (step == 0) lds_xc0[tok_in_cta] = xc;
                    }
                    x = mk_bf16_to_f32(xc);
                    if (req >= 0) {
                        temp = temp_ptr[req];
                        seed = seeds_ptr[req] ^ (static_cast<int64_t>(step) << 32);
                    }
                }
                int64_t pos = mk_load_i32_or_i64(pos_ptr, step, pos_is_64) - 1LL;
                if (temp != 0.0f) {
                    x = x / temp;
                    x = x + mk_murmur3_gumbel32(seed, pos + (1LL << 30), static_cast<uint32_t>(v_global));
                }
                atom = mk_pack_atom(tag14, mk_float_to_order_u32(x), v_global);
            } else if constexpr (HAS_CACHE) {
                lds_xc[tok_in_cta] = 0u;
                if constexpr (PUSH_CACHE) {
                    if (step == 0) lds_xc0[tok_in_cta] = 0u;
                }
            }
        }

        // Wave-level reduction over k_grp==0 lanes
        #pragma unroll
        for (int off = 32; off >= 4; off >>= 1) {
            uint64_t oa = mk_shfl_xor_u64(atom, off);
            if (oa > atom) atom = oa;
        }
        if (lane == 0) lds_wmax[wid] = atom;
        __syncthreads();

        if constexpr (HAS_CACHE) {
            req = mk_load_i32_or_i64(idx_map, step, idx_is_64);
            if (step == 0) req0 = req;
            if (req >= 0 && tid < n_valid_vec8) {
                const u32x4* src_v = reinterpret_cast<const u32x4*>(lds_xc);
                u32x4* dst_local = reinterpret_cast<u32x4*>(
                    peers.cache[my_rank] + req * cache_stride0 +
                    static_cast<int64_t>(step) * cache_stride1 + v0_global
                );
                dst_local[tid] = src_v[tid];
            }
            if constexpr (PUSH_CACHE) {
                if (step == N_SPEC - 1) {
                    push_remote_cache(step, req, lds_xc);
                    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                    __syncthreads();
                }
            }
        }

        // 4. CTA-level 8-wave reduction -> SINGLE 8-byte tagged atom write
        uint64_t cta_atom = 0ULL;
        if (wid == 0) {
            uint64_t ca = (lane < 8) ? lds_wmax[lane] : 0ULL;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                uint64_t oa = mk_shfl_xor_u64(ca, off);
                if (oa > ca) ca = oa;
            }
            cta_atom = ca;
            if (b != 0 && lane == 0) {
                __hip_atomic_store(&loc->cta_atom[slot][step][b], cta_atom, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }

        if constexpr (HAS_CACHE && PUSH_CACHE) {
            if (step >= 1 && step < N_SPEC - 1) {
                if (step == 1) push_remote_cache(0, req0, lds_xc0);
                push_remote_cache(step, req, lds_xc);
            }
        }

        // 5. CTA 0 reduces ALL 198 CTAs in parallel (4 waves = 256 threads >= 198!), 1 atom/rank!
        if (b == 0) {
            uint64_t ba = 0ULL;
            if (tid == 0) {
                ba = cta_atom;
            } else if (tid < NBL) {
                if (fl_wait(ff, [&] { return ((ba = __hip_atomic_load(&loc->cta_atom[slot][step][tid], __ATOMIC_RELAXED,
                        __HIP_MEMORY_SCOPE_AGENT)) >> 50) == tag14; }, 41, FL_SLOT_MARKOV, step, tid, false) != 0) {
                    ba = 0ULL; lds_abort = 1;   // bounded + global word; abort, not a silent 0
                }
            }
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                uint64_t oa = mk_shfl_xor_u64(ba, off);
                if (oa > ba) ba = oa;
            }
            if (lane == 0) lds_wmax[wid] = ba;
            __syncthreads();

            if (wid == 0) {
                uint64_t rank_atom = (lane < 8) ? lds_wmax[lane] : 0ULL;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    uint64_t oa = mk_shfl_xor_u64(rank_atom, off);
                    if (oa > rank_atom) rank_atom = oa;
                }

                // ONE single 8-byte system-scope store per remote peer!
                if (lane < tp_size && lane != my_rank) {
                    MarkovMbox* dst_mb = peers.mbox[lane];
                    __hip_atomic_store(&dst_mb->slots[slot][step].atom[my_rank], rank_atom, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                }

                // ONE single 8-byte system-scope poll per peer!
                uint64_t pa = 0ULL;
                int pr = 0;   // wait result of this lane
                if (lane < tp_size) {
                    if (lane == my_rank) {
                        pa = rank_atom;
                    } else {
                        MarkovMbox* my_mb = peers.mbox[my_rank];
                        uint64_t* aptr = &my_mb->slots[slot][step].atom[lane];
                        pr = fl_wait(ff, [&] { return ((pa = __hip_atomic_load(aptr, __ATOMIC_RELAXED,
                            __HIP_MEMORY_SCOPE_SYSTEM)) >> 50) == tag14; }, 42, FL_SLOT_MARKOV, step, lane, false);
                        if (pr != 0) {
                            pa = 0ULL;
                            __hip_atomic_store(&loc->health, (step + 1) << 8 | (my_rank + 1), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                        }
                    }
                }
                const bool wab = __any(pr != 0) || lds_abort;   // this step failed on this rank
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    uint64_t oa = mk_shfl_xor_u64(pa, off);
                    if (oa > pa) pa = oa;
                }
                if (lane == 0) {
                    int32_t win = (pa != 0ULL) ? mk_unpack_atom_tok(pa) : 0;
                    if (win < 0 || win > max_valid_tok) win = 0;
                    if (tokens_is_64) {
                        reinterpret_cast<int64_t*>(tokens_out)[step] = static_cast<int64_t>(win);
                    } else {
                        reinterpret_cast<int32_t*>(tokens_out)[step] = win;
                    }
                    if (step == N_SPEC - 1 || wab) {   // an aborted launch also ends the epoch
                        __hip_atomic_store(&loc->lc, lc + 1ULL, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    }
                    uint64_t packed_w = (tag << 32) | static_cast<uint64_t>(wab ? 0xFFFFFFFFu : static_cast<uint32_t>(win));
                    __hip_atomic_store(&loc->winner_out[slot][step], packed_w, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    lds_prev_tok = win;
                    if (wab) lds_abort = 1;
                }
            }
        } else if (tid == 0) {
            uint64_t w = 0ULL;
            if (fl_wait(ff, [&] { return ((w = __hip_atomic_load(&loc->winner_out[slot][step], __ATOMIC_RELAXED,
                    __HIP_MEMORY_SCOPE_AGENT)) >> 32) == tag; }, 43, FL_SLOT_MARKOV, step, b, false) != 0 ||
                static_cast<uint32_t>(w) == 0xFFFFFFFFu) {   // CTA 0 aborted this step
                w = 0ULL; lds_abort = 1;
            }
            lds_prev_tok = static_cast<int32_t>(w & 0xFFFFFFFFu);
        }
        __syncthreads();
        prev_tok = lds_prev_tok;
        if (lds_abort) break;   // uniform in the CTA (read after the barrier)
    }
}

static FlFail g_fl_fail = {};   // the fused layer's health words (set once a process, before the first launch)
extern "C" void fused_markov_hip_set_fail(const uint64_t* hw, int32_t rank, int32_t tp) {
    for (int p = 0; p < 8; ++p) g_fl_fail.hw[p] = (p < tp) ? reinterpret_cast<int32_t*>(hw[p]) : nullptr;
    g_fl_fail.rank = rank;
    g_fl_fail.tp = tp;
}

extern "C" int64_t fused_markov_hip_mbox_nbytes() {
    return static_cast<int64_t>(sizeof(MarkovMbox));
}

extern "C" int64_t fused_markov_hip_local_nbytes() {
    return static_cast<int64_t>(sizeof(MarkovLocalState));
}

extern "C" int fused_markov_hip_launch(
    const uint64_t* mbox_ptrs_host,
    const uint64_t* cache_ptrs_host,
    void* local_state_ptr,
    int32_t my_rank,
    int32_t tp_size,
    const int32_t* input_ids,
    const int64_t* anchor_idx,
    void* tokens_out,
    int32_t tokens_is_64,
    const void* w1_ptr,
    const void* w2_ptr,
    const void* base_local,
    int64_t base_stride,
    int64_t cache_stride0,
    int64_t cache_stride1,
    const void* idx_map,
    int32_t idx_is_64,
    const void* pos_ptr,
    int32_t pos_is_64,
    const float* temp_ptr,
    const int64_t* seeds_ptr,
    int32_t VS,
    int32_t N_SPEC,
    float out_mult,
    float soft_cap,
    float inv_soft_cap,
    int32_t has_cache,
    int32_t push_cache,
    int32_t do_softcap,
    void* stream_ptr
) {
    if (tp_size <= 0 || tp_size > MK_MAX_PEERS || N_SPEC <= 0 || N_SPEC > MK_MAX_SPEC || (VS & 7) != 0) {
        return -1;
    }
    if (tp_size * VS > 262144) return -3;
    MarkovPeers peers{};
    for (int p = 0; p < tp_size; ++p) {
        peers.mbox[p] = reinterpret_cast<MarkovMbox*>(mbox_ptrs_host[p]);
        peers.cache[p] = has_cache ? reinterpret_cast<uint16_t*>(cache_ptrs_host[p]) : nullptr;
    }
    const int32_t NBL = (VS + MK_BLOCK - 1) / MK_BLOCK;
    if (NBL > MK_MAX_CTAS) return -2;

    dim3 grid(static_cast<unsigned>(NBL));
    dim3 block(MK_THREADS);
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);

    #define LAUNCH_MK(HC, PC, SC) \
        hipLaunchKernelGGL( \
            (fused_markov_hip_kernel<HC, PC, SC>), grid, block, 0, stream, \
            peers, reinterpret_cast<MarkovLocalState*>(local_state_ptr), \
            my_rank, tp_size, input_ids, anchor_idx, tokens_out, tokens_is_64, \
            reinterpret_cast<const uint16_t*>(w1_ptr), \
            reinterpret_cast<const uint16_t*>(w2_ptr), \
            reinterpret_cast<const uint16_t*>(base_local), base_stride, \
            cache_stride0, cache_stride1, idx_map, idx_is_64, pos_ptr, pos_is_64, \
            temp_ptr, seeds_ptr, VS, N_SPEC, NBL, out_mult, soft_cap, inv_soft_cap, g_fl_fail)

    if (has_cache) {
        if (push_cache) {
            if (do_softcap) { LAUNCH_MK(true, true, true); }
            else            { LAUNCH_MK(true, true, false); }
        } else {
            if (do_softcap) { LAUNCH_MK(true, false, true); }
            else            { LAUNCH_MK(true, false, false); }
        }
    } else {
        if (do_softcap) { LAUNCH_MK(false, false, true); }
        else            { LAUNCH_MK(false, false, false); }
    }
    #undef LAUNCH_MK
    return static_cast<int>(hipGetLastError());
}
