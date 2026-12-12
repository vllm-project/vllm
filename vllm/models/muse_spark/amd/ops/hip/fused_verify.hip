// SPDX-License-Identifier: Apache-2.0
// Fused Decode-Tail HIP Kernels for Muse Spark TP8 on AMD Instinct MI355X (gfx950)
// 1. fused_verify_launch:         SoftCap + Exact Top-K (k<=64) + Draft Stats + Rejection + Resample + Counts
// 2. fused_map_block_tables:      Fuses 4-5x map_to_kernel_block_table into 1 HIP launch

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>
#include <math.h>
#include "fl_fail.h"   // fused-layer fail-stop protocol

static constexpr int MAX_K = 64;
static constexpr int MAX_GROUPS = 8;

__device__ __forceinline__ int64_t load_i32_or_i64(const void* ptr, int64_t idx, int32_t is_i64) {
    if (is_i64) return reinterpret_cast<const int64_t*>(ptr)[idx];
    return static_cast<int64_t>(reinterpret_cast<const int32_t*>(ptr)[idx]);
}

__device__ __forceinline__ uint32_t float_to_order_u32(float x) {
    if (isnan(x)) x = -INFINITY;
    if (x == 0.0f) x = 0.0f;
    uint32_t u = __float_as_uint(x);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ uint32_t bf16_bits_to_order_u32(uint16_t b) {
    if ((b & 0x7FFFu) > 0x7F80u) b = 0xFF80u; // NaN -> -inf
    if (b == 0x8000u) b = 0x0000u;            // -0.0 -> +0.0
    uint32_t u = static_cast<uint32_t>(b) << 16;
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float order_u32_to_float(uint32_t key) {
    uint32_t mask = (key & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(key ^ mask);
}

__device__ __forceinline__ float bf16_bits_to_float(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint64_t pack_ki(uint32_t key, int32_t idx) {
    return (static_cast<uint64_t>(key) << 32) | static_cast<uint64_t>(~static_cast<uint32_t>(idx));
}

__device__ __forceinline__ uint32_t unpack_key(uint64_t pk) {
    return static_cast<uint32_t>(pk >> 32);
}

__device__ __forceinline__ int32_t unpack_idx(uint64_t pk) {
    return static_cast<int32_t>(~static_cast<uint32_t>(pk & 0xFFFFFFFFu));
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int stride) {
    uint32_t lo = static_cast<uint32_t>(v & 0xFFFFFFFFu);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl_xor(lo, stride, 64);
    hi = __shfl_xor(hi, stride, 64);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ uint64_t shfl_u64(uint64_t v, int src_lane) {
    uint32_t lo = static_cast<uint32_t>(v & 0xFFFFFFFFu);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl(lo, src_lane, 64);
    hi = __shfl(hi, src_lane, 64);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ void wave64_bitonic_sort_u64(uint64_t& pk, int lane) {
    #pragma unroll
    for (int size = 2; size <= 64; size <<= 1) {
        bool desc = ((lane & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            uint64_t opk = shfl_xor_u64(pk, stride);
            bool is_upper = (lane & stride) != 0;
            bool swap = desc ? (is_upper ? (pk > opk) : (opk > pk))
                             : (is_upper ? (opk > pk) : (pk > opk));
            if (swap) pk = opk;
        }
    }
}

__device__ __forceinline__ void wave64_knuth_merge_u64(uint64_t& bpk, uint64_t npk, int lane) {
    uint64_t rpk = shfl_u64(npk, 63 - lane);
    bpk = (rpk > bpk) ? rpk : bpk;
    #pragma unroll
    for (int stride = 32; stride > 0; stride >>= 1) {
        uint64_t opk = shfl_xor_u64(bpk, stride);
        bool is_upper = (lane & stride) != 0;
        bool swap = is_upper ? (bpk > opk) : (opk > bpk);
        if (swap) bpk = opk;
    }
}

__device__ __forceinline__ uint16_t bf16_bits_to_order_u16(uint16_t b) {
    if ((b & 0x7FFFu) > 0x7F80u) b = 0xFF80u; // NaN -> -inf
    if (b == 0x8000u) b = 0x0000u;            // -0.0 -> +0.0
    uint16_t mask = (b & 0x8000u) ? 0xFFFFu : 0x8000u;
    return static_cast<uint16_t>(b ^ mask);
}

__device__ __forceinline__ uint32_t pack_ki32(uint16_t key16, uint16_t local_idx) {
    return (static_cast<uint32_t>(key16) << 16) | static_cast<uint32_t>(static_cast<uint16_t>(~local_idx));
}

__device__ __forceinline__ void wave64_bitonic_sort_u32(uint32_t& pk, int lane) {
    #pragma unroll
    for (int size = 2; size <= 64; size <<= 1) {
        bool desc = ((lane & size) == 0);
        #pragma unroll
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            uint32_t opk = __shfl_xor(pk, stride, 64);
            bool is_upper = (lane & stride) != 0;
            bool take_min = desc ? is_upper : !is_upper;
            pk = take_min ? min(pk, opk) : max(pk, opk);
        }
    }
}

__device__ __forceinline__ void wave64_knuth_merge_u32(uint32_t& bpk, uint32_t npk, int lane) {
    uint32_t rpk = __shfl(npk, 63 - lane, 64);
    bpk = max(bpk, rpk);
    #pragma unroll
    for (int stride = 32; stride > 0; stride >>= 1) {
        uint32_t opk = __shfl_xor(bpk, stride, 64);
        bool is_upper = (lane & stride) != 0;
        bpk = is_upper ? min(bpk, opk) : max(bpk, opk);
    }
}

__device__ __forceinline__ void push_stage32(
    uint32_t pk, bool m, uint32_t* lds_stage, uint32_t& scnt,
    uint32_t& bpk, uint32_t& thresh_pk, int k, int lane
) {
    uint64_t bm = __ballot(m);
    if (bm != 0ULL) {
        uint32_t cnt = __popcll(bm);
        uint32_t lp = __popcll(bm & ((1ULL << lane) - 1ULL));
        if (scnt + cnt < 64u) {
            if (m) lds_stage[scnt + lp] = pk;
            scnt += cnt;
        } else {
            uint32_t fit = 64u - scnt;
            if (m && lp < fit) lds_stage[scnt + lp] = pk;
            __builtin_amdgcn_wave_barrier();
            uint32_t cpk = lds_stage[lane];
            wave64_bitonic_sort_u32(cpk, lane);
            wave64_knuth_merge_u32(bpk, cpk, lane);
            thresh_pk = __shfl(bpk, k - 1, 64);
            __builtin_amdgcn_wave_barrier();
            if (m && lp >= fit) lds_stage[lp - fit] = pk;
            scnt = cnt - fit;
        }
    }
}

__device__ __forceinline__ float tl_rand32_nozero(int64_t seed, int64_t pos, bool pos_is_64) {
    uint64_t s = static_cast<uint64_t>(seed);
    uint32_t k0 = static_cast<uint32_t>(s & 0xffffffffu);
    uint32_t k1 = static_cast<uint32_t>((s >> 32) & 0xffffffffu);
    uint32_t c0 = static_cast<uint32_t>(static_cast<uint64_t>(pos) & 0xffffffffu);
    uint32_t c1 = pos_is_64 ? static_cast<uint32_t>((static_cast<uint64_t>(pos) >> 32) & 0xffffffffu) : 0u;
    uint32_t c2 = 0u, c3 = 0u;
    constexpr uint32_t KEY_A = 0x9E3779B9u;
    constexpr uint32_t KEY_B = 0xBB67AE85u;
    constexpr uint32_t RND_A = 0xD2511F53u;
    constexpr uint32_t RND_B = 0xCD9E8D57u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        uint32_t _c0 = c0, _c2 = c2;
        c0 = __umulhi(RND_B, _c2) ^ c1 ^ k0;
        c2 = __umulhi(RND_A, _c0) ^ c3 ^ k1;
        c1 = RND_B * _c2;
        c3 = RND_A * _c0;
        k0 += KEY_A;
        k1 += KEY_B;
    }
    int32_t xi = static_cast<int32_t>(c0);
    if (xi < 0) xi = ~xi;
    float u = static_cast<float>(xi) * 4.6566127342e-10f;
    return fmaxf(u, 4.6566127342e-10f);
}

__device__ __forceinline__ uint32_t murmur3_rotl32(uint32_t v, int shift) {
    return (v << shift) | (v >> (32 - shift));
}

__device__ __forceinline__ uint32_t murmur3_mix(uint32_t h, uint32_t key) {
    key *= 0xCC9E2D51u;
    key = murmur3_rotl32(key, 15);
    key *= 0x1B873593u;
    h ^= key;
    h = murmur3_rotl32(h, 13);
    return h * 5u + 0xE6546B64u;
}

__device__ __forceinline__ uint32_t murmur3_fmix32(uint32_t h) {
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    return h ^ (h >> 16);
}

__device__ __forceinline__ uint32_t murmur3_hash32(int64_t seed, int64_t pos, uint32_t offset, uint32_t domain = 0u) {
    uint64_t su = static_cast<uint64_t>(seed);
    uint64_t pu = static_cast<uint64_t>(pos);
    uint32_t h = domain;
    h = murmur3_mix(h, static_cast<uint32_t>(su & 0xFFFFFFFFu));
    h = murmur3_mix(h, static_cast<uint32_t>((su >> 32) & 0xFFFFFFFFu));
    h = murmur3_mix(h, static_cast<uint32_t>(pu & 0xFFFFFFFFu));
    h = murmur3_mix(h, offset);
    return murmur3_fmix32(h ^ 16u);
}

__device__ __forceinline__ float murmur3_gumbel32(int64_t seed, int64_t pos, uint32_t token_id) {
    uint32_t r32 = murmur3_hash32(seed, pos, token_id, 0u);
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

__device__ __forceinline__ float wave64_max(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 64));
    return v;
}

__device__ __forceinline__ float wave64_sum(float v) {
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
    return v;
}

__device__ __forceinline__ void push_stage(
    uint64_t pk, bool m, uint64_t* lds_stage, uint32_t& scnt,
    uint64_t& bpk, uint64_t& thresh_pk, int k, int lane
) {
    uint64_t bm = __ballot(m);
    if (bm != 0ULL) {
        uint32_t cnt = __popcll(bm);
        uint32_t lp = __popcll(bm & ((1ULL << lane) - 1ULL));
        if (scnt + cnt < 64u) {
            if (m) lds_stage[scnt + lp] = pk;
            scnt += cnt;
        } else {
            uint32_t fit = 64u - scnt;
            if (m && lp < fit) lds_stage[scnt + lp] = pk;
            __builtin_amdgcn_wave_barrier();
            uint64_t cpk = lds_stage[lane];
            wave64_bitonic_sort_u64(cpk, lane);
            wave64_knuth_merge_u64(bpk, cpk, lane);
            thresh_pk = shfl_u64(bpk, k - 1);
            __builtin_amdgcn_wave_barrier();
            if (m && lp >= fit) lds_stage[lp - fit] = pk;
            scnt = cnt - fit;
        }
    }
}

// ============================================================================
// PART 1: FUSED VERIFY (Stage 1, Stage 2a, Stage 2b)
// ============================================================================
template <typename TargetT, bool DO_SOFTCAP, bool HAS_DRAFT_LOGITS>
__global__ void fused_verify_stage1_kernel(
    uint64_t* __restrict__ cand_pk,
    float* __restrict__ draft_local_max,
    float* __restrict__ draft_local_sumexp,
    int32_t* __restrict__ draft_sampled,
    int64_t* __restrict__ pos_out,
    const TargetT* __restrict__ target_logits,
    int64_t target_stride,
    const hip_bfloat16* __restrict__ draft_logits,
    int64_t draft_stride0,
    int64_t draft_stride1,
    const int32_t* __restrict__ draft_row_map,
    const int32_t* __restrict__ input_ids,
    const void* __restrict__ positions,
    const void* __restrict__ logits_indices,
    const void* __restrict__ expanded_idx_mapping,
    const int32_t* __restrict__ expanded_local_pos,
    const int32_t* __restrict__ prefill_len,
    const float* __restrict__ temp_ptr,
    const float* __restrict__ draft_temp_ptr,
    const int32_t* __restrict__ top_k_ptr,
    float mult,
    float soft_cap_temp,
    int32_t vocab_size,
    int32_t num_logits,
    int32_t S,
    int32_t pos_is_64,
    int32_t lidx_is_64,
    int32_t imap_is_64
) {
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    const int lane = threadIdx.x;

    const int32_t req_state_idx = static_cast<int32_t>(load_i32_or_i64(expanded_idx_mapping, row, imap_is_64));
    const int32_t local_pos = expanded_local_pos[row];

    if (blk == 0 && lane == 0) {
        int64_t tok_idx = load_i32_or_i64(logits_indices, row, lidx_is_64);
        int32_t tid_val = input_ids[tok_idx];
        int64_t p_val = load_i32_or_i64(positions, tok_idx, pos_is_64);
        int32_t plen = prefill_len[req_state_idx];
        if (local_pos > 0 && (p_val - static_cast<int64_t>(local_pos) < static_cast<int64_t>(plen))) {
            tid_val = -1;
        }
        draft_sampled[row] = tid_val;
        pos_out[row] = p_val;
    }

    const float temp = temp_ptr[req_state_idx];
    const float dtemp = draft_temp_ptr[req_state_idx];  // stock: draft logits / draft temperature
    int32_t k = top_k_ptr[req_state_idx];
    if (k < 1) k = 1;
    if (k > MAX_K) k = MAX_K;
    const bool is_bonus = (row + 1 >= num_logits) || (expanded_local_pos[row + 1] == 0);

    const int32_t raw_slice = (vocab_size + S - 1) / S;
    const int32_t slice_len = (raw_slice + 7) & ~7;
    const int32_t start = blk * slice_len;
    int32_t end = start + slice_len;
    if (end > vocab_size) end = vocab_size;
    const int32_t n_slice = (end > start) ? (end - start) : 0;

    const TargetT* __restrict__ trow = target_logits + static_cast<int64_t>(row) * target_stride;
    const bool do_draft = HAS_DRAFT_LOGITS && (!is_bonus) && (temp != 0.0f);
    const hip_bfloat16* __restrict__ drow_ptr = nullptr;
    if (do_draft) {
        int32_t dr = (draft_row_map != nullptr) ? draft_row_map[req_state_idx] : req_state_idx;
        if (dr < 0) dr = 0;
        drow_ptr = draft_logits + static_cast<int64_t>(dr) * draft_stride0 +
                   static_cast<int64_t>(local_pos) * draft_stride1;
    }

    const bool apply_temp = (temp != 0.0f && temp != 1.0f);
    const bool apply_dtemp = (dtemp != 1.0f);
    const float inv_dtemp = apply_dtemp ? (1.0f / dtemp) : 1.0f;

    const bool vec8_ok = (sizeof(TargetT) == 2) &&
                         ((reinterpret_cast<uintptr_t>(trow + start) & 15u) == 0u) &&
                         (!do_draft || ((reinterpret_cast<uintptr_t>(drow_ptr + start) & 15u) == 0u));
    const bool vec4_ok = (sizeof(TargetT) == 4) &&
                         ((reinterpret_cast<uintptr_t>(trow + start) & 15u) == 0u) &&
                         (!do_draft || ((reinterpret_cast<uintptr_t>(drow_ptr + start) & 7u) == 0u));

    uint64_t t1 = 0ULL, t2 = 0ULL;
    float d_max_local = -INFINITY;
    const int32_t n_vec8 = n_slice >> 3;
    const int32_t n_vec4 = n_slice >> 2;

    if (vec8_ok) {
        const uint4* __restrict__ tvec = reinterpret_cast<const uint4*>(trow + start);
        const uint4* __restrict__ dvec = do_draft ? reinterpret_cast<const uint4*>(drow_ptr + start) : nullptr;
        for (int32_t v_i = lane; v_i < n_vec8; v_i += 64) {
            uint4 tv = tvec[v_i];
            const uint16_t* tb = reinterpret_cast<const uint16_t*>(&tv);
            int32_t base_idx = start + (v_i << 3);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                uint64_t pk = pack_ki(bf16_bits_to_order_u32(tb[e]), base_idx + e);
                if (pk > t1) { t2 = t1; t1 = pk; }
                else if (pk > t2) { t2 = pk; }
            }
            if (do_draft) {
                uint4 dv4 = dvec[v_i];
                const uint16_t* db = reinterpret_cast<const uint16_t*>(&dv4);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float dv = bf16_bits_to_float(db[e]);
                    if (apply_dtemp) dv *= inv_dtemp;
                    d_max_local = fmaxf(d_max_local, dv);
                }
            }
        }
        int32_t tail_off = (n_vec8 << 3) + lane;
        if (tail_off < n_slice) {
            int32_t idx = start + tail_off;
            float v = static_cast<float>(trow[idx]);
            uint64_t pk = pack_ki(float_to_order_u32(v), idx);
            if (pk > t1) { t2 = t1; t1 = pk; }
            else if (pk > t2) { t2 = pk; }
            if (do_draft) {
                float dv = static_cast<float>(drow_ptr[idx]);
                if (apply_dtemp) dv *= inv_dtemp;
                d_max_local = fmaxf(d_max_local, dv);
            }
        }
    } else if (vec4_ok) {
        const float4* __restrict__ tvec = reinterpret_cast<const float4*>(trow + start);
        const uint2* __restrict__ dvec = do_draft ? reinterpret_cast<const uint2*>(drow_ptr + start) : nullptr;
        for (int32_t v_i = lane; v_i < n_vec4; v_i += 64) {
            float4 tv = tvec[v_i];
            float tf[4] = {tv.x, tv.y, tv.z, tv.w};
            int32_t base_idx = start + (v_i << 2);
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                uint64_t pk = pack_ki(float_to_order_u32(tf[e]), base_idx + e);
                if (pk > t1) { t2 = t1; t1 = pk; }
                else if (pk > t2) { t2 = pk; }
            }
            if (do_draft) {
                uint2 dv2 = dvec[v_i];
                const uint16_t* db = reinterpret_cast<const uint16_t*>(&dv2);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float dv = bf16_bits_to_float(db[e]);
                    if (apply_dtemp) dv *= inv_dtemp;
                    d_max_local = fmaxf(d_max_local, dv);
                }
            }
        }
        int32_t tail_off = (n_vec4 << 2) + lane;
        if (tail_off < n_slice) {
            int32_t idx = start + tail_off;
            float v = static_cast<float>(trow[idx]);
            uint64_t pk = pack_ki(float_to_order_u32(v), idx);
            if (pk > t1) { t2 = t1; t1 = pk; }
            else if (pk > t2) { t2 = pk; }
            if (do_draft) {
                float dv = static_cast<float>(drow_ptr[idx]);
                if (apply_dtemp) dv *= inv_dtemp;
                d_max_local = fmaxf(d_max_local, dv);
            }
        }
    } else {
        for (int32_t off = lane; off < n_slice; off += 64) {
            int32_t idx = start + off;
            float v = static_cast<float>(trow[idx]);
            uint64_t pk = pack_ki(float_to_order_u32(v), idx);
            if (pk > t1) { t2 = t1; t1 = pk; }
            else if (pk > t2) { t2 = pk; }
            if (do_draft) {
                float dv = static_cast<float>(drow_ptr[idx]);
                if (apply_dtemp) dv *= inv_dtemp;
                d_max_local = fmaxf(d_max_local, dv);
            }
        }
    }

    const int64_t out_base = (static_cast<int64_t>(row) * S + blk) * MAX_K;

    if (temp == 0.0f) {
        uint64_t gpk = t1;
        #pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            uint64_t opk = shfl_xor_u64(gpk, off);
            if (opk > gpk) gpk = opk;
        }
        if (lane == 0) {
            if (gpk != 0ULL) {
                float v = order_u32_to_float(unpack_key(gpk));
                if constexpr (DO_SOFTCAP) v = soft_cap_temp * tanhf((v * mult) / soft_cap_temp);
                gpk = pack_ki(float_to_order_u32(v), unpack_idx(gpk));
            }
            cand_pk[out_base] = gpk;
        }
        return;
    }

    uint64_t bpk = t1;
    uint64_t p2 = t2;
    wave64_bitonic_sort_u64(bpk, lane);
    wave64_bitonic_sort_u64(p2, lane);
    wave64_knuth_merge_u64(bpk, p2, lane);

    uint64_t thresh_pk = shfl_u64(bpk, k - 1);
    float wmax = do_draft ? wave64_max(d_max_local) : -INFINITY;

    __shared__ uint64_t lds_stage[64];
    uint32_t scnt = 0u;
    float d_sum_local = 0.0f;
    const bool can_have_more = (t2 > thresh_pk);
    const bool wave_needs_tpass2 = (__ballot(can_have_more) != 0ULL);

    if (vec8_ok) {
        const uint4* __restrict__ tvec = reinterpret_cast<const uint4*>(trow + start);
        const uint4* __restrict__ dvec = do_draft ? reinterpret_cast<const uint4*>(drow_ptr + start) : nullptr;
        const int32_t n_v_iters = (n_vec8 + 63) >> 6;
        for (int32_t vi = 0; vi < n_v_iters; ++vi) {
            int32_t v_i = (vi << 6) + lane;
            bool v_ok = (v_i < n_vec8);
            if (wave_needs_tpass2) {
                bool lane_t = v_ok && can_have_more;
                uint4 tv = lane_t ? tvec[v_i] : make_uint4(0, 0, 0, 0);
                const uint16_t* tb = reinterpret_cast<const uint16_t*>(&tv);
                int32_t base_idx = start + (v_i << 3);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    uint64_t pk = lane_t ? pack_ki(bf16_bits_to_order_u32(tb[e]), base_idx + e) : 0ULL;
                    bool m = lane_t && (pk > thresh_pk) && (pk != t1) && (pk != t2);
                    push_stage(pk, m, lds_stage, scnt, bpk, thresh_pk, k, lane);
                }
            }
            if (do_draft && wmax > -INFINITY && v_ok) {
                uint4 dv4 = dvec[v_i];
                const uint16_t* db = reinterpret_cast<const uint16_t*>(&dv4);
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float dv = bf16_bits_to_float(db[e]);
                    if (apply_dtemp) dv *= inv_dtemp;
                    d_sum_local += __expf(dv - wmax);
                }
            }
        }
        int32_t tail_off = (n_vec8 << 3) + lane;
        bool t_ok = (tail_off < n_slice);
        if (wave_needs_tpass2) {
            bool lane_t = t_ok && can_have_more;
            uint64_t pk = lane_t ? pack_ki(float_to_order_u32(static_cast<float>(trow[start + tail_off])), start + tail_off) : 0ULL;
            bool m = lane_t && (pk > thresh_pk) && (pk != t1) && (pk != t2);
            push_stage(pk, m, lds_stage, scnt, bpk, thresh_pk, k, lane);
        }
        if (do_draft && wmax > -INFINITY && t_ok) {
            float dv = static_cast<float>(drow_ptr[start + tail_off]);
            if (apply_dtemp) dv *= inv_dtemp;
            d_sum_local += __expf(dv - wmax);
        }
    } else if (vec4_ok) {
        const float4* __restrict__ tvec = reinterpret_cast<const float4*>(trow + start);
        const uint2* __restrict__ dvec = do_draft ? reinterpret_cast<const uint2*>(drow_ptr + start) : nullptr;
        const int32_t n_v_iters = (n_vec4 + 63) >> 6;
        for (int32_t vi = 0; vi < n_v_iters; ++vi) {
            int32_t v_i = (vi << 6) + lane;
            bool v_ok = (v_i < n_vec4);
            if (wave_needs_tpass2) {
                bool lane_t = v_ok && can_have_more;
                float4 tv = lane_t ? tvec[v_i] : make_float4(-INFINITY, -INFINITY, -INFINITY, -INFINITY);
                float tf[4] = {tv.x, tv.y, tv.z, tv.w};
                int32_t base_idx = start + (v_i << 2);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    uint64_t pk = lane_t ? pack_ki(float_to_order_u32(tf[e]), base_idx + e) : 0ULL;
                    bool m = lane_t && (pk > thresh_pk) && (pk != t1) && (pk != t2);
                    push_stage(pk, m, lds_stage, scnt, bpk, thresh_pk, k, lane);
                }
            }
            if (do_draft && wmax > -INFINITY && v_ok) {
                uint2 dv2 = dvec[v_i];
                const uint16_t* db = reinterpret_cast<const uint16_t*>(&dv2);
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float dv = bf16_bits_to_float(db[e]);
                    if (apply_dtemp) dv *= inv_dtemp;
                    d_sum_local += __expf(dv - wmax);
                }
            }
        }
        int32_t tail_off = (n_vec4 << 2) + lane;
        bool t_ok = (tail_off < n_slice);
        if (wave_needs_tpass2) {
            bool lane_t = t_ok && can_have_more;
            uint64_t pk = lane_t ? pack_ki(float_to_order_u32(static_cast<float>(trow[start + tail_off])), start + tail_off) : 0ULL;
            bool m = lane_t && (pk > thresh_pk) && (pk != t1) && (pk != t2);
            push_stage(pk, m, lds_stage, scnt, bpk, thresh_pk, k, lane);
        }
        if (do_draft && wmax > -INFINITY && t_ok) {
            float dv = static_cast<float>(drow_ptr[start + tail_off]);
            if (apply_dtemp) dv *= inv_dtemp;
            d_sum_local += __expf(dv - wmax);
        }
    } else {
        const int32_t n_iters = (n_slice + 63) >> 6;
        for (int32_t j = 0; j < n_iters; ++j) {
            int32_t off = (j << 6) + lane;
            bool ok = (off < n_slice);
            int32_t idx = start + off;
            if (wave_needs_tpass2) {
                bool lane_t = ok && can_have_more;
                uint64_t pk = lane_t ? pack_ki(float_to_order_u32(static_cast<float>(trow[idx])), idx) : 0ULL;
                bool m = lane_t && (pk > thresh_pk) && (pk != t1) && (pk != t2);
                push_stage(pk, m, lds_stage, scnt, bpk, thresh_pk, k, lane);
            }
            if (do_draft && wmax > -INFINITY && ok) {
                float dv = static_cast<float>(drow_ptr[idx]);
                if (apply_dtemp) dv *= inv_dtemp;
                d_sum_local += __expf(dv - wmax);
            }
        }
    }

    if (do_draft) {
        float wsum = wave64_sum(d_sum_local);
        if (lane == 0) {
            draft_local_max[row * S + blk] = wmax;
            draft_local_sumexp[row * S + blk] = wsum;
        }
    }

    if (scnt > 0u) {
        __builtin_amdgcn_wave_barrier();
        uint64_t cpk = (lane < static_cast<int>(scnt)) ? lds_stage[lane] : 0ULL;
        wave64_bitonic_sort_u64(cpk, lane);
        wave64_knuth_merge_u64(bpk, cpk, lane);
    }

    if (lane < k && bpk != 0ULL) {
        float v = order_u32_to_float(unpack_key(bpk));
        int32_t idx = unpack_idx(bpk);
        if constexpr (DO_SOFTCAP) {
            v = soft_cap_temp * tanhf((v * mult) / soft_cap_temp);
        }
        if (apply_temp) v = v / temp;
        bpk = pack_ki(float_to_order_u32(v), idx);
    } else {
        bpk = 0ULL;
    }

    cand_pk[out_base + lane] = bpk;
}

template <bool HAS_DRAFT_LOGITS, bool SYNTHETIC_MODE, int S2A_WAVES>
__global__ void fused_verify_stage2a_kernel(
    uint64_t* __restrict__ row_top_pk,
    float* __restrict__ row_tlse,
    float* __restrict__ row_dlse,
    uint32_t* __restrict__ row_acc,
    const uint64_t* __restrict__ cand_pk,
    const float* __restrict__ draft_local_max,
    const float* __restrict__ draft_local_sumexp,
    const int32_t* __restrict__ draft_sampled,
    const int64_t* __restrict__ pos_in,
    const hip_bfloat16* __restrict__ draft_logits,
    int64_t draft_stride0,
    int64_t draft_stride1,
    const int32_t* __restrict__ draft_row_map,
    const void* __restrict__ expanded_idx_mapping,
    const int32_t* __restrict__ expanded_local_pos,
    const float* __restrict__ temp_ptr,
    const float* __restrict__ draft_temp_ptr,
    const int64_t* __restrict__ seed_ptr,
    const int32_t* __restrict__ top_k_ptr,
    const float* __restrict__ synth_rates,
    int32_t num_logits,
    int32_t S,
    int32_t block_verification,
    int32_t pos_is_64,
    int32_t imap_is_64
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;

    const int32_t req_state_idx = static_cast<int32_t>(load_i32_or_i64(expanded_idx_mapping, row, imap_is_64));
    const int32_t local_pos = expanded_local_pos[row];
    const bool is_bonus = (row + 1 >= num_logits) || (expanded_local_pos[row + 1] == 0);
    const float temp = temp_ptr[req_state_idx];
    const float dtemp = draft_temp_ptr[req_state_idx];  // stock: draft logits / draft temperature
    const int64_t seed = seed_ptr[req_state_idx];
    int32_t k = top_k_ptr[req_state_idx];
    if (k < 1) k = 1;
    if (k > MAX_K) k = MAX_K;
    const bool is_greedy = (temp == 0.0f);

    const int64_t row_base = static_cast<int64_t>(row) * S * MAX_K;

    if (is_greedy) {
        if (wid == 0) {
            uint64_t best = 0ULL;
            for (int b = lane; b < S; b += 64) {
                uint64_t pk = cand_pk[row_base + static_cast<int64_t>(b) * MAX_K];
                if (pk > best) best = pk;
            }
            #pragma unroll
            for (int off = 32; off > 0; off >>= 1) {
                uint64_t opk = shfl_xor_u64(best, off);
                if (opk > best) best = opk;
            }
            if (lane == 0) {
                row_top_pk[static_cast<int64_t>(row) * MAX_K] = best;
                if (!is_bonus) {
                    int32_t dtok = draft_sampled[row + 1];
                    bool valid_d = (dtok >= 0);
                    bool acc;
                    if constexpr (SYNTHETIC_MODE) {
                        float u = tl_rand32_nozero(seed, pos_in[row], pos_is_64 != 0);
                        acc = valid_d && (u < synth_rates[local_pos]);
                    } else {
                        acc = valid_d && (unpack_idx(best) == dtok);
                    }
                    row_acc[row] = acc ? 1u : 0u;
                }
            }
        }
        return;
    }

    const int per_wave = (S + S2A_WAVES - 1) / S2A_WAVES;
    const int b_start = wid * per_wave;
    int b_end = b_start + per_wave;
    if (b_end > S) b_end = S;

    uint64_t bpk = 0ULL;
    if (b_start < b_end) {
        bpk = cand_pk[row_base + static_cast<int64_t>(b_start) * MAX_K + lane];
        if (b_start + 1 < b_end) {
            uint64_t next_pk = cand_pk[row_base + static_cast<int64_t>(b_start + 1) * MAX_K + lane];
            for (int b = b_start + 1; b < b_end; ++b) {
                uint64_t cur_pk = next_pk;
                if (b + 1 < b_end) {
                    next_pk = cand_pk[row_base + static_cast<int64_t>(b + 1) * MAX_K + lane];
                }
                wave64_knuth_merge_u64(bpk, cur_pk, lane);
            }
        }
    }

    __shared__ uint64_t lds_w[S2A_WAVES][MAX_K];
    if constexpr (S2A_WAVES == 16) {
        if (wid >= 8) lds_w[wid][lane] = bpk;
        __syncthreads();
        if (wid < 8) {
            wave64_knuth_merge_u64(bpk, lds_w[wid + 8][lane], lane);
            if (wid >= 4) lds_w[wid][lane] = bpk;
        }
        __syncthreads();
    } else {
        if (wid >= 4) lds_w[wid][lane] = bpk;
        __syncthreads();
    }
    if (wid < 4) {
        wave64_knuth_merge_u64(bpk, lds_w[wid + 4][lane], lane);
        if (wid >= 2) lds_w[wid][lane] = bpk;
    }
    __syncthreads();
    if (wid < 2) {
        wave64_knuth_merge_u64(bpk, lds_w[wid + 2][lane], lane);
        if (wid == 1) lds_w[1][lane] = bpk;
    }
    __syncthreads();

    if (wid == 0) {
        wave64_knuth_merge_u64(bpk, lds_w[1][lane], lane);
        if (lane >= k) bpk = 0ULL;
        row_top_pk[static_cast<int64_t>(row) * MAX_K + lane] = bpk;

        float top_v = (bpk != 0ULL) ? order_u32_to_float(unpack_key(bpk)) : -INFINITY;
        int32_t top_id = (bpk != 0ULL) ? unpack_idx(bpk) : 0x7FFFFFFF;

        float t_max = wave64_max(top_v);
        float t_exp = (bpk != 0ULL && t_max > -INFINITY && top_v > -INFINITY) ? __expf(top_v - t_max) : 0.0f;
        float t_sum = wave64_sum(t_exp);
        float t_lse = t_max + logf(t_sum);

        if (!is_bonus) {
            int32_t dtok = draft_sampled[row + 1];
            bool valid_d = (dtok >= 0);

            uint64_t match_m = __ballot(bpk != 0ULL && top_id == dtok);
            float t_logit = -INFINITY;
            if (match_m != 0ULL) {
                int ml = __ffsll(static_cast<unsigned long long>(match_m)) - 1;
                t_logit = __shfl(top_v, ml, 64);
            }

            float d_lse = 0.0f;
            float d_lp = 0.0f;
            if constexpr (HAS_DRAFT_LOGITS) {
                float dmax_l = -INFINITY;
                for (int b = lane; b < S; b += 64) {
                    dmax_l = fmaxf(dmax_l, draft_local_max[row * S + b]);
                }
                float dgmax = wave64_max(dmax_l);
                float dterm = 0.0f;
                if (dgmax > -INFINITY) {
                    for (int b = lane; b < S; b += 64) {
                        float dm = draft_local_max[row * S + b];
                        float ds = draft_local_sumexp[row * S + b];
                        dterm += ds * __expf(dm - dgmax);
                    }
                }
                d_lse = dgmax + logf(wave64_sum(dterm));
                if (lane == 0 && valid_d) {
                    int32_t dr = (draft_row_map != nullptr) ? draft_row_map[req_state_idx] : req_state_idx;
                    if (dr < 0) dr = 0;
                    float dl = static_cast<float>(
                        draft_logits[static_cast<int64_t>(dr) * draft_stride0 +
                                     static_cast<int64_t>(local_pos) * draft_stride1 + dtok]);
                    if (dtemp != 1.0f) dl = dl / dtemp;
                    d_lp = dl - d_lse;
                }
            }

            if (lane == 0) {
                row_tlse[row] = t_lse;
                row_dlse[row] = d_lse;
                if (block_verification && !SYNTHETIC_MODE) {
                    float log_ratio = valid_d ? ((t_logit - t_lse) - d_lp) : 0.0f;
                    row_acc[row] = __float_as_uint(log_ratio);
                } else {
                    bool acc = false;
                    if (valid_d) {
                        float u = tl_rand32_nozero(seed, pos_in[row], pos_is_64 != 0);
                        if constexpr (SYNTHETIC_MODE) {
                            acc = (u < synth_rates[local_pos]);
                        } else {
                            float t_lp = t_logit - t_lse;
                            acc = (t_lp > logf(u) + d_lp);
                        }
                    }
                    row_acc[row] = acc ? 1u : 0u;
                }
            }
        }
    }
}

template <bool HAS_DRAFT_LOGITS, bool BLOCK_VERIFICATION>
__global__ void fused_verify_stage2b_kernel(
    int64_t* __restrict__ sampled,
    int64_t sampled_stride,
    int32_t* __restrict__ num_sampled_out,
    int32_t* __restrict__ num_rejected_out,
    const uint64_t* __restrict__ row_top_pk,
    const float* __restrict__ row_tlse,
    const float* __restrict__ row_dlse,
    const uint32_t* __restrict__ row_acc,
    const int32_t* __restrict__ draft_sampled,
    const int64_t* __restrict__ pos_in,
    const hip_bfloat16* __restrict__ draft_logits,
    int64_t draft_stride0,
    int64_t draft_stride1,
    const int32_t* __restrict__ draft_row_map,
    const int32_t* __restrict__ cu_num_logits,
    const void* __restrict__ idx_mapping,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ prefill_len,
    const float* __restrict__ temp_ptr,
    const float* __restrict__ draft_temp_ptr,
    const int64_t* __restrict__ seed_ptr,
    const void* __restrict__ req_draft_tokens,
    int64_t req_draft_stride,
    int32_t req_draft_cols,
    int32_t req_draft_is_64,
    int64_t* __restrict__ num_drafted_out,
    int64_t* __restrict__ num_verified_out,
    int32_t pos_is_64,
    int32_t imap_is_64
) {
    const int req = blockIdx.x;
    const int lane = threadIdx.x;

    const int32_t req_state_idx = static_cast<int32_t>(load_i32_or_i64(idx_mapping, req, imap_is_64));
    const int32_t start_idx = cu_num_logits[req];
    const int32_t end_idx = cu_num_logits[req + 1];
    const int32_t num_rows = end_idx - start_idx;
    const int32_t num_draft = num_rows - 1;
    const float temp = temp_ptr[req_state_idx];
    const float dtemp = draft_temp_ptr[req_state_idx];  // stock: draft logits / draft temperature
    const int64_t seed = seed_ptr[req_state_idx];

    int32_t rej_step = 0;
    float cum_log_p_rej = 0.0f;

    if constexpr (BLOCK_VERIFICATION) {
        if (temp == 0.0f) {
            for (int i = 0; i < num_draft; ++i) {
                if (row_acc[start_idx + i] != 0u) {
                    rej_step = i + 1;
                } else {
                    break;
                }
            }
        } else {
            float log_p = 0.0f;
            int32_t dr = (draft_row_map != nullptr) ? draft_row_map[req_state_idx] : req_state_idx;
            if (dr < 0) dr = 0;
            for (int i = 0; i < num_draft; ++i) {
                int32_t r_i = start_idx + i;
                int32_t dtok = draft_sampled[r_i + 1];
                if (dtok < 0) break;
                float log_ratio = __uint_as_float(row_acc[r_i]);
                log_p = fminf(log_p + log_ratio, 0.0f);
                float prefix_joint_ratio = expf(log_p);
                int32_t next_dtok = (i < num_draft - 1) ? draft_sampled[r_i + 2] : -1;
                float h;
                if (next_dtok >= 0) {
                    uint64_t npk = row_top_pk[static_cast<int64_t>(r_i + 1) * MAX_K + lane];
                    float n_tlse = row_tlse[r_i + 1];
                    float residual_mass;
                    if constexpr (HAS_DRAFT_LOGITS) {
                        float m_b = (npk != 0ULL) ? expf(order_u32_to_float(unpack_key(npk)) - n_tlse) : 0.0f;
                        float m_s = 0.0f;
                        if (npk != 0ULL) {
                            int32_t nid = unpack_idx(npk);
                            float dl = static_cast<float>(
                                draft_logits[static_cast<int64_t>(dr) * draft_stride0 +
                                             static_cast<int64_t>(i + 1) * draft_stride1 + nid]);
                            if (dtemp != 1.0f) dl = dl / dtemp;
                            m_s = expf(dl - row_dlse[r_i + 1]);
                        }
                        residual_mass = wave64_sum(fmaxf(prefix_joint_ratio * m_b - m_s, 0.0f));
                    } else {
                        int32_t nid = (npk != 0ULL) ? unpack_idx(npk) : 0x7FFFFFFF;
                        uint64_t mm = __ballot(npk != 0ULL && nid == next_dtok);
                        float nt_logit = -INFINITY;
                        if (mm != 0ULL) {
                            int ml = __ffsll(static_cast<unsigned long long>(mm)) - 1;
                            float nv = order_u32_to_float(unpack_key(npk));
                            nt_logit = __shfl(nv, ml, 64);
                        }
                        float m_b = expf(nt_logit - n_tlse);
                        residual_mass = prefix_joint_ratio * (1.0f - m_b);
                    }
                    float denom = residual_mass + 1.0f - prefix_joint_ratio;
                    h = (denom > 0.0f) ? (residual_mass / denom) : 1.0f;
                } else {
                    h = prefix_joint_ratio;
                }
                int64_t step_seed = seed ^ (static_cast<int64_t>(i) << 32);
                float u = tl_rand32_nozero(step_seed, pos_in[r_i], pos_is_64 != 0);
                if (u <= h) {
                    rej_step = i + 1;
                    cum_log_p_rej = log_p;
                }
            }
        }
    } else {
        for (int i = 0; i < num_draft; ++i) {
            if (row_acc[start_idx + i] != 0u) {
                rej_step = i + 1;
            } else {
                break;
            }
        }
    }

    if (lane == 0) {
        for (int i = 0; i < rej_step; ++i) {
            sampled[req * sampled_stride + i] = static_cast<int64_t>(draft_sampled[start_idx + i + 1]);
        }
        bool is_chunked = (seq_lens[req] < prefill_len[req_state_idx]);
        int32_t ns = is_chunked ? 0 : (rej_step + 1);
        int32_t nr = is_chunked ? 0 : (num_rows - ns);
        num_sampled_out[req] = ns;
        num_rejected_out[req] = nr;
        if (req_draft_tokens != nullptr && num_drafted_out != nullptr && num_verified_out != nullptr) {
            int64_t nd = 0;
            int64_t base_off = static_cast<int64_t>(req_state_idx) * req_draft_stride;
            for (int32_t c = 0; c < req_draft_cols; ++c) {
                if (load_i32_or_i64(req_draft_tokens, base_off + c, req_draft_is_64) != -1LL) {
                    ++nd;
                }
            }
            int64_t nif = static_cast<int64_t>(num_draft);
            num_drafted_out[req] = nd;
            num_verified_out[req] = (nif < nd) ? nif : nd;
        }
    }

    const int32_t row = start_idx + rej_step;
    const bool is_bonus = (rej_step == num_draft);
    uint64_t bpk = row_top_pk[static_cast<int64_t>(row) * MAX_K + lane];

    if (temp == 0.0f) {
        if (lane == 0) {
            sampled[req * sampled_stride + rej_step] = static_cast<int64_t>(unpack_idx(bpk));
        }
        return;
    }

    const int32_t dtok = is_bonus ? -1 : draft_sampled[row + 1];
    const bool valid_rej_draft = (!is_bonus) && (dtok >= 0);
    float top_v = (bpk != 0ULL) ? order_u32_to_float(unpack_key(bpk)) : -INFINITY;
    int32_t top_id = (bpk != 0ULL) ? unpack_idx(bpk) : 0x7FFFFFFF;
    float res_logit = -INFINITY;

    if (bpk != 0ULL && top_v > -INFINITY) {
        if (is_bonus || !valid_rej_draft) {
            res_logit = top_v;
        } else if constexpr (HAS_DRAFT_LOGITS) {
            int32_t dr = (draft_row_map != nullptr) ? draft_row_map[req_state_idx] : req_state_idx;
            if (dr < 0) dr = 0;
            float dl = static_cast<float>(
                draft_logits[static_cast<int64_t>(dr) * draft_stride0 +
                             static_cast<int64_t>(rej_step) * draft_stride1 + top_id]);
            if (dtemp != 1.0f) dl = dl / dtemp;
            float t_lp = top_v - row_tlse[row];
            if constexpr (BLOCK_VERIFICATION) {
                if (rej_step > 0) t_lp += cum_log_p_rej;
            }
            float d_lp = dl - row_dlse[row];
            float ratio = expf(d_lp - t_lp);
            res_logit = (ratio < 1.0f) ? (t_lp + log1pf(-ratio)) : -INFINITY;
        } else {
            res_logit = (top_id != dtok) ? top_v : -INFINITY;
        }
    }

    uint64_t spk = 0ULL;
    if (res_logit > -INFINITY) {
        float g = murmur3_gumbel32(seed, pos_in[row], static_cast<uint32_t>(top_id));
        spk = pack_ki(float_to_order_u32(res_logit + g), top_id);
    }

    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        uint64_t opk = shfl_xor_u64(spk, off);
        if (opk > spk) spk = opk;
    }
    if (lane == 0) {
        sampled[req * sampled_stride + rej_step] = (spk == 0ULL) ? 0LL : static_cast<int64_t>(unpack_idx(spk));
    }
}

extern "C" int fused_verify_launch(
    int64_t* sampled,
    int64_t sampled_stride,
    int32_t* num_sampled_out,
    int32_t* num_rejected_out,
    uint64_t* cand_pk,
    uint64_t* row_top_pk,
    float* row_tlse,
    float* row_dlse,
    uint32_t* row_acc,
    float* draft_local_max,
    float* draft_local_sumexp,
    int32_t* draft_sampled,
    int64_t* pos_buf,
    const void* target_logits,
    int64_t target_stride,
    int32_t target_is_bf16,
    int32_t do_softcap,
    float mult,
    float soft_cap_temp,
    const void* draft_logits,
    int64_t draft_stride0,
    int64_t draft_stride1,
    const int32_t* draft_row_map,
    int32_t has_draft_logits,
    const int32_t* input_ids,
    const void* positions,
    const void* logits_indices,
    const int32_t* cu_num_logits,
    const void* idx_mapping,
    const void* expanded_idx_mapping,
    const int32_t* expanded_local_pos,
    const int32_t* seq_lens,
    const int32_t* prefill_len,
    const float* temp_ptr,
    const float* draft_temp_ptr,
    const int64_t* seed_ptr,
    const int32_t* top_k_ptr,
    const float* synth_rates,
    int32_t synthetic_mode,
    int32_t block_verification,
    int32_t vocab_size,
    int32_t num_logits,
    int32_t num_reqs,
    int32_t S,
    const void* req_draft_tokens,
    int64_t req_draft_stride,
    int32_t req_draft_cols,
    int32_t req_draft_is_64,
    int64_t* num_drafted_out,
    int64_t* num_verified_out,
    int32_t pos_is_64,
    int32_t lidx_is_64,
    int32_t imap_is_64,
    void* stream_ptr
) {
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);

    dim3 g1(static_cast<unsigned>(S), static_cast<unsigned>(num_logits));
    dim3 b1(64);
    #define LAUNCH_S1(T, SC, HD) \
        hipLaunchKernelGGL( \
            (fused_verify_stage1_kernel<T, SC, HD>), g1, b1, 0, stream, \
            cand_pk, draft_local_max, draft_local_sumexp, draft_sampled, pos_buf, \
            reinterpret_cast<const T*>(target_logits), target_stride, \
            reinterpret_cast<const hip_bfloat16*>(draft_logits), \
            draft_stride0, draft_stride1, draft_row_map, \
            input_ids, positions, logits_indices, \
            expanded_idx_mapping, expanded_local_pos, prefill_len, \
            temp_ptr, draft_temp_ptr, top_k_ptr, mult, soft_cap_temp, vocab_size, num_logits, S, \
            pos_is_64, lidx_is_64, imap_is_64)

    if (target_is_bf16) {
        if (do_softcap) {
            if (has_draft_logits) { LAUNCH_S1(hip_bfloat16, true, true); }
            else                  { LAUNCH_S1(hip_bfloat16, true, false); }
        } else {
            if (has_draft_logits) { LAUNCH_S1(hip_bfloat16, false, true); }
            else                  { LAUNCH_S1(hip_bfloat16, false, false); }
        }
    } else {
        if (do_softcap) {
            if (has_draft_logits) { LAUNCH_S1(float, true, true); }
            else                  { LAUNCH_S1(float, true, false); }
        } else {
            if (has_draft_logits) { LAUNCH_S1(float, false, true); }
            else                  { LAUNCH_S1(float, false, false); }
        }
    }
    #undef LAUNCH_S1

    dim3 g2a(static_cast<unsigned>(num_logits));
    #define LAUNCH_S2A(HD, SY, W) \
        hipLaunchKernelGGL( \
            (fused_verify_stage2a_kernel<HD, SY, W>), g2a, dim3((W) * 64), 0, stream, \
            row_top_pk, row_tlse, row_dlse, row_acc, \
            cand_pk, draft_local_max, draft_local_sumexp, draft_sampled, pos_buf, \
            reinterpret_cast<const hip_bfloat16*>(draft_logits), \
            draft_stride0, draft_stride1, draft_row_map, \
            expanded_idx_mapping, expanded_local_pos, \
            temp_ptr, draft_temp_ptr, seed_ptr, top_k_ptr, synth_rates, num_logits, S, block_verification, pos_is_64, imap_is_64)

    if (S >= 128) {
        if (has_draft_logits) {
            if (synthetic_mode) { LAUNCH_S2A(true, true, 16); }
            else                { LAUNCH_S2A(true, false, 16); }
        } else {
            if (synthetic_mode) { LAUNCH_S2A(false, true, 16); }
            else                { LAUNCH_S2A(false, false, 16); }
        }
    } else {
        if (has_draft_logits) {
            if (synthetic_mode) { LAUNCH_S2A(true, true, 8); }
            else                { LAUNCH_S2A(true, false, 8); }
        } else {
            if (synthetic_mode) { LAUNCH_S2A(false, true, 8); }
            else                { LAUNCH_S2A(false, false, 8); }
        }
    }
    #undef LAUNCH_S2A

    dim3 g2b(static_cast<unsigned>(num_reqs));
    dim3 b2b(64);
    #define LAUNCH_S2B(HD, BV) \
        hipLaunchKernelGGL( \
            (fused_verify_stage2b_kernel<HD, BV>), g2b, b2b, 0, stream, \
            sampled, sampled_stride, num_sampled_out, num_rejected_out, \
            row_top_pk, row_tlse, row_dlse, row_acc, draft_sampled, pos_buf, \
            reinterpret_cast<const hip_bfloat16*>(draft_logits), \
            draft_stride0, draft_stride1, draft_row_map, \
            cu_num_logits, idx_mapping, seq_lens, prefill_len, temp_ptr, draft_temp_ptr, seed_ptr, \
            req_draft_tokens, req_draft_stride, req_draft_cols, req_draft_is_64, \
            num_drafted_out, num_verified_out, pos_is_64, imap_is_64)

    if (has_draft_logits) {
        if (block_verification && !synthetic_mode) { LAUNCH_S2B(true, true); }
        else                                       { LAUNCH_S2B(true, false); }
    } else {
        if (block_verification && !synthetic_mode) { LAUNCH_S2B(false, true); }
        else                                       { LAUNCH_S2B(false, false); }
    }
    #undef LAUNCH_S2B

    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// PART 2: FUSED MULTI-GROUP map_to_kernel_block_table (replaces 4-5 launches -> 1!)
// ============================================================================
struct BlockTableMapDesc {
    const int32_t* in_ptr[MAX_GROUPS];
    int32_t* out_ptr[MAX_GROUPS];
    int32_t rows[MAX_GROUPS];
    int32_t cols[MAX_GROUPS];
    int32_t in_stride0[MAX_GROUPS];
    int32_t out_stride0[MAX_GROUPS];
    int32_t bpk[MAX_GROUPS];   // blocks_per_kv_block
    int32_t alpha[MAX_GROUPS]; // kernel_block_stride or bpk
};

__global__ void fused_map_block_tables_kernel(BlockTableMapDesc desc) {
    const int g = blockIdx.y;
    const int rows = desc.rows[g];
    const int cols = desc.cols[g];
    const int bpk = desc.bpk[g];
    const int alpha = desc.alpha[g];
    const int total = rows * cols * bpk;
    const int in_s0 = desc.in_stride0[g];
    const int out_s0 = desc.out_stride0[g];
    const int32_t* __restrict__ in_p = desc.in_ptr[g];
    int32_t* __restrict__ out_p = desc.out_ptr[g];

    const int stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int o = idx % bpk;
        int rc = idx / bpk;
        int c = rc % cols;
        int r = rc / cols;
        int32_t val = in_p[r * in_s0 + c];
        out_p[r * out_s0 + c * bpk + o] = val * alpha + o;
    }
}

extern "C" int fused_map_block_tables_launch(
    int32_t num_groups,
    const uint64_t* in_ptrs,
    const uint64_t* out_ptrs,
    const int32_t* rows_arr,
    const int32_t* cols_arr,
    const int32_t* in_stride0_arr,
    const int32_t* out_stride0_arr,
    const int32_t* bpk_arr,
    const int32_t* alpha_arr,
    void* stream_ptr
) {
    if (num_groups <= 0 || num_groups > MAX_GROUPS) return -1;
    BlockTableMapDesc desc{};
    int max_total = 1;
    for (int g = 0; g < num_groups; ++g) {
        desc.in_ptr[g] = reinterpret_cast<const int32_t*>(in_ptrs[g]);
        desc.out_ptr[g] = reinterpret_cast<int32_t*>(out_ptrs[g]);
        desc.rows[g] = rows_arr[g];
        desc.cols[g] = cols_arr[g];
        desc.in_stride0[g] = in_stride0_arr[g];
        desc.out_stride0[g] = out_stride0_arr[g];
        desc.bpk[g] = bpk_arr[g];
        desc.alpha[g] = alpha_arr[g];
        int tot = rows_arr[g] * cols_arr[g] * bpk_arr[g];
        if (tot > max_total) max_total = tot;
    }
    int blocks_x = (max_total + 255) / 256;
    if (blocks_x > 64) blocks_x = 64;
    dim3 grid(static_cast<unsigned>(blocks_x), static_cast<unsigned>(num_groups));
    dim3 block(256);
    hipLaunchKernelGGL(fused_map_block_tables_kernel, grid, block, 0, reinterpret_cast<hipStream_t>(stream_ptr), desc);
    return static_cast<int>(hipGetLastError());
}

// ============================================================================
// PART 4: SHARDED-VOCAB P2P FUSED VERIFY (Eliminates 3.23 MB lm_head all_gather)
// ============================================================================
static constexpr int SHARD_MAX_PEERS = 8;
static constexpr int SHARD_MAX_LOGITS = 64;
static constexpr int SHARD_SLOTS = 4;
static constexpr int SHARD_ROW_U64 = 72; // 64 top_pk + 1 packed (dmax,dsum) + 7 pad = 576 B (9x64 B)
static constexpr int SHARD_PEER_PAYLOAD_U64 = SHARD_MAX_LOGITS * SHARD_ROW_U64; // 4608 u64
static constexpr int SHARD_PEER_FLAG_U64 = SHARD_MAX_LOGITS;                    // 64 u64
static constexpr int SHARD_PEER_STRIDE_U64 = SHARD_PEER_PAYLOAD_U64 + SHARD_PEER_FLAG_U64; // 4672 u64
static constexpr int SHARD_SLOT_STRIDE_U64 = SHARD_MAX_PEERS * SHARD_PEER_STRIDE_U64;      // 37376 u64
static constexpr uint64_t SHARD_POLL_TIMEOUT_TICKS = 500000000ULL; // ~5s @ 100MHz wall_clock64

struct PeerPtrTable {
    uint64_t* ptr[SHARD_MAX_PEERS];
};

extern "C" int64_t fused_verify_sharded_peer_nbytes() {
    return static_cast<int64_t>(SHARD_SLOTS) * SHARD_SLOT_STRIDE_U64 * static_cast<int64_t>(sizeof(uint64_t));
}

static FlFail g_fl_fail = {};   // the fused layer's health words (set once a process, before the first launch)
extern "C" void fused_verify_set_fail(const uint64_t* hw, int32_t rank, int32_t tp) {
    for (int p = 0; p < 8; ++p) g_fl_fail.hw[p] = (p < tp) ? reinterpret_cast<int32_t*>(hw[p]) : nullptr;
    g_fl_fail.rank = rank;
    g_fl_fail.tp = tp;
}

template <typename TargetT, bool DO_SOFTCAP, bool HAS_DRAFT_LOGITS, bool SYNTHETIC_MODE>
__global__ void fused_verify_sharded_s12a_kernel(
    uint64_t* __restrict__ row_top_pk,
    float* __restrict__ row_tlse,
    float* __restrict__ row_dlse,
    uint32_t* __restrict__ row_acc,
    PeerPtrTable peers,
    int32_t my_rank,
    int32_t tp_size,
    uint64_t step_tag,
    int32_t* __restrict__ draft_sampled,
    int64_t* __restrict__ pos_out,
    const TargetT* __restrict__ local_target_logits,
    int64_t local_target_stride,
    int32_t vocab_start,
    int32_t local_valid_v,
    const hip_bfloat16* __restrict__ draft_logits,
    int64_t draft_stride0,
    int64_t draft_stride1,
    const int32_t* __restrict__ draft_row_map,
    const int32_t* __restrict__ input_ids,
    const void* __restrict__ positions,
    const void* __restrict__ logits_indices,
    const void* __restrict__ expanded_idx_mapping,
    const int32_t* __restrict__ expanded_local_pos,
    const int32_t* __restrict__ prefill_len,
    const float* __restrict__ temp_ptr,
    const float* __restrict__ draft_temp_ptr,
    const int64_t* __restrict__ seed_ptr,
    const int32_t* __restrict__ top_k_ptr,
    const float* __restrict__ synth_rates,
    float mult,
    float soft_cap_temp,
    int32_t num_logits,
    int32_t block_verification,
    int32_t pos_is_64,
    int32_t lidx_is_64,
    int32_t imap_is_64,
    FlFail ff
) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;   // 0..7
    const int lane = tid & 63;  // 0..63

    const int32_t req_state_idx = static_cast<int32_t>(load_i32_or_i64(expanded_idx_mapping, row, imap_is_64));
    const int32_t local_pos = expanded_local_pos[row];
    const float temp = temp_ptr[req_state_idx];
    const float dtemp = draft_temp_ptr[req_state_idx];  // stock: draft logits / draft temperature
    const int64_t seed = seed_ptr[req_state_idx];
    const bool is_bonus = (row + 1 >= num_logits) || (expanded_local_pos[row + 1] == 0);
    const bool is_greedy = (temp == 0.0f);

    __shared__ int lds_need_topk;
    int64_t my_pos = 0;
    if (wid == 0 && lane == 0) {
        int64_t tok_idx = load_i32_or_i64(logits_indices, row, lidx_is_64);
        int32_t tid_val = input_ids[tok_idx];
        my_pos = load_i32_or_i64(positions, tok_idx, pos_is_64);
        int32_t plen = prefill_len[req_state_idx];
        if (local_pos > 0 && (my_pos - static_cast<int64_t>(local_pos) < static_cast<int64_t>(plen))) {
            tid_val = -1;
        }
        draft_sampled[row] = tid_val;
        pos_out[row] = my_pos;

        if constexpr (SYNTHETIC_MODE) {
            auto synth_step_acc = [&](int32_t r_step, int32_t lpos_step) -> bool {
                int64_t next_tidx = load_i32_or_i64(logits_indices, r_step + 1, lidx_is_64);
                int32_t dt = input_ids[next_tidx];
                int64_t npos = load_i32_or_i64(positions, next_tidx, pos_is_64);
                if (npos - static_cast<int64_t>(lpos_step + 1) < static_cast<int64_t>(plen)) dt = -1;
                if (dt < 0) return false;
                int64_t tidx_i = load_i32_or_i64(logits_indices, r_step, lidx_is_64);
                int64_t p_i = load_i32_or_i64(positions, tidx_i, pos_is_64);
                float u = tl_rand32_nozero(seed, p_i, pos_is_64 != 0);
                return (u < synth_rates[lpos_step]);
            };
            bool self_acc = false;
            if (!is_bonus) {
                self_acc = synth_step_acc(row, local_pos);
                row_acc[row] = self_acc ? 1u : 0u;
            }
            int need = (!is_bonus && self_acc) ? 0 : 1;
            if (need) {
                int32_t req_start = row - local_pos;
                for (int32_t lp = 0; lp < local_pos; ++lp) {
                    if (!synth_step_acc(req_start + lp, lp)) {
                        need = 0;
                        break;
                    }
                }
            }
            lds_need_topk = need;
        }
    }
    if constexpr (SYNTHETIC_MODE) {
        __syncthreads();
        if (!lds_need_topk) return;
    }

    int32_t k = top_k_ptr[req_state_idx];
    if (k < 1) k = 1;
    if (k > MAX_K) k = MAX_K;

    const int32_t raw_slice = (local_valid_v + 7) / 8;
    const int32_t slice_len = (raw_slice + 7) & ~7;
    const int32_t start = wid * slice_len;
    int32_t end = start + slice_len;
    if (end > local_valid_v) end = local_valid_v;
    const int32_t n_slice = (end > start) ? (end - start) : 0;

    const TargetT* __restrict__ trow = local_target_logits + static_cast<int64_t>(row) * local_target_stride;
    const bool do_draft = HAS_DRAFT_LOGITS && (!is_bonus) && (!is_greedy);
    const hip_bfloat16* __restrict__ drow_ptr = nullptr;
    if (do_draft) {
        int32_t dr = (draft_row_map != nullptr) ? draft_row_map[req_state_idx] : req_state_idx;
        if (dr < 0) dr = 0;
        drow_ptr = draft_logits + static_cast<int64_t>(dr) * draft_stride0 +
                   static_cast<int64_t>(local_pos) * draft_stride1 + vocab_start;
    }

    const bool apply_temp = (temp != 0.0f && temp != 1.0f);
    const bool apply_dtemp = (dtemp != 1.0f);
    const float inv_dtemp = apply_dtemp ? (1.0f / dtemp) : 1.0f;

    const bool vec8_ok = (sizeof(TargetT) == 2) &&
                         ((reinterpret_cast<uintptr_t>(trow + start) & 15u) == 0u) &&
                         (!do_draft || ((reinterpret_cast<uintptr_t>(drow_ptr + start) & 15u) == 0u));
    const bool vec4_ok = (sizeof(TargetT) == 4) &&
                         ((reinterpret_cast<uintptr_t>(trow + start) & 15u) == 0u) &&
                         (!do_draft || ((reinterpret_cast<uintptr_t>(drow_ptr + start) & 7u) == 0u));

    __shared__ uint64_t lds_pk[8][MAX_K];
    __shared__ float lds_dmax[8];
    __shared__ float lds_dsum[8];

    uint64_t bpk = 0ULL;

    if constexpr (sizeof(TargetT) == 2) {
        if (vec8_ok && local_valid_v <= 65536) {
            uint32_t t1 = 0u;
            uint32_t t2 = 0u;
            float d_max_local = -INFINITY;

            auto update_top2_u32 = [&](uint32_t pk) {
                uint32_t hi = max(t1, pk);
                uint32_t lo = min(t1, pk);
                t1 = hi;
                t2 = max(t2, lo);
            };

            const int32_t n_vec8 = n_slice >> 3;
            const uint4* __restrict__ t_v8 = reinterpret_cast<const uint4*>(trow + start);
            const uint4* __restrict__ d_v8 = do_draft ? reinterpret_cast<const uint4*>(drow_ptr + start) : nullptr;
            for (int32_t j = lane; j < n_vec8; j += 64) {
                uint4 tv = t_v8[j];
                uint16_t base_l = static_cast<uint16_t>(start + (j << 3));
                uint32_t w[4] = {tv.x, tv.y, tv.z, tv.w};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint16_t b0 = static_cast<uint16_t>(w[u] & 0xFFFFu);
                    uint16_t b1 = static_cast<uint16_t>(w[u] >> 16);
                    update_top2_u32(pack_ki32(bf16_bits_to_order_u16(b0), static_cast<uint16_t>(base_l + 2 * u)));
                    update_top2_u32(pack_ki32(bf16_bits_to_order_u16(b1), static_cast<uint16_t>(base_l + 2 * u + 1)));
                }
                if (do_draft) {
                    uint4 dv = d_v8[j];
                    uint32_t dw[4] = {dv.x, dv.y, dv.z, dv.w};
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float f0 = bf16_bits_to_float(static_cast<uint16_t>(dw[u] & 0xFFFFu));
                        float f1 = bf16_bits_to_float(static_cast<uint16_t>(dw[u] >> 16));
                        d_max_local = fmaxf(d_max_local, fmaxf(f0, f1));
                    }
                }
            }
            int32_t tail_off = (n_vec8 << 3) + lane;
            if (tail_off < n_slice) {
                int32_t idx = start + tail_off;
                uint16_t b = *reinterpret_cast<const uint16_t*>(trow + idx);
                update_top2_u32(pack_ki32(bf16_bits_to_order_u16(b), static_cast<uint16_t>(idx)));
                if (do_draft) {
                    float dv = static_cast<float>(drow_ptr[idx]);
                    d_max_local = fmaxf(d_max_local, dv);
                }
            }

            if (do_draft && apply_dtemp && d_max_local > -INFINITY) {
                d_max_local *= inv_dtemp;
            }
            float wmax = do_draft ? wave64_max(d_max_local) : -INFINITY;

            uint32_t bpk32 = t1;
            wave64_bitonic_sort_u32(bpk32, lane);
            if (k > 1 && !is_greedy) {
                uint32_t s2 = t2;
                wave64_bitonic_sort_u32(s2, lane);
                wave64_knuth_merge_u32(bpk32, s2, lane);
            }
            uint32_t thresh32 = __shfl(bpk32, (is_greedy ? 0 : (k - 1)), 64);

            const bool can_have_more = (!is_greedy) && (k > 1) && (t2 > thresh32);
            const bool wave_needs_tpass2 = (__ballot(can_have_more) != 0ULL);

            uint32_t* lds_stage32 = reinterpret_cast<uint32_t*>(lds_pk[wid]);
            uint32_t scnt = 0u;
            float d_sum_local = 0.0f;

            if (wave_needs_tpass2 || (do_draft && wmax > -INFINITY)) {
                const int32_t n_iters = (n_vec8 + 63) >> 6;
                for (int32_t iter = 0; iter < n_iters; ++iter) {
                    int32_t j = (iter << 6) + lane;
                    bool ok = (j < n_vec8);
                    if (wave_needs_tpass2) {
                        bool lane_t = ok && can_have_more;
                        uint4 tv = lane_t ? t_v8[j] : make_uint4(0, 0, 0, 0);
                        uint16_t base_l = static_cast<uint16_t>(start + (j << 3));
                        uint32_t w[4] = {tv.x, tv.y, tv.z, tv.w};
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            uint32_t pk0 = lane_t ? pack_ki32(bf16_bits_to_order_u16(static_cast<uint16_t>(w[u] & 0xFFFFu)), static_cast<uint16_t>(base_l + 2 * u)) : 0u;
                            bool m0 = lane_t && (pk0 > thresh32) && (pk0 < t2);
                            push_stage32(pk0, m0, lds_stage32, scnt, bpk32, thresh32, k, lane);

                            uint32_t pk1 = lane_t ? pack_ki32(bf16_bits_to_order_u16(static_cast<uint16_t>(w[u] >> 16)), static_cast<uint16_t>(base_l + 2 * u + 1)) : 0u;
                            bool m1 = lane_t && (pk1 > thresh32) && (pk1 < t2);
                            push_stage32(pk1, m1, lds_stage32, scnt, bpk32, thresh32, k, lane);
                        }
                    }
                    if (do_draft && wmax > -INFINITY && ok) {
                        uint4 dv = d_v8[j];
                        uint32_t dw[4] = {dv.x, dv.y, dv.z, dv.w};
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            float f0 = bf16_bits_to_float(static_cast<uint16_t>(dw[u] & 0xFFFFu));
                            float f1 = bf16_bits_to_float(static_cast<uint16_t>(dw[u] >> 16));
                            if (apply_dtemp) { f0 *= inv_dtemp; f1 *= inv_dtemp; }
                            d_sum_local += __expf(f0 - wmax) + __expf(f1 - wmax);
                        }
                    }
                }
                if (wave_needs_tpass2) {
                    bool t_ok = (tail_off < n_slice);
                    bool lane_t = t_ok && can_have_more;
                    uint32_t pk = lane_t ? pack_ki32(bf16_bits_to_order_u16(*reinterpret_cast<const uint16_t*>(trow + start + tail_off)), static_cast<uint16_t>(start + tail_off)) : 0u;
                    bool m = lane_t && (pk > thresh32) && (pk < t2);
                    push_stage32(pk, m, lds_stage32, scnt, bpk32, thresh32, k, lane);
                }
                if (do_draft && wmax > -INFINITY && (tail_off < n_slice)) {
                    float dv = static_cast<float>(drow_ptr[start + tail_off]);
                    if (apply_dtemp) dv *= inv_dtemp;
                    d_sum_local += __expf(dv - wmax);
                }
            }

            if (scnt > 0u) {
                __builtin_amdgcn_wave_barrier();
                uint32_t cpk = (lane < static_cast<int>(scnt)) ? lds_stage32[lane] : 0u;
                wave64_bitonic_sort_u32(cpk, lane);
                wave64_knuth_merge_u32(bpk32, cpk, lane);
            }

            float wsum = do_draft ? wave64_sum(d_sum_local) : 0.0f;
            if (lane == 0) {
                lds_dmax[wid] = wmax;
                lds_dsum[wid] = wsum;
            }

            // 8-wave 32-bit Knuth merge (only 3 barriers!)
            uint32_t (*lds_m32)[MAX_K] = reinterpret_cast<uint32_t (*)[MAX_K]>(lds_pk);
            __syncthreads();
            if (wid >= 4) lds_m32[wid][lane] = bpk32;
            __syncthreads();
            if (wid < 4) {
                wave64_knuth_merge_u32(bpk32, lds_m32[wid + 4][lane], lane);
                if (wid >= 2) lds_m32[wid][lane] = bpk32;
            }
            __syncthreads();
            if (wid < 2) {
                wave64_knuth_merge_u32(bpk32, lds_m32[wid + 2][lane], lane);
                if (wid == 1) lds_m32[1][lane] = bpk32;
            }
            __syncthreads();

            if (wid == 0) {
                wave64_knuth_merge_u32(bpk32, lds_m32[1][lane], lane);
                if (lane < k && bpk32 != 0u) {
                    uint32_t key32 = (bpk32 & 0xFFFF0000u);
                    float v = order_u32_to_float(key32);
                    int32_t idx = vocab_start + static_cast<int32_t>(static_cast<uint16_t>(~(bpk32 & 0xFFFFu)));
                    if constexpr (DO_SOFTCAP) {
                        v = soft_cap_temp * tanhf((v * mult) / soft_cap_temp);
                    }
                    if (apply_temp) v = v / temp;
                    bpk = pack_ki(float_to_order_u32(v), idx);
                } else {
                    bpk = 0ULL;
                }
            }
            goto post_local_merge;
        }
    }

    {
        uint64_t t1 = 0ULL;
        uint64_t t2 = 0ULL;
        float d_max_local = -INFINITY;

        auto update_top2 = [&](uint64_t pk) {
            if (pk > t1) { t2 = t1; t1 = pk; }
            else if (pk > t2) { t2 = pk; }
        };

        if (vec8_ok) {
            const int32_t n_vec8 = n_slice >> 3;
            const uint4* __restrict__ t_v8 = reinterpret_cast<const uint4*>(trow + start);
            const uint4* __restrict__ d_v8 = do_draft ? reinterpret_cast<const uint4*>(drow_ptr + start) : nullptr;
            for (int32_t j = lane; j < n_vec8; j += 64) {
                uint4 tv = t_v8[j];
                int32_t base_g = vocab_start + start + (j << 3);
                uint32_t w[4] = {tv.x, tv.y, tv.z, tv.w};
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    uint16_t b0 = static_cast<uint16_t>(w[u] & 0xFFFFu);
                    uint16_t b1 = static_cast<uint16_t>(w[u] >> 16);
                    update_top2(pack_ki(bf16_bits_to_order_u32(b0), base_g + 2 * u));
                    update_top2(pack_ki(bf16_bits_to_order_u32(b1), base_g + 2 * u + 1));
                }
                if (do_draft) {
                    uint4 dv = d_v8[j];
                    uint32_t dw[4] = {dv.x, dv.y, dv.z, dv.w};
                    #pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        float f0 = bf16_bits_to_float(static_cast<uint16_t>(dw[u] & 0xFFFFu));
                        float f1 = bf16_bits_to_float(static_cast<uint16_t>(dw[u] >> 16));
                        d_max_local = fmaxf(d_max_local, fmaxf(f0, f1));
                    }
                }
            }
            int32_t tail_off = (n_vec8 << 3) + lane;
            if (tail_off < n_slice) {
                int32_t idx = start + tail_off;
                uint16_t b = *reinterpret_cast<const uint16_t*>(trow + idx);
                update_top2(pack_ki(bf16_bits_to_order_u32(b), vocab_start + idx));
                if (do_draft) {
                    float dv = static_cast<float>(drow_ptr[idx]);
                    d_max_local = fmaxf(d_max_local, dv);
                }
            }
        } else if (vec4_ok) {
            const int32_t n_vec4 = n_slice >> 2;
            const float4* __restrict__ t_v4 = reinterpret_cast<const float4*>(trow + start);
            const uint2* __restrict__ d_v4 = do_draft ? reinterpret_cast<const uint2*>(drow_ptr + start) : nullptr;
            for (int32_t j = lane; j < n_vec4; j += 64) {
                float4 tv = t_v4[j];
                int32_t base_g = vocab_start + start + (j << 2);
                update_top2(pack_ki(float_to_order_u32(tv.x), base_g + 0));
                update_top2(pack_ki(float_to_order_u32(tv.y), base_g + 1));
                update_top2(pack_ki(float_to_order_u32(tv.z), base_g + 2));
                update_top2(pack_ki(float_to_order_u32(tv.w), base_g + 3));
                if (do_draft) {
                    uint2 dv = d_v4[j];
                    float f0 = bf16_bits_to_float(static_cast<uint16_t>(dv.x & 0xFFFFu));
                    float f1 = bf16_bits_to_float(static_cast<uint16_t>(dv.x >> 16));
                    float f2 = bf16_bits_to_float(static_cast<uint16_t>(dv.y & 0xFFFFu));
                    float f3 = bf16_bits_to_float(static_cast<uint16_t>(dv.y >> 16));
                    d_max_local = fmaxf(d_max_local, fmaxf(fmaxf(f0, f1), fmaxf(f2, f3)));
                }
            }
            int32_t tail_off = (n_vec4 << 2) + lane;
            if (tail_off < n_slice) {
                int32_t idx = start + tail_off;
                update_top2(pack_ki(float_to_order_u32(static_cast<float>(trow[idx])), vocab_start + idx));
                if (do_draft) d_max_local = fmaxf(d_max_local, static_cast<float>(drow_ptr[idx]));
            }
        } else {
            for (int32_t off = lane; off < n_slice; off += 64) {
                int32_t idx = start + off;
                update_top2(pack_ki(float_to_order_u32(static_cast<float>(trow[idx])), vocab_start + idx));
                if (do_draft) d_max_local = fmaxf(d_max_local, static_cast<float>(drow_ptr[idx]));
            }
        }

        if (do_draft && apply_dtemp && d_max_local > -INFINITY) {
            d_max_local *= inv_dtemp;
        }
        float wmax = do_draft ? wave64_max(d_max_local) : -INFINITY;

        bpk = t1;
        wave64_bitonic_sort_u64(bpk, lane);
        if (k > 1 && !is_greedy) {
            uint64_t s2 = t2;
            wave64_bitonic_sort_u64(s2, lane);
            wave64_knuth_merge_u64(bpk, s2, lane);
        }
        uint64_t thresh_pk = shfl_u64(bpk, (is_greedy ? 0 : (k - 1)));

        const bool can_have_more = (!is_greedy) && (k > 1) && (t2 > thresh_pk);
        const bool wave_needs_tpass2 = (__ballot(can_have_more) != 0ULL);

        uint64_t* lds_stage = lds_pk[wid];
        uint32_t scnt = 0u;
        float d_sum_local = 0.0f;

        if (wave_needs_tpass2 || (do_draft && wmax > -INFINITY)) {
            if (vec4_ok) {
                const int32_t n_vec4 = n_slice >> 2;
                const float4* __restrict__ t_v4 = reinterpret_cast<const float4*>(trow + start);
                const uint2* __restrict__ d_v4 = do_draft ? reinterpret_cast<const uint2*>(drow_ptr + start) : nullptr;
                const int32_t n_iters = (n_vec4 + 63) >> 6;
                for (int32_t iter = 0; iter < n_iters; ++iter) {
                    int32_t j = (iter << 6) + lane;
                    bool ok = (j < n_vec4);
                    if (wave_needs_tpass2) {
                        bool lane_t = ok && can_have_more;
                        float4 tv = lane_t ? t_v4[j] : make_float4(0, 0, 0, 0);
                        int32_t base_g = vocab_start + start + (j << 2);
                        float fv[4] = {tv.x, tv.y, tv.z, tv.w};
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            uint64_t pk = lane_t ? pack_ki(float_to_order_u32(fv[u]), base_g + u) : 0ULL;
                            bool m = lane_t && (pk > thresh_pk) && (pk < t2);
                            push_stage(pk, m, lds_stage, scnt, bpk, thresh_pk, k, lane);
                        }
                    }
                    if (do_draft && wmax > -INFINITY && ok) {
                        uint2 dv = d_v4[j];
                        float fs[4] = {
                            bf16_bits_to_float(static_cast<uint16_t>(dv.x & 0xFFFFu)),
                            bf16_bits_to_float(static_cast<uint16_t>(dv.x >> 16)),
                            bf16_bits_to_float(static_cast<uint16_t>(dv.y & 0xFFFFu)),
                            bf16_bits_to_float(static_cast<uint16_t>(dv.y >> 16))
                        };
                        #pragma unroll
                        for (int u = 0; u < 4; ++u) {
                            float v = apply_dtemp ? (fs[u] * inv_dtemp) : fs[u];
                            d_sum_local += __expf(v - wmax);
                        }
                    }
                }
                int32_t tail_off = (n_vec4 << 2) + lane;
                bool t_ok = (tail_off < n_slice);
                if (wave_needs_tpass2) {
                    bool lane_t = t_ok && can_have_more;
                    uint64_t pk = lane_t ? pack_ki(float_to_order_u32(static_cast<float>(trow[start + tail_off])), vocab_start + start + tail_off) : 0ULL;
                    bool m = lane_t && (pk > thresh_pk) && (pk < t2);
                    push_stage(pk, m, lds_stage, scnt, bpk, thresh_pk, k, lane);
                }
                if (do_draft && wmax > -INFINITY && t_ok) {
                    float dv = static_cast<float>(drow_ptr[start + tail_off]);
                    if (apply_dtemp) dv *= inv_dtemp;
                    d_sum_local += __expf(dv - wmax);
                }
            } else {
                const int32_t n_iters = (n_slice + 63) >> 6;
                for (int32_t j = 0; j < n_iters; ++j) {
                    int32_t off = (j << 6) + lane;
                    bool ok = (off < n_slice);
                    int32_t idx = start + off;
                    if (wave_needs_tpass2) {
                        bool lane_t = ok && can_have_more;
                        uint64_t pk = lane_t ? pack_ki(float_to_order_u32(static_cast<float>(trow[idx])), vocab_start + idx) : 0ULL;
                        bool m = lane_t && (pk > thresh_pk) && (pk < t2);
                        push_stage(pk, m, lds_stage, scnt, bpk, thresh_pk, k, lane);
                    }
                    if (do_draft && wmax > -INFINITY && ok) {
                        float dv = static_cast<float>(drow_ptr[idx]);
                        if (apply_dtemp) dv *= inv_dtemp;
                        d_sum_local += __expf(dv - wmax);
                    }
                }
            }
        }

        if (scnt > 0u) {
            __builtin_amdgcn_wave_barrier();
            uint64_t cpk = (lane < static_cast<int>(scnt)) ? lds_stage[lane] : 0ULL;
            wave64_bitonic_sort_u64(cpk, lane);
            wave64_knuth_merge_u64(bpk, cpk, lane);
        }

        float wsum = do_draft ? wave64_sum(d_sum_local) : 0.0f;
        if (lane == 0) {
            lds_dmax[wid] = wmax;
            lds_dsum[wid] = wsum;
        }

        __syncthreads();
        if (wid >= 4) lds_pk[wid][lane] = bpk;
        __syncthreads();
        if (wid < 4) {
            wave64_knuth_merge_u64(bpk, lds_pk[wid + 4][lane], lane);
            if (wid >= 2) lds_pk[wid][lane] = bpk;
        }
        __syncthreads();
        if (wid < 2) {
            wave64_knuth_merge_u64(bpk, lds_pk[wid + 2][lane], lane);
            if (wid == 1) lds_pk[1][lane] = bpk;
        }
        __syncthreads();

        if (wid == 0) {
            wave64_knuth_merge_u64(bpk, lds_pk[1][lane], lane);
            if (lane < k && bpk != 0ULL) {
                float v = order_u32_to_float(unpack_key(bpk));
                int32_t idx = unpack_idx(bpk);
                if constexpr (DO_SOFTCAP) {
                    v = soft_cap_temp * tanhf((v * mult) / soft_cap_temp);
                }
                if (apply_temp) v = v / temp;
                bpk = pack_ki(float_to_order_u32(v), idx);
            } else {
                bpk = 0ULL;
            }
        }
    }

post_local_merge:
    const uint64_t slot = step_tag & (SHARD_SLOTS - 1);

    if (wid == 0) {
        if constexpr (DO_SOFTCAP) {
            wave64_bitonic_sort_u64(bpk, lane);
        }

        float my_rmax = -INFINITY;
        float my_rsum = 0.0f;
        if (do_draft) {
            float dm = (lane < 8) ? lds_dmax[lane] : -INFINITY;
            my_rmax = wave64_max(dm);
            float dt = (lane < 8 && my_rmax > -INFINITY && dm > -INFINITY) ? (lds_dsum[lane] * __expf(dm - my_rmax)) : 0.0f;
            my_rsum = wave64_sum(dt);
        }
        uint64_t packed_ds = (static_cast<uint64_t>(__float_as_uint(my_rsum)) << 32) |
                             static_cast<uint64_t>(__float_as_uint(my_rmax));

        // Push to remote peers ONLY (p != my_rank); save local copy directly in LDS!
        const uint64_t peer_off = slot * SHARD_SLOT_STRIDE_U64 +
                                  static_cast<uint64_t>(my_rank) * SHARD_PEER_STRIDE_U64;
        #pragma unroll
        for (int p = 0; p < SHARD_MAX_PEERS; ++p) {
            if (p < tp_size && p != my_rank) {
                uint64_t* dst_row = peers.ptr[p] + peer_off + static_cast<uint64_t>(row) * SHARD_ROW_U64;
                __hip_atomic_store(&dst_row[lane], bpk, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                if (lane == 0) {
                    __hip_atomic_store(&dst_row[64], packed_ds, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
        }
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        if (lane < tp_size && lane != my_rank) {
            uint64_t* dst_peer_l = nullptr;
            #pragma unroll
            for (int p = 0; p < SHARD_MAX_PEERS; ++p) {
                if (lane == p) dst_peer_l = peers.ptr[p];
            }
            uint64_t* dst_flag = dst_peer_l + peer_off + SHARD_PEER_PAYLOAD_U64 + row;
            __hip_atomic_store(dst_flag, step_tag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }

        lds_pk[my_rank][lane] = bpk;
        if (lane == 0) {
            lds_dmax[my_rank] = my_rmax;
            lds_dsum[my_rank] = my_rsum;
        }
    }

    // Single barrier: waves 0..7 immediately poll remote peers & merge 8->1!
    __syncthreads();

    uint64_t local_peer_ptr_u64 = 0ULL;
    #pragma unroll
    for (int p = 0; p < SHARD_MAX_PEERS; ++p) {
        if (p == my_rank) local_peer_ptr_u64 = reinterpret_cast<uint64_t>(peers.ptr[p]);
    }
    uint64_t* slot_base = reinterpret_cast<uint64_t*>(local_peer_ptr_u64) + slot * SHARD_SLOT_STRIDE_U64;

    if (wid < 8) {
        uint64_t pbpk = 0ULL;
        if (wid < tp_size) {
            if (wid == my_rank) {
                pbpk = lds_pk[my_rank][lane];
            } else {
                uint64_t* peer_base = slot_base + static_cast<uint64_t>(wid) * SHARD_PEER_STRIDE_U64;
                uint64_t* flag_ptr = peer_base + SHARD_PEER_PAYLOAD_U64 + row;
                int ready = 0;
                if (lane == 0) {
                    ready = fl_wait(ff, [&] { return __hip_atomic_load(flag_ptr, __ATOMIC_RELAXED,   // bounded,
                        __HIP_MEMORY_SCOPE_SYSTEM) == step_tag; }, 40, FL_SLOT_VERIFY, wid, row, false) == 0;  // fail-stop
                }
                ready = __shfl(ready, 0, 64);
                if (!ready && lane == 0) { lds_dmax[wid] = -INFINITY; lds_dsum[wid] = 0.0f; }   // no stale read
                if (ready) {
                    uint64_t* src_row = peer_base + static_cast<uint64_t>(row) * SHARD_ROW_U64;
                    pbpk = __hip_atomic_load(&src_row[lane], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                    if (lane == 0) {
                        uint64_t pds = __hip_atomic_load(&src_row[64], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                        lds_dmax[wid] = __uint_as_float(static_cast<uint32_t>(pds & 0xFFFFFFFFu));
                        lds_dsum[wid] = __uint_as_float(static_cast<uint32_t>(pds >> 32));
                    }
                }
            }
        } else {
            if (lane == 0) {
                lds_dmax[wid] = -INFINITY;
                lds_dsum[wid] = 0.0f;
            }
        }

        // Wait for all 8 polling waves before overwriting lds_pk[my_rank] in the merge!
        // Note: all 16 waves participate in __syncthreads below.
        bpk = pbpk;
    }

    __syncthreads();

    if (is_greedy) {
        if (wid < 8 && lane == 0) lds_pk[wid][0] = bpk;
        __syncthreads();
        if (wid == 0) {
            uint64_t best = (lane < tp_size) ? lds_pk[lane][0] : 0ULL;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                uint64_t opk = shfl_xor_u64(best, off);
                if (opk > best) best = opk;
            }
            if (lane == 0) {
                row_top_pk[static_cast<int64_t>(row) * MAX_K] = best;
                if (!is_bonus) {
                    int32_t next_rsi = static_cast<int32_t>(load_i32_or_i64(expanded_idx_mapping, row + 1, imap_is_64));
                    int32_t next_lpos = expanded_local_pos[row + 1];
                    int64_t next_tok_idx = load_i32_or_i64(logits_indices, row + 1, lidx_is_64);
                    int32_t dtok = input_ids[next_tok_idx];
                    int64_t next_pos = load_i32_or_i64(positions, next_tok_idx, pos_is_64);
                    int32_t next_plen = prefill_len[next_rsi];
                    if (next_lpos > 0 && (next_pos - static_cast<int64_t>(next_lpos) < static_cast<int64_t>(next_plen))) {
                        dtok = -1;
                    }
                    bool valid_d = (dtok >= 0);
                    bool acc;
                    if constexpr (SYNTHETIC_MODE) {
                        float u = tl_rand32_nozero(seed, my_pos, pos_is_64 != 0);
                        acc = valid_d && (u < synth_rates[local_pos]);
                    } else {
                        acc = valid_d && (unpack_idx(best) == dtok);
                    }
                    row_acc[row] = acc ? 1u : 0u;
                }
            }
        }
        return;
    }

    if (wid >= 4 && wid < 8) lds_pk[wid][lane] = bpk;
    __syncthreads();
    if (wid < 4) {
        wave64_knuth_merge_u64(bpk, lds_pk[wid + 4][lane], lane);
        if (wid >= 2) lds_pk[wid][lane] = bpk;
    }
    __syncthreads();
    if (wid < 2) {
        wave64_knuth_merge_u64(bpk, lds_pk[wid + 2][lane], lane);
        if (wid == 1) lds_pk[1][lane] = bpk;
    }
    __syncthreads();

    if (wid == 0) {
        wave64_knuth_merge_u64(bpk, lds_pk[1][lane], lane);
        if (lane >= k) bpk = 0ULL;
        row_top_pk[static_cast<int64_t>(row) * MAX_K + lane] = bpk;

        float top_v = (bpk != 0ULL) ? order_u32_to_float(unpack_key(bpk)) : -INFINITY;
        int32_t top_id = (bpk != 0ULL) ? unpack_idx(bpk) : 0x7FFFFFFF;

        float t_max = wave64_max(top_v);
        float t_exp = (bpk != 0ULL && t_max > -INFINITY && top_v > -INFINITY) ? __expf(top_v - t_max) : 0.0f;
        float t_sum = wave64_sum(t_exp);
        float t_lse = t_max + logf(t_sum);

        if (!is_bonus) {
            int32_t dtok = -1;
            if (lane == 0) {
                int32_t next_rsi = static_cast<int32_t>(load_i32_or_i64(expanded_idx_mapping, row + 1, imap_is_64));
                int32_t next_lpos = expanded_local_pos[row + 1];
                int64_t next_tok_idx = load_i32_or_i64(logits_indices, row + 1, lidx_is_64);
                dtok = input_ids[next_tok_idx];
                int64_t next_pos = load_i32_or_i64(positions, next_tok_idx, pos_is_64);
                int32_t next_plen = prefill_len[next_rsi];
                if (next_lpos > 0 && (next_pos - static_cast<int64_t>(next_lpos) < static_cast<int64_t>(next_plen))) {
                    dtok = -1;
                }
            }
            dtok = __shfl(dtok, 0, 64);
            bool valid_d = (dtok >= 0);

            uint64_t match_m = __ballot(bpk != 0ULL && top_id == dtok);
            float t_logit = -INFINITY;
            if (match_m != 0ULL) {
                int ml = __ffsll(static_cast<unsigned long long>(match_m)) - 1;
                t_logit = __shfl(top_v, ml, 64);
            }

            float d_lse = 0.0f;
            float d_lp = 0.0f;
            if constexpr (HAS_DRAFT_LOGITS) {
                float dm = (lane < tp_size) ? lds_dmax[lane] : -INFINITY;
                float dgmax = wave64_max(dm);
                float dt = (lane < tp_size && dgmax > -INFINITY && dm > -INFINITY)
                               ? (lds_dsum[lane] * __expf(dm - dgmax))
                               : 0.0f;
                d_lse = dgmax + logf(wave64_sum(dt));
                if (lane == 0 && valid_d) {
                    int32_t dr = (draft_row_map != nullptr) ? draft_row_map[req_state_idx] : req_state_idx;
                    if (dr < 0) dr = 0;
                    float dl = static_cast<float>(
                        draft_logits[static_cast<int64_t>(dr) * draft_stride0 +
                                     static_cast<int64_t>(local_pos) * draft_stride1 + dtok]);
                    if (dtemp != 1.0f) dl = dl / dtemp;
                    d_lp = dl - d_lse;
                }
            }

            if (lane == 0) {
                row_tlse[row] = t_lse;
                row_dlse[row] = d_lse;
                if (block_verification && !SYNTHETIC_MODE) {
                    float log_ratio = valid_d ? ((t_logit - t_lse) - d_lp) : 0.0f;
                    row_acc[row] = __float_as_uint(log_ratio);
                } else {
                    bool acc = false;
                    if (valid_d) {
                        float u = tl_rand32_nozero(seed, my_pos, pos_is_64 != 0);
                        if constexpr (SYNTHETIC_MODE) {
                            acc = (u < synth_rates[local_pos]);
                        } else {
                            float t_lp = t_logit - t_lse;
                            acc = (t_lp > logf(u) + d_lp);
                        }
                    }
                    row_acc[row] = acc ? 1u : 0u;
                }
            }
        }
    }
}

extern "C" int fused_verify_sharded_launch(
    int64_t* sampled,
    int64_t sampled_stride,
    int32_t* num_sampled_out,
    int32_t* num_rejected_out,
    uint64_t* row_top_pk,
    float* row_tlse,
    float* row_dlse,
    uint32_t* row_acc,
    int32_t* draft_sampled,
    int64_t* pos_buf,
    const uint64_t* peer_ptrs_host,
    int32_t my_rank,
    int32_t tp_size,
    uint64_t step_tag,
    const void* local_target_logits,
    int64_t local_target_stride,
    int32_t vocab_start,
    int32_t local_valid_v,
    int32_t target_is_bf16,
    int32_t do_softcap,
    float mult,
    float soft_cap_temp,
    const void* draft_logits,
    int64_t draft_stride0,
    int64_t draft_stride1,
    const int32_t* draft_row_map,
    int32_t has_draft_logits,
    const int32_t* input_ids,
    const void* positions,
    const void* logits_indices,
    const int32_t* cu_num_logits,
    const void* idx_mapping,
    const void* expanded_idx_mapping,
    const int32_t* expanded_local_pos,
    const int32_t* seq_lens,
    const int32_t* prefill_len,
    const float* temp_ptr,
    const float* draft_temp_ptr,
    const int64_t* seed_ptr,
    const int32_t* top_k_ptr,
    const float* synth_rates,
    int32_t synthetic_mode,
    int32_t block_verification,
    int32_t num_logits,
    int32_t num_reqs,
    const void* req_draft_tokens,
    int64_t req_draft_stride,
    int32_t req_draft_cols,
    int32_t req_draft_is_64,
    int64_t* num_drafted_out,
    int64_t* num_verified_out,
    int32_t pos_is_64,
    int32_t lidx_is_64,
    int32_t imap_is_64,
    void* stream_ptr
) {
    if (tp_size <= 0 || tp_size > SHARD_MAX_PEERS || num_logits <= 0 || num_logits > SHARD_MAX_LOGITS) {
        return -1;
    }
    PeerPtrTable peers{};
    for (int p = 0; p < tp_size; ++p) {
        peers.ptr[p] = reinterpret_cast<uint64_t*>(peer_ptrs_host[p]);
    }
    hipStream_t stream = reinterpret_cast<hipStream_t>(stream_ptr);
    const int32_t use_draft = has_draft_logits ? 1 : 0;

    dim3 g12a(static_cast<unsigned>(num_logits));
    dim3 b12a(8 * 64);
    #define LAUNCH_S12A(T, SC, HD, SY) \
        hipLaunchKernelGGL( \
            (fused_verify_sharded_s12a_kernel<T, SC, HD, SY>), g12a, b12a, 0, stream, \
            row_top_pk, row_tlse, row_dlse, row_acc, \
            peers, my_rank, tp_size, step_tag, draft_sampled, pos_buf, \
            reinterpret_cast<const T*>(local_target_logits), local_target_stride, \
            vocab_start, local_valid_v, \
            reinterpret_cast<const hip_bfloat16*>(draft_logits), \
            draft_stride0, draft_stride1, draft_row_map, \
            input_ids, positions, logits_indices, \
            expanded_idx_mapping, expanded_local_pos, prefill_len, \
            temp_ptr, draft_temp_ptr, seed_ptr, top_k_ptr, synth_rates, mult, soft_cap_temp, num_logits, \
            block_verification, pos_is_64, lidx_is_64, imap_is_64, g_fl_fail)

    if (target_is_bf16) {
        if (do_softcap) {
            if (use_draft) {
                if (synthetic_mode) { LAUNCH_S12A(hip_bfloat16, true, true, true); }
                else                { LAUNCH_S12A(hip_bfloat16, true, true, false); }
            } else {
                if (synthetic_mode) { LAUNCH_S12A(hip_bfloat16, true, false, true); }
                else                { LAUNCH_S12A(hip_bfloat16, true, false, false); }
            }
        } else {
            if (use_draft) {
                if (synthetic_mode) { LAUNCH_S12A(hip_bfloat16, false, true, true); }
                else                { LAUNCH_S12A(hip_bfloat16, false, true, false); }
            } else {
                if (synthetic_mode) { LAUNCH_S12A(hip_bfloat16, false, false, true); }
                else                { LAUNCH_S12A(hip_bfloat16, false, false, false); }
            }
        }
    } else {
        if (do_softcap) {
            if (use_draft) {
                if (synthetic_mode) { LAUNCH_S12A(float, true, true, true); }
                else                { LAUNCH_S12A(float, true, true, false); }
            } else {
                if (synthetic_mode) { LAUNCH_S12A(float, true, false, true); }
                else                { LAUNCH_S12A(float, true, false, false); }
            }
        } else {
            if (use_draft) {
                if (synthetic_mode) { LAUNCH_S12A(float, false, true, true); }
                else                { LAUNCH_S12A(float, false, true, false); }
            } else {
                if (synthetic_mode) { LAUNCH_S12A(float, false, false, true); }
                else                { LAUNCH_S12A(float, false, false, false); }
            }
        }
    }
    #undef LAUNCH_S12A

    dim3 g2b(static_cast<unsigned>(num_reqs));
    dim3 b2b(64);
    #define LAUNCH_SS2B(HD, BV) \
        hipLaunchKernelGGL( \
            (fused_verify_stage2b_kernel<HD, BV>), g2b, b2b, 0, stream, \
            sampled, sampled_stride, num_sampled_out, num_rejected_out, \
            row_top_pk, row_tlse, row_dlse, row_acc, draft_sampled, pos_buf, \
            reinterpret_cast<const hip_bfloat16*>(draft_logits), \
            draft_stride0, draft_stride1, draft_row_map, \
            cu_num_logits, idx_mapping, seq_lens, prefill_len, temp_ptr, draft_temp_ptr, seed_ptr, \
            req_draft_tokens, req_draft_stride, req_draft_cols, req_draft_is_64, \
            num_drafted_out, num_verified_out, pos_is_64, imap_is_64)

    if (use_draft) {
        if (block_verification && !synthetic_mode) { LAUNCH_SS2B(true, true); }
        else                                       { LAUNCH_SS2B(true, false); }
    } else {
        if (block_verification && !synthetic_mode) { LAUNCH_SS2B(false, true); }
        else                                       { LAUNCH_SS2B(false, false); }
    }
    #undef LAUNCH_SS2B
    return static_cast<int>(hipGetLastError());
}


// ============================================================================
// PART 5: FUSED TARGET DECODE PREPARE (Replaces 9 ops + 3 H2D copies -> 1!)
// Fuses: is_padding.fill_, 3x async_tensor_h2d (idx_mapping, cu_num_logits,
// query_start_loc), _expand_idx_mapping, _prepare_pos_seq_lens,
// _combine_sampled_and_draft_tokens, _gather_block_tables, _compute_slot_mappings
// ============================================================================
static constexpr int TPREP_MAX_REQS = 8;

struct TargetPrepDesc {
    int64_t idx_map[TPREP_MAX_REQS];
    int32_t cu_logits[TPREP_MAX_REQS + 1];
    int32_t q_start_loc[TPREP_MAX_REQS + 1];
    int32_t num_reqs;
    int32_t num_reqs_padded;
    int32_t max_num_reqs;
    int32_t num_tokens;
    int32_t num_tokens_padded;
    int32_t max_num_tokens_slot;
    int32_t total_num_logits;
    int32_t write_is_padding;
    int32_t num_groups;
    int32_t num_bt_rows;
    int32_t mask_sliding_window;
    int32_t last_samp_is_64;
    int32_t draft_tok_is_64;
    int64_t draft_tok_stride;
    int64_t num_blocks_stride;
    int64_t slot_mappings_stride;
    int64_t pad_slot_id;
};

__global__ void fused_prepare_target_decode_kernel(
    TargetPrepDesc desc,
    // prepare_inputs outputs
    int64_t* __restrict__ out_idx_mapping,
    int32_t* __restrict__ out_cu_num_logits,
    int32_t* __restrict__ out_query_start_loc,
    uint8_t* __restrict__ out_is_padding,
    int64_t* __restrict__ out_expanded_idx_mapping,
    int32_t* __restrict__ out_expanded_local_pos,
    int64_t* __restrict__ out_positions,
    int32_t* __restrict__ out_seq_lens,
    int32_t* __restrict__ out_input_ids,
    int64_t* __restrict__ out_logits_indices,
    // req_states inputs
    const int32_t* __restrict__ num_computed_tokens,
    const int32_t* __restrict__ prefill_len,
    const void* __restrict__ last_sampled_tokens,
    const void* __restrict__ draft_tokens,
    // block_tables inputs & outputs
    const uint64_t* __restrict__ src_bt_ptrs,
    const uint64_t* __restrict__ dst_bt_ptrs,
    const int64_t* __restrict__ bt_strides,
    const int32_t* __restrict__ num_blocks_ptr,
    const int32_t* __restrict__ sliding_window_reach,
    const int32_t* __restrict__ block_sizes,
    const uint8_t* __restrict__ slot_mapping_enabled,
    int64_t* __restrict__ slot_mappings_out
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int B = blockDim.x;

    if (bid == 0) {
        // 1. Write H2D arrays directly from by-value descriptor (0 copyBuffers!)
        if (tid < desc.num_reqs) {
            out_idx_mapping[tid] = desc.idx_map[tid];
        }
        if (tid <= desc.num_reqs) {
            out_cu_num_logits[tid] = desc.cu_logits[tid];
        }
        for (int i = tid; i <= desc.max_num_reqs; i += B) {
            out_query_start_loc[i] = (i <= desc.num_reqs) ? desc.q_start_loc[i] : desc.num_tokens;
        }
        if (desc.write_is_padding) {
            for (int i = tid; i < desc.num_tokens_padded; i += B) {
                out_is_padding[i] = (i >= desc.num_tokens) ? 1 : 0;
            }
        }
        // Pad unused seq_lens to 0
        for (int i = desc.num_reqs + tid; i < desc.max_num_reqs; i += B) {
            out_seq_lens[i] = 0;
        }

        // 2. Per-request expand_idx_mapping + prepare_pos_seq_lens + combine_sampled_and_draft_tokens
        for (int r = 0; r < desc.num_reqs; ++r) {
            const int64_t req_state_idx = desc.idx_map[r];
            const int32_t n_comp = num_computed_tokens[req_state_idx];
            const int32_t q0 = desc.q_start_loc[r];
            const int32_t q1 = desc.q_start_loc[r + 1];
            const int32_t qlen = q1 - q0;
            const int32_t seq_len = n_comp + qlen;
            const int32_t c0 = desc.cu_logits[r];
            const int32_t c1 = desc.cu_logits[r + 1];
            const int32_t nlog = c1 - c0;
            const int32_t ndraft = nlog - 1;
            const int32_t lstart = q1 - nlog;
            const int32_t plen = prefill_len[req_state_idx];

            if (tid == 0) {
                out_seq_lens[r] = seq_len;
                if (seq_len > plen && (seq_len - nlog) >= plen) {
                    out_input_ids[lstart] = static_cast<int32_t>(
                        load_i32_or_i64(last_sampled_tokens, req_state_idx, desc.last_samp_is_64));
                }
            }
            for (int j = tid; j < qlen; j += B) {
                out_positions[q0 + j] = static_cast<int64_t>(n_comp + j);
            }
            for (int j = tid; j < nlog; j += B) {
                out_expanded_idx_mapping[c0 + j] = req_state_idx;
                out_expanded_local_pos[c0 + j] = j;
                out_logits_indices[c0 + j] = static_cast<int64_t>(lstart + j);
            }
            if (seq_len > plen && ndraft > 0) {
                for (int j = tid; j < ndraft; j += B) {
                    out_input_ids[q1 - ndraft + j] = static_cast<int32_t>(
                        load_i32_or_i64(draft_tokens, req_state_idx * desc.draft_tok_stride + j, desc.draft_tok_is_64));
                }
            }
        }
        return;
    }

    // CTAs 1..num_groups: gather_block_tables + compute_slot_mappings in parallel with CTA 0!
    const int g = bid - 1;
    if (g >= desc.num_groups) return;

    const int64_t stride = bt_strides[g];
    const int32_t* __restrict__ src_bt = reinterpret_cast<const int32_t*>(src_bt_ptrs[g]);
    int32_t* __restrict__ dst_bt = reinterpret_cast<int32_t*>(dst_bt_ptrs[g]);
    const int32_t bsz = block_sizes[g];
    const bool enabled = (slot_mapping_enabled[g] != 0);
    const int32_t reach = desc.mask_sliding_window ? sliding_window_reach[g] : 0;
    int64_t* __restrict__ sm_row = slot_mappings_out + static_cast<int64_t>(g) * desc.slot_mappings_stride;

    // 1. Gather block tables for all num_bt_rows
    for (int r = 0; r < desc.num_bt_rows; ++r) {
        int32_t* dst_r = dst_bt + static_cast<int64_t>(r) * stride;
        if (r >= desc.num_reqs) {
            for (int64_t i = tid; i < stride; i += B) {
                dst_r[i] = 0;
            }
        } else {
            const int64_t req_state_idx = desc.idx_map[r];
            const int32_t nb = num_blocks_ptr[static_cast<int64_t>(g) * desc.num_blocks_stride + req_state_idx];
            const int32_t* src_r = src_bt + req_state_idx * stride;
            int32_t num_null = 0;
            if (reach > 0) {
                int32_t first_pos = num_computed_tokens[req_state_idx];
                int32_t diff = first_pos - reach;
                if (diff > 0) num_null = diff / bsz;
            }
            for (int32_t i = tid; i < nb; i += B) {
                dst_r[i] = (i >= num_null) ? src_r[i] : 0;
            }
        }
    }

    // 2. Compute slot mappings for all num_reqs + pad tail
    for (int r = 0; r < desc.num_reqs; ++r) {
        const int64_t req_state_idx = desc.idx_map[r];
        const bool is_real = (req_state_idx >= 0);
        const int32_t n_comp = is_real ? num_computed_tokens[req_state_idx] : 0;
        const int32_t q0 = desc.q_start_loc[r];
        const int32_t q1 = desc.q_start_loc[r + 1];
        const int32_t qlen = q1 - q0;
        const int32_t* src_r = is_real ? (src_bt + req_state_idx * stride) : nullptr;
        for (int j = tid; j < qlen; j += B) {
            int64_t slot_id = desc.pad_slot_id;
            if (enabled && is_real) {
                int64_t pos_val = static_cast<int64_t>(n_comp + j);
                int64_t bidx = pos_val / static_cast<int64_t>(bsz);
                int64_t boff = pos_val % static_cast<int64_t>(bsz);
                slot_id = static_cast<int64_t>(src_r[bidx]) * static_cast<int64_t>(bsz) + boff;
            }
            sm_row[q0 + j] = slot_id;
        }
    }
    for (int i = desc.num_tokens + tid; i < desc.max_num_tokens_slot; i += B) {
        sm_row[i] = desc.pad_slot_id;
    }
}

extern "C" int fused_prepare_target_decode_launch(
    const int64_t* idx_map_host,
    const int32_t* cu_logits_host,
    const int32_t* q_start_loc_host,
    int32_t num_reqs,
    int32_t num_reqs_padded,
    int32_t max_num_reqs,
    int32_t num_tokens,
    int32_t num_tokens_padded,
    int32_t max_num_tokens_slot,
    int32_t total_num_logits,
    int32_t write_is_padding,
    int32_t num_groups,
    int32_t num_bt_rows,
    int32_t mask_sliding_window,
    int32_t last_samp_is_64,
    int32_t draft_tok_is_64,
    int64_t draft_tok_stride,
    int64_t num_blocks_stride,
    int64_t slot_mappings_stride,
    int64_t pad_slot_id,
    int64_t* out_idx_mapping,
    int32_t* out_cu_num_logits,
    int32_t* out_query_start_loc,
    uint8_t* out_is_padding,
    int64_t* out_expanded_idx_mapping,
    int32_t* out_expanded_local_pos,
    int64_t* out_positions,
    int32_t* out_seq_lens,
    int32_t* out_input_ids,
    int64_t* out_logits_indices,
    const int32_t* num_computed_tokens,
    const int32_t* prefill_len,
    const void* last_sampled_tokens,
    const void* draft_tokens,
    const uint64_t* src_bt_ptrs,
    const uint64_t* dst_bt_ptrs,
    const int64_t* bt_strides,
    const int32_t* num_blocks_ptr,
    const int32_t* sliding_window_reach,
    const int32_t* block_sizes,
    const uint8_t* slot_mapping_enabled,
    int64_t* slot_mappings_out,
    void* stream_ptr
) {
    if (num_reqs <= 0 || num_reqs > TPREP_MAX_REQS) return -1;
    TargetPrepDesc desc{};
    for (int r = 0; r < num_reqs; ++r) desc.idx_map[r] = idx_map_host[r];
    for (int r = 0; r <= num_reqs; ++r) {
        desc.cu_logits[r] = cu_logits_host[r];
        desc.q_start_loc[r] = q_start_loc_host[r];
    }
    desc.num_reqs = num_reqs;
    desc.num_reqs_padded = num_reqs_padded;
    desc.max_num_reqs = max_num_reqs;
    desc.num_tokens = num_tokens;
    desc.num_tokens_padded = num_tokens_padded;
    desc.max_num_tokens_slot = max_num_tokens_slot;
    desc.total_num_logits = total_num_logits;
    desc.write_is_padding = write_is_padding;
    desc.num_groups = num_groups;
    desc.num_bt_rows = num_bt_rows;
    desc.mask_sliding_window = mask_sliding_window;
    desc.last_samp_is_64 = last_samp_is_64;
    desc.draft_tok_is_64 = draft_tok_is_64;
    desc.draft_tok_stride = draft_tok_stride;
    desc.num_blocks_stride = num_blocks_stride;
    desc.slot_mappings_stride = slot_mappings_stride;
    desc.pad_slot_id = pad_slot_id;

    dim3 grid(static_cast<unsigned>(1 + (num_groups > 0 ? num_groups : 0)));
    dim3 block(256);
    hipLaunchKernelGGL(
        fused_prepare_target_decode_kernel, grid, block, 0, reinterpret_cast<hipStream_t>(stream_ptr),
        desc,
        out_idx_mapping, out_cu_num_logits, out_query_start_loc, out_is_padding,
        out_expanded_idx_mapping, out_expanded_local_pos, out_positions, out_seq_lens,
        out_input_ids, out_logits_indices,
        num_computed_tokens, prefill_len, last_sampled_tokens, draft_tokens,
        src_bt_ptrs, dst_bt_ptrs, bt_strides, num_blocks_ptr,
        sliding_window_reach, block_sizes, slot_mapping_enabled, slot_mappings_out);
    return static_cast<int>(hipGetLastError());
}
