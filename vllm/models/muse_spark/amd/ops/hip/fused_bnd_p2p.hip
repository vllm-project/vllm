// =============================================================================
// fused_bnd_p2p.hip (v8 final) — Razor-Sharp 2-Kernel Sharded P2P Boundary Ops
//
// Kernel 1: fused_bnd_pool_route_p2p_kernel (Layer 0 & Layer 61 MoE preamble)
//   Runs right after stock _norm_residual_norm_fwd (4.5 us), so ffn_in [8, 8192]
//   is 100% coherent in L1/L2 (normal cached u32x4 loads, ZERO Phase-1 barriers!).
//   Replaces 4 ops (26.7 us/layer = 53.4 us/step):
//     _rocm_fp32_router_gemm (5.5) + unsharded pooler 67MB (11.5)
//     + pre_expert_norm (4.4) + _routing_kernel (5.3)
//   - CTAs   0..127: MFMA 16x16x32_bf16 split-K=4 sharded pooler (8.4MB/rank)
//   - CTAs 128..255: FP32 split-K=4 sharded router (1.05MB/rank, hidden behind pooler!)
//   - Parallel Phase 3: CTAs 0..7 pre_expert_norm + CTAs 8..15 1-wave Top-8 routing!
//
// Kernel 2: fused_l61_unpool_norm_p2p_kernel (Layer 61 MoE tail + final norm)
//   Runs right after stock lamportAR + _post_expert_finalize, so fin [8, 4096]
//   is 100% coherent in L1/L2 (normal cached u32x4 loads!).
//   Replaces 3 ops (20.5 us/step):
//     unsharded unpooler 67MB (11.9) + _ngr tap62 (4.1) + _norm_residual_norm (4.5)
//   - ALL 256 CTAs: MFMA 16x16x32_bf16 split-K=4 sharded unpooler (8.4MB/rank)
//   - CTAs 0..7: fused post_ffn_norm + add_ffn -> s62 (tap62) + final_norm -> final_out!
//
// Strict gfx950 CDNA4 rules: 0 L2 flushes (buffer_wbl2/inv = 0), 0 VGPR spills,
// 0 extra weight VRAM (reads stock row-major weights in place), CUDA-graph safe.
// =============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include "fl_fail.h"   // fused-layer fail-stop protocol

static constexpr int BND_ROWS = 8;
static constexpr int BND_HID  = 8192;
static constexpr int BND_PH   = 4096;
static constexpr int BND_NE   = 256;
static constexpr int BND_TOPK = 8;
static constexpr int BND_TP   = 8;

static constexpr int POOL_ROWS_PER_RANK   = BND_PH / BND_TP;   // 512 = 32 x 16
static constexpr int ROUTER_EXPS_PER_RANK = BND_NE / BND_TP;   // 32
static constexpr int UNPOOL_ROWS_PER_RANK = BND_HID / BND_TP;  // 1024 = 64 x 16

typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef short    s16x8 __attribute__((ext_vector_type(8)));
typedef float    f32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void spin_sleep() {
    asm volatile("s_sleep 1" ::: "memory");
}

__device__ __forceinline__ void wait_vmcnt0() {
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}

__device__ __forceinline__ u32x4 load_u32x4_mall(const void* ptr) {
    const uint64_t* p = reinterpret_cast<const uint64_t*>(ptr);
    uint64_t lo = __hip_atomic_load(p + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    uint64_t hi = __hip_atomic_load(p + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return u32x4{
        (uint32_t)(lo & 0xFFFFFFFFull), (uint32_t)(lo >> 32),
        (uint32_t)(hi & 0xFFFFFFFFull), (uint32_t)(hi >> 32)
    };
}

__device__ __forceinline__ float load_f32_mall(const float* ptr) {
    uint32_t u = __hip_atomic_load(reinterpret_cast<const uint32_t*>(ptr),
                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return __uint_as_float(u);
}

__device__ __forceinline__ float2 load_f32x2_mall(const float* ptr) {
    uint64_t u = __hip_atomic_load(reinterpret_cast<const uint64_t*>(ptr),
                                   __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return make_float2(__uint_as_float((uint32_t)(u & 0xFFFFFFFFull)),
                       __uint_as_float((uint32_t)(u >> 32)));
}

__device__ __forceinline__ void store_f32_mall(float* ptr, float val) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(ptr), __float_as_uint(val),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ void store_u32x4_sys(void* ptr, u32x4 val) {
    uint64_t* p = reinterpret_cast<uint64_t*>(ptr);
    uint64_t lo = ((uint64_t)val.y << 32) | (uint64_t)val.x;
    uint64_t hi = ((uint64_t)val.w << 32) | (uint64_t)val.z;
    __hip_atomic_store(p + 0, lo, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(p + 1, hi, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void store_u32_sys(void* ptr, uint32_t val) {
    __hip_atomic_store(reinterpret_cast<uint32_t*>(ptr), val,
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ float bf16_lo_f32(uint32_t pk) {
    return __uint_as_float((pk & 0xFFFFu) << 16);
}
__device__ __forceinline__ float bf16_hi_f32(uint32_t pk) {
    return __uint_as_float(pk & 0xFFFF0000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
    uint32_t out;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
}

__device__ __forceinline__ s16x8 u32x4_to_s16x8(u32x4 v) {
    return *reinterpret_cast<const s16x8*>(&v);
}

__device__ __forceinline__ uint32_t f32_to_order_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float warp_reduce_sum64(float v) {
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0xB1, 15, 15, true));
    v += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(v), 0x4E, 15, 15, true));
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 32);
    return v;
}

__device__ __forceinline__ uint64_t warp_reduce_max_u64(uint64_t key) {
    uint32_t hi = (uint32_t)(key >> 32);
    uint32_t lo = (uint32_t)(key & 0xFFFFFFFFu);
    {
        uint32_t ohi = __builtin_amdgcn_mov_dpp(hi, 0xB1, 15, 15, true);
        uint32_t olo = __builtin_amdgcn_mov_dpp(lo, 0xB1, 15, 15, true);
        uint64_t ok = ((uint64_t)ohi << 32) | olo;
        if (ok > key) { key = ok; hi = ohi; lo = olo; }
    }
    {
        uint32_t ohi = __builtin_amdgcn_mov_dpp(hi, 0x4E, 15, 15, true);
        uint32_t olo = __builtin_amdgcn_mov_dpp(lo, 0x4E, 15, 15, true);
        uint64_t ok = ((uint64_t)ohi << 32) | olo;
        if (ok > key) { key = ok; hi = ohi; lo = olo; }
    }
    #pragma unroll
    for (int off = 4; off <= 32; off <<= 1) {
        uint32_t ohi = __shfl_xor(hi, off);
        uint32_t olo = __shfl_xor(lo, off);
        uint64_t ok = ((uint64_t)ohi << 32) | olo;
        if (ok > key) { key = ok; hi = ohi; lo = olo; }
    }
    return key;
}

__device__ __forceinline__ float block_reduce_sum256(float v, float* smem4) {
    int tid = threadIdx.x;
    int wid = tid >> 6;
    int lane = tid & 63;
    v = warp_reduce_sum64(v);
    if (lane == 0) smem4[wid] = v;
    __syncthreads();
    float s = smem4[0] + smem4[1] + smem4[2] + smem4[3];
    __syncthreads();
    return s;
}

// -----------------------------------------------------------------------------
// Compact IPC & Local Workspace Structures (~410 KB total per rank!)
// -----------------------------------------------------------------------------
struct alignas(128) BndSlot {
    uint16_t pool_in[BND_ROWS][BND_PH];          // 64 KB
    float    router_in[BND_ROWS][BND_NE];        // 8 KB
    uint16_t branch_in[BND_ROWS][BND_HID];       // 128 KB
    alignas(128) uint32_t pre_peer_ready[BND_TP];
    alignas(128) uint32_t br_peer_ready[BND_TP];
};

struct alignas(128) BndPeerWorkspace {
    BndSlot slots[2];                            // ~402 KB total IPC!
};

struct BndPeers {
    BndPeerWorkspace* peer[BND_TP];
};

struct alignas(128) BndLocalState {
    alignas(128) uint32_t pre_epoch;
    alignas(128) uint32_t epi_epoch;
    alignas(128) uint32_t pre_sk_done[256];      // 0..127 Pooler, 128..255 Router
    alignas(128) uint32_t pre_p2_done[64];       // 0..31 Pooler owners, 32..63 Router owners
    alignas(128) uint32_t epi_sk_done[256];      // split-K=4 Unpooler
    alignas(128) uint32_t epi_p2_done[64];       // 64 Unpooler owners
    alignas(128) float    pool_sk[32][4][BND_ROWS][16];   // 64 KB
    alignas(128) float    rt_sk[32][4][BND_ROWS];         // 4 KB
    alignas(128) float    unpool_sk[64][4][BND_ROWS][16]; // 128 KB
    alignas(128) uint64_t prof_pre[8];
    alignas(128) uint64_t prof_epi[8];
};

// =============================================================================
// KERNEL 1: fused_bnd_pool_route_p2p_kernel
//   Grid: 256 CTAs x 256 threads
//   Reads L1/L2-cached ffn_in [8, 8192] bf16 directly (ZERO Phase-1 overhead!)
// =============================================================================
__launch_bounds__(256, 2)
__global__ void fused_bnd_pool_route_p2p_kernel(
    BndPeers peers,
    BndLocalState* __restrict__ local,
    int rank,
    const uint16_t* __restrict__ ffn_in,         // [8, 8192] bf16 (L1/L2 cached!)
    const uint16_t* __restrict__ W_pool,         // [4096, 8192] bf16
    const float* __restrict__ W_router,          // [256, 8192] fp32
    const uint16_t* __restrict__ pre_exp_w,      // [4096] bf16 (+1.0)
    const float* __restrict__ expert_bias,       // [256] fp32
    float route_scale,
    float router_mult,
    float pre_exp_eps,
    float div_eps,
    uint16_t* __restrict__ h_out,                // [8, 4096] bf16
    float* __restrict__ tw_out,                  // [8, 8] fp32
    int32_t* __restrict__ ids_out,               // [8, 8] int32
    FlFail ff
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;

    const uint32_t ep = __hip_atomic_load(&local->pre_epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    const int slot_id = (int)(ep & 1u);
    if (bid == 0 && tid == 0) local->prof_pre[0] = wall_clock64();

    __shared__ union {
        struct {
            float mfma_acc[4][BND_ROWS][16];
            uint16_t out16[BND_ROWS][16];
            float rt_wsum[4][BND_ROWS];
        } p2;
        struct {
            float red4[4];
            float ns_all[BND_NE];
            int32_t top_ids[BND_TOPK];
            float top_sc[BND_TOPK];
        } p3;
    } smem;

    // -------------------------------------------------------------------------
    // PARALLEL POOLER (CTAs 0..127) + ROUTER (CTAs 128..255)
    //   Both read ffn_in via NORMAL L1/L2-cached global_load_dwordx4!
    // -------------------------------------------------------------------------
    if (bid < 128) {
        const int tile = bid >> 2;           // 0..31
        const int sk   = bid & 3;            // 0..3 (2048 K/CTA -> 512 K/wave = 16 MFMAs)
        const int k_cta = sk * 2048;
        const int row_base = rank * POOL_ROWS_PER_RANK + tile * 16;

        const int l_row = lane & 15;
        const int l_k   = (lane >> 4) * 8;
        const uint16_t* w_base = W_pool + (size_t)(row_base + l_row) * BND_HID + k_cta + wid * 512 + l_k;
        const uint16_t* x_base = ffn_in + (size_t)l_row * BND_HID + k_cta + wid * 512 + l_k;
        const bool active_b = (l_row < BND_ROWS);

        f32x4 acc = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll 1
        for (int b = 0; b < 2; ++b) {
            int boff = b * 256;
            u32x4 wv[8], xv[8];
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                wv[ks] = *reinterpret_cast<const u32x4*>(w_base + boff + ks * 32);
                xv[ks] = active_b ? *reinterpret_cast<const u32x4*>(x_base + boff + ks * 32) : u32x4{0,0,0,0};
            }
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(
                    u32x4_to_s16x8(wv[ks]), u32x4_to_s16x8(xv[ks]), acc, 0, 0, 0);
            }
        }

        if (active_b) {
            const int r4 = (lane >> 4) * 4;
            smem.p2.mfma_acc[wid][l_row][r4 + 0] = acc[0];
            smem.p2.mfma_acc[wid][l_row][r4 + 1] = acc[1];
            smem.p2.mfma_acc[wid][l_row][r4 + 2] = acc[2];
            smem.p2.mfma_acc[wid][l_row][r4 + 3] = acc[3];
        }
        __syncthreads();

        if (tid < 128) {
            const int t = tid >> 4;
            const int r = tid & 15;
            float s = smem.p2.mfma_acc[0][t][r] + smem.p2.mfma_acc[1][t][r]
                    + smem.p2.mfma_acc[2][t][r] + smem.p2.mfma_acc[3][t][r];
            store_f32_mall(&local->pool_sk[tile][sk][t][r], s);
        }
        wait_vmcnt0();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&local->pre_sk_done[bid], ep, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }

        if (sk == 0) {
            int wf = 0;   // bounded wait + global word; any failure: the CTA leaves
            if (tid < 4) wf = fl_wait(ff, [&] { return __hip_atomic_load(&local->pre_sk_done[tile * 4 + tid],
                                         __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == ep; }, 44, FL_SLOT_BND, bid, tid, true);
            if (__syncthreads_or(wf)) return;

            if (tid < 64) {
                const int t = tid >> 3;
                const int r_pair = (tid & 7) * 2;
                float2 p0 = load_f32x2_mall(&local->pool_sk[tile][0][t][r_pair]);
                float2 p1 = load_f32x2_mall(&local->pool_sk[tile][1][t][r_pair]);
                float2 p2 = load_f32x2_mall(&local->pool_sk[tile][2][t][r_pair]);
                float2 p3 = load_f32x2_mall(&local->pool_sk[tile][3][t][r_pair]);
                *reinterpret_cast<uint32_t*>(&smem.p2.out16[t][r_pair]) =
                    pack_bf16x2(p0.x + p1.x + p2.x + p3.x, p0.y + p1.y + p2.y + p3.y);
            }
            __syncthreads();

            if (tid < 128) {
                const int p = (rank + (tid & 7)) & 7;
                const int t = (tid >> 3) & 7;
                const int half = tid >> 6;
                u32x4 v = *reinterpret_cast<const u32x4*>(&smem.p2.out16[t][half * 8]);
                store_u32x4_sys(&peers.peer[p]->slots[slot_id].pool_in[t][row_base + half * 8], v);
            }
            wait_vmcnt0();
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(&local->pre_p2_done[tile], ep, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    } else {
        // CTAs 128..255: Split-K=4 FP32 Router (L1/L2-cached ffn_in loads!)
        const int rbid = bid - 128;
        const int tile = rbid >> 2;
        const int sk   = rbid & 3;
        const int k_cta = sk * 2048;
        const int e_glob = rank * ROUTER_EXPS_PER_RANK + tile;
        const int k0 = k_cta + tid * 4;
        const int k1 = k_cta + 1024 + tid * 4;
        float4 w0 = *reinterpret_cast<const float4*>(W_router + (size_t)e_glob * BND_HID + k0);
        float4 w1 = *reinterpret_cast<const float4*>(W_router + (size_t)e_glob * BND_HID + k1);

        #pragma unroll
        for (int t = 0; t < BND_ROWS; ++t) {
            u32x2 x0 = *reinterpret_cast<const u32x2*>(ffn_in + (size_t)t * BND_HID + k0);
            u32x2 x1 = *reinterpret_cast<const u32x2*>(ffn_in + (size_t)t * BND_HID + k1);
            float a = w0.x * bf16_lo_f32(x0.x) + w0.y * bf16_hi_f32(x0.x)
                    + w0.z * bf16_lo_f32(x0.y) + w0.w * bf16_hi_f32(x0.y)
                    + w1.x * bf16_lo_f32(x1.x) + w1.y * bf16_hi_f32(x1.x)
                    + w1.z * bf16_lo_f32(x1.y) + w1.w * bf16_hi_f32(x1.y);
            float v = warp_reduce_sum64(a);
            if (lane == 0) smem.p2.rt_wsum[wid][t] = v;
        }
        __syncthreads();
        if (tid < BND_ROWS) {
            float s = smem.p2.rt_wsum[0][tid] + smem.p2.rt_wsum[1][tid]
                    + smem.p2.rt_wsum[2][tid] + smem.p2.rt_wsum[3][tid];
            store_f32_mall(&local->rt_sk[tile][sk][tid], s);
        }
        wait_vmcnt0();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&local->pre_sk_done[bid], ep, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }

        if (sk == 0) {
            int wf = 0;
            if (tid < 4) wf = fl_wait(ff, [&] { return __hip_atomic_load(&local->pre_sk_done[128 + tile * 4 + tid],
                                         __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == ep; }, 44, FL_SLOT_BND, bid, tid, true);
            if (__syncthreads_or(wf)) return;
            if (wid == 0) {
                const int p = (rank + (lane & 7)) & 7;
                const int t = lane >> 3;
                float r0 = load_f32_mall(&local->rt_sk[tile][0][t]);
                float r1 = load_f32_mall(&local->rt_sk[tile][1][t]);
                float r2 = load_f32_mall(&local->rt_sk[tile][2][t]);
                float r3 = load_f32_mall(&local->rt_sk[tile][3][t]);
                float sum = (r0 + r1 + r2 + r3) * router_mult;
                store_u32_sys(&peers.peer[p]->slots[slot_id].router_in[t][e_glob], __float_as_uint(sum));
            }
            wait_vmcnt0();
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(&local->pre_p2_done[32 + tile], ep, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }

    if (bid >= 16) return;

    if (bid == 0) {
        if (tid == 0) local->prof_pre[1] = wall_clock64();
        int wf = 0;
        if (tid < 64) wf = fl_wait(ff, [&] { return __hip_atomic_load(&local->pre_p2_done[tid], __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT) == ep; }, 44, FL_SLOT_BND, bid, tid, true);
        if (__syncthreads_or(wf)) return;
        if (tid == 0) local->prof_pre[2] = wall_clock64();
        if (tid < BND_TP) {
            const int p = (rank + tid) & 7;
            __hip_atomic_store(&peers.peer[p]->slots[slot_id].pre_peer_ready[rank], ep,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    // -------------------------------------------------------------------------
    // PARALLEL PHASE 3: CTAs 0..7 = pre_expert_norm, CTAs 8..15 = 1-wave Top-8!
    // -------------------------------------------------------------------------
    BndSlot* my_slot = &peers.peer[rank]->slots[slot_id];
    int wf = 0;   // peer wait bounded + global word (ids_out keeps valid old ids: zero-initialized by the host)
    if (tid < BND_TP) wf = fl_wait(ff, [&] { return __hip_atomic_load(&my_slot->pre_peer_ready[tid], __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_SYSTEM) == ep; }, 45, FL_SLOT_BND, bid, tid, true);
    if (__syncthreads_or(wf)) return;
    if (bid == 0 && tid == 0) local->prof_pre[3] = wall_clock64();

    if (bid < BND_ROWS) {
        const int t = bid;
        float x_reg[16];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            int d = g * 2048 + tid * 8;
            u32x4 xv = load_u32x4_mall(&my_slot->pool_in[t][d]);
            uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w};
            int base = g * 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float x0 = bf16_lo_f32(xw[j]);
                float x1 = bf16_hi_f32(xw[j]);
                x_reg[base + j * 2 + 0] = x0;
                x_reg[base + j * 2 + 1] = x1;
                sum_sq += x0 * x0 + x1 * x1;
            }
        }

        float inv = rsqrtf(block_reduce_sum256(sum_sq, smem.p3.red4) * (1.0f / (float)BND_PH) + pre_exp_eps);

        uint16_t* h_row = h_out + t * BND_PH;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            int d = g * 2048 + tid * 8;
            int base = g * 8;
            u32x4 wv = *reinterpret_cast<const u32x4*>(pre_exp_w + d);
            uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
            uint32_t out_w[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float w0 = bf16_lo_f32(ww[j]) + 1.0f;
                float w1 = bf16_hi_f32(ww[j]) + 1.0f;
                out_w[j] = pack_bf16x2(x_reg[base + j * 2 + 0] * inv * w0,
                                       x_reg[base + j * 2 + 1] * inv * w1);
            }
            *reinterpret_cast<u32x4*>(h_row + d) = {out_w[0], out_w[1], out_w[2], out_w[3]};
        }
        if (bid == 0 && tid == 0) {
            local->prof_pre[4] = wall_clock64();
            __hip_atomic_store(&local->pre_epoch, ep, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        const int t = bid - BND_ROWS;
        if (wid == 0) {
            float g4[4], b4[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int e = lane + i * 64;
                g4[i] = load_f32_mall(&my_slot->router_in[t][e]);
                b4[i] = expert_bias[e];
            }
            uint64_t keys[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int e = lane + i * 64;
                float s = 1.0f / (1.0f + __expf(-g4[i]));
                smem.p3.ns_all[e] = s;
                keys[i] = ((uint64_t)f32_to_order_u32(s + b4[i]) << 32) | (uint64_t)(255u - (uint32_t)e);
            }

            float score_sum = 0.0f;
            #pragma unroll 1
            for (int k = 0; k < BND_TOPK; ++k) {
                uint64_t best = keys[0];
                if (keys[1] > best) best = keys[1];
                if (keys[2] > best) best = keys[2];
                if (keys[3] > best) best = keys[3];

                best = warp_reduce_max_u64(best);
                int32_t best_e = 255 - (int32_t)(best & 0xFFu);

                if ((best_e & 63) == lane) {
                    int slot = best_e >> 6;
                    if (slot == 0) keys[0] = 0ULL;
                    else if (slot == 1) keys[1] = 0ULL;
                    else if (slot == 2) keys[2] = 0ULL;
                    else keys[3] = 0ULL;
                }
                float cs = smem.p3.ns_all[best_e];
                score_sum += cs;
                if (lane == 0) {
                    smem.p3.top_ids[k] = best_e;
                    smem.p3.top_sc[k]  = cs;
                }
            }
            if (lane < BND_TOPK) {
                float inv_sum = route_scale / (score_sum + div_eps);
                ids_out[t * BND_TOPK + lane] = smem.p3.top_ids[lane];
                tw_out[t * BND_TOPK + lane]  = smem.p3.top_sc[lane] * inv_sum;
            }
            if (bid == BND_ROWS && lane == 0) local->prof_pre[5] = wall_clock64();
        }
    }
}

// =============================================================================
// KERNEL 2: fused_l61_unpool_norm_p2p_kernel
//   Grid: 256 CTAs x 256 threads
//   Reads L1/L2-cached fin [8, 4096] bf16 directly from stock post_expert_finalize!
// =============================================================================
__launch_bounds__(256, 2)
__global__ void fused_l61_unpool_norm_p2p_kernel(
    BndPeers peers,
    BndLocalState* __restrict__ local,
    int rank,
    const uint16_t* __restrict__ fin_in,         // [8, 4096] bf16 (L1/L2 cached!)
    const uint16_t* __restrict__ W_unpool,       // [8192, 4096] bf16
    const float* __restrict__ stream_in,         // [8, 8192] fp32 (s61)
    const uint16_t* __restrict__ post_ffn_w,     // [8192] bf16 (before=True, +1.0)
    const float* __restrict__ alpha,             // [8192] fp32
    const float* __restrict__ beta,              // [8192] fp32
    const uint16_t* __restrict__ final_norm_w,   // [8192] bf16 (before=False, +1.0)
    float post_ffn_eps,
    float final_eps,
    float post_ffn_gain_center,
    float final_gain_center,
    float* __restrict__ s62_out,                 // [8, 8192] fp32 (tap62!)
    uint16_t* __restrict__ final_out,            // [8, 8192] bf16 (after model.norm!)
    FlFail ff
) {
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 6;
    const int lane = tid & 63;

    const uint32_t ep = __hip_atomic_load(&local->epi_epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    const int slot_id = (int)(ep & 1u);
    BndSlot* my_slot = &peers.peer[rank]->slots[slot_id];
    if (bid == 0 && tid == 0) local->prof_epi[0] = wall_clock64();

    __shared__ union {
        float red[4];
        struct {
            float mfma_acc[4][BND_ROWS][16];
            uint16_t out16[BND_ROWS][16];
        } u2;
    } smem;

    // -------------------------------------------------------------------------
    // PHASE 1 (ALL 256 CTAs!): MFMA 16x16x32 Split-K=4 Sharded Unpooler
    //   Reads fin_in via NORMAL L1/L2-cached global_load_dwordx4!
    // -------------------------------------------------------------------------
    {
        const int tile = bid >> 2;
        const int sk   = bid & 3;
        const int k_cta = sk * 1024;
        const int row_base = rank * UNPOOL_ROWS_PER_RANK + tile * 16;
        const int l_row = lane & 15;
        const int l_k   = (lane >> 4) * 8;
        const uint16_t* wu_ptr = W_unpool + (size_t)(row_base + l_row) * BND_PH + k_cta + wid * 256 + l_k;
        const uint16_t* x_ptr  = fin_in   + (size_t)l_row * BND_PH + k_cta + wid * 256 + l_k;
        const bool active_b = (l_row < BND_ROWS);

        u32x4 wv[8], xv[8];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            wv[ks] = *reinterpret_cast<const u32x4*>(wu_ptr + ks * 32);
            xv[ks] = active_b ? *reinterpret_cast<const u32x4*>(x_ptr + ks * 32) : u32x4{0,0,0,0};
        }

        f32x4 acc = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(
                u32x4_to_s16x8(wv[ks]), u32x4_to_s16x8(xv[ks]), acc, 0, 0, 0);
        }

        if (active_b) {
            const int r4 = (lane >> 4) * 4;
            smem.u2.mfma_acc[wid][l_row][r4 + 0] = acc[0];
            smem.u2.mfma_acc[wid][l_row][r4 + 1] = acc[1];
            smem.u2.mfma_acc[wid][l_row][r4 + 2] = acc[2];
            smem.u2.mfma_acc[wid][l_row][r4 + 3] = acc[3];
        }
        __syncthreads();

        if (tid < 128) {
            const int t = tid >> 4;
            const int r = tid & 15;
            float s = smem.u2.mfma_acc[0][t][r] + smem.u2.mfma_acc[1][t][r]
                    + smem.u2.mfma_acc[2][t][r] + smem.u2.mfma_acc[3][t][r];
            store_f32_mall(&local->unpool_sk[tile][sk][t][r], s);
        }
        wait_vmcnt0();
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(&local->epi_sk_done[bid], ep, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }

        if (sk == 0) {
            int wf = 0;
            if (tid < 4) wf = fl_wait(ff, [&] { return __hip_atomic_load(&local->epi_sk_done[tile * 4 + tid],
                                         __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) == ep; }, 46, FL_SLOT_BND, bid, tid, true);
            if (__syncthreads_or(wf)) return;

            if (tid < 64) {
                const int t = tid >> 3;
                const int r_pair = (tid & 7) * 2;
                float2 p0 = load_f32x2_mall(&local->unpool_sk[tile][0][t][r_pair]);
                float2 p1 = load_f32x2_mall(&local->unpool_sk[tile][1][t][r_pair]);
                float2 p2 = load_f32x2_mall(&local->unpool_sk[tile][2][t][r_pair]);
                float2 p3 = load_f32x2_mall(&local->unpool_sk[tile][3][t][r_pair]);
                *reinterpret_cast<uint32_t*>(&smem.u2.out16[t][r_pair]) =
                    pack_bf16x2(p0.x + p1.x + p2.x + p3.x, p0.y + p1.y + p2.y + p3.y);
            }
            __syncthreads();

            if (tid < 128) {
                const int p = (rank + (tid & 7)) & 7;
                const int t = (tid >> 3) & 7;
                const int half = tid >> 6;
                u32x4 v = *reinterpret_cast<const u32x4*>(&smem.u2.out16[t][half * 8]);
                store_u32x4_sys(&peers.peer[p]->slots[slot_id].branch_in[t][row_base + half * 8], v);
            }
            wait_vmcnt0();
            __syncthreads();
            if (tid == 0) {
                __hip_atomic_store(&local->epi_p2_done[tile], ep, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }

    if (bid >= BND_ROWS) return;

    if (bid == 0) {
        if (tid == 0) local->prof_epi[1] = wall_clock64();
        int wf = 0;
        if (tid < 64) wf = fl_wait(ff, [&] { return __hip_atomic_load(&local->epi_p2_done[tid], __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT) == ep; }, 46, FL_SLOT_BND, bid, tid, true);
        if (__syncthreads_or(wf)) return;
        if (tid == 0) local->prof_epi[2] = wall_clock64();
        if (tid < BND_TP) {
            const int p = (rank + tid) & 7;
            __hip_atomic_store(&peers.peer[p]->slots[slot_id].br_peer_ready[rank], ep,
                               __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    // -------------------------------------------------------------------------
    // PHASE 2: CTAs 0..7 — Fused post_ffn_norm + add_ffn -> s62 (tap62) + final_norm!
    // -------------------------------------------------------------------------
    int wf = 0;
    if (tid < BND_TP) wf = fl_wait(ff, [&] { return __hip_atomic_load(&my_slot->br_peer_ready[tid],
                                 __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == ep; }, 47, FL_SLOT_BND, bid, tid, true);
    if (__syncthreads_or(wf)) return;
    if (bid == 0 && tid == 0) local->prof_epi[3] = wall_clock64();

    const int t = bid;
    const float* st_row = stream_in + t * BND_HID;
    float* s62_row = s62_out + t * BND_HID;
    uint16_t* fo_row = final_out + t * BND_HID;

    float x_reg[32];
    float s_reg[32];
    float sum_sq_x = 0.0f;

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int d = g * 2048 + tid * 8;
        u32x4 bv  = load_u32x4_mall(&my_slot->branch_in[t][d]);
        u32x4 pwv = *reinterpret_cast<const u32x4*>(post_ffn_w + d);
        float4 s0 = *reinterpret_cast<const float4*>(st_row + d);
        float4 s1 = *reinterpret_cast<const float4*>(st_row + d + 4);
        uint32_t bw[4]  = {bv.x, bv.y, bv.z, bv.w};
        uint32_t pww[4] = {pwv.x, pwv.y, pwv.z, pwv.w};
        int base = g * 8;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float x0 = bf16_lo_f32(bw[j]) * (bf16_lo_f32(pww[j]) + post_ffn_gain_center);
            float x1 = bf16_hi_f32(bw[j]) * (bf16_hi_f32(pww[j]) + post_ffn_gain_center);
            x_reg[base + j * 2 + 0] = x0;
            x_reg[base + j * 2 + 1] = x1;
            sum_sq_x += x0 * x0 + x1 * x1;
        }
        s_reg[base + 0] = s0.x; s_reg[base + 1] = s0.y; s_reg[base + 2] = s0.z; s_reg[base + 3] = s0.w;
        s_reg[base + 4] = s1.x; s_reg[base + 5] = s1.y; s_reg[base + 6] = s1.z; s_reg[base + 7] = s1.w;
    }

    float inv_x = rsqrtf(block_reduce_sum256(sum_sq_x, smem.red) * (1.0f / (float)BND_HID) + post_ffn_eps);
    float sum_sq_s62 = 0.0f;

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int d = g * 2048 + tid * 8;
        int base = g * 8;
        float4 a0 = *reinterpret_cast<const float4*>(alpha + d);
        float4 a1 = *reinterpret_cast<const float4*>(alpha + d + 4);
        float4 be0 = *reinterpret_cast<const float4*>(beta + d);
        float4 be1 = *reinterpret_cast<const float4*>(beta + d + 4);
        float av[8]  = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        float bev[8] = {be0.x, be0.y, be0.z, be0.w, be1.x, be1.y, be1.z, be1.w};
        float s62[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = av[j] * s_reg[base + j] + bev[j] * (x_reg[base + j] * inv_x);
            s62[j] = v;
            s_reg[base + j] = v;
            sum_sq_s62 += v * v;
        }
        *reinterpret_cast<float4*>(s62_row + d)     = make_float4(s62[0], s62[1], s62[2], s62[3]);
        *reinterpret_cast<float4*>(s62_row + d + 4) = make_float4(s62[4], s62[5], s62[6], s62[7]);
    }

    float inv_f = rsqrtf(block_reduce_sum256(sum_sq_s62, smem.red) * (1.0f / (float)BND_HID) + final_eps);

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        int d = g * 2048 + tid * 8;
        int base = g * 8;
        u32x4 fwv = *reinterpret_cast<const u32x4*>(final_norm_w + d);
        uint32_t fww[4] = {fwv.x, fwv.y, fwv.z, fwv.w};
        uint32_t out_w[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float fw0 = bf16_lo_f32(fww[j]) + final_gain_center;
            float fw1 = bf16_hi_f32(fww[j]) + final_gain_center;
            out_w[j] = pack_bf16x2(s_reg[base + j * 2 + 0] * inv_f * fw0,
                                   s_reg[base + j * 2 + 1] * inv_f * fw1);
        }
        *reinterpret_cast<u32x4*>(fo_row + d) = {out_w[0], out_w[1], out_w[2], out_w[3]};
    }

    if (bid == 0 && tid == 0) {
        local->prof_epi[4] = wall_clock64();
        __hip_atomic_store(&local->epi_epoch, ep, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
}

// =============================================================================
// C API
// =============================================================================
struct BndContext {
    int rank;
    BndPeerWorkspace* local_peer_ws;
    BndPeers peers;
    BndLocalState* local_state;
    FlFail fail;   // set by bnd_set_fail (zero = no global word)
};

extern "C" {

size_t bnd_peer_workspace_bytes() { return sizeof(BndPeerWorkspace); }
size_t bnd_ipc_handle_bytes()     { return sizeof(hipIpcMemHandle_t); }

int bnd_alloc_peer_ws(void** out_ptr, void* out_handle) {
    void* ptr = nullptr;
    hipError_t err = hipMalloc(&ptr, sizeof(BndPeerWorkspace));
    if (err != hipSuccess) return (int)err;
    err = hipMemset(ptr, 0, sizeof(BndPeerWorkspace));
    if (err != hipSuccess) { (void)hipFree(ptr); return (int)err; }
    err = hipDeviceSynchronize();
    if (err != hipSuccess) { (void)hipFree(ptr); return (int)err; }
    hipIpcMemHandle_t h;
    err = hipIpcGetMemHandle(&h, ptr);
    if (err != hipSuccess) { (void)hipFree(ptr); return (int)err; }
    *out_ptr = ptr;
    memcpy(out_handle, &h, sizeof(hipIpcMemHandle_t));
    return 0;
}

int bnd_create_context(int rank, void* local_peer_ws, const void* all_handles_flat, void** out_ctx) {
    BndContext* ctx = new BndContext();
    ctx->rank = rank;
    ctx->local_peer_ws = reinterpret_cast<BndPeerWorkspace*>(local_peer_ws);
    const hipIpcMemHandle_t* handles = reinterpret_cast<const hipIpcMemHandle_t*>(all_handles_flat);
    for (int p = 0; p < BND_TP; ++p) {
        if (p == rank) {
            ctx->peers.peer[p] = ctx->local_peer_ws;
        } else {
            void* remote_ptr = nullptr;
            hipError_t err = hipIpcOpenMemHandle(&remote_ptr, handles[p], hipIpcMemLazyEnablePeerAccess);
            if (err != hipSuccess) { delete ctx; return (int)err; }
            ctx->peers.peer[p] = reinterpret_cast<BndPeerWorkspace*>(remote_ptr);
        }
    }
    void* ls = nullptr;
    hipError_t err = hipMalloc(&ls, sizeof(BndLocalState));
    if (err != hipSuccess) { delete ctx; return (int)err; }
    err = hipMemset(ls, 0, sizeof(BndLocalState));
    if (err != hipSuccess) { (void)hipFree(ls); delete ctx; return (int)err; }
    ctx->local_state = reinterpret_cast<BndLocalState*>(ls);
    *out_ctx = ctx;
    return 0;
}

void bnd_set_fail(void* vctx, const uint64_t* hw, int32_t tp) {   // the fused layer's health words
    BndContext* ctx = reinterpret_cast<BndContext*>(vctx);
    for (int p = 0; p < 8; ++p) ctx->fail.hw[p] = (p < tp) ? reinterpret_cast<int32_t*>(hw[p]) : nullptr;
    ctx->fail.rank = ctx->rank;
    ctx->fail.tp = tp;
}

void bnd_destroy_context(void* vctx) {
    if (!vctx) return;
    BndContext* ctx = reinterpret_cast<BndContext*>(vctx);
    for (int p = 0; p < BND_TP; ++p) {
        if (p != ctx->rank && ctx->peers.peer[p]) (void)hipIpcCloseMemHandle(ctx->peers.peer[p]);
    }
    if (ctx->local_state) (void)hipFree(ctx->local_state);
    if (ctx->local_peer_ws) (void)hipFree(ctx->local_peer_ws);
    delete ctx;
}

int bnd_launch_pool_route(
    void* vctx, void* stream_ptr,
    const void* ffn_in,
    const void* W_pool, const void* W_router,
    const void* pre_exp_w, const void* expert_bias,
    float route_scale, float router_mult, float pre_exp_eps, float div_eps,
    void* h_out, void* tw_out, void* ids_out
) {
    BndContext* ctx = reinterpret_cast<BndContext*>(vctx);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        fused_bnd_pool_route_p2p_kernel,
        dim3(256), dim3(256), 0, s,
        ctx->peers, ctx->local_state, ctx->rank,
        reinterpret_cast<const uint16_t*>(ffn_in),
        reinterpret_cast<const uint16_t*>(W_pool),
        reinterpret_cast<const float*>(W_router),
        reinterpret_cast<const uint16_t*>(pre_exp_w),
        reinterpret_cast<const float*>(expert_bias),
        route_scale, router_mult, pre_exp_eps, div_eps,
        reinterpret_cast<uint16_t*>(h_out),
        reinterpret_cast<float*>(tw_out),
        reinterpret_cast<int32_t*>(ids_out), ctx->fail
    );
    return (int)hipGetLastError();
}

int bnd_launch_l61_unpool_norm(
    void* vctx, void* stream_ptr,
    const void* fin_in,
    const void* W_unpool, const void* stream_in, const void* post_ffn_w,
    const void* alpha, const void* beta, const void* final_norm_w,
    float post_ffn_eps, float final_eps,
    float post_ffn_gain_center, float final_gain_center,
    void* s62_out, void* final_out
) {
    BndContext* ctx = reinterpret_cast<BndContext*>(vctx);
    hipStream_t s = reinterpret_cast<hipStream_t>(stream_ptr);
    hipLaunchKernelGGL(
        fused_l61_unpool_norm_p2p_kernel,
        dim3(256), dim3(256), 0, s,
        ctx->peers, ctx->local_state, ctx->rank,
        reinterpret_cast<const uint16_t*>(fin_in),
        reinterpret_cast<const uint16_t*>(W_unpool),
        reinterpret_cast<const float*>(stream_in),
        reinterpret_cast<const uint16_t*>(post_ffn_w),
        reinterpret_cast<const float*>(alpha),
        reinterpret_cast<const float*>(beta),
        reinterpret_cast<const uint16_t*>(final_norm_w),
        post_ffn_eps, final_eps,
        post_ffn_gain_center, final_gain_center,
        reinterpret_cast<float*>(s62_out),
        reinterpret_cast<uint16_t*>(final_out), ctx->fail
    );
    return (int)hipGetLastError();
}

void bnd_get_prof(void* vctx, uint64_t* out_pre8, uint64_t* out_epi8) {
    BndContext* ctx = reinterpret_cast<BndContext*>(vctx);
    (void)hipMemcpy(out_pre8, ctx->local_state->prof_pre, 8 * sizeof(uint64_t), hipMemcpyDeviceToHost);
    (void)hipMemcpy(out_epi8, ctx->local_state->prof_epi, 8 * sizeof(uint64_t), hipMemcpyDeviceToHost);
}

} // extern "C"
