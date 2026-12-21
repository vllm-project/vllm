# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90a NVLink multicast fused MoE finalize + residual_norm
(`ERGO_TP8_MCAST_FINALIZE=1`) and 1-launch SymmMem fused tail
(`ERGO_TP8_SYM_FUSED_TAIL=1`) for Pure TP8 decode.

Two verified SM90a CUDA paths (zero cluster barriers, 100% CUDA-graph safe, exact
stock BF16 rounding boundaries):

1. NVLS Multicast Parallel RS+AG (`ERGO_TP8_MCAST_FINALIZE=1`, `T in [min_t, max_t]`):
   Over a 2-slot race-free `McastGPUBuffer` ring:
   - `tp8_pack_signal_kernel` (`grid=(T, 9)`, `block=256`):
     Packs `[T, 9, H]` into unicast `slot.routes_buf` + emits Phase-1 arrival flag.
   - `tp8_mcast_rs_finalize_ag_kernel<FUSE_K23>` (`grid=(my_count, 9)`, `block=1024`):
     Parallel `multimem.ld_reduce` on owned striped tokens -> L2 scratch ->
     9th CTA sums 9 rows + `multimem.st` `[t_g, H]` (9x smaller AG write) + Phase-2.
     When `FUSE_K23=true` (`T <= 72`), also runs Phase-3 residual_norm in-place.
   - `tp8_wait_residual_norm_kernel` (`grid=(T,)`, `block=1024`):
     Standalone Phase-3 fallback for `T > 72` or `ERGO_TP8_MCAST_FUSE_K23=0`.

2. 1-Launch SymmMem Fused Tail (`ERGO_TP8_SYM_FUSED_TAIL=1`, `1 <= T <= 512`):
   - `tp8_sym_fused_tail_kernel` (`grid=(T, 9)`, `block=1024`, zero register spills):
     Replaces both Triton `_tp8_norm_routes_inplace_kernel` and
     `_tp8_combine_residual_norm_kernel` with a single SM90a CUDA launch supporting
     both `[T, 9, H]` (`layout_split=0`) and direct zero-copy `[T*8, H] + [T, H]`
     (`layout_split=1`) SymmMem layouts with L2-coherent `atomicExch` counter reset.

Fails closed (returns `None`) to the Triton SymmMem fastpath if SM90 multicast /
JIT / guards do not match.
"""

from __future__ import annotations

import ctypes as ct
import os
import pathlib

import torch
import torch.distributed as dist

import vllm.envs
from vllm.logger import init_logger

_log = init_logger(__name__)

_HIDDEN = 8192
_TOP_K = 8
_ROUTES = _TOP_K + 1  # 8 routed + 1 shared
_TP_SIZE = 8
_NUM_SLOTS = 2

_CUDA_SRC = r"""
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace ergo_mcast {

constexpr int H = 8192;
constexpr int K = 8;
constexpr int ROUTES = 9;
constexpr int TP = 8;

struct McastFinalizeArgs {
    const __nv_bfloat16* routed;
    const void* permuted_idx;        // int32* or int64* or nullptr
    const __nv_bfloat16* shared;
    const float* expert_norm_scale;  // [num_experts, H]
    const float* shared_scale;       // [H]
    const void* topk_weights;        // float* or bf16*
    const void* topk_ids;            // int32* or int64*
    const float* residual;           // [T, H] fp32
    const float* post_weight;        // [H] fp32
    const float* branch_coef;        // [H] fp32
    const float* residual_coef;      // [H] fp32
    const float* next_weight;        // [H] fp32
    float* residual_out;             // [T, H] fp32
    __nv_bfloat16* next_input;       // [T, H] bf16
    __nv_bfloat16* local_normed;     // [max_my_count, 9, H] bf16 L2 scratch
    uintptr_t local_base;            // unicast McastGPUBuffer base
    uintptr_t mcast_base;            // multicast McastGPUBuffer base
    // [0]=gen, [1]=arr1, [2]=arr2, [3]=arr3, [4..]=token_done
    uint32_t* state;
    int64_t slot_bytes;
    int64_t branch_off;
    int64_t p1_off;
    int64_t p2_off;
    int64_t stride_ids;
    int64_t stride_tw;
    int64_t stride_w;
    int num_tokens;
    int num_experts;
    int rank;
    int perm_is_i64;
    int ids_is_i64;
    int tw_is_bf16;
    float eps;
};

#define DEV __device__ __forceinline__

DEV uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

DEV void multimem_st_release_sys_u32(uint32_t* mcast_ptr, uint32_t val) {
    asm volatile("multimem.st.release.sys.global.u32 [%0], %1;"
                 :: "l"(mcast_ptr), "r"(val) : "memory");
    asm volatile("fence.proxy.alias;" ::: "memory");
}

DEV uint4 multimem_ld_reduce_bf16x8(const void* mcast_addr) {
    uint32_t r0, r1, r2, r3;
    asm volatile(
        "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 "
        "{%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "l"(mcast_addr)
        : "memory"
    );
    return make_uint4(r0, r1, r2, r3);
}

DEV void multimem_st_v4_u32(void* mcast_addr, uint4 v) {
    asm volatile(
        "multimem.st.relaxed.sys.global.v4.f32 [%0], {%1,%2,%3,%4};"
        :: "l"(mcast_addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

DEV uint4 ld_global_cg_v4_u32(const void* addr) {
    uint32_t r0, r1, r2, r3;
    asm volatile(
        "ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "l"(addr)
        : "memory"
    );
    return make_uint4(r0, r1, r2, r3);
}

DEV void st_global_cg_v4_u32(void* addr, uint4 v) {
    asm volatile(
        "st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory"
    );
}

DEV uint32_t atomic_add_acq_rel_gpu_u32(uint32_t* ptr, uint32_t val) {
    uint32_t prev;
    asm volatile(
        "atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
        : "=r"(prev)
        : "l"(ptr), "r"(val)
        : "memory"
    );
    return prev;
}

DEV float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

DEV int64_t load_index(const void* base, int64_t idx, int is_i64) {
    if (is_i64) {
        return reinterpret_cast<const int64_t*>(base)[idx];
    }
    return static_cast<int64_t>(reinterpret_cast<const int32_t*>(base)[idx]);
}

DEV float load_topk_weight(const void* base, int64_t idx, int is_bf16) {
    if (is_bf16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(base)[idx]);
    }
    return reinterpret_cast<const float*>(base)[idx];
}

DEV void unpack_bf16x8(uint4 packed, float out[8]) {
    uint32_t w[4] = {packed.x, packed.y, packed.z, packed.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&w[i]);
        float2 f2 = __bfloat1622float2(b2);
        out[2 * i] = f2.x;
        out[2 * i + 1] = f2.y;
    }
}

DEV uint4 pack_bf16x8(const float vals[8]) {
    uint32_t w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(vals[2 * i], vals[2 * i + 1]);
        w[i] = *reinterpret_cast<const uint32_t*>(&b2);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

DEV void wait_all_ranks_flag(const uint32_t* local_flags, uint32_t expected) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < TP) {
        while (ld_acquire_sys_u32(local_flags + tid) != expected) {
        }
    }
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Kernel 1: Pack local [T, 9, H] into unicast slot.routes_buf + Phase-1 signal
// Grid: (T, 9), Block: 256 (each thread copies 4 x 16B = 64B; 256*64 = 16KB)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void tp8_pack_signal_kernel(McastFinalizeArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    const int k = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    const uint32_t gen = a.state[0];
    const int slot = static_cast<int>(gen & 1u);
    const int64_t slot_off = static_cast<int64_t>(slot) * a.slot_bytes;

    uint8_t* local_slot = reinterpret_cast<uint8_t*>(a.local_base + slot_off);
    uint8_t* mcast_slot = reinterpret_cast<uint8_t*>(a.mcast_base + slot_off);

    uint4* dst = reinterpret_cast<uint4*>(
        local_slot + (static_cast<int64_t>(t) * ROUTES + k) * H * 2
    );

    const uint4* src = nullptr;
    bool valid = true;
    if (k < K) {
        int64_t row;
        if (a.permuted_idx != nullptr) {
            row = load_index(
                a.permuted_idx, static_cast<int64_t>(t) * K + k, a.perm_is_i64
            );
            valid = (row >= 0);
        } else {
            const int64_t eid = load_index(
                a.topk_ids, static_cast<int64_t>(t) * a.stride_ids + k, a.ids_is_i64
            );
            valid = (eid >= 0);
            row = static_cast<int64_t>(t) * K + k;
        }
        if (valid) {
            src = reinterpret_cast<const uint4*>(a.routed + row * H);
        }
    } else {
        src = reinterpret_cast<const uint4*>(a.shared + static_cast<int64_t>(t) * H);
    }

    // 1024 uint4s per row (16 KB); 256 threads -> 4 uint4s/thread
    if (valid) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            dst[idx] = src[idx];
        }
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            dst[idx] = z;
        }
    }

    __syncthreads();
    if (tid == 0) {
        asm volatile("fence.proxy.alias;" ::: "memory");
        __threadfence_system();
        const uint32_t total = static_cast<uint32_t>(a.num_tokens * ROUTES);
        const uint32_t done = atomicAdd(&a.state[1], 1u) + 1u;
        if (done == total) {
            a.state[1] = 0u;
            uint32_t* p1_mcast = reinterpret_cast<uint32_t*>(mcast_slot + a.p1_off);
            multimem_st_release_sys_u32(p1_mcast + a.rank, gen);
        }
    }
}

// Shared device helper for post_ffn_norm + gated FP32 residual + next_norm
// for one token `t` (1024 threads, 8 elems/thread -> H=8192).
DEV void run_residual_norm_token(
    const McastFinalizeArgs& a,
    const uint8_t* local_slot,
    int t,
    int warp_id,
    int lane_id,
    int col,
    float* s_warps,
    float* s_rstd
) {
    // 1. Load branch[t, col..col+7] from local multicast-written buffer
    const uint4 b_pack = *reinterpret_cast<const uint4*>(
        local_slot + a.branch_off + (static_cast<int64_t>(t) * H + col) * 2
    );
    float b[8];
    unpack_bf16x8(b_pack, b);

    float sq_b = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sq_b += b[j] * b[j];
    }
    sq_b = warp_reduce_sum(sq_b);
    if (lane_id == 0) {
        s_warps[warp_id] = sq_b;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v = s_warps[lane_id];
        v = warp_reduce_sum(v);
        if (lane_id == 0) {
            *s_rstd = rsqrtf(v * (1.0f / static_cast<float>(H)) + a.eps);
        }
    }
    __syncthreads();
    const float rstd_b = *s_rstd;

    // 2. post_ffn_norm + gated FP32 residual update
    const float4 pw0 = reinterpret_cast<const float4*>(a.post_weight + col)[0];
    const float4 pw1 = reinterpret_cast<const float4*>(a.post_weight + col)[1];
    const float4 bc0 = reinterpret_cast<const float4*>(a.branch_coef + col)[0];
    const float4 bc1 = reinterpret_cast<const float4*>(a.branch_coef + col)[1];
    const float4 rc0 = reinterpret_cast<const float4*>(a.residual_coef + col)[0];
    const float4 rc1 = reinterpret_cast<const float4*>(a.residual_coef + col)[1];
    const float* res_in = a.residual + static_cast<int64_t>(t) * H + col;
    const float4 r0 = reinterpret_cast<const float4*>(res_in)[0];
    const float4 r1 = reinterpret_cast<const float4*>(res_in)[1];

    const float pw[8] = {pw0.x, pw0.y, pw0.z, pw0.w, pw1.x, pw1.y, pw1.z, pw1.w};
    const float bc[8] = {bc0.x, bc0.y, bc0.z, bc0.w, bc1.x, bc1.y, bc1.z, bc1.w};
    const float rc[8] = {rc0.x, rc0.y, rc0.z, rc0.w, rc1.x, rc1.y, rc1.z, rc1.w};
    float res[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};

    float sq_r = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float nb = b[j] * rstd_b * pw[j];
        res[j] = res[j] * rc[j] + nb * bc[j];
        sq_r += res[j] * res[j];
    }

    float* res_out_ptr = a.residual_out + static_cast<int64_t>(t) * H + col;
    reinterpret_cast<float4*>(res_out_ptr)[0] =
        make_float4(res[0], res[1], res[2], res[3]);
    reinterpret_cast<float4*>(res_out_ptr)[1] =
        make_float4(res[4], res[5], res[6], res[7]);

    // 3. next_norm -> BF16 next_input
    sq_r = warp_reduce_sum(sq_r);
    if (lane_id == 0) {
        s_warps[warp_id] = sq_r;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v = s_warps[lane_id];
        v = warp_reduce_sum(v);
        if (lane_id == 0) {
            *s_rstd = rsqrtf(v * (1.0f / static_cast<float>(H)) + a.eps);
        }
    }
    __syncthreads();
    const float rstd_r = *s_rstd;

    const float4 nw0 = reinterpret_cast<const float4*>(a.next_weight + col)[0];
    const float4 nw1 = reinterpret_cast<const float4*>(a.next_weight + col)[1];
    const float nw[8] = {nw0.x, nw0.y, nw0.z, nw0.w, nw1.x, nw1.y, nw1.z, nw1.w};

    float nxt[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        nxt[j] = res[j] * rstd_r * nw[j];
    }
    auto* next_dst = reinterpret_cast<uint4*>(
        a.next_input + static_cast<int64_t>(t) * H + col
    );
    *next_dst = pack_bf16x8(nxt);
    __syncthreads();
}

// ---------------------------------------------------------------------------
// Kernel 2 (fused K2+K3 when FUSE_K23=true, T in [8, 72]):
//   Parallel (my_count, 9) 1024-thread CTAs (<= 81 CTAs << 132 H200 SMs):
//   - All 9 * my_count CTAs issue multimem.ld_reduce in parallel (1x NVSwitch)
//   - Local 32-warp __syncthreads() RMSNorm + stock BF16 rounding -> L2 scratch
//   - 9th CTA for each token i sums 9 L2 rows + multimem.st [t_g, H] + Phase-2
//   - When FUSE_K23=true: after completing Phase-1/2, CTAs with cta_id < T
//     immediately wait Phase-2 and run post_ffn_norm + FP32 residual + next_norm
//     + gen++ in the same launch (-63 launches/step, zero extra barriers!).
// Grid: (my_count, 9), Block: 1024 (col = tid * 8 -> full H=8192 per CTA!)
// ---------------------------------------------------------------------------
template <bool FUSE_K23>
__global__ __launch_bounds__(1024)
void tp8_mcast_rs_finalize_ag_kernel(McastFinalizeArgs a) {
    const int i = static_cast<int>(blockIdx.x);      // local token index 0..my_count-1
    const int k = static_cast<int>(blockIdx.y);      // route 0..7, shared=8
    const int tid = static_cast<int>(threadIdx.x);   // 0..1023
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int col = tid * 8;
    const int t_g = a.rank + TP * i;
    const int my_count = static_cast<int>(gridDim.x);

    const uint32_t gen = a.state[0];
    const int slot = static_cast<int>(gen & 1u);
    const int64_t slot_off = static_cast<int64_t>(slot) * a.slot_bytes;

    const uint8_t* local_slot =
        reinterpret_cast<const uint8_t*>(a.local_base + slot_off);
    uint8_t* mcast_slot = reinterpret_cast<uint8_t*>(a.mcast_base + slot_off);

    const uint32_t* p1_local = reinterpret_cast<const uint32_t*>(local_slot + a.p1_off);
    wait_all_ranks_flag(p1_local, gen);

    __shared__ float s_warps[32];
    __shared__ float s_rstd;
    __shared__ int s_is_last;

    uint4* normed_row = reinterpret_cast<uint4*>(
        a.local_normed + (static_cast<int64_t>(i) * ROUTES + k) * H
    );

    bool valid = true;
    int64_t slot_id = -1;
    if (k < K) {
        slot_id = load_index(
            a.topk_ids, static_cast<int64_t>(t_g) * a.stride_ids + k, a.ids_is_i64
        );
        valid = (slot_id >= 0 && slot_id < a.num_experts);
    }

    if (valid) {
        const void* route_mcast = mcast_slot
            + ((static_cast<int64_t>(t_g) * ROUTES + k) * H + col) * 2;
        uint4 red = multimem_ld_reduce_bf16x8(route_mcast);
        float vals[8];
        unpack_bf16x8(red, vals);

        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sq += vals[j] * vals[j];
        }
        sq = warp_reduce_sum(sq);
        if (lane_id == 0) {
            s_warps[warp_id] = sq;
        }
        __syncthreads();

        if (warp_id == 0) {
            float v = s_warps[lane_id];
            v = warp_reduce_sum(v);
            if (lane_id == 0) {
                s_rstd = rsqrtf(v * (1.0f / static_cast<float>(H)) + a.eps);
            }
        }
        __syncthreads();
        const float rstd = s_rstd;

        const float* scale_ptr = (k < K)
            ? (a.expert_norm_scale + slot_id * a.stride_w + col)
            : (a.shared_scale + col);
        const float4 s0 = reinterpret_cast<const float4*>(scale_ptr)[0];
        const float4 s1 = reinterpret_cast<const float4*>(scale_ptr)[1];
        const float sc[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            vals[j] = vals[j] * rstd * sc[j];
        }
        // Exact stock BF16 per-route rounding boundary -> L2-resident scratch
        normed_row[tid] = pack_bf16x8(vals);
    } else {
        normed_row[tid] = make_uint4(0u, 0u, 0u, 0u);
    }

    // Make this CTA's L2 scratch write visible to the 9th CTA for token i
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        uint32_t* tok_done = a.state + 4 + i;
        const uint32_t prev = atomicAdd(tok_done, 1u);
        s_is_last = (prev == static_cast<uint32_t>(ROUTES - 1)) ? 1 : 0;
        if (s_is_last) {
            *tok_done = 0u;
        }
    }
    __syncthreads();

    if (s_is_last) {
        // 9th CTA for token i: sum 8 routed + shared L2 rows -> multimem.st [t_g, H]
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const __nv_bfloat16* tok_base =
            a.local_normed + static_cast<int64_t>(i) * ROUTES * H;

        #pragma unroll
        for (int rk = 0; rk < K; ++rk) {
            const float w = load_topk_weight(
                a.topk_weights,
                static_cast<int64_t>(t_g) * a.stride_tw + rk,
                a.tw_is_bf16
            );
            const uint4 r_pack = reinterpret_cast<const uint4*>(tok_base + rk * H)[tid];
            float rv[8];
            unpack_bf16x8(r_pack, rv);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] += rv[j] * w;
            }
        }

        const uint4 s_pack = reinterpret_cast<const uint4*>(tok_base + K * H)[tid];
        float sv[8];
        unpack_bf16x8(s_pack, sv);

        // Exact stock rounding boundary: BF16(weighted routed) + BF16(shared) -> BF16
        float out_f[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float routed_bf16 = __bfloat162float(__float2bfloat16(acc[j]));
            out_f[j] = routed_bf16 + sv[j];
        }
        const uint4 out_pack = pack_bf16x8(out_f);

        void* dst_mcast = mcast_slot + a.branch_off +
            (static_cast<int64_t>(t_g) * H + col) * 2;
        multimem_st_v4_u32(dst_mcast, out_pack);

        // Order this token's multimem.st globally BEFORE signaling rank completion
        __syncthreads();
        if (tid == 0) {
            asm volatile("fence.proxy.alias;" ::: "memory");
            __threadfence_system();
            const uint32_t done = atomicAdd(&a.state[2], 1u) + 1u;
            if (done == static_cast<uint32_t>(my_count)) {
                a.state[2] = 0u;
                uint32_t* p2_mcast = reinterpret_cast<uint32_t*>(mcast_slot + a.p2_off);
                multimem_st_release_sys_u32(p2_mcast + a.rank, gen);
            }
        }
    }

    if constexpr (!FUSE_K23) {
        return;
    }

    // Fused Phase-3: every CTA has finished its Phase-1/2 contribution above,
    // and total_ctas <= 81 << 132 SMs so all CTAs are co-resident (deadlock-free).
    const int cta_id = i * ROUTES + k;
    const int total_ctas = my_count * ROUTES;
    if (cta_id >= a.num_tokens) {
        return;
    }

    const uint32_t* p2_local = reinterpret_cast<const uint32_t*>(local_slot + a.p2_off);
    wait_all_ranks_flag(p2_local, gen);

    for (int t = cta_id; t < a.num_tokens; t += total_ctas) {
        run_residual_norm_token(
            a, local_slot, t, warp_id, lane_id, col, s_warps, &s_rstd
        );
        __syncthreads();
    }

    if (tid == 0) {
        __threadfence();
        const uint32_t expected = static_cast<uint32_t>(
            (total_ctas < a.num_tokens) ? total_ctas : a.num_tokens
        );
        const uint32_t done = atomicAdd(&a.state[3], 1u) + 1u;
        if (done == expected) {
            a.state[3] = 0u;
            uint32_t next_gen = gen + 1u;
            if (next_gen == 0u) {
                next_gen = 1u;
            }
            a.state[0] = next_gen;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 3 (standalone fallback for T > 72 or ERGO_TP8_MCAST_FUSE_K23=0):
// Wait Phase-2 + post_ffn_norm + gated FP32 residual + next_norm
// Grid: (T,), Block: 1024 (8 elems/thread -> H=8192)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(1024)
void tp8_wait_residual_norm_kernel(McastFinalizeArgs a) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int col = tid * 8;

    const uint32_t gen = a.state[0];
    const int slot = static_cast<int>(gen & 1u);
    const int64_t slot_off = static_cast<int64_t>(slot) * a.slot_bytes;
    const uint8_t* local_slot =
        reinterpret_cast<const uint8_t*>(a.local_base + slot_off);

    const uint32_t* p2_local = reinterpret_cast<const uint32_t*>(local_slot + a.p2_off);
    wait_all_ranks_flag(p2_local, gen);

    __shared__ float s_warps[32];
    __shared__ float s_rstd;

    run_residual_norm_token(a, local_slot, t, warp_id, lane_id, col, s_warps, &s_rstd);

    // Last CTA advances GPU-resident generation counter (skipping 0 on wrap)
    if (tid == 0) {
        __threadfence();
        const uint32_t done = atomicAdd(&a.state[3], 1u) + 1u;
        if (done == static_cast<uint32_t>(a.num_tokens)) {
            a.state[3] = 0u;
            uint32_t next_gen = gen + 1u;
            if (next_gen == 0u) {
                next_gen = 1u;
            }
            a.state[0] = next_gen;
        }
    }
}

// ---------------------------------------------------------------------------
// Fused 1-Launch SM90 CUDA Tail for SymmMem Path (with optional SM90 PDL)
// Replaces both Triton _tp8_norm_routes_inplace_kernel and
// _tp8_combine_residual_norm_kernel with 1 single (T, 9) 1024-thread launch
// (zero co-residency constraint, zero register spills, safe for T <= 512).
// ---------------------------------------------------------------------------
struct SymTailArgs {
    __nv_bfloat16* buf;
    uint32_t* tok_done;
    const float* expert_norm_scale;
    const float* shared_scale;
    const void* topk_weights;
    const void* topk_ids;
    const float* residual;
    const float* post_weight;
    const float* branch_coef;
    const float* residual_coef;
    const float* next_weight;
    float* residual_out;
    __nv_bfloat16* next_input;
    int64_t stride_ids;
    int64_t stride_tw;
    int64_t stride_w;
    int num_tokens;
    int num_experts;
    int ids_is_i64;
    int tw_is_bf16;
    int layout_split;
    float eps;
};

__global__ __launch_bounds__(1024, 1) void tp8_sym_fused_tail_kernel(
    const SymTailArgs a,
    int use_pdl
) {
    const int t = static_cast<int>(blockIdx.x);
    const int k = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane_id = tid & 31;
    const int warp_id = tid >> 5;
    // 1024 threads * 8 elems = H (8192); 1 uint4/thread -> zero spills
    const int col = tid * 8;

    __shared__ float s_warps[32];
    __shared__ float s_rstd;
    __shared__ int s_is_last;

    const int64_t row_idx = a.layout_split
        ? ((k < K) ? (static_cast<int64_t>(t) * K + k)
                   : (static_cast<int64_t>(a.num_tokens) * K + t))
        : (static_cast<int64_t>(t) * ROUTES + k);
    __nv_bfloat16* row_ptr = a.buf + row_idx * H;
    bool valid = true;
    const float* scale_base = nullptr;
    if (k < K) {
        const int64_t slot_id = load_index(
            a.topk_ids, static_cast<int64_t>(t) * a.stride_ids + k, a.ids_is_i64
        );
        if (slot_id >= 0 && slot_id < a.num_experts) {
            scale_base = a.expert_norm_scale + slot_id * a.stride_w;
        } else {
            valid = false;
        }
    } else {
        scale_base = a.shared_scale;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (use_pdl) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#endif

    if (valid) {
        uint4* row_u4 = reinterpret_cast<uint4*>(row_ptr);
        float v[8];
        unpack_bf16x8(ld_global_cg_v4_u32(row_u4 + tid), v);

        float sq = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sq += v[j] * v[j];
        }
        sq = warp_reduce_sum(sq);
        if (lane_id == 0) {
            s_warps[warp_id] = sq;
        }
        __syncthreads();
        if (warp_id == 0) {
            float sv = warp_reduce_sum(s_warps[lane_id]);
            if (lane_id == 0) {
                s_rstd = rsqrtf(sv * (1.0f / static_cast<float>(H)) + a.eps);
            }
        }
        __syncthreads();
        const float rstd = s_rstd;

        const float4 s0 = reinterpret_cast<const float4*>(scale_base + col)[0];
        const float4 s1 = reinterpret_cast<const float4*>(scale_base + col)[1];
        const float sc[8] = {s0.x, s0.y, s0.z, s0.w, s1.x, s1.y, s1.z, s1.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = v[j] * rstd * sc[j];
        }
        st_global_cg_v4_u32(row_u4 + tid, pack_bf16x8(v));
    } else {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        uint4* row_u4 = reinterpret_cast<uint4*>(row_ptr);
        st_global_cg_v4_u32(row_u4 + tid, z);
    }

    __syncthreads();
    if (tid == 0) {
        uint32_t* tok_done = a.tok_done + t;
        const uint32_t done = atomic_add_acq_rel_gpu_u32(tok_done, 1u) + 1u;
        if (done == static_cast<uint32_t>(ROUTES)) {
            atomicExch(tok_done, 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) {
        return;
    }

    // 9th CTA for token t (32 warps = 1024 threads, 1 uint4/thread -> zero spills)
    const __nv_bfloat16* tok_routed_base = a.layout_split
        ? (a.buf + static_cast<int64_t>(t) * K * H)
        : (a.buf + static_cast<int64_t>(t) * ROUTES * H);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    #pragma unroll
    for (int r = 0; r < K; ++r) {
        const float w = load_topk_weight(
            a.topk_weights, static_cast<int64_t>(t) * a.stride_tw + r, a.tw_is_bf16
        );
        const uint4* r_ptr = reinterpret_cast<const uint4*>(tok_routed_base + r * H);
        float rv[8];
        unpack_bf16x8(ld_global_cg_v4_u32(r_ptr + tid), rv);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc[j] = __fmaf_rn(rv[j], w, acc[j]);
        }
    }

    float sh[8];
    {
        const __nv_bfloat16* sh_base = a.layout_split
            ? (a.buf + (static_cast<int64_t>(a.num_tokens) * K + t) * H)
            : (tok_routed_base + K * H);
        const uint4* sh_ptr = reinterpret_cast<const uint4*>(sh_base);
        unpack_bf16x8(ld_global_cg_v4_u32(sh_ptr + tid), sh);
    }

    float b[8];
    float sq_b = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float r_bf = __bfloat162float(__float2bfloat16(acc[j]));
        b[j] = __bfloat162float(__float2bfloat16(r_bf + sh[j]));
        sq_b += b[j] * b[j];
    }

    sq_b = warp_reduce_sum(sq_b);
    if (lane_id == 0) {
        s_warps[warp_id] = sq_b;
    }
    __syncthreads();
    if (warp_id == 0) {
        float sv = warp_reduce_sum(s_warps[lane_id]);
        if (lane_id == 0) {
            s_rstd = rsqrtf(sv * (1.0f / static_cast<float>(H)) + a.eps);
        }
    }
    __syncthreads();
    const float rstd_b = s_rstd;

    float res[8];
    float sq_r = 0.0f;
    {
        const float4 pw_a = reinterpret_cast<const float4*>(a.post_weight + col)[0];
        const float4 pw_b = reinterpret_cast<const float4*>(a.post_weight + col)[1];
        const float4 bc_a = reinterpret_cast<const float4*>(a.branch_coef + col)[0];
        const float4 bc_b = reinterpret_cast<const float4*>(a.branch_coef + col)[1];
        const float4 rc_a = reinterpret_cast<const float4*>(a.residual_coef + col)[0];
        const float4 rc_b = reinterpret_cast<const float4*>(a.residual_coef + col)[1];
        const float* res_in = a.residual + static_cast<int64_t>(t) * H + col;
        const float4 r_a = reinterpret_cast<const float4*>(res_in)[0];
        const float4 r_b = reinterpret_cast<const float4*>(res_in)[1];
        const float pw[8] = {
            pw_a.x, pw_a.y, pw_a.z, pw_a.w, pw_b.x, pw_b.y, pw_b.z, pw_b.w,
        };
        const float bc[8] = {
            bc_a.x, bc_a.y, bc_a.z, bc_a.w, bc_b.x, bc_b.y, bc_b.z, bc_b.w,
        };
        const float rc[8] = {
            rc_a.x, rc_a.y, rc_a.z, rc_a.w, rc_b.x, rc_b.y, rc_b.z, rc_b.w,
        };
        const float rr[8] = {r_a.x, r_a.y, r_a.z, r_a.w, r_b.x, r_b.y, r_b.z, r_b.w};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            res[j] = rr[j] * rc[j] + (b[j] * rstd_b * pw[j]) * bc[j];
            sq_r += res[j] * res[j];
        }
        float* res_out = a.residual_out + static_cast<int64_t>(t) * H + col;
        reinterpret_cast<float4*>(res_out)[0] =
            make_float4(res[0], res[1], res[2], res[3]);
        reinterpret_cast<float4*>(res_out)[1] =
            make_float4(res[4], res[5], res[6], res[7]);
    }

    sq_r = warp_reduce_sum(sq_r);
    if (lane_id == 0) {
        s_warps[warp_id] = sq_r;
    }
    __syncthreads();
    if (warp_id == 0) {
        float sv = warp_reduce_sum(s_warps[lane_id]);
        if (lane_id == 0) {
            s_rstd = rsqrtf(sv * (1.0f / static_cast<float>(H)) + a.eps);
        }
    }
    __syncthreads();
    const float rstd_r = s_rstd;

    {
        const float4 nw_a = reinterpret_cast<const float4*>(a.next_weight + col)[0];
        const float4 nw_b = reinterpret_cast<const float4*>(a.next_weight + col)[1];
        const float nw[8] = {
            nw_a.x, nw_a.y, nw_a.z, nw_a.w, nw_b.x, nw_b.y, nw_b.z, nw_b.w,
        };
        float nxt[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            nxt[j] = res[j] * rstd_r * nw[j];
        }
        auto* next_dst = reinterpret_cast<uint4*>(
            a.next_input + static_cast<int64_t>(t) * H + col
        );
        *next_dst = pack_bf16x8(nxt);
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (use_pdl) {
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    }
#endif
}

}  // namespace ergo_mcast

extern "C" int ergo_tp8_mcast_zero(void* ptr, size_t nbytes, void* stream_ptr) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    return static_cast<int>(cudaMemsetAsync(ptr, 0, nbytes, stream));
}

extern "C" int ergo_tp8_mcast_finalize_launch(
    const ergo_mcast::McastFinalizeArgs* args_host,
    int mode,
    void* stream_ptr
) {
    using namespace ergo_mcast;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const McastFinalizeArgs a = *args_host;
    if (a.num_tokens < TP) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    // 1. Pack [T, 9, H] into local unicast slot + Phase-1 signal
    dim3 g1(static_cast<unsigned>(a.num_tokens), ROUTES, 1);
    tp8_pack_signal_kernel<<<g1, 256, 0, stream>>>(a);

    // 2. Parallel (my_count, 9) 1024-thread CTAs: 1x NVSwitch ld_reduce, 9x smaller AG
    const int my_count = (a.num_tokens - 1 - a.rank) / TP + 1;
    dim3 g2(static_cast<unsigned>(my_count), ROUTES, 1);
    if (mode == 2 && a.num_tokens <= 72) {
        // Fused Kernel 2+3 (-63 launches/step, <= 81 CTAs << 132 SMs)
        tp8_mcast_rs_finalize_ag_kernel<true><<<g2, 1024, 0, stream>>>(a);
        return static_cast<int>(cudaGetLastError());
    }

    tp8_mcast_rs_finalize_ag_kernel<false><<<g2, 1024, 0, stream>>>(a);

    // 3. Wait Phase-2 + post_ffn_norm + FP32 residual + next_norm + gen++
    tp8_wait_residual_norm_kernel<<<a.num_tokens, 1024, 0, stream>>>(a);

    return static_cast<int>(cudaGetLastError());
}

extern "C" int ergo_tp8_sym_fused_tail_launch(
    const ergo_mcast::SymTailArgs* args_host,
    int use_pdl,
    void* stream_ptr
) {
    using namespace ergo_mcast;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const SymTailArgs a = *args_host;
    if (a.num_tokens < 1) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const dim3 g(static_cast<unsigned>(a.num_tokens), ROUTES, 1);
    const dim3 b(1024, 1, 1);
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 12)
    if (use_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = g;
        cfg.blockDim = b;
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        return static_cast<int>(
            cudaLaunchKernelEx(&cfg, tp8_sym_fused_tail_kernel, a, 1)
        );
    }
#endif
    tp8_sym_fused_tail_kernel<<<g, b, 0, stream>>>(a, 0);
    return static_cast<int>(cudaGetLastError());
}
"""


class _McastFinalizeArgs(ct.Structure):
    _fields_ = [
        ("routed", ct.c_uint64),
        ("permuted_idx", ct.c_uint64),
        ("shared", ct.c_uint64),
        ("expert_norm_scale", ct.c_uint64),
        ("shared_scale", ct.c_uint64),
        ("topk_weights", ct.c_uint64),
        ("topk_ids", ct.c_uint64),
        ("residual", ct.c_uint64),
        ("post_weight", ct.c_uint64),
        ("branch_coef", ct.c_uint64),
        ("residual_coef", ct.c_uint64),
        ("next_weight", ct.c_uint64),
        ("residual_out", ct.c_uint64),
        ("next_input", ct.c_uint64),
        ("local_normed", ct.c_uint64),
        ("local_base", ct.c_uint64),
        ("mcast_base", ct.c_uint64),
        ("state", ct.c_uint64),
        ("slot_bytes", ct.c_int64),
        ("branch_off", ct.c_int64),
        ("p1_off", ct.c_int64),
        ("p2_off", ct.c_int64),
        ("stride_ids", ct.c_int64),
        ("stride_tw", ct.c_int64),
        ("stride_w", ct.c_int64),
        ("num_tokens", ct.c_int),
        ("num_experts", ct.c_int),
        ("rank", ct.c_int),
        ("perm_is_i64", ct.c_int),
        ("ids_is_i64", ct.c_int),
        ("tw_is_bf16", ct.c_int),
        ("eps", ct.c_float),
    ]


class _SymTailArgs(ct.Structure):
    _fields_ = [
        ("buf", ct.c_void_p),
        ("tok_done", ct.c_void_p),
        ("expert_norm_scale", ct.c_void_p),
        ("shared_scale", ct.c_void_p),
        ("topk_weights", ct.c_void_p),
        ("topk_ids", ct.c_void_p),
        ("residual", ct.c_void_p),
        ("post_weight", ct.c_void_p),
        ("branch_coef", ct.c_void_p),
        ("residual_coef", ct.c_void_p),
        ("next_weight", ct.c_void_p),
        ("residual_out", ct.c_void_p),
        ("next_input", ct.c_void_p),
        ("stride_ids", ct.c_int64),
        ("stride_tw", ct.c_int64),
        ("stride_w", ct.c_int64),
        ("num_tokens", ct.c_int),
        ("num_experts", ct.c_int),
        ("ids_is_i64", ct.c_int),
        ("tw_is_bf16", ct.c_int),
        ("layout_split", ct.c_int),
        ("eps", ct.c_float),
    ]


_LIB = None
_LAUNCH_FN = None
_ZERO_FN = None
_SYM_TAIL_FN = None
_SYM_TAIL_COUNTERS: dict[int, torch.Tensor] = {}
_SYM_TAIL_LOGGED = False
_FIRST_CALL_LOGGED = False


def _build():
    global _LIB, _LAUNCH_FN, _ZERO_FN, _SYM_TAIL_FN
    if _LAUNCH_FN is not None:
        return _LAUNCH_FN, _ZERO_FN

    from torch.utils.cpp_extension import load_inline

    build_dir = pathlib.Path(
        os.environ.get(
            "ERGO_TP8_MCAST_BUILD_DIR",
            os.path.join(vllm.envs.VLLM_CACHE_ROOT, "ergo_sm90", "tp8_mcast_finalize"),
        )
    )
    build_dir.mkdir(parents=True, exist_ok=True)

    load_inline(
        name="ergo_tp8_mcast_finalize",
        cpp_sources="",
        cuda_sources=_CUDA_SRC,
        extra_cuda_cflags=[
            "-O3",
            "-std=c++17",
            "--use_fast_math",
            "-gencode=arch=compute_90a,code=sm_90a",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        ],
        build_directory=str(build_dir),
        with_cuda=True,
        is_python_module=False,
        no_implicit_headers=True,
        verbose=False,
    )
    so_path = build_dir / "ergo_tp8_mcast_finalize.so"
    lib = ct.CDLL(str(so_path))

    launch_fn = lib.ergo_tp8_mcast_finalize_launch
    launch_fn.argtypes = [ct.POINTER(_McastFinalizeArgs), ct.c_int, ct.c_void_p]
    launch_fn.restype = ct.c_int

    zero_fn = lib.ergo_tp8_mcast_zero
    zero_fn.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p]
    zero_fn.restype = ct.c_int

    sym_tail_fn = lib.ergo_tp8_sym_fused_tail_launch
    sym_tail_fn.argtypes = [ct.POINTER(_SymTailArgs), ct.c_int, ct.c_void_p]
    sym_tail_fn.restype = ct.c_int

    _LIB = lib
    _LAUNCH_FN = launch_fn
    _ZERO_FN = zero_fn
    _SYM_TAIL_FN = sym_tail_fn
    return _LAUNCH_FN, _ZERO_FN


def _fuse_k23() -> bool:
    return os.environ.get("ERGO_TP8_MCAST_FUSE_K23", "1") == "1"


def _min_tokens() -> int:
    return max(_TP_SIZE, int(os.environ.get("ERGO_TP8_MCAST_MIN_T", "8")))


def _max_tokens() -> int:
    return max(16, min(512, int(os.environ.get("ERGO_TP8_MCAST_MAX_T", "128"))))


def tp8_mcast_finalize_enabled() -> bool:
    return os.environ.get("ERGO_TP8_MCAST_FINALIZE", "0") == "1"


def tp8_sym_fused_tail_enabled() -> bool:
    return os.environ.get("ERGO_TP8_SYM_FUSED_TAIL", "0") == "1"


class _Tp8McastWorkspace:
    def __init__(
        self, group: dist.ProcessGroup, max_tokens: int, launch_fn, zero_fn
    ) -> None:
        from flashinfer.comm.mnnvl import McastGPUBuffer, TorchDistBackend

        self.world_size = group.size()
        self.rank = dist.get_rank(group)
        self.fuse_k23 = _fuse_k23()
        self.min_tokens = _min_tokens()
        self.max_tokens = max_tokens
        self.launch_fn = launch_fn

        routes_bytes = max_tokens * _ROUTES * _HIDDEN * 2
        branch_bytes = max_tokens * _HIDDEN * 2
        self.branch_off = routes_bytes
        self.p1_off = routes_bytes + branch_bytes
        self.p2_off = self.p1_off + 256
        self.slot_bytes = ((self.p2_off + 256 + 4095) // 4096) * 4096
        total_bytes = _NUM_SLOTS * self.slot_bytes

        dev_idx = torch.accelerator.current_device_index()
        self.device = torch.device("cuda", dev_idx)
        self.buffer = McastGPUBuffer(
            total_bytes,
            self.world_size,
            self.rank,
            self.device,
            TorchDistBackend(group=group),
        )
        self.multicast_ptr = int(self.buffer.get_multicast_ptr())
        self.local_ptr = int(self.buffer.get_unicast_ptr(self.rank))
        if not self.multicast_ptr or not self.local_ptr:
            raise RuntimeError("McastGPUBuffer returned null multicast/local pointer")

        stream = torch.cuda.current_stream(self.device).cuda_stream
        status = zero_fn(ct.c_void_p(self.local_ptr), total_bytes, ct.c_void_p(stream))
        if status != 0:
            raise RuntimeError(f"ergo_tp8_mcast_zero failed with CUDA error {status}")

        max_my_count = (max_tokens + _TP_SIZE - 1) // _TP_SIZE
        # Regular GPU L2-resident scratch: [max_my_count, 9, H] bf16
        self.local_normed = torch.empty(
            (max_my_count, _ROUTES, _HIDDEN),
            dtype=torch.bfloat16,
            device=self.device,
        )

        # [0]=gen (starts at 1 so zeroed flags never match), [1..3]=CTA arrive counters,
        # [4..4+max_my_count-1]=per-token route completion counters (reset by 9th CTA).
        state_init = [1, 0, 0, 0] + [0] * max_my_count
        self.state = torch.tensor(state_init, dtype=torch.uint32, device=self.device)
        torch.accelerator.synchronize(self.device)
        dist.barrier(group=group)


_WORKSPACE: _Tp8McastWorkspace | None = None
_INIT_ATTEMPTED: bool = False


def _warm_sym_tail_counter(dev_idx: int) -> None:
    if dev_idx not in _SYM_TAIL_COUNTERS:
        _SYM_TAIL_COUNTERS[dev_idx] = torch.zeros(
            512, dtype=torch.uint32, device=torch.device("cuda", dev_idx)
        )


def prepare_sm90_tp8_mcast_finalize(model=None) -> bool:
    """Collectively initialize the 2-slot NVLS McastGPUBuffer & SM90a kernel
    and/or warm the SymmMem fused tail JIT and counters.
    Must be called on all TP ranks before CUDA graph capture."""
    global _WORKSPACE, _INIT_ATTEMPTED
    sym_tail_on = os.environ.get("ERGO_TP8_SYM_FUSED_TAIL", "0") == "1"
    if not tp8_mcast_finalize_enabled():
        if sym_tail_on:
            try:
                from vllm.distributed import get_tp_group

                tp_group = get_tp_group()
                cpu_group = tp_group.cpu_group
                rank = dist.get_rank(cpu_group)
                if rank == 0:
                    _build()
                dist.barrier(cpu_group)
                if rank != 0:
                    _build()
                dev_idx = torch.accelerator.current_device_index()
                _warm_sym_tail_counter(dev_idx)
            except Exception as exc:
                _log.warning("ERGO_TP8_SYM_FUSED_TAIL warm failed: %r", exc)
        return False
    if _INIT_ATTEMPTED:
        if sym_tail_on:
            _warm_sym_tail_counter(torch.accelerator.current_device_index())
        return _WORKSPACE is not None
    _INIT_ATTEMPTED = True
    try:
        from flashinfer.comm.mnnvl import (
            TorchDistBackend,
            all_ranks_agree,
            is_multicast_supported,
        )

        from vllm.distributed import get_tp_group

        tp_group = get_tp_group()
        if tp_group.world_size != _TP_SIZE:
            return False
        cpu_group = tp_group.cpu_group
        dev_idx = torch.accelerator.current_device_index()
        cap = torch.cuda.get_device_capability(dev_idx)
        supported = (cap == (9, 0)) and bool(is_multicast_supported(dev_idx))
        backend = TorchDistBackend(group=cpu_group)
        if not all_ranks_agree(backend, supported):
            _log.warning("ERGO_TP8_MCAST_FINALIZE disabled: SM90 multicast unsupported")
            return False

        rank = dist.get_rank(cpu_group)
        launch_fn = zero_fn = None
        r0_ok = True
        if rank == 0:
            try:
                launch_fn, zero_fn = _build()
            except Exception as exc:
                _log.warning("ERGO_TP8_MCAST_FINALIZE JIT failed on rank 0: %s", exc)
                r0_ok = False
        if not all_ranks_agree(backend, r0_ok):
            return False
        rank_ok = True
        if rank != 0:
            try:
                launch_fn, zero_fn = _build()
            except Exception as exc:
                _log.warning(
                    "ERGO_TP8_MCAST_FINALIZE load failed on rank %d: %s", rank, exc
                )
                rank_ok = False
        if not all_ranks_agree(backend, rank_ok):
            return False

        if sym_tail_on:
            _warm_sym_tail_counter(dev_idx)

        max_t = _max_tokens()
        _WORKSPACE = _Tp8McastWorkspace(cpu_group, max_t, launch_fn, zero_fn)
        if _WORKSPACE.rank == 0:
            _log.info(
                "ERGO_TP8_MCAST_FINALIZE ready (RS+AG, fuse_k23=%s, min_t=%d, "
                "max_t=%d, slot_bytes=%d, 2-slot ring)",
                _WORKSPACE.fuse_k23,
                _WORKSPACE.min_tokens,
                max_t,
                _WORKSPACE.slot_bytes,
            )
        return True
    except Exception as exc:
        _log.warning(
            "ERGO_TP8_MCAST_FINALIZE init failed (falling back to SymmMem): %s", exc
        )
        _WORKSPACE = None
        return False


def try_tp8_mcast_finalize_residual_norm(
    routed: torch.Tensor,
    permuted_idx: torch.Tensor | None,
    shared: torch.Tensor,
    expert_norm_scale: torch.Tensor,
    shared_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Run SM90a NVLS McastGPUBuffer fused RS + 9-route finalize + AG + residual_norm.
    Returns `(residual_out, next_input)` or `None` to fall back to SymmMem."""
    global _FIRST_CALL_LOGGED
    ws = _WORKSPACE
    if ws is None:
        return None

    num_tokens, top_k = topk_ids.shape
    hidden_size = shared.shape[-1]
    if (
        num_tokens < ws.min_tokens
        or num_tokens < _TP_SIZE
        or num_tokens > ws.max_tokens
        or top_k != _TOP_K
        or hidden_size != _HIDDEN
    ):
        return None

    if (
        routed.dtype != torch.bfloat16
        or shared.dtype != torch.bfloat16
        or residual.dtype != torch.float32
        or expert_norm_scale.dtype != torch.float32
        or shared_scale.dtype != torch.float32
        or post_weight.dtype != torch.float32
        or branch_coef.dtype != torch.float32
        or residual_coef.dtype != torch.float32
        or next_weight.dtype != torch.float32
        or topk_ids.dtype not in (torch.int32, torch.int64)
        or topk_weights.dtype not in (torch.float32, torch.bfloat16)
    ):
        return None

    if routed.ndim == 3:
        if (
            routed.shape[:2] != (num_tokens, _TOP_K)
            or routed.shape[2] != _HIDDEN
            or not routed.is_contiguous()
        ):
            return None
    elif routed.ndim == 2:
        if routed.stride(-1) != 1 or routed.stride(0) != _HIDDEN:
            return None
    else:
        return None

    if (
        not shared.is_contiguous()
        or not residual.is_contiguous()
        or not shared_scale.is_contiguous()
        or not post_weight.is_contiguous()
        or not branch_coef.is_contiguous()
        or not residual_coef.is_contiguous()
        or not next_weight.is_contiguous()
        or expert_norm_scale.stride(1) != 1
        or expert_norm_scale.stride(0) % 4 != 0
        or topk_ids.stride(1) != 1
        or topk_weights.stride(1) != 1
    ):
        return None

    for _t in (
        routed,
        shared,
        expert_norm_scale,
        shared_scale,
        residual,
        post_weight,
        branch_coef,
        residual_coef,
        next_weight,
    ):
        if _t.data_ptr() % 16 != 0:
            return None

    perm_ptr = 0
    perm_is_i64 = 0
    if permuted_idx is not None:
        if (
            permuted_idx.dtype not in (torch.int32, torch.int64)
            or not permuted_idx.is_contiguous()
        ):
            return None
        perm_ptr = permuted_idx.data_ptr()
        perm_is_i64 = 1 if permuted_idx.dtype == torch.int64 else 0

    residual_out = torch.empty_like(residual)
    next_input = torch.empty_like(shared)

    args = _McastFinalizeArgs(
        routed=routed.data_ptr(),
        permuted_idx=perm_ptr,
        shared=shared.data_ptr(),
        expert_norm_scale=expert_norm_scale.data_ptr(),
        shared_scale=shared_scale.data_ptr(),
        topk_weights=topk_weights.data_ptr(),
        topk_ids=topk_ids.data_ptr(),
        residual=residual.data_ptr(),
        post_weight=post_weight.data_ptr(),
        branch_coef=branch_coef.data_ptr(),
        residual_coef=residual_coef.data_ptr(),
        next_weight=next_weight.data_ptr(),
        residual_out=residual_out.data_ptr(),
        next_input=next_input.data_ptr(),
        local_normed=ws.local_normed.data_ptr(),
        local_base=ws.local_ptr,
        mcast_base=ws.multicast_ptr,
        state=ws.state.data_ptr(),
        slot_bytes=ws.slot_bytes,
        branch_off=ws.branch_off,
        p1_off=ws.p1_off,
        p2_off=ws.p2_off,
        stride_ids=topk_ids.stride(0),
        stride_tw=topk_weights.stride(0),
        stride_w=expert_norm_scale.stride(0),
        num_tokens=num_tokens,
        num_experts=int(expert_norm_scale.shape[0]),
        rank=ws.rank,
        perm_is_i64=perm_is_i64,
        ids_is_i64=1 if topk_ids.dtype == torch.int64 else 0,
        tw_is_bf16=1 if topk_weights.dtype == torch.bfloat16 else 0,
        eps=float(eps),
    )

    if ws.fuse_k23 and num_tokens <= 72:
        mode = 2
        mode_name = "rs-ag-fused-k23"
    else:
        mode = 0
        mode_name = "rs-ag-3launch"

    stream = torch.cuda.current_stream(shared.device).cuda_stream
    status = ws.launch_fn(ct.byref(args), ct.c_int(mode), ct.c_void_p(stream))
    if status != 0:
        raise RuntimeError(
            f"ergo_tp8_mcast_finalize_launch failed with CUDA error {status}"
        )

    if not _FIRST_CALL_LOGGED and ws.rank == 0:
        _FIRST_CALL_LOGGED = True
        _log.info(
            "ERGO_TP8_MCAST_FINALIZE FIRST CALL LIVE "
            "(T=%d, mode=%s, routed_ndim=%d, has_idx=%s)",
            num_tokens,
            mode_name,
            routed.ndim,
            permuted_idx is not None,
        )
    return residual_out, next_input


def try_tp8_sym_fused_tail(
    buf_1d: torch.Tensor,
    expert_norm_scale: torch.Tensor,
    shared_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    branch_coef: torch.Tensor,
    residual_coef: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    num_tokens: int,
    layout_split: int = 0,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """1-launch SM90 CUDA fused (9-route RMSNorm + combine + resnorm) directly
    on SymmMem `buf_1d` (`[T, 9, H]` when `layout_split=0`, or zero-copy
    `[T*8, H]` routed + `[T, H]` shared when `layout_split=1`)."""
    global _SYM_TAIL_LOGGED
    if not tp8_sym_fused_tail_enabled():
        return None
    if num_tokens < 1 or num_tokens > 512:
        return None
    if buf_1d.dtype != torch.bfloat16 or residual.dtype != torch.float32:
        return None
    if _SYM_TAIL_FN is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            _build()
        except Exception as exc:
            _log.warning("ERGO_TP8_SYM_FUSED_TAIL JIT load failed: %r", exc)
            return None
    if _SYM_TAIL_FN is None:
        return None

    dev_idx = (
        residual.device.index
        if residual.device.index is not None
        else torch.accelerator.current_device_index()
    )
    counter = _SYM_TAIL_COUNTERS.get(dev_idx)
    if counter is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        counter = torch.zeros(512, dtype=torch.uint32, device=residual.device)
        _SYM_TAIL_COUNTERS[dev_idx] = counter

    residual_out = torch.empty_like(residual)
    next_input = torch.empty(
        (num_tokens, _HIDDEN), dtype=torch.bfloat16, device=residual.device
    )

    use_pdl = 1 if os.environ.get("ERGO_TP8_SYM_FUSED_TAIL_PDL", "0") == "1" else 0
    if not _SYM_TAIL_LOGGED and dev_idx == 0:
        _SYM_TAIL_LOGGED = True
        _log.info(
            "ERGO_TP8_SYM_FUSED_TAIL LIVE (1-launch SM90 CUDA tail, pdl=%d, T=%d)",
            use_pdl,
            num_tokens,
        )

    args = _SymTailArgs(
        buf=buf_1d.data_ptr(),
        tok_done=counter.data_ptr(),
        expert_norm_scale=expert_norm_scale.data_ptr(),
        shared_scale=shared_scale.data_ptr(),
        topk_weights=topk_weights.data_ptr(),
        topk_ids=topk_ids.data_ptr(),
        residual=residual.data_ptr(),
        post_weight=post_weight.data_ptr(),
        branch_coef=branch_coef.data_ptr(),
        residual_coef=residual_coef.data_ptr(),
        next_weight=next_weight.data_ptr(),
        residual_out=residual_out.data_ptr(),
        next_input=next_input.data_ptr(),
        stride_ids=topk_ids.stride(0),
        stride_tw=topk_weights.stride(0),
        stride_w=expert_norm_scale.stride(0),
        num_tokens=num_tokens,
        num_experts=int(expert_norm_scale.shape[0]),
        ids_is_i64=1 if topk_ids.dtype == torch.int64 else 0,
        tw_is_bf16=1 if topk_weights.dtype == torch.bfloat16 else 0,
        layout_split=int(layout_split),
        eps=float(eps),
    )
    stream_ptr = torch.cuda.current_stream(residual.device).cuda_stream
    err = _SYM_TAIL_FN(ct.byref(args), use_pdl, ct.c_void_p(stream_ptr))
    if err != 0:
        raise RuntimeError(f"ergo_tp8_sym_fused_tail_launch failed: cudaError={err}")
    return residual_out, next_input
