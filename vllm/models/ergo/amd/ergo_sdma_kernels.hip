// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
// Zero-CU 8-rank SDMA prefill sublayer boundary kernels and HSA pusher for
// TP8 Ergo (H=8192) on ROCm.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

static constexpr int H = 8192;
static constexpr int WORLD = 8;
static constexpr int THREADS = 512;  // 8 waves of 64
static constexpr int WARPS = THREADS / 64;
static constexpr int SDMA_RING_SIZE = 128;
static constexpr int SDMA_TOTAL_REGS = 12;
static constexpr int SDMA_FLAG_STRIDE = 64;
static constexpr int HSA_COND_LT = 2;
static constexpr int HSA_WAIT_ACTIVE = 1;

typedef unsigned int v4u __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 ld_remote_u4(const uint4* ptr) {
    v4u v = __builtin_nontemporal_load(reinterpret_cast<const v4u*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ void st_nt_u4(uint4* ptr, uint4 val) {
    v4u v = {val.x, val.y, val.z, val.w};
    __builtin_nontemporal_store(v, reinterpret_cast<v4u*>(ptr));
}

__device__ __forceinline__ void st_nt_u32(uint32_t* ptr, uint32_t val) {
    __builtin_nontemporal_store(val, ptr);
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        val += __shfl_down(val, offset, 64);
    }
    int lane = threadIdx.x & 63;
    int warp = threadIdx.x >> 6;
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float sum = (threadIdx.x < WARPS) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        #pragma unroll
        for (int offset = WARPS / 2; offset > 0; offset >>= 1) {
            sum += __shfl_down(sum, offset, 64);
        }
        if (lane == 0) smem[0] = sum;
    }
    __syncthreads();
    float res = smem[0];
    __syncthreads();
    return res;
}

template <bool HAS_SHARED>
__global__ __launch_bounds__(THREADS, 2)
void ergo_sdma_reduce_norm_kernel(
    int M, int me, int q,
    const __hip_bfloat16* __restrict__ branch_recv,
    const __hip_bfloat16* __restrict__ branch_local,
    const __hip_bfloat16* __restrict__ shared_recv,
    const __hip_bfloat16* __restrict__ shared_local,
    const float* __restrict__ shared_scale,
    const float* __restrict__ post_weight,
    const float* __restrict__ branch_coef,
    const float* __restrict__ residual_coef,
    const float* __restrict__ residual_in,
    const float* __restrict__ next_weight,
    float eps,
    float* __restrict__ residual_out,
    __hip_bfloat16* __restrict__ owned_next_out
) {
    __shared__ float r_smem[WARPS];
    const int tid = threadIdx.x;
    const float inv_h = 1.0f / float(H);
    const size_t shard_u4 = size_t(q) * 1024;
    const int my_rows = max(0, min(M - me * q, q));

    const uint4* b_loc_u4 = reinterpret_cast<const uint4*>(branch_local);
    const uint4* b_rcv_u4 = reinterpret_cast<const uint4*>(branch_recv);
    const uint4* s_loc_u4 = reinterpret_cast<const uint4*>(shared_local);
    const uint4* s_rcv_u4 = reinterpret_cast<const uint4*>(shared_recv);

    for (int j = blockIdx.x; j < my_rows; j += gridDim.x) {
        int row = me * q + j;
        float b_acc[16];
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int col_u4 = k * 512 + tid;
            float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            uint4 v_r[WORLD];
            #pragma unroll
            for (int r = 0; r < WORLD; ++r) {
                if (r == me) {
                    v_r[r] = b_loc_u4[size_t(row) * 1024 + col_u4];
                } else {
                    v_r[r] = ld_remote_u4(b_rcv_u4 + size_t(r) * shard_u4 + size_t(j) * 1024 + col_u4);
                }
            }
            #pragma unroll
            for (int r = 0; r < WORLD; ++r) {
                uint32_t w0 = v_r[r].x, w1 = v_r[r].y, w2 = v_r[r].z, w3 = v_r[r].w;
                a[0] += __uint_as_float(w0 << 16); a[1] += __uint_as_float(w0 & 0xFFFF0000u);
                a[2] += __uint_as_float(w1 << 16); a[3] += __uint_as_float(w1 & 0xFFFF0000u);
                a[4] += __uint_as_float(w2 << 16); a[5] += __uint_as_float(w2 & 0xFFFF0000u);
                a[6] += __uint_as_float(w3 << 16); a[7] += __uint_as_float(w3 & 0xFFFF0000u);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                b_acc[k * 8 + i] = __bfloat162float(__float2bfloat16(a[i]));
            }
        }

        if constexpr (HAS_SHARED) {
            float s_acc[16];
            float s_sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                int col_u4 = k * 512 + tid;
                float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                uint4 v_r[WORLD];
                #pragma unroll
                for (int r = 0; r < WORLD; ++r) {
                    if (r == me) {
                        v_r[r] = s_loc_u4[size_t(row) * 1024 + col_u4];
                    } else {
                        v_r[r] = ld_remote_u4(s_rcv_u4 + size_t(r) * shard_u4 + size_t(j) * 1024 + col_u4);
                    }
                }
                #pragma unroll
                for (int r = 0; r < WORLD; ++r) {
                    uint32_t w0 = v_r[r].x, w1 = v_r[r].y, w2 = v_r[r].z, w3 = v_r[r].w;
                    a[0] += __uint_as_float(w0 << 16); a[1] += __uint_as_float(w0 & 0xFFFF0000u);
                    a[2] += __uint_as_float(w1 << 16); a[3] += __uint_as_float(w1 & 0xFFFF0000u);
                    a[4] += __uint_as_float(w2 << 16); a[5] += __uint_as_float(w2 & 0xFFFF0000u);
                    a[6] += __uint_as_float(w3 << 16); a[7] += __uint_as_float(w3 & 0xFFFF0000u);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float f = __bfloat162float(__float2bfloat16(a[i]));
                    s_acc[k * 8 + i] = f;
                    s_sq += f * f;
                }
            }
            float s_rstd = rsqrtf(block_reduce_sum(s_sq, r_smem) * inv_h + eps);
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                int c0 = (k * 512 + tid) * 8;
                float4 sw0 = *reinterpret_cast<const float4*>(shared_scale + c0);
                float4 sw1 = *reinterpret_cast<const float4*>(shared_scale + c0 + 4);
                float sw[8] = {sw0.x, sw0.y, sw0.z, sw0.w, sw1.x, sw1.y, sw1.z, sw1.w};
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float sh = __bfloat162float(__float2bfloat16(s_acc[k * 8 + i] * s_rstd * sw[i]));
                    b_acc[k * 8 + i] = __bfloat162float(__float2bfloat16(b_acc[k * 8 + i] + sh));
                }
            }
        }

        float b_sq = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) b_sq += b_acc[i] * b_acc[i];
        float b_rstd = rsqrtf(block_reduce_sum(b_sq, r_smem) * inv_h + eps);

        const float* ri_row = residual_in + size_t(row) * H;
        float* ro_row = residual_out + size_t(row) * H;
        float res_v[16];
        float r_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int c0 = (k * 512 + tid) * 8;
            float4 pw0 = *reinterpret_cast<const float4*>(post_weight + c0);
            float4 pw1 = *reinterpret_cast<const float4*>(post_weight + c0 + 4);
            float4 bc0 = *reinterpret_cast<const float4*>(branch_coef + c0);
            float4 bc1 = *reinterpret_cast<const float4*>(branch_coef + c0 + 4);
            float4 rc0 = *reinterpret_cast<const float4*>(residual_coef + c0);
            float4 rc1 = *reinterpret_cast<const float4*>(residual_coef + c0 + 4);
            float4 ri0 = *reinterpret_cast<const float4*>(ri_row + c0);
            float4 ri1 = *reinterpret_cast<const float4*>(ri_row + c0 + 4);

            float r0 = bc0.x * (b_acc[k * 8 + 0] * b_rstd * pw0.x) + rc0.x * ri0.x;
            float r1 = bc0.y * (b_acc[k * 8 + 1] * b_rstd * pw0.y) + rc0.y * ri0.y;
            float r2 = bc0.z * (b_acc[k * 8 + 2] * b_rstd * pw0.z) + rc0.z * ri0.z;
            float r3 = bc0.w * (b_acc[k * 8 + 3] * b_rstd * pw0.w) + rc0.w * ri0.w;
            float r4 = bc1.x * (b_acc[k * 8 + 4] * b_rstd * pw1.x) + rc1.x * ri1.x;
            float r5 = bc1.y * (b_acc[k * 8 + 5] * b_rstd * pw1.y) + rc1.y * ri1.y;
            float r6 = bc1.z * (b_acc[k * 8 + 6] * b_rstd * pw1.z) + rc1.z * ri1.z;
            float r7 = bc1.w * (b_acc[k * 8 + 7] * b_rstd * pw1.w) + rc1.w * ri1.w;

            res_v[k * 8 + 0] = r0; res_v[k * 8 + 1] = r1;
            res_v[k * 8 + 2] = r2; res_v[k * 8 + 3] = r3;
            res_v[k * 8 + 4] = r4; res_v[k * 8 + 5] = r5;
            res_v[k * 8 + 6] = r6; res_v[k * 8 + 7] = r7;
            *reinterpret_cast<float4*>(ro_row + c0) = make_float4(r0, r1, r2, r3);
            *reinterpret_cast<float4*>(ro_row + c0 + 4) = make_float4(r4, r5, r6, r7);
            r_sq += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 + r4 * r4 + r5 * r5 + r6 * r6 + r7 * r7;
        }

        float r_rstd = rsqrtf(block_reduce_sum(r_sq, r_smem) * inv_h + eps);
        uint4* out_u4 = reinterpret_cast<uint4*>(owned_next_out) + size_t(j) * 1024;
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int col_u4 = k * 512 + tid;
            int c0 = col_u4 * 8;
            float4 nw0 = *reinterpret_cast<const float4*>(next_weight + c0);
            float4 nw1 = *reinterpret_cast<const float4*>(next_weight + c0 + 4);
            auto pack2 = [](float x, float y) -> uint32_t {
                __hip_bfloat16 a = __float2bfloat16(x);
                __hip_bfloat16 b = __float2bfloat16(y);
                uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
                uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
                return uint32_t(ua) | (uint32_t(ub) << 16);
            };
            uint4 pk = make_uint4(
                pack2(res_v[k * 8 + 0] * r_rstd * nw0.x, res_v[k * 8 + 1] * r_rstd * nw0.y),
                pack2(res_v[k * 8 + 2] * r_rstd * nw0.z, res_v[k * 8 + 3] * r_rstd * nw0.w),
                pack2(res_v[k * 8 + 4] * r_rstd * nw1.x, res_v[k * 8 + 5] * r_rstd * nw1.y),
                pack2(res_v[k * 8 + 6] * r_rstd * nw1.z, res_v[k * 8 + 7] * r_rstd * nw1.w)
            );
            st_nt_u4(out_u4 + col_u4, pk);
        }
    }
}

__global__ __launch_bounds__(256, 4)
void ergo_sdma_nt_copy_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n_u4) {
    size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    size_t stride = size_t(gridDim.x) * 256;
    for (size_t i = idx; i < n_u4; i += stride) {
        dst[i] = ld_remote_u4(src + i);
    }
}

__global__ __launch_bounds__(256, 4)
void ergo_sdma_f32_to_bf16_nt_kernel(const float* __restrict__ src, uint32_t* __restrict__ dst, size_t n_pairs) {
    size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    size_t stride = size_t(gridDim.x) * 256;
    for (size_t i = idx; i < n_pairs; i += stride) {
        float2 v = *reinterpret_cast<const float2*>(src + i * 2);
        __hip_bfloat16 a = __float2bfloat16(v.x);
        __hip_bfloat16 b = __float2bfloat16(v.y);
        uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
        uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
        st_nt_u32(dst + i, uint32_t(ua) | (uint32_t(ub) << 16));
    }
}

__global__ __launch_bounds__(64, 1)
void ergo_sdma_wait7_kernel(const uint8_t* __restrict__ flag_base, int flag_reg, int me, uint64_t seq) {
    int p = threadIdx.x;
    if (p < WORLD && p != me) {
        size_t off = size_t(flag_reg * WORLD + p) * SDMA_FLAG_STRIDE;
        const uint64_t* ptr = reinterpret_cast<const uint64_t*>(flag_base + off);
        while (__hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(2);
        }
    }
}

struct HsaAgent { uint64_t handle; };
struct HsaSignal { uint64_t handle; };

using pfn_sig_store_t = void (*)(HsaSignal, int64_t);
using pfn_sig_wait_t = int64_t (*)(HsaSignal, int, int64_t, uint64_t, int);
using pfn_async_copy_t = int (*)(
    void*, HsaAgent, const void*, HsaAgent, size_t,
    uint32_t, const HsaSignal*, HsaSignal, uint32_t, bool
);

struct SdmaCtx {
    int rank;
    uint64_t pool_ptrs[WORLD];
    uint64_t flag_ptrs[WORLD];
    HsaAgent agents[WORLD];
    uint32_t engines[WORLD];
    uint64_t offsets[SDMA_TOTAL_REGS];
    uint64_t seq_words_base;

    HsaSignal ring_trigger[SDMA_RING_SIZE];
    uint64_t ring_trigger_ptr[SDMA_RING_SIZE];
    HsaSignal ring_done[SDMA_RING_SIZE][WORLD];
    HsaSignal ring_fdone[SDMA_RING_SIZE][WORLD];
    uint8_t ring_used_mask[SDMA_RING_SIZE];

    uint64_t seq[SDMA_TOTAL_REGS];
    int parity[2];
    uint64_t pushes;

    pfn_sig_store_t sig_store;
    pfn_sig_wait_t sig_wait;
    pfn_async_copy_t async_copy;
};

static inline void sdma_wait_slot(SdmaCtx* ctx, int slot_idx) {
    uint8_t mask = ctx->ring_used_mask[slot_idx];
    if (!mask) return;
    for (int p = 0; p < WORLD; ++p) {
        if (!((mask >> p) & 1)) continue;
        while (ctx->sig_wait(ctx->ring_done[slot_idx][p], HSA_COND_LT, 1, 1ull << 40, HSA_WAIT_ACTIVE) > 0) {}
        while (ctx->sig_wait(ctx->ring_fdone[slot_idx][p], HSA_COND_LT, 1, 1ull << 40, HSA_WAIT_ACTIVE) > 0) {}
    }
    ctx->ring_used_mask[slot_idx] = 0;
}

static inline uint64_t sdma_push_rs_internal(
    SdmaCtx* ctx, int reg_b, int reg_s, int m, uint64_t b_base, uint64_t s_base, hipStream_t stream
) {
    const int me = ctx->rank;
    const int q = (m + WORLD - 1) / WORLD;
    const size_t row_bytes = size_t(H) * 2;
    const size_t shard_stride = size_t(q) * row_bytes;
    const size_t dst_off = size_t(me) * shard_stride;
    const bool has_sh = (s_base != 0);

    ctx->seq[reg_b] += 1;
    uint64_t seq = ctx->seq[reg_b];
    int slot_idx = int(ctx->pushes % SDMA_RING_SIZE);
    ctx->pushes += 1;
    sdma_wait_slot(ctx, slot_idx);

    HsaSignal trig = ctx->ring_trigger[slot_idx];
    ctx->sig_store(trig, 1);
    uint64_t word = ctx->seq_words_base + size_t(slot_idx) * 8;
    uint8_t used = 0;

    for (int p = 0; p < WORLD; ++p) {
        if (p == me) continue;
        int r0 = p * q;
        int n_p = std::max(0, std::min(m - r0, q));
        if (n_p <= 0) continue;
        used |= uint8_t(1u << p);
        size_t nb = size_t(n_p) * row_bytes;
        size_t src_off = size_t(r0) * row_bytes;
        HsaSignal done = ctx->ring_done[slot_idx][p];
        HsaSignal fdone = ctx->ring_fdone[slot_idx][p];
        ctx->sig_store(done, has_sh ? 2 : 1);
        ctx->sig_store(fdone, 1);
        uint32_t eng = ctx->engines[p];
        int rc = ctx->async_copy(
            reinterpret_cast<void*>(ctx->pool_ptrs[p] + ctx->offsets[reg_b] + dst_off),
            ctx->agents[p],
            reinterpret_cast<const void*>(b_base + src_off),
            ctx->agents[me], nb, 1, &trig, done, eng, true
        );
        if (rc != 0) throw std::runtime_error("SDMA RS branch copy failed");
        if (has_sh) {
            rc = ctx->async_copy(
                reinterpret_cast<void*>(ctx->pool_ptrs[p] + ctx->offsets[reg_s] + dst_off),
                ctx->agents[p],
                reinterpret_cast<const void*>(s_base + src_off),
                ctx->agents[me], nb, 1, &trig, done, eng, true
            );
            if (rc != 0) throw std::runtime_error("SDMA RS shared copy failed");
        }
        uint64_t f_dst = ctx->flag_ptrs[p] + size_t(reg_b * WORLD + me) * SDMA_FLAG_STRIDE;
        rc = ctx->async_copy(
            reinterpret_cast<void*>(f_dst), ctx->agents[p],
            reinterpret_cast<const void*>(word), ctx->agents[me],
            8, 1, &done, fdone, eng, true
        );
        if (rc != 0) throw std::runtime_error("SDMA RS flag copy failed");
    }
    ctx->ring_used_mask[slot_idx] = used;
    (void)hipStreamWriteValue64(stream, reinterpret_cast<void*>(word), seq, 0);
    (void)hipStreamWriteValue64(stream, reinterpret_cast<void*>(ctx->ring_trigger_ptr[slot_idx]), 0, 0);
    return seq;
}

static inline uint64_t sdma_push_ag_internal(
    SdmaCtx* ctx, int reg_ag, int m, hipStream_t stream
) {
    const int me = ctx->rank;
    const int q = (m + WORLD - 1) / WORLD;
    const size_t row_bytes = size_t(H) * 2;
    const int my_r0 = me * q;
    const int my_n = std::max(0, std::min(m - my_r0, q));
    const size_t my_off = size_t(my_r0) * row_bytes;
    const size_t my_nb = size_t(my_n) * row_bytes;
    const uint64_t my_src = ctx->pool_ptrs[me] + ctx->offsets[reg_ag] + my_off;

    ctx->seq[reg_ag] += 1;
    uint64_t seq = ctx->seq[reg_ag];
    int slot_idx = int(ctx->pushes % SDMA_RING_SIZE);
    ctx->pushes += 1;
    sdma_wait_slot(ctx, slot_idx);

    HsaSignal trig = ctx->ring_trigger[slot_idx];
    ctx->sig_store(trig, 1);
    uint64_t word = ctx->seq_words_base + size_t(slot_idx) * 8;
    uint8_t used = 0;

    if (my_n > 0) {
        for (int p = 0; p < WORLD; ++p) {
            if (p == me) continue;
            used |= uint8_t(1u << p);
            HsaSignal done = ctx->ring_done[slot_idx][p];
            HsaSignal fdone = ctx->ring_fdone[slot_idx][p];
            ctx->sig_store(done, 1);
            ctx->sig_store(fdone, 1);
            uint32_t eng = ctx->engines[p];
            int rc = ctx->async_copy(
                reinterpret_cast<void*>(ctx->pool_ptrs[p] + ctx->offsets[reg_ag] + my_off),
                ctx->agents[p],
                reinterpret_cast<const void*>(my_src),
                ctx->agents[me], my_nb, 1, &trig, done, eng, true
            );
            if (rc != 0) throw std::runtime_error("SDMA AG data copy failed");
            uint64_t f_dst = ctx->flag_ptrs[p] + size_t(reg_ag * WORLD + me) * SDMA_FLAG_STRIDE;
            rc = ctx->async_copy(
                reinterpret_cast<void*>(f_dst), ctx->agents[p],
                reinterpret_cast<const void*>(word), ctx->agents[me],
                8, 1, &done, fdone, eng, true
            );
            if (rc != 0) throw std::runtime_error("SDMA AG flag copy failed");
        }
    }
    ctx->ring_used_mask[slot_idx] = used;
    (void)hipStreamWriteValue64(stream, reinterpret_cast<void*>(word), seq, 0);
    (void)hipStreamWriteValue64(stream, reinterpret_cast<void*>(ctx->ring_trigger_ptr[slot_idx]), 0, 0);
    return seq;
}

uint64_t sdma_create_ctx(
    const std::string& hsa_lib_path,
    int rank,
    const std::vector<uint64_t>& pool_ptrs,
    const std::vector<uint64_t>& flag_ptrs,
    const std::vector<uint64_t>& agents,
    const std::vector<uint32_t>& engines,
    const std::vector<uint64_t>& offsets,
    uint64_t seq_words_base,
    const std::vector<uint64_t>& ring_triggers,
    const std::vector<uint64_t>& ring_trigger_ptrs,
    const std::vector<uint64_t>& ring_done,
    const std::vector<uint64_t>& ring_fdone
) {
    void* handle = dlopen(hsa_lib_path.c_str(), RTLD_NOLOAD | RTLD_LAZY);
    if (!handle) handle = dlopen(hsa_lib_path.c_str(), RTLD_LAZY);
    if (!handle) throw std::runtime_error("dlopen libhsa failed");

    auto* ctx = new SdmaCtx();
    std::memset(ctx, 0, sizeof(SdmaCtx));
    ctx->rank = rank;
    ctx->seq_words_base = seq_words_base;
    for (int i = 0; i < WORLD; ++i) {
        ctx->pool_ptrs[i] = pool_ptrs[i];
        ctx->flag_ptrs[i] = flag_ptrs[i];
        ctx->agents[i].handle = agents[i];
        ctx->engines[i] = engines[i];
    }
    for (int i = 0; i < SDMA_TOTAL_REGS; ++i) ctx->offsets[i] = offsets[i];
    for (int s = 0; s < SDMA_RING_SIZE; ++s) {
        ctx->ring_trigger[s].handle = ring_triggers[s];
        ctx->ring_trigger_ptr[s] = ring_trigger_ptrs[s];
        for (int p = 0; p < WORLD; ++p) {
            ctx->ring_done[s][p].handle = ring_done[s * WORLD + p];
            ctx->ring_fdone[s][p].handle = ring_fdone[s * WORLD + p];
        }
    }
    ctx->sig_store = reinterpret_cast<pfn_sig_store_t>(dlsym(handle, "hsa_signal_store_relaxed"));
    ctx->sig_wait = reinterpret_cast<pfn_sig_wait_t>(dlsym(handle, "hsa_signal_wait_scacquire"));
    ctx->async_copy = reinterpret_cast<pfn_async_copy_t>(dlsym(handle, "hsa_amd_memory_async_copy_on_engine"));
    if (!ctx->sig_store || !ctx->sig_wait || !ctx->async_copy) {
        delete ctx;
        throw std::runtime_error("dlsym HSA functions failed");
    }
    return reinterpret_cast<uint64_t>(ctx);
}

void sdma_boundary_run(
    uint64_t ctx_addr,
    int ubatch_id,
    torch::Tensor branch,
    torch::Tensor residual,
    torch::Tensor post_weight,
    torch::Tensor branch_coef,
    torch::Tensor residual_coef,
    torch::Tensor next_weight,
    double eps,
    c10::optional<torch::Tensor> shared,
    c10::optional<torch::Tensor> shared_scale,
    torch::Tensor residual_out,
    torch::Tensor next_input
) {
    auto* ctx = reinterpret_cast<SdmaCtx*>(ctx_addr);
    const int u = ubatch_id & 1;
    const int par = ctx->parity[u];
    ctx->parity[u] = par ^ 1;
    const int reg_b = (u * 2 + par) * 3 + 0;
    const int reg_s = (u * 2 + par) * 3 + 1;
    const int reg_ag = (u * 2 + par) * 3 + 2;

    const int m = branch.size(0);
    const int q = (m + WORLD - 1) / WORLD;
    const int me = ctx->rank;
    const int my_r0 = me * q;
    const int my_rows = std::max(0, std::min(m - my_r0, q));
    const bool has_sh = shared.has_value() && shared->numel() > 0;
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    uint64_t b_base = reinterpret_cast<uint64_t>(branch.data_ptr());
    uint64_t s_base = has_sh ? reinterpret_cast<uint64_t>(shared->data_ptr()) : 0;

    uint64_t seq_rs = sdma_push_rs_internal(ctx, reg_b, reg_s, m, b_base, s_base, stream);
    hipLaunchKernelGGL(
        ergo_sdma_wait7_kernel, dim3(1), dim3(64), 0, stream,
        reinterpret_cast<const uint8_t*>(ctx->flag_ptrs[me]), reg_b, me, seq_rs
    );

    const __hip_bfloat16* br = reinterpret_cast<const __hip_bfloat16*>(ctx->pool_ptrs[me] + ctx->offsets[reg_b]);
    const __hip_bfloat16* bl = reinterpret_cast<const __hip_bfloat16*>(b_base);
    const __hip_bfloat16* sr = has_sh ? reinterpret_cast<const __hip_bfloat16*>(ctx->pool_ptrs[me] + ctx->offsets[reg_s]) : nullptr;
    const __hip_bfloat16* sl = has_sh ? reinterpret_cast<const __hip_bfloat16*>(s_base) : nullptr;
    const float* ss = has_sh ? shared_scale->data_ptr<float>() : nullptr;
    __hip_bfloat16* ag_base = reinterpret_cast<__hip_bfloat16*>(ctx->pool_ptrs[me] + ctx->offsets[reg_ag]);
    __hip_bfloat16* owned_next = ag_base + size_t(my_r0) * H;

    if (my_rows > 0) {
        int gdim = std::min(my_rows, 1024);
        if (has_sh) {
            hipLaunchKernelGGL(
                ergo_sdma_reduce_norm_kernel<true>, dim3(gdim), dim3(THREADS), 0, stream,
                m, me, q, br, bl, sr, sl, ss,
                post_weight.data_ptr<float>(), branch_coef.data_ptr<float>(),
                residual_coef.data_ptr<float>(), residual.data_ptr<float>(),
                next_weight.data_ptr<float>(), float(eps),
                residual_out.data_ptr<float>(), owned_next
            );
        } else {
            hipLaunchKernelGGL(
                ergo_sdma_reduce_norm_kernel<false>, dim3(gdim), dim3(THREADS), 0, stream,
                m, me, q, br, bl, nullptr, nullptr, nullptr,
                post_weight.data_ptr<float>(), branch_coef.data_ptr<float>(),
                residual_coef.data_ptr<float>(), residual.data_ptr<float>(),
                next_weight.data_ptr<float>(), float(eps),
                residual_out.data_ptr<float>(), owned_next
            );
        }
    }

    uint64_t seq_ag = sdma_push_ag_internal(ctx, reg_ag, m, stream);
    hipLaunchKernelGGL(
        ergo_sdma_wait7_kernel, dim3(1), dim3(64), 0, stream,
        reinterpret_cast<const uint8_t*>(ctx->flag_ptrs[me]), reg_ag, me, seq_ag
    );
    size_t n_u4 = (size_t(m) * H * 2) / 16;
    int cp_gdim = std::min<size_t>((n_u4 + 255) / 256, 2048);
    hipLaunchKernelGGL(
        ergo_sdma_nt_copy_kernel, dim3(cp_gdim), dim3(256), 0, stream,
        reinterpret_cast<const uint4*>(ag_base),
        reinterpret_cast<uint4*>(next_input.data_ptr()),
        n_u4
    );
}

void sdma_gather_run(
    uint64_t ctx_addr,
    int ubatch_id,
    torch::Tensor residual,
    torch::Tensor out
) {
    auto* ctx = reinterpret_cast<SdmaCtx*>(ctx_addr);
    const int u = ubatch_id & 1;
    const int par = ctx->parity[u];
    ctx->parity[u] = par ^ 1;
    const int reg_ag = (u * 2 + par) * 3 + 2;

    const int m = residual.size(0);
    const int q = (m + WORLD - 1) / WORLD;
    const int me = ctx->rank;
    const int my_r0 = me * q;
    const int my_rows = std::max(0, std::min(m - my_r0, q));
    hipStream_t stream = at::hip::getCurrentHIPStream().stream();

    __hip_bfloat16* ag_base = reinterpret_cast<__hip_bfloat16*>(ctx->pool_ptrs[me] + ctx->offsets[reg_ag]);
    if (my_rows > 0) {
        size_t n_pairs = (size_t(my_rows) * H) / 2;
        int cv_gdim = std::min<size_t>((n_pairs + 255) / 256, 2048);
        hipLaunchKernelGGL(
            ergo_sdma_f32_to_bf16_nt_kernel, dim3(cv_gdim), dim3(256), 0, stream,
            residual.data_ptr<float>() + size_t(my_r0) * H,
            reinterpret_cast<uint32_t*>(ag_base + size_t(my_r0) * H),
            n_pairs
        );
    }
    uint64_t seq_ag = sdma_push_ag_internal(ctx, reg_ag, m, stream);
    hipLaunchKernelGGL(
        ergo_sdma_wait7_kernel, dim3(1), dim3(64), 0, stream,
        reinterpret_cast<const uint8_t*>(ctx->flag_ptrs[me]), reg_ag, me, seq_ag
    );
    size_t n_u4 = (size_t(m) * H * 2) / 16;
    int cp_gdim = std::min<size_t>((n_u4 + 255) / 256, 2048);
    hipLaunchKernelGGL(
        ergo_sdma_nt_copy_kernel, dim3(cp_gdim), dim3(256), 0, stream,
        reinterpret_cast<const uint4*>(ag_base),
        reinterpret_cast<uint4*>(out.data_ptr()),
        n_u4
    );
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sdma_create_ctx", &sdma_create_ctx, "Initialize 8-rank SDMA pusher context");
    m.def("sdma_boundary_run", &sdma_boundary_run, "Run SDMA RS + norm + AG sublayer boundary");
    m.def("sdma_gather_run", &sdma_gather_run, "Run SDMA owned FP32->BF16 residual AllGather");
}
