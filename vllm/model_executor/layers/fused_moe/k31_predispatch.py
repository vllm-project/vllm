# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pre-dispatch (M1, opt-in K31_M1=1): the dispatch head of a DeepGEMM NVFP4 MegaMoE launch as its own early kernel.

Right after the router top-k (and the route stage of the input staging, which writes the mapped ids into the symmetric
buffer), one CTA on a side stream does what the head of the MegaMoE kernel does before its token pulls:
  - assigns every (token, top-k) of this rank a slot in its expert's list from this rank and writes the source index
    into the destination rank's workspace,
  - writes this rank's per-expert counts into every destination's [source rank][local expert] table,
  - passes the before-pull NVLink barrier (the same barrier and sequence slot the kernel would use),
  - publishes the receive totals with the arrival tag the kernel's scheduler waits for,
  - bumps the epoch and leaves `kK31PreBit | epoch` for the MegaMoE kernel of this launch (header patched by
    patch_m1.py), which then starts at the token pulls.
The kernel overlaps the latent down projection and the shared expert. It changes which slot a token takes inside its
expert's list (as any order of the stock kernel's block atomics may), not what any token computes.

K31_M1C=1: `predispatch_route` also does the route stage of the input staging in the same kernel (what
prepare_megamoe's route stage does without an EPLB map: the router's ids as int64 and its fp32 weights into the
symmetric buffer, a padding token unrouted with id -1 and weight 0), so the route kernel and its launch gap leave the
path to the MegaMoE kernel. `predispatch` (staged ids) is unchanged.

With EPLB, `predispatch_route` also takes the layer's EPLB state and does what the route stage's
eplb_map_and_record does: a valid logical id picks its replica by the Knuth multiplicative hash of the token index,
maps to the physical id, and a recorded (enabled, in range, unpadded) token adds 1 to that expert's load.

Fold (opt-in, see k31_fold): `predispatch(..., fold=True)` / `predispatch_route(..., fold=True)` pre-dispatch a fold
launch of the fold header (cmake/patches/deepgemm_nvfp4_mega_moe_fold_k31.patch): the source index of a token is its
group row and the launch word carries `kK31FoldBit`. `fold_sumsq` / `fold_sumsq_tags` read the per-row sums of squares
that the fold combine publishes.

Staged fold launch (opt-in K31_PX, see k31_fold and the hybrid decode; needs the header of
cmake/patches/deepgemm_nvfp4_mega_moe_px_k31.patch): `px_route` does the route stage, this early dispatch and the
fold input staging (k31_fold.quantize_slice's arithmetic) in one launch: the first CTA routes and writes the source
indices and counts, the others stage the inputs, and the last CTA to finish releases one epoch-tagged input-ready
word into every destination instead of passing the before-pull barrier, with `kK31PxBit` in the launch word.
`px_route_part` / `px_stage_part` (K31_PX=2) split the same launch into the routing CTA (right after the router
top-k) and the staging CTAs (right after the latent down projection, on its stream); they share the arrival count.
"""

import functools
import os

import torch

_HEADER_MARK = "kK31PreWordIdx"
_FOLD_MARK = "kK31FoldBit"
# K31 M1 wide (K31_M1_WIDE=1, K2 set 1): pre-dispatch above 32 EP ranks. The NVFP4 MegaMoE header must have the
# DG_K31_M1_WIDE path and the DeepGEMM host must emit the define (cmake/patches/deepgemm_nvfp4_mega_moe_m1wide_k31.patch)
_M1_WIDE_MARK = "DG_K31_M1_WIDE"
_M1_ASSERT = 'static_assert(kNumExperts <= kK31XReadyBaseIdx and kNumRanks <= 32, "M1 spare words");'
_M1_ASSERT_WIDE = (
    "static_assert(kNumExperts <= kK31XReadyBaseIdx and kK31XReadyBaseIdx + kNumRanks <= kK31EpochWordIdx and "
    'kNumRanks <= 126, "M1 spare words (wide: one ready word per source rank below the epoch word)");'
)
M1_WIDE_MAX_RANKS = 126
FOLD_TP = 8

_CPP = (
    "void k31_predispatch(torch::Tensor topk_idx, int64_t num_tokens, std::vector<int64_t> peers, int64_t rank, int64_t fold);\n"
    "void k31_predispatch_route(torch::Tensor topk_idx, torch::Tensor topk_weights_out, torch::Tensor ids, "
    "torch::Tensor weights, c10::optional<torch::Tensor> padding, int64_t num_tokens, std::vector<int64_t> peers, "
    "int64_t rank, c10::optional<torch::Tensor> eplb_map, c10::optional<torch::Tensor> eplb_replicas, "
    "c10::optional<torch::Tensor> eplb_load, c10::optional<torch::Tensor> eplb_record, "
    "c10::optional<torch::Tensor> eplb_unpadded, int64_t num_logical, int64_t map_stride, int64_t num_physical, int64_t fold);\n"
    "void k31_fold_sumsq(torch::Tensor words, torch::Tensor out, int64_t rows, std::vector<int64_t> peers, "
    "int64_t rank);\n"
    "torch::Tensor k31_fold_epoch_word(std::vector<int64_t> peers, int64_t rank);\n"
    "torch::Tensor k31_fold_words(torch::Tensor x_scales, int64_t reserve_bytes);\n"
    "void k31_px_route(torch::Tensor topk_idx, torch::Tensor topk_weights_out, torch::Tensor ids, "
    "torch::Tensor weights, c10::optional<torch::Tensor> padding, int64_t num_tokens, std::vector<int64_t> peers, "
    "int64_t rank, c10::optional<torch::Tensor> eplb_map, c10::optional<torch::Tensor> eplb_replicas, "
    "c10::optional<torch::Tensor> eplb_load, c10::optional<torch::Tensor> eplb_record, "
    "c10::optional<torch::Tensor> eplb_unpadded, int64_t num_logical, int64_t map_stride, int64_t num_physical, "
    "torch::Tensor xk, torch::Tensor x, torch::Tensor x_sf, torch::Tensor x_scales, double static_x_scale, "
    "torch::Tensor w2_global_scale, torch::Tensor l2_alpha, c10::optional<torch::Tensor> a2_scales, "
    "torch::Tensor l1_global_scale, torch::Tensor l1_alpha_out);\n"
    "void k31_px_route_part(torch::Tensor topk_idx, torch::Tensor topk_weights_out, torch::Tensor ids, "
    "torch::Tensor weights, c10::optional<torch::Tensor> padding, int64_t num_tokens, std::vector<int64_t> peers, "
    "int64_t rank, c10::optional<torch::Tensor> eplb_map, c10::optional<torch::Tensor> eplb_replicas, "
    "c10::optional<torch::Tensor> eplb_load, c10::optional<torch::Tensor> eplb_record, "
    "c10::optional<torch::Tensor> eplb_unpadded, int64_t num_logical, int64_t map_stride, int64_t num_physical, "
    "int64_t rows, int64_t slice, torch::Tensor x_scales, double static_x_scale, torch::Tensor w2_global_scale, "
    "torch::Tensor l2_alpha, c10::optional<torch::Tensor> a2_scales, torch::Tensor l1_global_scale, "
    "torch::Tensor l1_alpha_out, int64_t fold_flags);\n"
    "void k31_px_stage_part(torch::Tensor xk, torch::Tensor x, torch::Tensor x_sf, double static_x_scale, "
    "std::vector<int64_t> peers, int64_t rank, int64_t fold_flags);\n"
)

_CUDA = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>  // not ATen/cuda/CUDAContext.h: the image has no cusparse.h
#include <c10/cuda/CUDAException.h>
#include <vector>

#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

using namespace deep_gemm;

// Same spare words as the patched MegaMoE header (patch_m1.py)
constexpr uint32_t kK31PreWordIdx = layout::MegaMoESignals::kNumMaxExperts - 1;
constexpr uint32_t kK31EpochWordIdx = layout::MegaMoESignals::kNumMaxExperts - 2;
constexpr uint32_t kK31XReadyBaseIdx = layout::MegaMoESignals::kNumMaxExperts - 128;
constexpr uint64_t kK31PreBit = 1ull << 62;
constexpr uint64_t kK31FoldBit = 1ull << 60;  // same bit as the fold header
constexpr uint64_t kK31PxBit = 1ull << 59;  // same bit as the staged-launch header
constexpr uint32_t kK31FoldTP = 8;

// Enumerators (prvalues): the layout constructors take `const uint32_t&`, which would odr-use host constexprs
enum : uint32_t {
    kNumRanks = @RANKS@, kNumExperts = @EXPERTS@, kNumTopk = @TOPK@,
    kNumMaxTokensPerRank = @MAXT@, kNumMainSMs = @SMS@, kNumThreads = 512,
    kNumExpertsPerRank = kNumExperts / kNumRanks,
    kBeforeDispatchPullBarrierTag = 1,
};
static_assert(kNumExperts <= kK31XReadyBaseIdx and kNumRanks <= 32, "M1 spare words");

// The route stage's EPLB state (map == nullptr: no EPLB). Integer element widths: 1, 4 or 8 bytes.
struct K31Eplb {
    const void* map; const void* replicas; void* load; const void* record; const void* unpadded;
    int64_t map_stride, num_logical, num_physical;
    int map_bytes, rep_bytes, load_bytes, rec_bytes, unp_bytes;
};

// Staged launch: the fold input staging (k31_fold.quantize_slice's arguments); xk == nullptr: no staging
struct K31Px {
    const __nv_bfloat16* xk; int64_t xk_stride; uint8_t* x; uint8_t* x_sf; float* x_scales; float static_x_scale;
    const float* w2_global_scale; float* l2_alpha; const float* a2; const float* l1_global_scale; float* l1_alpha;
    uint32_t rows, slice, num_local_experts;
    // 0: one launch (CTA 0 routes, CTAs 1.. stage); 1: routing CTA only; 2: staging CTAs only. Arrivals of the launch
    // (both parts for modes 1 and 2)
    uint32_t mode, total_ctas, fold_flags;
};
static_assert(sizeof(K31Px) == 112, "unexpected PX ABI");

__device__ __forceinline__ int64_t k31_ld_int(const void* p, const int64_t i, const int bytes) {
    if (bytes == 8) return static_cast<const int64_t*>(p)[i];
    if (bytes == 4) return static_cast<int64_t>(static_cast<const int32_t*>(p)[i]);
    return static_cast<int64_t>(static_cast<const uint8_t*>(p)[i]);
}

// Staged launch: the fold input staging of one CTA past the first: 4 threads per 16-element block (k31_fold.
// _fold_slice_kernel's arithmetic: divide by the static scale, E4M3 block scale = max|v| / 6 clamped to [2^-9, 448],
// E2M1 codes by its thresholds); row r's slice at bytes r * slice / 2 and scale bytes r * slice / 16
constexpr uint32_t kK31PxBlocksPerCta = kNumThreads / 4;

// Split routing and staging must agree on the arrival count.
inline bool k31_small_stage(const K31Px& px) {
    return (px.fold_flags & 8u) != 0 and kNumRanks == 48 and px.slice == 448 and px.rows == 80;
}
inline uint32_t k31_split_ctas(const K31Px& px) {
    const uint32_t blocks = k31_small_stage(px) ? 64 : kK31PxBlocksPerCta;
    return (px.rows * (px.slice / 16) + blocks - 1) / blocks;
}

template <bool small = false>
__device__ __forceinline__ void k31_px_stage(const K31Px& px, const uint32_t cta, const uint32_t thread_idx) {
    const uint32_t blocks_per_row = px.slice / 16;
    const uint32_t block_idx = cta * (small ? 64 : kK31PxBlocksPerCta) + thread_idx / 4, part = thread_idx % 4;
    const bool active = block_idx < px.rows * blocks_per_row;
    const uint32_t row = active ? block_idx / blocks_per_row : 0, block = active ? block_idx % blocks_per_row : 0;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const uint2 raw = *reinterpret_cast<const uint2*>(
            px.xk + static_cast<int64_t>(row) * px.xk_stride + block * 16 + part * 4);
        const auto h = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(h[0]), f1 = __bfloat1622float2(h[1]);
        v[0] = f0.x, v[1] = f0.y, v[2] = f1.x, v[3] = f1.y;
        // x / 1 is exact, so the division is skipped for the unit scale
        if (px.static_x_scale != 1.0f) {
            #pragma unroll
            for (uint32_t k = 0; k < 4; ++ k)
                v[k] = __fdiv_rn(v[k], px.static_x_scale);
        }
    }
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
    const float block_scale = fminf(fmaxf(__fmul_rn(amax, 1.0f / 6.0f), 0x1p-9f), 448.0f);
    const __nv_fp8_storage_t sf8 = __nv_cvt_float_to_fp8(block_scale, __NV_SATFINITE, __NV_E4M3);
    const float sf = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf8, __NV_E4M3)));
    uint32_t bits = 0;
    #pragma unroll
    for (uint32_t k = 0; k < 4; ++ k) {
        // Positive E4M3 times each binary E2M1 midpoint is exact in FP32.
        const float q = small ? v[k] : __fdiv_rn(v[k], sf);
        const float m = fabsf(q);
        uint32_t code = static_cast<uint32_t>(m > (small ? __fmul_rn(sf, 0.25f) : 0.25f)) + static_cast<uint32_t>(m >= (small ? __fmul_rn(sf, 0.75f) : 0.75f)) +
                        static_cast<uint32_t>(m > (small ? __fmul_rn(sf, 1.25f) : 1.25f)) + static_cast<uint32_t>(m >= (small ? __fmul_rn(sf, 1.75f) : 1.75f)) +
                        static_cast<uint32_t>(m > (small ? __fmul_rn(sf, 2.5f) : 2.5f)) + static_cast<uint32_t>(m >= (small ? __fmul_rn(sf, 3.5f) : 3.5f)) +
                        static_cast<uint32_t>(m > (small ? __fmul_rn(sf, 5.0f) : 5.0f));
        if (q < 0.0f and code != 0)
            code |= 8;
        bits |= code << (4 * k);
    }
    if (active) {
        *reinterpret_cast<uint16_t*>(px.x + static_cast<int64_t>(row) * (px.slice / 2) + block * 8 + part * 2) =
            static_cast<uint16_t>(bits);
        if (part == 0)
            px.x_sf[static_cast<int64_t>(row) * (px.slice / 16) + block] = sf8;
    }
}

// Staged launch: CTAs of the running launch that finished (the last one resets it; launches are stream-ordered)
__device__ uint32_t k31_px_arrivals;

// The last CTA to arrive takes this launch's epoch and releases one input-ready word into every destination: it
// covers every CTA's writes (source indices and counts from the first CTA, staged inputs from the others) through
// the acquire-release arrival count, so the MegaMoE kernel needs no before-pull barrier and no totals from here
template <bool preload = false>
__device__ __forceinline__ void k31_px_arrive(const layout::Workspace& workspace,
                                              const layout::SymBuffer<kNumRanks>& sym_buffer,
                                              const uint32_t thread_idx,
                                              const uint32_t total_ctas,
                                              const uint32_t fold_flags, uint64_t prior = 0) {
#if defined(__CUDA_ARCH__)  // SymBuffer's map exists only in the device pass
    __shared__ uint32_t last_smem;
    __shared__ uint64_t epoch_smem;
    auto* words = workspace.signals->expert_send_count;
    __syncthreads();
    if (thread_idx == 0) {
        uint32_t old;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(&k31_px_arrivals) : "memory");
        last_smem = old + 1 == total_ctas ? 1u : 0u;
        if (last_smem) {
            k31_px_arrivals = 0;
            epoch_smem = (preload ? prior : words[kK31EpochWordIdx]) + 1;
            words[kK31EpochWordIdx] = epoch_smem;
        }
    }
    __syncthreads();
    if (last_smem == 0)
        return;
    const uint64_t epoch = epoch_smem;
    if (thread_idx < kNumRanks)
        ptx::st_rel_sys(sym_buffer.map(words + kK31XReadyBaseIdx + sym_buffer.rank_idx, thread_idx), epoch);
    if (thread_idx == 0)
        words[kK31PreWordIdx] = kK31PreBit | kK31FoldBit | kK31PxBit | epoch |
            ((static_cast<uint64_t>(fold_flags) & 1ull) << 63) |
            ((static_cast<uint64_t>(fold_flags) & 2ull) << 60);
#endif
}

template <typename id_t, bool kRoute, bool kPx = false, bool small = false, bool preload = false>
__global__ void __launch_bounds__(kNumThreads, 1)
k31_mega_predispatch_kernel(int64_t* topk_idx, float* topk_weights_out, const id_t* route_ids,
                            const float* route_weights, const bool* route_padding, const uint32_t num_tokens,
                            const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
                            const __grid_constant__ K31Eplb eplb, const uint32_t fold,
                            const __grid_constant__ K31Px px) {
#if defined(__CUDA_ARCH__)  // SymBuffer's map/get_base_ptr exist only in the device pass
    const auto workspace = layout::Workspace(sym_buffer.get_base_ptr(), kNumRanks, kNumExperts,
                                             kNumMaxTokensPerRank, kNumTopk, 0);
    const uint32_t thread_idx = threadIdx.x;
#ifdef K2_LAZY_END
    // Lazy end barrier (header K2_LAZY_END_BARRIER): the previous MegaMoE launch only
    // signalled its cleanup arrival; every rank's arrival must be visible before this
    // rank's first remote write
    if (thread_idx == 0) {
        const uint32_t counter = *workspace.get_nvl_barrier_counter_ptr();
        if (counter > 0) {
            const uint32_t prev = (counter - 1) & 3;
            const int target = (prev >> 1) ? 0 : static_cast<int>(kNumRanks);
            const auto sig = workspace.get_nvl_barrier_signal_ptr(prev & 1);
            comm::wait_until([&]() { return ptx::ld_acq_sys(sig) == target; }, [&]() {
                printf("K31 pre-dispatch lazy end-barrier timeout: rank=%u\n",
                       sym_buffer.rank_idx); });
        }
    }
    __syncthreads();
#endif
    if constexpr (small) {
        static_assert(kPx);
        // Only the final arrival can update the epoch. Each load precedes
        // its own arrival and the final arrival acquires all earlier ones.
        uint64_t prior = 0;
        if (preload && thread_idx == 0) {
            auto* words = workspace.signals->expert_send_count;
            asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                         : "=l"(prior) : "l"(&words[kK31EpochWordIdx]) : "memory");
        }
        k31_px_stage<true>(px, blockIdx.x, thread_idx);
        k31_px_arrive<preload>(workspace, sym_buffer, thread_idx, px.total_ctas, px.fold_flags, prior);
        return;
    }
    if constexpr (kPx) {
        if (px.mode == 2 or (px.mode == 0 and blockIdx.x != 0)) {
            k31_px_stage(px, px.mode == 2 ? blockIdx.x : blockIdx.x - 1, thread_idx);
            k31_px_arrive(workspace, sym_buffer, thread_idx,
                          px.total_ctas, px.fold_flags);
            return;
        }
    }
    __shared__ uint32_t count[kNumExperts];
    for (uint32_t i = thread_idx; i < kNumExperts; i += kNumThreads)
        count[i] = 0;
    // The route stage issues every global load it needs in one round before the first barrier (EPLB replica counts and
    // map into shared memory when they fit, scalars, this thread's first slot, a staged launch's alpha inputs)
    constexpr uint32_t kK31MapCap = 4 * kNumExperts;
    __shared__ int32_t k31_rep[kNumExperts];
    __shared__ int32_t k31_map[kK31MapCap];
    __shared__ int64_t k31_scalars[2];
    bool k31_smem_eplb = false;
    int64_t k31_id0 = -1;
    float k31_w0 = 0.0f;
    bool k31_pad0 = false;
    float k31_alpha0 = 0.0f, k31_a20 = 1.0f, k31_g10 = 0.0f;
    if constexpr (kRoute) {
        k31_smem_eplb = eplb.map != nullptr and eplb.num_logical <= static_cast<int64_t>(kNumExperts) and
                        eplb.num_logical * eplb.map_stride <= static_cast<int64_t>(kK31MapCap);
        if (k31_smem_eplb) {
            for (int64_t i = thread_idx; i < eplb.num_logical; i += kNumThreads)
                k31_rep[i] = static_cast<int32_t>(k31_ld_int(eplb.replicas, i, eplb.rep_bytes));
            for (int64_t i = thread_idx; i < eplb.num_logical * eplb.map_stride; i += kNumThreads)
                k31_map[i] = static_cast<int32_t>(k31_ld_int(eplb.map, i, eplb.map_bytes));
            if (thread_idx == 0) {
                k31_scalars[0] = k31_ld_int(eplb.record, 0, eplb.rec_bytes);
                k31_scalars[1] = eplb.unpadded != nullptr ? k31_ld_int(eplb.unpadded, 0, eplb.unp_bytes)
                                                          : int64_t(0x7FFFFFFFFFFFFFFF);
            }
        }
        if (thread_idx < num_tokens * kNumTopk) {
            k31_pad0 = route_padding != nullptr and route_padding[thread_idx / kNumTopk];
            k31_id0 = static_cast<int64_t>(route_ids[thread_idx]);
            k31_w0 = route_weights[thread_idx];
        }
    }
    if constexpr (kPx) {
        if (thread_idx < px.num_local_experts) {
            k31_alpha0 = px.w2_global_scale[thread_idx];
            if (px.a2 != nullptr)
                k31_a20 = px.a2[thread_idx];
            k31_g10 = px.l1_global_scale[thread_idx];
        }
    }
    __syncthreads();

    // Slots and source indices: this CTA claims all of this rank's slots, so each list is 0 .. n - 1
    for (uint32_t i = thread_idx; i < num_tokens * kNumTopk; i += kNumThreads) {
        int expert_idx;
        if constexpr (kRoute) {
            // Route stage (no EPLB map): ids as int64 and fp32 weights into the symmetric buffer; a padding
            // token is unrouted (id -1, weight 0)
            const bool first = i == thread_idx;  // loaded before the first barrier
            const bool padding = first ? k31_pad0 : (route_padding != nullptr and route_padding[i / kNumTopk]);
            int64_t id = padding ? int64_t(-1) : (first ? k31_id0 : static_cast<int64_t>(route_ids[i]));
            if (eplb.map != nullptr) {
                // EPLB: as eplb_map_and_record (the token index is this rank's local one)
                const int64_t token = static_cast<int64_t>(i / kNumTopk);
                int64_t physical = -1;
                if (id >= 0 and id < eplb.num_logical) {
                    const int64_t replicas = k31_smem_eplb ? static_cast<int64_t>(k31_rep[id]) :
                                                             k31_ld_int(eplb.replicas, id, eplb.rep_bytes);
                    const int64_t hashed = (token * int64_t(2654435769)) & int64_t(0xFFFFFFFF);
                    const int64_t entry = id * eplb.map_stride + hashed % replicas;
                    physical = k31_smem_eplb ? static_cast<int64_t>(k31_map[entry]) :
                                               k31_ld_int(eplb.map, entry, eplb.map_bytes);
                }
                const int64_t rec_flag = k31_smem_eplb ? k31_scalars[0] : k31_ld_int(eplb.record, 0, eplb.rec_bytes);
                bool record = rec_flag != 0 and physical >= 0 and physical < eplb.num_physical;
                if (eplb.unpadded != nullptr)
                    record = record and token < (k31_smem_eplb ? k31_scalars[1] :
                                                                 k31_ld_int(eplb.unpadded, 0, eplb.unp_bytes));
                if (record) {
                    if (eplb.load_bytes == 8)
                        atomicAdd(static_cast<unsigned long long*>(eplb.load) + physical, 1ull);
                    else
                        atomicAdd(static_cast<int*>(eplb.load) + physical, 1);
                }
                id = physical;
            }
            topk_idx[i] = id;
            topk_weights_out[i] = padding ? 0.0f : (first ? k31_w0 : route_weights[i]);
            expert_idx = static_cast<int>(id);
        } else {
            expert_idx = static_cast<int>(topk_idx[i]);
        }
        if (expert_idx >= 0) {
            const auto dst_slot_idx = atomicAdd_block(count + expert_idx, 1);
            const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                expert_idx % kNumExpertsPerRank, sym_buffer.rank_idx, dst_slot_idx);
            // Fold: a fold launch names the token by its group row (rank % 8) * num_tokens + token
            const uint32_t src_idx = fold ? (sym_buffer.rank_idx % kK31FoldTP) * num_tokens * kNumTopk + i : i;
            *sym_buffer.map(dst_ptr, expert_idx / kNumExpertsPerRank) = src_idx;
        }
    }
    __syncthreads();

    // This rank's counts into every destination's [source rank][local expert] table
    for (uint32_t i = thread_idx; i < kNumExperts; i += kNumThreads)
        *sym_buffer.map(workspace.get_expert_recv_count_ptr(sym_buffer.rank_idx, i % kNumExpertsPerRank),
                        i / kNumExpertsPerRank) = static_cast<uint64_t>(count[i]);
    __syncthreads();

    if constexpr (kPx) {
        // Staged launch: the per-expert alphas of the fold input staging (the other CTAs stage the inputs), then this CTA's
        // arrival; the last CTA to arrive releases the launch (k31_px_arrive)
        for (uint32_t i = thread_idx; i < px.num_local_experts; i += kNumThreads) {
            const bool first = i == thread_idx;  // loaded before the first barrier
            const float alpha = first ? k31_alpha0 : px.w2_global_scale[i];
            if (px.a2 != nullptr) {
                const float a2 = first ? k31_a20 : px.a2[i];
                px.l2_alpha[i] = __fmul_rn(alpha, a2);
                px.x_scales[i] = a2;
            } else {
                px.l2_alpha[i] = __fmul_rn(alpha, 1.0f);
            }
            px.l1_alpha[i] = __fmul_rn(first ? k31_g10 : px.l1_global_scale[i], px.static_x_scale);
        }
        k31_px_arrive(workspace, sym_buffer, thread_idx, px.total_ctas, px.fold_flags);
        return;
    }

    // The before-pull NVLink barrier of this launch (the MegaMoE kernel skips it when pre-dispatched)
    comm::nvlink_barrier<kNumRanks, 1, kNumThreads, 0, kBeforeDispatchPullBarrierTag>(
        workspace, sym_buffer, 0, thread_idx, []() { __syncthreads(); }, false, false);
    __syncthreads();

    // Receive totals with the arrival tag of the MegaMoE kernel's scheduler (compact dispatch)
    for (uint32_t i = thread_idx; i < kNumExpertsPerRank; i += kNumThreads) {
        uint64_t total = 0;
        #pragma unroll
        for (uint32_t j = 0; j < kNumRanks; ++ j)
            total += *workspace.get_expert_recv_count_ptr(j, i);
        ptx::st_rel(workspace.get_expert_recv_count_sum_ptr(i),
                    (static_cast<uint64_t>(kNumMainSMs * kNumRanks) << 32) | total);
    }

    // Epoch of this launch and the pre-dispatched word for the MegaMoE kernel
    if (thread_idx == 0) {
        auto* words = workspace.signals->expert_send_count;
        const uint64_t epoch = words[kK31EpochWordIdx] + 1;
        words[kK31EpochWordIdx] = epoch;
        words[kK31PreWordIdx] = kK31PreBit | (fold ? kK31FoldBit : 0ull) | epoch;
    }
#endif
}

// Fold sums of squares: the MegaMoE fold combine leaves, in the reserved tail of every group rank's last top-k combine
// region (right before the x-scales buffer), one word per (group row, slice) = (epoch << 32) | FP32 slice sum of
// squares. One thread per word waits for this launch's epoch tag, then the slice-0 thread of each row adds the 8
// slices in slice order.
__global__ void __launch_bounds__(256, 1)
k31_fold_sumsq_kernel(const uint64_t* parts, float* out, const uint32_t rows,
                      const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer) {
#if defined(__CUDA_ARCH__)
    const auto workspace = layout::Workspace(sym_buffer.get_base_ptr(), kNumRanks, kNumExperts,
                                             kNumMaxTokensPerRank, kNumTopk, 0);
    const uint64_t tag = static_cast<uint32_t>(
        *reinterpret_cast<volatile uint64_t*>(workspace.signals->expert_send_count + kK31EpochWordIdx));
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = idx / kK31FoldTP, lane = threadIdx.x % 32;
    float v = 0.0f;
    if (row < rows) {
        const long long start = clock64();
        uint64_t w;
        while (((w = ptx::ld_acq_sys(parts + idx)) >> 32) != tag) {
            if (clock64() - start > (1ll << 36)) {
                printf("K31 fold sumsq timeout: rank=%u row=%u slice=%u\n", sym_buffer.rank_idx, row, idx % kK31FoldTP);
                asm volatile("trap;");
            }
        }
        v = __uint_as_float(static_cast<uint32_t>(w));
    }
    float sum = 0.0f;
    #pragma unroll
    for (uint32_t k = 0; k < kK31FoldTP; ++ k)
        sum += __shfl_sync(0xffffffff, v, (lane & ~(kK31FoldTP - 1)) + k);
    if (row < rows and idx % kK31FoldTP == 0)
        out[row] = sum;
#endif
}

void k31_fold_sumsq(torch::Tensor words, torch::Tensor out, int64_t rows, std::vector<int64_t> peers, int64_t rank) {
    TORCH_CHECK(words.scalar_type() == torch::kInt64 and words.is_contiguous() and words.numel() >= rows * kK31FoldTP);
    TORCH_CHECK(out.scalar_type() == torch::kFloat32 and out.is_contiguous() and out.numel() >= rows);
    TORCH_CHECK(rows > 0 and rows % kK31FoldTP == 0);
    TORCH_CHECK(static_cast<uint32_t>(peers.size()) == kNumRanks);
    const layout::SymBuffer<kNumRanks> sym_buffer(peers, static_cast<uint32_t>(rank));
    const auto parts = reinterpret_cast<const uint64_t*>(words.data_ptr<int64_t>());
    const uint32_t threads = static_cast<uint32_t>(rows) * kK31FoldTP;
    k31_fold_sumsq_kernel<<<(threads + 255) / 256, 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        parts, out.data_ptr<float>(), static_cast<uint32_t>(rows), sym_buffer);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The address of this rank's epoch word (the pre-dispatch kernel writes each launch's epoch there), for readers of the
// tagged sums of squares outside this module. Host-synchronizing: call outside CUDA graph capture.
__global__ void k31_epoch_ptr_kernel(uint64_t* out, const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer) {
#if defined(__CUDA_ARCH__)
    const auto workspace = layout::Workspace(sym_buffer.get_base_ptr(), kNumRanks, kNumExperts,
                                             kNumMaxTokensPerRank, kNumTopk, 0);
    *out = reinterpret_cast<uint64_t>(workspace.signals->expert_send_count + kK31EpochWordIdx);
#endif
}

torch::Tensor k31_fold_epoch_word(std::vector<int64_t> peers, int64_t rank) {
    TORCH_CHECK(static_cast<uint32_t>(peers.size()) == kNumRanks);
    const layout::SymBuffer<kNumRanks> sym_buffer(peers, static_cast<uint32_t>(rank));
    const auto opts = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA, c10::cuda::current_device());
    auto tmp = torch::empty({1}, opts);
    k31_epoch_ptr_kernel<<<1, 1, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        reinterpret_cast<uint64_t*>(tmp.data_ptr<int64_t>()), sym_buffer);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    const int64_t addr = tmp.cpu().item<int64_t>();
    return torch::from_blob(reinterpret_cast<void*>(addr), {1}, opts);
}

// The reserved tail (`reserve_bytes`) right before the x-scales buffer, as int64 words (no host synchronization)
torch::Tensor k31_fold_words(torch::Tensor x_scales, int64_t reserve_bytes) {
    TORCH_CHECK(x_scales.is_cuda() and reserve_bytes > 0 and reserve_bytes % 8 == 0);
    const auto opts = torch::TensorOptions().dtype(torch::kInt64).device(x_scales.device());
    return torch::from_blob(static_cast<uint8_t*>(x_scales.data_ptr()) - reserve_bytes, {reserve_bytes / 8}, opts);
}

void k31_predispatch(torch::Tensor topk_idx, int64_t num_tokens, std::vector<int64_t> peers, int64_t rank,
                     int64_t fold) {
    TORCH_CHECK(topk_idx.scalar_type() == torch::kInt64 and topk_idx.is_contiguous());
    TORCH_CHECK(static_cast<uint32_t>(peers.size()) == kNumRanks);
    const layout::SymBuffer<kNumRanks> sym_buffer(peers, static_cast<uint32_t>(rank));
    K31Eplb no_eplb{};
    k31_mega_predispatch_kernel<int64_t, false><<<1, kNumThreads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        topk_idx.data_ptr<int64_t>(), nullptr, nullptr, nullptr, nullptr, static_cast<uint32_t>(num_tokens), sym_buffer,
        no_eplb, static_cast<uint32_t>(fold != 0), K31Px{});
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void k31_predispatch_route(torch::Tensor topk_idx, torch::Tensor topk_weights_out, torch::Tensor ids,
                           torch::Tensor weights, c10::optional<torch::Tensor> padding, int64_t num_tokens,
                           std::vector<int64_t> peers, int64_t rank, c10::optional<torch::Tensor> eplb_map,
                           c10::optional<torch::Tensor> eplb_replicas, c10::optional<torch::Tensor> eplb_load,
                           c10::optional<torch::Tensor> eplb_record, c10::optional<torch::Tensor> eplb_unpadded,
                           int64_t num_logical, int64_t map_stride, int64_t num_physical, int64_t fold) {
    K31Eplb eplb{};
    if (eplb_map.has_value()) {
        auto int_bytes = [](const torch::Tensor& t) {
            const auto st = t.scalar_type();
            TORCH_CHECK(st == torch::kInt64 or st == torch::kInt32 or st == torch::kUInt8 or st == torch::kBool,
                        "M1d EPLB tensors must be int64, int32, uint8 or bool");
            return static_cast<int>(t.element_size());
        };
        TORCH_CHECK(eplb_replicas.has_value() and eplb_load.has_value() and eplb_record.has_value());
        TORCH_CHECK(eplb_load->scalar_type() == torch::kInt64 or eplb_load->scalar_type() == torch::kInt32);
        TORCH_CHECK(eplb_map->is_contiguous() and eplb_replicas->is_contiguous() and eplb_load->is_contiguous());
        eplb.map = eplb_map->data_ptr();
        eplb.replicas = eplb_replicas->data_ptr();
        eplb.load = eplb_load->data_ptr();
        eplb.record = eplb_record->data_ptr();
        eplb.unpadded = eplb_unpadded.has_value() ? eplb_unpadded->data_ptr() : nullptr;
        eplb.map_stride = map_stride;
        eplb.num_logical = num_logical;
        eplb.num_physical = num_physical;
        eplb.map_bytes = int_bytes(*eplb_map);
        eplb.rep_bytes = int_bytes(*eplb_replicas);
        eplb.load_bytes = static_cast<int>(eplb_load->element_size());
        eplb.rec_bytes = int_bytes(*eplb_record);
        eplb.unp_bytes = eplb_unpadded.has_value() ? int_bytes(*eplb_unpadded) : 8;
    }
    TORCH_CHECK(topk_idx.scalar_type() == torch::kInt64 and topk_idx.is_contiguous());
    TORCH_CHECK(topk_weights_out.scalar_type() == torch::kFloat32 and topk_weights_out.is_contiguous());
    TORCH_CHECK(weights.scalar_type() == torch::kFloat32 and weights.is_contiguous());
    TORCH_CHECK(ids.is_contiguous() and ids.numel() == num_tokens * kNumTopk and weights.numel() == ids.numel());
    TORCH_CHECK(topk_idx.numel() >= ids.numel() and topk_weights_out.numel() >= ids.numel());
    const bool* pad = nullptr;
    if (padding.has_value()) {
        TORCH_CHECK(padding->scalar_type() == torch::kBool and padding->is_contiguous() and padding->numel() >= num_tokens);
        pad = padding->data_ptr<bool>();
    }
    TORCH_CHECK(static_cast<uint32_t>(peers.size()) == kNumRanks);
    const layout::SymBuffer<kNumRanks> sym_buffer(peers, static_cast<uint32_t>(rank));
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    if (ids.scalar_type() == torch::kInt32) {
        k31_mega_predispatch_kernel<int32_t, true><<<1, kNumThreads, 0, stream>>>(
            topk_idx.data_ptr<int64_t>(), topk_weights_out.data_ptr<float>(), ids.data_ptr<int32_t>(),
            weights.data_ptr<float>(), pad, static_cast<uint32_t>(num_tokens), sym_buffer, eplb,
            static_cast<uint32_t>(fold != 0), K31Px{});
    } else {
        TORCH_CHECK(ids.scalar_type() == torch::kInt64);
        k31_mega_predispatch_kernel<int64_t, true><<<1, kNumThreads, 0, stream>>>(
            topk_idx.data_ptr<int64_t>(), topk_weights_out.data_ptr<float>(), ids.data_ptr<int64_t>(),
            weights.data_ptr<float>(), pad, static_cast<uint32_t>(num_tokens), sym_buffer, eplb,
            static_cast<uint32_t>(fold != 0), K31Px{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void k31_px_route(torch::Tensor topk_idx, torch::Tensor topk_weights_out, torch::Tensor ids,
                  torch::Tensor weights, c10::optional<torch::Tensor> padding, int64_t num_tokens,
                  std::vector<int64_t> peers, int64_t rank, c10::optional<torch::Tensor> eplb_map,
                  c10::optional<torch::Tensor> eplb_replicas, c10::optional<torch::Tensor> eplb_load,
                  c10::optional<torch::Tensor> eplb_record, c10::optional<torch::Tensor> eplb_unpadded,
                  int64_t num_logical, int64_t map_stride, int64_t num_physical,
                  torch::Tensor xk, torch::Tensor x, torch::Tensor x_sf, torch::Tensor x_scales, double static_x_scale,
                  torch::Tensor w2_global_scale, torch::Tensor l2_alpha, c10::optional<torch::Tensor> a2_scales,
                  torch::Tensor l1_global_scale, torch::Tensor l1_alpha_out) {
    K31Eplb eplb{};
    if (eplb_map.has_value()) {
        auto int_bytes = [](const torch::Tensor& t) {
            const auto st = t.scalar_type();
            TORCH_CHECK(st == torch::kInt64 or st == torch::kInt32 or st == torch::kUInt8 or st == torch::kBool,
                        "M1d EPLB tensors must be int64, int32, uint8 or bool");
            return static_cast<int>(t.element_size());
        };
        TORCH_CHECK(eplb_replicas.has_value() and eplb_load.has_value() and eplb_record.has_value());
        TORCH_CHECK(eplb_load->scalar_type() == torch::kInt64 or eplb_load->scalar_type() == torch::kInt32);
        TORCH_CHECK(eplb_map->is_contiguous() and eplb_replicas->is_contiguous() and eplb_load->is_contiguous());
        eplb.map = eplb_map->data_ptr();
        eplb.replicas = eplb_replicas->data_ptr();
        eplb.load = eplb_load->data_ptr();
        eplb.record = eplb_record->data_ptr();
        eplb.unpadded = eplb_unpadded.has_value() ? eplb_unpadded->data_ptr() : nullptr;
        eplb.map_stride = map_stride;
        eplb.num_logical = num_logical;
        eplb.num_physical = num_physical;
        eplb.map_bytes = int_bytes(*eplb_map);
        eplb.rep_bytes = int_bytes(*eplb_replicas);
        eplb.load_bytes = static_cast<int>(eplb_load->element_size());
        eplb.rec_bytes = int_bytes(*eplb_record);
        eplb.unp_bytes = eplb_unpadded.has_value() ? int_bytes(*eplb_unpadded) : 8;
    }
    TORCH_CHECK(topk_idx.scalar_type() == torch::kInt64 and topk_idx.is_contiguous());
    TORCH_CHECK(topk_weights_out.scalar_type() == torch::kFloat32 and topk_weights_out.is_contiguous());
    TORCH_CHECK(weights.scalar_type() == torch::kFloat32 and weights.is_contiguous());
    TORCH_CHECK(ids.is_contiguous() and ids.numel() == num_tokens * kNumTopk and weights.numel() == ids.numel());
    TORCH_CHECK(topk_idx.numel() >= ids.numel() and topk_weights_out.numel() >= ids.numel());
    const bool* pad = nullptr;
    if (padding.has_value()) {
        TORCH_CHECK(padding->scalar_type() == torch::kBool and padding->is_contiguous() and padding->numel() >= num_tokens);
        pad = padding->data_ptr<bool>();
    }
    // The staging (as k31_fold.quantize_slice)
    TORCH_CHECK(xk.scalar_type() == torch::kBFloat16 and xk.dim() == 2 and xk.stride(1) == 1);
    TORCH_CHECK(xk.size(1) % 64 == 0 and xk.stride(0) % 8 == 0 and reinterpret_cast<uintptr_t>(xk.data_ptr()) % 16 == 0);
    TORCH_CHECK(xk.size(0) == num_tokens * kK31FoldTP, "the staging takes the 8 * num_tokens group rows");
    TORCH_CHECK(x.is_contiguous() and x_sf.is_contiguous() and x.size(1) * 2 == xk.size(1) * kK31FoldTP and
                x_sf.size(1) * 64 == xk.size(1) * kK31FoldTP and x.size(0) * kK31FoldTP >= xk.size(0));
    TORCH_CHECK(w2_global_scale.scalar_type() == torch::kFloat32 and l2_alpha.scalar_type() == torch::kFloat32 and
                l1_global_scale.scalar_type() == torch::kFloat32 and l1_alpha_out.scalar_type() == torch::kFloat32 and
                x_scales.scalar_type() == torch::kFloat32);
    K31Px px{};
    px.xk = reinterpret_cast<const __nv_bfloat16*>(xk.data_ptr());
    px.xk_stride = xk.stride(0);
    px.x = static_cast<uint8_t*>(x.data_ptr());
    px.x_sf = static_cast<uint8_t*>(x_sf.data_ptr());
    px.x_scales = x_scales.data_ptr<float>();
    px.static_x_scale = static_cast<float>(static_x_scale);
    px.w2_global_scale = w2_global_scale.data_ptr<float>();
    px.l2_alpha = l2_alpha.data_ptr<float>();
    px.a2 = a2_scales.has_value() ? a2_scales->data_ptr<float>() : nullptr;
    px.l1_global_scale = l1_global_scale.data_ptr<float>();
    px.l1_alpha = l1_alpha_out.data_ptr<float>();
    px.rows = static_cast<uint32_t>(xk.size(0));
    px.slice = static_cast<uint32_t>(xk.size(1));
    px.num_local_experts = static_cast<uint32_t>(l2_alpha.numel());
    TORCH_CHECK(static_cast<uint32_t>(peers.size()) == kNumRanks);
    const layout::SymBuffer<kNumRanks> sym_buffer(peers, static_cast<uint32_t>(rank));
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    // The first CTA routes and pre-dispatches, the others stage the inputs
    const uint32_t px_ctas = 1 + (px.rows * (px.slice / 16) + kK31PxBlocksPerCta - 1) / kK31PxBlocksPerCta;
    px.mode = 0;
    px.total_ctas = px_ctas;
    if (ids.scalar_type() == torch::kInt32) {
        k31_mega_predispatch_kernel<int32_t, true, true><<<px_ctas, kNumThreads, 0, stream>>>(
            topk_idx.data_ptr<int64_t>(), topk_weights_out.data_ptr<float>(), ids.data_ptr<int32_t>(),
            weights.data_ptr<float>(), pad, static_cast<uint32_t>(num_tokens), sym_buffer, eplb, 1u, px);
    } else {
        TORCH_CHECK(ids.scalar_type() == torch::kInt64);
        k31_mega_predispatch_kernel<int64_t, true, true><<<px_ctas, kNumThreads, 0, stream>>>(
            topk_idx.data_ptr<int64_t>(), topk_weights_out.data_ptr<float>(), ids.data_ptr<int64_t>(),
            weights.data_ptr<float>(), pad, static_cast<uint32_t>(num_tokens), sym_buffer, eplb, 1u, px);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void k31_px_route_part(torch::Tensor topk_idx, torch::Tensor topk_weights_out, torch::Tensor ids,
                       torch::Tensor weights, c10::optional<torch::Tensor> padding, int64_t num_tokens,
                       std::vector<int64_t> peers, int64_t rank, c10::optional<torch::Tensor> eplb_map,
                       c10::optional<torch::Tensor> eplb_replicas, c10::optional<torch::Tensor> eplb_load,
                       c10::optional<torch::Tensor> eplb_record, c10::optional<torch::Tensor> eplb_unpadded,
                       int64_t num_logical, int64_t map_stride, int64_t num_physical, int64_t rows, int64_t slice,
                       torch::Tensor x_scales, double static_x_scale, torch::Tensor w2_global_scale,
                       torch::Tensor l2_alpha, c10::optional<torch::Tensor> a2_scales,
                       torch::Tensor l1_global_scale, torch::Tensor l1_alpha_out,
                       int64_t fold_flags) {
    K31Eplb eplb{};
    if (eplb_map.has_value()) {
        auto int_bytes = [](const torch::Tensor& t) {
            const auto st = t.scalar_type();
            TORCH_CHECK(st == torch::kInt64 or st == torch::kInt32 or st == torch::kUInt8 or st == torch::kBool,
                        "M1d EPLB tensors must be int64, int32, uint8 or bool");
            return static_cast<int>(t.element_size());
        };
        TORCH_CHECK(eplb_replicas.has_value() and eplb_load.has_value() and eplb_record.has_value());
        TORCH_CHECK(eplb_load->scalar_type() == torch::kInt64 or eplb_load->scalar_type() == torch::kInt32);
        TORCH_CHECK(eplb_map->is_contiguous() and eplb_replicas->is_contiguous() and eplb_load->is_contiguous());
        eplb.map = eplb_map->data_ptr();
        eplb.replicas = eplb_replicas->data_ptr();
        eplb.load = eplb_load->data_ptr();
        eplb.record = eplb_record->data_ptr();
        eplb.unpadded = eplb_unpadded.has_value() ? eplb_unpadded->data_ptr() : nullptr;
        eplb.map_stride = map_stride;
        eplb.num_logical = num_logical;
        eplb.num_physical = num_physical;
        eplb.map_bytes = int_bytes(*eplb_map);
        eplb.rep_bytes = int_bytes(*eplb_replicas);
        eplb.load_bytes = static_cast<int>(eplb_load->element_size());
        eplb.rec_bytes = int_bytes(*eplb_record);
        eplb.unp_bytes = eplb_unpadded.has_value() ? int_bytes(*eplb_unpadded) : 8;
    }
    TORCH_CHECK(topk_idx.scalar_type() == torch::kInt64 and topk_idx.is_contiguous());
    TORCH_CHECK(topk_weights_out.scalar_type() == torch::kFloat32 and topk_weights_out.is_contiguous());
    TORCH_CHECK(weights.scalar_type() == torch::kFloat32 and weights.is_contiguous());
    TORCH_CHECK(ids.is_contiguous() and ids.numel() == num_tokens * kNumTopk and weights.numel() == ids.numel());
    TORCH_CHECK(topk_idx.numel() >= ids.numel() and topk_weights_out.numel() >= ids.numel());
    TORCH_CHECK(rows == num_tokens * kK31FoldTP and slice % 64 == 0);
    const bool* pad = nullptr;
    if (padding.has_value()) {
        TORCH_CHECK(padding->scalar_type() == torch::kBool and padding->is_contiguous() and padding->numel() >= num_tokens);
        pad = padding->data_ptr<bool>();
    }
    K31Px px{};
    px.x_scales = x_scales.data_ptr<float>();
    px.static_x_scale = static_cast<float>(static_x_scale);
    px.w2_global_scale = w2_global_scale.data_ptr<float>();
    px.l2_alpha = l2_alpha.data_ptr<float>();
    px.a2 = a2_scales.has_value() ? a2_scales->data_ptr<float>() : nullptr;
    px.l1_global_scale = l1_global_scale.data_ptr<float>();
    px.l1_alpha = l1_alpha_out.data_ptr<float>();
    px.rows = static_cast<uint32_t>(rows);
    px.slice = static_cast<uint32_t>(slice);
    px.num_local_experts = static_cast<uint32_t>(l2_alpha.numel());
    px.mode = 1;
    px.fold_flags = static_cast<uint32_t>(fold_flags);
    px.total_ctas = 1 + k31_split_ctas(px);
    TORCH_CHECK(static_cast<uint32_t>(peers.size()) == kNumRanks);
    const layout::SymBuffer<kNumRanks> sym_buffer(peers, static_cast<uint32_t>(rank));
    const auto stream = c10::cuda::getCurrentCUDAStream().stream();
    if (ids.scalar_type() == torch::kInt32) {
        k31_mega_predispatch_kernel<int32_t, true, true><<<1, kNumThreads, 0, stream>>>(
            topk_idx.data_ptr<int64_t>(), topk_weights_out.data_ptr<float>(), ids.data_ptr<int32_t>(),
            weights.data_ptr<float>(), pad, static_cast<uint32_t>(num_tokens), sym_buffer, eplb, 1u, px);
    } else {
        TORCH_CHECK(ids.scalar_type() == torch::kInt64);
        k31_mega_predispatch_kernel<int64_t, true, true><<<1, kNumThreads, 0, stream>>>(
            topk_idx.data_ptr<int64_t>(), topk_weights_out.data_ptr<float>(), ids.data_ptr<int64_t>(),
            weights.data_ptr<float>(), pad, static_cast<uint32_t>(num_tokens), sym_buffer, eplb, 1u, px);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void k31_px_stage_part(torch::Tensor xk, torch::Tensor x, torch::Tensor x_sf, double static_x_scale,
                       std::vector<int64_t> peers, int64_t rank, int64_t fold_flags) {
    TORCH_CHECK(xk.scalar_type() == torch::kBFloat16 and xk.dim() == 2 and xk.stride(1) == 1);
    TORCH_CHECK(xk.size(1) % 64 == 0 and xk.stride(0) % 8 == 0 and reinterpret_cast<uintptr_t>(xk.data_ptr()) % 16 == 0);
    TORCH_CHECK(xk.size(0) % kK31FoldTP == 0);
    TORCH_CHECK(x.is_contiguous() and x_sf.is_contiguous() and x.size(1) * 2 == xk.size(1) * kK31FoldTP and
                x_sf.size(1) * 64 == xk.size(1) * kK31FoldTP and x.size(0) * kK31FoldTP >= xk.size(0));
    K31Px px{};
    px.xk = reinterpret_cast<const __nv_bfloat16*>(xk.data_ptr());
    px.xk_stride = xk.stride(0);
    px.x = static_cast<uint8_t*>(x.data_ptr());
    px.x_sf = static_cast<uint8_t*>(x_sf.data_ptr());
    px.static_x_scale = static_cast<float>(static_x_scale);
    px.rows = static_cast<uint32_t>(xk.size(0));
    px.slice = static_cast<uint32_t>(xk.size(1));
    px.mode = 2;
    px.fold_flags = static_cast<uint32_t>(fold_flags);
    const uint32_t n = k31_split_ctas(px);
    px.total_ctas = 1 + n;
    TORCH_CHECK(static_cast<uint32_t>(peers.size()) == kNumRanks);
    const layout::SymBuffer<kNumRanks> sym_buffer(peers, static_cast<uint32_t>(rank));
    K31Eplb no_eplb{};
    if (k31_small_stage(px)) {
        k31_mega_predispatch_kernel<int32_t, true, true, true, true><<<n, 256, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, 0u, sym_buffer, no_eplb, 1u, px);
    } else {
        k31_mega_predispatch_kernel<int32_t, true, true><<<n, kNumThreads, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
            nullptr, nullptr, nullptr, nullptr, nullptr, 0u, sym_buffer, no_eplb, 1u, px);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""


_DG = None


def set_deep_gemm(module) -> None:
    """Use this DeepGEMM package (benches that load one by path) instead of vLLM's."""
    global _DG
    _DG = module


def _dg():
    if _DG is not None:
        return _DG
    from vllm.utils.deep_gemm import _import_deep_gemm

    return _import_deep_gemm()


def _include_dir() -> str:
    return os.path.join(os.path.dirname(_dg().__file__), "include")


def header_supports_m1() -> bool:
    """Whether the loaded DeepGEMM package has the patched (pre-dispatch aware) NVFP4 MegaMoE header."""
    path = os.path.join(
        _include_dir(), "deep_gemm", "impls", "sm100_nvfp4_mega_moe.cuh"
    )
    try:
        with open(path) as f:
            return _HEADER_MARK in f.read()
    except OSError:
        return False


@functools.cache
def _module(ranks: int, experts: int, topk: int, maxt: int, sms: int):
    cuda = _CUDA
    if ranks > 32:
        # K31 M1 wide: only reached with K31_M1_WIDE=1 (deep_gemm_mega_moe.k31_m1_enabled); fold and staged launches
        # require the appropriate header and hybrid routing gates
        assert cuda.count(_M1_ASSERT) == 1
        cuda = cuda.replace(_M1_ASSERT, _M1_ASSERT_WIDE)
    src = (
        cuda.replace("@RANKS@", str(ranks))
        .replace("@EXPERTS@", str(experts))
        .replace("@TOPK@", str(topk))
        .replace("@MAXT@", str(maxt))
        .replace("@SMS@", str(sms))
    )
    inc = _include_dir()
    # Build for this GPU only (the image's arch list includes targets older than some PTX the headers carry)
    major, minor = torch.cuda.get_device_capability()
    old = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    try:
        return _load(src, inc, ranks, experts, topk, maxt, sms)
    finally:
        if old is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = old


def m1_wide_unsupported(ranks: int) -> str | None:
    """K31 M1 wide (K31_M1_WIDE=1): why pre-dispatch cannot run at `ranks` > 32 EP ranks (None: it can). Needs the
    DG_K31_M1_WIDE header path, a DeepGEMM host that emits the define, and DG_K31_M1_WIDE=1 in this process's env
    before the first MegaMoE JIT (set by deep_gemm_mega_moe at import)."""
    if os.environ.get("K31_M1_WIDE") == "0" or os.environ.get("DG_K31_M1_WIDE") != "1":
        return "K31_M1_WIDE=0, or DG_K31_M1_WIDE=1 not set before the first MegaMoE JIT"
    if ranks > M1_WIDE_MAX_RANKS:
        return f"more than {M1_WIDE_MAX_RANKS} ranks"
    path = os.path.join(_include_dir(), "deep_gemm", "impls", "sm100_nvfp4_mega_moe.cuh")
    try:
        with open(path) as f:
            if _M1_WIDE_MARK not in f.read():
                return "the DeepGEMM NVFP4 MegaMoE header has no DG_K31_M1_WIDE path"
    except OSError:
        return "no DeepGEMM NVFP4 MegaMoE header"
    import glob

    root = os.path.dirname(_dg().__file__)
    for so in glob.glob(os.path.join(root, "_C*.so")):
        with open(so, "rb") as f:
            if _M1_WIDE_MARK.encode() in f.read():
                return None
    return "the DeepGEMM host extension does not emit DG_K31_M1_WIDE (m1wide host patch missing)"


def header_lazy_end() -> bool:
    """Whether the loaded NVFP4 MegaMoE header ends launches with an arrive-only
    cleanup barrier (the pre-dispatch kernel must then wait for that arrival before
    its first remote write)."""
    path = os.path.join(
        _include_dir(), "deep_gemm", "impls", "sm100_nvfp4_mega_moe.cuh"
    )
    try:
        with open(path) as f:
            return "K2_LAZY_END_BARRIER" in f.read()
    except OSError:
        return False


def _load(src, inc, ranks, experts, topk, maxt, sms):
    from torch.utils.cpp_extension import load_inline

    lazy = header_lazy_end()
    return load_inline(
        name=(
            "k31_mega_predispatch_pxs_fold_v2"
            f"{'l' if lazy else ''}{'w' if ranks > 32 else ''}"
            f"_r{ranks}_e{experts}_k{topk}_t{maxt}_s{sms}"
        ),
        cpp_sources=_CPP,
        cuda_sources=src,
        functions=[
            "k31_predispatch",
            "k31_predispatch_route",
            "k31_fold_sumsq",
            "k31_fold_epoch_word",
            "k31_fold_words",
            "k31_px_route",
            "k31_px_route_part",
            "k31_px_stage_part",
        ],
        extra_include_paths=[inc],
        extra_cuda_cflags=(["-DK2_LAZY_END=1"] if lazy else [])
        + [
            "-O3",
            "-std=c++20",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",
        ],
        extra_cflags=["-O2", "-std=c++20"],
        verbose=False,
    )


def header_supports_fold() -> bool:
    """Whether the loaded DeepGEMM package has the fold NVFP4 MegaMoE header."""
    path = os.path.join(
        _include_dir(), "deep_gemm", "impls", "sm100_nvfp4_mega_moe.cuh"
    )
    try:
        with open(path) as f:
            return _FOLD_MARK in f.read()
    except OSError:
        return False


def _check_fold(symm_buffer, num_tokens: int) -> None:
    ranks = symm_buffer.group.size()
    assert (
        ranks % FOLD_TP == 0 and 0 < num_tokens <= symm_buffer.num_max_tokens_per_rank
    ), (
        f"fold needs EP ranks in TP groups of {FOLD_TP} and {num_tokens} tokens within the "
        f"{symm_buffer.num_max_tokens_per_rank}-token buffer"
    )


def predispatch(symm_buffer, num_tokens: int, fold: bool = False) -> None:
    """Launch the early dispatch kernel on the current stream for this rank's `num_tokens` staged top-k ids."""
    dg = _dg()
    ranks = symm_buffer.group.size()
    mod = _module(
        ranks,
        symm_buffer.num_experts,
        symm_buffer.num_topk,
        symm_buffer.num_max_tokens_per_rank,
        dg.get_num_sms(),
    )
    if fold:
        _check_fold(symm_buffer, num_tokens)
    mod.k31_predispatch(
        symm_buffer.topk_idx,
        num_tokens,
        list(symm_buffer.handle.buffer_ptrs),
        symm_buffer.group.rank(),
        int(bool(fold)),
    )


def fold_sumsq(symm_buffer, rows: int, out=None):
    """Fold sums of squares: per group row, the sum of squares of the routed latent over all hidden columns (FP32, the 8
    slices' sums added in slice order), from the words the last fold launch's combine published. Run after that
    launch on the same stream."""
    import torch

    dg = _dg()
    ranks = symm_buffer.group.size()
    mod = _module(
        ranks,
        symm_buffer.num_experts,
        symm_buffer.num_topk,
        symm_buffer.num_max_tokens_per_rank,
        dg.get_num_sms(),
    )
    assert fold_sumsq_ok(symm_buffer, rows // FOLD_TP), (
        "no room for the tagged sums at this chunk"
    )
    if out is None:
        out = torch.empty(rows, dtype=torch.float32, device=symm_buffer.topk_idx.device)
    mod.k31_fold_sumsq(
        _fold_words(symm_buffer, mod),
        out,
        rows,
        list(symm_buffer.handle.buffer_ptrs),
        symm_buffer.group.rank(),
    )
    return out


def _sumsq_reserve(symm_buffer) -> int:
    # 8 * max tokens rows x 8 tagged 8-byte words (as the fold header's kSumsqReserve)
    return symm_buffer.num_max_tokens_per_rank * FOLD_TP * FOLD_TP * 8


def fold_sumsq_ok(symm_buffer, chunk: int) -> bool:
    """Whether a fold launch of `chunk` own tokens per rank leaves the reserved tail of the last top-k combine region
    free, so its combine publishes the tagged sums of squares (as the fold header's k31_publish)."""
    hidden_bytes = symm_buffer.x.shape[1] * 2 * 2  # BF16 combine row
    maxt = symm_buffer.num_max_tokens_per_rank
    return (
        0 < chunk
        and chunk * hidden_bytes + _sumsq_reserve(symm_buffer) <= maxt * hidden_bytes
    )


def _fold_words(symm_buffer, mod):
    words = getattr(symm_buffer, "_k31_fold_words", None)
    if words is None:
        words = mod.k31_fold_words(symm_buffer.x_scales, _sumsq_reserve(symm_buffer))
        try:
            symm_buffer._k31_fold_words = words
        except AttributeError:
            pass
    return words


def fold_sumsq_tags(symm_buffer):
    """Fold sums of squares for readers that wait themselves: (words, epoch).

    words: int64 view of this rank's tagged slice sums, flat [8 * max tokens * 8] (the reserved tail of the last
    top-k combine region); group row j, slice k at j * 8 + k, valid only for chunks with fold_sumsq_ok; each word
    (epoch low 32 bits << 32) | FP32 bits of slice k's sum of squares (the fold combine writes it with one 8-byte
    system-scope store). epoch: int64 [1] device view of this rank's epoch word (the pre-dispatch kernel of each launch
    writes the launch's epoch; the fold combine tags with its low 32 bits). fold_sumsq adds a row's 8 slices in slice
    order in FP32, one round-to-nearest add at a time (s = v0, s += v1, ..., s += v7).
    Host-synchronizing on first use: call outside CUDA graph capture."""
    dg = _dg()
    ranks = symm_buffer.group.size()
    mod = _module(
        ranks,
        symm_buffer.num_experts,
        symm_buffer.num_topk,
        symm_buffer.num_max_tokens_per_rank,
        dg.get_num_sms(),
    )
    epoch = mod.k31_fold_epoch_word(
        list(symm_buffer.handle.buffer_ptrs), symm_buffer.group.rank()
    )
    return _fold_words(symm_buffer, mod), epoch


def predispatch_route(
    symm_buffer,
    topk_ids,
    topk_weights,
    is_padding,
    num_tokens: int,
    eplb_args=None,
    fold: bool = False,
) -> bool:
    """The route stage (and, given `eplb_args` as prepare_megamoe's _eplb_kernel_args returns them, its EPLB
    map and load record) and the early dispatch of this launch in one kernel on the current stream.

    Returns False (nothing launched) when the inputs do not have the layout the kernel takes; the caller then runs the
    route stage and `predispatch` as before."""
    import torch

    t = num_tokens
    if (
        topk_ids.dtype not in (torch.int32, torch.int64)
        or topk_weights.dtype != torch.float32
        or tuple(topk_ids.shape) != (t, symm_buffer.num_topk)
        or topk_weights.shape != topk_ids.shape
        or not topk_ids.is_contiguous()
        or not topk_weights.is_contiguous()
    ):
        return False
    idx_out, w_out = symm_buffer.topk_idx[:t], symm_buffer.topk_weights[:t]
    if (
        idx_out.dtype != torch.int64
        or w_out.dtype != torch.float32
        or not idx_out.is_contiguous()
        or not w_out.is_contiguous()
    ):
        return False
    if is_padding is not None and (
        is_padding.dtype != torch.bool or not is_padding.is_contiguous()
    ):
        return False
    if fold:
        _check_fold(symm_buffer, num_tokens)
    dg = _dg()
    ranks = symm_buffer.group.size()
    mod = _module(
        ranks,
        symm_buffer.num_experts,
        symm_buffer.num_topk,
        symm_buffer.num_max_tokens_per_rank,
        dg.get_num_sms(),
    )
    mapping = replicas = load = record = unpadded = None
    num_logical = map_stride = num_physical = 0
    if eplb_args is not None and eplb_args[0] is not None:
        (
            mapping,
            replicas,
            load,
            record,
            unpadded,
            num_logical,
            map_stride,
            num_physical,
        ) = eplb_args
        ints = (torch.int64, torch.int32, torch.uint8, torch.bool)
        if (
            mapping.dtype not in ints
            or replicas.dtype not in ints
            or load.dtype not in (torch.int64, torch.int32)
            or record.dtype not in ints
            or (unpadded is not None and unpadded.dtype not in ints)
            or not mapping.is_contiguous()
            or not replicas.is_contiguous()
            or not load.is_contiguous()
        ):
            return False
    mod.k31_predispatch_route(
        idx_out,
        w_out,
        topk_ids,
        topk_weights,
        None if is_padding is None else is_padding[:t],
        t,
        list(symm_buffer.handle.buffer_ptrs),
        symm_buffer.group.rank(),
        mapping,
        replicas,
        load,
        record,
        unpadded,
        int(num_logical),
        int(map_stride),
        int(num_physical),
        int(bool(fold)),
    )
    return True


@functools.cache
def header_supports_situ() -> bool:
    """Whether the loaded DeepGEMM package has the Kimi K3 NVFP4 MegaMoE header (SiTU epilogue and static input
    scales, build option VLLM_K31_NVFP4_SITU_PATCH)."""
    path = os.path.join(
        _include_dir(), "deep_gemm", "impls", "sm100_nvfp4_mega_moe.cuh"
    )
    try:
        with open(path) as f:
            return "nvfp4_situ_sigmoid_f32x2" in f.read()
    except OSError:
        return False


@functools.cache
def header_supports_two_warp_px() -> bool:
    path = os.path.join(
        _include_dir(), "deep_gemm", "impls", "sm100_nvfp4_mega_moe.cuh"
    )
    try:
        with open(path) as f:
            return "K31_PX_TWO_WARP" in f.read()
    except OSError:
        return False


@functools.cache
def header_supports_px() -> bool:
    """Whether the loaded DeepGEMM package has the staged-launch NVFP4 MegaMoE header."""
    path = os.path.join(
        _include_dir(), "deep_gemm", "impls", "sm100_nvfp4_mega_moe.cuh"
    )
    try:
        with open(path) as f:
            return "kK31PxBit" in f.read()
    except OSError:
        return False


def px_route(
    symm_buffer,
    topk_ids,
    topk_weights,
    is_padding,
    num_tokens: int,
    xk,
    static_x_scale,
    w2_global_scale,
    l2_alpha,
    a2_scales,
    l1_global_scale,
    l1_alpha_out,
    eplb_args=None,
) -> bool:
    """K31_PX=1: predispatch_route(fold=True) and k31_fold.quantize_slice(xk, ...) in one kernel on the current
    stream, released to every destination by one input-ready word (needs the staged-launch header). `xk`: [8 * num_tokens,
    hidden / 8] BF16, this rank's latent column slice of every group row. Returns False (nothing launched) when the
    inputs do not have the layout the kernel takes."""
    import torch

    t = num_tokens
    if (
        topk_ids.dtype not in (torch.int32, torch.int64)
        or topk_weights.dtype != torch.float32
        or tuple(topk_ids.shape) != (t, symm_buffer.num_topk)
        or topk_weights.shape != topk_ids.shape
        or not topk_ids.is_contiguous()
        or not topk_weights.is_contiguous()
    ):
        return False
    idx_out, w_out = symm_buffer.topk_idx[:t], symm_buffer.topk_weights[:t]
    if (
        idx_out.dtype != torch.int64
        or w_out.dtype != torch.float32
        or not idx_out.is_contiguous()
        or not w_out.is_contiguous()
    ):
        return False
    if is_padding is not None and (
        is_padding.dtype != torch.bool or not is_padding.is_contiguous()
    ):
        return False
    if (
        xk.dtype != torch.bfloat16
        or xk.dim() != 2
        or xk.stride(1) != 1
        or xk.shape[0] != FOLD_TP * t
        or xk.shape[1] % 64 != 0
        or xk.stride(0) % 8 != 0
        or xk.data_ptr() % 16 != 0
    ):
        return False
    _check_fold(symm_buffer, num_tokens)
    dg = _dg()
    ranks = symm_buffer.group.size()
    mod = _module(
        ranks,
        symm_buffer.num_experts,
        symm_buffer.num_topk,
        symm_buffer.num_max_tokens_per_rank,
        dg.get_num_sms(),
    )
    mapping = replicas = load = record = unpadded = None
    num_logical = map_stride = num_physical = 0
    if eplb_args is not None and eplb_args[0] is not None:
        (
            mapping,
            replicas,
            load,
            record,
            unpadded,
            num_logical,
            map_stride,
            num_physical,
        ) = eplb_args
        ints = (torch.int64, torch.int32, torch.uint8, torch.bool)
        if (
            mapping.dtype not in ints
            or replicas.dtype not in ints
            or load.dtype not in (torch.int64, torch.int32)
            or record.dtype not in ints
            or (unpadded is not None and unpadded.dtype not in ints)
            or not mapping.is_contiguous()
            or not replicas.is_contiguous()
            or not load.is_contiguous()
        ):
            return False
    mod.k31_px_route(
        idx_out,
        w_out,
        topk_ids,
        topk_weights,
        None if is_padding is None else is_padding[:t],
        t,
        list(symm_buffer.handle.buffer_ptrs),
        symm_buffer.group.rank(),
        mapping,
        replicas,
        load,
        record,
        unpadded,
        int(num_logical),
        int(map_stride),
        int(num_physical),
        xk,
        symm_buffer.x,
        symm_buffer.x_sf,
        symm_buffer.x_scales,
        float(static_x_scale),
        w2_global_scale,
        l2_alpha,
        a2_scales,
        l1_global_scale,
        l1_alpha_out,
    )
    return True


@functools.cache
def header_supports_ep48_fold() -> bool:
    path = os.path.join(
        _include_dir(), "deep_gemm", "impls", "sm100_nvfp4_mega_moe.cuh"
    )
    try:
        with open(path) as f:
            return "K31_EP48_FOLD_V1" in f.read()
    except OSError:
        return False


@functools.cache
def header_supports_ep48_small_fold() -> bool:
    path = os.path.join(
        _include_dir(), "deep_gemm", "impls", "sm100_nvfp4_mega_moe.cuh"
    )
    try:
        with open(path) as f:
            return "K31_EP48_FOLD_SMALL_V1" in f.read()
    except OSError:
        return False


@functools.cache
def header_supports_ep48_cohort() -> bool:
    path = os.path.join(
        _include_dir(), "deep_gemm", "impls", "sm100_nvfp4_mega_moe.cuh"
    )
    try:
        with open(path) as f:
            return "K31_EP48_COHORT_V1" in f.read()
    except OSError:
        return False


def px_route_part(
    symm_buffer,
    topk_ids,
    topk_weights,
    is_padding,
    num_tokens: int,
    rows: int,
    slice_: int,
    static_x_scale,
    w2_global_scale,
    l2_alpha,
    a2_scales,
    l1_global_scale,
    l1_alpha_out,
    eplb_args=None,
    fold_flags=0,
) -> bool:
    """K31_PX=2: the routing CTA of a staged launch (call right after the router top-k); px_stage_part(xk) must
    follow for the same launch. Returns False (nothing launched) when the inputs do not have the layout the kernel
    takes; then launch neither part."""
    import torch

    t = num_tokens
    if (
        topk_ids.dtype not in (torch.int32, torch.int64)
        or topk_weights.dtype != torch.float32
        or tuple(topk_ids.shape) != (t, symm_buffer.num_topk)
        or topk_weights.shape != topk_ids.shape
        or not topk_ids.is_contiguous()
        or not topk_weights.is_contiguous()
    ):
        return False
    idx_out, w_out = symm_buffer.topk_idx[:t], symm_buffer.topk_weights[:t]
    if (
        idx_out.dtype != torch.int64
        or w_out.dtype != torch.float32
        or not idx_out.is_contiguous()
        or not w_out.is_contiguous()
    ):
        return False
    if is_padding is not None and (
        is_padding.dtype != torch.bool or not is_padding.is_contiguous()
    ):
        return False
    if rows != FOLD_TP * t or slice_ % 64 != 0:
        return False
    _check_fold(symm_buffer, num_tokens)
    dg = _dg()
    mod = _module(
        symm_buffer.group.size(),
        symm_buffer.num_experts,
        symm_buffer.num_topk,
        symm_buffer.num_max_tokens_per_rank,
        dg.get_num_sms(),
    )
    mapping = replicas = load = record = unpadded = None
    num_logical = map_stride = num_physical = 0
    if eplb_args is not None and eplb_args[0] is not None:
        (
            mapping,
            replicas,
            load,
            record,
            unpadded,
            num_logical,
            map_stride,
            num_physical,
        ) = eplb_args
        ints = (torch.int64, torch.int32, torch.uint8, torch.bool)
        if (
            mapping.dtype not in ints
            or replicas.dtype not in ints
            or load.dtype not in (torch.int64, torch.int32)
            or record.dtype not in ints
            or (unpadded is not None and unpadded.dtype not in ints)
            or not mapping.is_contiguous()
            or not replicas.is_contiguous()
            or not load.is_contiguous()
        ):
            return False
    mod.k31_px_route_part(
        idx_out,
        w_out,
        topk_ids,
        topk_weights,
        None if is_padding is None else is_padding[:t],
        t,
        list(symm_buffer.handle.buffer_ptrs),
        symm_buffer.group.rank(),
        mapping,
        replicas,
        load,
        record,
        unpadded,
        int(num_logical),
        int(map_stride),
        int(num_physical),
        int(rows),
        int(slice_),
        symm_buffer.x_scales,
        float(static_x_scale),
        w2_global_scale,
        l2_alpha,
        a2_scales,
        l1_global_scale,
        l1_alpha_out,
        fold_flags,
    )
    return True


def px_stage_part(symm_buffer, xk, static_x_scale, *, fold_flags=0) -> None:
    """K31_PX=2: the staging CTAs of the staged launch whose routing px_route_part launched (call after the latent
    down projection that writes `xk`, [8 * num_tokens, hidden / 8] BF16, on its stream)."""
    dg = _dg()
    mod = _module(
        symm_buffer.group.size(),
        symm_buffer.num_experts,
        symm_buffer.num_topk,
        symm_buffer.num_max_tokens_per_rank,
        dg.get_num_sms(),
    )
    mod.k31_px_stage_part(
        xk,
        symm_buffer.x,
        symm_buffer.x_sf,
        float(static_x_scale),
        list(symm_buffer.handle.buffer_ptrs),
        symm_buffer.group.rank(),
        fold_flags,
    )
