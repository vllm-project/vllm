// One resident CTA builds a B=1 DFlash2 tree directly from [7,16] token IDs
// and [7,16,16] FP32 selector scores. Top-4 fanout, widths from dd7/dd31.
// Intermediate frontier and traceback state stay in shared memory.
#include <cuda_runtime.h>
#include <cstdint>
#include <math_constants.h>

#include "frozen_score.cuh"

namespace {
constexpr int kDepth = 7, kWidth = 6;

template<int kFanout>
__global__ void build(int v, int width, const int64_t* ids, const float* edges,
                      const int64_t* req, int* parent, int* depths, int* anc, int* child, int64_t* draft,
                      int* exception_flag) {
    constexpr int kSlots = kFanout + (kDepth - 1) * kFanout * kWidth;
    constexpr int base = kFanout + 1;
    __shared__ float lp[kSlots];
    __shared__ int candidate[kSlots], ancestor[kSlots], key[kSlots], depth[kSlots];
    __shared__ int winners[kWidth], traversal_rank[kSlots];
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    // The input is one contiguous [7, 16, 16] row. Vote before the first table write.
    // 0x60ad78eb is the largest binary32 <= 1e20; the next encoding exceeds
    // the original Python guard's binary64 threshold. NaN and infinity exceed it too.
    bool has_exception = false;
    for (int i = tid; i < kDepth * 16 * 16; i += blockDim.x) {
        const unsigned magnitude = __float_as_uint(edges[i]) & 0x7fffffffu;
        has_exception |= magnitude > 0x60ad78ebu;
    }
    const bool fallback = __syncthreads_or(has_exception) != 0;
    if (tid == 0) *exception_flag = static_cast<int>(fallback);
    if (fallback) return;

    const int slots = kFanout + (kDepth - 1) * width * kFanout;
    if (tid < slots) lp[tid] = -CUDART_INF_F;
    __syncthreads();
    const int row = req ? req[0] : 0;
    parent += size_t(row) * v;
    depths += size_t(row) * v;
    anc += size_t(row) * v * (kDepth + 1);
    child += size_t(row) * v * (v - 1);
    for (int i = tid; i < v * (v - 1); i += blockDim.x) child[i] = -1;
    __shared__ int ordered_parent[33], ordered_depth[33];
    int prev = 0, next = 0, place = base*base*base*base*base*base;  // (fanout + 1) ^ (depth - 1)
    for (int level = 0; level < kDepth; ++level) {
        if (tid < width) winners[tid] = -1;
        __syncthreads();
        if (level && tid < next - prev) {
            const float p = lp[prev + tid];
            if (isfinite(p)) {
                int rank = 0;
                for (int j = prev; j < next; ++j)
                    rank += lp[j] > p || (lp[j] == p && j < prev + tid);
                if (rank < width) winners[rank] = prev + tid;
            }
        }
        __syncthreads();
        const int par = level && warp < width ? winners[warp] : -1;
        if (warp < width && (level ? par >= 0 : warp == 0)) {
            const int pred = level ? candidate[par] : 0;
            const float e = lane < 16 ? edges[(level * 16 + pred) * 16 + lane] : -CUDART_INF_F;
            float max_e = e;
            for (int dist = 8; dist; dist /= 2)
                max_e = fmaxf(max_e, __shfl_xor_sync(0xffffffff, max_e, dist));
            max_e = __shfl_sync(0xffffffff, max_e, 0);
            float sum = lane < 16 ? frozen_exp_difference(e, max_e) : 0;
            for (int dist = 8; dist; dist /= 2)
                sum = __fadd_rn(sum, __shfl_xor_sync(0xffffffff, sum, dist));
            const float logsum = __fadd_rn(max_e, frozen_log_normal(__shfl_sync(0xffffffff, sum, 0)));
            const float conditional = __fsub_rn(e, logsum);
            int rank = 0;
            for (int j = 0; j < 16; ++j) {
                const float rival = __shfl_sync(0xffffffff, conditional, j);
                rank += rival > conditional || (rival == conditional && j < lane);
            }
            if (lane < 16 && rank < kFanout) {
                const int s = next + warp * kFanout + rank;
                candidate[s] = lane;
                lp[s] = level ? __fadd_rn(lp[par], conditional) : conditional;
                ancestor[s] = par;
                depth[s] = level + 1;
                key[s] = (level ? key[par] : 0) + (rank + 1) * place;
            }
        }
        __syncthreads();
        place /= kFanout + 1;
        prev = next;
        next += (level ? width : 1) * kFanout;
    }
    if (tid < slots && isfinite(lp[tid])) lp[tid] = __fmaf_rn(float(depth[tid]), __uint_as_float(0xb58637bdu), lp[tid]);
    __syncthreads();
    if (tid < slots) {
        int rank = 0;
        const float p = lp[tid];
        for (int j = 0; j < slots; ++j)
            rank += lp[j] > p || (lp[j] == p && j < tid);
        traversal_rank[tid] = rank < v - 1 ? 1 : 0;
    }
    __syncthreads();
    const bool chosen = tid < slots && traversal_rank[tid] != 0;
    int node = 0;
    if (chosen) {
        node = 1;
        for (int j = 0; j < slots; ++j)
            node += traversal_rank[j] && key[j] < key[tid];
    }
    __syncthreads();
    if (chosen) traversal_rank[tid] = node;
    __syncthreads();
    if (tid == 0) {
        ordered_parent[0] = -1;
        ordered_depth[0] = 0;
    }
    if (chosen) {
        ordered_depth[node] = depth[tid];
        ordered_parent[node] = ancestor[tid] < 0 ? 0 : traversal_rank[ancestor[tid]];
        draft[node - 1] = ids[(depth[tid] - 1) * 16 + candidate[tid]];
    }
    __syncthreads();
    if (tid < v) {
        const int p = ordered_parent[tid];
        parent[tid] = p;
        depths[tid] = ordered_depth[tid];
        if (p >= 0) {
            int sibling = 0;
            for (int j = 1; j < tid; ++j) sibling += ordered_parent[j] == p;
            child[p * (v - 1) + sibling] = tid;
        }
        int cursor = tid;
        for (int d = kDepth; d >= 0; --d) {
            int a = -1;
            if (cursor >= 0 && ordered_depth[cursor] == d) {
                a = cursor;
                cursor = ordered_parent[cursor];
            }
            anc[tid * (kDepth + 1) + d] = a;
        }
    }
}
}  // namespace

extern "C" cudaError_t q38_ddtree_build_kc6_guarded(
    int v, const int64_t* ids, const float* scores, const int64_t* req,
    int* parent, int* depths, int* anc, int* children, int64_t* draft,
    int* exception_flag, cudaStream_t stream) {
    if (v != 8 || !ids || !scores || !req || !parent || !depths || !anc ||
        !children || !draft || !exception_flag) return cudaErrorInvalidValue;
    build<6><<<1, 192, 0, stream>>>(v, 2, ids, scores, req, parent, depths, anc,
                                    children, draft, exception_flag);
    return cudaGetLastError();
}
