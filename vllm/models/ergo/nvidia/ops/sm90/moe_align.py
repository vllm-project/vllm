# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90a single-launch 1-CTA shared-memory MoE align+sort kernel.

Replaces the 2-launch + global-cumsum_buffer + global-atomicAdd fallback in
stock `ops.moe_align_block_size` (which only enables small_batch_expert_mode
for `num_experts <= 64`, missing Ergo's `num_experts = 128`).

For `num_experts <= 256` and `topk_ids.numel() <= 1024` (T <= 128 at K=8,
covering c1 M=9, c2 M=18, c4 M=36, c8 M=72):
  - Single launch, grid=(1,), block=(256,), 2 KB static shared memory
  - Shared-memory atomicAdd yields per-route within-expert rank in registers
    (zero O(E*threads) table, zero global atomics, zero cumsum_buffer alloc)
  - 8-warp __shfl_up_sync exclusive prefix sum (~25 cycles)
  - Coalesced int4 vectorized sentinel fill of sorted_token_ids
  - Register-only scatter (no second global read of topk_ids)

Gated by ERGO_SM90_MOE_ALIGN_FAST=1. Fails closed to stock moe_align_block_size
for unsupported shapes/dtypes.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import pathlib
import subprocess
import tempfile

import torch

import vllm.envs

_MAX_EXPERTS = 256
_MAX_NUMEL = 1024

_CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ int32_t load_topk_id(
    const void* __restrict__ ptr,
    int32_t idx,
    int32_t dtype_code
) {
    if (dtype_code == 0) {
        return reinterpret_cast<const int32_t*>(ptr)[idx];
    } else if (dtype_code == 1) {
        return static_cast<int32_t>(reinterpret_cast<const int64_t*>(ptr)[idx]);
    } else {
        return static_cast<int32_t>(reinterpret_cast<const uint32_t*>(ptr)[idx]);
    }
}

__global__ __launch_bounds__(256)
void sm90_moe_align_fast_kernel(
    const void* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_map,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t* __restrict__ scatter_idx,
    int32_t numel,
    int32_t num_experts,
    int32_t block_size,
    int32_t max_num_tokens_padded,
    int32_t max_num_m_blocks,
    int32_t dtype_code,
    int32_t has_expert_map
) {
    __shared__ int32_t s_counts[256];
    __shared__ int32_t s_cumsum[257];
    __shared__ int32_t s_warp_sums[8];

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp_id = tid >> 5;
    const int32_t lane_id = tid & 31;

    // 1. Zero expert histogram in shared memory
    s_counts[tid] = 0;
    __syncthreads();

    // 2. Count routes per expert & record within-expert rank in registers
    int32_t r_e[4];
    int32_t r_pos[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        r_e[r] = -1;
        r_pos[r] = 0;
        const int32_t idx = tid + r * 256;
        if (idx < numel) {
            int32_t e = load_topk_id(topk_ids, idx, dtype_code);
            if (e < 0 || e >= num_experts) {
                e = -1;
            } else if (has_expert_map) {
                e = expert_map[e];
                if (e < 0 || e >= num_experts) {
                    e = -1;
                }
            }
            if (scatter_idx != nullptr) {
                scatter_idx[idx] = (e >= 0) ? idx : -1;
            }
            if (e >= 0) {
                r_e[r] = e;
                r_pos[r] = atomicAdd(&s_counts[e], 1);
            }
        }
    }
    __syncthreads();

    // 3. 8-warp parallel exclusive prefix sum of padded token counts
    int32_t cnt = (tid < num_experts) ? s_counts[tid] : 0;
    int32_t padded =
        (cnt > 0) ? (((cnt + block_size - 1) / block_size) * block_size) : 0;

    int32_t val = padded;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        int32_t up = __shfl_up_sync(0xffffffffu, val, off);
        if (lane_id >= off) {
            val += up;
        }
    }
    if (lane_id == 31) {
        s_warp_sums[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        int32_t w = (lane_id < 8) ? s_warp_sums[lane_id] : 0;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            int32_t up = __shfl_up_sync(0xffffffffu, w, off);
            if (lane_id >= off) {
                w += up;
            }
        }
        if (lane_id < 8) {
            s_warp_sums[lane_id] = w;
        }
    }
    __syncthreads();

    int32_t warp_base = (warp_id > 0) ? s_warp_sums[warp_id - 1] : 0;
    int32_t excl = warp_base + val - padded;
    if (tid < num_experts) {
        s_cumsum[tid] = excl;
    }
    if (tid == num_experts - 1) {
        int32_t tot = excl + padded;
        s_cumsum[num_experts] = tot;
        total_tokens_post_pad[0] = tot;
    }
    __syncthreads();

    // 4. Coalesced int4 sentinel fill of
    // sorted_token_ids[0..max_num_tokens_padded-1] = numel
    const uintptr_t addr = reinterpret_cast<uintptr_t>(sorted_token_ids);
    if ((addr & 15u) == 0u) {
        const int32_t n_vec = max_num_tokens_padded >> 2;
        const int4 sent4 = make_int4(numel, numel, numel, numel);
        int4* __restrict__ dst4 = reinterpret_cast<int4*>(sorted_token_ids);
        for (int32_t i = tid; i < n_vec; i += 256) {
            dst4[i] = sent4;
        }
        const int32_t tail_start = n_vec << 2;
        if (tail_start + tid < max_num_tokens_padded) {
            sorted_token_ids[tail_start + tid] = numel;
        }
    } else {
        for (int32_t i = tid; i < max_num_tokens_padded; i += 256) {
            sorted_token_ids[i] = numel;
        }
    }

    // 5. Fill expert_ids for active blocks and -1 for inactive trailing blocks
    if (tid < num_experts) {
        const int32_t b0 = s_cumsum[tid] / block_size;
        const int32_t b1 = s_cumsum[tid + 1] / block_size;
        for (int32_t b = b0; b < b1; ++b) {
            expert_ids[b] = tid;
        }
    }
    const int32_t total_blocks = s_cumsum[num_experts] / block_size;
    for (int32_t b = total_blocks + tid; b < max_num_m_blocks; b += 256) {
        expert_ids[b] = -1;
    }
    __syncthreads();

    // 6. Scatter valid route indices from registers (no second read of topk_ids)
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int32_t e = r_e[r];
        if (e >= 0) {
            const int32_t idx = tid + r * 256;
            sorted_token_ids[s_cumsum[e] + r_pos[r]] = idx;
        }
    }
}

}  // namespace

extern "C" int sm90_moe_align_fast_launch(
    const void* topk_ids,
    const int32_t* expert_map,
    int32_t* sorted_token_ids,
    int32_t* expert_ids,
    int32_t* total_tokens_post_pad,
    int32_t* scatter_idx,
    int32_t numel,
    int32_t num_experts,
    int32_t block_size,
    int32_t max_num_tokens_padded,
    int32_t max_num_m_blocks,
    int32_t dtype_code,
    int32_t has_expert_map,
    void* stream_ptr
) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    sm90_moe_align_fast_kernel<<<1, 256, 0, stream>>>(
        topk_ids,
        expert_map,
        sorted_token_ids,
        expert_ids,
        total_tokens_post_pad,
        scatter_idx,
        numel,
        num_experts,
        block_size,
        max_num_tokens_padded,
        max_num_m_blocks,
        dtype_code,
        has_expert_map
    );
    return static_cast<int>(cudaGetLastError());
}
"""

_LIB = None
_LIB_FAILED = False


def _load_lib():
    global _LIB, _LIB_FAILED
    if _LIB is not None:
        return _LIB
    if _LIB_FAILED:
        return None
    cache_dir = pathlib.Path(
        os.environ.get(
            "ERGO_SM90_KERNEL_CACHE",
            os.path.join(vllm.envs.VLLM_CACHE_ROOT, "ergo_sm90", "moe_align"),
        )
    )
    cache_dir.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256(_CUDA_SRC.encode()).hexdigest()[:16]
    so_path = cache_dir / f"sm90_ergo_moe_align_fast_{h}.so"
    if not so_path.exists():
        tmp_cu = None
        tmp_so = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".cu", dir=str(cache_dir), delete=False
            ) as f:
                f.write(_CUDA_SRC)
                tmp_cu = f.name
            tmp_so = str(so_path) + f".tmp.{os.getpid()}"
            cmd = [
                "nvcc",
                "-O3",
                "-std=c++17",
                "--shared",
                "-Xcompiler",
                "-fPIC",
                "-gencode=arch=compute_90a,code=sm_90a",
                "-o",
                tmp_so,
                tmp_cu,
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            os.replace(tmp_so, str(so_path))
        except Exception:
            _LIB_FAILED = True
            for p in (tmp_cu, tmp_so):
                if p and os.path.exists(p):
                    with contextlib.suppress(OSError):
                        os.unlink(p)
            return None
        finally:
            if tmp_cu and os.path.exists(tmp_cu):
                with contextlib.suppress(OSError):
                    os.unlink(tmp_cu)
    try:
        lib = ctypes.CDLL(str(so_path))
        fn = lib.sm90_moe_align_fast_launch
        fn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        fn.restype = ctypes.c_int
        _LIB = lib
        return lib
    except Exception:
        _LIB_FAILED = True
        return None


def sm90_moe_align_fast_enabled() -> bool:
    return os.environ.get("ERGO_SM90_MOE_ALIGN_FAST", "0") == "1"


def try_sm90_moe_align_block_size(
    topk_ids: torch.Tensor,
    block_size: int,
    num_experts: int,
    expert_map: torch.Tensor | None = None,
    pad_sorted_ids: bool = False,
    ignore_invalid_experts: bool = False,
    return_scatter_idx: bool = False,
):
    """Drop-in fast path for moe_align_block_size when num_experts <= 256
    and numel <= 1024.

    Returns the same tuple as `moe_align_block_size`, or None to fall back.
    """
    if not sm90_moe_align_fast_enabled():
        return None
    numel = topk_ids.numel()
    if (
        numel <= 0
        or numel > _MAX_NUMEL
        or num_experts <= 0
        or num_experts > _MAX_EXPERTS
        or block_size <= 0
        or not topk_ids.is_cuda
        or not topk_ids.is_contiguous()
    ):
        return None
    if expert_map is not None:
        if not ignore_invalid_experts:
            return None
        if (
            not expert_map.is_cuda
            or not expert_map.is_contiguous()
            or expert_map.dtype != torch.int32
        ):
            return None
    if topk_ids.dtype == torch.int32:
        dtype_code = 0
    elif topk_ids.dtype == torch.int64:
        dtype_code = 1
    elif getattr(torch, "uint32", None) is not None and topk_ids.dtype == torch.uint32:
        dtype_code = 2
    else:
        return None

    lib = _load_lib()
    if lib is None:
        return None

    device = topk_ids.device
    scatter_idx = (
        torch.empty((numel, 1), dtype=torch.int32, device=device)
        if return_scatter_idx
        else None
    )
    max_num_tokens_padded = numel + num_experts * (block_size - 1)
    if pad_sorted_ids:
        max_num_tokens_padded = (
            (max_num_tokens_padded + block_size - 1) // block_size
        ) * block_size
    if numel < num_experts:
        max_num_tokens_padded = min(numel * block_size, max_num_tokens_padded)
    max_num_m_blocks = (max_num_tokens_padded + block_size - 1) // block_size

    sorted_ids = torch.empty((max_num_tokens_padded,), dtype=torch.int32, device=device)
    expert_ids = torch.empty((max_num_m_blocks,), dtype=torch.int32, device=device)
    num_tokens_post_pad = torch.empty((1,), dtype=torch.int32, device=device)

    stream = torch.cuda.current_stream(device).cuda_stream
    rc = lib.sm90_moe_align_fast_launch(
        ctypes.c_void_p(topk_ids.data_ptr()),
        ctypes.c_void_p(expert_map.data_ptr())
        if expert_map is not None
        else ctypes.c_void_p(0),
        ctypes.c_void_p(sorted_ids.data_ptr()),
        ctypes.c_void_p(expert_ids.data_ptr()),
        ctypes.c_void_p(num_tokens_post_pad.data_ptr()),
        ctypes.c_void_p(scatter_idx.data_ptr())
        if scatter_idx is not None
        else ctypes.c_void_p(0),
        int(numel),
        int(num_experts),
        int(block_size),
        int(max_num_tokens_padded),
        int(max_num_m_blocks),
        int(dtype_code),
        1 if expert_map is not None else 0,
        ctypes.c_void_p(stream),
    )
    if rc != 0:
        return None
    if scatter_idx is not None:
        return sorted_ids, expert_ids, num_tokens_post_pad, scatter_idx
    return sorted_ids, expert_ids, num_tokens_post_pad
