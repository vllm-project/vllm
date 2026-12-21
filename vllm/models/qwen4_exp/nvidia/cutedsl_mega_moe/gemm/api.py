# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launchers for the vendored FlashInfer CuTeDSL NVFP4 MoE GEMMs.

`fc1` / `fc2` replace FlashInfer's
`blockscaled_contiguous_gather_grouped_gemm_act_fusion` and
`blockscaled_contiguous_grouped_gemm_finalize_fusion` on the path used by
qwen4_mega_moe: NVFP4 A/B with E4M3 block scales (vector 16), 128 x 256 MMA
tiles, SwiGLU and NVFP4 output for FC1, fused router-scale + bf16
scatter-reduce for FC2. Outputs are caller-allocated. Kernels compile on first
use of a variant and launch on the current torch stream with PDL, so calls are
CUDA-graph capturable after warmup.
"""

import functools
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_ptr

from vllm.logger import init_logger

from .fc1_kernel import BlockScaledContiguousGatherGroupedGemmKernel
from .fc2_kernel import Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel

logger = init_logger(__name__)

SF_VEC_SIZE = 16
_MMA_TILER_MN = (128, 256)
_FC2_CLUSTER_MN = (1, 2)
_AB_DTYPE = cutlass.Float4E2M1FN
_SF_DTYPE = cutlass.Float8E4M3FN
_GMEM = cute.AddressSpace.gmem

# Compiled kernel per variant.
_fc1_cache: dict[tuple, Any] = {}
_fc2_cache: dict[tuple, Any] = {}


@functools.cache
def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@functools.cache
def _max_active_clusters(
    cluster_shape_mn: tuple[int, int], device: torch.device
) -> int:
    """Persistent grid size."""
    cluster_size = cluster_shape_mn[0] * cluster_shape_mn[1]
    try:
        return cutlass.utils.HardwareInfo().get_max_active_clusters(cluster_size)
    except Exception as exc:
        # The DSL's hardware probe can fail in spawned subprocesses whose
        # driver context is not current; one cluster per `cluster_size` SMs is
        # a safe upper bound.
        logger.warning(
            "cutlass get_max_active_clusters failed (%s: %s); using sm_count // %d.",
            type(exc).__name__,
            exc,
            cluster_size,
        )
        return _num_sms(device) // cluster_size


def _check_sm100(device: torch.device) -> None:
    major, minor = torch.cuda.get_device_capability(device)
    if major != 10:
        raise ValueError(f"qwen4_mega_moe GEMMs require SM10x, got SM{major}{minor}")


def current_cu_stream() -> cuda.CUstream:
    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def fc1(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    alpha: torch.Tensor,
    tile_idx_to_expert_idx: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    token_id_mapping: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    out: torch.Tensor,
    out_scale: torch.Tensor,
    global_scale: torch.Tensor,
    *,
    topk: int,
    stream_group: int = 0,
    stream_sources: int = 0,
    stream_wait: tuple[int, int, int] = (0, 0, 0),
    pusher=None,
    push_args: tuple[int, int, int] = (0, 0, 0),
    evict_first_b: bool = False,
    prefetch_first_tiles: int = 0,
    sfa_warp: bool = False,
    mcast_tiles: int = 0,
    prefetch_tables: tuple[int, int] | None = None,
) -> None:
    """FC1: gather A rows, grouped NVFP4 GEMM, SwiGLU, NVFP4 output quant.

    Row `r` of the permuted output reads A row `token_id_mapping[r] // topk`.
    Same semantics as FlashInfer's
    `blockscaled_contiguous_gather_grouped_gemm_act_fusion` with
    `c_dtype="float4_e2m1fn", quantize_output=True`.

    Args:
        a: (orig_m, k // 2) packed NVFP4 activations (unpermuted).
        b: (num_experts, n, k // 2) packed NVFP4 weights, up/gate interleaved
            in groups of 64 rows; `n = 2 * intermediate`.
        a_scale: E4M3 block scales of A, linear (orig_m, k // 16) layout.
        b_scale: E4M3 block scales of B, MMA layout.
        alpha: (num_experts,) float32 GEMM scale.
        tile_idx_to_expert_idx: (num_tiles,) int32.
        tile_idx_to_mn_limit: (num_tiles,) int32.
        token_id_mapping: (permuted_m,) int32 expanded index (token * topk + k).
        num_non_exiting_tiles: (1,) int32.
        out: (permuted_m, n // 4) uint8 packed NVFP4 output.
        out_scale: (32, 4, permuted_m // 128, 4, ceil(n / 128), 1) uint8 output
            block scales (MMA layout).
        global_scale: (1,) float32 output quantization global scale.
        topk: Experts per token in `token_id_mapping`.
        stream_group: A rows arrive while FC1 runs: a tile of expert `e`
            waits for groups `<= e // stream_group` (0 = rows are ready).
        stream_sources: Ranks that send A rows with `stream_group` (the EP
            size).
        stream_wait: `(flags, counters, epoch)` addresses: int64 flags
            `[group][source]`, per-source counters and the epoch word; a
            source is ready once its flag or counter reaches epoch + 1.
        pusher: work run first by FC1's leading CTAs (see the kernel); tiles
            are then claimed dynamically.
        push_args: `(peers, rank, tile_counter)` for `pusher`: peer
            pointer table, EP rank, int32 tile counter (zero at launch).
        evict_first_b: Load B and its scales with an L2 evict-first hint.
        prefetch_first_tiles: L2-prefetch the B rows and scales of each CTA's
            first this many persistent tiles before the grid dependency wait,
            taking M-tile `m` as expert `m` (the tile lists are not read).
        sfa_warp: One warp loads the A scales; K must be a multiple of 256.
        mcast_tiles: 2 (0: off): `(mcast_tiles, 1)` clusters take consecutive
            tiles; CTAs whose tiles belong to one expert share each B stage by
            TMA multicast. The tiles past the last one of a cluster write rows
            that no one reads (`permuted_m` a multiple of `128 * mcast_tiles`).
        prefetch_tables: `(flag, epoch)` addresses: `prefetch_first_tiles`
            first waits until the int64 flag reaches the epoch word + 1 (the
            preceding kernel stores it once the tile lists are complete) and
            then prefetches the listed experts' tiles.

    """
    orig_m = a.shape[0]
    num_experts, n, b_k = b.shape
    k = a.shape[1] * 2
    permuted_m = token_id_mapping.shape[0]
    if b_k * 2 != k:
        raise ValueError(f"A and B logical K dimensions must match: {k} vs {b_k * 2}")
    # The SFC store has no column predicate: no partial N tile.
    if n % _MMA_TILER_MN[1] or k % 32:
        raise ValueError(
            f"FC1 needs n % {_MMA_TILER_MN[1]} == 0 and k % 32 == 0, got n={n}, k={k}"
        )
    if permuted_m % (128 * max(mcast_tiles, 1)):
        raise ValueError(
            f"permuted_m={permuted_m} must be a multiple of {128 * max(mcast_tiles, 1)}"
        )
    if sfa_warp and k % 256:
        raise ValueError(f"sfa_warp needs K divisible by 256, got {k}")
    inter_size = n // 2
    sf_cols = -(-inter_size // (SF_VEC_SIZE * 4))
    out_scale_shape = (32, 4, permuted_m // 128, 4, sf_cols, 1)
    if out.shape != (permuted_m, inter_size // 2):
        raise ValueError(f"out shape {out.shape} != {(permuted_m, inter_size // 2)}")
    if out_scale.shape != out_scale_shape:
        raise ValueError(f"out_scale shape {out_scale.shape} != {out_scale_shape}")

    cluster_shape_mn = (mcast_tiles, 1) if mcast_tiles else (1, 1)
    mac = _max_active_clusters(cluster_shape_mn, a.device)
    ptrs = (
        make_ptr(_AB_DTYPE, a.data_ptr(), _GMEM, assumed_align=32),
        make_ptr(_AB_DTYPE, b.data_ptr(), _GMEM, assumed_align=32),
        make_ptr(_SF_DTYPE, a_scale.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(_SF_DTYPE, b_scale.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(_AB_DTYPE, out.data_ptr(), _GMEM, assumed_align=32),
        make_ptr(_SF_DTYPE, out_scale.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(cutlass.Float32, alpha.data_ptr(), _GMEM),
        make_ptr(cutlass.Int32, tile_idx_to_expert_idx.data_ptr(), _GMEM),
        make_ptr(cutlass.Int32, tile_idx_to_mn_limit.data_ptr(), _GMEM),
        make_ptr(cutlass.Int32, token_id_mapping.data_ptr(), _GMEM),
        make_ptr(cutlass.Int32, num_non_exiting_tiles.data_ptr(), _GMEM),
        make_ptr(cutlass.Float32, global_scale.data_ptr(), _GMEM),
    )
    dims = (
        orig_m,
        permuted_m,
        n,
        k,
        num_experts,
        *(cutlass.Int64(x) for x in (prefetch_tables or (0, 0))),
        *(cutlass.Int64(x) for x in stream_wait),
        cutlass.Int64(push_args[0]),
        cutlass.Int32(push_args[1]),
        cutlass.Int64(push_args[2]),
        cutlass.Int64(b.data_ptr()),
        cutlass.Int64(b_scale.data_ptr()),
    )
    stream = current_cu_stream()

    key = (
        topk,
        mac,
        stream_group,
        stream_sources,
        None if pusher is None else pusher.key(),
        evict_first_b,
        prefetch_first_tiles,
        k if sfa_warp else 0,
        mcast_tiles,
        prefetch_tables is not None,
    )
    compiled = _fc1_cache.get(key)
    if compiled is None:
        _check_sm100(a.device)
        # the pusher runs on the persistent grid's first pusher.num_ctas CTAs
        assert pusher is None or mac >= pusher.num_ctas
        gemm = BlockScaledContiguousGatherGroupedGemmKernel(
            sf_vec_size=SF_VEC_SIZE,
            mma_tiler_mn=_MMA_TILER_MN,
            cluster_shape_mn=cluster_shape_mn,
            topk=topk,
            stream_group=stream_group,
            stream_sources=stream_sources,
            pusher=pusher,
            evict_first_b=evict_first_b,
            prefetch_first_tiles=prefetch_first_tiles,
            sfa_warp_k=k if sfa_warp else 0,
            mcast_tiles=mcast_tiles,
            prefetch_tables=prefetch_tables is not None,
        )
        compiled = _fc1_cache[key] = cute.compile(
            gemm.wrapper,
            *ptrs,
            *dims,
            tile_size=_MMA_TILER_MN[0],
            scaling_vector_size=SF_VEC_SIZE,
            max_active_clusters=mac,
            stream=stream,
        )
    compiled(*ptrs, *dims, stream=stream)


def fc2(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    alpha: torch.Tensor,
    tile_idx_to_expert_idx: torch.Tensor,
    num_non_exiting_tiles: torch.Tensor,
    tile_idx_to_mn_limit: torch.Tensor,
    permuted_idx_to_expanded_idx: torch.Tensor,
    token_final_scales: torch.Tensor,
    out: torch.Tensor,
    *,
    direct_write_home_rank: tuple[int, tuple[int, ...], int] | None = None,
    evict_first_b: bool = False,
    b_runs: bool = False,
) -> None:
    """FC2: grouped NVFP4 GEMM with fused finalize into token rows.

    Each valid permuted row `r` with `e = permuted_idx_to_expanded_idx[r]`
    adds `bf16(alpha[expert] * token_final_scales[e // topk, e % topk] * acc)`
    into `out[e // topk]` with bulk bf16 reduce-add (order is not fixed).
    Same semantics as FlashInfer's
    `blockscaled_contiguous_grouped_gemm_finalize_fusion` with NVFP4 A/B.
    K-tiles of 128 (two MMAs each) on `(1, 2)` clusters; each CTA
    L2-prefetches the B rows and scales of its first tile before its grid
    dependency wait, so the tile lists must be complete when FC2 launches.

    Args:
        a: (permuted_m, k // 2) packed NVFP4 activations (FC1 output).
        b: (num_experts, n, k // 2) packed NVFP4 weights.
        a_scale: E4M3 block scales of A, MMA layout.
        b_scale: E4M3 block scales of B, MMA layout.
        alpha: (num_experts,) float32 GEMM scale.
        tile_idx_to_expert_idx: (num_tiles,) int32.
        num_non_exiting_tiles: (1,) int32.
        tile_idx_to_mn_limit: (num_tiles,) int32.
        permuted_idx_to_expanded_idx: (permuted_m,) int32.
        token_final_scales: (num_tokens, topk) float32 router weights.
        out: (num_tokens, n) bf16, accumulated into (must hold the running
            sum, e.g. zeros).
        direct_write_home_rank: `(rlocal, dst_bases, rows_per_src)`: token
            rows `r` with int32 `rlocal[r] == 1` (a single contribution,
            so no reduction) are bulk-copied to `dst_bases[r // rows_per_src]
            + (r % rows_per_src) * n * 2` (e.g. a peer's combine slot)
            instead of being reduced into `out`; 8 bases.
        evict_first_b: Load B and its scales with an L2 evict-first hint.
        b_runs: Each cluster takes a contiguous range of M tiles for each N
            tile pair in turn and keeps the B tile in smem over consecutive M
            tiles of one expert.

    """
    permuted_m = a.shape[0]
    num_experts, n, b_k = b.shape
    k = a.shape[1] * 2
    num_tokens, topk = token_final_scales.shape
    if b_k * 2 != k:
        raise ValueError(f"A and B logical K dimensions must match: {k} vs {b_k * 2}")
    # Whole 128 x 4 B-scale atoms over N and K.
    if n % 128 or k % 128:
        raise ValueError(f"FC2 needs n and k divisible by 128, got n={n}, k={k}")
    if b_runs and n % (_MMA_TILER_MN[1] * _FC2_CLUSTER_MN[1]):
        raise ValueError(f"b_runs needs whole N tile pairs, got n={n}")
    if token_final_scales.dtype != torch.float32:
        raise TypeError("token_final_scales must be float32")
    if out.shape != (num_tokens, n):
        raise ValueError(f"out shape {out.shape} != {(num_tokens, n)}")
    if out.dtype != torch.bfloat16 or not out.is_contiguous():
        raise ValueError("out must be a contiguous bfloat16 tensor")

    mac = _max_active_clusters(_FC2_CLUSTER_MN, a.device)
    rlocal, bases, rows_per_src = direct_write_home_rank or (0, (0,) * 8, 1)
    direct_args = (
        cutlass.Int64(rlocal),
        *(cutlass.Int64(x) for x in bases),
        cutlass.Int32(rows_per_src),
        cutlass.Int64(b.data_ptr()),
        cutlass.Int64(b_scale.data_ptr()),
    )
    ptrs = (
        make_ptr(_AB_DTYPE, a.data_ptr(), _GMEM, assumed_align=32),
        make_ptr(_AB_DTYPE, b.data_ptr(), _GMEM, assumed_align=32),
        make_ptr(_SF_DTYPE, a_scale.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(_SF_DTYPE, b_scale.data_ptr(), _GMEM, assumed_align=16),
        make_ptr(cutlass.BFloat16, out.data_ptr(), _GMEM, assumed_align=32),
        make_ptr(cutlass.Float32, alpha.data_ptr(), _GMEM),
        make_ptr(cutlass.Int32, tile_idx_to_expert_idx.data_ptr(), _GMEM),
        make_ptr(cutlass.Int32, tile_idx_to_mn_limit.data_ptr(), _GMEM),
        make_ptr(cutlass.Int32, permuted_idx_to_expanded_idx.data_ptr(), _GMEM),
        make_ptr(cutlass.Int32, num_non_exiting_tiles.data_ptr(), _GMEM),
        make_ptr(
            cutlass.Float32, token_final_scales.data_ptr(), _GMEM, assumed_align=16
        ),
    )
    dims = (permuted_m, n, k, num_experts, num_tokens, topk, *direct_args)
    stream = current_cu_stream()

    b_runs_k_tiles = k // 128 if b_runs else 0
    key = (topk, mac, direct_write_home_rank is not None, evict_first_b, b_runs_k_tiles)
    compiled = _fc2_cache.get(key)
    if compiled is None:
        _check_sm100(a.device)
        gemm = Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel(
            sf_vec_size=SF_VEC_SIZE,
            mma_tiler_mn=_MMA_TILER_MN,
            cluster_shape_mn=_FC2_CLUSTER_MN,
            direct_write_home_rank=direct_write_home_rank is not None,
            evict_first_b=evict_first_b,
            b_runs_k_tiles=b_runs_k_tiles,
        )
        compiled = _fc2_cache[key] = cute.compile(
            gemm.wrapper,
            *ptrs,
            *dims,
            tile_size=_MMA_TILER_MN[0],
            scaling_vector_size=SF_VEC_SIZE,
            max_active_clusters=mac,
            stream=stream,
        )
    compiled(*ptrs, *dims, stream=stream)
