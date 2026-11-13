# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launchers for the vendored FlashInfer CuTeDSL NVFP4 MoE GEMMs.

``fc1`` / ``fc2`` replace FlashInfer's
``blockscaled_contiguous_gather_grouped_gemm_act_fusion`` and
``blockscaled_contiguous_grouped_gemm_finalize_fusion`` on the path used by
qwen4_mega_moe: NVFP4 A/B with E4M3 block scales (vector 16), SwiGLU and NVFP4
output for FC1, fused router-scale + bf16 scatter-reduce for FC2. Outputs are
caller-allocated. Kernels compile on first use of a tactic and launch on the
current torch stream, so calls are CUDA-graph capturable after warmup.
"""

import functools
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch

from vllm.logger import init_logger

from ..layout import NUM_RANKS
from .fc1_kernel import BlockScaledContiguousGatherGroupedGemmKernel
from .fc2_astat_kernel import Fc2AStationaryKernel
from .fc2_kernel import Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel
from .utils import make_ptr

logger = init_logger(__name__)

SF_VEC_SIZE = 16
_AB_DTYPE = cutlass.Float4E2M1FN
_SF_DTYPE = cutlass.Float8E4M3FN
_GMEM = cute.AddressSpace.gmem

# Values are (compiled kernel, set of validated (m, n, k, l) problem shapes).
_fc1_cache: dict[tuple, tuple[Any, set[tuple[int, ...]]]] = {}
_fc2_cache: dict[tuple, tuple[Any, set[tuple[int, ...]]]] = {}
_fc2_astat_cache: dict[tuple, Any] = {}


@functools.cache
def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@functools.cache
def _hw_max_active_clusters(cluster_size: int, device: torch.device) -> int:
    try:
        return cutlass.utils.HardwareInfo().get_max_active_clusters(cluster_size)
    except Exception as exc:
        # The DSL's hardware probe can fail in spawned subprocesses whose
        # driver context is not current; the SM count is a safe upper bound.
        logger.warning(
            "cutlass get_max_active_clusters failed (%s: %s); using sm_count.",
            type(exc).__name__,
            exc,
        )
        return _num_sms(device)


def _resolve_max_active_clusters(
    cluster_shape_mn: tuple[int, int],
    device: torch.device,
    max_active_clusters: int | None,
    sm_count: int | None,
) -> int:
    """Persistent grid size; scaled to ``sm_count`` like FlashInfer."""
    if max_active_clusters is not None:
        return max_active_clusters
    mac = _hw_max_active_clusters(cluster_shape_mn[0] * cluster_shape_mn[1], device)
    total = _num_sms(device)
    if sm_count is not None and sm_count < total:
        mac = max(1, mac * sm_count // total)
    return mac


def _check_sm100(device: torch.device) -> None:
    major, minor = torch.cuda.get_device_capability(device)
    if major != 10:
        raise ValueError(f"qwen4_mega_moe GEMMs require SM10x, got SM{major}{minor}")


def _stream() -> cuda.CUstream:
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
    mma_tiler_mn: tuple[int, int],
    cluster_shape_mn: tuple[int, int],
    raster_along_m: bool = False,
    vectorized_f32: bool = True,
    enable_pdl: bool = True,
    max_active_clusters: int | None = None,
    sm_count: int | None = None,
    stream_group: int = 0,
    stream_wait: tuple[int, int, int] = (0, 0, 0),
    pusher=None,
    push_args: tuple[int, int, int] = (0, 0, 0),
    prefetch_ids: torch.Tensor | None = None,
    evict_first_b: bool = False,
    prefetch_first_tiles: int = 0,
    zero_out: torch.Tensor | None = None,
    zero_quantum: int = 16384,
    sfa_warp: bool = False,
    sfa_ahead: int = 3,
    mcast_tiles: int = 0,
    early_acc_release: bool = False,
    prefetch_tables: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FC1: gather A rows, grouped NVFP4 GEMM, SwiGLU, NVFP4 output quant.

    Row ``r`` of the permuted output reads A row ``token_id_mapping[r] // topk``.
    Same semantics as FlashInfer's
    ``blockscaled_contiguous_gather_grouped_gemm_act_fusion`` with
    ``c_dtype="float4_e2m1fn", quantize_output=True``.

    Args:
        a: (orig_m, k // 2) packed NVFP4 activations (unpermuted).
        b: (num_experts, n, k // 2) packed NVFP4 weights, up/gate interleaved
            in groups of 64 rows; ``n = 2 * intermediate``.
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
        topk: Experts per token in ``token_id_mapping``.
        mma_tiler_mn: MMA tile (M, N).
        cluster_shape_mn: Cluster shape (M, N).
        raster_along_m: Raster persistent tiles along M.
        vectorized_f32: Use packed f32x2 epilogue math.
        enable_pdl: Launch with programmatic dependent launch.
        max_active_clusters: Persistent grid size; derived from the device
            (and ``sm_count``) when None.
        sm_count: SMs available to this kernel (e.g. a green context).
        stream_group: A rows arrive while FC1 runs: a tile of expert ``e``
            waits for groups ``<= e // stream_group`` (0 = rows are ready).
        stream_wait: ``(flags, counters, epoch)`` addresses: int32 flags
            ``[group][source]``, per-source counters and the epoch word; a
            source is ready once its flag or counter reaches epoch + 1.
        pusher: work run first by FC1's leading CTAs (see the kernel); tiles
            are then claimed dynamically.
        push_args: ``(peers, rank, tile_counter)`` for ``pusher``: peer
            pointer table, EP rank, int32 tile counter (zero at launch).
        prefetch_ids: int32 routing ids, complete when FC1 launches (the
            tile lists need not be): the B rows and scales of these experts
            are L2-prefetched before the grid dependency wait.
        evict_first_b: Load B and its scales with an L2 evict-first hint.
        prefetch_first_tiles: L2-prefetch the B rows and scales of each CTA's
            first this many persistent tiles before the grid dependency wait,
            taking M-tile ``m`` as expert ``m`` (the tile lists are not read).
        zero_out: Contiguous tensor (16 B aligned, a multiple of 16 B) the
            epilogue warps zero, ``zero_quantum`` bytes per CTA after every
            tile.
        zero_quantum: Bytes per CTA and tile for ``zero_out``.
        sfa_warp: One warp loads the A scales (16 B per row and K-tile)
            instead of 4 B LDGSTS per row and scale atom; K must be a multiple
            of 256.
        sfa_ahead: K-tiles the ``sfa_warp`` loads ahead.
        mcast_tiles: 2 or 4 (0: off): 128-row tiles on
            ``cluster_shape_mn=(mcast_tiles, 1)`` clusters that take
            consecutive tiles; CTAs whose tiles belong to one expert share
            each B stage by TMA multicast. The tiles past the last one of a
            cluster write rows that no one reads (``permuted_m`` a multiple
            of ``128 * mcast_tiles``).
        early_acc_release: With N-tile 256 the epilogue frees the overlapped
            accumulator after the first subtile pair it reads (on every
            other tile that is earlier than after column pair 0).
        prefetch_tables: ``(flag, epoch)`` addresses: ``prefetch_first_tiles``
            first waits until the int32 flag reaches the epoch word + 1 (the
            preceding kernel stores it once the tile lists are complete) and
            then prefetches the listed experts' tiles.

    Returns:
        ``(out, out_scale)``.

    """
    orig_m = a.shape[0]
    num_experts, n, b_k = b.shape
    k = a.shape[1] * 2
    permuted_m = token_id_mapping.shape[0]
    if b_k * 2 != k:
        raise ValueError(f"A and B logical K dimensions must match: {k} vs {b_k * 2}")
    if n % 128 != 0:
        raise ValueError(f"FC1 output dim n={n} must be a multiple of 128")
    if permuted_m % 128 != 0:
        raise ValueError(f"permuted_m={permuted_m} must be a multiple of 128")
    inter_size = n // 2
    sf_cols = -(-inter_size // (SF_VEC_SIZE * 4))
    out_scale_shape = (32, 4, permuted_m // 128, 4, sf_cols, 1)
    if tuple(out.shape) != (permuted_m, inter_size // 2):
        raise ValueError(
            f"out shape {tuple(out.shape)} != {(permuted_m, inter_size // 2)}"
        )
    if tuple(out_scale.shape) != out_scale_shape:
        raise ValueError(
            f"out_scale shape {tuple(out_scale.shape)} != {out_scale_shape}"
        )

    mma_tiler_mn = (mma_tiler_mn[0], mma_tiler_mn[1])
    cluster_shape_mn = (cluster_shape_mn[0], cluster_shape_mn[1])
    mac = _resolve_max_active_clusters(
        cluster_shape_mn, a.device, max_active_clusters, sm_count
    )
    key = (
        mma_tiler_mn,
        cluster_shape_mn,
        topk,
        vectorized_f32,
        raster_along_m,
        enable_pdl,
        mac,
        stream_group,
        None if pusher is None else pusher.key(),
        prefetch_ids is not None,
        evict_first_b,
        prefetch_first_tiles,
        0 if zero_out is None else zero_quantum,
        sfa_warp,
        sfa_ahead,
        mcast_tiles,
        early_acc_release,
        prefetch_tables is not None,
    )
    if mcast_tiles and (
        permuted_m % (128 * mcast_tiles)
        or tuple(cluster_shape_mn) != (mcast_tiles, 1)
        or mma_tiler_mn[0] != 128
    ):
        raise ValueError(
            f"mcast_tiles={mcast_tiles} needs 128-row tiles, cluster "
            f"({mcast_tiles}, 1) and permuted_m % {128 * mcast_tiles} == 0"
        )
    if sfa_warp and k % 256:
        raise ValueError(f"sfa_warp needs K divisible by 256, got {k}")
    if zero_out is not None and (
        zero_out.data_ptr() % 16 or zero_out.numel() * zero_out.element_size() % 16
    ):
        raise ValueError("zero_out must be 16 B aligned and a multiple of 16 B")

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
        cutlass.Int64(0 if prefetch_ids is None else prefetch_ids.data_ptr()),
        cutlass.Int32(0 if prefetch_ids is None else prefetch_ids.numel()),
        cutlass.Int64(b.data_ptr()),
        cutlass.Int64(b_scale.data_ptr()),
        cutlass.Int64(0 if zero_out is None else zero_out.data_ptr()),
        cutlass.Int64(
            0 if zero_out is None else zero_out.numel() * zero_out.element_size()
        ),
    )
    stream = _stream()

    shape = (permuted_m, n, k, num_experts)
    entry = _fc1_cache.get(key)
    if entry is None or shape not in entry[1]:
        if not BlockScaledContiguousGatherGroupedGemmKernel.can_implement(
            _AB_DTYPE,
            _AB_DTYPE,
            _SF_DTYPE,
            SF_VEC_SIZE,
            _AB_DTYPE,
            mma_tiler_mn,
            cluster_shape_mn,
            *shape,
            a_major="k",
            b_major="k",
            c_major="n",
            mcast_tiles=mcast_tiles,
        ):
            raise ValueError(
                f"Unsupported FC1 config: mma_tiler_mn={mma_tiler_mn}, "
                f"cluster_shape_mn={cluster_shape_mn}, (m, n, k, l)={shape}"
            )
        if entry is None:
            _check_sm100(a.device)
            gemm = BlockScaledContiguousGatherGroupedGemmKernel(
                sf_vec_size=SF_VEC_SIZE,
                mma_tiler_mn=mma_tiler_mn,
                cluster_shape_mn=cluster_shape_mn,
                vectorized_f32=vectorized_f32,
                topk=topk,
                raster_along_m=raster_along_m,
                enable_pdl=enable_pdl,
                stream_group=stream_group,
                stream_sources=NUM_RANKS,
                pusher=pusher,
                prefetch_ids=prefetch_ids is not None,
                evict_first_b=evict_first_b,
                prefetch_first_tiles=prefetch_first_tiles,
                zero_quantum=0 if zero_out is None else zero_quantum,
                sfa_warp_k=k if sfa_warp else 0,
                sfa_ahead=sfa_ahead,
                mcast_tiles=mcast_tiles,
                early_acc_release=early_acc_release,
                prefetch_tables=prefetch_tables is not None,
            )
            compiled = cute.compile(
                gemm.wrapper,
                *ptrs,
                *dims,
                tile_size=mma_tiler_mn[0],
                scaling_vector_size=SF_VEC_SIZE,
                max_active_clusters=mac,
                stream=stream,
            )
            entry = _fc1_cache[key] = (compiled, set())
        entry[1].add(shape)
    entry[0](*ptrs, *dims, stream=stream)
    return out, out_scale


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
    mma_tiler_mn: tuple[int, int],
    cluster_shape_mn: tuple[int, int],
    raster_along_m: bool = False,
    enable_pdl: bool = True,
    use_fused_finalize: bool = True,
    max_active_clusters: int | None = None,
    sm_count: int | None = None,
    direct_write_home_rank: tuple[int, tuple[int, int, int, int], int] | None = None,
    k_blocks: int = 4,
    prefetch_b: bool = False,
    evict_first_b: bool = False,
    prefetch_b_waves: int = 1,
) -> torch.Tensor:
    """FC2: grouped NVFP4 GEMM with fused finalize into token rows.

    Each valid permuted row ``r`` with ``e = permuted_idx_to_expanded_idx[r]``
    adds ``bf16(alpha[expert] * token_final_scales[e // topk, e % topk] * acc)``
    into ``out[e // topk]`` with bulk bf16 reduce-add (order is not fixed).
    Same semantics as FlashInfer's
    ``blockscaled_contiguous_grouped_gemm_finalize_fusion`` with NVFP4 A/B.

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
            sum, e.g. zeros). With ``use_fused_finalize=False``: (num_tokens *
            topk, n) bf16, valid expanded rows overwritten with
            ``bf16(alpha * acc)`` for a fixed-order reduction elsewhere.
        mma_tiler_mn: MMA tile (M, N).
        cluster_shape_mn: Cluster shape (M, N).
        raster_along_m: Raster persistent tiles along M.
        enable_pdl: Launch with programmatic dependent launch.
        use_fused_finalize: Scatter-reduce into token rows (default) or write
            unscaled-by-router expanded rows (deterministic mode).
        max_active_clusters: Persistent grid size; derived from the device
            (and ``sm_count``) when None.
        sm_count: SMs available to this kernel (e.g. a green context).
        direct_write_home_rank: ``(rlocal, dst_bases, rows_per_src)``: token
            rows ``r`` with int32 ``rlocal[r] == 1`` (a single contribution,
            so no reduction) are bulk-copied to ``dst_bases[r // rows_per_src]
            + (r % rows_per_src) * n * 2`` (e.g. a peer's combine slot)
            instead of being reduced into ``out``.
        k_blocks: MMA instructions per K-tile (4: K-tile 256, 2: K-tile 128
            with a deeper A/B pipeline).
        prefetch_b: L2-prefetch the B rows and scales of each CTA's first
            tile before the grid dependency wait (the tile lists must be
            complete when FC2 launches).
        evict_first_b: Load B and its scales with an L2 evict-first hint.
        prefetch_b_waves: Persistent tiles per CTA that ``prefetch_b`` covers.

    Returns:
        ``out``.

    """
    permuted_m = a.shape[0]
    num_experts, n, b_k = b.shape
    k = a.shape[1] * 2
    num_tokens, topk = token_final_scales.shape
    if b_k * 2 != k:
        raise ValueError(f"A and B logical K dimensions must match: {k} vs {b_k * 2}")
    if token_final_scales.dtype != torch.float32:
        raise TypeError("token_final_scales must be float32")
    out_rows = num_tokens if use_fused_finalize else num_tokens * topk
    if tuple(out.shape) != (out_rows, n):
        raise ValueError(f"out shape {tuple(out.shape)} != {(out_rows, n)}")
    if out.dtype != torch.bfloat16 or not out.is_contiguous():
        raise ValueError("out must be a contiguous bfloat16 tensor")

    mma_tiler_mn = (mma_tiler_mn[0], mma_tiler_mn[1])
    cluster_shape_mn = (cluster_shape_mn[0], cluster_shape_mn[1])
    mac = _resolve_max_active_clusters(
        cluster_shape_mn, a.device, max_active_clusters, sm_count
    )
    key = (
        mma_tiler_mn,
        cluster_shape_mn,
        topk,
        raster_along_m,
        enable_pdl,
        use_fused_finalize,
        mac,
        direct_write_home_rank is not None,
        k_blocks,
        prefetch_b,
        evict_first_b,
        prefetch_b_waves,
    )
    if direct_write_home_rank is not None and not use_fused_finalize:
        raise ValueError("direct_write_home_rank requires use_fused_finalize")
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
    stream = _stream()

    shape = (permuted_m, n, k, num_experts)
    entry = _fc2_cache.get(key)
    if entry is None or shape not in entry[1]:
        if not Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel.can_implement(
            _AB_DTYPE,
            _AB_DTYPE,
            _SF_DTYPE,
            SF_VEC_SIZE,
            cutlass.BFloat16,
            cutlass.Float32,
            mma_tiler_mn,
            cluster_shape_mn,
            *shape,
            a_major="k",
            b_major="k",
            out_major="n",
        ):
            raise ValueError(
                f"Unsupported FC2 config: mma_tiler_mn={mma_tiler_mn}, "
                f"cluster_shape_mn={cluster_shape_mn}, (m, n, k, l)={shape}"
            )
        if entry is None:
            _check_sm100(a.device)
            gemm = Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel(
                sf_vec_size=SF_VEC_SIZE,
                mma_tiler_mn=mma_tiler_mn,
                cluster_shape_mn=cluster_shape_mn,
                raster_along_m=raster_along_m,
                enable_pdl=enable_pdl,
                use_fused_finalize=use_fused_finalize,
                direct_write_home_rank=direct_write_home_rank is not None,
                k_blocks=k_blocks,
                prefetch_b=prefetch_b,
                evict_first_b=evict_first_b,
                prefetch_b_waves=prefetch_b_waves,
            )
            compiled = cute.compile(
                gemm.wrapper,
                *ptrs,
                *dims,
                tile_size=mma_tiler_mn[0],
                scaling_vector_size=SF_VEC_SIZE,
                max_active_clusters=mac,
                stream=stream,
            )
            entry = _fc2_cache[key] = (compiled, set())
        entry[1].add(shape)
    entry[0](*ptrs, *dims, stream=stream)
    return out


def fc2_astat(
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
    mma_tiler_mn: tuple[int, int],
    cluster_shape_mn: tuple[int, int],
    enable_pdl: bool = True,
    max_active_clusters: int | None = None,
    k_blocks: int = 2,
    a_stages: int = 0,
    b_stages: int = 0,
    evict_first: int = 0,
    red_warps: int = 0,
    red_groups: int = 1,
    direct_write_home_rank: tuple[int, tuple[int, ...], int] | None = None,
) -> torch.Tensor:
    """FC2 with fused finalize, A-stationary schedule.

    Same result as ``fc2`` with fused finalize, but each cluster keeps the A
    rows of an M tile in shared memory while it walks all N tiles of it (see
    ``fc2_astat_kernel``).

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
        out: (num_tokens, n) bf16, accumulated into.
        mma_tiler_mn: MMA tile (M, N).
        cluster_shape_mn: Cluster shape (M, N).
        enable_pdl: Launch with programmatic dependent launch.
        max_active_clusters: Persistent grid size; derived from the device
            when None.
        k_blocks: MMA instructions per K-tile.
        a_stages: K-tile slots of the A ring (0: K-tiles per M tile + 1).
        b_stages: B pipeline stages (0: what fits).
        evict_first: L2 evict-first loads: bit 0 B and its scales, bit 1 A
            and its scales.
        red_warps: Warps dedicated to the bulk reduces (0: the epilogue warps
            issue them). They take one column half of the output tile at a
            time while the epilogue warps convert the next half.
        red_groups: 2: half of the ``red_warps`` take column half 0, the
            other half column half 1, so both halves are reduced at once.
        direct_write_home_rank: See ``fc2``.

    Returns:
        ``out``.

    """
    permuted_m = a.shape[0]
    num_experts, n, b_k = b.shape
    k = a.shape[1] * 2
    num_tokens, topk = token_final_scales.shape
    if b_k * 2 != k:
        raise ValueError(f"A and B logical K dimensions must match: {k} vs {b_k * 2}")
    if token_final_scales.dtype != torch.float32:
        raise TypeError("token_final_scales must be float32")
    if tuple(out.shape) != (num_tokens, n):
        raise ValueError(f"out shape {tuple(out.shape)} != {(num_tokens, n)}")
    if out.dtype != torch.bfloat16 or not out.is_contiguous():
        raise ValueError("out must be a contiguous bfloat16 tensor")
    mma_tiler_mn = (mma_tiler_mn[0], mma_tiler_mn[1])
    cluster_shape_mn = (cluster_shape_mn[0], cluster_shape_mn[1])
    if not Fc2AStationaryKernel.can_implement(
        mma_tiler_mn, cluster_shape_mn, n, k, k_blocks
    ):
        raise ValueError(
            f"Unsupported A-stationary FC2 config: mma_tiler_mn={mma_tiler_mn}, "
            f"cluster_shape_mn={cluster_shape_mn}, n={n}, k={k}"
        )
    mac = _resolve_max_active_clusters(
        cluster_shape_mn, a.device, max_active_clusters, None
    )
    key = (
        mma_tiler_mn,
        cluster_shape_mn,
        n,
        k,
        enable_pdl,
        mac,
        k_blocks,
        a_stages,
        b_stages,
        evict_first,
        red_warps,
        red_groups,
        direct_write_home_rank is not None,
    )
    rlocal, bases, rows_per_src = direct_write_home_rank or (0, (0,) * 8, 1)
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
    dims = (
        cutlass.Int64(permuted_m),
        cutlass.Int64(num_experts),
        cutlass.Int64(num_tokens),
        cutlass.Int64(topk),
        cutlass.Int64(rlocal),
        *(cutlass.Int64(x) for x in bases),
        cutlass.Int32(rows_per_src),
    )
    stream = _stream()
    compiled = _fc2_astat_cache.get(key)
    if compiled is None:
        _check_sm100(a.device)
        gemm = Fc2AStationaryKernel(
            sf_vec_size=SF_VEC_SIZE,
            mma_tiler_mn=mma_tiler_mn,
            cluster_shape_mn=cluster_shape_mn,
            n=n,
            k=k,
            enable_pdl=enable_pdl,
            direct_write_home_rank=direct_write_home_rank is not None,
            k_blocks=k_blocks,
            a_stages=a_stages,
            b_stages=b_stages,
            evict_first=evict_first,
            red_warps=red_warps,
            red_groups=red_groups,
        )
        compiled = _fc2_astat_cache[key] = cute.compile(
            gemm.wrapper,
            *ptrs,
            *dims,
            tile_size=mma_tiler_mn[0],
            scaling_vector_size=SF_VEC_SIZE,
            max_active_clusters=mac,
            stream=stream,
        )
    compiled(*ptrs, *dims, stream=stream)
    return out
