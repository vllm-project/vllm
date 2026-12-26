# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse attention indexer on aiter's paged MXFP4 MQA-logits kernel.

gfx950 only. The kernel reads the preshuffled paged indexer K cache in place,
so no layer gathers K into a contiguous buffer, prefill included. Any model
whose indexer supplies the inputs `rocm_mxfp4_sparse_attn_indexer` documents
can run the dense path. DeepSeek-V4.1's two-level indexer adds to it: the
candidate source takes its block maxima from the same walk that writes its
logits, and the candidate consumers can walk the candidate pool instead of
the whole context: the pool is resolved once per step and shared by all of
them.
"""

import functools
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple

import torch

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
    apply_candidate_mask,
)
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel, kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.metadata import _token_request
from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
    _apply_candidate_mask_strided,
    _max_decode_logits_rows,
    exchange_shardq_topk,
    reserve_shardq_exchange,
)
from vllm.v1.attention.ops.rocm_mxfp4_indexer_q import (
    can_project_weights,
    q_rope_mxfp4_quant_project,
)
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerPrefillChunkMetadata,
    )
    from vllm.v1.attention.backends.mla.rocm_paged_mxfp4_indexer import (
        RocmMxfp4GatherLaunch,
        RocmMxfp4IndexerMetadata,
        RocmMxfp4NativeDecode,
        RocmMxfp4PrefillPlan,
    )

MXFP4_BLOCK_SIZE = 32


@functools.cache
def _aiter():
    """The aiter module with the paged MXFP4 MQA-logits launcher, its schedule
    and cache_format."""
    from aiter.ops.triton.attention import pa_mqa_logits_mxfp4

    return pa_mqa_logits_mxfp4


@functools.cache
def _aiter_topk() -> Callable[..., None]:
    """The aiter per-row top-k."""
    from aiter.ops.topk import top_k_per_row_decode

    return top_k_per_row_decode


class RocmPagedMxfp4CacheLayout(NamedTuple):
    """The byte order of an indexer K page, as the kernel reads it, and the
    shuffle pattern aiter's K cache op writes it with.

    A page is cut into runs of `n_per_tile` tokens. Inside a run, each token's
    packed values are split into `d_per_tile`-byte chunks along the head
    dimension, and the run stores chunk 0 of every token, then chunk 1, and so
    on: `[chunk, token, byte]`. Its e8m0 scales are stored as
    `[scale % scale_lanes, token, scale // scale_lanes]`.
    """

    n_per_tile: int
    d_per_tile: int
    scale_lanes: int


# The scale order the kernel reads: aiter's mode 1, a lane's scales innermost.
# cache_format does not report the order or the lane split yet.
_SCALE_ORDER = 1
_WAVE_SIZE = 64


@functools.cache
def rocm_paged_mxfp4_cache_layout(
    num_heads: int, head_dim: int, page_entries: int
) -> RocmPagedMxfp4CacheLayout:
    """The K page layout from aiter's `cache_format`, the only place vLLM
    reads it, so a change there cannot reach the writer unchecked.

    Raises:
        ValueError: aiter rejects the page size, or describes an order this
            layout cannot express.

    """
    fmt = _aiter().cache_format(num_heads, head_dim, page_entries)
    try:
        n_per_tile = int(fmt["n_per_tile"])
        d_per_tile = int(fmt["d_per_tile"])
        scale_order = fmt.get("scale_mode", _SCALE_ORDER)
        scale_lanes = int(fmt.get("scale_lanes", _WAVE_SIZE // n_per_tile))
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as e:
        raise ValueError(f"aiter's cache_format() returned {fmt!r}") from e
    if (
        scale_order != _SCALE_ORDER
        or min(n_per_tile, d_per_tile, scale_lanes) <= 0
        or page_entries % n_per_tile
        or (head_dim // 2) % d_per_tile
        or (head_dim // MXFP4_BLOCK_SIZE) % scale_lanes
    ):
        raise ValueError(
            f"aiter's cache_format() returned {fmt!r} for {num_heads} heads of "
            f"{head_dim} in {page_entries}-entry pages, a K page order "
            "RocmPagedMxfp4CacheLayout cannot express"
        )
    return RocmPagedMxfp4CacheLayout(n_per_tile, d_per_tile, scale_lanes)


@functools.cache
def _aiter_indexer_cache_ops() -> tuple[Callable[..., None], Callable[..., tuple]]:
    """The aiter indexer key writer and query quantizer."""
    from aiter.ops.triton.fusions.k_norm_rope_mxfp4_cache import (
        k_norm_rope_mxfp4_cache,
    )
    from aiter.ops.triton.rope.q_rope_mxfp4_quant import q_rope_mxfp4_quant

    return k_norm_rope_mxfp4_cache, q_rope_mxfp4_quant


def rocm_mxfp4_indexer_k_store(
    k_pre: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    rms_norm_weight: torch.Tensor,
    rms_norm_eps: float,
    k_cache: torch.Tensor,
    kv_slot_mapping: torch.Tensor,
    compress_ratio: int,
    use_fp4_cache: bool,
    *,
    num_heads: int,
) -> None:
    """`indexer_k_norm_rope_store` for the ROCm MXFP4 cache: aiter's cache op
    writes the key in the order its MQA-logits kernel reads with `num_heads`
    query heads."""
    assert use_fp4_cache, "the ROCm indexer cache op writes MXFP4 only"
    layout = rocm_paged_mxfp4_cache_layout(num_heads, k_pre.shape[1], k_cache.shape[1])
    k_norm_rope_mxfp4_cache, _ = _aiter_indexer_cache_ops()
    k_norm_rope_mxfp4_cache(
        k_pre,
        positions,
        cos_sin_cache,
        rms_norm_weight,
        rms_norm_eps,
        k_cache,
        kv_slot_mapping,
        compress_ratio,
        shuffle=layout,
    )


ROCM_MXFP4_Q_PROJECT_MAX_ROWS = 128


def rocm_mxfp4_indexer_q_projects_weights(
    hidden_states: torch.Tensor, weights_proj: torch.Tensor
) -> bool:
    return (
        not envs.VLLM_BATCH_INVARIANT
        and hidden_states.shape[0] <= ROCM_MXFP4_Q_PROJECT_MAX_ROWS
        and can_project_weights(hidden_states, weights_proj, weights_proj.shape[0])
    )


def rocm_mxfp4_indexer_q_quant(
    positions: torch.Tensor,
    index_q: torch.Tensor,
    index_q_cos_sin_cache: torch.Tensor,
    index_weights: torch.Tensor | None,
    index_weights_softmax_scale: float,
    index_weights_head_scale: float,
    use_fp4: bool = True,
    weights_out_dtype: torch.dtype = torch.float32,
    *,
    hidden_states: torch.Tensor | None = None,
    weights_proj: torch.Tensor | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """`fused_indexer_q_rope_quant` for the ROCm MXFP4 indexer, on aiter's op:
    ((packed [T, H, D // 2], e8m0 as one int32 per head [T, H]), fp32
    weights)."""
    assert use_fp4 and weights_out_dtype == torch.float32, (
        "the ROCm indexer quantizes Q to MXFP4 and scores with fp32 weights"
    )
    if index_weights is None:
        assert hidden_states is not None and weights_proj is not None
        q_packed, q_scale, weights_out = q_rope_mxfp4_quant_project(
            index_q,
            positions,
            index_q_cos_sin_cache,
            hidden_states,
            weights_proj,
            index_weights_softmax_scale * index_weights_head_scale,
        )
    else:
        _, q_rope_mxfp4_quant = _aiter_indexer_cache_ops()
        q_packed, q_scale, weights_out = q_rope_mxfp4_quant(
            index_q,
            positions,
            index_q_cos_sin_cache,
            index_weights,
            index_weights_softmax_scale * index_weights_head_scale,
        )
    return (q_packed, q_scale.view(torch.int32).squeeze(-1)), weights_out


def rocm_mxfp4_decode_schedule_words(
    num_heads: int, head_dim: int, page_entries: int, next_n: int = 1
) -> int:
    """int32 words of the largest schedule a decode step can build, flattened or
    not. The slice cap can take it past target_wgs, up to SCHED_SLOT_CAP."""
    words = 4 * _aiter().SCHED_SLOT_CAP
    for rows in {1, next_n}:
        config = _aiter().select_config(num_heads, head_dim, rows, page_entries)
        words = max(words, 4 * config["target_wgs"])
    return words


def build_rocm_mxfp4_decode_schedule(
    row_lens: torch.Tensor,
    num_heads: int,
    head_dim: int,
    page_entries: int,
    out: torch.Tensor,
    logits_width: int,
    native: "RocmMxfp4NativeDecode | None" = None,
) -> torch.Tensor | None:
    """Work descriptors that even out a decode step, or None where the static
    grid already fills the machine. Depends only on the rows' lengths, the
    cache geometry and the logits width, so one serves every layer of a group.
    The width sizes the slices, capped the way the static grid caps them."""
    if native is None:
        return _aiter().build_schedule(
            row_lens,
            1,
            num_heads,
            head_dim,
            page_entries,
            out=out,
            max_model_len=logits_width,
        )
    return _aiter().build_schedule(
        native.context_lens,
        native.next_n,
        num_heads,
        head_dim,
        page_entries,
        out=out,
        row_ends=row_lens,
        max_model_len=logits_width,
    )


class RocmMxfp4DecodeRowsKernel(
    VllmTritonJitKernel["RocmMxfp4DecodeRowsKernel.CompileKey"]
):
    TAIL_BLOCK = 256

    @dataclass(frozen=True, slots=True)
    class CompileKey:
        compress_ratio: int
        block_cols: int

    @staticmethod
    @triton.jit(
        do_not_specialize=[
            "num_reqs",
            "num_rows",
            "capacity",
            "num_ctx_reqs",
            "candidate_block",
            "block_table_stride",
            "row_block_table_stride",
        ]
    )
    def kernel(
        query_start_loc_ptr,
        seq_lens_ptr,
        block_table_ptr,
        row_lens_ptr,
        row_block_table_ptr,
        decode_lens_ptr,
        per_req_lens_ptr,
        context_lens_ptr,
        block_ends_ptr,
        num_reqs,
        num_rows,
        capacity,
        num_ctx_reqs,
        candidate_block,
        block_table_stride,
        row_block_table_stride,
        COMPRESS_RATIO: tl.constexpr,
        BLOCK_COLS: tl.constexpr,
        TAIL_BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid < num_rows:
            req = _token_request(
                query_start_loc_ptr, tl.full((1,), pid, tl.int32), num_reqs
            )
            req = tl.sum(req, 0)
            valid = pid < tl.load(query_start_loc_ptr + num_reqs)
            start = tl.load(query_start_loc_ptr + req)
            end = tl.load(query_start_loc_ptr + req + 1)
            seq_len = tl.load(seq_lens_ptr + req)
            length = tl.maximum(seq_len - (end - start) + pid - start + 1, 0)
            length = tl.where(valid, length, 0) // COMPRESS_RATIO
            tl.store(row_lens_ptr + pid, length)
            tl.store(decode_lens_ptr + pid, 1)
            if candidate_block > 0:
                ends = (length + candidate_block - 1) // candidate_block
                tl.store(block_ends_ptr + pid, ends)
            cols = tl.arange(0, triton.next_power_of_2(BLOCK_COLS))
            blocks = tl.load(
                block_table_ptr + req.to(tl.int64) * block_table_stride + cols,
                valid & (cols < BLOCK_COLS),
                other=0,
            )
            tl.store(
                row_block_table_ptr + pid.to(tl.int64) * row_block_table_stride + cols,
                blocks,
                cols < BLOCK_COLS,
            )
        else:
            tail = num_rows + (pid - num_rows) * TAIL_BLOCK + tl.arange(0, TAIL_BLOCK)
            tl.store(row_lens_ptr + tail, 0, tail < capacity)
        if pid < num_reqs:
            query_len = tl.load(query_start_loc_ptr + pid + 1) - tl.load(
                query_start_loc_ptr + pid
            )
            tl.store(per_req_lens_ptr + pid, query_len)
        if pid < num_ctx_reqs:
            context_len = tl.load(seq_lens_ptr + pid) // COMPRESS_RATIO
            tl.store(context_lens_ptr + pid, context_len)

    def dispatch(self, *, compress_ratio: int, block_cols: int) -> CompileKey:
        return self.CompileKey(compress_ratio=compress_ratio, block_cols=block_cols)

    def get_warmup_keys(
        self, *, compress_ratio: int, block_cols: int
    ) -> list[CompileKey]:
        return [self.dispatch(compress_ratio=compress_ratio, block_cols=block_cols)]

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        int32_ptr = TritonWarmupTensor(torch.int32)
        block_table = TritonWarmupTensor(torch.int32, shape=(1, compile_key.block_cols))
        return dict(
            query_start_loc=int32_ptr,
            seq_lens=int32_ptr,
            block_table=block_table,
            row_lens=int32_ptr,
            row_block_table=block_table,
            decode_lens=int32_ptr,
            per_req_lens=int32_ptr,
            context_lens=int32_ptr,
            block_ends=int32_ptr,
            num_reqs=1,
            num_rows=1,
            num_ctx_reqs=1,
            candidate_block=0,
            compress_ratio=compile_key.compress_ratio,
        )

    @kernel_launcher
    def __call__(
        self,
        query_start_loc: torch.Tensor,
        seq_lens: torch.Tensor,
        block_table: torch.Tensor,
        row_lens: torch.Tensor,
        row_block_table: torch.Tensor,
        decode_lens: torch.Tensor,
        per_req_lens: torch.Tensor,
        context_lens: torch.Tensor,
        block_ends: torch.Tensor,
        num_reqs: int,
        num_rows: int,
        num_ctx_reqs: int,
        candidate_block: int,
        compress_ratio: int,
    ) -> LaunchSpec:
        capacity = row_lens.shape[0]
        tail = num_rows + triton.cdiv(capacity - num_rows, self.TAIL_BLOCK)
        return (max(tail, num_ctx_reqs),), dict(
            capacity=capacity,
            block_table_stride=block_table.stride(0),
            row_block_table_stride=row_block_table.stride(0),
            COMPRESS_RATIO=compress_ratio,
            BLOCK_COLS=block_table.shape[1],
            TAIL_BLOCK=self.TAIL_BLOCK,
            num_warps=4,
        )


_ROCM_MXFP4_DECODE_ROWS_KERNEL = RocmMxfp4DecodeRowsKernel()


def _kv_view(kv_cache: torch.Tensor, head_dim: int) -> torch.Tensor:
    """The indexer cache as [pages, entries, 1, bytes]. The page stride is the
    block-major pool's, not the page's own size."""
    num_pages, entries, width = kv_cache.shape
    assert kv_cache.dtype == torch.uint8
    assert width == head_dim // 2 + head_dim // MXFP4_BLOCK_SIZE, width
    return torch.as_strided(
        kv_cache, (num_pages, entries, 1, width), (kv_cache.stride(0), width, width, 1)
    )


def rocm_mxfp4_consumer_rows(num_candidate_cols: int) -> int:
    """Query rows per candidate-consumer launch. Its logits are [rows, pool]
    fp32 whatever the context, so the logits budget alone sizes it."""
    budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
    return max(1, budget // (4 * num_candidate_cols))


def _warmup_row_counts(
    num_heads: int, head_dim: int, page_entries: int, max_rows: int
) -> list[int]:
    """The smallest row count of each launch config aiter plans, up to
    `max_rows` rows a sequence."""
    first: dict[tuple, int] = {}
    for rows in range(1, max_rows + 1):
        cfg = _aiter().select_config(num_heads, head_dim, rows, page_entries, 1, False)
        # The kernel only sees whether row_blocks exceeds one.
        cfg["row_blocks"] = min(cfg["row_blocks"], 2)
        first.setdefault(tuple(sorted(cfg.items())), rows)
    return sorted(first.values())


def warmup_rocm_mxfp4_indexer_logits(
    kv_cache: torch.Tensor,
    num_heads: int,
    head_dim: int,
    block_table_width: int,
    max_rows: int,
    logits_width: int,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    num_candidate_cols: int = 0,
) -> None:
    """Compile the MQA-logits launches one indexer layer's prefill can make:
    each launch config's smallest row count on a short and a long context,
    plus the candidate gathers of a consumer (`num_candidate_cols`). Reads
    page 0 of `kv_cache`; writes only its own outputs.
    """
    pa = _aiter()
    kv = _kv_view(kv_cache, head_dim)
    page_entries = kv.shape[1]
    device = kv.device
    budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
    row_counts = _warmup_row_counts(num_heads, head_dim, page_entries, max_rows)
    # The kernel specializes on the block table pointer's 16-byte alignment,
    # which a launch starting at an odd row may lack.
    rows_table = torch.zeros((2, block_table_width), dtype=torch.int32, device=device)
    block_tables = [rows_table[:1]]
    if block_table_width % 4:
        block_tables.append(rows_table[1:])

    def inputs(rows: int, width: int):
        q = torch.zeros(
            (rows, num_heads, head_dim // 2), dtype=torch.uint8, device=device
        )
        q_scale = torch.full(
            (rows, num_heads, head_dim // MXFP4_BLOCK_SIZE),
            127,
            dtype=torch.uint8,
            device=device,
        )
        weights = torch.zeros((rows, num_heads), dtype=torch.float32, device=device)
        context = torch.full((1,), width, dtype=torch.int32, device=device)
        row_ends = torch.full((rows,), width, dtype=torch.int32, device=device)
        return q, q_scale, weights, context, row_ends

    dense = []
    for rows in row_counts:
        cfg = pa.select_config(num_heads, head_dim, rows, page_entries, 1, False)
        # Long enough that the walk splits.
        split = 2 * cfg["max_tiles_per_split"] * cfg["block_kv"]
        long = min(logits_width, split, budget // (4 * rows))
        dense += [(rows, page_entries), (rows, long)]
    gathers = []
    if num_candidate_cols:
        most = min(max_rows, rocm_mxfp4_consumer_rows(num_candidate_cols))
        # Past the machine's workgroups a gather stops splitting.
        cfg = pa.select_config(num_heads, head_dim, most, page_entries, 1, False)
        most = min(most, cfg["target_wgs"])
        gathers = sorted({n for n in row_counts if n < most} | {most})

    for block_table in block_tables:
        for rows, width in dense:
            q, q_scale, weights, context, row_ends = inputs(rows, width)
            scores = {}
            if candidate_write:
                scores = dict(
                    calc_block_scores=True,
                    block_scores=q.new_empty(
                        (rows, triton.cdiv(width, candidate_block_size)),
                        dtype=torch.float32,
                    ),
                    candidate_block_size=candidate_block_size,
                )
            pa.paged_mxfp4_mqa_logits(
                q,
                q_scale,
                kv,
                weights,
                context,
                block_table,
                width,
                out_logits=q.new_empty((rows, width), dtype=torch.float32),
                clean_logits=False,
                row_ends=row_ends,
                query_start_loc=torch.tensor(
                    [0, rows], dtype=torch.int32, device=device
                ),
                **scores,
            )
        for rows in gathers:
            q, q_scale, weights, context, row_ends = inputs(rows, num_candidate_cols)
            gather, slot_ends = pa.build_candidate_gather(
                torch.zeros(
                    (rows, num_candidate_cols // candidate_block_size),
                    dtype=torch.int32,
                    device=device,
                ),
                row_ends,
                block_table.expand(rows, -1),
                kv,
                num_heads,
                head_dim,
                candidate_block_size,
            )
            pa.paged_mxfp4_mqa_logits(
                q.view(1, rows, *q.shape[1:]),
                q_scale.view(1, rows, *q_scale.shape[1:]),
                kv,
                weights,
                context,
                block_table,
                num_candidate_cols,
                out_logits=q.new_empty((rows, num_candidate_cols), dtype=torch.float32),
                clean_logits=False,
                row_ends=slot_ends,
                use_gather=True,
                candidates=gather,
            )


def reserve_rocm_mxfp4_indexer_workspace(
    hidden_states: torch.Tensor,
    logits_width: int,
    candidate_block_size: int = 0,
    gather_block_size: int = 0,
    num_candidate_cols: int = 0,
) -> None:
    """Profiling run: claim the decode logits workspace and the peak prefill
    logits, block scores included when the layer writes them, candidate lists
    when it gathers."""
    rows = _max_decode_logits_rows(hidden_states.shape[0])
    specs = [((rows, logits_width), torch.float32)]
    budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
    if candidate_block_size:
        nblocks = triton.cdiv(logits_width, candidate_block_size)
        specs.append(((rows, nblocks), torch.float32))
        budget += budget // candidate_block_size
    if gather_block_size:
        # aiter allocates the candidate lists: each gathered row, 8 B per
        # candidate block (int32 slot and position). The first consumer builds
        # them and they live until the step ends, across the later layers, so
        # one reservation is held for the rest of the forward.
        held = get_forward_context().additional_kwargs
        if "rocm_mxfp4_candidate_lists" not in held:
            held["rocm_mxfp4_candidate_lists"] = torch.empty(
                hidden_states.shape[0] * (num_candidate_cols // gather_block_size) * 8,
                dtype=torch.uint8,
                device=hidden_states.device,
            )
    current_workspace_manager().get_simultaneous(*specs)
    torch.empty(budget, dtype=torch.uint8, device=hidden_states.device)


def _vllm_topk(rows: int, k: int) -> bool:
    return rows < 128 and k < 2048


def _topk(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    out: torch.Tensor,
    k: int,
    step_rows: int | None = None,
) -> None:
    """Top-k over each row's [0, lengths[row]); -1 pads rows shorter than k.

    aiter's kernel is faster on the candidate top-k and from 128 rows on; below
    that, a wide decode step is faster on vLLM's. Shape alone decides, so a FULL
    graph replays the same choice at every context length. `step_rows` is the
    decode step's row count when `logits` holds a TP rank's slice of it, so the
    slice runs the kernel the whole step would.
    """
    rows, width = logits.shape
    if rows == 0:
        return
    kernel_rows = rows if step_rows is None else step_rows
    if width >= k and not _vllm_topk(kernel_rows, k):
        _aiter_topk()(
            logits,
            1,
            lengths.reshape(-1),
            out,
            rows,
            logits.stride(0),
            logits.stride(1),
            k=k,
        )
    else:
        torch.ops._C.top_k_per_row_decode(
            logits, 1, lengths, out, rows, logits.stride(0), logits.stride(1), k
        )


class RocmMxfp4TopKKernel(VllmJitKernel["RocmMxfp4TopKKernel.CompileKey"]):
    """Warm aiter's top-k on the shapes a prefill chunk hands `_topk`.

    aiter builds a kernel per class of row width and row count on first use.
    Decode runs at the layer's full width, which the dummy runs and graph
    capture reach, but a prefill chunk's width follows its context. Rows and
    widths double from the smallest the aiter path takes up to the largest a
    chunk can have, so every point where aiter's choice changes lies between
    two warmed shapes.
    """

    @dataclass(frozen=True)
    class CompileKey:
        k: int
        rows: int
        width: int

    def get_warmup_keys(  # type: ignore[override]
        self, *, k: int, max_width: int, max_rows: int
    ) -> list[CompileKey]:
        budget = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024

        def doubling(lo: int, hi: int) -> list[int]:
            if hi < lo:
                return []
            values = []
            while lo < hi:
                values.append(lo)
                lo *= 2
            return [*values, hi]

        return [
            self.CompileKey(k, rows, width)
            for rows in doubling(1, max_rows)
            if not _vllm_topk(rows, k)
            for width in doubling(k, max_width)
            if 4 * rows * width <= budget
        ]

    def compile(self, compile_key: CompileKey) -> None:
        k, rows, width = compile_key.k, compile_key.rows, compile_key.width
        device = torch.device(current_platform.device_type)
        logits = torch.zeros((rows, width), dtype=torch.float32, device=device)
        lengths = torch.full((rows,), width, dtype=torch.int32, device=device)
        out = torch.empty((rows, k), dtype=torch.int32, device=device)
        _topk(logits, lengths, out, k)
        self._compiled_cache[compile_key] = True


_ROCM_MXFP4_TOPK_KERNEL = RocmMxfp4TopKKernel()


@triton.jit
def _remap_compact_topk_kernel(
    idx_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    PADDED_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, PADDED_K)
    live = cols < K
    slot = tl.load(idx_ptr + row * idx_stride + cols, mask=live, other=-1)
    hit = slot >= 0
    slot = tl.where(hit, slot, 0)
    start = tl.load(
        pos_ptr + row * pos_stride + slot // BLOCK, mask=live & hit, other=0
    )
    tl.store(
        idx_ptr + row * idx_stride + cols,
        tl.where(hit, start + slot % BLOCK, -1).to(tl.int32),
        mask=live,
    )


def _remap_compact_topk(
    indices: torch.Tensor, positions: torch.Tensor, block: int
) -> None:
    """Candidate slots to context positions, in place: slot j sits in pool
    block j // block, which starts at positions[j // block]."""
    rows, k = indices.shape
    if rows == 0:
        return
    _remap_compact_topk_kernel[(rows,)](
        indices,
        indices.stride(0),
        positions,
        positions.stride(0),
        K=k,
        BLOCK=block,
        PADDED_K=triton.next_power_of_2(k),
        num_warps=4,
    )


def _compact_topk(
    compact: torch.Tensor,
    slot_ends: torch.Tensor,
    out: torch.Tensor,
    positions: torch.Tensor,
    block: int,
    step_rows: int | None = None,
) -> None:
    rows, k = out.shape
    kernel_rows = rows if step_rows is None else step_rows
    if k == 512 and _vllm_topk(kernel_rows, k):
        torch.ops._C.top_k_per_row_decode_remap(
            compact, slot_ends, out, positions, block
        )
        return
    _topk(compact, slot_ends, out, k, step_rows)
    _remap_compact_topk(out, positions, block)


@dataclass(slots=True)
class _Layer:
    """One indexer layer's inputs and outputs for this step."""

    metadata: "RocmMxfp4IndexerMetadata"
    kv: torch.Tensor
    q: torch.Tensor
    q_scale: torch.Tensor
    weights: torch.Tensor
    topk_buffer: torch.Tensor
    topk_tokens: int
    compress_ratio: int
    candidates: torch.Tensor | None
    block: int
    full_graph: bool

    @property
    def num_heads(self) -> int:
        return self.q.shape[1]

    @property
    def head_dim(self) -> int:
        return self.q.shape[2] * 2

    def rows(self, lo: int, hi: int, seqs: int = 1) -> tuple[torch.Tensor, ...]:
        """Q, its scales and the weights of token rows [lo, hi), as `seqs`
        sequences of next_n rows each."""
        return (
            self.q[lo:hi].view(seqs, -1, *self.q.shape[1:]),
            self.q_scale[lo:hi].view(seqs, -1, *self.q_scale.shape[1:]),
            self.weights[lo:hi],
        )

    def decode_rows(self, n: int) -> tuple[torch.Tensor, ...]:
        """The first n token rows, one sequence each."""
        return (
            self.q[:n].unsqueeze(1),
            self.q_scale[:n].unsqueeze(1),
            self.weights[:n],
        )


def _layer(
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q_values: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    topk_indices_buffer: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    compress_ratio: int,
    candidate_blocks: torch.Tensor | None,
    candidate_block_size: int,
) -> _Layer:
    from vllm.v1.attention.backends.mla.rocm_paged_mxfp4_indexer import (
        RocmMxfp4IndexerMetadata,
    )

    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    assert isinstance(attn_metadata, dict)
    metadata = attn_metadata[k_cache_prefix]
    assert isinstance(metadata, RocmMxfp4IndexerMetadata), (
        "the ROCm MXFP4 indexer needs RocmMxfp4IndexerMetadataBuilder metadata"
    )
    kv = _kv_view(kv_cache, head_dim)
    num_heads = q_values.shape[1]
    # Under ShardQ the prefill chunks index the shardq_gather_indices tokens,
    # which begin with the decode rows.
    prefill = metadata.prefill
    if prefill is not None and (indices := prefill.shardq_gather_indices) is not None:
        q_values, q_scale, weights = (t[indices] for t in (q_values, q_scale, weights))
    return _Layer(
        metadata=metadata,
        kv=kv,
        q=q_values,
        # The fused Q kernel returns one int32 per head; the kernel reads the
        # four ue8m0 bytes behind it.
        q_scale=q_scale.view(torch.uint8).view(q_scale.shape[0], num_heads, -1),
        weights=weights,
        topk_buffer=topk_indices_buffer,
        topk_tokens=topk_tokens,
        compress_ratio=compress_ratio,
        candidates=candidate_blocks,
        block=candidate_block_size,
        full_graph=forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL,
    )


def _fill_topk_rows(layer: _Layer, num_tokens: int) -> None:
    lengths = layer.metadata.decode_row_lens
    start = 0
    if lengths is not None:
        start = _decode_step_rows(layer.metadata, lengths.shape[0])
    if start < num_tokens:
        layer.topk_buffer[start:num_tokens] = -1


def _block_scores(layer: _Layer, scores: torch.Tensor | None) -> dict:
    if scores is None:
        return {}
    return dict(
        calc_block_scores=True, block_scores=scores, candidate_block_size=layer.block
    )


def _dense_prefill(
    layer: _Layer,
    chunk: "DeepseekV32IndexerPrefillChunkMetadata",
    plan: "RocmMxfp4PrefillPlan",
    candidate_write: bool,
) -> None:
    pa = _aiter()
    t0, t1 = chunk.token_start, chunk.token_end
    logits = layer.q.new_empty((t1 - t0, plan.width), dtype=torch.float32)
    scores = None
    if candidate_write:
        nblocks = triton.cdiv(plan.width, layer.block)
        scores = layer.q.new_empty((t1 - t0, nblocks), dtype=torch.float32)
    # One launch for the chunk: the kernel finds each row's request from
    # query_start_loc on its own grid.
    pa.paged_mxfp4_mqa_logits(
        layer.q[t0:t1],
        layer.q_scale[t0:t1],
        layer.kv,
        layer.weights[t0:t1],
        plan.context_lens,
        chunk.block_table,
        plan.width,
        out_logits=logits,
        clean_logits=False,
        row_ends=plan.row_ends,
        query_start_loc=plan.query_start_loc,
        **_block_scores(layer, scores),
    )
    candidates = None if layer.candidates is None else layer.candidates[t0:t1]
    if scores is not None:
        assert candidates is not None and plan.block_ends is not None
        _topk(scores, plan.block_ends, candidates, candidates.shape[1])
    elif candidates is not None:
        apply_candidate_mask(logits, None, plan.row_ends, candidates, layer.block)
    _topk(
        logits,
        plan.row_ends,
        layer.topk_buffer[t0:t1, : layer.topk_tokens],
        layer.topk_tokens,
    )


def _dense_decode(layer: _Layer, logits_width: int, candidate_write: bool) -> None:
    metadata = layer.metadata
    lengths = metadata.decode_row_lens
    assert metadata.decode is not None and lengths is not None
    rows = lengths.shape[0]
    if rows == 0:
        return
    specs = [((rows, logits_width), torch.float32)]
    if candidate_write:
        specs.append(((rows, triton.cdiv(logits_width, layer.block)), torch.float32))
    logits, *scores = current_workspace_manager().get_simultaneous(*specs)
    native = metadata.decode_native
    if native is not None:
        # A request's next_n rows go in as one sequence, so a workgroup walks
        # each KV tile once for all of them.
        q, q_scale, weights = layer.rows(0, rows, native.context_lens.shape[0])
        context_lens, block_table, row_ends = (
            native.context_lens,
            native.block_table,
            lengths,
        )
    else:
        q, q_scale, weights = layer.decode_rows(rows)
        context_lens, block_table, row_ends = lengths, metadata.decode.block_table, None
        assert block_table.shape[0] == rows, "one block-table row per query row"
    _aiter().paged_mxfp4_mqa_logits(
        q,
        q_scale,
        layer.kv,
        weights,
        context_lens,
        block_table,
        logits_width,
        out_logits=logits,
        clean_logits=False,
        row_ends=row_ends,
        schedule=metadata.decode_schedule,
        **_block_scores(layer, scores[0] if scores else None),
    )
    candidates = None if layer.candidates is None else layer.candidates[:rows]
    if scores:
        assert candidates is not None and metadata.decode_block_ends is not None
        _topk(scores[0], metadata.decode_block_ends, candidates, candidates.shape[1])
    elif candidates is not None:
        _apply_candidate_mask_strided(logits, None, lengths, candidates, layer.block)
    _topk(
        logits,
        lengths,
        layer.topk_buffer[:rows, : layer.topk_tokens],
        layer.topk_tokens,
        _decode_step_rows(metadata, rows),
    )


def _gather_prefill(
    layer: _Layer, launch: "RocmMxfp4GatherLaunch", num_cols: int
) -> None:
    pa = _aiter()
    assert layer.candidates is not None
    t0, t1 = launch.token_start, launch.token_end
    if launch.pool is None:
        launch.pool = pa.build_candidate_gather(
            layer.candidates[t0:t1],
            launch.row_ends,
            launch.block_table.expand(t1 - t0, -1),
            layer.kv,
            layer.num_heads,
            layer.head_dim,
            layer.block,
        )
    gather, slot_ends = launch.pool
    compact = layer.q.new_empty((t1 - t0, num_cols), dtype=torch.float32)
    q, q_scale, weights = layer.rows(t0, t1)
    pa.paged_mxfp4_mqa_logits(
        q,
        q_scale,
        layer.kv,
        weights,
        launch.context_len,
        launch.block_table,
        num_cols,
        out_logits=compact,
        clean_logits=False,
        row_ends=slot_ends,
        use_gather=True,
        candidates=gather,
    )
    out = layer.topk_buffer[t0:t1, : layer.topk_tokens]
    _compact_topk(compact, slot_ends, out, gather["positions"], layer.block)


def _gather_decode(layer: _Layer, num_cols: int) -> None:
    pa = _aiter()
    assert layer.candidates is not None
    metadata = layer.metadata
    lengths = metadata.decode_row_lens
    assert metadata.decode is not None and lengths is not None
    block_table = metadata.decode.block_table
    rows = lengths.shape[0]
    if rows == 0:
        return
    if metadata.decode_gather is None:
        metadata.decode_gather = pa.build_candidate_gather(
            layer.candidates[:rows],
            lengths,
            block_table,
            layer.kv,
            layer.num_heads,
            layer.head_dim,
            layer.block,
        )
    gather, slot_ends = metadata.decode_gather
    (compact,) = current_workspace_manager().get_simultaneous(
        ((rows, num_cols), torch.float32)
    )
    q, q_scale, weights = layer.decode_rows(rows)
    pa.paged_mxfp4_mqa_logits(
        q,
        q_scale,
        layer.kv,
        weights,
        lengths,
        block_table,
        num_cols,
        out_logits=compact,
        clean_logits=False,
        row_ends=slot_ends,
        use_gather=True,
        candidates=gather,
    )
    out = layer.topk_buffer[:rows, : layer.topk_tokens]
    _compact_topk(
        compact,
        slot_ends,
        out,
        gather["positions"],
        layer.block,
        _decode_step_rows(metadata, rows),
    )


def _decode_step_rows(metadata: "RocmMxfp4IndexerMetadata", rows: int) -> int:
    shard = metadata.decode_shard
    return rows if shard is None else shard.num_rows


def _decode_rank_rows(layer: _Layer) -> _Layer:
    shard = layer.metadata.decode_shard
    if shard is None:
        return layer
    lo = shard.start
    return replace(
        layer,
        q=layer.q[lo:],
        q_scale=layer.q_scale[lo:],
        weights=layer.weights[lo:],
        topk_buffer=layer.topk_buffer[lo:],
        candidates=None if layer.candidates is None else layer.candidates[lo:],
    )


def _exchange_decode_rows(layer: _Layer) -> None:
    shard = layer.metadata.decode_shard
    if shard is None:
        return
    width = layer.topk_tokens
    local = layer.topk_buffer[shard.start : shard.start + shard.span, :width]
    gathered = get_tp_group().all_gather(local.contiguous().view(torch.float32), 0)
    layer.topk_buffer[: shard.num_rows, :width] = gathered.view(torch.int32)[
        : shard.num_rows
    ]


@eager_break_during_capture
def rocm_mxfp4_sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q_values: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    topk_indices_buffer: torch.Tensor,
    compress_ratio: int = 1,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    skip_decode: bool = False,
) -> torch.Tensor:
    """Dense indexer: every layer that scores the whole context, the
    candidate source included. With `candidate_blocks` and not
    `candidate_write` the scores are masked to the pool first, as the
    shared path does.

    The model supplies `q_values` [T, H, D // 2] packed e2m1, `q_scale`
    holding each head's D // 32 ue8m0 bytes (one int32 per head at D = 128),
    fp32 `weights` with the softmax and head scales folded in, and
    `kv_cache` pages in `rocm_paged_mxfp4_cache_layout` order for H heads.
    """
    if not isinstance(get_forward_context().attn_metadata, dict):
        reserve_rocm_mxfp4_indexer_workspace(
            hidden_states,
            max_model_len,
            candidate_block_size if candidate_write else 0,
        )
        reserve_shardq_exchange(
            k_cache_prefix, q_values, q_scale, weights, topk_indices_buffer
        )
        return topk_indices_buffer
    layer = _layer(
        k_cache_prefix,
        kv_cache,
        q_values,
        q_scale,
        weights,
        topk_indices_buffer,
        topk_tokens,
        head_dim,
        compress_ratio,
        candidate_blocks,
        candidate_block_size,
    )
    metadata = layer.metadata
    _fill_topk_rows(layer, hidden_states.shape[0])
    if metadata.prefill is not None:
        for chunk, plan in zip(metadata.prefill.chunks, metadata.prefill_plans):
            _dense_prefill(layer, chunk, plan, candidate_write)
        exchange_shardq_topk(
            k_cache_prefix, metadata.prefill, topk_indices_buffer, topk_tokens
        )
    if metadata.decode is not None and not skip_decode:
        _dense_decode(_decode_rank_rows(layer), max_model_len, candidate_write)
        _exchange_decode_rows(layer)
    return topk_indices_buffer


@eager_break_during_capture
def rocm_mxfp4_sparse_mqa_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: str,
    kv_cache: torch.Tensor,
    q_values: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    topk_indices_buffer: torch.Tensor,
    compress_ratio: int,
    candidate_blocks: torch.Tensor,
    candidate_block_size: int,
    num_candidate_cols: int,
    skip_decode: bool = False,
) -> torch.Tensor:
    """Candidate consumer: score only the source's pool where the builder's
    length gate says it pays, else the dense walk masked to the pool."""
    if not isinstance(get_forward_context().attn_metadata, dict):
        reserve_rocm_mxfp4_indexer_workspace(
            hidden_states,
            max(max_model_len, num_candidate_cols),
            gather_block_size=candidate_block_size,
            num_candidate_cols=num_candidate_cols,
        )
        reserve_shardq_exchange(
            k_cache_prefix, q_values, q_scale, weights, topk_indices_buffer
        )
        return topk_indices_buffer
    layer = _layer(
        k_cache_prefix,
        kv_cache,
        q_values,
        q_scale,
        weights,
        topk_indices_buffer,
        topk_tokens,
        head_dim,
        compress_ratio,
        candidate_blocks,
        candidate_block_size,
    )
    metadata = layer.metadata
    _fill_topk_rows(layer, hidden_states.shape[0])
    if metadata.prefill is not None:
        for chunk, plan in zip(metadata.prefill.chunks, metadata.prefill_plans):
            if not plan.use_gather:
                _dense_prefill(layer, chunk, plan, candidate_write=False)
        for launch in metadata.gather_launches:
            _gather_prefill(layer, launch, num_candidate_cols)
        exchange_shardq_topk(
            k_cache_prefix, metadata.prefill, topk_indices_buffer, topk_tokens
        )
    if metadata.decode is not None and not skip_decode:
        decode = _decode_rank_rows(layer)
        # A FULL graph cannot follow the per-step gate; the gather is the side
        # that stays flat in the context length.
        if metadata.decode_use_gather or layer.full_graph:
            _gather_decode(decode, num_candidate_cols)
        else:
            _dense_decode(decode, max_model_len, candidate_write=False)
        _exchange_decode_rows(layer)
    return topk_indices_buffer
