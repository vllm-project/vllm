# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP4 prefill: gather compact index keys once, then score global causal rows."""

from dataclasses import dataclass, field, replace

import torch

from vllm.distributed import get_dcp_group
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerPrefillMetadata
from vllm.v1.attention.backends.utils import get_dcp_local_seq_lens

from .. import akr_config
from .. import akr_indexer_prefill as akr
from .fp4_indexer import quantize_queries


@dataclass(frozen=True)
class FP4QueryPlan:
    start: int
    end: int
    row_starts: torch.Tensor
    row_ends: torch.Tensor
    # aiter scorer schedule; None when `mxfp4_prefill_score` scores the tile
    batches: torch.Tensor | None = None
    schedule: torch.Tensor | None = None
    num_ctas: int = 0
    # amd_kernels top-k: longest-window-first row order (None: not needed / aiter top-k)
    order: torch.Tensor | None = None


@dataclass(frozen=True)
class FP4ChunkPlan:
    all_cu: torch.Tensor
    page_table: torch.Tensor | None
    first: int
    per_rank: int
    queries: list[FP4QueryPlan]
    use_topk: bool = False


@dataclass
class FP4PrefillMetadata(DeepseekV32IndexerPrefillMetadata):
    plans: list[FP4ChunkPlan] = field(default_factory=list)


def _local_key_cu(chunk, world, interleave):
    lengths = chunk.cu_seq_lens[1:] - chunk.cu_seq_lens[:-1]
    counts = get_dcp_local_seq_lens(lengths, world, None, interleave)
    return torch.cat(
        (counts.new_zeros((1, world)), counts.cumsum(0, dtype=torch.int32))
    )


def _page_table_width(pages: int) -> int:
    # Scorer kernels are specialized per table width: bucket it.
    # +4: the scorer prefetches page IDs one block past the last iteration.
    return max(1024, 1 << (-(-pages // 4) * 4 + 4 - 1).bit_length())


def _aiter_page_table(device, pages):
    if akr.table_bucket_on():
        # One compiled aiter scorer per table width: bucket (no per-step JIT).
        return akr.identity_page_table(device, akr.page_table_width(pages))
    # The scorer prefetches page IDs one block beyond the final iteration.
    table = torch.zeros((1, _page_table_width(pages)), device=device, dtype=torch.int32)
    table[0, :pages] = torch.arange(pages, device=device, dtype=torch.int32)
    return table


def _aiter_schedule(starts, ends, width):
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill import (
        compute_prefill_schedule,
    )

    rows = starts.shape[0]
    batches = torch.zeros(rows, device=starts.device, dtype=torch.int32)
    _, schedule, num_ctas = compute_prefill_schedule(
        batches, starts, ends, 256, max(4096, rows), width
    )
    return batches, schedule, num_ctas


def _prepare_chunk(chunk, world, rank, interleave, out_width=akr.TOPK):
    device = chunk.cu_seq_lens.device
    pages = triton.cdiv(chunk.total_seq_lens, 64)
    width = pages * 64
    use_score = akr.score_on()
    use_topk = akr.topk_for_chunk(chunk, out_width)
    table = None if use_score else _aiter_page_table(device, pages)
    ks, ke = (
        (chunk.global_cu_seqlen_ks, chunk.global_cu_seqlen_ke)
        if world > 1
        else (chunk.cu_seqlen_ks, chunk.cu_seqlen_ke)
    )
    assert ks is not None and ke is not None
    per_rank = triton.cdiv(chunk.token_end - chunk.token_start, world)
    first = chunk.token_start + rank * per_rank
    last = min(first + per_rank, chunk.token_end)
    row_chunk = max(1, min(8192, (1024**3 - 1) // (4 * width)))
    if row_chunk >= 128:
        row_chunk = row_chunk // 128 * 128
    queries = []
    for start in range(first, last, row_chunk):
        end = min(start + row_chunk, last)
        lo, hi = start - chunk.token_start, end - chunk.token_start
        starts, ends = ks[lo:hi], ke[lo:hi]
        # The optional longest-window-first `order` of topk_rows only balances ragged
        # tiles; not passed (the entry's warm-up inputs do not accept it: amd_kernels
        # topk host._warm_inputs lacks the argument).
        order = None
        if use_score:
            queries.append(FP4QueryPlan(start, end, starts, ends, order=order))
            continue
        batches, schedule, num_ctas = _aiter_schedule(starts, ends, width)
        queries.append(
            FP4QueryPlan(start, end, starts, ends, batches, schedule, num_ctas, order)
        )
    return FP4ChunkPlan(
        _local_key_cu(chunk, world, interleave),
        table,
        first,
        per_rank,
        queries,
        use_topk,
    )


def prepare_prefill_metadata(metadata, world, rank, interleave):
    """Build read-only geometry once for the layers sharing this attention group."""
    return FP4PrefillMetadata(
        metadata.chunks,
        metadata.max_prefill_seq_len,
        [_prepare_chunk(chunk, world, rank, interleave) for chunk in metadata.chunks],
    )


@triton.jit
def _pack_keys(
    Cache,
    Table,
    LocalCu,
    Packed,
    CS: tl.constexpr,
    TS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    row = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    begin = tl.load(LocalCu + req)
    length = tl.load(LocalCu + req + 1) - begin
    page = tl.load(Table + req * TS + row // 64, row < length, 0).to(tl.int64)
    slot = row % 64
    byte = tl.arange(0, 128)
    offset = tl.where(
        byte < 64,
        byte // 16 * 1024 + slot[:, None] * 16 + byte % 16,
        4096 + (byte - 64) * 64 + (slot[:, None] % 16) * 4 + slot[:, None] // 16,
    )
    value = tl.load(
        Cache + page[:, None] * CS + offset,
        (row[:, None] < length) & (byte[None, :] < 68),
        0,
    )
    tl.store(
        Packed + (begin + row[:, None]).to(tl.int64) * 68 + byte[None, :],
        value,
        (row[:, None] < length) & (byte[None, :] < 68),
    )


@triton.jit(do_not_specialize=["Total", "MaxLocal"])
def _stage_keys(
    Packed,
    TokenToSeq,
    GlobalCu,
    AllLocalCu,
    Payload,
    Scales,
    Total,
    MaxLocal,
    World: tl.constexpr,
    Interleave: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    req = tl.load(TokenToSeq + token, token < Total, 0)
    begin = tl.load(GlobalCu + req)
    pos = token - begin
    owner = pos // Interleave % World
    local = pos // (Interleave * World) * Interleave + pos % Interleave
    local += tl.load(AllLocalCu + req * World + owner)
    source = owner.to(tl.int64) * MaxLocal + local
    byte = tl.arange(0, 64)
    value = tl.load(
        Packed + source[:, None] * 68 + byte[None, :], token[:, None] < Total, 0
    )
    page, slot = token // 64, token % 64
    target = (
        page[:, None].to(tl.int64) * 4096
        + byte[None, :] // 16 * 1024
        + slot[:, None] * 16
        + byte[None, :] % 16
    )
    tl.store(Payload + target, value, token[:, None] < Total)
    group = tl.arange(0, 4)
    scale = tl.load(
        Packed + source[:, None] * 68 + 64 + group[None, :], token[:, None] < Total, 0
    )
    target_scale = (
        page[:, None].to(tl.int64) * 256
        + group[None, :] * 64
        + slot[:, None] % 16 * 4
        + slot[:, None] // 16
    )
    tl.store(Scales + target_scale, scale, token[:, None] < Total)


def prefill_workspace_bytes(max_keys, max_reqs, world, interleave):
    """Peak prefill scratch of one chunk holding at most ``max_keys`` keys.

    The indexer builder caps each chunk's keys at its prefill buffer size and
    _prepare_chunk keeps each logits tile under 1 GiB. Staging holds the local
    packed keys, their DCP all-gather and the restored pages at once; a rank's
    share exceeds an even split by at most one interleave run per request.
    """
    pages = triton.cdiv(max_keys, 64) * 64
    # The amd_kernels top-k keeps its candidate lists in a persistent scratch buffer.
    extra = akr.topk_workspace_bytes(max_keys) if akr.topk_on() else 0
    if world == 1:
        return 1024**3 + 68 * (max_keys + pages) + extra
    local = triton.cdiv(max_keys, world) + max_reqs * interleave
    return 1024**3 + 68 * ((world + 1) * local + pages) + extra


def prefill_shared_workspace_bytes(max_keys):
    # get_simultaneous aligns the three views to 256 bytes.
    return 1024**3 + 68 * triton.cdiv(max_keys, 64) * 64 + 512


def _shared_prefill_scratch(chunk_plans, dtype):
    from vllm.v1.worker.workspace import current_workspace_manager

    max_pages = max(triton.cdiv(chunk.total_seq_lens, 64) for chunk, _ in chunk_plans)
    max_logits = max(
        (
            (query.end - query.start) * triton.cdiv(chunk.total_seq_lens, 64) * 64
            for chunk, plan in chunk_plans
            for query in plan.queries
        ),
        default=0,
    )
    return current_workspace_manager().get_simultaneous(
        ((max_pages, 1, 4, 64, 16), dtype),
        ((max_pages, 1, 4, 64), dtype),
        ((max_logits,), torch.float32),
    )


def stage_keys(cache, chunk, world, interleave, all_cu=None, buffers=None):
    """Preserve quantized bytes and swizzled scale rows, including merged strides."""
    device = cache.device
    cu = chunk.cu_seq_lens
    if all_cu is None:
        all_cu = _local_key_cu(chunk, world, interleave)
    max_local = chunk.max_local_total_seq_lens if world > 1 else chunk.total_seq_lens
    packed = torch.empty((max_local, 68), device=device, dtype=torch.uint8)
    local_width = (
        (chunk.max_seqlen_k + world * interleave - 1)
        // (world * interleave)
        * interleave
    )
    _pack_keys[(chunk.num_reqs, triton.cdiv(local_width, 32))](
        cache,
        chunk.block_table,
        chunk.local_cu_seq_lens if world > 1 else chunk.cu_seq_lens,
        packed,
        cache.stride(0),
        chunk.block_table.stride(0),
        32,
    )
    gathered = get_dcp_group().all_gather(packed, dim=0) if world > 1 else packed
    pages = triton.cdiv(chunk.total_seq_lens, 64)
    if buffers is None:
        payload = torch.zeros((pages, 1, 4, 64, 16), device=device, dtype=torch.uint8)
        scales = torch.zeros((pages, 1, 4, 64), device=device, dtype=torch.uint8)
    else:
        payload, scales = (buffer[:pages].zero_() for buffer in buffers)
    _stage_keys[(triton.cdiv(chunk.total_seq_lens, 32),)](
        gathered,
        chunk.token_to_seq,
        cu,
        all_cu,
        payload,
        scales,
        chunk.total_seq_lens,
        max_local,
        world,
        interleave,
        32,
    )
    return payload, scales


def prefill_indexer(
    q,
    weights,
    cache,
    out,
    chunk,
    world,
    interleave,
    weight_scale=1.0,
    staged_keys=None,
    pending=None,
    plan=None,
    output_slice=None,
    logits_buffer=None,
):
    assert weights.dtype == torch.bfloat16
    if plan is None:
        rank = get_dcp_group().rank_in_group if world > 1 else 0
        plan = _prepare_chunk(chunk, world, rank, interleave, out.shape[1])
    payload, scales = (
        stage_keys(cache, chunk, world, interleave, plan.all_cu)
        if staged_keys is None
        else staged_keys
    )
    width = payload.shape[0] * 64
    count = chunk.token_end - chunk.token_start
    if output_slice is None:
        local_out = torch.full(
            (plan.per_rank, out.shape[1]), -1, dtype=out.dtype, device=out.device
        )
    else:
        assert world == 1 and pending is None
        assert output_slice.shape == (plan.per_rank, out.shape[1])
        local_out = output_slice
        local_out.fill_(-1)
    use_score = plan.page_table is None
    use_topk = plan.use_topk
    if use_score or use_topk:
        from amd_kernels.indexer.mxfp4_indexer_common import (
            mxfp4_prefill_score,
            mxfp4_prefill_score_unsupported_reason,
            mxfp4_prefill_topk,
            mxfp4_prefill_topk_unsupported_reason,
        )
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill import (
        flydsl_pa_mqa_logits_fp4_prefill,
    )
    from aiter.ops.topk import top_k_per_row_prefill

    page_table = plan.page_table
    for query in plan.queries:
        start, end = query.start, query.end
        starts, ends = query.row_starts, query.row_ends
        qp, qs = quantize_queries(q[start:end])
        if logits_buffer is None:
            logits = torch.empty(
                (end - start, width), device=q.device, dtype=torch.float32
            )
        else:
            logits = logits_buffer[: (end - start) * width].view(end - start, width)
        score_args = (qp, qs, weights[start:end], payload, scales, starts, ends, logits)
        if use_score and not akr_config.call_unsupported(
            "indexer", mxfp4_prefill_score_unsupported_reason(*score_args, weight_scale)
        ):
            # Whole pages are stored: only [ks, ke) of a row is meaningful, and both
            # top-k implementations read only the window.
            mxfp4_prefill_score(*score_args, weight_scale)
        else:
            batches, schedule, num_ctas = query.batches, query.schedule, query.num_ctas
            if schedule is None:
                if page_table is None:
                    page_table = _aiter_page_table(q.device, payload.shape[0])
                batches, schedule, num_ctas = _aiter_schedule(starts, ends, width)
            flydsl_pa_mqa_logits_fp4_prefill(
                qp,
                qs,
                payload,
                scales,
                page_table,
                weights[start:end],
                batches,
                starts,
                ends,
                width,
                weight_scale=weight_scale,
                cta_info=schedule,
                n_ctas=num_ctas,
                out=logits,
            )
        selected = local_out[start - plan.first : end - plan.first]
        if use_topk and not akr_config.call_unsupported(
            "indexer",
            mxfp4_prefill_topk_unsupported_reason(logits, starts, ends, selected),
        ):
            # Window-relative, ascending, -1 padded: no epilogue.
            mxfp4_prefill_topk(logits, starts, ends, selected)
            continue
        top_k_per_row_prefill(
            logits=logits,
            rowStarts=starts,
            rowEnds=ends,
            indices=selected,
            values=None,
            numRows=end - start,
            stride0=logits.stride(0),
            stride1=logits.stride(1),
            # DCP assigns each query to one rank and shares its selected IDs.
            # Only replicated queries need identical tie-breaking on each rank.
            stable=world == 1,
            k=out.shape[1],
        )
        # The public Kimi indexer output uses sequence-relative global IDs.
        selected.copy_(torch.where(selected >= 0, selected - starts[:, None], -1))
    if output_slice is not None:
        return
    if pending is not None:
        pending.append((chunk.token_start, chunk.token_end, local_out))
        return
    selected = get_dcp_group().all_gather(local_out, dim=0) if world > 1 else local_out
    out[chunk.token_start : chunk.token_end].copy_(selected[:count])


@triton.jit(do_not_specialize=["total"])
def _stage_gathered_keys(
    cache,
    table,
    req_ids,
    cu,
    payload,
    scales,
    total,
    cache_stride: tl.constexpr,
    table_stride: tl.constexpr,
    block: tl.constexpr,
):
    # Gather pages directly into the scorer's two dense arrays. Masked rows
    # zero the final page's padding without a separate initialization pass.
    row = tl.program_id(0) * block + tl.arange(0, block)
    valid = row < total
    req = tl.load(req_ids + row, valid, 0)
    pos = row - tl.load(cu + req)
    page = tl.load(table + req * table_stride + pos // 64, valid, 0).to(tl.int64)
    src = page * cache_stride
    dst = (row // 64).to(tl.int64)
    col = tl.arange(0, 64)
    lane = col // 16 * 1024 + col % 16
    x = tl.load(
        cache + (src + pos % 64 * 16)[:, None] + lane[None, :], valid[:, None], 0
    )
    tl.store(payload + (dst * 4096 + row % 64 * 16)[:, None] + lane[None, :], x)
    group = tl.arange(0, 4) * 64
    scale = tl.load(
        cache + (src + 4096 + pos % 16 * 4 + pos % 64 // 16)[:, None] + group[None, :],
        valid[:, None],
        0,
    )
    tl.store(
        scales + (dst * 256 + row % 16 * 4 + row % 64 // 16)[:, None] + group[None, :],
        scale,
    )


def stage_gathered_keys(cache, chunk, buffers=None):
    pages = triton.cdiv(chunk.total_seq_lens, 64)
    if buffers is None:
        payload = cache.new_empty((pages, 1, 4, 64, 16))
        scales = cache.new_empty((pages, 1, 4, 64))
    else:
        payload, scales = (buffer[:pages] for buffer in buffers)
    _stage_gathered_keys[(pages * 2,)](
        cache,
        chunk.block_table,
        chunk.token_to_seq,
        chunk.cu_seq_lens,
        payload,
        scales,
        chunk.total_seq_lens,
        cache.stride(0),
        chunk.block_table.stride(0),
        32,
    )
    return payload, scales


def prepare_shardq_metadata(shardq, out_width):
    """Build immutable local scorer geometry once for a step, across layers."""
    rows = shardq.indexer_rows
    plans = []
    for chunk in shardq.gathered_context.indexer_chunks:
        if getattr(shardq.gathered_context, "indexer_rows_compact", False):
            plans.append((chunk, chunk, _prepare_chunk(chunk, 1, 0, 1, out_width)))
            continue
        lo, hi = map(
            int,
            shardq.indexer_rows_cpu.searchsorted([chunk.token_start, chunk.token_end]),
        )
        if lo == hi:
            plans.append((chunk, None, None))
            continue
        selected = rows[lo:hi] - chunk.token_start
        local_chunk = replace(
            chunk,
            token_start=lo,
            token_end=hi,
            cu_seqlen_ks=chunk.cu_seqlen_ks.index_select(0, selected),
            cu_seqlen_ke=chunk.cu_seqlen_ke.index_select(0, selected),
        )
        plans.append(
            (chunk, local_chunk, _prepare_chunk(local_chunk, 1, 0, 1, out_width))
        )
    return plans


def prefill_shardq(q, weights, cache, out, shardq, weight_scale):
    """Score local queries; retain geometry, never layer-specific keys/logits."""
    rows = shardq.indexer_rows
    if q.shape[0] != rows.shape[0]:
        q = q.index_select(0, rows)
        weights = weights.index_select(0, rows)
    plans = getattr(shardq, "rocm_indexer_plans", None)
    if plans is None:
        plans = prepare_shardq_metadata(shardq, out.shape[1])
        shardq.rocm_indexer_plans = plans
    if not plans:
        return
    active = [(chunk, plan) for chunk, _, plan in plans if plan is not None]
    if not active:
        return
    # Match the B300 indexer's shared scratch lifetime. Keys and logits must
    # be requested together: a second workspace request could alias live keys.
    payload, scales, logits_buffer = _shared_prefill_scratch(active, cache.dtype)
    staged = None
    for chunk, local_chunk, plan in plans:
        if not chunk.skip_kv_gather:
            staged = None
        if local_chunk is None:
            continue
        if staged is None:
            staged = stage_gathered_keys(cache, chunk, (payload, scales))
        prefill_indexer(
            q,
            weights,
            cache,
            out,
            local_chunk,
            1,
            1,
            weight_scale,
            staged_keys=staged,
            plan=plan,
            output_slice=out[local_chunk.token_start : local_chunk.token_end],
            logits_buffer=logits_buffer,
        )


def prefill_chunks(
    q,
    weights,
    cache,
    out,
    metadata,
    world,
    interleave,
    weight_scale,
    shared_workspace=False,
):
    """Reuse each request set's keys and exchange all query chunks together."""
    gathered_keys = None
    buffers = logits_buffer = None
    if shared_workspace and metadata.chunks:
        payload, scales, logits_buffer = _shared_prefill_scratch(
            list(zip(metadata.chunks, metadata.plans, strict=True)), cache.dtype
        )
        buffers = (payload, scales)
    pending: list[tuple[int, int, torch.Tensor]] = []
    for chunk, plan in zip(metadata.chunks, metadata.plans, strict=True):
        cache_key = (chunk.block_table.data_ptr(), chunk.num_reqs, chunk.total_seq_lens)
        if gathered_keys is None or gathered_keys[0] != cache_key:
            # Release the previous request set's pages before staging the next.
            gathered_keys = None
            gathered_keys = (
                cache_key,
                stage_keys(cache, chunk, world, interleave, plan.all_cu, buffers),
            )
        prefill_indexer(
            q,
            weights,
            cache,
            out,
            chunk,
            world,
            interleave,
            weight_scale,
            staged_keys=gathered_keys[1],
            pending=pending,
            plan=plan,
            logits_buffer=logits_buffer,
        )
    if not pending:
        return
    mine = (
        torch.cat([rows for _, _, rows in pending])
        if len(pending) > 1
        else pending[0][2]
    )
    selected = get_dcp_group().all_gather(mine, dim=0) if world > 1 else mine
    selected = selected.view(world, mine.shape[0], -1)
    offset = 0
    for start, end, rows in pending:
        count = rows.shape[0]
        out[start:end].copy_(
            selected[:, offset : offset + count].reshape(-1, out.shape[1])[
                : end - start
            ]
        )
        offset += count
