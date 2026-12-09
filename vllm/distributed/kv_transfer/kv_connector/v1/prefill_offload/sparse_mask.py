# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-CPU-sync sparse Top-K -> `[num_pages, num_heads, num_states]` mask builder
(`PR-2`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton

from .sparse_topology import LayerSparseBinding, SparseGranularity

if TYPE_CHECKING:
    from .ddr_pool import LayerLayoutSpec
    from .metadata import ReqGroupLoadSpan
    from .mover import StreamHandle


if HAS_TRITON:

    @triton.jit
    def _mark_row_topk_mask_kernel(
        topk_ptr,
        row_to_span_ptr,
        # [num_spans, 4]: (hist_states, first_blk, page_offset, num_pages)
        span_meta_ptr,
        mask_ptr,  # [total_pages, num_heads, num_states] uint8
        num_rows: int,
        num_spans: int,
        topk_width: int,
        topk_stride_r: tl.int64,
        topk_stride_k: tl.int64,
        num_heads: int,
        num_states: int,
        state_div: int,
        BLOCK_K: tl.constexpr,
    ):
        row_idx = tl.program_id(0)
        k_block = tl.program_id(1)
        if row_idx >= num_rows:
            return
        span_idx = tl.load(row_to_span_ptr + row_idx)
        if span_idx < 0 or span_idx >= num_spans:
            return

        meta_base = span_meta_ptr + span_idx * 4
        hist_states = tl.load(meta_base + 0)
        first_blk = tl.load(meta_base + 1)
        page_offset = tl.load(meta_base + 2)
        num_pages = tl.load(meta_base + 3)
        if num_pages <= 0 or hist_states <= 0:
            return

        k_offs = k_block * BLOCK_K + tl.arange(0, BLOCK_K)
        k_valid = k_offs < topk_width
        raw_idx = tl.load(
            topk_ptr
            + row_idx.to(tl.int64) * topk_stride_r
            + k_offs.to(tl.int64) * topk_stride_k,
            mask=k_valid,
            other=-1,
        )
        state_idx = raw_idx // state_div
        in_hist = k_valid & (raw_idx >= 0) & (state_idx < hist_states)
        logical_blk = state_idx // num_states
        s_in_blk = state_idx % num_states
        rel_page = logical_blk - first_blk
        in_range = in_hist & (rel_page >= 0) & (rel_page < num_pages)

        dst_page = (page_offset + rel_page).to(tl.int64)
        for h_idx in range(num_heads):
            flat_off = (dst_page * num_heads + h_idx) * num_states + s_in_blk.to(
                tl.int64
            )
            tl.store(mask_ptr + flat_off, 1, mask=in_range)

    @triton.jit
    def _mark_block_kv_head_mask_kernel(
        topk_ptr,
        row_to_span_ptr,
        # [num_spans, 4]: (hist_states, first_blk, page_offset, num_pages)
        span_meta_ptr,
        mask_ptr,  # [total_pages, num_kv_heads, num_states] uint8
        num_rows: int,
        num_spans: int,
        num_idx_heads: int,
        topk_blocks: int,
        topk_stride_r: tl.int64,
        topk_stride_h: tl.int64,
        topk_stride_k: tl.int64,
        num_kv_heads: int,
        num_states: int,
        states_per_sparse_blk: int,
    ):
        row_idx = tl.program_id(0)
        idx_h = tl.program_id(1)
        k_idx = tl.program_id(2)
        if row_idx >= num_rows or idx_h >= num_idx_heads or k_idx >= topk_blocks:
            return
        span_idx = tl.load(row_to_span_ptr + row_idx)
        if span_idx < 0 or span_idx >= num_spans:
            return

        meta_base = span_meta_ptr + span_idx * 4
        hist_states = tl.load(meta_base + 0)
        first_blk = tl.load(meta_base + 1)
        page_offset = tl.load(meta_base + 2)
        num_pages = tl.load(meta_base + 3)
        if num_pages <= 0 or hist_states <= 0:
            return

        b_sparse = tl.load(
            topk_ptr
            + row_idx.to(tl.int64) * topk_stride_r
            + idx_h.to(tl.int64) * topk_stride_h
            + k_idx.to(tl.int64) * topk_stride_k
        )
        if b_sparse < 0:
            return

        start_state = b_sparse * states_per_sparse_blk
        if start_state >= hist_states:
            return
        end_state = tl.minimum(start_state + states_per_sparse_blk, hist_states)

        # Map `idx_h` -> `kv_h` range (1:1 when `num_idx_heads == num_kv_heads`).
        kv_h_start = (idx_h * num_kv_heads) // num_idx_heads
        kv_h_end = tl.maximum(
            kv_h_start + 1, ((idx_h + 1) * num_kv_heads) // num_idx_heads
        )

        for st in range(start_state, end_state):
            logical_blk = st // num_states
            s_in_blk = st % num_states
            rel_page = logical_blk - first_blk
            if rel_page >= 0 and rel_page < num_pages:
                dst_page = (page_offset + rel_page).to(tl.int64)
                for kv_h in range(kv_h_start, kv_h_end):
                    flat_off = (dst_page * num_kv_heads + kv_h) * num_states + s_in_blk
                    tl.store(mask_ptr + flat_off, 1)


@dataclass(slots=True)
class PreparedGroupSparseContext:
    """Pre-staged device metadata for one group's `ReqGroupLoadSpan` list in a step."""

    total_pages: int
    total_query_rows: int
    spans: tuple[ReqGroupLoadSpan, ...]
    row_to_span_gpu: torch.Tensor  # [total_query_rows] int32
    span_meta_by_tps: dict[int, torch.Tensor]  # main_tps -> [num_spans, 4] int32


def prepare_group_sparse_context(
    spans: Sequence[ReqGroupLoadSpan],
    total_pages: int,
    device: torch.device,
    *,
    decode_first_reorder_threshold: int | None = None,
    ordered_req_ids: Sequence[str] | None = None,
    stream: StreamHandle | None = None,
) -> PreparedGroupSparseContext:
    """Stage per-step request span tables onto `device` asynchronously."""
    ordered_spans = list(spans)
    if ordered_req_ids:
        span_by_req: dict[str, ReqGroupLoadSpan] = {s.req_id: s for s in ordered_spans}
        matched: list[ReqGroupLoadSpan] = []
        seen: set[str] = set()
        for rid in ordered_req_ids:
            sp = span_by_req.get(rid)
            if sp is not None and rid not in seen:
                matched.append(sp)
                seen.add(rid)
        if matched:
            for sp in ordered_spans:
                if sp.req_id not in seen:
                    matched.append(sp)
            ordered_spans = matched
    elif decode_first_reorder_threshold is not None and len(ordered_spans) > 1:
        decodes = [
            s for s in ordered_spans if s.query_tokens <= decode_first_reorder_threshold
        ]
        prefills = [
            s for s in ordered_spans if s.query_tokens > decode_first_reorder_threshold
        ]
        if decodes and prefills:
            ordered_spans = decodes + prefills

    row_map: list[int] = []
    for s_idx, span in enumerate(ordered_spans):
        q_cnt = max(0, int(span.query_tokens))
        row_map.extend([s_idx] * q_cnt)

    row_host = torch.tensor(
        row_map if row_map else [-1],
        dtype=torch.int32,
        device="cpu",
        pin_memory=(device.type == "cuda"),
    )
    if stream is not None:
        with stream.activate():
            row_gpu = row_host.to(device=device, non_blocking=True)
    else:
        row_gpu = row_host.to(device=device, non_blocking=True)
    return PreparedGroupSparseContext(
        total_pages=total_pages,
        total_query_rows=len(row_map),
        spans=tuple(ordered_spans),
        row_to_span_gpu=row_gpu,
        span_meta_by_tps={},
    )


def _get_span_meta_gpu(
    ctx: PreparedGroupSparseContext, main_tps: int, device: torch.device
) -> torch.Tensor:
    cached = ctx.span_meta_by_tps.get(main_tps)
    if cached is not None:
        return cached
    rows = [
        [
            int(s.history_tokens) // main_tps,
            int(s.first_logical_block),
            int(s.page_offset),
            0 if s.force_full_load else int(s.num_pages),
        ]
        for s in ctx.spans
    ]
    if not rows:
        rows = [[0, 0, 0, 0]]
    host = torch.tensor(
        rows,
        dtype=torch.int32,
        device="cpu",
        pin_memory=(device.type == "cuda"),
    )
    gpu = host.to(device=device, non_blocking=True)
    ctx.span_meta_by_tps[main_tps] = gpu
    return gpu


def _apply_mandatory_spans_to_mask(
    mask: torch.Tensor,
    ctx: PreparedGroupSparseContext,
    spec: LayerLayoutSpec,
    binding: LayerSparseBinding,
    *,
    skip_force_full_spans: bool = False,
) -> None:
    """Fill `force_full_load` spans and MiniMax `init_blocks` / `local_blocks`."""
    n_states = spec.num_states
    tps = spec.tokens_per_state
    sparse_bs = max(1, binding.sparse_block_size)

    for span in ctx.spans:
        if span.num_pages <= 0 or span.history_tokens <= 0:
            continue
        p_off = span.page_offset
        p_end = p_off + span.num_pages

        if span.force_full_load:
            if not skip_force_full_spans:
                mask[p_off:p_end, :, :] = 1
            continue

        if binding.granularity != SparseGranularity.BLOCK_KV_HEAD:
            continue

        hist_toks = span.history_tokens
        first_blk = span.first_logical_block

        # 1. `init_blocks`: `[0 .. init_blocks * sparse_block_size)`
        if binding.init_blocks > 0:
            init_end_state = min(hist_toks, binding.init_blocks * sparse_bs) // tps
            _fill_state_interval(
                mask, p_off, span.num_pages, first_blk, n_states, 0, init_end_state
            )

        # 2. `local_blocks`: query token 0 of this request sits at position `H =
        # hist_toks`,
        # whose causal local window covers `[(H // sparse_bs - local_blocks + 1) *
        # sparse_bs .. H)`.
        if binding.local_blocks > 0:
            local_start_sblk = max(
                0, (hist_toks // sparse_bs) - binding.local_blocks + 1
            )
            local_start_state = (local_start_sblk * sparse_bs) // tps
            local_end_state = hist_toks // tps
            _fill_state_interval(
                mask,
                p_off,
                span.num_pages,
                first_blk,
                n_states,
                local_start_state,
                local_end_state,
            )


def _fill_state_interval(
    mask: torch.Tensor,
    page_offset: int,
    num_pages: int,
    first_blk: int,
    num_states: int,
    start_state: int,
    end_state: int,
) -> None:
    if end_state <= start_state:
        return
    start_blk = max(first_blk, start_state // num_states)
    end_blk = min(first_blk + num_pages - 1, (end_state - 1) // num_states)
    if end_blk < start_blk:
        return
    if start_blk == end_blk:
        s0 = max(0, start_state - start_blk * num_states)
        s1 = min(num_states, end_state - start_blk * num_states)
        if s1 > s0:
            mask[page_offset + (start_blk - first_blk), :, s0:s1] = 1
        return
    s0_first = max(0, start_state - start_blk * num_states)
    mask[page_offset + (start_blk - first_blk), :, s0_first:] = 1
    if end_blk > start_blk + 1:
        p_mid0 = page_offset + (start_blk + 1 - first_blk)
        p_mid1 = page_offset + (end_blk - first_blk)
        mask[p_mid0:p_mid1, :, :] = 1
    s1_last = min(num_states, end_state - end_blk * num_states)
    if s1_last > 0:
        mask[page_offset + (end_blk - first_blk), :, :s1_last] = 1


def build_sparse_state_mask(
    topk_indices: torch.Tensor,
    ctx: PreparedGroupSparseContext,
    spec: LayerLayoutSpec,
    binding: LayerSparseBinding,
    stream: StreamHandle,
    *,
    head_major: bool = False,
    shardq_gather_indices: torch.Tensor | None = None,
    skip_force_full_spans: bool = False,
) -> torch.Tensor:
    """Build `[total_pages, num_heads, num_states]` `uint8` selection mask on `stream`.

    Executes with zero CPU synchronization on CUDA via Triton kernels, and falls
    back to vectorized PyTorch indexing on CPU / non-Triton builds.
    """
    device = topk_indices.device
    with stream.activate():
        mask = torch.zeros(
            (ctx.total_pages, spec.num_heads, spec.num_states),
            dtype=torch.uint8,
            device=device,
        )
        _apply_mandatory_spans_to_mask(
            mask, ctx, spec, binding, skip_force_full_spans=skip_force_full_spans
        )
        _populate_mask_from_topk(
            mask,
            topk_indices,
            ctx,
            spec,
            binding,
            head_major=head_major,
            shardq_gather_indices=shardq_gather_indices,
        )
    return mask


def _populate_mask_from_topk(
    mask: torch.Tensor,
    topk_indices: torch.Tensor,
    ctx: PreparedGroupSparseContext,
    spec: LayerLayoutSpec,
    binding: LayerSparseBinding,
    *,
    head_major: bool,
    shardq_gather_indices: torch.Tensor | None = None,
) -> None:
    if ctx.total_pages <= 0 or ctx.total_query_rows <= 0 or topk_indices.numel() == 0:
        return

    device = mask.device
    use_triton = device.type == "cuda" and HAS_TRITON

    row_to_span_gpu = ctx.row_to_span_gpu
    eff_query_rows = ctx.total_query_rows
    if shardq_gather_indices is not None:
        if shardq_gather_indices.numel() == 0:
            return
        gather_idx = shardq_gather_indices.to(
            device=row_to_span_gpu.device, dtype=torch.long
        )
        valid_g = (gather_idx >= 0) & (gather_idx < ctx.total_query_rows)
        safe_g = torch.where(valid_g, gather_idx, torch.zeros_like(gather_idx))
        row_to_span_gpu = torch.where(
            valid_g,
            row_to_span_gpu[safe_g],
            torch.full_like(safe_g, -1, dtype=torch.int32),
        )
        eff_query_rows = int(shardq_gather_indices.shape[0])

    if binding.granularity == SparseGranularity.BLOCK_KV_HEAD:
        if topk_indices.ndim == 2:
            # Broadcast `[rows, topk_blocks]` across all KV heads.
            topk_3d = topk_indices.unsqueeze(1).expand(
                topk_indices.shape[0], spec.num_heads, topk_indices.shape[1]
            )
        elif topk_indices.ndim == 3:
            topk_3d = topk_indices.transpose(0, 1) if head_major else topk_indices
        else:
            raise ValueError(
                "Expected 2D or 3D topk_indices for BLOCK_KV_HEAD, got "
                f"{tuple(topk_indices.shape)}"
            )

        num_rows = min(eff_query_rows, int(topk_3d.shape[0]))
        if num_rows <= 0:
            return
        num_idx_heads = int(topk_3d.shape[1])
        topk_blks = int(topk_3d.shape[2])
        if num_idx_heads <= 0 or topk_blks <= 0:
            return
        states_per_sblk = max(1, binding.sparse_block_size // spec.tokens_per_state)

        if use_triton:
            span_meta = _get_span_meta_gpu(ctx, spec.tokens_per_state, device)
            num_spans = int(span_meta.shape[0])
            grid = (num_rows, num_idx_heads, topk_blks)
            _mark_block_kv_head_mask_kernel[grid](
                topk_3d,
                row_to_span_gpu,
                span_meta,
                mask,
                num_rows,
                num_spans,
                num_idx_heads,
                topk_blks,
                topk_3d.stride(0),
                topk_3d.stride(1),
                topk_3d.stride(2),
                spec.num_heads,
                spec.num_states,
                states_per_sblk,
            )
            return

        _populate_block_kv_head_pytorch(
            mask,
            topk_3d[:num_rows],
            ctx,
            spec,
            states_per_sblk,
            row_to_span=(
                row_to_span_gpu[:num_rows]
                if shardq_gather_indices is not None
                else None
            ),
        )
        return

    # Row-granular (`TOKEN_ROW` or `COMPRESSED_STATE_ROW`).
    if topk_indices.ndim != 2:
        raise ValueError(
            f"Expected 2D topk_indices for {binding.granularity}, got "
            f"{tuple(topk_indices.shape)}"
        )
    num_rows = min(eff_query_rows, int(topk_indices.shape[0]))
    topk_width = int(topk_indices.shape[1])
    if num_rows <= 0 or topk_width <= 0:
        return

    state_div = max(
        1, spec.tokens_per_state // max(1, binding.indexer_tokens_per_state)
    )

    if use_triton:
        span_meta = _get_span_meta_gpu(ctx, spec.tokens_per_state, device)
        num_spans = int(span_meta.shape[0])
        block_k = 128
        grid = (num_rows, triton.cdiv(topk_width, block_k))
        _mark_row_topk_mask_kernel[grid](
            topk_indices,
            row_to_span_gpu,
            span_meta,
            mask,
            num_rows,
            num_spans,
            topk_width,
            topk_indices.stride(0),
            topk_indices.stride(1),
            spec.num_heads,
            spec.num_states,
            state_div,
            BLOCK_K=block_k,
        )
        return

    _populate_row_pytorch(
        mask,
        topk_indices[:num_rows],
        ctx,
        spec,
        state_div,
        row_to_span=(
            row_to_span_gpu[:num_rows] if shardq_gather_indices is not None else None
        ),
    )


def _populate_row_pytorch(
    mask: torch.Tensor,
    topk_2d: torch.Tensor,
    ctx: PreparedGroupSparseContext,
    spec: LayerLayoutSpec,
    state_div: int,
    *,
    row_to_span: torch.Tensor | None = None,
) -> None:
    num_states = spec.num_states
    tps = spec.tokens_per_state
    row_cursor = 0
    total_rows = int(topk_2d.shape[0])

    for s_idx, span in enumerate(ctx.spans):
        if row_to_span is not None:
            sel_rows = row_to_span == s_idx
            if not bool(sel_rows.any()):
                continue
            if span.num_pages <= 0 or span.force_full_load:
                continue
            sub = topk_2d[sel_rows].reshape(-1)
        else:
            q_cnt = max(0, int(span.query_tokens))
            r_start = row_cursor
            r_end = min(total_rows, row_cursor + q_cnt)
            row_cursor += q_cnt
            if r_end <= r_start or span.num_pages <= 0 or span.force_full_load:
                continue
            sub = topk_2d[r_start:r_end].reshape(-1)

        hist_states = span.history_tokens // tps
        if hist_states <= 0:
            continue

        valid_raw = sub[sub >= 0]
        if valid_raw.numel() == 0:
            continue
        st = torch.div(valid_raw, state_div, rounding_mode="floor")
        st = st[st < hist_states]
        if st.numel() == 0:
            continue
        st_unique = torch.unique(st).to(torch.int64)
        logical_blk = torch.div(st_unique, num_states, rounding_mode="floor")
        s_in_blk = st_unique % num_states
        rel_page = logical_blk - span.first_logical_block
        keep = (rel_page >= 0) & (rel_page < span.num_pages)
        if not bool(keep.any()):
            continue
        dst_pages = rel_page[keep] + span.page_offset
        dst_states = s_in_blk[keep]
        mask[dst_pages, :, dst_states] = 1


def _populate_block_kv_head_pytorch(
    mask: torch.Tensor,
    topk_3d: torch.Tensor,
    ctx: PreparedGroupSparseContext,
    spec: LayerLayoutSpec,
    states_per_sblk: int,
    *,
    row_to_span: torch.Tensor | None = None,
) -> None:
    num_states = spec.num_states
    num_kv_heads = spec.num_heads
    num_idx_heads = int(topk_3d.shape[1])
    tps = spec.tokens_per_state
    row_cursor = 0
    total_rows = int(topk_3d.shape[0])

    for s_idx, span in enumerate(ctx.spans):
        if row_to_span is not None:
            sel_rows = row_to_span == s_idx
            if not bool(sel_rows.any()):
                continue
            if span.num_pages <= 0 or span.force_full_load:
                continue
            sub = topk_3d[sel_rows]
        else:
            q_cnt = max(0, int(span.query_tokens))
            r_start = row_cursor
            r_end = min(total_rows, row_cursor + q_cnt)
            row_cursor += q_cnt
            if r_end <= r_start or span.num_pages <= 0 or span.force_full_load:
                continue
            sub = topk_3d[r_start:r_end]  # [q_rows, num_idx_heads, topk_blks]

        hist_states = span.history_tokens // tps
        if hist_states <= 0:
            continue
        for idx_h in range(num_idx_heads):
            raw_blks = sub[:, idx_h, :].reshape(-1)
            valid_blks = raw_blks[raw_blks >= 0]
            if valid_blks.numel() == 0:
                continue
            uniq_blks = torch.unique(valid_blks).to(torch.int64)
            kv_h_start = (idx_h * num_kv_heads) // num_idx_heads
            kv_h_end = max(
                kv_h_start + 1, ((idx_h + 1) * num_kv_heads) // num_idx_heads
            )
            offs = torch.arange(states_per_sblk, device=mask.device, dtype=torch.int64)
            st = (uniq_blks[:, None] * states_per_sblk + offs[None, :]).reshape(-1)
            st = st[st < hist_states]
            if st.numel() == 0:
                continue
            logical_blk = torch.div(st, num_states, rounding_mode="floor")
            s_in_blk = st % num_states
            rel_page = logical_blk - span.first_logical_block
            keep = (rel_page >= 0) & (rel_page < span.num_pages)
            if not bool(keep.any()):
                continue
            dst_pages = rel_page[keep] + span.page_offset
            dst_states = s_in_blk[keep]
            for kv_h in range(kv_h_start, kv_h_end):
                mask[dst_pages, kv_h, dst_states] = 1
