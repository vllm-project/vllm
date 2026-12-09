# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged latent MLA storage, absorbed decode attention, and grouped prefill.

Purpose and Design
------------------
Each cached MLA row holds ``latent`` compressed KV slots, ``pos`` shared RoPE
key slots, and ``heads`` float32 inverse-RMS content scales, padded to a
multiple of ``ROW_ALIGNMENT_SLOTS`` (768) so attention pages divide hybrid GDN
state pages evenly.

On decode steps, ``attend`` projects only the key-content columns ``w_k_up`` to
compute per-head content scales for the newly stored row, then scores queries
against cached latents in absorbed space using ``decode_stage1`` and
``decode_combine``.

On prefill and mixed steps, ``attend`` projects ``up_weight`` once for the
scheduled rows, stores the rows into the paged cache, and executes grouped
varlen FlashAttention. Prefill groups without prior cached context reuse the
already-computed ``expanded`` projection and ``key_pos`` tensor directly instead
of gathering them back from the cache and projecting a second time.

Public Classes and Functions
----------------------------
- ``Dims(heads, content, value, latent, pos)``: Dimension record for one MLA
  layer; ``scale_offset`` gives the float32 offset of the stored RMS scales.
- ``PrefillPlan(groups, cu, empty_rows)``: Per-step grouped FlashAttention plan
  carrying device cumulative sequence lengths ``cu [2, count]``.
- ``page_row_slots(latent, pos, heads) -> int``: Padded slot width of one MLA
  cache row.
- ``split_count(rows) -> int``: Maximum split-K degree launched for ``rows``
  decode requests.
- ``absorb(up_weight, content_norm_weight, dims) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]``:
  Returns ``(k_absorb, v_absorb, w_k_up)`` folded once after weight loading.
- ``plan_prefill(starts, lengths, budget) -> tuple[list[_Group], list[list[int]]]``:
  Partitions attendable requests into groups bounded by ``budget`` context rows.
- ``attend(...) -> torch.Tensor``: Stores the step's rows and computes either
  absorbed decode attention or grouped varlen prefill attention, returning
  ``[rows, heads * value]``.

Usage
-----
::

    k_absorb, v_absorb, w_k_up = absorb(kv_up_w, k_norm_w, dims)
    out = attend(
        step, cache, q_c, q_p, latent, k_p, kv_up_w, k_norm_w,
        k_absorb, v_absorb, w_k_up, scale, eps, dims, out=output,
    )
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from vllm.triton_utils import triton
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
from vllm.vllm_flash_attn import flash_attn_varlen_func

from .ops import latent_mla_kernels as kernel

_FA_VERSIONS: dict[tuple[int, int], int | None] = {}

MIN_SPLIT_TOKENS = 512
MAX_SPLITS = 32
SPLIT_LADDER = ((1, 128), (2, 64))

BLOCK_H = 32
BLOCK_N = 64
BLOCK_M = 16
BLOCK_V = 64
STAGE1_WARPS = 8
STAGE1_STAGES = 2
COMBINE_WARPS = 8
ROW_ALIGNMENT_SLOTS = 768
PREFILL_GROUP_TOKENS = 16384


def _fa_version(head_size: int, head_size_v: int) -> int | None:
    key = (head_size, head_size_v)
    if key not in _FA_VERSIONS:
        _FA_VERSIONS[key] = get_flash_attn_version(
            head_size=head_size, head_size_v=head_size_v
        )
    return _FA_VERSIONS[key]


def split_count(rows: int) -> int:
    for upto, splits in SPLIT_LADDER:
        if rows <= upto:
            return splits
    return MAX_SPLITS


@dataclass(frozen=True)
class Dims:
    heads: int
    content: int
    value: int
    latent: int
    pos: int

    @property
    def scale_offset(self) -> int:
        return (self.latent + self.pos) // 2


def page_row_slots(latent: int, pos: int, heads: int) -> int:
    live = latent + pos + 2 * heads
    blocks = cdiv(live, ROW_ALIGNMENT_SLOTS)
    return max(1, blocks) * ROW_ALIGNMENT_SLOTS


def absorb(
    up_weight: torch.Tensor,
    content_norm_weight: torch.Tensor,
    dims: Dims,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    weight = up_weight.view(dims.heads, dims.content + dims.value, dims.latent)
    k_up = weight[:, : dims.content, :]
    gamma = content_norm_weight.reshape(1, dims.content, 1)
    k_absorb = (k_up.float() * gamma.float()).to(weight.dtype).contiguous()
    v_absorb = weight[:, dims.content :, :].transpose(1, 2).contiguous()
    w_k_up = k_up.reshape(dims.heads * dims.content, dims.latent).contiguous()
    return k_absorb, v_absorb, w_k_up


class _Pages:
    def __init__(self, cache: torch.Tensor, dims: Dims) -> None:
        self.rows = cache.squeeze(1)
        self.scales = cache.view(torch.float32).squeeze(1)
        if self.rows.stride(2) != 1 or self.scales.stride(2) != 1:
            raise ValueError("latent MLA cache row must be contiguous")
        self.page_rows = cache.shape[2]
        self.strides = (
            self.rows.stride(0),
            self.rows.stride(1),
            self.scales.stride(0),
            self.scales.stride(1),
        )


def _content_scales(
    projected: torch.Tensor,
    rows: int,
    dims: Dims,
    eps: float,
    stride: int,
) -> torch.Tensor:
    scales = projected.new_empty((rows, dims.heads), dtype=torch.float32)
    kernel.content_scales[(triton.cdiv(rows * dims.heads, 32),)](
        projected,
        scales,
        rows * dims.heads,
        eps,
        CONTENT=dims.content,
        STRIDE=stride,
        XBLOCK=32,
        R0_BLOCK=64,
        num_warps=8,
        enable_fp_fusion=True,
    )
    return scales


def _store(
    pages: _Pages,
    latent: torch.Tensor,
    key_pos: torch.Tensor,
    scales: torch.Tensor,
    slots: torch.Tensor,
    dims: Dims,
) -> None:
    rows = latent.shape[0]
    if not rows:
        return
    kernel.store_rows[(rows,)](
        latent,
        key_pos,
        scales,
        pages.rows,
        pages.scales,
        slots,
        *pages.strides,
        pages.page_rows,
        dims.scale_offset,
        LATENT=dims.latent,
        POS=dims.pos,
        HEADS=dims.heads,
        BLOCK_H=BLOCK_H,
        num_warps=4,
    )


def _decode(
    pages: _Pages,
    step,
    query_content: torch.Tensor,
    query_pos: torch.Tensor,
    k_absorb: torch.Tensor,
    v_absorb: torch.Tensor,
    scale: float,
    dims: Dims,
    output: torch.Tensor,
) -> None:
    rows = query_content.shape[0]
    splits = split_count(rows)
    partials = torch.empty(
        (rows * splits, dims.heads, dims.latent + 1),
        dtype=torch.float32,
        device=query_content.device,
    )
    absorbed = torch.bmm(query_content.permute(1, 0, 2), k_absorb)
    kernel.decode_stage1[(rows, splits)](
        absorbed,
        query_pos,
        pages.rows,
        pages.scales,
        step.block_table,
        step.seq_lens,
        step.seq_lens,
        step.seq_lens,
        partials,
        absorbed.stride(0),
        absorbed.stride(1),
        query_pos.stride(0),
        query_pos.stride(1),
        *pages.strides,
        step.block_table.stride(0),
        partials.stride(0),
        partials.stride(1),
        scale,
        dims.scale_offset,
        pages.page_rows,
        LATENT=dims.latent,
        POS=dims.pos,
        HEADS=dims.heads,
        BLOCK_H=BLOCK_H,
        BLOCK_N=BLOCK_N,
        MIN_SPLIT_TOKENS=MIN_SPLIT_TOKENS,
        MAX_SPLITS=splits,
        IDENTITY=True,
        num_warps=STAGE1_WARPS,
        num_stages=STAGE1_STAGES,
    )
    kernel.decode_combine[(cdiv(rows, BLOCK_M), dims.heads)](
        partials,
        v_absorb,
        step.seq_lens,
        step.seq_lens,
        step.seq_lens,
        output,
        rows,
        partials.stride(0),
        partials.stride(1),
        v_absorb.stride(0),
        v_absorb.stride(1),
        output.stride(0),
        LATENT=dims.latent,
        VALUE=dims.value,
        BLOCK_M=BLOCK_M,
        BLOCK_V=BLOCK_V,
        MIN_SPLIT_TOKENS=MIN_SPLIT_TOKENS,
        MAX_SPLITS=splits,
        IDENTITY=True,
        num_warps=COMBINE_WARPS,
    )


def _group_sources(
    block_table: torch.Tensor,
    first_request: int,
    cu: torch.Tensor,
    total: int,
    page_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = torch.arange(total, device=cu.device)
    local = torch.searchsorted(cu, rows, right=True) - 1
    within = rows - cu[local]
    return (
        block_table[first_request + local, within // page_rows],
        within % page_rows,
    )


def _gather(
    pages: _Pages,
    block_of_row: torch.Tensor,
    offset_of_row: torch.Tensor,
    latent: torch.Tensor,
    key_pos: torch.Tensor,
    tokens: int,
    dims: Dims,
) -> None:
    kernel.gather_rows[(tokens,)](
        pages.rows,
        block_of_row,
        offset_of_row,
        latent,
        key_pos,
        tokens,
        pages.strides[0],
        pages.strides[1],
        LATENT=dims.latent,
        POS=dims.pos,
        num_warps=4,
    )


@dataclass
class _Group:
    requests: range
    query: slice
    longest_query: int
    context: int
    longest: int
    cu_at: int
    uncached: bool = False


@dataclass
class PrefillPlan:
    groups: list[_Group]
    cu: torch.Tensor
    empty_rows: bool


def plan_prefill(
    starts: list[int], lengths: list[int], budget: int
) -> tuple[list[_Group], list[list[int]]]:
    groups: list[_Group] = []
    cu_q: list[int] = []
    cu_k: list[int] = []
    first = 0
    while first < len(lengths):
        if starts[first] == starts[first + 1] or lengths[first] == 0:
            first += 1
            continue
        last, context, longest, longest_query = first, 0, 0, 0
        uncached = True
        while last < len(lengths):
            rows = starts[last + 1] - starts[last]
            if rows == 0 or lengths[last] == 0:
                break
            if last > first and context + lengths[last] > budget:
                break
            if rows != lengths[last]:
                uncached = False
            context += lengths[last]
            longest = max(longest, lengths[last])
            longest_query = max(longest_query, rows)
            last += 1
        groups.append(
            _Group(
                requests=range(first, last),
                query=slice(starts[first], starts[last]),
                longest_query=longest_query,
                context=context,
                longest=longest,
                cu_at=len(cu_q),
                uncached=uncached,
            )
        )
        base = starts[first]
        cu_q.extend(starts[row] - base for row in range(first, last + 1))
        running = 0
        cu_k.append(0)
        for row in range(first, last):
            running += lengths[row]
            cu_k.append(running)
        first = last
    return groups, [cu_q, cu_k]


def _prefill(
    pages: _Pages,
    step,
    query_content: torch.Tensor,
    query_pos: torch.Tensor,
    step_expanded: torch.Tensor,
    step_key_pos: torch.Tensor,
    up_weight: torch.Tensor,
    content_norm_weight: torch.Tensor,
    scale: float,
    eps: float,
    dims: Dims,
    output: torch.Tensor,
) -> None:
    starts = step.query_start_loc_cpu
    if (
        not torch.compiler.is_compiling()
        and int(starts[-1]) > query_content.shape[0]
    ):
        raise ValueError(
            "query row count and query_start_loc disagree: "
            f"{query_content.shape[0]} rows, offsets {starts.tolist()}, "
            f"context lengths {step.seq_lens_cpu.tolist()}"
        )
    query = torch.cat([query_content, query_pos], dim=-1)
    pos_block = triton.next_power_of_2(dims.pos)
    fa_ver = _fa_version(dims.content + dims.pos, dims.value)
    for group in step.prefill.groups:
        total = group.context
        if not torch.compiler.is_compiling():
            widest = (group.longest - 1) // pages.page_rows
            if widest >= step.block_table.shape[1]:
                raise ValueError(
                    f"context of {group.longest} rows requires block table "
                    f"column {widest}, table width is {step.block_table.shape[1]}"
                )
        if group.uncached:
            expanded = step_expanded[group.query]
            key_pos = step_key_pos[group.query]
        else:
            latent = query.new_empty((total, dims.latent))
            key_pos = query.new_empty((total, dims.pos))
            block_of_row, offset_of_row = _group_sources(
                step.block_table,
                group.requests.start,
                step.prefill.cu[
                    1, group.cu_at : group.cu_at + len(group.requests) + 1
                ],
                total,
                pages.page_rows,
            )
            _gather(
                pages, block_of_row, offset_of_row, latent, key_pos, total, dims
            )
            expanded = F.linear(latent, up_weight)
        if key_pos.stride(-1) != 1:
            key_pos = key_pos.contiguous()
        key = expanded.new_empty((total, dims.heads, dims.content + dims.pos))
        kernel.kcontent_and_pos[(triton.cdiv(total * dims.heads, 64),)](
            expanded,
            content_norm_weight,
            key_pos,
            key,
            total * dims.heads,
            key_pos.stride(0),
            eps,
            HEADS=dims.heads,
            CONTENT=dims.content,
            POS=dims.pos,
            IN_STRIDE=dims.content + dims.value,
            OUT_STRIDE=dims.content + dims.pos,
            XBLOCK=64,
            R0_BLOCK=64,
            POS_BLOCK=pos_block,
            num_warps=16,
            enable_fp_fusion=True,
        )
        value = expanded.view(total, dims.heads, dims.content + dims.value)[
            :, :, dims.content :
        ]
        count = len(group.requests) + 1
        output[group.query] = flash_attn_varlen_func(
            q=query[group.query],
            k=key,
            v=value,
            max_seqlen_q=group.longest_query,
            cu_seqlens_q=step.prefill.cu[0, group.cu_at : group.cu_at + count],
            max_seqlen_k=group.longest,
            cu_seqlens_k=step.prefill.cu[1, group.cu_at : group.cu_at + count],
            softmax_scale=scale,
            causal=True,
            num_splits=1,
            fa_version=fa_ver,
        ).reshape(-1, dims.heads * dims.value)


def attend(
    step,
    cache: torch.Tensor,
    query_content: torch.Tensor,
    query_pos: torch.Tensor,
    latent: torch.Tensor,
    key_pos: torch.Tensor,
    up_weight: torch.Tensor,
    content_norm_weight: torch.Tensor,
    k_absorb: torch.Tensor,
    v_absorb: torch.Tensor,
    w_k_up: torch.Tensor,
    scale: float,
    eps: float,
    dims: Dims,
    out: torch.Tensor | None = None,
    name: str | None = None,
) -> torch.Tensor:
    rows = latent.shape[0]
    pages = _Pages(cache, dims)
    slots = step.slot_mapping
    if slots.numel() < rows:
        held = slots.new_full((rows,), -1)
        held[: slots.numel()] = slots
        slots = held
    elif slots.numel() > rows:
        raise ValueError(
            f"step has {rows} rows but {step.slot_mapping.numel()} slots "
            f"(pure_decode={step.pure_decode}, layer={name})"
        )

    if step.pure_decode:
        k_proj = F.linear(latent, w_k_up)
        scales = _content_scales(k_proj, rows, dims, eps, stride=dims.content)
        _store(pages, latent, key_pos, scales, slots, dims)
        output = (
            out
            if out is not None
            else latent.new_empty((rows, dims.heads * dims.value))
        )
        _decode(
            pages,
            step,
            query_content,
            query_pos,
            k_absorb,
            v_absorb,
            scale,
            dims,
            output,
        )
        return output

    expanded = F.linear(latent, up_weight)
    scales = _content_scales(
        expanded, rows, dims, eps, stride=dims.content + dims.value
    )
    _store(pages, latent, key_pos, scales, slots, dims)

    padded = (
        step.prefill is not None
        and step.query_start_loc_cpu is not None
        and int(step.query_start_loc_cpu[-1]) < rows
    )
    empty = (step.prefill is not None and step.prefill.empty_rows) or padded
    if out is not None:
        output = out
        if empty:
            output.zero_()
    elif empty:
        output = latent.new_zeros((rows, dims.heads * dims.value))
    else:
        output = latent.new_empty((rows, dims.heads * dims.value))

    _prefill(
        pages,
        step,
        query_content,
        query_pos,
        expanded,
        key_pos,
        up_weight,
        content_norm_weight,
        scale,
        eps,
        dims,
        output,
    )
    return output
