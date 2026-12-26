# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged latent MLA storage, absorbed decode attention, and grouped prefill.

Purpose and Design
------------------
Each cached MLA row holds `latent` compressed KV slots, `pos` shared RoPE
key slots, and `heads` float32 inverse-RMS content scales, padded to a
multiple of `ROW_ALIGNMENT_SLOTS` (768) so attention pages divide hybrid GDN
state pages evenly.

On decode steps, `attend` projects only the key-content columns `w_k_up` to
compute per-head content scales for the newly stored row, then scores queries
against cached latents in absorbed space using `decode_stage1` and
`decode_combine`.

On prefill and mixed steps, `attend` projects `up_weight` once for the
scheduled rows, stores the rows into the paged cache, and executes grouped
varlen FlashAttention. Prefill groups without prior cached context reuse the
already-computed `expanded` projection and `key_pos` tensor directly instead
of gathering them back from the cache and projecting a second time.

Public Classes and Functions
----------------------------
- `Dims(heads, content, value, latent, pos)`: Dimension record for one MLA
  layer; `scale_offset` gives the float32 offset of the stored RMS scales.
- `PrefillPlan(groups, cu, empty_rows)`: Per-step grouped FlashAttention plan
  carrying device cumulative sequence lengths `cu [2, count]`.
- `page_row_slots(latent, pos, heads) -> int`: Padded slot width of one MLA
  cache row.
- `split_count(rows) -> int`: Maximum split-K degree launched for `rows`
  decode requests.
- `absorb(up_weight, content_norm_weight, dims)
  -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]`:
  Returns `(k_absorb, v_absorb, w_k_up)` folded once after weight loading.
- `plan_prefill(starts, lengths, budget) -> tuple[list[_Group], list[list[int]]]`:
  Partitions attendable requests into groups bounded by `budget` context rows.
- `attend(...) -> torch.Tensor`: Stores the step's rows and computes either
  absorbed decode attention or grouped varlen prefill attention, returning
  `[rows, heads * value]`.

Usage
-----
::

    k_absorb, v_absorb, w_k_up = absorb(kv_up_w, k_norm_w, dims)
    out = attend(
        step,
        cache,
        q_c,
        q_p,
        latent,
        k_p,
        kv_up_w,
        k_norm_w,
        k_absorb,
        v_absorb,
        w_k_up,
        scale,
        eps,
        dims,
        out=output,
    )
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from vllm.triton_utils import triton
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
from vllm.vllm_flash_attn import flash_attn_varlen_func

from .ops import latent_mla_kernels as kernel

_FA_VERSIONS: dict[tuple[int, int], int | None] = {}
_DEVICE_PROPS: dict[int, tuple[tuple[int, int], int]] = {}

MIN_SPLIT_TOKENS = 512
MAX_SPLITS = 8
SPLIT_LADDER = ((2, 64), (8, 32), (32, 16))
MIN_SPLIT_LADDER = ((2, 128), (8, 256))

BLOCK_H = 16
BLOCK_N = 64
BLOCK_M = 16
BLOCK_V = 64
STAGE1_WARPS = 4
STAGE1_STAGES = 2
COMBINE_WARPS = 4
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


def min_split_tokens(rows: int) -> int:
    for upto, tokens in MIN_SPLIT_LADDER:
        if rows <= upto:
            return tokens
    return MIN_SPLIT_TOKENS


@dataclass(frozen=True)
class Dims:
    heads: int
    content: int
    value: int
    latent: int
    pos: int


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


def _device_info(device: torch.device) -> tuple[tuple[int, int], int]:
    idx = device.index or 0
    info = _DEVICE_PROPS.get(idx)
    if info is None:
        props = torch.cuda.get_device_properties(idx)
        info = ((props.major, props.minor), props.multi_processor_count)
        _DEVICE_PROPS[idx] = info
    return info


class _Pages:
    def __init__(self, cache: torch.Tensor, dims: Dims) -> None:
        raw_rows = cache.squeeze(1)
        raw_scales = cache.view(torch.float32).squeeze(1)
        if raw_rows.stride(2) != 1 or raw_scales.stride(2) != 1:
            raise ValueError("latent MLA cache row must be contiguous")
        num_blocks, page_rows, row_slots = raw_rows.shape
        if raw_rows.stride(1) != row_slots:
            raise ValueError("latent MLA cache block rows must be contiguous")
        kv_stride = ((dims.latent + dims.pos + 1) // 2) * 2
        scale_slots = row_slots // 2
        if kv_stride // 2 + dims.heads > scale_slots:
            raise ValueError("latent MLA cache row is too narrow for planar scales")
        stride_block = raw_rows.stride(0)
        stride_scale_block = raw_scales.stride(0)
        self.rows = torch.as_strided(
            raw_rows,
            size=(num_blocks, page_rows, kv_stride),
            stride=(stride_block, kv_stride, 1),
        )
        self.scales = raw_scales
        self.page_rows = page_rows
        self.scale_offset = page_rows * (kv_stride // 2)
        self.strides = (
            stride_block,
            kv_stride,
            stride_scale_block,
            dims.heads,
        )


def _store_with_scales(
    pages: _Pages,
    k_proj: torch.Tensor,
    latent: torch.Tensor,
    key_pos: torch.Tensor,
    slots: torch.Tensor,
    dims: Dims,
    eps: float,
    head_stride: int,
) -> None:
    rows = latent.shape[0]
    if not rows:
        return
    kernel.store_rows_with_scales[(rows,)](
        k_proj,
        latent,
        key_pos,
        pages.rows,
        pages.scales,
        slots,
        k_proj.stride(0),
        *pages.strides,
        pages.page_rows,
        pages.scale_offset,
        eps,
        LATENT=dims.latent,
        POS=dims.pos,
        HEADS=dims.heads,
        CONTENT=dims.content,
        HEAD_STRIDE=head_stride,
        BLOCK_H=triton.next_power_of_2(dims.heads),
        CONTENT_BLOCK=triton.next_power_of_2(dims.content),
        num_warps=8,
    )


def _hopper_planar_decode_rows(
    pages: _Pages,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    q_in: torch.Tensor,
    query_pos: torch.Tensor,
    k_absorb: torch.Tensor,
    v_absorb: torch.Tensor,
    scale: float,
    dims: Dims,
    output: torch.Tensor,
    b_ptr: torch.Tensor,
    t_ptr: torch.Tensor,
    identity: bool,
    sm_count: int,
) -> None:
    from triton.tools.tensor_descriptor import TensorDescriptor

    rows = q_in.shape[0]
    page_rows = pages.page_rows
    cap_tiles = max(1, cdiv(block_table.size(1) * page_rows, 64))
    base_splits = max(1, min(128, sm_count // rows))
    max_tps = 8 if rows == 1 else 64
    max_splits = min(128, max(base_splits, 1024 // rows))
    cap_splits = max(1, cdiv(cap_tiles, 4))
    num_splits = max(
        1,
        min(max_splits, max(base_splits, cdiv(cap_tiles, max_tps)), cap_splits),
    )

    absorbed = torch.bmm(q_in.permute(1, 0, 2), k_absorb)
    partial = torch.empty(
        (rows, num_splits, 24, 512),
        dtype=torch.float32,
        device=q_in.device,
    )
    split_lse = torch.empty(
        (2, rows, num_splits, 24),
        dtype=torch.float32,
        device=q_in.device,
    )
    use_tma = rows > 1
    content_desc = (
        TensorDescriptor.from_tensor(pages.rows, [1, 64, 512]) if use_tma else None
    )
    pos_desc = (
        TensorDescriptor.from_tensor(pages.rows, [1, 64, 64]) if use_tma else None
    )
    kernel.hopper_decode_stage1[(num_splits, rows)](
        absorbed,
        query_pos,
        pages.rows,
        pages.scales,
        block_table,
        seq_lens,
        b_ptr,
        t_ptr,
        partial,
        split_lse,
        content_desc,
        pos_desc,
        absorbed.stride(0),
        absorbed.stride(1),
        query_pos.stride(0),
        query_pos.stride(1),
        *pages.strides,
        block_table.stride(0),
        page_rows,
        pages.scale_offset,
        scale * math.log2(math.e),
        base_splits,
        max_tps,
        num_splits,
        USE_TMA=use_tma,
        IDENTITY=identity,
        num_warps=4,
        num_stages=2,
    )
    attended = torch.empty((24, rows, 512), dtype=q_in.dtype, device=q_in.device)
    kernel.hopper_decode_merge[(rows * 24, 8)](
        partial,
        split_lse,
        seq_lens,
        b_ptr,
        attended,
        rows,
        rows * num_splits * 24,
        base_splits,
        max_tps,
        num_splits,
        CHUNK=16,
        IDENTITY=identity,
        num_warps=4,
    )
    if identity and rows > 32:
        torch.bmm(
            attended,
            v_absorb,
            out=output.view(rows, 24, 256).transpose(0, 1),
        )
    else:
        kernel.restore_decode_value_kernel[(24, cdiv(rows, 16), 256 // 64)](
            attended,
            v_absorb,
            t_ptr,
            output,
            rows,
            attended.stride(0),
            attended.stride(1),
            v_absorb.stride(0),
            v_absorb.stride(1),
            output.stride(0),
            HEADS=24,
            RANK=512,
            VALUE=256,
            BN=64,
            BK=64,
            IDENTITY=identity,
            num_warps=4,
        )


def _decode_rows(
    pages: _Pages,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    query_content: torch.Tensor,
    query_pos: torch.Tensor,
    k_absorb: torch.Tensor,
    v_absorb: torch.Tensor,
    scale: float,
    dims: Dims,
    output: torch.Tensor,
    batch_rows: torch.Tensor | None = None,
    token_rows: torch.Tensor | None = None,
) -> None:
    identity = batch_rows is None or token_rows is None
    q_in = query_content if identity else query_content.index_select(0, token_rows)
    rows = q_in.shape[0]
    if rows == 0:
        return
    b_ptr = seq_lens if identity else batch_rows
    t_ptr = seq_lens if identity else token_rows
    if q_in.is_cuda:
        cc, sm_count = _device_info(q_in.device)
        if (
            cc[0] == 9
            and dims.heads == 24
            and dims.latent == 512
            and dims.pos == 64
            and dims.value == 256
            and pages.page_rows % 64 == 0
            and q_in.dtype == torch.bfloat16
            and query_pos.stride(-1) == 1
            and pages.rows.data_ptr() % 16 == 0
        ):
            _hopper_planar_decode_rows(
                pages,
                block_table,
                seq_lens,
                q_in,
                query_pos,
                k_absorb,
                v_absorb,
                scale,
                dims,
                output,
                b_ptr,
                t_ptr,
                identity,
                sm_count,
            )
            return
    splits = split_count(rows)
    min_tokens = min_split_tokens(rows)
    h_groups = cdiv(dims.heads, BLOCK_H)
    partials = torch.empty(
        (rows * splits, dims.heads, dims.latent + 1),
        dtype=torch.float32,
        device=query_content.device,
    )
    absorbed = torch.bmm(q_in.permute(1, 0, 2), k_absorb)
    kernel.decode_stage1[(rows * h_groups, splits)](
        absorbed,
        query_pos,
        pages.rows,
        pages.scales,
        block_table,
        seq_lens,
        b_ptr,
        t_ptr,
        partials,
        absorbed.stride(0),
        absorbed.stride(1),
        query_pos.stride(0),
        query_pos.stride(1),
        *pages.strides,
        block_table.stride(0),
        partials.stride(0),
        partials.stride(1),
        scale,
        pages.scale_offset,
        pages.page_rows,
        LATENT=dims.latent,
        POS=dims.pos,
        HEADS=dims.heads,
        BLOCK_H=BLOCK_H,
        H_GROUPS=h_groups,
        BLOCK_N=BLOCK_N,
        MIN_SPLIT_TOKENS=min_tokens,
        MAX_SPLITS=splits,
        IDENTITY=identity,
        PAGE_ALIGNED=(pages.page_rows % BLOCK_N == 0),
        num_warps=STAGE1_WARPS,
        num_stages=STAGE1_STAGES,
    )
    v_tiles = cdiv(dims.value, BLOCK_V)
    kernel.decode_combine[(cdiv(rows, BLOCK_M), dims.heads * v_tiles)](
        partials,
        v_absorb,
        seq_lens,
        b_ptr,
        t_ptr,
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
        V_TILES=v_tiles,
        BLOCK_N=BLOCK_N,
        MIN_SPLIT_TOKENS=min_tokens,
        MAX_SPLITS=splits,
        IDENTITY=identity,
        num_warps=COMBINE_WARPS,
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
    _decode_rows(
        pages,
        step.block_table,
        step.seq_lens,
        query_content,
        query_pos,
        k_absorb,
        v_absorb,
        scale,
        dims,
        output,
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
    decode_count: int = 0
    decode_identity: bool = True
    decode_batch_rows: torch.Tensor | None = None
    decode_token_rows: torch.Tensor | None = None


def plan_mixed_prefill(
    starts: list[int],
    lengths: list[int],
    budget: int,
    split_single_query: bool = True,
) -> tuple[list[_Group], list[list[int]], list[int], list[int]]:
    groups: list[_Group] = []
    cu_q: list[int] = []
    cu_k: list[int] = []
    decode_reqs: list[int] = []
    decode_tokens: list[int] = []
    first = 0
    while first < len(lengths):
        q_first = starts[first + 1] - starts[first]
        if q_first == 0 or lengths[first] == 0:
            first += 1
            continue
        if split_single_query and q_first == 1 and lengths[first] > 1:
            decode_reqs.append(first)
            decode_tokens.append(starts[first])
            first += 1
            continue
        last, context, longest, longest_query = first, 0, 0, 0
        uncached = True
        while last < len(lengths):
            rows = starts[last + 1] - starts[last]
            if rows == 0 or lengths[last] == 0:
                break
            if split_single_query and rows == 1 and lengths[last] > 1:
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
    return groups, [cu_q, cu_k], decode_reqs, decode_tokens


def plan_prefill(
    starts: list[int], lengths: list[int], budget: int
) -> tuple[list[_Group], list[list[int]]]:
    groups, cu, _, _ = plan_mixed_prefill(
        starts, lengths, budget, split_single_query=False
    )
    return groups, cu


def _prefill(
    pages: _Pages,
    step,
    query_content: torch.Tensor,
    query_pos: torch.Tensor,
    step_expanded: torch.Tensor | None,
    step_key_pos: torch.Tensor,
    up_weight: torch.Tensor,
    content_norm_weight: torch.Tensor,
    k_absorb: torch.Tensor,
    v_absorb: torch.Tensor,
    scale: float,
    eps: float,
    dims: Dims,
    output: torch.Tensor,
) -> None:
    starts = step.query_start_loc_cpu
    if not torch.compiler.is_compiling() and int(starts[-1]) > query_content.shape[0]:
        raise ValueError(
            "query row count and query_start_loc disagree: "
            f"{query_content.shape[0]} rows, offsets {starts.tolist()}, "
            f"context lengths {step.seq_lens_cpu.tolist()}"
        )
    plan = step.prefill
    if plan.decode_count > 0:
        if plan.decode_identity:
            n_dec = plan.decode_count
            _decode_rows(
                pages,
                step.block_table[:n_dec],
                step.seq_lens[:n_dec],
                query_content[:n_dec],
                query_pos[:n_dec],
                k_absorb,
                v_absorb,
                scale,
                dims,
                output[:n_dec],
            )
        else:
            _decode_rows(
                pages,
                step.block_table,
                step.seq_lens,
                query_content,
                query_pos,
                k_absorb,
                v_absorb,
                scale,
                dims,
                output,
                batch_rows=plan.decode_batch_rows,
                token_rows=plan.decode_token_rows,
            )
    if not plan.groups:
        return

    pos_block = triton.next_power_of_2(dims.pos)
    fa_ver = _fa_version(dims.content + dims.pos, dims.value)
    if fa_ver is None:
        raise RuntimeError(
            "Sage-NCP latent MLA prefill needs vLLM FlashAttention, but no "
            f"installed version supports head sizes "
            f"({dims.content + dims.pos}, {dims.value})"
        )
    for group in plan.groups:
        total = group.context
        if not torch.compiler.is_compiling():
            widest = (group.longest - 1) // pages.page_rows
            if widest >= step.block_table.shape[1]:
                raise ValueError(
                    f"context of {group.longest} rows requires block table "
                    f"column {widest}, table width is {step.block_table.shape[1]}"
                )
        if group.uncached:
            assert step_expanded is not None
            expanded = step_expanded[group.query]
            key_pos = step_key_pos[group.query]
        else:
            latent = query_content.new_empty((total, dims.latent))
            key_pos = query_content.new_empty((total, dims.pos))
            block_of_row, offset_of_row = _group_sources(
                step.block_table,
                group.requests.start,
                plan.cu[1, group.cu_at : group.cu_at + len(group.requests) + 1],
                total,
                pages.page_rows,
            )
            _gather(pages, block_of_row, offset_of_row, latent, key_pos, total, dims)
            del block_of_row, offset_of_row
            expanded = F.linear(latent, up_weight)
            del latent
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
        q_group = torch.cat(
            [query_content[group.query], query_pos[group.query]], dim=-1
        )
        count = len(group.requests) + 1
        output[group.query] = flash_attn_varlen_func(
            q=q_group,
            k=key,
            v=value,
            max_seqlen_q=group.longest_query,
            cu_seqlens_q=plan.cu[0, group.cu_at : group.cu_at + count],
            max_seqlen_k=group.longest,
            cu_seqlens_k=plan.cu[1, group.cu_at : group.cu_at + count],
            softmax_scale=scale,
            causal=True,
            num_splits=1,
            fa_version=fa_ver,
        ).reshape(-1, dims.heads * dims.value)
        del q_group, key, value, expanded, key_pos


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
        _store_with_scales(
            pages,
            k_proj,
            latent,
            key_pos,
            slots,
            dims,
            eps,
            head_stride=dims.content,
        )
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

    need_expanded = step.prefill is not None and any(
        g.uncached for g in step.prefill.groups
    )
    if need_expanded:
        expanded: torch.Tensor | None = F.linear(latent, up_weight)
        _store_with_scales(
            pages,
            expanded,
            latent,
            key_pos,
            slots,
            dims,
            eps,
            head_stride=dims.content + dims.value,
        )
    else:
        expanded = None
        k_proj = F.linear(latent, w_k_up)
        _store_with_scales(
            pages,
            k_proj,
            latent,
            key_pos,
            slots,
            dims,
            eps,
            head_stride=dims.content,
        )
        del k_proj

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
        k_absorb,
        v_absorb,
        scale,
        eps,
        dims,
        output,
    )
    return output
