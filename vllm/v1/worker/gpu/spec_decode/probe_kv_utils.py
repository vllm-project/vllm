# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Disjoint KV-pool, writable-block, and Mamba state-slot staging for AV probes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.input_batch import InputBatch


def _is_mamba_kv_group(group: Any) -> bool:
    if group is None:
        return False
    from vllm.v1.kv_cache_interface import MambaSpec

    return any(isinstance(s, MambaSpec) for s in group.kv_cache_specs.values())


def _is_dummy_kv_group_eligible(group: Any, slot_enabled: bool) -> bool:
    if group is None:
        return slot_enabled
    return bool(group.uses_slot_mapping) and not _is_mamba_kv_group(group)


def _dummy_attn_group_weight(
    group: Any, *, ref_context_len: int = 0, decode_width: int = 1
) -> int:
    """Page demand per request at `(ref_context_len, decode_width)`."""
    if group is None or ref_context_len <= 0:
        return 1
    bs = max(1, int(group.block_size))
    win = int(group.sliding_window_reach)
    eff_l0 = min(ref_context_len, win) if win > 0 else ref_context_len
    return max(1, cdiv(eff_l0 + max(1, int(decode_width)), bs))


def _partition_dummy_pool_ranges(
    pool_members: Sequence[tuple[int, int]] | Sequence[tuple[int, int, int]],
    *,
    reserved_blocks: int,
    require_disjoint_non_null: bool = False,
) -> dict[int, tuple[int, int]] | None:
    """Assign each eligible group sharing a KV pool a static disjoint `[lo, hi)`.

    When per-group positive integer weights `w_i` are supplied and
    `usable >= sum(w_i)`, slices are proportional to `w_i`, guaranteeing
    `hi_i - lo_i >= B * w_i` whenever `usable >= B * sum(w_i)`.
    """
    n = len(pool_members)
    pool_blocks = min(m[1] for m in pool_members)
    weights = [max(1, int(m[2])) if len(m) >= 3 else 1 for m in pool_members]
    total_weight = sum(weights)
    reserved = max(0, int(reserved_blocks))
    if pool_blocks >= reserved + total_weight:
        usable = pool_blocks - reserved
    elif pool_blocks >= reserved + n:
        usable = pool_blocks - reserved
        weights, total_weight = [1] * n, n
    elif require_disjoint_non_null:
        return None
    elif pool_blocks >= n:
        reserved, usable = 0, pool_blocks
        weights, total_weight = [1] * n, n
    else:
        return {m[0]: (0, pool_blocks) for m in pool_members}
    ranges: dict[int, tuple[int, int]] = {}
    prefix = 0
    for member, w in zip(pool_members, weights):
        lo = reserved + (prefix * usable) // total_weight
        prefix += w
        hi = reserved + (prefix * usable) // total_weight
        ranges[member[0]] = (lo, hi)
    return ranges


@dataclass(frozen=True, slots=True)
class DummyMambaGroupSlotSpec:
    """Disjoint pool-0 slot layout for one Mamba/GDN/ShortConv KV group."""

    group_idx: int
    block_size: int
    prefix_caching: bool
    n_cols: int
    base_slot: int


@dataclass(frozen=True, slots=True)
class DummyMambaSlotPlan:
    """Static pool-0 partition shared across AV probe sizing, assignment, cleanup."""

    groups: tuple[DummyMambaGroupSlotSpec, ...]
    max_num_reqs: int
    reserved_pool0_blocks: int


def build_dummy_mamba_slot_plan(
    kv_cache_groups: Sequence[Any] | None,
    committed_blocks: int,
    max_num_reqs: int,
    *,
    ref_context_len: int = 0,
    decode_width: int = 1,
) -> DummyMambaSlotPlan | None:
    """Build one static, disjoint pool-0 slot plan for all Mamba groups.

    Every non-host Mamba group receives its own non-overlapping slice of
    distinct speculative checkpoint slots in `[1, reserved_pool0_blocks)`,
    keeping overlaid Mamba groups disjoint from each other and keeping all
    Attention groups strictly in `[reserved_pool0_blocks, committed_blocks)`.
    When `ref_context_len > 0`, reserves enough pool-0 Attention blocks per
    request so `L0` decode probes fit without wrapping Attention pages.
    Returns `None` if no non-host Mamba groups exist or if pool 0 cannot fit
    even one request's distinct checkpoint columns plus its pool-0 Attention
    blocks.
    """
    if not kv_cache_groups or committed_blocks <= 1 or max_num_reqs <= 0:
        return None
    raw_groups: list[tuple[int, int, bool, int]] = []
    attn_blocks_per_req = 0
    ref_ctx = max(0, int(ref_context_len))
    eff_q = max(1, int(decode_width))
    for idx, grp in enumerate(kv_cache_groups):
        if grp.host_resident:
            continue
        if _is_mamba_kv_group(grp):
            params = grp.manager_config.params
            prefix_caching = bool(params.enable_prefix_caching)
            num_spec_blocks = max(0, int(params.num_speculative_blocks))
            raw_groups.append(
                (idx, max(1, int(grp.block_size)), prefix_caching, 1 + num_spec_blocks)
            )
        elif _is_dummy_kv_group_eligible(grp, True):
            attn_blocks_per_req += _dummy_attn_group_weight(
                grp, ref_context_len=ref_ctx, decode_width=eff_q
            )
    if not raw_groups:
        return None

    sum_cols = sum(n_cols for _, _, _, n_cols in raw_groups)
    # Cap probe concurrency so every profiled request receives strictly
    # distinct speculative checkpoint columns across all Mamba groups while
    # leaving enough blocks per request for each Attention group in pool 0.
    blocks_per_req = sum_cols + attn_blocks_per_req
    max_fit_reqs = (committed_blocks - 1) // blocks_per_req
    if max_fit_reqs < 1:
        return None
    plan_max_reqs = min(max_num_reqs, max_fit_reqs)

    specs: list[DummyMambaGroupSlotSpec] = []
    cursor = 1
    for g_idx, bs, prefix_caching, n_cols in raw_groups:
        specs.append(
            DummyMambaGroupSlotSpec(
                group_idx=g_idx,
                block_size=bs,
                prefix_caching=prefix_caching,
                n_cols=n_cols,
                base_slot=cursor,
            )
        )
        cursor += plan_max_reqs * n_cols
    return DummyMambaSlotPlan(
        groups=tuple(specs),
        max_num_reqs=plan_max_reqs,
        reserved_pool0_blocks=cursor,
    )


def populate_dummy_mamba_state_slots(
    input_batch: InputBatch,
    input_block_tables: Sequence[torch.Tensor],
    plan: DummyMambaSlotPlan,
) -> None:
    """Write each Mamba group's disjoint active state slots (for any L >= 0)."""
    num_reqs = min(input_batch.num_reqs, plan.max_num_reqs)
    if num_reqs <= 0:
        return
    seq_lens = input_batch.seq_lens[:num_reqs]
    for spec in plan.groups:
        if spec.group_idx >= len(input_block_tables):
            continue
        block_table = input_block_tables[spec.group_idx]
        n_cols = min(spec.n_cols, block_table.shape[1])
        if n_cols <= 0:
            continue
        slots = torch.arange(
            spec.base_slot,
            spec.base_slot + num_reqs * n_cols,
            dtype=block_table.dtype,
            device=block_table.device,
        ).view(num_reqs, n_cols)
        if spec.prefix_caching:
            first_col = ((seq_lens - 1).clamp(min=0) // spec.block_size).to(torch.int64)
            max_start = max(0, block_table.shape[1] - n_cols)
            first_col = first_col.clamp(max=max_start)
            col_idx = first_col.unsqueeze(1) + torch.arange(
                n_cols, dtype=torch.int64, device=block_table.device
            ).unsqueeze(0)
            block_table[:num_reqs].scatter_(1, col_idx, slots)
        else:
            block_table[:num_reqs, :n_cols].copy_(slots)


def get_dummy_pool0_capacities(
    kv_cache_groups: Sequence[Any] | None,
    committed_blocks: int,
    *,
    reserved_blocks: int = 1,
    ref_context_len: int = 0,
    decode_width: int = 1,
) -> list[tuple[int, int, int]]:
    """Per-group disjoint `(blocks, block_size, swa_window)` capacities in pool 0."""
    if not kv_cache_groups or committed_blocks <= 0:
        return []
    members: list[tuple[int, int, int]] = []
    group_meta: dict[int, tuple[int, int]] = {}
    for idx, grp in enumerate(kv_cache_groups):
        if grp.host_resident or not _is_dummy_kv_group_eligible(grp, True):
            continue
        w = _dummy_attn_group_weight(
            grp, ref_context_len=ref_context_len, decode_width=decode_width
        )
        members.append((idx, int(committed_blocks), w))
        group_meta[idx] = (
            int(grp.block_size),
            int(grp.sliding_window_reach),
        )
    if not members:
        return []
    slices = _partition_dummy_pool_ranges(members, reserved_blocks=reserved_blocks)
    return [
        (max(1, slices[idx][1] - slices[idx][0]), *group_meta[idx])
        for idx, _, _ in members
    ]


def _plan_dummy_writable_blocks(
    block_tables: BlockTables,
    num_kv_blocks_per_group: Sequence[int],
    *,
    num_reqs: int,
    query_len: int,
    context_len: int,
    max_model_len: int,
    input_block_tables: Sequence[torch.Tensor] | None = None,
    kv_cache_groups: Sequence[Any] | None = None,
    avoid_null_block: bool = True,
    extra_write_tokens: int = 0,
    reserved_pool0_blocks: int | None = None,
    ref_context_len: int = 0,
    decode_width: int = 1,
) -> (
    tuple[
        int,
        list[
            tuple[
                torch.Tensor,
                int,
                int,
                int,
                bool,
                tuple[int, int, int] | None,
            ]
        ],
    ]
    | None
):
    """Plan eligible attention groups, static disjoint pool slices, and optional
    non-null writable ranges; returns `None` if `avoid_null_block` cannot fit.
    """
    if input_block_tables is None:
        input_block_tables = block_tables.input_block_tables
    if not input_block_tables:
        return 0, []

    eff_context_len = max(min(context_len, max_model_len - query_len), 0)
    write_span = max(query_len + max(int(extra_write_tokens), 0), 1)
    slot_enabled_cpu = block_tables._slot_mapping_enabled
    eligible: list[tuple[int, torch.Tensor, int, bool]] = []
    pool_members: dict[int, list[tuple[int, int, int]]] = {}
    for idx, (block_table, block_size, num_kv_blocks) in enumerate(
        zip(input_block_tables, block_tables.block_sizes, num_kv_blocks_per_group)
    ):
        group = (
            kv_cache_groups[idx]
            if kv_cache_groups is not None and idx < len(kv_cache_groups)
            else None
        )
        slot_ok = bool(slot_enabled_cpu[idx]) if idx < len(slot_enabled_cpu) else True
        if not _is_dummy_kv_group_eligible(group, slot_ok):
            continue
        if num_kv_blocks <= 0:
            if avoid_null_block:
                return None
            continue
        is_host = bool(group.host_resident) if group is not None else False
        w = (
            _dummy_attn_group_weight(
                group, ref_context_len=ref_context_len, decode_width=decode_width
            )
            if not is_host
            else 1
        )
        eligible.append((idx, block_table, block_size, is_host))
        pool_members.setdefault(int(is_host), []).append((idx, int(num_kv_blocks), w))

    if reserved_pool0_blocks is None:
        has_hybrid_pool = kv_cache_groups is not None and (
            len(kv_cache_groups) > 1
            or any(not g.uses_slot_mapping for g in kv_cache_groups)
        )
        reserved_pool0_blocks = 1 if (avoid_null_block or has_hybrid_pool) else 0

    group_slices: dict[int, tuple[int, int]] = {}
    for pool_id, members in pool_members.items():
        slices = _partition_dummy_pool_ranges(
            members,
            reserved_blocks=reserved_pool0_blocks if pool_id == 0 else 1,
            require_disjoint_non_null=avoid_null_block,
        )
        if slices is None:
            return None
        group_slices.update(slices)

    planned: list[
        tuple[torch.Tensor, int, int, int, bool, tuple[int, int, int] | None]
    ] = []
    for idx, block_table, block_size, is_host in eligible:
        lo, hi = group_slices[idx]
        span = hi - lo
        write_range: tuple[int, int, int] | None = None
        if avoid_null_block:
            if block_table.shape[1] <= 0:
                return None
            first_write = min(eff_context_len // block_size, block_table.shape[1] - 1)
            last_write = min(
                (eff_context_len + write_span - 1) // block_size,
                block_table.shape[1] - 1,
            )
            total_write_blocks = num_reqs * (last_write - first_write + 1)
            if span < total_write_blocks + int(first_write > 0):
                return None
            write_range = (first_write, last_write, total_write_blocks)
        elif span <= 0:
            continue
        planned.append((block_table, block_size, lo, hi, is_host, write_range))
    return eff_context_len, planned


def set_dummy_probe_context(
    input_batch: InputBatch,
    block_tables: BlockTables,
    context_len: int,
    num_kv_blocks_per_group: Sequence[int],
    max_model_len: int,
    input_block_tables: Sequence[torch.Tensor] | None = None,
    kv_cache_groups: Sequence[Any] | None = None,
    avoid_null_block: bool = False,
    extra_write_tokens: int = 0,
    reserved_pool0_blocks: int | None = None,
    touched_pool0_ranges: dict[int, int] | None = None,
    ref_context_len: int = 0,
    decode_width: int = 1,
) -> tuple[int, int]:
    """Give each dummy request `context_len` of context for profiling or DCP capture.

    Eligible groups sharing a backing KV pool receive static disjoint physical
    block slices, keeping null block 0 reserved for Mamba/state groups when
    capacity permits. When `avoid_null_block=True`, every request receives
    distinct non-null writable blocks (including when `context_len == 0`) or
    `(0, -1)` is returned without mutating batch state. Updates
    `touched_pool0_ranges` in place if provided.
    """
    num_reqs = input_batch.num_reqs
    active_query_len = (
        int(input_batch.num_scheduled_tokens[:num_reqs].max())
        if num_reqs > 0 and len(input_batch.num_scheduled_tokens) >= num_reqs
        else (input_batch.max_query_len or 1)
    )
    query_len = (
        active_query_len
        if avoid_null_block
        else (input_batch.max_query_len or active_query_len)
    )
    plan = _plan_dummy_writable_blocks(
        block_tables,
        num_kv_blocks_per_group,
        num_reqs=num_reqs,
        query_len=query_len,
        context_len=context_len,
        max_model_len=max_model_len,
        input_block_tables=input_block_tables,
        kv_cache_groups=kv_cache_groups,
        avoid_null_block=avoid_null_block,
        extra_write_tokens=extra_write_tokens,
        reserved_pool0_blocks=reserved_pool0_blocks,
        ref_context_len=ref_context_len,
        decode_width=decode_width,
    )
    if plan is None:
        return 0, -1
    context_len, planned = plan
    if not planned or (not avoid_null_block and not context_len):
        return (context_len if avoid_null_block else 0), 0

    if context_len > 0:
        input_batch.seq_lens[:num_reqs] += context_len
        input_batch.seq_lens_cpu_upper_bound[:num_reqs] += context_len
        input_batch.num_computed_tokens_np.fill(context_len)
        input_batch.num_computed_prefill_tokens_np.fill(context_len)
        local_pos = np.arange(input_batch.num_tokens, dtype=np.int64) - np.repeat(
            input_batch.query_start_loc_np[:num_reqs], input_batch.num_scheduled_tokens
        )
        input_batch.positions[: input_batch.num_tokens].copy_(
            torch.from_numpy(local_pos + context_len)
        )

    seq_len = context_len + query_len
    pool0_blocks_touched = 0
    for block_table, block_size, lo, hi, is_host, write_range in planned:
        if write_range is not None:
            first_write, last_write, total_write_blocks = write_range
            touched_end = lo + total_write_blocks
            block_table[:num_reqs, first_write : last_write + 1] = torch.arange(
                lo, touched_end, dtype=block_table.dtype, device=block_table.device
            ).view(num_reqs, last_write - first_write + 1)
            if first_write > 0:
                prefix_pool = hi - touched_end
                # Allocate read-only prefix blocks from the top of this group's
                # disjoint slice downwards so smaller-B probes avoid prior writes.
                prefix_ids = (hi - 1) - (
                    torch.arange(
                        num_reqs * first_write,
                        dtype=block_table.dtype,
                        device=block_table.device,
                    )
                    % prefix_pool
                )
                block_table[:num_reqs, :first_write] = prefix_ids.view(
                    num_reqs, first_write
                )
        else:
            span = hi - lo
            num_blocks = min(cdiv(seq_len, block_size), block_table.shape[1])
            if num_blocks <= 0:
                continue
            if num_reqs <= span:
                # Give every request its own disjoint block slice: exact contiguous
                # layout whenever num_reqs * num_blocks <= span, and wrap-within-req
                # for SWA long-context anchors so active windows never alias across
                # requests.
                per_req = min(num_blocks, span // num_reqs)
                touched_end = lo + num_reqs * per_req
                req_offsets = (
                    lo
                    + torch.arange(
                        num_reqs, dtype=block_table.dtype, device=block_table.device
                    ).unsqueeze(1)
                    * per_req
                )
                col_offsets = (
                    torch.arange(
                        num_blocks, dtype=block_table.dtype, device=block_table.device
                    ).unsqueeze(0)
                    % per_req
                )
                block_table[:num_reqs, :num_blocks] = req_offsets + col_offsets
            else:
                touched_end = lo + min(num_reqs * num_blocks, span)
                block_ids = lo + (
                    torch.arange(
                        num_reqs * num_blocks,
                        dtype=block_table.dtype,
                        device=block_table.device,
                    )
                    % span
                )
                block_table[:num_reqs, :num_blocks] = block_ids.view(
                    num_reqs, num_blocks
                )
        if not is_host:
            pool0_blocks_touched = max(pool0_blocks_touched, touched_end)
            if touched_pool0_ranges is not None and touched_end > lo:
                touched_pool0_ranges[lo] = max(
                    touched_pool0_ranges.get(lo, lo), touched_end
                )
    return context_len, pool0_blocks_touched
