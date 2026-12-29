# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Disjoint KV-pool, writable-block, and Mamba state-slot staging for AV probes."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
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
    from vllm.v1.core.single_type_kv_cache_manager import CrossAttentionManager

    manager_cls = getattr(group, "manager_cls", None)
    if manager_cls is not None and issubclass(manager_cls, CrossAttentionManager):
        return False
    return bool(group.uses_slot_mapping) and not _is_mamba_kv_group(group)


def visible_kv_pages(
    ctx_len: int,
    query_len: int,
    block_size: int,
    window_reach: int = 0,
    *,
    dcp_size: int = 1,
) -> int:
    """Distinct physical pages visible to one request (aligned SWA + DCP)."""
    eff_bs = max(1, int(block_size)) * max(1, int(dcp_size))
    ctx = max(0, int(ctx_len))
    q = max(1, int(query_len))
    total_pages = cdiv(ctx + q, eff_bs)
    if window_reach > 0:
        skipped_pages = max(0, ctx - int(window_reach)) // eff_bs
        return max(1, total_pages - skipped_pages)
    return max(1, total_pages)


def _group_dcp_size(group: Any, dcp_size: int) -> int:
    return max(1, int(dcp_size)) if getattr(group, "dcp_sharded", False) else 1


def _group_extra_query(
    group: Any,
    draft_layer_names: set[str] | frozenset[str] | None,
    draft_extra_query: int,
) -> int:
    specs = getattr(group, "kv_cache_specs", None)
    if (
        draft_extra_query > 0
        and draft_layer_names
        and specs
        and bool(set(specs) & set(draft_layer_names))
    ):
        return int(draft_extra_query)
    return 0


def _effective_group_extra_query(
    group: Any,
    ctx_len: int,
    query_len: int,
    draft_layer_names: set[str] | frozenset[str] | None,
    draft_extra_query: int,
    max_model_len: int | None,
) -> int:
    extra_q = _group_extra_query(group, draft_layer_names, draft_extra_query)
    if extra_q <= 0:
        return 0
    if max_model_len is not None and max_model_len > 0:
        rem = max(0, int(max_model_len) - max(0, int(ctx_len)) - max(1, int(query_len)))
        return min(extra_q, rem)
    return extra_q


def find_max_feasible_ctx(
    lo_min: int,
    hi_max: int,
    fits_fn: Callable[[int], bool],
    *,
    swa_specs: Sequence[tuple[int, int, int]] = (),
) -> int | None:
    """Largest `ctx in [lo_min, hi_max]` satisfying `fits_fn`, exact under SWA."""
    if lo_min > hi_max:
        return None
    if fits_fn(hi_max):
        return hi_max
    periods = [eff_bs for eff_bs, _, _ in swa_specs if eff_bs > 0]
    joint_period = min(math.lcm(*periods), 4096) if periods else 0

    def _best_near(x: int, floor: int) -> int | None:
        win_floor = max(floor, x - joint_period + 1) if joint_period > 0 else x
        cands = {x}
        for eff_bs, win, q_eff in swa_specs:
            if eff_bs <= 0:
                continue
            c = ((x + q_eff) // eff_bs) * eff_bs - q_eff
            while c >= win_floor:
                if c <= x:
                    cands.add(c)
                c -= eff_bs
            if win > 0 and x >= win:
                c = win + ((x - win) // eff_bs) * eff_bs
                while c >= win_floor and c >= win:
                    if c <= x:
                        cands.add(c)
                    c -= eff_bs
        for c in sorted(cands, reverse=True):
            if fits_fn(c):
                return c
        return None

    top = _best_near(hi_max, lo_min)
    if top is not None:
        if hi_max - top <= 128:
            for c in range(hi_max - 1, top, -1):
                if fits_fn(c):
                    return c
        return top

    lo, hi = lo_min, hi_max - 1
    best: int | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = _best_near(mid, lo)
        if cand is not None:
            best = cand if best is None else max(best, cand)
            lo = mid + 1
        else:
            hi = mid - 1
    if best is not None and joint_period > 0:
        scan_hi = min(hi_max - 1, best + joint_period)
        better = _best_near(scan_hi, best + 1)
        if better is not None:
            return better
    return best


def _dummy_attn_group_weight(
    group: Any,
    *,
    ref_context_len: int = 0,
    decode_width: int = 1,
    dcp_size: int = 1,
) -> int:
    """Distinct physical pages visible to one request (aligned SWA + DCP)."""
    if group is None or ref_context_len <= 0:
        return 1
    return visible_kv_pages(
        ref_context_len,
        decode_width,
        int(group.block_size),
        int(group.sliding_window_reach),
        dcp_size=_group_dcp_size(group, dcp_size),
    )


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
    dcp_size: int = 1,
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
    from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager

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
        elif getattr(grp, "manager_cls", None) is not None and issubclass(
            grp.manager_cls, CircularBufferManager
        ):
            raw_groups.append((idx, max(1, int(grp.block_size)), False, 1))
        elif _is_dummy_kv_group_eligible(grp, True):
            attn_blocks_per_req += _dummy_attn_group_weight(
                grp, ref_context_len=ref_ctx, decode_width=eff_q, dcp_size=dcp_size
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


def collect_touched_pool0_blocks(
    touched_ranges: Mapping[int, int],
    state_plan: DummyMambaSlotPlan | None,
    committed_blocks: int,
    *,
    include_null_block: bool = False,
) -> list[int]:
    """Sorted pool-0 block IDs dirtied by state/ring slots or KV probes."""
    if committed_blocks <= 0:
        return []
    state_hi = min(
        state_plan.reserved_pool0_blocks if state_plan else 0, committed_blocks
    )
    ids = set(range(state_hi))
    for lo, hi in touched_ranges.items():
        ids.update(range(max(0, int(lo)), min(int(hi), committed_blocks)))
    if ids or include_null_block:
        ids.add(0)
    return sorted(ids)


def resolve_pool0_attn_caps(
    kv_cache_groups: Sequence[Any] | None,
    committed_blocks: int,
    *,
    reserved_blocks: int = 1,
    ctx_len: int = 0,
    query_len: int = 1,
    dcp_size: int = 1,
    draft_layer_names: set[str] | frozenset[str] | None = None,
    draft_extra_query: int = 0,
    extra_write_tokens: int = 0,
    max_model_len: int | None = None,
) -> list[tuple[int, int, int, int, int]]:
    """Per-group disjoint `(blocks, block_size, swa_window, dcp, extra_q)`."""
    if not kv_cache_groups or committed_blocks <= 0:
        return []
    members: list[tuple[int, int, int]] = []
    group_meta: dict[int, tuple[int, int, int, int]] = {}
    for idx, grp in enumerate(kv_cache_groups):
        if grp.host_resident or not _is_dummy_kv_group_eligible(grp, True):
            continue
        grp_dcp = _group_dcp_size(grp, dcp_size)
        raw_extra = max(
            int(extra_write_tokens),
            _group_extra_query(grp, draft_layer_names, draft_extra_query),
        )
        if max_model_len is not None and max_model_len > 0:
            rem = max(
                0, int(max_model_len) - max(0, int(ctx_len)) - max(1, int(query_len))
            )
            eff_extra = min(raw_extra, rem)
        else:
            eff_extra = raw_extra
        w = visible_kv_pages(
            ctx_len,
            query_len + eff_extra,
            int(grp.block_size),
            int(grp.sliding_window_reach),
            dcp_size=grp_dcp,
        )
        members.append((idx, int(committed_blocks), w))
        group_meta[idx] = (
            int(grp.block_size),
            int(grp.sliding_window_reach),
            grp_dcp,
            eff_extra,
        )
    if not members:
        return []
    slices = _partition_dummy_pool_ranges(members, reserved_blocks=reserved_blocks)
    assert slices is not None
    return [
        (max(0, slices[idx][1] - slices[idx][0]), *group_meta[idx])
        for idx, _, _ in members
    ]


def get_dummy_pool0_capacities(
    kv_cache_groups: Sequence[Any] | None,
    committed_blocks: int,
    *,
    reserved_blocks: int = 1,
    ref_context_len: int = 0,
    decode_width: int = 1,
    dcp_size: int = 1,
    draft_layer_names: set[str] | frozenset[str] | None = None,
    draft_extra_query: int = 0,
    extra_write_tokens: int = 0,
    max_model_len: int | None = None,
) -> list[tuple[int, int, int]]:
    """Per-group disjoint `(blocks, block_size, swa_window)` capacities in pool 0."""
    return [
        (blocks, bs, win)
        for blocks, bs, win, _, _ in resolve_pool0_attn_caps(
            kv_cache_groups,
            committed_blocks,
            reserved_blocks=reserved_blocks,
            ctx_len=ref_context_len,
            query_len=decode_width,
            dcp_size=dcp_size,
            draft_layer_names=draft_layer_names,
            draft_extra_query=draft_extra_query,
            extra_write_tokens=extra_write_tokens,
            max_model_len=max_model_len,
        )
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
    dcp_size: int = 1,
    draft_layer_names: set[str] | frozenset[str] | None = None,
    draft_extra_query: int = 0,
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
                int,
                tuple[int, int, int, int] | None,
            ]
        ],
    ]
    | None
):
    """Plan eligible attention groups, static disjoint pool slices, and optional
    non-null writable ranges; returns `None` if `avoid_null_block` cannot fit.
    """
    del ref_context_len, decode_width
    if input_block_tables is None:
        input_block_tables = block_tables.input_block_tables
    if not input_block_tables:
        return 0, []

    eff_context_len = max(min(context_len, max_model_len - query_len), 0)
    slot_enabled_cpu = block_tables._slot_mapping_enabled
    eligible: list[tuple[int, torch.Tensor, int, bool, int, int]] = []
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
        grp_dcp = _group_dcp_size(group, dcp_size) if group is not None else 1
        win = int(group.sliding_window_reach) if group is not None else 0
        eff_bs = block_size * grp_dcp
        grp_extra = (
            _effective_group_extra_query(
                group,
                eff_context_len,
                query_len,
                draft_layer_names,
                draft_extra_query,
                max_model_len,
            )
            if group is not None
            else 0
        )
        raw_extra = (
            max(int(extra_write_tokens), grp_extra) if avoid_null_block else grp_extra
        )
        eff_extra = (
            min(raw_extra, max(0, max_model_len - eff_context_len - query_len))
            if max_model_len > 0
            else raw_extra
        )
        w = (
            visible_kv_pages(
                eff_context_len,
                query_len + eff_extra,
                int(group.block_size),
                win,
                dcp_size=grp_dcp,
            )
            if (group is not None and not is_host)
            else 1
        )
        eligible.append((idx, block_table, eff_bs, is_host, win, eff_extra))
        pool_members.setdefault(int(is_host), []).append((idx, int(num_kv_blocks), w))

    if reserved_pool0_blocks is None:
        reserved_pool0_blocks = (
            1 if (avoid_null_block or kv_cache_groups is not None) else 0
        )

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
        tuple[
            torch.Tensor,
            int,
            int,
            int,
            bool,
            int,
            tuple[int, int, int, int] | None,
        ]
    ] = []
    for idx, block_table, block_size, is_host, win, eff_extra in eligible:
        lo, hi = group_slices[idx]
        span = hi - lo
        write_range: tuple[int, int, int, int] | None = None
        if avoid_null_block:
            if block_table.shape[1] <= 0:
                return None
            write_span = max(query_len + eff_extra, 1)
            first_write = min(eff_context_len // block_size, block_table.shape[1] - 1)
            last_write = min(
                (eff_context_len + write_span - 1) // block_size,
                block_table.shape[1] - 1,
            )
            total_write_blocks = num_reqs * (last_write - first_write + 1)
            if first_write > 0:
                skipped = max(0, eff_context_len - win) // block_size if win > 0 else 0
                visible_prefix_per_req = max(0, first_write - skipped)
            else:
                visible_prefix_per_req = 0
            total_prefix_blocks = num_reqs * visible_prefix_per_req
            if span < total_write_blocks + total_prefix_blocks:
                return None
            write_range = (
                first_write,
                last_write,
                total_write_blocks,
                visible_prefix_per_req,
            )
        elif span <= 0:
            continue
        planned.append(
            (block_table, block_size, lo, hi, is_host, eff_extra, write_range)
        )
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
    dcp_size: int = 1,
    draft_layer_names: set[str] | frozenset[str] | None = None,
    draft_extra_query: int = 0,
) -> tuple[int, int]:
    """Give each dummy request `context_len` of context for profiling or DCP capture.

    Eligible groups sharing a backing KV pool receive static disjoint physical
    block slices, keeping null block 0 reserved for Mamba/state groups when
    capacity permits. When `avoid_null_block=True`, every request receives
    distinct non-null writable and visible-prefix blocks (including when
    `context_len == 0`) or `(0, -1)` is returned without mutating batch state.
    Updates `touched_pool0_ranges` in place if provided.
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
        dcp_size=dcp_size,
        draft_layer_names=draft_layer_names,
        draft_extra_query=draft_extra_query,
    )
    if plan is None:
        return 0, -1
    context_len, planned = plan
    if not planned:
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
    elif query_len > 1:
        local_pos = np.arange(input_batch.num_tokens, dtype=np.int64) - np.repeat(
            input_batch.query_start_loc_np[:num_reqs], input_batch.num_scheduled_tokens
        )
        input_batch.positions[: input_batch.num_tokens].copy_(
            torch.from_numpy(local_pos)
        )

    seq_len = context_len + query_len
    pool0_blocks_touched = 0
    for block_table, block_size, lo, hi, is_host, eff_extra, write_range in planned:
        if write_range is not None:
            first_write, last_write, total_write_blocks, visible_prefix_per_req = (
                write_range
            )
            touched_end = lo + total_write_blocks
            block_table[:num_reqs, first_write : last_write + 1] = torch.arange(
                lo, touched_end, dtype=block_table.dtype, device=block_table.device
            ).view(num_reqs, last_write - first_write + 1)
            if visible_prefix_per_req > 0:
                prefix_pool = hi - touched_end
                per_req_prefix = min(first_write, prefix_pool // num_reqs)
                # Give each request its own disjoint downward prefix slice so
                # visible prefixes never alias across requests or collide with writes.
                req_base = (hi - 1) - (
                    torch.arange(
                        num_reqs, dtype=block_table.dtype, device=block_table.device
                    ).unsqueeze(1)
                    * per_req_prefix
                )
                col_off = (
                    torch.arange(
                        first_write, dtype=block_table.dtype, device=block_table.device
                    ).unsqueeze(0)
                    % per_req_prefix
                )
                block_table[:num_reqs, :first_write] = req_base - col_off
        else:
            span = hi - lo
            eff_end = min(seq_len + eff_extra, max_model_len)
            num_blocks = min(cdiv(eff_end, block_size), block_table.shape[1])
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
