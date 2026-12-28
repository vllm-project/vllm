# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Disjoint KV-pool and state-slot staging for AV startup probes."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch

from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    CrossAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import KVCacheGroup, MambaSpec

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.input_batch import InputBatch


class DummyStateGroupSpec(NamedTuple):
    group_idx: int
    block_size: int
    prefix_caching: bool
    n_cols: int
    base_slot: int


class DummyStateSlotPlan(NamedTuple):
    groups: tuple[DummyStateGroupSpec, ...]
    max_num_reqs: int
    reserved_pool0_blocks: int


def _is_mamba_kv_group(group: KVCacheGroup) -> bool:
    return any(isinstance(s, MambaSpec) for s in group.kv_cache_specs.values())


def _is_attn_kv_group(group: KVCacheGroup) -> bool:
    return (
        bool(group.uses_slot_mapping)
        and not _is_mamba_kv_group(group)
        and not issubclass(group.manager_cls, CrossAttentionManager)
    )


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


def _group_dcp_size(group: KVCacheGroup, dcp_size: int) -> int:
    return max(1, int(dcp_size)) if getattr(group, "dcp_sharded", False) else 1


def _group_extra_query(
    group: KVCacheGroup,
    draft_layer_names: set[str] | frozenset[str] | None,
    draft_extra_query: int,
) -> int:
    if (
        draft_extra_query > 0
        and draft_layer_names
        and group.kv_cache_specs
        and bool(set(group.kv_cache_specs) & set(draft_layer_names))
    ):
        return int(draft_extra_query)
    return 0


def _effective_group_extra_query(
    group: KVCacheGroup,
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


def resolve_pool0_attn_caps(
    kv_groups: Sequence[KVCacheGroup],
    committed_blocks: int,
    *,
    reserved_blocks: int,
    ctx_len: int,
    query_len: int,
    dcp_size: int = 1,
    draft_layer_names: set[str] | frozenset[str] | None = None,
    draft_extra_query: int = 0,
    max_model_len: int | None = None,
) -> tuple[tuple[int, int, int, int, int], ...]:
    """Exact per-group `(blocks, block_size, swa_window, dcp, extra_q)` in pool 0."""
    if not kv_groups or committed_blocks <= 0:
        return ()
    eligible: list[tuple[int, int, int, int, int]] = []
    members: list[tuple[int, int, int]] = []
    for idx, g in enumerate(kv_groups):
        if g.host_resident or not _is_attn_kv_group(g):
            continue
        bs = max(1, int(g.block_size))
        win = int(g.sliding_window_reach)
        grp_dcp = _group_dcp_size(g, dcp_size)
        extra_q = _effective_group_extra_query(
            g, ctx_len, query_len, draft_layer_names, draft_extra_query, max_model_len
        )
        eligible.append((idx, bs, win, grp_dcp, extra_q))
        members.append(
            (
                idx,
                committed_blocks,
                visible_kv_pages(
                    ctx_len, query_len + extra_q, bs, win, dcp_size=grp_dcp
                ),
            )
        )
    if not eligible:
        return ()
    slices = _partition_dummy_pool_ranges(members, reserved_blocks=reserved_blocks)
    return tuple(
        (max(0, slices[i][1] - slices[i][0]), bs, win, grp_dcp, extra_q)
        for i, bs, win, grp_dcp, extra_q in eligible
    )


def _partition_dummy_pool_ranges(
    pool_members: Sequence[tuple[int, int, int]], *, reserved_blocks: int
) -> dict[int, tuple[int, int]]:
    n = len(pool_members)
    pool_blocks = min(b for _, b, _ in pool_members)
    weights = [max(1, int(w)) for _, _, w in pool_members]
    reserved = max(0, int(reserved_blocks))
    if pool_blocks < reserved + sum(weights):
        weights = [1] * n
    if pool_blocks < reserved + n:
        if pool_blocks < n:
            return {idx: (0, pool_blocks) for idx, _, _ in pool_members}
        reserved = 0
    usable, total = pool_blocks - reserved, sum(weights)
    ranges: dict[int, tuple[int, int]] = {}
    prefix = 0
    for (idx, _, _), w in zip(pool_members, weights):
        lo = reserved + (prefix * usable) // total
        prefix += w
        ranges[idx] = (lo, reserved + (prefix * usable) // total)
    return ranges


def build_dummy_state_slot_plan(
    kv_cache_groups: Sequence[KVCacheGroup],
    committed_blocks: int,
    max_num_reqs: int,
    *,
    dcp_size: int = 1,
    ref_context_len: int | None = None,
    decode_width: int = 1,
) -> DummyStateSlotPlan | None:
    """Build one static, disjoint pool-0 slot plan for Mamba and ring groups."""
    if not kv_cache_groups or committed_blocks <= 1 or max_num_reqs <= 0:
        return None
    raw_groups: list[tuple[int, int, bool, int]] = []
    attn_blocks_per_req = num_attn_groups = 0
    for idx, grp in enumerate(kv_cache_groups):
        if grp.host_resident:
            continue
        bs = max(1, int(grp.block_size))
        if _is_mamba_kv_group(grp):
            params = grp.manager_config.params
            assert isinstance(params, MambaManager.Params)
            n_cols = 1 + max(0, int(params.num_speculative_blocks))
            raw_groups.append((idx, bs, bool(params.enable_prefix_caching), n_cols))
        elif issubclass(grp.manager_cls, CircularBufferManager):
            raw_groups.append((idx, bs, False, 1))
        elif _is_attn_kv_group(grp):
            num_attn_groups += 1
            grp_dcp = _group_dcp_size(grp, dcp_size)
            if ref_context_len is not None:
                attn_blocks_per_req += visible_kv_pages(
                    ref_context_len,
                    decode_width,
                    bs,
                    int(grp.sliding_window_reach),
                    dcp_size=grp_dcp,
                )
            else:
                attn_blocks_per_req += cdiv(64, bs * grp_dcp)
    if not raw_groups:
        return None

    sum_cols = sum(n_cols for _, _, _, n_cols in raw_groups)
    max_fit = (committed_blocks - 1) // (sum_cols + attn_blocks_per_req)
    if max_fit < 1 and attn_blocks_per_req > num_attn_groups:
        max_fit = (committed_blocks - 1) // (sum_cols + num_attn_groups)
    if max_fit < 1:
        return None
    plan_reqs = min(max_num_reqs, max_fit)
    specs: list[DummyStateGroupSpec] = []
    cursor = 1
    for g_idx, bs, prefix_caching, n_cols in raw_groups:
        specs.append(DummyStateGroupSpec(g_idx, bs, prefix_caching, n_cols, cursor))
        cursor += plan_reqs * n_cols
    return DummyStateSlotPlan(tuple(specs), plan_reqs, cursor)


def populate_dummy_state_slots(
    input_batch: InputBatch,
    input_block_tables: Sequence[torch.Tensor],
    plan: DummyStateSlotPlan,
) -> None:
    """Write each state or ring group's disjoint active pool-0 block IDs."""
    num_reqs = min(input_batch.num_reqs, plan.max_num_reqs)
    if num_reqs <= 0:
        return
    seq_lens = input_batch.seq_lens[:num_reqs]
    for spec in plan.groups:
        if spec.group_idx >= len(input_block_tables):
            continue
        bt = input_block_tables[spec.group_idx]
        n_cols = min(spec.n_cols, bt.shape[1])
        if n_cols <= 0:
            continue
        end = spec.base_slot + num_reqs * n_cols
        slots = torch.arange(
            spec.base_slot, end, dtype=bt.dtype, device=bt.device
        ).view(num_reqs, n_cols)
        if spec.prefix_caching:
            col0 = ((seq_lens - 1).clamp(min=0) // spec.block_size).to(torch.int64)
            col0 = col0.clamp(max=max(0, bt.shape[1] - n_cols)).unsqueeze(1)
            cols = col0 + torch.arange(n_cols, dtype=torch.int64, device=bt.device)
            bt[:num_reqs].scatter_(1, cols, slots)
        else:
            bt[:num_reqs, :n_cols].copy_(slots)


def prepare_mamba_probe_state(
    kv_cache_groups: Sequence[KVCacheGroup],
    static_forward_context: Mapping[str, Any],
    state_plan: DummyStateSlotPlan | None,
) -> tuple[bool, list[torch.Tensor]]:
    """Initialize quantized Mamba scales for probe slots and return reset tensors."""
    if not any(not g.host_resident and _is_mamba_kv_group(g) for g in kv_cache_groups):
        return False, []
    from vllm.model_executor.layers.mamba.abstract import MambaBase
    from vllm.model_executor.layers.mamba.mamba_mixer2 import MambaMixer2

    reset_tensors: list[torch.Tensor] = []
    hi = state_plan.reserved_pool0_blocks if state_plan is not None else 0
    for layer in static_forward_context.values():
        if not isinstance(layer, MambaBase):
            continue
        reset_tensors.extend(t for t in layer.kv_cache if t.numel())
        if (
            hi > 1
            and isinstance(layer, MambaMixer2)
            and layer.ssm_state_quantized
            and (scale_hi := min(hi, layer.ssm_state_scale.shape[0])) > 1
        ):
            layer.ssm_state_scale[1:scale_hi].fill_(1.0)
    return True, reset_tensors


def collect_touched_pool0_blocks(
    touched_ranges: Mapping[int, int],
    state_plan: DummyStateSlotPlan | None,
    committed_blocks: int,
) -> list[int]:
    """Sorted pool-0 block IDs dirtied by state/ring slots or KV probes."""
    if committed_blocks <= 0:
        return []
    state_hi = min(
        state_plan.reserved_pool0_blocks if state_plan else 0, committed_blocks
    )
    ids = set(range(state_hi))
    for lo, hi in touched_ranges.items():
        ids.update(range(lo, min(hi, committed_blocks)))
    return sorted(ids | ({0} if ids else set()))


def _fill_group_probe_blocks(
    bt: torch.Tensor, num_reqs: int, num_blocks: int, lo: int, hi: int
) -> int:
    span = hi - lo
    if span <= 0 or num_blocks <= 0:
        return lo
    kw = {"dtype": bt.dtype, "device": bt.device}
    if num_reqs <= span:
        per_req = min(num_blocks, span // num_reqs)
        rows = lo + torch.arange(num_reqs, **kw).unsqueeze(1) * per_req
        cols = torch.arange(num_blocks, **kw).unsqueeze(0) % per_req
        bt[:num_reqs, :num_blocks] = rows + cols
        return lo + num_reqs * per_req
    ids = lo + (torch.arange(num_reqs * num_blocks, **kw) % span)
    bt[:num_reqs, :num_blocks] = ids.view(num_reqs, num_blocks)
    return lo + min(num_reqs * num_blocks, span)


def _stage_dummy_context_positions(input_batch: InputBatch, context_len: int) -> None:
    num_reqs = input_batch.num_reqs
    input_batch.seq_lens[:num_reqs] += context_len
    input_batch.seq_lens_cpu_upper_bound[:num_reqs] += context_len
    input_batch.num_computed_tokens_np.fill(context_len)
    input_batch.num_computed_prefill_tokens_np.fill(context_len)
    pos = np.arange(input_batch.num_tokens, dtype=np.int64) - np.repeat(
        input_batch.query_start_loc_np[:num_reqs], input_batch.num_scheduled_tokens
    )
    input_batch.positions[: input_batch.num_tokens].copy_(
        torch.from_numpy(pos + context_len)
    )


def _resolve_attn_probe_slices(
    kv_cache_groups: Sequence[KVCacheGroup],
    input_block_tables: Sequence[torch.Tensor],
    num_kv_blocks_per_group: Sequence[int],
    seq_len: int,
    reserved_pool0: int,
    *,
    ctx_len: int | None = None,
    query_len: int = 1,
    dcp_size: int = 1,
    draft_layer_names: set[str] | frozenset[str] | None = None,
    draft_extra_query: int = 0,
    max_model_len: int | None = None,
) -> list[tuple[torch.Tensor, int, int, int, bool, int, int]]:
    eligible: list[tuple[int, torch.Tensor, int, bool, int, int]] = []
    pools: dict[int, list[tuple[int, int, int]]] = {}
    eff_ctx = (
        max(0, seq_len - max(1, query_len)) if ctx_len is None else max(0, ctx_len)
    )
    for idx, (grp, bt, n_blk) in enumerate(
        zip(kv_cache_groups, input_block_tables, num_kv_blocks_per_group)
    ):
        if n_blk <= 0 or not _is_attn_kv_group(grp):
            continue
        bs, is_host, win = (
            max(1, int(grp.block_size)),
            bool(grp.host_resident),
            int(grp.sliding_window_reach),
        )
        grp_dcp = _group_dcp_size(grp, dcp_size)
        extra_q = _effective_group_extra_query(
            grp, eff_ctx, query_len, draft_layer_names, draft_extra_query, max_model_len
        )
        weight = (
            1
            if is_host
            else visible_kv_pages(
                eff_ctx, query_len + extra_q, bs, win, dcp_size=grp_dcp
            )
        )
        eligible.append((idx, bt, bs, is_host, grp_dcp, extra_q))
        pools.setdefault(int(is_host), []).append((idx, int(n_blk), weight))
    slices = {
        idx: bounds
        for pid, members in pools.items()
        for idx, bounds in _partition_dummy_pool_ranges(
            members, reserved_blocks=reserved_pool0 if pid == 0 else 1
        ).items()
    }
    return [
        (bt, bs, *slices[idx], is_host, grp_dcp, extra_q)
        for idx, bt, bs, is_host, grp_dcp, extra_q in eligible
    ]


def set_dummy_probe_context(
    input_batch: InputBatch,
    input_block_tables: Sequence[torch.Tensor],
    context_len: int,
    num_kv_blocks_per_group: Sequence[int],
    max_model_len: int,
    *,
    kv_cache_groups: Sequence[KVCacheGroup],
    reserved_pool0_blocks: int = 1,
    touched_pool0_ranges: dict[int, int] | None = None,
    dcp_size: int = 1,
    draft_layer_names: set[str] | frozenset[str] | None = None,
    draft_extra_query: int = 0,
) -> int:
    """Populate `context_len` tokens with disjoint pool slices above state blocks."""
    if not input_block_tables:
        return 0
    num_reqs = input_batch.num_reqs
    q_len = input_batch.max_query_len or int(
        input_batch.num_scheduled_tokens[:num_reqs].max()
    )
    context_len = max(min(context_len, max_model_len - q_len), 0)
    if context_len > 0:
        _stage_dummy_context_positions(input_batch, context_len)
    elif q_len > 1:
        pos = np.arange(input_batch.num_tokens, dtype=np.int64) - np.repeat(
            input_batch.query_start_loc_np[:num_reqs], input_batch.num_scheduled_tokens
        )
        input_batch.positions[: input_batch.num_tokens].copy_(torch.from_numpy(pos))
    seq_len = context_len + q_len
    for bt, bs, lo, hi, is_host, grp_dcp, extra_q in _resolve_attn_probe_slices(
        kv_cache_groups,
        input_block_tables,
        num_kv_blocks_per_group,
        seq_len,
        reserved_pool0_blocks,
        ctx_len=context_len,
        query_len=q_len,
        dcp_size=dcp_size,
        draft_layer_names=draft_layer_names,
        draft_extra_query=draft_extra_query,
        max_model_len=max_model_len,
    ):
        eff_bs = bs * grp_dcp
        eff_end = min(seq_len + extra_q, max_model_len)
        needed = min(cdiv(eff_end, eff_bs), bt.shape[1])
        end = _fill_group_probe_blocks(bt, num_reqs, needed, lo, hi)
        if not is_host and touched_pool0_ranges is not None and end > lo:
            touched_pool0_ranges[lo] = max(touched_pool0_ranges.get(lo, lo), end)
    return context_len
