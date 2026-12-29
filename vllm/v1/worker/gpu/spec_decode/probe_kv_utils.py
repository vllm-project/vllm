# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Disjoint KV-pool and state-slot staging for AV startup probes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch

from vllm.utils.math_utils import cdiv
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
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
    return bool(group.uses_slot_mapping) and not _is_mamba_kv_group(group)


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
            attn_blocks_per_req += cdiv(64, bs)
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
) -> list[tuple[torch.Tensor, int, int, int, bool]]:
    eligible: list[tuple[int, torch.Tensor, int, bool]] = []
    pools: dict[int, list[tuple[int, int, int]]] = {}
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
        eff_len = min(seq_len, win) if win > 0 else seq_len
        eligible.append((idx, bt, bs, is_host))
        pools.setdefault(int(is_host), []).append(
            (idx, int(n_blk), 1 if is_host else max(1, cdiv(eff_len, bs)))
        )
    slices = {
        idx: bounds
        for pid, members in pools.items()
        for idx, bounds in _partition_dummy_pool_ranges(
            members, reserved_blocks=reserved_pool0 if pid == 0 else 1
        ).items()
    }
    return [(bt, bs, *slices[idx], is_host) for idx, bt, bs, is_host in eligible]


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
) -> int:
    """Populate `context_len` tokens with disjoint pool slices above state blocks."""
    if not input_block_tables:
        return 0
    num_reqs = input_batch.num_reqs
    q_len = input_batch.max_query_len or int(
        input_batch.num_scheduled_tokens[:num_reqs].max()
    )
    context_len = max(min(context_len, max_model_len - q_len), 0)
    if not context_len:
        return 0
    _stage_dummy_context_positions(input_batch, context_len)
    seq_len = context_len + q_len
    for bt, bs, lo, hi, is_host in _resolve_attn_probe_slices(
        kv_cache_groups,
        input_block_tables,
        num_kv_blocks_per_group,
        seq_len,
        reserved_pool0_blocks,
    ):
        end = _fill_group_probe_blocks(
            bt, num_reqs, min(cdiv(seq_len, bs), bt.shape[1]), lo, hi
        )
        if not is_host and touched_pool0_ranges is not None and end > lo:
            touched_pool0_ranges[lo] = max(touched_pool0_ranges.get(lo, lo), end)
    return context_len
