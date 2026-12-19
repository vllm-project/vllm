# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.utils import random_uuid
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.attn_utils import FastPrefillBatchMetadata
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.pcp_manager import PCPBatchMetadata
    from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
        AdmittedDraftCounts,
    )


class InputBuffers:
    def __init__(self, max_num_reqs: int, max_num_tokens: int, device: torch.device):
        self.max_num_reqs = max_num_reqs
        self.max_num_tokens = max_num_tokens
        self.device = device

        self.input_ids = torch.zeros(max_num_tokens, dtype=torch.int32, device=device)
        self.positions = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
        self.is_padding = torch.zeros(max_num_tokens, dtype=torch.bool, device=device)
        self.query_start_loc = torch.zeros(
            max_num_reqs + 1, dtype=torch.int32, device=device
        )
        self.seq_lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        # DCP: per-request local seq_lens buffer
        self.dcp_local_seq_lens = torch.zeros(
            max_num_reqs, dtype=torch.int32, device=device
        )


@dataclass(slots=True)
class InputBatch:
    # batch_idx -> req_id
    req_ids: list[str]
    num_reqs: int
    num_reqs_after_padding: int

    # batch_idx -> req_state_idx
    idx_mapping: torch.Tensor
    idx_mapping_np: np.ndarray
    # Identical to idx_mapping except for spec decoding.
    expanded_idx_mapping: torch.Tensor
    # [total_num_logits] position within request for each logit
    expanded_local_pos: torch.Tensor

    # [num_reqs]
    # batch_idx -> num_scheduled_tokens, (upper bound when using adaptive verification)
    num_scheduled_tokens: np.ndarray
    # number of tokens in the batch,
    #  may be < sum(num_scheduled_tokens) when using adaptive verification
    num_tokens: int
    num_tokens_after_padding: int
    # Sum of draft tokens scheduled across requests.
    num_draft_tokens: int
    # [num_reqs] number of draft tokens scheduled for each request, if any.
    num_draft_tokens_per_req: np.ndarray | None

    # [num_reqs + 1]
    query_start_loc: torch.Tensor
    query_start_loc_np: np.ndarray
    # [num_reqs]
    seq_lens: torch.Tensor
    # [num_reqs] CPU upper bound on seq_lens (see CommonAttentionMetadata).
    seq_lens_cpu_upper_bound: torch.Tensor
    # [num_reqs]
    dcp_local_seq_lens: torch.Tensor | None
    # [num_reqs]
    num_computed_tokens_np: np.ndarray
    # [num_reqs]
    prefill_len_np: np.ndarray
    # [num_reqs]
    num_computed_prefill_tokens_np: np.ndarray
    # [num_reqs] CPU bool array == (num_computed_prefill_tokens_np < prefill_len_np).
    is_prefilling_np: np.ndarray
    # == np.any(is_prefilling_np)
    has_prefill: bool
    # No prefills, or only prefill rows that run as decodes.
    decode_graph_eligible: bool

    # [num_tokens_after_padding]
    input_ids: torch.Tensor
    # [num_tokens_after_padding]
    positions: torch.Tensor
    # [num_tokens_after_padding]
    is_padding: torch.Tensor

    # [total_num_logits]
    logits_indices: torch.Tensor
    # [num_reqs + 1]
    cu_num_logits: torch.Tensor
    cu_num_logits_np: np.ndarray

    # Whether any requests in batch use structured output.
    has_structured_output_reqs: bool

    # [num_reqs] per-request prompt length, only populated for R-SWA.
    prompt_lens: torch.Tensor | None

    # [num_reqs] only populated for non-dummy pipeline-parallel batches.
    max_seq_len_np: np.ndarray | None = None

    # Longest query the batch may contain. Set when a cudagraph descriptor promises
    # a query length this batch's own split does not reach, so attention metadata
    # stays valid for every replay the graph serves.
    max_query_len: int | None = None

    # Arms the KV-sharing fast prefill path for this step. Absent for dummy
    # (cudagraph capture) batches, which run the KV-sharing layers in full.
    fast_prefill: "FastPrefillBatchMetadata | None" = None

    # Set by PCPManager on PCP-partitioned batches, including capture and
    # profiling batches (see CommonAttentionMetadata.pcp_partitioned).
    pcp: "PCPBatchMetadata | None" = None

    # [num_reqs] prefilling rows that schedule one new prompt token (excluding
    # drafts) over existing context and so compute exactly like decodes.
    # None if there are no prefills.
    prefill_runs_as_decode_np: np.ndarray | None = None

    # [num_reqs] admitted draft counts in flight to the host. Set only under
    # adaptive verification with batch-sharded sampling, when the budget binds.
    num_admitted_draft_tokens: "AdmittedDraftCounts | None" = None

    # Per-Mamba-group explicit prefill checkpoints indexed by batch row:
    # group_id -> {row_idx: (checkpoint_offset, checkpoint_block_id)}.
    mamba_prefill_checkpoints: dict[int, dict[int, tuple[int, int]]] | None = None

    # Set only for synthetic batches created by `make_dummy`.
    is_dummy: bool = False

    # Speculative tree verification state (staged by SpecTreeInputs / verifier).
    spec_tree_parents: torch.Tensor | None = None
    spec_tree_ancestor_masks: torch.Tensor | None = None
    spec_tree_path: torch.Tensor | None = None
    spec_tree_path_len: torch.Tensor | None = None

    @classmethod
    def make_dummy(
        cls,
        num_reqs: int,
        num_tokens: int,
        input_buffers: InputBuffers,
        max_query_len: int | None = None,
        is_padding: bool = True,
        uniform_token_count: int | None = None,
        is_prefill: bool = False,
        num_active_reqs: int | None = None,
        num_active_tokens: int | None = None,
    ) -> "InputBatch":
        assert 0 < num_reqs <= num_tokens
        device = input_buffers.device
        num_reqs_after_padding = num_reqs
        num_tokens_after_padding = num_tokens
        if num_active_reqs is not None:
            num_reqs = min(num_active_reqs, num_reqs_after_padding)
            assert num_reqs > 0
        if num_active_tokens is not None:
            num_tokens = min(num_active_tokens, num_tokens_after_padding)
            assert num_reqs <= num_tokens
        if uniform_token_count is not None:
            # Keep the uniform rows; any remaining graph capacity is padding.
            num_reqs = min(num_reqs, num_tokens // uniform_token_count)
            assert num_reqs > 0
            num_tokens = num_reqs * uniform_token_count

        req_ids = [f"req_{i}_{random_uuid()}" for i in range(num_reqs)]
        idx_mapping_np = np.arange(num_reqs, dtype=np.intp)
        idx_mapping = torch.arange(num_reqs, dtype=torch.int64, device=device)
        expanded_idx_mapping = idx_mapping
        expanded_local_pos = torch.zeros(num_reqs, dtype=torch.int32, device=device)

        # Active rows follow the uniform query length when specified. Otherwise,
        # spread the tokens evenly across requests. Unused graph slots have
        # zero query length.
        base_tokens = num_tokens // num_reqs
        num_extra = num_tokens % num_reqs
        assert max_query_len is None or base_tokens + (num_extra > 0) <= max_query_len
        num_scheduled_tokens = np.full(num_reqs, base_tokens, dtype=np.int32)
        if num_extra > 0:
            num_scheduled_tokens[-num_extra:] += 1
        assert int(num_scheduled_tokens.sum()) == num_tokens

        # seq_len equals to query_len
        input_buffers.seq_lens[: num_reqs - num_extra] = base_tokens
        input_buffers.seq_lens[num_reqs - num_extra : num_reqs] = base_tokens + 1
        # Pad for full CUDA graph mode.
        input_buffers.seq_lens[num_reqs:] = 0
        seq_lens = input_buffers.seq_lens[:num_reqs_after_padding]

        query_start_loc_np = np.full(
            num_reqs_after_padding + 1, num_tokens, dtype=np.int32
        )
        query_start_loc_np[0] = 0
        np.cumsum(num_scheduled_tokens, out=query_start_loc_np[1 : num_reqs + 1])
        input_buffers.query_start_loc[:1] = 0
        torch.cumsum(
            seq_lens[:num_reqs],
            dim=0,
            out=input_buffers.query_start_loc[1 : num_reqs + 1],
        )
        # Pad for full CUDA graph mode.
        input_buffers.query_start_loc[num_reqs + 1 :] = num_tokens
        query_start_loc = input_buffers.query_start_loc[: num_reqs_after_padding + 1]

        input_ids = input_buffers.input_ids[:num_tokens_after_padding].zero_()
        positions = input_buffers.positions[:num_tokens_after_padding].zero_()

        input_buffers.is_padding[:num_tokens].fill_(is_padding)
        input_buffers.is_padding[num_tokens:num_tokens_after_padding].fill_(True)
        is_padding = input_buffers.is_padding[:num_tokens_after_padding]

        logits_indices = query_start_loc[1 : num_reqs + 1] - 1
        cu_num_logits = torch.arange(num_reqs + 1, device=device, dtype=torch.int32)
        cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)
        # Copy so set_dummy_context can add context in place without touching
        # num_scheduled_tokens.
        seq_lens_cpu_upper_bound = torch.from_numpy(
            np.pad(num_scheduled_tokens, (0, num_reqs_after_padding - num_reqs))
        )
        return cls(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_after_padding,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_after_padding,
            num_draft_tokens=0,
            num_draft_tokens_per_req=None,
            query_start_loc=query_start_loc,
            query_start_loc_np=query_start_loc_np,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            dcp_local_seq_lens=None,
            num_computed_tokens_np=np.zeros(num_reqs, dtype=np.int32),
            prefill_len_np=(
                num_scheduled_tokens.copy()
                if is_prefill
                else np.zeros(num_reqs, dtype=np.int32)
            ),
            num_computed_prefill_tokens_np=np.zeros(num_reqs, dtype=np.int32),
            is_prefilling_np=np.full(num_reqs, is_prefill, dtype=np.bool_),
            has_prefill=is_prefill,
            max_seq_len_np=None,
            decode_graph_eligible=not is_prefill,
            input_ids=input_ids,
            positions=positions,
            is_padding=is_padding,
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            has_structured_output_reqs=False,
            prompt_lens=None,
            max_query_len=max_query_len,
            is_dummy=True,
        )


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
    bs = max(1, int(getattr(group, "block_size", 16) or 16))
    win = int(getattr(group, "sliding_window_reach", 0) or 0)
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
        if getattr(grp, "host_resident", False):
            continue
        if _is_mamba_kv_group(grp):
            params = getattr(getattr(grp, "manager_config", None), "params", None)
            prefix_caching = bool(getattr(params, "enable_prefix_caching", False))
            num_spec_blocks = max(0, int(getattr(params, "num_speculative_blocks", 0)))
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
        if getattr(grp, "host_resident", False) or not _is_dummy_kv_group_eligible(
            grp, True
        ):
            continue
        w = _dummy_attn_group_weight(
            grp, ref_context_len=ref_context_len, decode_width=decode_width
        )
        members.append((idx, int(committed_blocks), w))
        group_meta[idx] = (
            int(grp.block_size),
            int(getattr(grp, "sliding_window_reach", 0) or 0),
        )
    if not members:
        return []
    slices = _partition_dummy_pool_ranges(members, reserved_blocks=reserved_blocks)
    return [
        (max(1, slices[idx][1] - slices[idx][0]), *group_meta[idx])
        for idx, _, _ in members
    ]


def _plan_dummy_writable_blocks(
    block_tables: "BlockTables",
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
    slot_enabled_cpu = getattr(block_tables, "_slot_mapping_enabled", None)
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
        slot_ok = (
            bool(slot_enabled_cpu[idx])
            if slot_enabled_cpu is not None and idx < len(slot_enabled_cpu)
            else True
        )
        if not _is_dummy_kv_group_eligible(group, slot_ok):
            continue
        if num_kv_blocks <= 0:
            if avoid_null_block:
                return None
            continue
        is_host = bool(getattr(group, "host_resident", False))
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
            or any(not getattr(g, "uses_slot_mapping", True) for g in kv_cache_groups)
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


def set_dummy_context(
    input_batch: InputBatch,
    block_tables: "BlockTables",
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


@triton.jit
def _prepare_prefill_inputs_kernel(
    input_ids_ptr,
    next_prefill_tokens_ptr,
    next_prefill_tokens_stride,
    num_lookahead,
    idx_mapping_ptr,
    query_start_loc_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prefill_lens_ptr,
    num_computed_tokens_ptr,
    BLOCK_SIZE: tl.constexpr,
    LOOKAHEAD_BLOCK: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)
    prefill_len = tl.load(prefill_lens_ptr + req_state_idx)
    num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)
    if num_computed >= prefill_len:
        # Not prefill.
        return

    query_start = tl.load(query_start_loc_ptr + batch_idx)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    query_len = query_end - query_start

    request_ptr = all_token_ids_ptr + req_state_idx * all_token_ids_stride
    for i in range(0, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        tokens = tl.load(request_ptr + num_computed + block, mask=mask)
        tl.store(input_ids_ptr + query_start + block, tokens, mask=mask)

    # Store the next num_lookahead prefill tokens.
    lookahead = tl.arange(0, LOOKAHEAD_BLOCK)
    pos = num_computed + query_len + lookahead
    in_lookahead = lookahead < num_lookahead
    tokens = tl.load(
        request_ptr + pos, mask=in_lookahead & (pos < prefill_len), other=0
    )
    tl.store(
        next_prefill_tokens_ptr
        + lookahead * next_prefill_tokens_stride
        + req_state_idx,
        tokens,
        mask=in_lookahead,
    )


def prepare_prefill_inputs(
    input_ids: torch.Tensor,
    next_prefill_tokens: torch.Tensor,
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    all_token_ids: torch.Tensor,
    prefill_len: torch.Tensor,
    num_computed_tokens: torch.Tensor,
) -> None:
    num_reqs = idx_mapping.shape[0]
    num_lookahead = next_prefill_tokens.shape[0]
    _prepare_prefill_inputs_kernel[(num_reqs,)](
        input_ids,
        next_prefill_tokens,
        next_prefill_tokens.stride(0),
        num_lookahead,
        idx_mapping,
        query_start_loc,
        all_token_ids,
        all_token_ids.stride(0),
        prefill_len,
        num_computed_tokens,
        BLOCK_SIZE=1024,
        LOOKAHEAD_BLOCK=triton.next_power_of_2(num_lookahead),
    )


@triton.jit
def _prepare_pos_seq_lens_kernel(
    pos_ptr,
    seq_lens_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    num_computed_tokens_ptr,
    max_num_reqs,
    BLOCK_SIZE: tl.constexpr,
):
    req_id = tl.program_id(0)
    num_reqs = tl.num_programs(0) - 1
    if req_id == num_reqs:
        # Pad unused seq_lens as 0 for full CUDA graphs.
        for i in tl.range(num_reqs, max_num_reqs, BLOCK_SIZE):
            block = i + tl.arange(0, BLOCK_SIZE)
            mask = block < max_num_reqs
            tl.store(seq_lens_ptr + block, 0, mask=mask)
        return

    req_state_idx = tl.load(idx_mapping_ptr + req_id)
    num_computed_tokens = tl.load(num_computed_tokens_ptr + req_state_idx)

    start = tl.load(query_start_loc_ptr + req_id)
    end = tl.load(query_start_loc_ptr + req_id + 1)
    query_len = end - start

    seq_len = num_computed_tokens + query_len
    tl.store(seq_lens_ptr + req_id, seq_len)

    for i in tl.range(0, query_len, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < query_len
        pos = num_computed_tokens + block
        tl.store(pos_ptr + start + block, pos, mask=mask)


def prepare_pos_seq_lens(
    idx_mapping: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_computed_tokens: torch.Tensor,
    pos: torch.Tensor,
    seq_lens: torch.Tensor,
) -> None:
    num_reqs = idx_mapping.shape[0]
    # NOTE(woosuk): We do +1 because the last thread block is used
    # to pad unused seq_lens as 0 for full CUDA graphs.
    _prepare_pos_seq_lens_kernel[(num_reqs + 1,)](
        pos,
        seq_lens,
        idx_mapping,
        query_start_loc,
        num_computed_tokens,
        seq_lens.shape[0],
        BLOCK_SIZE=1024,
    )


@triton.jit
def _combine_sampled_and_draft_tokens_kernel(
    input_ids_ptr,
    idx_mapping_ptr,
    last_sampled_tokens_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    prefill_len_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    cu_num_logits_ptr,
    logits_indices_ptr,
    BLOCK_SIZE: tl.constexpr,
    NUM_NEW_SAMPLED_TOKENS: tl.constexpr = 1,
):
    batch_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)

    # Get the number of logits and draft tokens.
    cu_num_logits_start = tl.load(cu_num_logits_ptr + batch_idx)
    cu_num_logits_end = tl.load(cu_num_logits_ptr + batch_idx + 1)
    num_logits = cu_num_logits_end - cu_num_logits_start
    num_draft_tokens = num_logits - NUM_NEW_SAMPLED_TOKENS

    # Compute the logits indices.
    block = tl.arange(0, BLOCK_SIZE)
    query_end = tl.load(query_start_loc_ptr + batch_idx + 1)
    logits_start = query_end - num_logits
    tl.store(
        logits_indices_ptr + cu_num_logits_start + block,
        logits_start + block,
        mask=block < num_logits,
    )

    seq_len = tl.load(seq_lens_ptr + batch_idx)
    prefill_len = tl.load(prefill_len_ptr + req_state_idx)
    if seq_len <= prefill_len:
        # Handling prefill tokens. No sampled or draft tokens.
        return

    # Keep prompt-tail slots intact; only rewrite generated-token slots.
    first_logit_seq_pos = seq_len - num_logits
    if NUM_NEW_SAMPLED_TOKENS > 0 and first_logit_seq_pos >= prefill_len:
        # Write the last sampled token ID to input_ids.
        last_token_id = tl.load(last_sampled_tokens_ptr + req_state_idx)
        tl.store(input_ids_ptr + logits_start, last_token_id)

    # Write the draft tokens (if any) to input_ids.
    if num_draft_tokens > 0:
        mask = block < num_draft_tokens
        draft_tokens = tl.load(
            draft_tokens_ptr + req_state_idx * draft_tokens_stride + block,
            mask=mask,
        )
        tl.store(
            input_ids_ptr + query_end - num_draft_tokens + block,
            draft_tokens,
            mask=mask,
        )


def combine_sampled_and_draft_tokens(
    input_ids: torch.Tensor,
    idx_mapping: torch.Tensor,
    last_sampled_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    prefill_len: torch.Tensor,
    draft_tokens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_logits: int,
    num_new_sampled_tokens: int = 1,  # excl accepted draft tokens, a.k.a bonus tokens
) -> torch.Tensor:
    assert num_new_sampled_tokens in (0, 1), (
        f"num_new_sampled_tokens must be 0 or 1, got {num_new_sampled_tokens}"
    )
    # use idx_mapping.shape[0] for actual request count
    num_reqs = idx_mapping.shape[0]
    num_speculative_steps = draft_tokens.shape[-1]

    logits_indices = torch.empty(num_logits, dtype=torch.int64, device=input_ids.device)
    _combine_sampled_and_draft_tokens_kernel[(num_reqs,)](
        input_ids,
        idx_mapping,
        last_sampled_tokens,
        query_start_loc,
        seq_lens,
        prefill_len,
        draft_tokens,
        draft_tokens.stride(0),
        cu_num_logits,
        logits_indices,
        NUM_NEW_SAMPLED_TOKENS=num_new_sampled_tokens,
        # NOTE(woosuk): Add num_new_sampled_tokens to ensure the block covers the
        # last sampled token in addition to all draft tokens.
        BLOCK_SIZE=triton.next_power_of_2(
            num_speculative_steps + num_new_sampled_tokens
        ),
    )
    return logits_indices


@triton.jit
def _get_num_sampled_and_rejected_kernel(
    num_sampled_ptr,
    num_rejected_ptr,
    seq_lens_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    prefill_len_ptr,
    IS_SINGLE_TOKEN: tl.constexpr,
):
    batch_idx = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx)

    seq_len = tl.load(seq_lens_ptr + batch_idx)
    prefill_len = tl.load(prefill_len_ptr + req_state_idx)
    is_chunked_prefilling = seq_len < prefill_len

    num_sampled = 1 if IS_SINGLE_TOKEN else tl.load(num_sampled_ptr + batch_idx)
    num_sampled = tl.where(is_chunked_prefilling, 0, num_sampled)
    tl.store(num_sampled_ptr + batch_idx, num_sampled)

    logits_start = tl.load(cu_num_logits_ptr + batch_idx)
    logits_end = tl.load(cu_num_logits_ptr + batch_idx + 1)
    num_logits = logits_end - logits_start

    num_rejected = num_logits - num_sampled
    num_rejected = tl.where(is_chunked_prefilling, 0, num_rejected)
    tl.store(num_rejected_ptr + batch_idx, num_rejected)


def get_num_sampled_and_rejected(
    num_sampled: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_num_logits: torch.Tensor,
    idx_mapping: torch.Tensor,
    prefill_len: torch.Tensor,
    single_token: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    # If single_token, num_sampled is output-only and need not be initialized.
    num_reqs = idx_mapping.shape[0]
    num_rejected = torch.empty_like(num_sampled)
    _get_num_sampled_and_rejected_kernel[(num_reqs,)](
        num_sampled,
        num_rejected,
        seq_lens,
        cu_num_logits,
        idx_mapping,
        prefill_len,
        IS_SINGLE_TOKEN=single_token,
    )
    return num_sampled, num_rejected


@triton.jit
def _post_update_kernel(
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    last_sampled_tokens_ptr,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    sampled_tokens_ptr,
    sampled_tokens_stride,
    num_sampled_ptr,
    num_rejected_ptr,
    query_start_loc_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    draft_tokens_ptr,
    draft_tokens_out_ptr,
    num_draft_tokens,
):
    req_id = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_id)
    if req_state_idx < 0:
        # Filter rows with negative index entries.
        return

    if draft_tokens_ptr is not None:
        for i in range(num_draft_tokens):
            token_id = tl.load(draft_tokens_ptr + req_id * num_draft_tokens + i)
            tl.store(
                draft_tokens_out_ptr + req_state_idx * num_draft_tokens + i, token_id
            )

    total_len = tl.load(total_len_ptr + req_state_idx)
    num_sampled = tl.load(num_sampled_ptr + req_id)
    if num_sampled > 0:
        token_id = tl.load(
            sampled_tokens_ptr + req_id * sampled_tokens_stride + num_sampled - 1
        )
        tl.store(last_sampled_tokens_ptr + req_state_idx, token_id)
        tl.store(total_len_ptr + req_state_idx, total_len + num_sampled)

    for i in range(num_sampled):
        token_id = tl.load(sampled_tokens_ptr + req_id * sampled_tokens_stride + i)
        tl.store(
            all_token_ids_ptr + req_state_idx * all_token_ids_stride + total_len + i,
            token_id,
        )

        if output_bin_counts_ptr is not None:
            token_ptr = (
                output_bin_counts_ptr
                + req_state_idx * output_bin_counts_stride
                + token_id
            )
            count = tl.load(token_ptr)
            tl.store(token_ptr, count + 1)

    if query_start_loc_ptr is None:
        query_len = 0
    else:
        query_start = tl.load(query_start_loc_ptr + req_id)
        query_end = tl.load(query_start_loc_ptr + req_id + 1)
        query_len = query_end - query_start
    num_rejected = tl.load(num_rejected_ptr + req_id)

    computed_delta = query_len - num_rejected
    if computed_delta != 0:
        num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)
        tl.store(num_computed_tokens_ptr + req_state_idx, num_computed + computed_delta)


def post_update(
    # [num_reqs] batch_idx -> req_state_idx; negative index means skip.
    idx_mapping: torch.Tensor,
    # [max_num_reqs]
    num_computed_tokens: torch.Tensor,
    # [max_num_reqs]
    last_sampled_tokens: torch.Tensor,
    # [max_num_reqs, vocab_size]
    output_bin_counts: torch.Tensor | None,
    # [num_reqs, num_speculative_steps + 1]
    sampled_tokens: torch.Tensor,
    # [num_reqs]
    num_sampled: torch.Tensor,
    # [num_reqs]
    num_rejected: torch.Tensor,
    # [num_reqs + 1]
    query_start_loc: torch.Tensor | None,
    # [max_num_reqs, max_model_len]
    all_token_ids: torch.Tensor,
    # [max_num_reqs]
    total_len: torch.Tensor,
    # [num_reqs, num_speculative_steps], contiguous
    draft_tokens: torch.Tensor | None = None,
    # [max_num_reqs, num_speculative_steps], contiguous; required with draft_tokens
    draft_tokens_out: torch.Tensor | None = None,
) -> None:
    num_reqs = idx_mapping.shape[0]
    if draft_tokens is not None:
        # The kernel uses num_speculative_steps as the row stride of both.
        assert draft_tokens_out is not None
        assert draft_tokens.shape[1] == draft_tokens_out.shape[1]
        assert draft_tokens.is_contiguous() and draft_tokens_out.is_contiguous()
    _post_update_kernel[(num_reqs,)](
        idx_mapping,
        num_computed_tokens,
        last_sampled_tokens,
        output_bin_counts,
        output_bin_counts.stride(0) if output_bin_counts is not None else 0,
        sampled_tokens,
        sampled_tokens.stride(0),
        num_sampled,
        num_rejected,
        query_start_loc,
        all_token_ids,
        all_token_ids.stride(0),
        total_len,
        draft_tokens,
        draft_tokens_out,
        draft_tokens.shape[1] if draft_tokens is not None else 0,
        num_warps=1,
    )


@triton.jit
def _post_update_num_computed_tokens_kernel(
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    query_start_loc_ptr,
):
    batch_id = tl.program_id(0)
    query_start = tl.load(query_start_loc_ptr + batch_id)
    query_end = tl.load(query_start_loc_ptr + batch_id + 1)
    query_len = query_end - query_start

    req_state_idx = tl.load(idx_mapping_ptr + batch_id)
    num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)
    tl.store(num_computed_tokens_ptr + req_state_idx, num_computed + query_len)


def post_update_num_computed_tokens(
    # [num_reqs]
    idx_mapping: torch.Tensor,
    # [max_num_reqs]
    num_computed_tokens: torch.Tensor,
    # [num_reqs + 1]
    query_start_loc: torch.Tensor,
) -> None:
    num_reqs = idx_mapping.shape[0]
    _post_update_num_computed_tokens_kernel[(num_reqs,)](
        idx_mapping,
        num_computed_tokens,
        query_start_loc,
    )


@triton.jit
def _expand_idx_mapping_kernel(
    idx_mapping_ptr,
    expanded_idx_mapping_ptr,
    expanded_local_pos_ptr,
    cu_num_logits_ptr,
    BLOCK_SIZE: tl.constexpr,
):
    req_idx = tl.program_id(0)
    start_idx = tl.load(cu_num_logits_ptr + req_idx)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_tokens = end_idx - start_idx

    block = tl.arange(0, BLOCK_SIZE)
    mask = block < num_tokens
    req_state_idx = tl.load(idx_mapping_ptr + req_idx)
    tl.store(expanded_idx_mapping_ptr + start_idx + block, req_state_idx, mask=mask)
    tl.store(expanded_local_pos_ptr + start_idx + block, block, mask=mask)


def expand_idx_mapping(
    idx_mapping: torch.Tensor,
    total_num_logits: int,
    cu_num_logits: torch.Tensor,
    max_expand_len: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_reqs = idx_mapping.shape[0]
    expanded_idx_mapping = idx_mapping.new_empty(total_num_logits)
    expanded_local_pos = torch.empty(
        total_num_logits, dtype=torch.int32, device=idx_mapping.device
    )
    _expand_idx_mapping_kernel[(num_reqs,)](
        idx_mapping,
        expanded_idx_mapping,
        expanded_local_pos,
        cu_num_logits,
        BLOCK_SIZE=triton.next_power_of_2(max_expand_len),
    )
    return expanded_idx_mapping, expanded_local_pos
