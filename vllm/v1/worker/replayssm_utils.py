# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-owned FlashInfer ReplaySSM state and request lifecycle."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, NamedTuple

import torch

from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.ops.gdn_replayssm import (
    gdn_replayssm_materialize,
)
from vllm.model_executor.layers.mamba.ops.selective_state_update_replayssm_spec import (  # noqa: E501
    replayssm_materialize,
)
from vllm.model_executor.models.utils import extract_layer_index
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec


def assign_replayssm_decode_planners(
    kv_cache_config: KVCacheConfig,
    forward_context: Mapping[str, Any],
) -> None:
    """Pick, per cache group, the layer that plans each Triton decode step, and
    bind the stochastic-rounding seed slots of the FlashInfer ReplaySSM layers.

    The ring trackers live in each layer's Mamba page (the last state), so block copies,
    the align pre-copy and KV cache accounting handle them like the rings.
    """
    seeded: list[str] = []
    for group in kv_cache_config.kv_cache_groups:
        names = [
            name
            for name in group.layer_names
            if isinstance(layer := forward_context.get(name), MambaBase)
            and layer.use_replayssm
        ]
        if not names:
            continue
        layers = [forward_context[name] for name in names]
        for layer in layers:
            layer._plans_replayssm_decode = False
        # Triton plans each decode step in the group's first executed layer.
        planner = min(names, key=extract_layer_index)
        forward_context[planner]._plans_replayssm_decode = True
        seeded.extend(
            name
            for name, layer in zip(names, layers)
            if layer.use_flashinfer_replayssm
            and layer.mamba_config.enable_stochastic_rounding
        )
    _bind_replayssm_rand_seeds(forward_context, seeded)


def _bind_replayssm_rand_seeds(
    forward_context: Mapping[str, Any], names: list[str]
) -> None:
    """Give each layer one slot of a shared Philox seed buffer.

    The first executed layer refreshes the whole buffer with one launch per
    step instead of every layer drawing its own seed.
    """
    if not names:
        return
    layers = [forward_context[name] for name in sorted(names, key=extract_layer_index)]
    device = layers[0].kv_cache[1].device
    seeds = layers[0]._replayssm_rand_seeds
    # Extensible caches rebind after capture. Keep the captured address.
    if seeds is None or seeds.numel() != len(layers) or seeds.device != device:
        seeds = torch.zeros(len(layers), dtype=torch.int64, device=device)
    for slot, layer in enumerate(layers):
        layer._replayssm_rand_seed = seeds[slot : slot + 1]
        layer._replayssm_rand_seeds = None
    layers[0]._replayssm_rand_seeds = seeds


def _reinterpret_u64_as_i64(value: int) -> int:
    """Preserve a uint64 pointer bit pattern in a torch.int64 tensor."""
    return value if value < (1 << 63) else value - (1 << 64)


@triton.jit
def _tracker_row(tracker_ptrs, tracker_slot_strides, layer, slot):
    """Address of a slot's (ring_start, num_committed) pair in a layer's page."""
    base = tl.load(tracker_ptrs + layer).to(tl.pointer_type(tl.int32))
    # Page-sized slot strides: index in 64 bits.
    return base + slot.to(tl.int64) * tl.load(tracker_slot_strides + layer)


@triton.jit
def _store_trackers(
    tracker_ptrs,
    tracker_slot_strides,
    first_layer,
    num_layers,
    slot,
    start,
    committed,
    mask,
):
    """Write a slot's trackers to every layer of a cache group."""
    for layer in range(first_layer, first_layer + num_layers):
        row = _tracker_row(tracker_ptrs, tracker_slot_strides, layer, slot)
        tl.store(row, start, mask=mask)
        tl.store(row + 1, committed, mask=mask)


@triton.jit
def mamba_state_copy_boundary(
    num_tokens_running_state,
    new_num_computed,
    block_size: tl.constexpr,
):
    """Return the aligned Mamba state-copy decision and destination."""
    aligned_new_computed = (new_num_computed // block_size) * block_size
    needs_copy = aligned_new_computed >= num_tokens_running_state
    accept_token_bias = aligned_new_computed - num_tokens_running_state
    dest_block_idx = aligned_new_computed // block_size - 1
    return needs_copy, accept_token_bias, dest_block_idx


@triton.jit
def _reset_new_replayssm_slots_kernel(
    idx_mapping,
    src_cols,
    dst_cols,
    block_table_ptrs,
    tracker_ptrs,
    tracker_slot_strides,
    layer_offsets,
    num_layers,
    block_table_strides,
    PAD_SLOT_ID: tl.constexpr,
    HAS_IDX_MAPPING: tl.constexpr,
) -> None:
    """Reset the trackers of a fresh destination slot in this cache group.

    Source and destination are logical block-table columns. Their slot lookups
    distinguish a missing group-local source from a continuation. A
    continuation needs nothing here: the align pre-copy, which runs first,
    copies the source page, trackers included.
    """
    batch_idx = tl.program_id(0)
    group_idx = tl.program_id(1)
    block_table = tl.load(block_table_ptrs + group_idx).to(tl.pointer_type(tl.int32))
    block_table_stride_req = tl.load(block_table_strides + group_idx)
    req_idx = batch_idx
    if HAS_IDX_MAPPING:
        req_idx = tl.load(idx_mapping + batch_idx)
    valid_req = req_idx >= 0

    dst_col = tl.load(dst_cols + req_idx, mask=valid_req, other=-1)
    valid_dst_col = valid_req & (dst_col >= 0)
    dst_slot = tl.load(
        block_table + batch_idx * block_table_stride_req + dst_col,
        mask=valid_dst_col,
        other=PAD_SLOT_ID,
    )
    valid_dst = valid_dst_col & (dst_slot != PAD_SLOT_ID)

    src_col = tl.load(src_cols + req_idx, mask=valid_req, other=-1)
    valid_src_col = valid_req & (src_col >= 0)
    src_slot = tl.load(
        block_table + batch_idx * block_table_stride_req + src_col,
        mask=valid_src_col,
        other=PAD_SLOT_ID,
    )
    valid_src = valid_src_col & (src_slot != PAD_SLOT_ID)

    _store_trackers(
        tracker_ptrs,
        tracker_slot_strides,
        tl.load(layer_offsets + group_idx),
        tl.load(num_layers + group_idx),
        dst_slot,
        0,
        0,
        valid_dst & ~valid_src,
    )


@triton.jit
def _postprocess_replayssm_kernel(
    idx_mapping,
    query_metadata,
    num_computed_tokens,
    num_accepted_tokens,
    is_prefilling,
    live_cols,
    block_table_ptrs,
    tracker_ptrs,
    tracker_slot_strides,
    layer_offsets,
    src_slots_ptrs,
    dst_slots_ptrs,
    plan_ring_start,
    plan_flush_count,
    block_table_strides,
    num_layers,
    MAX_NUM_REQS: tl.constexpr,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    LOGICAL_WINDOW: tl.constexpr,
    RING_BUFFER_LEN: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    QUERY_METADATA_IS_CUMULATIVE: tl.constexpr,
    NUM_COMPUTED_IS_POST_STEP: tl.constexpr,
    HAS_IDX_MAPPING: tl.constexpr,
    MATERIALIZE_PREFIXES: tl.constexpr,
    LIVE_COL_IS_ZERO: tl.constexpr,
) -> None:
    """Commit a completed step and prepare an optional prefix snapshot."""
    batch_idx = tl.program_id(0)
    group_idx = tl.program_id(1)
    block_table = tl.load(block_table_ptrs + group_idx).to(tl.pointer_type(tl.int32))
    # Every layer's page holds the group's trackers: read the first, write all.
    first_layer = tl.load(layer_offsets + group_idx)
    group_layers = tl.load(num_layers + group_idx)
    src_slots = tl.load(src_slots_ptrs + group_idx).to(tl.pointer_type(tl.int32))
    dst_slots = tl.load(dst_slots_ptrs + group_idx).to(tl.pointer_type(tl.int32))
    block_table_stride_req = tl.load(block_table_strides + group_idx)

    # Equal cache specs share logical transitions and replay history. Physical
    # slots and tracker stores remain group-local; only group zero writes plans.
    writes_plan = group_idx == 0
    tl.store(plan_ring_start + batch_idx, 0, mask=writes_plan)
    tl.store(plan_flush_count + batch_idx, -1, mask=writes_plan)

    req_idx = batch_idx
    if HAS_IDX_MAPPING:
        req_idx = tl.load(idx_mapping + batch_idx)
        if req_idx < 0:
            return

    if QUERY_METADATA_IS_CUMULATIVE:
        query_len = tl.load(query_metadata + batch_idx + 1) - tl.load(
            query_metadata + batch_idx
        )
    else:
        query_len = tl.load(query_metadata + batch_idx)

    computed = tl.load(num_computed_tokens + req_idx)
    computed_before = tl.where(
        NUM_COMPUTED_IS_POST_STEP, computed - query_len, computed
    )
    # Staged from forward metadata using Mamba attention's classification.
    prefilling = tl.load(is_prefilling + batch_idx)
    accepted = tl.maximum(tl.load(num_accepted_tokens + req_idx), 1)

    # Derive this request's pre/post-step positions from ReplaySSM metadata.
    computed_after = tl.where(
        prefilling,
        computed_before + query_len,
        computed if NUM_COMPUTED_IS_POST_STEP else computed_before + accepted,
    )
    running_state_pos = tl.where(
        prefilling, computed_after, computed_after - accepted + 1
    )
    boundary, accept_token_bias, dst_col = mamba_state_copy_boundary(
        running_state_pos,
        computed_after,
        MAMBA_BLOCK_SIZE,
    )

    live_col = 0 if LIVE_COL_IS_ZERO else tl.load(live_cols + req_idx)
    valid_live_col = live_col >= 0
    live_slot = tl.load(
        block_table + batch_idx * block_table_stride_req + live_col,
        mask=valid_live_col,
        other=PAD_SLOT_ID,
    )
    valid_live = valid_live_col & (live_slot != PAD_SLOT_ID)
    wants_materialize = MATERIALIZE_PREFIXES & valid_live & boundary & (dst_col >= 0)
    dst_slot = tl.load(
        block_table + batch_idx * block_table_stride_req + dst_col,
        mask=wants_materialize,
        other=PAD_SLOT_ID,
    )
    # Block-table writers emit either the null sentinel or an in-capacity ID.
    materialize = wants_materialize & (dst_slot != PAD_SLOT_ID)
    if MATERIALIZE_PREFIXES:
        # FlashInfer's ABI requires packed [layer, batch] tables even though all
        # layers in this cache group share the same physical slot namespace.
        for layer_idx in range(group_layers):
            slot_offset = layer_idx * MAX_NUM_REQS + batch_idx
            tl.store(
                src_slots + slot_offset,
                tl.where(materialize, live_slot, PAD_SLOT_ID),
            )
            tl.store(
                dst_slots + slot_offset,
                tl.where(materialize, dst_slot, PAD_SLOT_ID),
            )
    if prefilling:
        if MATERIALIZE_PREFIXES:
            first_col = computed_before // MAMBA_BLOCK_SIZE
            last_col = tl.maximum(
                (computed_after + MAMBA_BLOCK_SIZE - 1) // MAMBA_BLOCK_SIZE - 1,
                0,
            )
            # Reset every touched prefix block, including intermediate blocks
            # that can later become another request's live source.
            for col in tl.range(first_col, last_col + 1):
                prefill_slot = tl.load(
                    block_table + batch_idx * block_table_stride_req + col
                )
                _store_trackers(
                    tracker_ptrs,
                    tracker_slot_strides,
                    first_layer,
                    group_layers,
                    prefill_slot,
                    0,
                    0,
                    prefill_slot != PAD_SLOT_ID,
                )
        else:
            # Mode none has one live column, regardless of the prompt length.
            _store_trackers(
                tracker_ptrs,
                tracker_slot_strides,
                first_layer,
                group_layers,
                live_slot,
                0,
                0,
                valid_live,
            )
        if wants_materialize & (live_col != dst_col):
            # Prefill already wrote canonical state; only another slot needs a copy.
            tl.store(plan_flush_count + batch_idx, 0, mask=writes_plan)
    elif valid_live:
        live_row = _tracker_row(
            tracker_ptrs, tracker_slot_strides, first_layer, live_slot
        )
        old_start = tl.load(live_row)
        old_committed = tl.load(live_row + 1)
        checkpointed = old_committed + query_len > LOGICAL_WINDOW
        next_start = tl.where(
            checkpointed,
            (old_start + old_committed) % RING_BUFFER_LEN,
            old_start,
        )
        next_committed = tl.where(checkpointed, accepted, old_committed + accepted)
        _store_trackers(
            tracker_ptrs,
            tracker_slot_strides,
            first_layer,
            group_layers,
            live_slot,
            next_start,
            next_committed,
            valid_live,
        )

        if wants_materialize:
            tl.store(plan_ring_start + batch_idx, next_start, mask=writes_plan)
            tl.store(
                plan_flush_count + batch_idx,
                accept_token_bias + 1 + tl.where(checkpointed, 0, old_committed),
                mask=writes_plan,
            )

    # The published destination is canonical and therefore has no live replay.
    # When dst_slot aliases live_slot, these stores intentionally supersede the
    # live tracker update above: the newly published snapshot is canonical.
    _store_trackers(
        tracker_ptrs,
        tracker_slot_strides,
        first_layer,
        group_layers,
        dst_slot,
        0,
        0,
        materialize,
    )


@triton.jit(do_not_specialize=["num_reqs"])
def _compact_replayssm_requests_kernel(
    plan_flush_count,
    active_request_indices,
    num_reqs,
    MAX_NUM_REQS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
) -> None:
    """Build the shared FlashInfer active-request list."""
    offsets = tl.arange(0, BLOCK_SIZE)
    in_capacity = offsets < MAX_NUM_REQS
    active = (offsets < num_reqs) & (
        tl.load(plan_flush_count + offsets, mask=in_capacity, other=-1) >= 0
    )
    active_i32 = active.to(tl.int32)
    output_offsets = tl.cumsum(active_i32, axis=0) - 1
    num_active = tl.sum(active_i32, axis=0)
    tl.store(
        active_request_indices + output_offsets,
        offsets,
        mask=in_capacity & active,
    )
    tl.store(
        active_request_indices + offsets,
        -1,
        mask=in_capacity & (offsets >= num_active),
    )


class _ReplaySSMMaterializeTables(NamedTuple):
    state_ptrs: torch.Tensor
    state_slot_strides: torch.Tensor
    x_cache_ptrs: torch.Tensor
    x_cache_slot_strides: torch.Tensor
    B_cache_ptrs: torch.Tensor
    B_cache_slot_strides: torch.Tensor
    dt_cache_ptrs: torch.Tensor
    dt_cache_slot_strides: torch.Tensor
    A_ptrs: torch.Tensor
    state_scale_ptrs: torch.Tensor
    state_scale_slot_strides: torch.Tensor


class _GDNReplaySSMMaterializeTables(NamedTuple):
    state_ptrs: torch.Tensor
    state_slot_strides: torch.Tensor
    d_cache_ptrs: torch.Tensor
    d_cache_slot_strides: torch.Tensor
    k_cache_ptrs: torch.Tensor
    k_cache_slot_strides: torch.Tensor
    g_cache_ptrs: torch.Tensor
    g_cache_slot_strides: torch.Tensor


@dataclass(slots=True)
class ReplaySSMModelContext:
    """Shared replay plans with independent physical slots for each cache group."""

    mixers: list[Any]
    block_tables: list[torch.Tensor]
    block_table_ptrs: torch.Tensor
    block_table_strides: torch.Tensor
    # Per layer, flat over groups: each page's tracker base and slot stride.
    tracker_ptrs: torch.Tensor
    tracker_slot_strides: torch.Tensor
    # Per group: index of its first layer in the flat per-layer tables.
    layer_offsets: torch.Tensor
    src_slots_ptrs: torch.Tensor
    dst_slots_ptrs: torch.Tensor
    num_layers: torch.Tensor
    materialize_tables: _ReplaySSMMaterializeTables | _GDNReplaySSMMaterializeTables
    src_slots: torch.Tensor
    dst_slots: torch.Tensor
    plan_ring_start: torch.Tensor
    plan_flush_count: torch.Tensor
    active_request_indices: torch.Tensor
    max_num_reqs: int
    mamba_block_size: int
    logical_window: int
    ring_buffer_len: int
    materialize_prefixes: bool
    is_gdn: bool = False

    @classmethod
    def create(
        cls,
        grouped: Sequence[tuple[list[Any], MambaSpec, torch.Tensor]],
        max_num_reqs: int,
        materialize_prefixes: bool,
    ) -> "ReplaySSMModelContext":
        mixers = [mixer for group, _, _ in grouped for mixer in group]
        first = mixers[0]
        first_spec = grouped[0][1]
        # Homogeneous groups share cache-hit lookup, logical columns, and replay
        # transitions. The scheduler still assigns each group its own slots.
        assert all(spec == first_spec for _, spec, _ in grouped), (
            "ReplaySSM trackers require equal Mamba cache specs"
        )
        # Equal specs also mean one mixer type.
        is_gdn = first_spec.mamba_type == MambaAttentionBackendEnum.GDN_ATTN
        geometry = [(state.shape[1:], state.dtype) for state in first.kv_cache[1:]]
        assert all(
            [(state.shape[1:], state.dtype) for state in mixer.kv_cache[1:]] == geometry
            and (is_gdn or mixer.A.dtype == first.A.dtype)
            and mixer.replayssm_buffer_len == first.replayssm_buffer_len
            for mixer in mixers
        ), "ReplaySSM trackers require equal materialization geometry"
        # FlashInfer reads the SSM state and the x and B rings with 16-byte
        # copies. The page layout makes them aligned for supported models;
        # fail clearly instead of faulting inside the kernel otherwise.
        for mixer in mixers:
            if not mixer.use_flashinfer_replayssm:
                continue
            for name, state in zip(
                ("ssm state", "x ring", "B ring"), mixer.kv_cache[1:4]
            ):
                slot_stride = state.stride(0) * state.element_size()
                if state.data_ptr() % 16 or slot_stride % 16:
                    raise ValueError(
                        f"FlashInfer ReplaySSM needs a 16-byte-aligned {name}, "
                        f"but layer {mixer.prefix} has base address "
                        f"{state.data_ptr():#x} and slot stride {slot_stride} "
                        "bytes: this model's Mamba page layout is not aligned."
                    )

        device = first.kv_cache[1].device
        block_tables = [table for _, _, table in grouped]
        src_slots = torch.full(
            (len(mixers), max_num_reqs),
            NULL_BLOCK_ID,
            dtype=torch.int32,
            device=device,
        )
        dst_slots = torch.full_like(src_slots, NULL_BLOCK_ID)
        layer_offsets = [0]
        for group, _, _ in grouped:
            layer_offsets.append(layer_offsets[-1] + len(group))
        # Each pointer selects a group's first row in the flat [layer, batch]
        # allocation. Different group sizes need no padding or per-step concat.
        zero_table = torch.zeros(len(mixers), dtype=torch.int64, device=device)
        materialize_tables: _ReplaySSMMaterializeTables | _GDNReplaySSMMaterializeTables
        if is_gdn:
            states, d_caches, k_caches, g_caches = (
                [m.kv_cache[idx] for m in mixers] for idx in range(1, 5)
            )
            materialize_tables = _GDNReplaySSMMaterializeTables(
                state_ptrs=_cuda_i64_ptrs(states),
                state_slot_strides=_cuda_i64_slot_strides(states),
                d_cache_ptrs=_cuda_i64_ptrs(d_caches),
                d_cache_slot_strides=_cuda_i64_slot_strides(d_caches),
                k_cache_ptrs=_cuda_i64_ptrs(k_caches),
                k_cache_slot_strides=_cuda_i64_slot_strides(k_caches),
                g_cache_ptrs=_cuda_i64_ptrs(g_caches),
                g_cache_slot_strides=_cuda_i64_slot_strides(g_caches),
            )
        else:
            materialize_tables = _ReplaySSMMaterializeTables(
                state_ptrs=_cuda_i64_ptrs([m.kv_cache[1] for m in mixers]),
                state_slot_strides=_cuda_i64_slot_strides(
                    [m.kv_cache[1] for m in mixers]
                ),
                x_cache_ptrs=_cuda_i64_ptrs([m.kv_cache[2] for m in mixers]),
                x_cache_slot_strides=_cuda_i64_slot_strides(
                    [m.kv_cache[2] for m in mixers]
                ),
                B_cache_ptrs=_cuda_i64_ptrs([m.kv_cache[3] for m in mixers]),
                B_cache_slot_strides=_cuda_i64_slot_strides(
                    [m.kv_cache[3] for m in mixers]
                ),
                dt_cache_ptrs=_cuda_i64_ptrs([m.kv_cache[4] for m in mixers]),
                dt_cache_slot_strides=_cuda_i64_slot_strides(
                    [m.kv_cache[4] for m in mixers]
                ),
                A_ptrs=_cuda_i64_ptrs([m.A for m in mixers]),
                state_scale_ptrs=zero_table,
                state_scale_slot_strides=zero_table,
            )
        return cls(
            mixers=mixers,
            block_tables=block_tables,
            block_table_ptrs=_cuda_i64_ptrs(block_tables),
            block_table_strides=_cuda_i64_slot_strides(block_tables),
            tracker_ptrs=_cuda_i64_ptrs([m.kv_cache[-1] for m in mixers]),
            tracker_slot_strides=_cuda_i64_slot_strides(
                [m.kv_cache[-1] for m in mixers]
            ),
            layer_offsets=torch.tensor(
                layer_offsets[:-1], dtype=torch.int32, device=device
            ),
            src_slots_ptrs=_cuda_i64_ptrs(
                [src_slots[offset] for offset in layer_offsets[:-1]]
            ),
            dst_slots_ptrs=_cuda_i64_ptrs(
                [dst_slots[offset] for offset in layer_offsets[:-1]]
            ),
            num_layers=torch.tensor(
                [len(group) for group, _, _ in grouped],
                dtype=torch.int32,
                device=device,
            ),
            materialize_tables=materialize_tables,
            src_slots=src_slots,
            dst_slots=dst_slots,
            plan_ring_start=torch.zeros(max_num_reqs, dtype=torch.int32, device=device),
            plan_flush_count=torch.full(
                (max_num_reqs,), -1, dtype=torch.int32, device=device
            ),
            active_request_indices=torch.full(
                (max_num_reqs,), -1, dtype=torch.int32, device=device
            ),
            max_num_reqs=max_num_reqs,
            mamba_block_size=first_spec.block_size,
            logical_window=int(first.replayssm_buffer_len),
            # Mamba2 x_cache [slots, nheads, R, head_dim]; GDN d_cache
            # [slots, HV, R, V].
            ring_buffer_len=first.kv_cache[2].size(2),
            materialize_prefixes=materialize_prefixes,
            is_gdn=is_gdn,
        )

    def _materialize(self, num_reqs: int) -> None:
        """Publish all canonical prefix snapshots in one kernel launch."""
        first = self.mixers[0]
        tables = self.materialize_tables
        if self.is_gdn:
            assert isinstance(tables, _GDNReplaySSMMaterializeTables)
            state = first.kv_cache[1]
            gdn_replayssm_materialize(
                *tables,
                self.src_slots,
                self.dst_slots,
                self.plan_ring_start,
                self.plan_flush_count,
                self.active_request_indices,
                num_reqs=num_reqs,
                state_dtype=state.dtype,
                ring_dtype=first.kv_cache[2].dtype,
                num_k_heads=first.kv_cache[3].size(1),
                num_v_heads=state.size(1),
                head_k_dim=state.size(3),
                head_v_dim=state.size(2),
                ring_buffer_len=self.ring_buffer_len,
            )
            return
        assert isinstance(tables, _ReplaySSMMaterializeTables)
        mamba_config = first.mamba_config
        if not first.use_flashinfer_replayssm:
            replayssm_materialize(
                *tables[:9],
                self.src_slots,
                self.dst_slots,
                self.plan_ring_start,
                self.plan_flush_count,
                self.active_request_indices,
                num_reqs=num_reqs,
                state_dtype=first.kv_cache[1].dtype,
                input_dtype=first.kv_cache[2].dtype,
                matrixA_dtype=first.A.dtype,
                num_heads=first.kv_cache[1].size(1),
                dim=first.kv_cache[1].size(2),
                dstate=first.kv_cache[1].size(3),
                heads_per_group=(
                    first.kv_cache[1].size(1) // first.kv_cache[3].size(1)
                ),
                ring_buffer_len=self.ring_buffer_len,
            )
            return
        rand_seed = None
        philox_rounds = 0
        if mamba_config.enable_stochastic_rounding:
            rand_seed = torch.randint(
                0, 2**32, (1,), device=self.src_slots.device, dtype=torch.int64
            )
            philox_rounds = mamba_config.stochastic_rounding_philox_rounds or 10
        _load_replayssm_materialize()(
            *tables,
            self.src_slots,
            self.dst_slots,
            self.plan_ring_start,
            self.plan_flush_count,
            self.active_request_indices,
            state_dtype=first.kv_cache[1].dtype,
            input_dtype=first.kv_cache[2].dtype,
            matrixA_dtype=first.A.dtype,
            dim=first.kv_cache[1].size(2),
            dstate=first.kv_cache[1].size(3),
            num_heads=first.kv_cache[1].size(1),
            heads_per_group=(first.kv_cache[1].size(1) // first.kv_cache[3].size(1)),
            max_window=self.logical_window,
            ring_buffer_len=self.ring_buffer_len,
            pad_slot_id=NULL_BLOCK_ID,
            rand_seed=rand_seed,
            philox_rounds=philox_rounds,
        )

    def reset_new_slots(
        self,
        *,
        idx_mapping: torch.Tensor | None,
        src_cols: torch.Tensor,
        dst_cols: torch.Tensor,
        num_reqs: int,
    ) -> None:
        """Reset the trackers of fresh physical slots in all groups.

        Run after the align pre-copy, which copies continuing slots' pages.
        """
        if num_reqs == 0:
            return
        _reset_new_replayssm_slots_kernel[(num_reqs, len(self.block_tables))](
            idx_mapping,
            src_cols,
            dst_cols,
            self.block_table_ptrs,
            self.tracker_ptrs,
            self.tracker_slot_strides,
            self.layer_offsets,
            self.num_layers,
            self.block_table_strides,
            PAD_SLOT_ID=NULL_BLOCK_ID,
            HAS_IDX_MAPPING=idx_mapping is not None,
        )

    def postprocess(
        self,
        *,
        idx_mapping: torch.Tensor | None,
        query_metadata: torch.Tensor,
        query_metadata_is_cumulative: bool,
        num_computed_tokens: torch.Tensor,
        num_computed_is_post_step: bool,
        num_accepted_tokens: torch.Tensor,
        is_prefilling: torch.Tensor,
        live_cols: torch.Tensor | None,
        num_reqs: int,
    ) -> None:
        """Commit all groups before publishing their canonical prefix states."""
        if num_reqs == 0:
            return
        _postprocess_replayssm_kernel[(num_reqs, len(self.block_tables))](
            idx_mapping,
            query_metadata,
            num_computed_tokens,
            num_accepted_tokens,
            is_prefilling,
            live_cols,
            self.block_table_ptrs,
            self.tracker_ptrs,
            self.tracker_slot_strides,
            self.layer_offsets,
            self.src_slots_ptrs,
            self.dst_slots_ptrs,
            self.plan_ring_start,
            self.plan_flush_count,
            self.block_table_strides,
            self.num_layers,
            MAX_NUM_REQS=self.max_num_reqs,
            MAMBA_BLOCK_SIZE=self.mamba_block_size,
            LOGICAL_WINDOW=self.logical_window,
            RING_BUFFER_LEN=self.ring_buffer_len,
            PAD_SLOT_ID=NULL_BLOCK_ID,
            QUERY_METADATA_IS_CUMULATIVE=query_metadata_is_cumulative,
            NUM_COMPUTED_IS_POST_STEP=num_computed_is_post_step,
            HAS_IDX_MAPPING=idx_mapping is not None,
            MATERIALIZE_PREFIXES=self.materialize_prefixes,
            LIVE_COL_IS_ZERO=live_cols is None,
        )
        if not self.materialize_prefixes:
            return
        _compact_replayssm_requests_kernel[(1,)](
            self.plan_flush_count,
            self.active_request_indices,
            num_reqs,
            MAX_NUM_REQS=self.max_num_reqs,
            BLOCK_SIZE=triton.next_power_of_2(self.max_num_reqs),
        )
        self._materialize(num_reqs)


def _cuda_i64_ptrs(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.tensor(
        [_reinterpret_u64_as_i64(t.data_ptr()) for t in tensors],
        dtype=torch.int64,
        device=tensors[0].device,
    )


def _cuda_i64_slot_strides(tensors: list[torch.Tensor]) -> torch.Tensor:
    return torch.tensor(
        [t.stride(0) for t in tensors],
        dtype=torch.int64,
        device=tensors[0].device,
    )


@cache
def _load_replayssm_materialize() -> Callable[..., None]:
    try:
        from flashinfer.mamba.replayssm_materialize import (
            replayssm_materialize,
        )
    except ImportError as e:
        raise ImportError(
            "FlashInfer ReplaySSM prefix caching requires "
            "flashinfer.mamba.replayssm_materialize"
        ) from e
    return replayssm_materialize
