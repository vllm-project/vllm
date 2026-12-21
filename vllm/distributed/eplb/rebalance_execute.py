# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The actual execution of the rearrangement.

This involves the exchange of expert weights between GPUs.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch.distributed import ProcessGroup, all_gather

from vllm.distributed.eplb.eplb_communicator import EplbCommunicator
from vllm.distributed.eplb.eplb_utils import CpuGpuEvent, device_stream
from vllm.distributed.eplb.migration_scheduler import (
    MigrationFlow,
    schedule_migration_batches,
)
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import async_tensor_h2d

logger = init_logger(__name__)


@dataclass
class TransferMetadata:
    """Metadata describing a completed EPLB buffer transfer."""

    is_unchanged: np.ndarray
    """Mask of (num_local_experts,) indicating experts unchanged after rebalance."""
    is_received_locally: np.ndarray
    """Mask of (num_local_experts,) indicating experts received from local data."""
    recv_primary_mask: np.ndarray
    """Mask of (num_local_experts,) indicating primary experts received."""
    recv_count: int
    """Number of received experts for the layer."""
    recv_expert_ids: np.ndarray
    """Expert ids (num_local_experts,) of remote primary experts."""
    recv_dst_rows: np.ndarray
    """Target expert indices (num_local_experts,) in local tensors to send."""
    buffer_rows: np.ndarray | None = None
    """Buffer row of each local row (-1 if unused); None means the buffer row
    equals the local row. Set when several layers share one buffer."""


@dataclass
class AsyncEplbLayerResult:
    """The result of one completed async EPLB layer transfer."""

    layer_idx: int
    """Index of the MoE layer that was transferred."""
    new_physical_to_logical_map: torch.Tensor
    """
    New physical→logical mapping for layers_idx, on CPU.
    Shape: (num_physical_experts)
    """
    transfer_metadata: TransferMetadata
    """Metadata describing what was received during transfer_layer."""
    consumed_event: CpuGpuEvent
    """
    Event used to synchronize access to the intermediate buffer. The async worker calls
    wait() after it finishes transferring weights to the intermediate buffer. The main
    thread calls record() after it finishes transferring weights out of the intermediate
    buffer in _move_to_workspace()
    """


def get_ep_ranks_with_experts_batch(
    expert_ids: np.ndarray,
    num_local_experts: int,
    old_indices: np.ndarray,
    new_indices: np.ndarray,
) -> tuple[dict[int, list[int]], dict[int, list[int]]]:
    """Get the ranks of the experts that need to be exchanged.

    Args:
        expert_ids: 1D array of expert indices to query.
        num_local_experts: The number of local experts.
        old_indices: The old indices of the experts.
        new_indices: The new indices of the experts.

    Returns:
        A tuple of two dictionaries mapping expert_id to:
        - ranks_to_send: The ranks that have this expert and need to send.
        - ranks_to_recv: The ranks that need to receive this expert.

    """
    ranks_to_send_map: dict[int, list[int]] = {}
    ranks_to_recv_map: dict[int, list[int]] = {}

    # Fast path: if no experts, return empty dicts
    if expert_ids.size == 0:
        return ranks_to_send_map, ranks_to_recv_map

    unique_experts = np.unique(expert_ids)
    num_positions = len(old_indices)
    position_indices = np.arange(num_positions, dtype=np.int32)

    # Vectorized approach: find all positions matching any query expert in one pass
    # Use np.isin to get boolean masks for all relevant positions at once
    old_relevant_mask = np.isin(old_indices, unique_experts)
    new_relevant_mask = np.isin(new_indices, unique_experts)

    # Process old_indices (send ranks)
    if np.any(old_relevant_mask):
        old_relevant_positions = position_indices[old_relevant_mask]
        old_relevant_experts = old_indices[old_relevant_mask]
        old_relevant_ranks = old_relevant_positions // num_local_experts

        # Sort by expert first, then by position (to maintain first-appearance order)
        sort_order = np.lexsort((old_relevant_positions, old_relevant_experts))
        sorted_experts = old_relevant_experts[sort_order]
        sorted_ranks = old_relevant_ranks[sort_order]

        # Find boundaries where expert changes
        expert_boundaries = np.concatenate(
            [[0], np.where(np.diff(sorted_experts) != 0)[0] + 1, [len(sorted_experts)]]
        )

        # For each expert, extract unique ranks in order of first appearance
        for i in range(len(expert_boundaries) - 1):
            start, end = expert_boundaries[i], expert_boundaries[i + 1]
            expert = int(sorted_experts[start])
            expert_ranks = sorted_ranks[start:end]

            # Get unique ranks preserving order
            _, unique_idx = np.unique(expert_ranks, return_index=True)
            unique_ranks = expert_ranks[np.sort(unique_idx)]
            ranks_to_send_map[expert] = unique_ranks.tolist()

    # Process new_indices (recv ranks)
    if np.any(new_relevant_mask):
        new_relevant_positions = position_indices[new_relevant_mask]
        new_relevant_experts = new_indices[new_relevant_mask]
        new_relevant_ranks = new_relevant_positions // num_local_experts

        # Sort by expert first, then by position
        sort_order = np.lexsort((new_relevant_positions, new_relevant_experts))
        sorted_experts = new_relevant_experts[sort_order]
        sorted_ranks = new_relevant_ranks[sort_order]

        # Find boundaries where expert changes
        expert_boundaries = np.concatenate(
            [[0], np.where(np.diff(sorted_experts) != 0)[0] + 1, [len(sorted_experts)]]
        )

        # For each expert, extract unique ranks and exclude local copies
        for i in range(len(expert_boundaries) - 1):
            start, end = expert_boundaries[i], expert_boundaries[i + 1]
            expert = int(sorted_experts[start])
            expert_ranks = sorted_ranks[start:end]

            # Get unique ranks preserving order
            _, unique_idx = np.unique(expert_ranks, return_index=True)
            unique_ranks = expert_ranks[np.sort(unique_idx)]

            # Remove ranks that have local copies (in send map)
            send_ranks_set = set(ranks_to_send_map.get(expert, []))
            recv_ranks_actual = [
                int(r) for r in unique_ranks if r not in send_ranks_set
            ]
            ranks_to_recv_map[expert] = recv_ranks_actual

    # Handle experts that only appear in old (send only) or new (recv only)
    for expert in unique_experts:
        expert = int(expert)
        if expert not in ranks_to_send_map:
            ranks_to_send_map[expert] = []
        if expert not in ranks_to_recv_map:
            ranks_to_recv_map[expert] = []

    return ranks_to_send_map, ranks_to_recv_map


def _first_rows(local_expert_ids: np.ndarray) -> dict[int, int]:
    """Map each expert to its first local row in `local_expert_ids`."""
    rows: dict[int, int] = {}
    for row, expert_id in enumerate(local_expert_ids.tolist()):
        if expert_id != -1:
            rows.setdefault(expert_id, row)
    return rows


def _recv_masks(
    old_local_expert_ids: np.ndarray, new_local_expert_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Rows keeping their expert, and rows filled without a remote receive."""
    is_unchanged = old_local_expert_ids == new_local_expert_ids
    can_recv_local = np.isin(new_local_expert_ids, old_local_expert_ids)
    is_received_locally = is_unchanged | ((new_local_expert_ids != -1) & can_recv_local)
    return is_unchanged, is_received_locally


def _remote_recv_rows(
    old_local_expert_ids: np.ndarray, new_local_expert_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Experts a rank receives from peers (sorted), and the first row needing each."""
    _, is_received_locally = _recv_masks(old_local_expert_ids, new_local_expert_ids)
    need_recv = ~is_received_locally & (new_local_expert_ids != -1)
    experts, first = np.unique(new_local_expert_ids[need_recv], return_index=True)
    return experts, np.flatnonzero(need_recv)[first]


def buffer_rows_needed(
    old_indices: np.ndarray, new_indices: np.ndarray, num_local_experts: int
) -> list[np.ndarray]:
    """Per rank, the sorted local rows of one layer that are staged in the
    receive buffer: changed rows filled locally or by a primary remote receive.
    Every rank derives the same lists from the global placements."""
    out = []
    for start in range(0, old_indices.shape[0], num_local_experts):
        old_l = old_indices[start : start + num_local_experts]
        new_l = new_indices[start : start + num_local_experts]
        is_unchanged, is_received_locally = _recv_masks(old_l, new_l)
        _, primary = _remote_recv_rows(old_l, new_l)
        mask = ~is_unchanged & is_received_locally
        mask[primary] = True
        out.append(np.flatnonzero(mask))
    return out


def buffer_row_maps(
    rows_needed: list[np.ndarray], base: list[int], num_local_experts: int
) -> list[np.ndarray]:
    """Map each rank's staged rows to buffer rows `base[r]`, `base[r] + 1`, ...;
    -1 for rows that are not staged."""
    maps = []
    for rows, b in zip(rows_needed, base):
        m = np.full((num_local_experts,), -1, dtype=np.int64)
        m[rows] = b + np.arange(rows.shape[0])
        maps.append(m)
    return maps


def _execute_migration_batch(
    batch: list[MigrationFlow],
    old_indices: np.ndarray,
    old_rows: dict[int, int],
    new_rows: dict[int, int],
    ep_rank: int,
    expert_weights: Sequence[torch.Tensor],
    expert_weights_buffers: Sequence[torch.Tensor],
    communicator: EplbCommunicator,
    layer_idx: int,
    recv_rows: list[dict[int, int]] | None,
) -> None:
    """Execute one batch of rank-pair-disjoint expert transfers."""
    # NIXL drains its transfer context in execute(), so each batch restores it.
    communicator.set_transfer_context(old_indices, layer_idx, recv_rows)
    for flow in batch:
        if flow.src_rank == ep_rank:
            for expert_id in flow.expert_ids:
                src_row = _get_migration_row(
                    old_rows, expert_id, flow, ep_rank, mapping_name="old"
                )
                communicator.add_send(
                    [weight[src_row] for weight in expert_weights],
                    flow.dst_rank,
                    expert_id=expert_id,
                )
        elif flow.dst_rank == ep_rank:
            for expert_id in flow.expert_ids:
                dst_row = _get_migration_row(
                    new_rows, expert_id, flow, ep_rank, mapping_name="new"
                )
                communicator.add_recv(
                    [buffer[dst_row] for buffer in expert_weights_buffers],
                    flow.src_rank,
                    expert_id=expert_id,
                )
    # Combining execute calls would erase the scheduler's batch boundaries.
    communicator.execute()


def _execute_migration_batches(
    num_local_experts: int,
    old_indices: np.ndarray,
    new_indices: np.ndarray,
    ep_rank: int,
    expert_weights: Sequence[torch.Tensor],
    expert_weights_buffers: Sequence[torch.Tensor],
    communicator: EplbCommunicator,
    layer_idx: int,
    batches: list[list[MigrationFlow]] | None = None,
) -> None:
    """Execute all contention-aware migration batches for one layer."""
    if batches is None:
        with torch.profiler.record_function("eplb: schedule migration batches"):
            batches = schedule_migration_batches(
                num_local_experts, old_indices, new_indices
            )
    base = ep_rank * num_local_experts
    old_rows = _first_rows(old_indices[base : base + num_local_experts])
    new_rows = _first_rows(new_indices[base : base + num_local_experts])
    # Batched receives land in each expert's first new row (see new_rows).
    recv_rows = None
    if communicator.needs_recv_rows:
        recv_rows = [
            _first_rows(new_indices[b : b + num_local_experts])
            for b in range(0, new_indices.shape[0], num_local_experts)
        ]
    for batch in batches:
        _execute_migration_batch(
            batch=batch,
            old_indices=old_indices,
            old_rows=old_rows,
            new_rows=new_rows,
            ep_rank=ep_rank,
            expert_weights=expert_weights,
            expert_weights_buffers=expert_weights_buffers,
            communicator=communicator,
            layer_idx=layer_idx,
            recv_rows=recv_rows,
        )


def _get_migration_row(
    rows: dict[int, int],
    expert_id: int,
    flow: MigrationFlow,
    ep_rank: int,
    mapping_name: str,
) -> int:
    row = rows.get(expert_id)
    if row is not None:
        return row

    message = (
        f"Expert {expert_id} is missing from the {mapping_name} "
        f"mapping on rank {ep_rank} for migration "
        f"{flow.src_rank} -> {flow.dst_rank}"
    )
    logger.error(message)
    raise RuntimeError(message)


def move_to_buffer(
    num_local_experts: int,
    old_indices: np.ndarray,
    new_indices: np.ndarray,
    expert_weights: Sequence[torch.Tensor],
    expert_weights_buffers: Sequence[torch.Tensor],
    stream: torch.Stream | None,
    ep_rank: int,
    communicator: EplbCommunicator,
    layer_idx: int = 0,
    enable_migration_batching: bool = False,
    migration_batches: list[list[MigrationFlow]] | None = None,
    buffer_maps: list[np.ndarray] | None = None,
    defer_execute: bool = False,
    batch_local_copies: bool = False,
) -> TransferMetadata:
    """Rearranges expert weights during EPLB rebalancing.

    Args:
        num_local_experts: Number of local experts.
        old_indices: (num_experts_total,) ndarray of current (old)
            global-to-locals expert assignments.
        new_indices: (num_experts_total,) ndarray of desired (new)
            global-to-local assignments after rebalance.
        expert_weights: Original expert weights for the layer.
        expert_weights_buffers: Intermediate buffers (one per tensor).
        stream: CUDA/XPU stream for async copies (can be None for sync mode).
        ep_rank: Rank of this process in expert parallel group.
        communicator: EplbCommunicator instance for P2P communication.
        layer_idx: Index of the MoE layer being transferred.
        enable_migration_batching: Schedule remote transfers in batches where
            each rank communicates with at most one peer.
        migration_batches: Optional batches precomputed for this layer.
        buffer_maps: Per-rank local row -> buffer row maps (`buffer_row_maps`)
            so several layers can share the buffer; None stages each row in
            the buffer row of the same index.
        defer_execute: Queue the transfers without executing them; the caller
            runs `communicator.execute()` once for several layers.
        batch_local_copies: Stage the locally received rows with one row-copy
            launch per weight tensor (``copy_rows``) instead of one ``copy_``
            per (row, tensor); same bytes to the same buffer rows.

    Returns:
        TransferMetadata: Metadata needed for completing remote weight transfers.

    """
    assert old_indices.shape == new_indices.shape
    recv_primary_mask = np.zeros((num_local_experts,), dtype=np.bool_)
    send_expert_ids = np.full((num_local_experts,), -1, dtype=np.int64)
    send_src_rows = np.full((num_local_experts,), -1, dtype=np.int32)
    recv_expert_ids = np.full((num_local_experts,), -1, dtype=np.int64)
    recv_dst_rows = np.full((num_local_experts,), -1, dtype=np.int32)

    base = ep_rank * num_local_experts
    local_rows = np.arange(num_local_experts, dtype=np.int32)
    local_global = base + local_rows

    old_local_expert_ids = old_indices[local_global]
    new_local_expert_ids = new_indices[local_global]

    is_unchanged, is_received_locally = _recv_masks(
        old_local_expert_ids, new_local_expert_ids
    )

    # Send map: first src row per unique expert present locally in old mapping
    send_count = 0
    valid_old = old_local_expert_ids != -1
    if np.any(valid_old):
        uniq_experts, first_idx = np.unique(
            old_local_expert_ids[valid_old], return_index=True
        )
        filtered_rows = local_rows[valid_old]
        src_rows = filtered_rows[first_idx]
        send_count = int(uniq_experts.shape[0])
        send_expert_ids[:send_count] = uniq_experts
        send_src_rows[:send_count] = src_rows

    # Recv map: primary dst per unique expert needed remotely
    uniq_recv_experts, dst_rows = _remote_recv_rows(
        old_local_expert_ids, new_local_expert_ids
    )
    recv_count = int(uniq_recv_experts.shape[0])
    recv_expert_ids[:recv_count] = uniq_recv_experts
    recv_dst_rows[:recv_count] = dst_rows
    recv_primary_mask[dst_rows] = True

    eligible_local_buffer_mask = np.logical_and(~is_unchanged, is_received_locally)
    my_map = buffer_maps[ep_rank] if buffer_maps is not None else local_rows

    # 1. Local moves into tmp buffers
    if bool(eligible_local_buffer_mask.any()) and send_count > 0:
        dest_indices = np.nonzero(eligible_local_buffer_mask)[0].tolist()
        expert_to_src_map = dict(
            zip(send_expert_ids[:send_count], send_src_rows[:send_count])
        )
        if batch_local_copies:
            buf_rows: list[int] = []
            src_rows: list[int] = []
            for dst in dest_indices:
                src_local = expert_to_src_map.get(new_local_expert_ids[dst], -1)
                if src_local != -1:
                    buf_rows.append(int(my_map[dst]))
                    src_rows.append(int(src_local))
            if buf_rows:
                with device_stream(stream):
                    copy_rows(expert_weights_buffers, buf_rows, expert_weights, src_rows)
        else:
            for dst in dest_indices:
                expert = new_local_expert_ids[dst]
                src_local = expert_to_src_map.get(expert, -1)
                if src_local != -1:
                    with device_stream(stream):
                        for w, b in zip(expert_weights, expert_weights_buffers):
                            b[my_map[dst]].copy_(w[src_local], non_blocking=True)
    transfer_metadata = TransferMetadata(
        is_unchanged=is_unchanged,
        is_received_locally=is_received_locally,
        recv_primary_mask=recv_primary_mask,
        recv_count=recv_count,
        recv_expert_ids=recv_expert_ids,
        recv_dst_rows=recv_dst_rows,
        buffer_rows=None if buffer_maps is None else my_map,
    )

    # Migration batching is disabled by default and must be explicitly enabled.
    if enable_migration_batching:
        assert buffer_maps is None and not defer_execute
        _execute_migration_batches(
            num_local_experts=num_local_experts,
            old_indices=old_indices,
            new_indices=new_indices,
            ep_rank=ep_rank,
            expert_weights=expert_weights,
            expert_weights_buffers=expert_weights_buffers,
            communicator=communicator,
            layer_idx=layer_idx,
            batches=migration_batches,
        )
        return transfer_metadata

    recv_rows: list[dict[int, int]] | None = None
    if communicator.needs_recv_rows:
        recv_rows = []
        for r, start in enumerate(range(0, old_indices.shape[0], num_local_experts)):
            experts, rows = _remote_recv_rows(
                old_indices[start : start + num_local_experts],
                new_indices[start : start + num_local_experts],
            )
            if buffer_maps is not None:
                rows = buffer_maps[r][rows]
            recv_rows.append(dict(zip(experts.tolist(), rows.tolist())))
    communicator.set_transfer_context(old_indices, layer_idx, recv_rows)

    # 2. Post sends
    if send_count > 0:
        experts = send_expert_ids[:send_count]
        srcs = send_src_rows[:send_count]
        order = np.argsort(experts, kind="stable")
        experts = experts[order]
        srcs = srcs[order]

        send_map, recv_map = get_ep_ranks_with_experts_batch(
            experts,
            num_local_experts,
            old_indices,
            new_indices,
        )

        for expert, src in zip(experts.tolist(), srcs.tolist()):
            ranks_to_send = send_map[expert]
            ranks_to_recv = recv_map[expert]
            if not ranks_to_send or not ranks_to_recv:
                continue
            num_dst_per_sender = len(ranks_to_recv) // len(ranks_to_send)
            sender_pos = ranks_to_send.index(ep_rank)
            recv_begin = sender_pos * num_dst_per_sender
            recv_end = recv_begin + num_dst_per_sender
            recv_ranks = ranks_to_recv[recv_begin:recv_end]
            remainder_start = len(ranks_to_send) * num_dst_per_sender
            recver_pos = remainder_start + sender_pos
            if recver_pos < len(ranks_to_recv):
                recv_ranks.append(ranks_to_recv[recver_pos])
            expert_tensors = [w[src] for w in expert_weights]
            for dst in recv_ranks:
                communicator.add_send(expert_tensors, dst, expert_id=int(expert))

    # 3. Post recvs
    if recv_count > 0:
        experts = recv_expert_ids[:recv_count]
        dsts = recv_dst_rows[:recv_count]
        order = np.argsort(experts, kind="stable")
        experts = experts[order]
        dsts = dsts[order]

        send_map, recv_map = get_ep_ranks_with_experts_batch(
            experts,
            num_local_experts,
            old_indices,
            new_indices,
        )

        for expert, dst in zip(experts.tolist(), dsts.tolist()):
            ranks_to_send = send_map[expert]
            ranks_to_recv = recv_map[expert]
            if not ranks_to_send or not ranks_to_recv:
                continue
            num_dst_per_sender = len(ranks_to_recv) // len(ranks_to_send)
            recver_pos = ranks_to_recv.index(ep_rank)
            remainder_start = len(ranks_to_send) * num_dst_per_sender
            if recver_pos < remainder_start:
                src = ranks_to_send[recver_pos // num_dst_per_sender]
            else:
                src = ranks_to_send[recver_pos - remainder_start]
            communicator.add_recv(
                [b[my_map[dst]] for b in expert_weights_buffers],
                src,
                expert_id=int(expert),
            )

    # 4. Execute transfers and wait for completion.
    if not defer_execute:
        communicator.execute()
    return transfer_metadata


def move_from_buffer(
    expert_weights: Sequence[torch.Tensor],
    expert_weights_buffers: list[torch.Tensor],
    transfer_metadata: TransferMetadata,
    new_indices: np.ndarray,
    ep_rank: int,
) -> None:
    """Copies expert weights from communication buffers back to the target weight
    tensors after EPLB rebalancing.

    Args:
        expert_weights: List of the actual MoE layer weights used in the execution.
        expert_weights_buffers: Intermediate buffers containing the experts weights
            after the transfer is completed.
        transfer_metadata: TransferMetadata containing transfer metadata.
        new_indices: (num_experts_total,) mapping from local rows to desired
            (possibly global) expert id, after rebalance.
        ep_rank: Rank of the process in the expert parallel group.

    """
    is_unchanged = transfer_metadata.is_unchanged
    is_received_locally = transfer_metadata.is_received_locally
    recv_primary_mask = transfer_metadata.recv_primary_mask
    recv_count = transfer_metadata.recv_count
    recv_expert_ids = transfer_metadata.recv_expert_ids
    recv_dst_rows = transfer_metadata.recv_dst_rows
    num_local_experts = is_unchanged.shape[0]

    # Mask for rows to copy back from buffers:
    # copy if locally received OR remote primary recv
    copy_mask = np.logical_or(is_received_locally, recv_primary_mask)
    dst_rows = np.nonzero(np.logical_and(~is_unchanged, copy_mask))[0]
    buffer_rows = transfer_metadata.buffer_rows
    src_rows = dst_rows if buffer_rows is None else buffer_rows[dst_rows]

    # Duplicate remote received rows to non-primary duplicate dsts
    base = ep_rank * num_local_experts
    local_experts = new_indices[base + np.arange(num_local_experts, dtype=np.int32)]
    duplicate_mask = np.logical_and(
        np.logical_and(~is_unchanged, ~is_received_locally),
        np.logical_and(~recv_primary_mask, local_experts != -1),
    )
    if recv_count > 0 and bool(duplicate_mask.any()):
        dup_dst_rows = np.nonzero(duplicate_mask)[0]
        dup_experts = local_experts[dup_dst_rows]

        prim_experts = recv_expert_ids[:recv_count]
        prim_dsts = recv_dst_rows[:recv_count]
        order = np.argsort(prim_experts, kind="stable")
        prim_experts_sorted = prim_experts[order]
        prim_dsts_sorted = prim_dsts[order]
        pos = np.searchsorted(prim_experts_sorted, dup_experts)
        valid = np.logical_and(
            pos < prim_experts_sorted.shape[0],
            prim_experts_sorted[np.minimum(pos, prim_experts_sorted.shape[0] - 1)]
            == dup_experts,
        )
        # Duplicates read the primary's received copy in the buffer, so one launch
        # per tensor covers every row.
        dup_src = prim_dsts_sorted[pos[valid]]
        if buffer_rows is not None:
            dup_src = buffer_rows[dup_src]
        dst_rows = np.concatenate([dst_rows, dup_dst_rows[valid]])
        src_rows = np.concatenate([src_rows, dup_src])

    if dst_rows.size:
        copy_rows(
            expert_weights,
            dst_rows.tolist(),
            expert_weights_buffers,
            src_rows.tolist(),
        )


@triton.jit(do_not_specialize=["num_rows"])
def _copy_rows_kernel(
    dst_ptr, src_ptr, rows_ptr, num_rows, row_len, BLOCK: tl.constexpr
):
    r = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < row_len
    dst_row = tl.load(rows_ptr + r).to(tl.int64)
    src_row = tl.load(rows_ptr + num_rows + r).to(tl.int64)
    v = tl.load(src_ptr + src_row * row_len + offs, mask=mask)
    tl.store(dst_ptr + dst_row * row_len + offs, v, mask=mask)


def _byte_rows(t: torch.Tensor, word: torch.dtype = torch.uint8) -> torch.Tensor:
    """``t`` (contiguous, rows first) as a ``(rows, row_bytes / word size)`` view."""
    return t.reshape(t.shape[0], -1).view(torch.uint8).view(word)


def copy_rows(
    dst: Sequence[torch.Tensor],
    dst_rows: list[int],
    src: Sequence[torch.Tensor],
    src_rows: list[int],
) -> None:
    """`d[i].copy_(s[j])` for every tensor pair `(d, s)` and row pair `(i, j)`,
    in one launch per tensor on CUDA (expert weights are contiguous)."""
    if not dst[0].is_cuda or not all(t.is_contiguous() for t in (*dst, *src)):
        for d, s in zip(dst, src):
            for i, j in zip(dst_rows, src_rows):
                d[i].copy_(s[j], non_blocking=True)
        return
    rows = async_tensor_h2d(dst_rows + src_rows, dst[0].device, torch.int32)
    for d, s in zip(dst, src):
        # Copy raw bytes: Triton has no pointer type for packed sub-byte / scale
        # dtypes (float4_e2m1fn_x2, float8_e8m0fnu) that kernel-layout expert
        # weights use; rows are contiguous, so a byte view is the same copy.
        aligned = all(
            t.nbytes // t.shape[0] % 16 == 0 and t.data_ptr() % 16 == 0 for t in (d, s)
        )
        word = torch.int32 if aligned else torch.uint8
        d, s = _byte_rows(d, word), _byte_rows(s, word)
        row_len = d.numel() // d.shape[0]
        block = 16384 // d.element_size()
        _copy_rows_kernel[(len(dst_rows), triton.cdiv(row_len, block))](
            d, s, rows, len(dst_rows), row_len, BLOCK=block
        )


def transfer_layer(
    old_layer_indices: torch.Tensor,
    new_layer_indices: torch.Tensor,
    expert_weights: Sequence[torch.Tensor],
    expert_weights_buffer: Sequence[torch.Tensor],
    ep_group: ProcessGroup,
    communicator: EplbCommunicator,
    is_profile: bool = False,
    stream: torch.Stream | None = None,
    rank_mapping: dict[int, int] | None = None,
    layer_idx: int = 0,
    enable_migration_batching: bool = False,
    migration_batches: list[list[MigrationFlow]] | None = None,
    buffer_maps: list[np.ndarray] | None = None,
    defer_execute: bool = False,
) -> TransferMetadata:
    """Rearranges the expert weights in place according to the new expert indices.

    The value of the indices arguments are logical indices of the experts,
    while keys are physical.

    Args:
        old_layer_indices: Shape (num_physical_experts,).
        new_layer_indices: Shape (num_physical_experts,).
        expert_weights: Iterable of weight tensors for this layer, each with shape
            (num_local_physical_experts, hidden_size_i).
            For example, a linear layer may have up and down projection.
        expert_weights_buffer: Intermediate buffers (one per weight tensor).
        ep_group: The device process group for expert parallelism.
        communicator: EplbCommunicator instance for P2P communication.
        is_profile (bool): If `True`, do not perform any actual weight copy.
            This is used during profile run, where we only perform dummy
            communications to reserve enough memory for the buffers.
        stream: CUDA stream for async copies (can be None for sync mode).
        rank_mapping: Optional rank mapping for elastic expert parallelism.
        layer_idx: Index of the MoE layer being transferred.
        enable_migration_batching: Schedule remote transfers in batches where
            each rank communicates with at most one peer.
        migration_batches: Optional batches precomputed for this layer.
        buffer_maps: Optional receive-buffer row per local slot, so several
            layers can share one buffer (grouped async transfer).
        defer_execute: Stage the sends without calling communicator.execute();
            the caller executes once for the whole layer group.

    Returns:
        TransferMetadata: Metadata needed for completing remote weight transfers,
            including is_unchanged and is_received_locally masks.

    """
    ep_size = ep_group.size()
    if rank_mapping is not None:
        # Add a layer dimension for compatibility with mapping functions
        old_layer_indices_2d = old_layer_indices.unsqueeze(0)
        new_layer_indices_2d = new_layer_indices.unsqueeze(0)

        if len(rank_mapping) == ep_group.size():
            # scale down
            new_layer_indices_2d = _map_new_expert_indices_with_rank_mapping(
                new_layer_indices_2d,
                rank_mapping,
            )
        else:
            # scale up
            old_layer_indices_2d = _map_old_expert_indices_with_rank_mapping(
                old_layer_indices_2d,
                rank_mapping,
                ep_group.size(),
            )

        # Remove the layer dimension
        old_layer_indices = old_layer_indices_2d.squeeze(0)
        new_layer_indices = new_layer_indices_2d.squeeze(0)

    assert old_layer_indices.shape == new_layer_indices.shape
    num_physical_experts = old_layer_indices.shape[0]
    assert len(expert_weights[0]) >= 1
    num_local_physical_experts = expert_weights[0].shape[0]
    assert num_physical_experts == ep_size * num_local_physical_experts

    old_layer_indices_np = old_layer_indices.cpu().numpy()
    new_layer_indices_np = new_layer_indices.cpu().numpy()

    return move_to_buffer(
        num_local_experts=num_local_physical_experts,
        old_indices=old_layer_indices_np,
        new_indices=new_layer_indices_np,
        expert_weights=expert_weights,
        expert_weights_buffers=expert_weights_buffer,
        stream=stream,
        ep_rank=ep_group.rank(),
        communicator=communicator,
        layer_idx=layer_idx,
        enable_migration_batching=enable_migration_batching,
        migration_batches=migration_batches,
        buffer_maps=buffer_maps,
        defer_execute=defer_execute,
    )


def rearrange_expert_weights_inplace(
    old_global_expert_indices: torch.Tensor,
    new_global_expert_indices: torch.Tensor,
    expert_weights: Sequence[Sequence[torch.Tensor]],
    expert_buffer: Sequence[torch.Tensor],
    ep_group: ProcessGroup,
    communicator: EplbCommunicator,
    is_profile: bool = False,
    rank_mapping: dict[int, int] | None = None,
    gpu_ordered: bool = False,
) -> None:
    """Rearranges the expert weights in place according to the new expert indices.

    The value of the indices arguments are logical indices of the experts,
    while keys are physical.

    Args:
        old_global_expert_indices: Shape (num_moe_layers, num_physical_experts).
        new_global_expert_indices: Shape (num_moe_layers, num_physical_experts).
        expert_weights: A sequence of shape (num_moe_layers)(weight_count)
            of tensors of shape (num_local_physical_experts, hidden_size_i).
            For example, a linear layer may have up and down projection,
            so weight_count = 2. Each weight's hidden size can be different.
        expert_buffer: Pre-allocated receive buffer tensors (one per
            weight tensor in a single layer).
        ep_group: The device process group for expert parallelism.
        communicator: EplbCommunicator instance for P2P communication.
        is_profile (bool): If `True`, do not perform any actual weight copy.
            This is used during profile run, where we only perform dummy
            communications to reserve enough memory for the buffers.
        rank_mapping: A dictionary mapping old rank to new rank.
        gpu_ordered: Sync EPLB with a communicator that has
            ``execute_gpu_ordered`` (symm_mem): per layer, batched local
            stages, GPU barriers around one SM push launch per tensor, and the
            batched copy-back, all enqueued on the current stream with no host
            wait inside the layer loop. The same rows move to the
            same slots as the per-layer CPU-barrier path.

    """
    if rank_mapping is not None:
        if len(rank_mapping) == ep_group.size():
            # scale down
            new_global_expert_indices = _map_new_expert_indices_with_rank_mapping(
                new_global_expert_indices,
                rank_mapping,
            )
        else:
            # scale up
            old_global_expert_indices = _map_old_expert_indices_with_rank_mapping(
                old_global_expert_indices,
                rank_mapping,
                ep_group.size(),
            )

    assert old_global_expert_indices.shape[1] == new_global_expert_indices.shape[1]

    num_moe_layers, num_physical_experts = old_global_expert_indices.shape
    assert len(expert_weights) == num_moe_layers
    assert len(expert_weights[0]) >= 1

    num_local_physical_experts = expert_weights[0][0].shape[0]
    assert new_global_expert_indices.shape == (num_moe_layers, num_physical_experts)

    ep_size = ep_group.size()
    ep_rank = ep_group.rank()
    assert num_physical_experts == ep_size * num_local_physical_experts

    first_layer_weights = list(expert_weights[0])

    if is_profile:
        if communicator.needs_profile_buffer_reservation:
            # Reserve NCCL communication buffers via a dummy all_gather.
            # Backends that pre-allocate their own transfer buffers
            # skip this to avoid the extra memory spike during profiling.
            profile_buffer: list[torch.Tensor] = [
                torch.empty_like(w) for w in first_layer_weights
            ]
            for weight, buffer in zip(expert_weights[0], profile_buffer):
                dummy_recv_buffer = [buffer for _ in range(ep_size)]
                torch.distributed.barrier()
                all_gather(
                    dummy_recv_buffer,
                    weight,
                    group=ep_group,
                )
        return

    weights_buffer = list(expert_buffer)

    # The per-layer transfer plan is built in Python, so both maps have to
    # come back to the host. Once per rearrangement.
    with gpu_sync_allowed():
        old_global_expert_indices_cpu = old_global_expert_indices.cpu().numpy()
        new_global_expert_indices_cpu = new_global_expert_indices.cpu().numpy()

    if gpu_ordered and _one_slot_per_expert(
        old_global_expert_indices_cpu, new_global_expert_indices_cpu
    ):
        _rearrange_gpu_ordered_r0(
            old_global_expert_indices_cpu,
            new_global_expert_indices_cpu,
            expert_weights,
            weights_buffer,
            ep_rank,
            num_local_physical_experts,
            communicator,
        )
        return
    if gpu_ordered:
        assert rank_mapping is None
        execute_gpu_ordered = communicator.execute_gpu_ordered  # type: ignore[attr-defined]
        for layer_idx in range(num_moe_layers):
            transfer_metadata = move_to_buffer(
                num_local_experts=num_local_physical_experts,
                old_indices=old_global_expert_indices_cpu[layer_idx],
                new_indices=new_global_expert_indices_cpu[layer_idx],
                expert_weights=expert_weights[layer_idx],
                expert_weights_buffers=weights_buffer,
                stream=None,
                ep_rank=ep_rank,
                communicator=communicator,
                layer_idx=layer_idx,
                defer_execute=True,
                batch_local_copies=True,
            )
            execute_gpu_ordered()
            move_from_buffer(
                expert_weights=expert_weights[layer_idx],
                expert_weights_buffers=weights_buffer,
                transfer_metadata=transfer_metadata,
                new_indices=new_global_expert_indices_cpu[layer_idx],
                ep_rank=ep_rank,
            )
        return

    for layer_idx in range(num_moe_layers):
        transfer_metadata = move_to_buffer(
            num_local_experts=num_local_physical_experts,
            old_indices=old_global_expert_indices_cpu[layer_idx],
            new_indices=new_global_expert_indices_cpu[layer_idx],
            expert_weights=expert_weights[layer_idx],
            expert_weights_buffers=weights_buffer,
            stream=None,
            ep_rank=ep_rank,
            communicator=communicator,
            layer_idx=layer_idx,
        )

        move_from_buffer(
            expert_weights=expert_weights[layer_idx],
            expert_weights_buffers=weights_buffer,
            transfer_metadata=transfer_metadata,
            new_indices=new_global_expert_indices_cpu[layer_idx],
            ep_rank=ep_rank,
        )


def _one_slot_per_expert(old_map: np.ndarray, new_map: np.ndarray) -> bool:
    """Every layer of both maps is a permutation of 0..P-1 (no redundant
    replicas, no empty slots): each logical expert has exactly one old and one
    new physical slot."""
    num_slots = old_map.shape[1]
    ref = np.arange(num_slots)
    return bool(
        (np.sort(old_map, axis=1) == ref).all()
        and (np.sort(new_map, axis=1) == ref).all()
    )


def _rearrange_gpu_ordered_r0(
    old_map: np.ndarray,
    new_map: np.ndarray,
    expert_weights: Sequence[Sequence[torch.Tensor]],
    weights_buffer: list[torch.Tensor],
    ep_rank: int,
    num_local: int,
    communicator: EplbCommunicator,
) -> None:
    """GPU-ordered sync rearrangement when every expert has one slot in each
    map (R0, the served prefill config), planned with array ops for all
    layers at once. The moves are the per-layer path's: a changed
    local row whose new expert was on this rank is staged locally into buffer
    row = its local row; an expert leaving its rank is pushed by its old rank
    into the new rank's buffer row = the expert's new local row; every changed
    row is copied back from the same buffer row. Per layer: local stage, GPU
    barrier, SM push, GPU barrier, copy-back, all on the current stream."""
    num_layers, num_slots = new_map.shape
    lo, hi = ep_rank * num_local, (ep_rank + 1) * num_local
    layer_ix = np.arange(num_layers)[:, None]
    # slot of each logical expert in the old / new placement: [L, E]
    old_pos = np.empty_like(old_map)
    old_pos[layer_ix, old_map] = np.arange(num_slots)[None, :]
    new_pos = np.empty_like(new_map)
    new_pos[layer_ix, new_map] = np.arange(num_slots)[None, :]
    my_new = new_map[:, lo:hi]  # [L, n] logical expert of each new local row
    changed = old_map[:, lo:hi] != my_new
    src_slot = np.take_along_axis(old_pos, my_new, axis=1)  # its old slot
    local_stage = changed & (src_slot // num_local == ep_rank)
    # experts this rank sends: old slot here, new slot on another rank
    my_old = old_map[:, lo:hi]  # [L, n] logical expert of each old local row
    dst_slot = np.take_along_axis(new_pos, my_old, axis=1)
    sends = dst_slot // num_local != ep_rank
    execute_rows = communicator.execute_gpu_ordered_rows  # type: ignore[attr-defined]
    rows = np.arange(num_local)
    for layer in range(num_layers):
        weights = expert_weights[layer]
        stage = local_stage[layer]
        if stage.any():
            copy_rows(
                weights_buffer,
                rows[stage].tolist(),
                weights,
                (src_slot[layer, stage] - lo).tolist(),
            )
        send = sends[layer]
        d = dst_slot[layer, send]
        execute_rows(weights, rows[send], d // num_local, d % num_local)
        back = rows[changed[layer]]
        if back.size:
            copy_rows(weights, back.tolist(), weights_buffer, back.tolist())


def _map_old_expert_indices_with_rank_mapping(
    old_global_expert_indices: torch.Tensor,
    rank_mapping: dict[int, int],
    new_ep_size: int,
) -> torch.Tensor:
    """Map the old global expert indices to the new global expert indices.

    Args:
        old_global_expert_indices:
            Shape (num_layers, old_ep_size * num_local_physical_experts).
        rank_mapping: Mapping from old rank to new rank.
        new_ep_size: New expert parallelism size.

    Returns:
        Mapped expert indices with shape
        (num_layers, new_ep_size * num_local_physical_experts).

    """
    num_layers, old_num_physical_experts = old_global_expert_indices.shape
    assert rank_mapping, "Rank mapping is required"

    # Get sizes from parameters and rank_mapping
    old_ep_size = len(rank_mapping)
    num_local_physical_experts = old_num_physical_experts // old_ep_size
    new_num_physical_experts = new_ep_size * num_local_physical_experts

    # Create mapped tensor with new shape, initialized to -1
    mapped_expert_indices = torch.full(
        (num_layers, new_num_physical_experts),
        fill_value=-1,
        dtype=old_global_expert_indices.dtype,
        device=old_global_expert_indices.device,
    )

    # Handle rank mapping (scale up/down with rank changes)
    for old_rank in range(old_ep_size):
        new_rank = rank_mapping.get(old_rank)
        if new_rank is not None and new_rank >= 0 and new_rank < new_ep_size:
            # This old rank exists in the new configuration
            old_start_idx = old_rank * num_local_physical_experts
            old_end_idx = (old_rank + 1) * num_local_physical_experts
            new_start_idx = new_rank * num_local_physical_experts
            new_end_idx = (new_rank + 1) * num_local_physical_experts

            mapped_expert_indices[:, new_start_idx:new_end_idx] = (
                old_global_expert_indices[:, old_start_idx:old_end_idx]
            )
        # If new_rank is None or >= new_ep_size, the experts remain -1
        # (scale down case)

    return mapped_expert_indices


def _map_new_expert_indices_with_rank_mapping(
    new_global_expert_indices: torch.Tensor,
    rank_mapping: dict[int, int],
) -> torch.Tensor:
    num_layers, new_num_physical_experts = new_global_expert_indices.shape
    assert rank_mapping, "Rank mapping is required"

    # Get sizes from parameters and rank_mapping
    old_ep_size = len(rank_mapping)
    new_ep_size = sum(new_rank != -1 for new_rank in rank_mapping.values())
    num_local_physical_experts = new_num_physical_experts // new_ep_size
    old_num_physical_experts = old_ep_size * num_local_physical_experts

    mapped_expert_indices = torch.full(
        (num_layers, old_num_physical_experts),
        fill_value=-1,
        dtype=new_global_expert_indices.dtype,
        device=new_global_expert_indices.device,
    )

    for old_rank in range(old_ep_size):
        new_rank = rank_mapping[old_rank]
        if new_rank >= 0 and new_rank < new_ep_size:
            old_start_idx = old_rank * num_local_physical_experts
            old_end_idx = (old_rank + 1) * num_local_physical_experts
            new_start_idx = new_rank * num_local_physical_experts
            new_end_idx = (new_rank + 1) * num_local_physical_experts

            mapped_expert_indices[:, old_start_idx:old_end_idx] = (
                new_global_expert_indices[:, new_start_idx:new_end_idx]
            )

    return mapped_expert_indices


__all__ = ["transfer_layer", "move_from_buffer", "TransferMetadata"]
