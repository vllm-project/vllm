# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Sequence

import numpy as np
import pytest
import torch

from vllm.config.parallel import EPLBConfig
from vllm.distributed.eplb.eplb_communicator import (
    EplbCommunicator,
    SymmMemEplbCommunicator,
)
from vllm.distributed.eplb.migration_scheduler import (
    MigrationFlow,
    schedule_migration_batches,
    schedule_migration_batches_for_layers,
)
from vllm.distributed.eplb.rebalance_execute import (
    move_from_buffer,
    move_to_buffer,
    plan_packed_transfer,
)
from vllm.distributed.parallel_state import get_world_group
from vllm.platforms import current_platform


class _MockEplbCommunicator(EplbCommunicator):
    def __init__(self) -> None:
        self.send_calls: list[tuple[list[torch.Tensor], int, int]] = []
        self.recv_calls: list[tuple[list[torch.Tensor], int, int]] = []
        self.context_calls = 0
        self.execute_count = 0

    def add_send(
        self, tensors: list[torch.Tensor], dst_rank: int, expert_id: int
    ) -> None:
        self.send_calls.append((tensors, dst_rank, expert_id))

    def add_recv(
        self, tensors: list[torch.Tensor], src_rank: int, expert_id: int
    ) -> None:
        self.recv_calls.append((tensors, src_rank, expert_id))

    def set_transfer_context(
        self,
        old_indices: np.ndarray,
        layer_idx: int,
        recv_rows: Sequence[dict[int, int]] | None = None,
    ) -> None:
        self.context_calls += 1

    def execute(self) -> None:
        self.execute_count += 1


def test_migration_batching_is_disabled_by_default_and_can_be_enabled() -> None:
    assert not EPLBConfig().enable_migration_batching
    assert EPLBConfig(enable_migration_batching=True).enable_migration_batching


def test_migration_batching_only_applies_to_async_eplb() -> None:
    assert not EPLBConfig(use_async=True).migration_batching_enabled
    assert EPLBConfig(
        use_async=True, enable_migration_batching=True
    ).migration_batching_enabled
    assert not EPLBConfig(
        use_async=True, enable_migration_batching=False
    ).migration_batching_enabled
    assert not EPLBConfig(
        use_async=False, enable_migration_batching=True
    ).migration_batching_enabled


def test_schedule_migration_batches_is_deterministic() -> None:
    transfers = [
        (1, 3, 0),
        (2, 4, 1),
        (0, 1, 2),
        (0, 2, 3),
        (0, 3, 4),
        (0, 4, 5),
    ]
    num_local_experts, old_indices, new_indices = _placements_for_transfers(
        5, transfers
    )

    batches = schedule_migration_batches(num_local_experts, old_indices, new_indices)

    assert [_endpoints(batch) for batch in batches] == [
        [(1, 3), (2, 4)],
        [(0, 1)],
        [(0, 2)],
        [(0, 3)],
        [(0, 4)],
    ]
    for batch in batches:
        _assert_no_endpoint_conflict(batch)


def test_schedule_migration_batches_coalesces_rank_pair() -> None:
    transfers = [
        (0, 1, 0),
        (0, 1, 1),
        (2, 3, 2),
    ]
    num_local_experts, old_indices, new_indices = _placements_for_transfers(
        4, transfers
    )

    assert schedule_migration_batches(num_local_experts, old_indices, new_indices) == [
        [
            MigrationFlow(0, 1, expert_ids=(0, 1)),
            MigrationFlow(2, 3, expert_ids=(2,)),
        ]
    ]


def test_schedule_migration_batches_covers_random_instructions() -> None:
    rng = np.random.default_rng(42)
    transfers = []
    for expert_id in range(80):
        src_rank, dst_rank = rng.integers(0, 8, size=2).tolist()
        if src_rank != dst_rank:
            transfers.append((src_rank, dst_rank, expert_id))
    num_local_experts, old_indices, new_indices = _placements_for_transfers(
        8, transfers
    )

    batches = schedule_migration_batches(num_local_experts, old_indices, new_indices)

    scheduled = _flatten_transfers(batches)
    assert len(scheduled) == len(transfers)
    assert set(scheduled) == set(transfers)
    for batch in batches:
        _assert_no_endpoint_conflict(batch)


def test_schedule_migration_batches_excludes_local_copies() -> None:
    # Old: rank 0 [0, 1], rank 1 [1, 2]. New: rank 1 needs expert 0.
    old_indices = np.array([0, 1, 1, 2], dtype=np.int64)
    new_indices = np.array([0, 1, 0, 2], dtype=np.int64)

    assert schedule_migration_batches(2, old_indices, new_indices) == [
        [MigrationFlow(0, 1, expert_ids=(0,))]
    ]


def test_schedule_migration_batches_requires_matching_shapes() -> None:
    old_indices = np.array([0, 1], dtype=np.int64)
    new_indices = np.array([0], dtype=np.int64)

    with pytest.raises(AssertionError):
        schedule_migration_batches(1, old_indices, new_indices)


def test_schedule_migration_batches_balances_replicas() -> None:
    # Rank 0 and rank 1 hold expert 0; ranks 2, 3, and 4 need it.
    old_indices = np.array([0, 0, 1, 1, 1], dtype=np.int64)
    new_indices = np.array([0, 0, 0, 0, 0], dtype=np.int64)

    batches = schedule_migration_batches(1, old_indices, new_indices)

    assert set(_flatten_transfers(batches)) == {
        (0, 2, 0),
        (0, 4, 0),
        (1, 3, 0),
    }


def test_schedule_migration_batches_for_layers_matches_individual_calls() -> None:
    old_indices = np.array([[0, 1, 2, 3], [3, 2, 1, 0]], dtype=np.int64)
    new_indices = np.array([[1, 2, 3, 0], [0, 3, 2, 1]], dtype=np.int64)

    assert schedule_migration_batches_for_layers(1, old_indices, new_indices) == [
        schedule_migration_batches(1, old_indices[0], new_indices[0]),
        schedule_migration_batches(1, old_indices[1], new_indices[1]),
    ]


@pytest.mark.parametrize("use_precomputed", [False, True])
def test_move_to_buffer_uses_multiple_batches(use_precomputed: bool) -> None:
    old_indices = np.array([0, 1, 2, 3], dtype=np.int64)
    new_indices = np.array([1, 2, 3, 0], dtype=np.int64)
    communicator = _MockEplbCommunicator()
    migration_batches = (
        schedule_migration_batches(1, old_indices, new_indices)
        if use_precomputed
        else None
    )

    move_to_buffer(
        num_local_experts=1,
        old_indices=old_indices,
        new_indices=new_indices,
        expert_weights=[torch.zeros(1, 1)],
        expert_weights_buffers=[torch.zeros(1, 1)],
        stream=None,
        ep_rank=0,
        communicator=communicator,
        layer_idx=7,
        enable_migration_batching=True,
        migration_batches=migration_batches,
    )

    assert communicator.context_calls == 2
    assert communicator.execute_count == 2
    assert [(dst, expert) for _, dst, expert in communicator.send_calls] == [(3, 0)]
    assert [(src, expert) for _, src, expert in communicator.recv_calls] == [(1, 1)]


def test_move_to_buffer_uses_primary_duplicate_destination() -> None:
    old_indices = np.array([0, 1, 2, 3], dtype=np.int64)
    new_indices = np.array([2, 2, 0, 3], dtype=np.int64)
    expert_weights = [torch.zeros(2, 1)]
    recv_buffer = torch.zeros(2, 1)
    communicator = _MockEplbCommunicator()

    transfer_metadata = move_to_buffer(
        num_local_experts=2,
        old_indices=old_indices,
        new_indices=new_indices,
        expert_weights=expert_weights,
        expert_weights_buffers=[recv_buffer],
        stream=None,
        ep_rank=0,
        communicator=communicator,
        enable_migration_batching=True,
    )

    assert len(communicator.recv_calls) == 1
    recv_tensors, src_rank, expert_id = communicator.recv_calls[0]
    assert (src_rank, expert_id) == (1, 2)
    assert recv_tensors[0].data_ptr() == recv_buffer[0].data_ptr()

    recv_buffer[0].fill_(42)
    move_from_buffer(
        expert_weights=expert_weights,
        expert_weights_buffers=[recv_buffer],
        transfer_metadata=transfer_metadata,
        new_indices=new_indices,
        ep_rank=0,
    )
    torch.testing.assert_close(expert_weights[0], torch.full((2, 1), 42.0))


def _endpoints(
    flows: list[MigrationFlow],
) -> list[tuple[int, int]]:
    return [(item.src_rank, item.dst_rank) for item in flows]


def _assert_no_endpoint_conflict(batch: list[MigrationFlow]) -> None:
    endpoints: set[int] = set()
    for flow in batch:
        assert flow.src_rank not in endpoints
        assert flow.dst_rank not in endpoints
        endpoints.update((flow.src_rank, flow.dst_rank))


def _flatten_transfers(
    batches: list[list[MigrationFlow]],
) -> list[tuple[int, int, int]]:
    return [
        (flow.src_rank, flow.dst_rank, expert_id)
        for batch in batches
        for flow in batch
        for expert_id in flow.expert_ids
    ]


def _placements_for_transfers(
    num_ranks: int,
    transfers: list[tuple[int, int, int]],
) -> tuple[int, np.ndarray, np.ndarray]:
    old_counts = [0] * num_ranks
    new_counts = [0] * num_ranks
    for src_rank, dst_rank, _ in transfers:
        old_counts[src_rank] += 1
        new_counts[dst_rank] += 1
    num_local_experts = max(1, *old_counts, *new_counts)
    old_indices = np.full(num_ranks * num_local_experts, -1, dtype=np.int64)
    new_indices = np.full_like(old_indices, -1)
    old_counts = [0] * num_ranks
    new_counts = [0] * num_ranks
    for src_rank, dst_rank, expert_id in transfers:
        old_offset = src_rank * num_local_experts + old_counts[src_rank]
        new_offset = dst_rank * num_local_experts + new_counts[dst_rank]
        old_indices[old_offset] = expert_id
        new_indices[new_offset] = expert_id
        old_counts[src_rank] += 1
        new_counts[dst_rank] += 1
    return num_local_experts, old_indices, new_indices


class _PushRecordingCommunicator(_MockEplbCommunicator):
    """Records each push's target row and each receive's buffer row."""

    def __init__(self, buffer: torch.Tensor) -> None:
        super().__init__()
        self.buffer = buffer
        self.recv_rows: Sequence[dict[int, int]] | None = None
        self.pushes: list[tuple[int, int, int]] = []
        self.landings: list[tuple[int, int]] = []

    @property
    def needs_recv_rows(self) -> bool:
        return True

    def set_transfer_context(
        self,
        old_indices: np.ndarray,
        layer_idx: int,
        recv_rows: Sequence[dict[int, int]] | None = None,
    ) -> None:
        assert recv_rows is not None
        self.recv_rows = recv_rows

    def add_send(
        self, tensors: list[torch.Tensor], dst_rank: int, expert_id: int
    ) -> None:
        assert self.recv_rows is not None
        row = self.recv_rows[dst_rank][expert_id]
        self.pushes.append((dst_rank, expert_id, row))

    def add_recv(
        self, tensors: list[torch.Tensor], src_rank: int, expert_id: int
    ) -> None:
        row_bytes = self.buffer[0].nbytes
        row = (tensors[0].data_ptr() - self.buffer.data_ptr()) // row_bytes
        self.landings.append((expert_id, row))


@pytest.mark.parametrize("enable_migration_batching", [False, True])
@pytest.mark.parametrize("seed", range(8))
def test_push_recv_rows_match_receiver_rows(
    enable_migration_batching: bool, seed: int
) -> None:
    """A push backend writes each expert into exactly the buffer row its
    receiver reads it from, for both the default and the batched path."""
    rng = np.random.default_rng(seed)
    ep_size, num_local, num_logical = 4, 5, 12
    num_physical = ep_size * num_local

    def placement() -> np.ndarray:
        # Every logical expert has a replica; the rest are random redundants.
        experts = np.concatenate(
            [
                np.arange(num_logical),
                rng.integers(0, num_logical, num_physical - num_logical),
            ]
        )
        return rng.permutation(experts).astype(np.int64)

    old_indices, new_indices = placement(), placement()
    pushes: set[tuple[int, int, int]] = set()
    landings: set[tuple[int, int, int]] = set()
    for rank in range(ep_size):
        buffer = torch.zeros(num_local, 3)
        communicator = _PushRecordingCommunicator(buffer)
        move_to_buffer(
            num_local_experts=num_local,
            old_indices=old_indices,
            new_indices=new_indices,
            expert_weights=[torch.zeros(num_local, 3)],
            expert_weights_buffers=[buffer],
            stream=None,
            ep_rank=rank,
            communicator=communicator,
            enable_migration_batching=enable_migration_batching,
        )
        pushes.update(communicator.pushes)
        landings.update((rank, expert, row) for expert, row in communicator.landings)

    assert pushes == landings


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("seed", range(4))
def test_move_from_buffer_cuda_matches_per_row_copies(seed: int) -> None:
    """The batched CUDA copy-back writes the same bytes as the per-row CPU path,
    including duplicate rows and rows whose length is not a multiple of 16."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    world, num_local, ep_rank = 4, 6, int(rng.integers(4))
    num_logical = world * num_local - 3
    old = rng.permutation(np.arange(world * num_local) % num_logical)
    new = rng.integers(num_logical, size=world * num_local)
    new[rng.random(new.shape) < 0.1] = -1
    weights = [
        torch.randint(0, 256, (num_local, 64), dtype=torch.uint8),
        torch.randint(0, 256, (num_local, 3, 5), dtype=torch.uint8),
        torch.randn(num_local, 7).to(torch.bfloat16),
        torch.randn(num_local),
    ]
    buffers = [torch.randint_like(w, 256) for w in weights]
    metadata = move_to_buffer(
        num_local_experts=num_local,
        old_indices=old,
        new_indices=new,
        expert_weights=weights,
        expert_weights_buffers=buffers,
        stream=None,
        ep_rank=ep_rank,
        communicator=_MockEplbCommunicator(),
    )
    cuda_weights = [w.cuda() for w in weights]
    for ws, bs in ((weights, buffers), (cuda_weights, [b.cuda() for b in buffers])):
        move_from_buffer(
            expert_weights=ws,
            expert_weights_buffers=bs,
            transfer_metadata=metadata,
            new_indices=new,
            ep_rank=ep_rank,
        )
    for w, cw in zip(weights, cuda_weights):
        assert torch.equal(w, cw.cpu())


def test_packed_transfer_reuses_rows_across_layers_and_ranks():
    old = torch.tensor([2, 0, 1, 4, 5, 3]).expand(7, -1)
    new = old.clone()
    # Rank 0 alone would overflow at layer 4. Each batch includes a local
    # cycle, a peer exchange and at least one unchanged layer.
    for layer, i, j in [(1, 0, 2), (2, 0, 4), (4, 1, 5), (5, 3, 4)]:
        new[layer, [i, j]] = old[layer, [j, i]]

    tag = torch.arange(len(old))[:, None] * 10
    weights = (old + tag).view(7, 2, 3, 1).transpose(0, 1)
    buffer = torch.empty(2, 3, 1, dtype=weights.dtype)
    for start, end in [(0, 4), (4, 7)]:
        plans = [plan_packed_transfer(old, new, start, rank, 3) for rank in range(2)]
        for rank, plan in enumerate(plans):
            for layer, src, peer, row in plan.sends:
                buffer[peer, row] = weights[rank, layer, src]
        for rank, plan in enumerate(plans):
            plan.commit([[layer] for layer in weights[rank]], [buffer[rank]])
            assert torch.equal(plan.physical_to_logical, new[start:end])
            assert torch.equal(plan.logical_to_physical, new[start:end].argsort())
        expected = old.clone()
        expected[:end] = new[:end]
        assert torch.equal(weights.transpose(0, 1).reshape_as(old), expected + tag)


def test_packed_resident_prefers_local_then_first_global_copy():
    # Three copies of expert 0. Rank 2 rotates locally while rank 3 needs
    # rank 0's copy, even though that slot will be overwritten in this batch.
    old = torch.tensor([[0, 1, 0, 2, 0, 3, 4, 5]])
    new = torch.tensor([[5, 1, 0, 2, 3, 0, 4, 0]])
    plans = [
        plan_packed_transfer(old, new, 0, rank, 2, resident=True) for rank in range(4)
    ]
    assert [p.receives for p in plans] == [[(3, 0)], [], [], [(0, 0)]]
    weights = old.clone().view(4, 2)
    buffer = torch.full_like(weights, -1)
    for rank, plan in enumerate(plans):
        for _, src, peer, row in plan.sends:
            buffer[peer, row] = weights[rank, src]
    for rank, plan in enumerate(plans):
        plan.commit([[weights[rank]]], [buffer[rank]])
    assert torch.equal(weights.view_as(new), new)


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA")
def test_packed_commit_cuda_matches_permutation(dist_init):
    old = torch.arange(24).repeat(3, 1)
    new = old.clone()
    # Contiguous CE, small scattered rows, then a large Triton scatter.
    for i, rows in enumerate(([2, 3], [1, 7], list(range(0, 20, 2)))):
        new[i, rows] = old[i, rows].roll(1)
    data = torch.randint(256, (3, 24, 64, 64), dtype=torch.uint8, device="cuda")
    expected = data[torch.arange(3)[:, None], new]
    weights = [[layer] for layer in data]
    comm = SymmMemEplbCommunicator(get_world_group(), weights[0])
    # A shared NVLink domain can span nodes. Only single-node transfers pack.
    comm.prepare_packed(weights, num_nodes=2)
    assert not comm.supports_packed
    comm.prepare_packed(weights, num_nodes=1)
    assert comm.supports_packed
    plan = plan_packed_transfer(old, new, 0, 0, 24)
    comm.execute_packed(plan, weights)
    plan.commit(weights, comm.owned_expert_buffer)
    assert torch.equal(data, expected)
