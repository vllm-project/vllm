# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import subprocess
import sys
from itertools import product

import numpy as np
import pytest
import torch

from vllm.benchmarks.eplb_replay import (
    SourceExpertTrace,
    compare,
    migration_cost,
    replay,
)
from vllm.distributed.eplb.eplb_state import compute_logical_maps
from vllm.distributed.eplb.migration_scheduler import schedule_migration_batches


def make_trace(
    counts: list,
    placement: list,
    rank_to_node: list[int],
    *,
    sample_topk: list[list[int]] | None = None,
    sample_sources: list[int] | None = None,
    sample_tokens: list[int] | None = None,
) -> SourceExpertTrace:
    counts_array = np.array(counts, dtype=np.int64)
    samples = np.array(sample_topk or [], dtype=np.int64)
    if not samples.size:
        samples = np.empty((0, 1), dtype=np.int64)
    num_samples = samples.shape[0]
    return SourceExpertTrace(
        expert_counts=counts_array,
        rank_to_node=np.array(rank_to_node, dtype=np.int64),
        physical_to_logical=np.array(placement, dtype=np.int64),
        sample_layer_ids=np.zeros(num_samples, dtype=np.int64),
        sample_source_ranks=np.array(
            sample_sources or [0] * num_samples, dtype=np.int64
        ),
        sample_token_indices=np.array(
            sample_tokens or list(range(num_samples)), dtype=np.int64
        ),
        sample_topk_ids=samples,
        payload_bytes=4,
    )


def test_replay_distinguishes_local_and_remote_equal_load() -> None:
    counts = [[[8, 0], [0, 8]]]
    local = replay(make_trace(counts, [[0, 1]], [0, 1]))
    remote = replay(make_trace(counts, [[1, 0]], [0, 1]))

    np.testing.assert_array_equal(local.rank_load, [[8, 8]])
    np.testing.assert_array_equal(remote.rank_load, [[8, 8]])
    assert local.load_imbalance == remote.load_imbalance == 1.0
    assert local.cross_node_pairs == 0
    assert remote.cross_node_pairs == 16
    assert remote.linear_cross_node_bytes == 64


def test_comparison_accepts_candidate_placement_without_mutating_trace() -> None:
    trace = make_trace([[[8, 0], [0, 8]]], [[0, 1]], [0, 1])
    candidate = np.array([[1, 0]], dtype=np.int64)

    result = compare(trace, physical_to_logical=candidate)

    assert result.control.cross_node_pairs == 0
    assert result.candidate.cross_node_pairs == 16
    assert result.within_balance_tolerance
    np.testing.assert_array_equal(trace.physical_to_logical, [[0, 1]])


def test_node_local_replicas_reduce_traffic_without_changing_balance() -> None:
    # Expert 0 has one replica on each node. Sources 0 and 2 have equal demand.
    trace = make_trace(
        [[[100], [0], [100], [0]]],
        [[0, 0, 0, 0]],
        [0, 0, 1, 1],
    )
    hashed = replay(trace)
    node_local = replay(trace, replica_selection="node")

    assert hashed.load_imbalance == node_local.load_imbalance == 1.0
    assert hashed.cross_node_pairs == 100
    assert node_local.cross_node_pairs == 0


def test_sampled_fanout_keeps_topk_cooccurrence() -> None:
    trace = make_trace(
        [[[0, 0], [0, 0], [0, 0]]],
        [[1, 0, 1]],
        [0, 1, 1],
        sample_topk=[[0, 1], [0, 1]],
        sample_sources=[0, 2],
        sample_tokens=[1, 1],
    )
    result = replay(trace)

    # Both experts chosen by source 0 live on remote node 1 but require only one
    # destination-node send. Source 2 is already on node 1.
    assert result.sampled_remote_node_fanout == 0.5
    assert result.sampled_cross_node_bytes_per_token == 2


@pytest.mark.parametrize("token_index", [0, 1, 2, 7])
def test_sampled_control_matches_router_replica_map(token_index: int) -> None:
    placement = [0, 1, 0, 0]
    logical_map, replica_counts = compute_logical_maps(
        torch.tensor(placement, device="cpu"), num_logical_experts=2
    )
    # The router multiplies the original row index and wraps to 32 bits
    # before taking the replica modulus.
    hashed = (token_index * 2654435769) % (1 << 32)
    replica = hashed % int(replica_counts[0])
    source = int(logical_map[0, replica])
    counts = np.zeros((1, 4, 2), dtype=np.int64)
    counts[0, source, 0] = 1
    trace = make_trace(
        counts.tolist(),
        [placement],
        [0, 1, 2, 3],
        sample_topk=[[0]],
        sample_sources=[source],
        sample_tokens=[token_index],
    )

    result = replay(trace)

    assert result.sample_count == 1
    assert result.sampled_remote_rank_fanout == 0
    assert result.sampled_remote_node_fanout == 0


def test_cli_comparison_distinguishes_pairs_from_node_fanout(tmp_path) -> None:
    trace = make_trace(
        [[[1, 0, 1], [0, 0, 0], [1, 1, 0], [0, 0, 0]]],
        [[0, 1, 0, 2]],
        [0, 0, 1, 1],
        sample_topk=[[0, 2], [0, 1]],
        sample_sources=[0, 2],
        sample_tokens=[1, 0],
    )
    path = tmp_path / "trace.npz"
    trace.save(path)
    result = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-m",
                "vllm.benchmarks.eplb_replay",
                str(path),
                "--compare",
                "--replica-selection",
                "node",
            ],
            text=True,
        )
    )

    control, candidate = result["control"], result["candidate"]
    assert result["within_balance_tolerance"] is True
    assert control["rank_load"] == candidate["rank_load"] == [[1, 1, 1, 1]]
    assert (control["cross_node_pairs"], candidate["cross_node_pairs"]) == (3, 2)
    # Stable slot order and the router hash pick slots 2 and 0 for expert 0.
    assert (
        control["sampled_remote_rank_fanout"],
        candidate["sampled_remote_rank_fanout"],
    ) == (2, 1)
    assert (
        control["sampled_remote_node_fanout"]
        == candidate["sampled_remote_node_fanout"]
        == 1
    )


def test_comparison_rejects_traffic_savings_beyond_balance_tolerance() -> None:
    trace = make_trace([[[100], [0]]], [[0, 0]], [0, 1])
    result = compare(trace, replica_selection="node")

    assert result.control.cross_node_pairs == 50
    assert result.candidate.cross_node_pairs == 0
    assert result.relative_imbalance_change == 1
    assert not result.within_balance_tolerance
    assert compare(
        trace, replica_selection="node", max_imbalance_regression=1
    ).within_balance_tolerance


def test_comparison_requires_the_same_replica_budget() -> None:
    trace = make_trace([[[100], [0]]], [[0, 0]], [0, 1])
    with pytest.raises(ValueError, match="same shape"):
        compare(trace, physical_to_logical=np.array([[0, 0, 0, 0]]))


def test_trace_round_trip_and_size_limit(tmp_path) -> None:
    trace = make_trace([[[3], [4]]], [[0, 0]], [0, 1])
    path = tmp_path / "trace.npz"
    trace.save(path)

    loaded = SourceExpertTrace.load(path)
    np.testing.assert_array_equal(loaded.expert_counts, trace.expert_counts)
    with pytest.raises(ValueError, match="exceeding"):
        SourceExpertTrace.load(path, max_uncompressed_bytes=1)


def test_trace_rejects_object_arrays(tmp_path) -> None:
    trace = make_trace([[[3]]], [[0]], [0])
    path = tmp_path / "trace.npz"
    trace.save(path)
    with np.load(path, allow_pickle=False) as data:
        arrays = {name: data[name] for name in data.files}
    arrays["sample_topk_ids"] = np.array([[object()]], dtype=object)
    np.savez(path, **arrays)

    with pytest.raises(ValueError, match="failed to load trace"):
        SourceExpertTrace.load(path)


def test_trace_rejects_inconsistent_source_dimension() -> None:
    with pytest.raises(ValueError, match="rank_to_node"):
        make_trace([[[3], [4]]], [[0, 0]], [0])


def test_migration_cost_counts_each_new_expert_once_per_destination() -> None:
    old = np.array([[0, 1, 1, 1, 1, 2]], dtype=np.int64)
    new = np.array([[0, 0, 1, 0, 0, 2]], dtype=np.int64)
    # Rank 0 can copy expert 0 locally. Rank 1 needs one receive for two slots.
    cost = migration_cost(
        old,
        new,
        np.array([0, 1], dtype=np.int64),
        np.array([128], dtype=np.int64),
    )

    batches = schedule_migration_batches(3, old[0], new[0])
    transfers = [
        (flow.src_rank, flow.dst_rank, expert_id)
        for batch in batches
        for flow in batch
        for expert_id in flow.expert_ids
    ]
    assert transfers == [(0, 1, 0)]
    assert cost.incoming_replicas == len(transfers)
    assert cost.incoming_bytes == 128 * len(transfers)


def test_migration_cost_rejects_sparse_expert_ids() -> None:
    placement = np.array([[0, 1 << 40]], dtype=np.int64)
    with pytest.raises(ValueError, match="smaller than physical slots"):
        migration_cost(
            placement,
            placement,
            np.array([0, 1], dtype=np.int64),
            np.array([1], dtype=np.int64),
        )


def test_all_small_placements_match_linear_cross_node_oracle() -> None:
    counts = np.array([[[3, 1], [2, 5], [4, 2]]], dtype=np.int64)
    trace = make_trace(counts.tolist(), [[0, 0, 1]], [0, 1, 1])

    for values in product(range(2), repeat=3):
        if len(set(values)) != 2:
            continue
        placement = np.array([values], dtype=np.int64)
        result = replay(trace, physical_to_logical=placement)
        expected = 0.0
        for source, expert_counts in enumerate(counts[0]):
            for expert, count in enumerate(expert_counts):
                owners = np.flatnonzero(placement[0] == expert)
                remote = sum(
                    trace.rank_to_node[owner] != trace.rank_to_node[source]
                    for owner in owners
                )
                expected += count * remote / owners.size
        assert result.cross_node_pairs == expected
