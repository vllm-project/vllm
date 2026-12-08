# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import product

import numpy as np
import pytest

from vllm.benchmarks.eplb_replay import (
    SourceExpertTrace,
    migration_cost,
    replay,
)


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


def test_replay_accepts_candidate_placement_without_mutating_trace() -> None:
    trace = make_trace([[[8, 0], [0, 8]]], [[0, 1]], [0, 1])
    candidate = np.array([[1, 0]], dtype=np.int64)

    result = replay(trace, physical_to_logical=candidate)

    assert result.cross_node_pairs == 16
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


def test_migration_cost_counts_only_new_rank_local_replicas() -> None:
    old = np.array([[0, 1, 0, 1]], dtype=np.int64)
    new = np.array([[0, 0, 1, 1]], dtype=np.int64)
    cost = migration_cost(
        old,
        new,
        np.array([0, 1], dtype=np.int64),
        np.array([128], dtype=np.int64),
    )

    assert cost.incoming_replicas == 2
    assert cost.incoming_bytes == 256


def test_migration_cost_rejects_sparse_huge_expert_ids_before_bincount() -> None:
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
