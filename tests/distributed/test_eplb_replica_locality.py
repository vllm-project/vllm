# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU tests for locality-aware ordering of EPLB expert replicas."""

import pytest
import torch

from vllm.distributed.eplb.replica_locality import (
    ReplicaLocality,
    order_replicas_by_locality,
)

# 4 EP ranks on 2 nodes (ranks 0-1 on node 0, ranks 2-3 on node 1), with 2
# physical experts per rank: physical expert p lives on rank p // 2.
RANK_TO_NODE = torch.tensor([0, 0, 1, 1])
NUM_LOCAL = 2

# Logical expert 0 has replicas on ranks 3, 0 and 2; logical expert 1 has a
# single replica on rank 1; logical expert 2 has replicas on ranks 2 and 3.
L2P = torch.tensor([[7, 1, 4], [3, -1, -1], [5, 6, -1]])
REPLICAS = torch.tensor([3, 1, 2])


def _locality(mode: str, ep_rank: int) -> ReplicaLocality:
    return ReplicaLocality(
        mode=mode,
        ep_rank=ep_rank,
        num_local_physical_experts=NUM_LOCAL,
        rank_to_node=RANK_TO_NODE,
    )


@pytest.mark.parametrize(
    "mode, ep_rank, expected_map, expected_local",
    [
        # Rank 1 (node 0): only rank 0's copy of expert 0 is on its node.
        ("node", 1, [[1, 7, 4], [3, -1, -1], [5, 6, -1]], [1, 1, 0]),
        ("rank", 1, [[1, 7, 4], [3, -1, -1], [5, 6, -1]], [0, 1, 0]),
        # Rank 2 (node 1): its own copy first, then rank 3's, then remote.
        ("node", 2, [[4, 7, 1], [3, -1, -1], [5, 6, -1]], [2, 0, 2]),
        ("rank", 2, [[4, 7, 1], [3, -1, -1], [5, 6, -1]], [1, 0, 1]),
        # Rank 3 (node 1): same-rank copy of expert 2 moves ahead of rank 2's.
        ("node", 3, [[7, 4, 1], [3, -1, -1], [6, 5, -1]], [2, 0, 2]),
        ("rank", 3, [[7, 4, 1], [3, -1, -1], [6, 5, -1]], [1, 0, 1]),
    ],
)
def test_order_replicas_by_locality(mode, ep_rank, expected_map, expected_local):
    reordered, local = order_replicas_by_locality(
        L2P, REPLICAS, _locality(mode, ep_rank)
    )
    assert reordered.tolist() == expected_map
    assert local.tolist() == expected_local
    assert local.dtype == REPLICAS.dtype


def test_rank_count_never_exceeds_node_count():
    for ep_rank in range(4):
        _, rank_local = order_replicas_by_locality(
            L2P, REPLICAS, _locality("rank", ep_rank)
        )
        _, node_local = order_replicas_by_locality(
            L2P, REPLICAS, _locality("node", ep_rank)
        )
        assert torch.all(rank_local <= node_local)
        assert torch.all(node_local <= REPLICAS)


@pytest.mark.parametrize("mode", ["rank", "node"])
@pytest.mark.parametrize("seed", range(5))
def test_random_maps_are_permuted_closest_first(mode, seed):
    """Rows keep the same replicas, padding stays at the end, and the
    preferred prefix is exactly the replicas on this rank (or node)."""
    gen = torch.Generator().manual_seed(seed)
    num_ranks, num_local, num_layers, num_logical = 8, 4, 3, 12
    rank_to_node = torch.arange(num_ranks) // 4
    num_physical = num_ranks * num_local

    # Random physical_to_logical maps where every logical expert has a copy.
    phy2log = torch.stack(
        [
            torch.cat(
                [
                    torch.randperm(num_logical, generator=gen),
                    torch.randint(
                        num_logical, (num_physical - num_logical,), generator=gen
                    ),
                ]
            )[torch.randperm(num_physical, generator=gen)]
            for _ in range(num_layers)
        ]
    )
    replicas = torch.zeros(num_layers, num_logical, dtype=torch.int64)
    replicas.scatter_add_(1, phy2log, torch.ones_like(phy2log))
    slots = int(replicas.max()) + 1  # always at least one -1 pad
    l2p = torch.full((num_layers, num_logical, slots), -1, dtype=torch.int64)
    for layer in range(num_layers):
        fill = [0] * num_logical
        for phys, log in enumerate(phy2log[layer].tolist()):
            l2p[layer, log, fill[log]] = phys
            fill[log] += 1

    for ep_rank in range(num_ranks):
        locality = ReplicaLocality(mode, ep_rank, num_local, rank_to_node)
        reordered, local = order_replicas_by_locality(l2p, replicas, locality)
        assert reordered.shape == l2p.shape
        assert torch.equal(reordered.sort(dim=-1).values, l2p.sort(dim=-1).values)
        for layer in range(num_layers):
            for log in range(num_logical):
                row = reordered[layer, log].tolist()
                n = int(replicas[layer, log])
                assert all(p >= 0 for p in row[:n])
                assert all(p == -1 for p in row[n:])
                owner_rank = [p // num_local for p in row[:n]]
                if mode == "rank":
                    is_near = [r == ep_rank for r in owner_rank]
                else:
                    is_near = [
                        rank_to_node[r] == rank_to_node[ep_rank] for r in owner_rank
                    ]
                k = int(local[layer, log])
                assert sum(is_near) == k
                assert all(is_near[:k])


def test_rejects_physical_expert_outside_group():
    bad_map = torch.tensor([[8, -1]])  # rank 4 does not exist
    with pytest.raises(AssertionError):
        order_replicas_by_locality(bad_map, torch.tensor([1]), _locality("node", 0))
