# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Locality-aware ordering of EPLB expert replicas.

With redundant experts, the router picks one physical replica for every
(token, logical expert) pair. By default it hashes the token index over all
replicas, so a token is often dispatched to a replica on another node even
when this rank, or another GPU on the same node, holds a copy.

This module reorders each rank's `logical_to_physical_map` so the replicas
closest to that rank come first, and counts the "preferred" replicas for each
logical expert. The routing kernel then hashes over that preferred prefix when
it is non-empty, and over all replicas otherwise (see `eplb_triton.py`).

The reordering is a permutation inside each row, so every consumer that picks
from all replicas sees the same set of physical experts as before.
"""

from dataclasses import dataclass
from typing import Literal

import torch

ReplicaLocalityMode = Literal["rank", "node"]

# Sort keys for a replica, closest first.
_SAME_RANK, _SAME_NODE, _REMOTE, _INVALID = 0, 1, 2, 3


@dataclass(frozen=True)
class ReplicaLocality:
    """Where this rank sits in the EP group, as seen by replica selection."""

    mode: ReplicaLocalityMode
    """`"rank"` prefers replicas on this GPU; `"node"` prefers replicas on
    any GPU of this node."""
    ep_rank: int
    """This rank's index in the EP group."""
    num_local_physical_experts: int
    """Physical expert `p` lives on EP rank `p // num_local_physical_experts`."""
    rank_to_node: torch.Tensor
    """`[ep_size]` int64 CPU tensor: node id of every EP rank."""

    def __post_init__(self) -> None:
        assert self.mode in ("rank", "node"), self.mode
        assert self.num_local_physical_experts > 0
        assert self.rank_to_node.dim() == 1
        assert 0 <= self.ep_rank < self.rank_to_node.numel()


def order_replicas_by_locality(
    logical_to_physical_map: torch.Tensor,
    logical_replica_count: torch.Tensor,
    locality: ReplicaLocality,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reorder replicas closest-first and count the preferred ones.

    Args:
        logical_to_physical_map: `[..., num_logical, slots]` CPU tensor of
            physical expert ids, `-1` where unused (the layout produced by
            `compute_logical_maps`).
        logical_replica_count: `[..., num_logical]` replica counts.
        locality: this rank's position in the EP group.

    Returns:
        reordered_map: same shape as `logical_to_physical_map`. Within each
            row: replicas on this rank, then on this node, then remote ones,
            then the `-1` padding. Ties keep their original order.
        local_replica_count: same shape and dtype as `logical_replica_count`.
            Number of leading entries of each row the router should prefer:
            the same-rank replicas in `"rank"` mode, the same-node replicas
            (this rank included) in `"node"` mode. `0` means "no nearby
            replica, hash over all of them".

    """
    assert logical_to_physical_map.device.type == "cpu"
    assert logical_to_physical_map.shape[:-1] == logical_replica_count.shape

    valid = logical_to_physical_map >= 0
    physical = logical_to_physical_map.clamp(min=0)
    owner_rank = physical // locality.num_local_physical_experts
    rank_to_node = locality.rank_to_node.to(torch.int64)
    assert owner_rank.numel() == 0 or int(owner_rank.max()) < rank_to_node.numel(), (
        "physical expert id outside the EP group"
    )
    owner_node = rank_to_node[owner_rank]
    my_node = rank_to_node[locality.ep_rank]

    same_rank = valid & (owner_rank == locality.ep_rank)
    same_node = valid & (owner_node == my_node)

    sort_key = torch.full_like(logical_to_physical_map, _REMOTE)
    sort_key[same_node] = _SAME_NODE
    sort_key[same_rank] = _SAME_RANK
    sort_key[~valid] = _INVALID
    order = torch.sort(sort_key, dim=-1, stable=True).indices
    reordered_map = torch.gather(logical_to_physical_map, -1, order)

    preferred = same_rank if locality.mode == "rank" else same_node
    local_replica_count = preferred.sum(dim=-1).to(logical_replica_count.dtype)
    return reordered_map, local_replica_count
