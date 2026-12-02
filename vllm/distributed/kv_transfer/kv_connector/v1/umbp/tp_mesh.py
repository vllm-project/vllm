# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replicated TP restores: read disjoint objects and write every KV cache."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import rebuild_cuda_tensor, reduce_tensor

from .data import (
    BlockTransferPlan,
    KVLayoutPlanner,
)
from .runtime import UMBPWorkerHandle


def partition_plans(
    plans: Sequence[BlockTransferPlan],
    tp_rank: int,
    tp_size: int,
) -> tuple[BlockTransferPlan, ...]:
    """Select this rank's window from replicated-only restore plans."""
    width = (len(plans) + tp_size - 1) // tp_size
    return tuple(plans[tp_rank * width : (tp_rank + 1) * width])


class TPReplicatedKVPeerAccess:
    """Access other TP ranks' replicated GPU KV buffers through IPC.

    Opens mappings to existing buffers; it does not copy their KV data.
    """

    def __init__(
        self,
        runtime: UMBPWorkerHandle,
        kv_caches: dict[str, torch.Tensor],
        layout: KVLayoutPlanner,
        replicated_groups: frozenset[int],
    ) -> None:
        from vllm.distributed.parallel_state import get_tp_group

        self.runtime, self.layout = runtime, layout
        self.replicated_groups = replicated_groups
        self.kv_caches = kv_caches  # Keep exported GPU allocations alive.
        self.device = next(iter(kv_caches.values())).device.index
        tp_group = get_tp_group()
        self.tp_rank = tp_group.rank_in_group
        self.tp_size = tp_group.world_size
        self.cpu_group = tp_group.cpu_group
        self.runtime.configure_replica(self._open_peer_kv_caches(kv_caches))

    def _open_peer_kv_caches(self, kv_caches):
        """Exchange IPC handles once and open other TP ranks' replicated buffers."""
        regions = tuple(
            r for r in self.layout.regions if r.group_id in self.replicated_groups
        )
        caches = {r.layer_name: kv_caches[r.layer_name] for r in regions}
        signature = (
            regions,
            [
                (name, cache.shape, cache.stride(), cache.dtype)
                for name, cache in caches.items()
            ],
        )
        # Each consumer needs its own IPC reference-counter ticket.
        ipc_handles_by_rank = [
            {name: reduce_tensor(cache)[1] for name, cache in caches.items()}
            if rank != self.tp_rank
            else None
            for rank in range(self.tp_size)
        ]
        peer_descriptions = [None] * self.tp_size
        dist.all_gather_object(
            peer_descriptions,
            (self.device, signature, ipc_handles_by_rank),
            group=self.cpu_group,
        )
        peers = []
        for rank, (device, peer_signature, handles) in enumerate(peer_descriptions):
            if rank == self.tp_rank:
                continue
            if peer_signature != signature:
                raise ValueError("TP replicated KV layouts differ")
            peer_kv_caches = {}
            for name, args in handles[self.tp_rank].items():
                args = list(args)
                args[6] = self.device  # Open peer memory on this rank's GPU.
                peer_kv_caches[name] = rebuild_cuda_tensor(*args)
            peers.append((device, peer_kv_caches))
        return peers

    def close(self) -> None:
        # Workers drain their local writes before releasing peer mappings.
        dist.barrier(group=self.cpu_group)
        self.runtime.release_replica()
        dist.barrier(group=self.cpu_group)
