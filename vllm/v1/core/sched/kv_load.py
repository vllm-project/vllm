# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side KV load ownership and failure attribution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.v1.request import RequestStatus

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

BlockIds = tuple[list[int], ...]


@dataclass(slots=True)
class KVLoad:
    request: Request
    start_token: int
    fail_fast: bool
    # Synchronous loads keep their blocks until the admitting step returns.
    blocks: BlockIds = ()
    detached_gens: BlockIds | None = None

    def detach(self, manager: KVCacheManager) -> None:
        # Include any later chunks cached while the load was in flight.
        self.blocks = manager.get_block_ids_from_token(
            self.request.request_id, self.start_token
        )
        managers = manager.coordinator.single_type_managers
        self.detached_gens = tuple(
            [group.block_pool.blocks[bid].alloc_gen for bid in ids]
            for group, ids in zip(managers, self.blocks)
        )

    def live_blocks(self, manager: KVCacheManager) -> BlockIds:
        if self.detached_gens is None:
            return self.blocks
        managers = manager.coordinator.single_type_managers
        return tuple(
            [
                bid
                for bid, gen in zip(ids, gens)
                if group.block_pool.blocks[bid].alloc_gen == gen
            ]
            for group, ids, gens in zip(managers, self.blocks, self.detached_gens)
        )


class KVLoadFailures:
    """Resolve one step's errors against the same allocations for all readers."""

    def __init__(
        self,
        manager: KVCacheManager,
        output: KVConnectorOutput,
        sync_loads: dict[str, KVLoad] | None,
    ) -> None:
        self.manager = manager
        self.sync_loads = sync_loads or {}
        self.failed_sync = output.failed_sync_recving
        self.live_blocks = {
            rid: load.live_blocks(manager) for rid, load in self.sync_loads.items()
        }
        # Keep the original report for the detached loader. A reused ID must
        # never implicate a new allocation, even if its prefix hash is identical.
        self.reported = output.invalid_block_ids
        self.invalid_block_ids = self.reported.copy()
        if self.reported:
            for rid, load in self.sync_loads.items():
                if load.detached_gens is not None and load.blocks:
                    reused = set(load.blocks[0]).difference(self.live_blocks[rid][0])
                    self.invalid_block_ids.difference_update(reused)

    def detached_failures(self, blocks_to_evict: set[int]) -> set[str]:
        """Invalidate surviving suffixes even if the failed block was reused."""
        preempted = set()
        for rid, load in self.sync_loads.items():
            request = load.request
            if request.status == RequestStatus.RUNNING or request.has_failed_kv_load:
                continue
            (blocks,) = load.blocks
            for i, bid in enumerate(blocks):
                if bid in self.reported:
                    blocks_to_evict.update(
                        set(self.live_blocks[rid][0]).intersection(blocks[i:])
                    )
                    if request.status == RequestStatus.PREEMPTED:
                        preempted.add(rid)
                    break
        return preempted

    def recomputable_local_readers(
        self,
        affected: set[str],
        requests: dict[str, Request],
        policies: dict[Request, KVLoad],
    ) -> set[str]:
        """Only local readers sharing exclusively optional failures may retry."""
        readers = {
            rid
            for rid in affected
            if requests[rid].status == RequestStatus.RUNNING
            and requests[rid] not in policies
        }
        if not readers:
            return readers

        groups = range(self.manager.num_kv_cache_groups)
        optional: list[set[int]] = [set() for _ in groups]
        required: list[set[int]] = [set() for _ in groups]
        invalid = self.invalid_block_ids
        for rid, load in self.sync_loads.items():
            blocks = self.live_blocks[rid]
            if rid in self.failed_sync:
                failed = required if load.fail_fast else optional
                for group, ids in zip(failed, blocks):
                    group.update(ids)
            elif invalid and not load.fail_fast:
                optional[0].update(invalid.intersection(blocks[0]))

        if invalid:
            # A later chunk can report an earlier load. Exclude its local prefix.
            for rid in affected:
                prior = policies.get(requests[rid])
                if prior is not None and not prior.fail_fast and not prior.blocks:
                    (ids,) = self.manager.get_block_ids_from_token(
                        rid, prior.start_token
                    )
                    optional[0].update(invalid.intersection(ids))
            required[0].update(invalid - optional[0])

        if not any(optional):
            return set()
        shares = self.manager.get_block_ids_from_first_of
        return {
            rid
            for rid in readers
            if shares(rid, optional) is not None and shares(rid, required) is None
        }
