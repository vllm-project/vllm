# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching with HiSparse."""

import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING

from vllm.utils.math_utils import round_down
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.snapshot_kv_cache_coordinator import SnapshotKVCacheCoordinator
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.hisparse.coordinator import HiSparseCoordinator


class HiSparseSnapshotCoordinator(SnapshotKVCacheCoordinator):
    """Attention KV is published once it is in the host pool, maybe after the request
    finished. Until then, a lease keeps the GPU blocks of its snapshots: without a
    snapshot, they would be reused before older ones that have one."""

    hisparse: "HiSparseCoordinator"

    def bind_hisparse(self, hisparse: "HiSparseCoordinator") -> None:
        """The host group has moved to a pool of its own."""
        self.hisparse = hisparse
        # The blocks of freed requests whose last KV is not published yet.
        self._publishing: dict[Request, Sequence[list[KVCacheBlock]]] = {}
        # Per request: blocks that wait for the attention KV up to a position.
        self._leases: dict[Request, dict[tuple[int, int], KVCacheBlock]]
        self._leases = defaultdict(dict)
        self.connect_pools()

    def _commit_snapshots(self, request: Request, start: int | None = None) -> None:
        checkpoints = self._checkpoints.pop(request.request_id, {})
        leases = self._leases[request]
        for position, states in checkpoints.items():
            for gid, state in states.items():
                self.block_pool.touch([state])
                if moved := leases.get((position, gid)):
                    # The request writes on in it. This is a copy.
                    self.block_pool.free_blocks([moved])
                leases[position, gid] = state
        # Their attention KV can be there already, from a load or another request.
        self._commit_at(request, checkpoints)
        self._end_leases(request, self.snapshot_cache.committed_length(request))

    def on_publish(self, request: Request, start: int, end: int) -> None:
        """The host pool has the attention KV from `start` to `end` now. A freed
        request gets here once, after its last copy."""
        step = self.layout.alignment
        self._commit_at(request, range(round_down(start, step) + step, end + 1, step))
        if request in self._publishing:
            del self._publishing[request]
            super()._end_request(request)
            end = sys.maxsize
        self._end_leases(request, end)

    def _commit_at(self, request: Request, positions: Iterable[int]) -> None:
        cache = self.snapshot_cache
        # Another request can have the ID of a freed one.
        tables = self._publishing.get(request) or self.get_blocks(request.request_id)
        for position in sorted(positions):
            if position <= cache.committed_length(request):
                continue
            key = self.layout.key(request.block_hashes, position)
            states = {}
            for gid in self.layout.pending_group_ids:
                if state := self.block_pool.get_cached_block_for_group(key, gid):
                    states[gid] = state
            if len(states) == len(self.layout.pending_group_ids):
                cache.commit(request, position, tables, states)

    def _end_leases(self, request: Request, end: int) -> None:
        leases = self._leases[request]
        done = [key for key in leases if key[0] <= end]
        self.block_pool.free_blocks([leases.pop(key) for key in done])
        if not leases:
            del self._leases[request]  # For `has_leases`.

    def has_leases(self) -> bool:
        """Whether GPU blocks wait for attention KV to be published."""
        return bool(self._leases)

    def _end_request(self, request: Request) -> None:
        rid = request.request_id
        if not self.hisparse.publishes_after_free(rid):
            super()._end_request(request)
            self._end_leases(request, sys.maxsize)
            return
        self._publishing[request] = tables = self.get_blocks(rid)
        first = self.snapshot_cache.committed_length(request)
        blocks = [
            block
            for gid in self.layout.kv_group_ids
            if gid != self.hisparse.host_group_id  # It keeps its pages itself.
            for block in tables[gid][first // self.group_block_sizes[gid] :]
        ]
        self.block_pool.touch(blocks)
        self._leases[request] |= {(sys.maxsize, b.block_id): b for b in blocks}
