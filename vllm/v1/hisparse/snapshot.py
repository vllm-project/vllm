# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Snapshot prefix caching with HiSparse."""

from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple, TypeAlias

from vllm.utils.math_utils import round_down
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.snapshot_kv_cache_coordinator import SnapshotKVCacheCoordinator
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm.v1.hisparse.coordinator import HiSparseCoordinator

# Per position and group, the state blocks to commit, held until then.
_Staged: TypeAlias = dict[int, dict[int, KVCacheBlock]]


class _Publishing(NamedTuple):
    """What a freed request leaves until its last KV is published."""

    tables: Sequence[list[KVCacheBlock]]
    staged: _Staged
    indexer_blocks: list[KVCacheBlock]


class HiSparseSnapshotCoordinator(SnapshotKVCacheCoordinator):
    """Attention KV is published once it is in the host pool, maybe after the request
    finished. A state stays staged until all KV that it needs is published, by any
    request."""

    hisparse: "HiSparseCoordinator"

    def bind_hisparse(self, hisparse: "HiSparseCoordinator") -> None:
        """The host group has moved to a pool of its own."""
        self.hisparse = hisparse
        self._publishing: dict[Request, _Publishing] = {}
        self.connect_pools()

    def _record_checkpoint(
        self, request_id: str, gid: int, position: int, block: KVCacheBlock
    ) -> None:
        staged = self._checkpoints[request_id]
        if gid in staged.get(position, ()):
            return
        super()._record_checkpoint(request_id, gid, position, block)
        if gid in staged.get(position, ()):
            self.block_pool.touch([block])

    def _commit_snapshots(self, request: Request, start: int | None = None) -> None:
        self.on_publish(request, 0, 0)

    def on_publish(self, request: Request, start: int, end: int) -> None:
        """The host pool has the attention KV from `start` to `end` now. A freed
        request gets here once, after its last copy."""
        rid = request.request_id
        if late := self._publishing.pop(request, None):
            self._commit_published(request, late.tables, late.staged, start, end)
            super()._end_request(request)
            self._unstage(late.staged)
            self.block_pool.free_blocks(late.indexer_blocks)
            return
        staged = self._checkpoints[rid]
        self._commit_published(request, self.get_blocks(rid), staged, start, end)
        if not staged:
            del self._checkpoints[rid]

    def _commit_published(
        self,
        request: Request,
        tables: Sequence[list[KVCacheBlock]],
        staged: _Staged,
        start: int,
        end: int,
    ) -> None:
        cache = self.snapshot_cache
        step = self.layout.alignment
        first = round_down(max(start, cache.committed_length(request)), step) + step
        # States can outlive their attention KV. They serve again once it is back.
        for position in sorted({*staged, *range(first, end + 1, step)}):
            # When a request writes on in the block of a state, its key moves to a
            # copy, so look again.
            states = self._cached_states(request, position)
            old = staged.pop(position, {})
            if not (states or old):
                continue
            self.block_pool.touch(list(states.values()))
            self.block_pool.free_blocks(old.values())
            if states and position > cache.committed_length(request):
                cache.commit(request, position, tables, states)
            tip = cache.tips.get(request)
            if tip is None or (tip.alive and position > tip.position):
                if states:
                    staged[position] = states
            else:
                self.block_pool.free_blocks(states.values())

    def _cached_states(
        self, request: Request, position: int
    ) -> dict[int, KVCacheBlock]:
        key = self.layout.key(request.block_hashes, position)
        states = {}
        for gid in self.layout.pending_group_ids:
            state = self.block_pool.get_cached_block_for_group(key, gid)
            if state is None:
                return {}
            states[gid] = state
        return states

    def has_staged(self) -> bool:
        """Whether GPU blocks wait for attention KV to be published."""
        return bool(self._publishing) or any(self._checkpoints.values())

    def _unstage(self, staged: _Staged) -> None:
        for states in staged.values():
            self.block_pool.free_blocks(states.values())

    def _end_request(self, request: Request) -> None:
        rid = request.request_id
        staged = self._checkpoints.pop(rid, {})
        if not self.hisparse.publishes_after_free(rid):
            super()._end_request(request)
            self._unstage(staged)
            return
        tables = self.get_blocks(rid)
        first = self.snapshot_cache.committed_length(request)
        indexer_blocks = [
            block
            for gid in self.layout.kv_group_ids
            if gid != self.hisparse.host_group_id  # It keeps its pages itself.
            for block in tables[gid][first // self.group_block_sizes[gid] :]
        ]
        self.block_pool.touch(indexer_blocks)
        self._publishing[request] = _Publishing(tables, staged, indexer_blocks)
