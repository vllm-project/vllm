# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side manager for direct device <-> filesystem offloading."""

from collections import OrderedDict
from collections.abc import Collection, Sequence

from typing_extensions import override

from vllm.v1.kv_offload.base import (
    CommittedHits,
    LoadStoreSpec,
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingManager,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
)
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.common import FSLoadStoreSpec
from vllm.v1.kv_offload.fs.lookup import FsAsyncLookupManager
from vllm.v1.metrics.cache_hit_source import CacheHitSource

DEFAULT_INDEX_SIZE = 100_000


class FSOffloadingManager(OffloadingManager):
    """Tracks content-addressed KV files that the worker moves to and from
    device memory directly, unlike FileSystemTierManager, which stages
    through the CPU tier.

    Keys are looked up on disk asynchronously, so files written by other
    instances or earlier runs are reused. Keys found on disk or stored by
    this instance are remembered in a bounded LRU index, so later requests
    hit without probing again. Dropping a key from the index leaves its
    file on disk.
    """

    @property
    @override
    def supports_request_cache_bypass(self) -> bool:
        return True

    def __init__(
        self,
        file_mapper: FileMapper,
        index_size: int = DEFAULT_INDEX_SIZE,
        enable_events: bool = False,
        locality: Locality | None = None,
    ):
        assert index_size > 0
        self.medium = Medium.STORAGE
        self._enable_events = enable_events
        self.locality = locality
        self._index_size = index_size
        self._index: OrderedDict[OffloadKey, None] = OrderedDict()
        # Keys whose store is in flight; their files may be incomplete.
        self._storing: set[OffloadKey] = set()
        self._fs_lookup = FsAsyncLookupManager(
            file_mapper, tier_type="fs", all_ranks=True
        )

    def _remember(self, key: OffloadKey) -> None:
        self._index[key] = None
        self._index.move_to_end(key)
        if len(self._index) > self._index_size:
            self._index.popitem(last=False)

    @override
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    @override
    def lookup(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        *,
        record_sync: bool = True,
    ) -> Sequence[LookupResult]:
        results = [LookupResult.MISS] * len(keys)
        unprobed: list[int] = []
        for i, key in enumerate(keys):
            if key in self._index:
                results[i] = LookupResult.HIT
            elif key in self._storing:
                results[i] = LookupResult.HIT_PENDING
            else:
                unprobed.append(i)
        if unprobed:
            found = self._fs_lookup.lookup([keys[i] for i in unprobed], req_context)
            assert len(found) == len(unprobed)
            for i, hit in zip(unprobed, found):
                if hit is None:
                    results[i] = LookupResult.RETRY
                elif hit:
                    results[i] = LookupResult.HIT
        # Touch indexed hits and insert disk hits in input order, so a mixed
        # batch keeps its LRU order.
        for key, result in zip(keys, results):
            if result is not LookupResult.HIT:
                continue
            if key in self._index:
                self._index.move_to_end(key)
            else:
                self._remember(key)
        return results

    @override
    def commit_hits(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> CommittedHits | None:
        # Nothing to pin, and the bounded index may already have dropped a key
        # the lookup just found: trust the lookup, as a missing file fails the
        # load like any other read error.
        if not keys:
            return None
        return CommittedHits(
            dict.fromkeys(keys, CacheHitSource.DISK),
            readable=not any(key in self._storing for key in keys),
        )

    @override
    def prepare_load(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        return FSLoadStoreSpec(list(keys))

    @override
    def prepare_store(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        # The bounded index can forget a hit's files; do not rewrite them.
        # Deduplicate in order so unsplit stores match the deduped GPU spec.
        keys_to_store = list(
            dict.fromkeys(
                k
                for k in keys
                if trigger is not StoreTrigger.ON_HIT
                and k not in self._index
                and k not in self._storing
            )
        )
        self._storing.update(keys_to_store)
        # Empty, not None: None counts as an allocation failure.
        return PrepareStoreOutput(
            keys_to_store=keys_to_store,
            store_spec=FSLoadStoreSpec(keys_to_store),
            evicted_keys=[],
        )

    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        success: bool = True,
    ) -> None:
        for key in keys:
            self._storing.discard(key)
            if success:
                self._remember(key)
        if success:
            self._fs_lookup.mark_present(keys)

    @override
    def on_step_end(self, context: StepEndContext) -> StepResult:
        events: list[OffloadingEvent] = []
        for transfer in context.transfers:
            if transfer.trigger is not None:
                self.complete_store(
                    transfer.keys,
                    transfer.req_context,
                    trigger=transfer.trigger,
                    success=transfer.success,
                )
                if self._enable_events and transfer.success:
                    events.append(
                        OffloadingEvent.stored(
                            transfer.keys,
                            transfer.positions,
                            transfer.req_context,
                            self.medium,
                            locality=self.locality,
                        )
                    )
            elif not transfer.success:
                # Forget keys whose files could not be read, so later requests
                # miss and store them again instead of repeating the load.
                for key in transfer.keys:
                    self._index.pop(key, None)
                self._fs_lookup.mark_miss(transfer.keys)
        return StepResult(events=events)

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> bool:
        self._fs_lookup.flush()
        return False

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        self._fs_lookup.cleanup(req_context.req_id)

    @override
    def reset_cache(
        self, flushed_keys: Collection[OffloadKey] = (), *, reset_id: int = 0
    ) -> None:
        # Pre-reset jobs never reach complete_store, so drop them here too.
        self._index.clear()
        self._storing.clear()
        self._fs_lookup.reset()

    @override
    def shutdown(self) -> None:
        self._fs_lookup.shutdown()
