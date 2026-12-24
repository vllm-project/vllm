# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side manager for direct device <-> filesystem offloading."""

from collections import OrderedDict
from collections.abc import Collection, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor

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
from vllm.v1.kv_offload.fs.common import (
    FSLoadStoreSpec,
    remove_temp_file,
    temp_file_name,
)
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
        # Keys whose store is in flight, with its ID; their files may be incomplete.
        self._storing: dict[OffloadKey, str] = {}
        # The same for stores in flight during a cache reset, whose results are lost.
        self._reset_stores: list[tuple[OffloadKey, str]] = []
        self._file_mapper = file_mapper
        self._cleanup_pool = ThreadPoolExecutor(1, "vllm_offloading_fs_cleanup")
        self._fs_lookup = FsAsyncLookupManager(file_mapper, tier_type="fs")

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
        key: OffloadKey,
        req_context: ReqContext,
        *,
        record_sync: bool = True,
    ) -> LookupResult:
        if key in self._index:
            self._index.move_to_end(key)
            return LookupResult.HIT
        if key in self._storing:
            return LookupResult.HIT_PENDING
        found = self._fs_lookup.lookup(key, req_context)
        if found is None:
            return LookupResult.RETRY
        if not found:
            return LookupResult.MISS
        self._remember(key)
        return LookupResult.HIT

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
        keys_to_store = [
            k for k in keys if k not in self._index and k not in self._storing
        ]
        store_spec = FSLoadStoreSpec(keys_to_store)
        self._storing.update(dict.fromkeys(keys_to_store, store_spec.store_id))
        # Empty, not None: None counts as an allocation failure.
        return PrepareStoreOutput(
            keys_to_store=keys_to_store,
            store_spec=store_spec,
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
        stores = [(key, self._storing.pop(key)) for key in keys]
        if success:
            for key in keys:
                self._remember(key)
            self._fs_lookup.mark_present(keys)
        else:
            self._cleanup_pool.submit(self._clean_up, stores)

    def _clean_up(self, stores: Iterable[tuple[OffloadKey, str]]) -> None:
        """Remove what failed stores left."""
        for key, store_id in stores:
            file_path = self._file_mapper.get_file_name(key)
            remove_temp_file(temp_file_name(file_path, store_id))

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
    def reset_cache(self) -> None:
        # Pre-reset jobs never reach complete_store, so drop them here too.
        self._index.clear()
        self._reset_stores += self._storing.items()
        self._storing.clear()
        self._fs_lookup.reset()

    @override
    def on_reset_flushed(self) -> None:
        self._cleanup_pool.submit(self._clean_up, self._reset_stores)
        self._reset_stores = []

    @override
    def shutdown(self) -> None:
        self._fs_lookup.shutdown()
        self._cleanup_pool.shutdown()
        # EngineCore stops the ranks first. But after a rank died, others may still
        # write and leave new temp files.
        self._clean_up([*self._reset_stores, *self._storing.items()])
