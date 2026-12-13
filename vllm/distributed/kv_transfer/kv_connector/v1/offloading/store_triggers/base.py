# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping, Sequence
from typing import ClassVar, Protocol

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.events import (
    OffloadingEventsTracker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    StoreTrigger,
)


class StoreJobSink(Protocol):
    """The scheduler's store-job intake for one handler, in one step.

    The sink carries the trigger of its handler, so a handler cannot stamp a
    job with the wrong cause. The scheduler gives each job its ID and tracks
    it.
    """

    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        """Offer keys to the manager, with the trigger of this handler.

        Args:
            keys: the chunks to store.
            req_context: per-request context.
            drain: whether this offer continues a finished request's tail.

        """
        ...

    def record_allocation_failure(self) -> None:
        """Count a store attempt whose keys are not offered again."""
        ...

    def record_dropped_chunks(self, num_chunks: int) -> None:
        """Count chunks dropped because a source block was reused."""
        ...

    def add_job(
        self,
        req_id: ReqId,
        keys: Collection[OffloadKey],
        src_spec: GPULoadStoreSpec,
        dst_spec: LoadStoreSpec,
        *,
        fenced_block_ids: list[int] | None = None,
        deferred_fence_block_ids: list[int] | None = None,
    ) -> None:
        """Make a store job, and let the scheduler track it."""
        ...


class StoreTriggerHandler(ABC):
    """Makes the store jobs of one StoreTrigger.

    The handler offers chunks to the manager through the sink, and describes
    the store jobs. The scheduler gives the jobs their IDs, tracks them, and
    completes them.

    Handlers are isolated. A handler does not know of other handlers, and its
    result does not depend on which handlers run, or on their order. A handler
    keeps its own state. The scheduler holds only global state, and gives the
    same hooks to each handler.
    """

    # The trigger that this handler serves.
    trigger: ClassVar[StoreTrigger]

    def __init__(
        self,
        config: SchedulerOffloadConfig,
        events_tracker: OffloadingEventsTracker,
    ):
        self._config = config
        self._events_tracker = events_tracker

    def on_load_scheduled(
        self,
        req_status: RequestOffloadState,
        num_cached_tokens: int,
    ) -> None:
        """Called when the scheduler makes a load job for a request.

        Args:
            req_status: the request of the load.
            num_cached_tokens: the number of tokens on the GPU after the load.

        """
        return

    def on_request_removed(self, req_id: ReqId) -> None:
        """Called after the scheduler removes the state of a request.

        Args:
            req_id: the removed request.

        """
        return

    def on_request_restarted(self, req_id: ReqId) -> None:
        """Called when a request starts again from token 0, for example after
        a preemption. Its GPU blocks are gone.

        Args:
            req_id: the restarted request.

        """
        return

    def reset(self) -> None:
        """Called when the scheduler resets the cache, after it clears the jobs."""
        return

    @abstractmethod
    def first_live_chunk_idx(
        self, req_status: RequestOffloadState, config_group_idx: int
    ) -> int | None:
        """The first chunk of a group whose GPU block ids this handler may
        still read.

        The scheduler zeroes stale sliding-window block ids only from the
        lowest of these chunks on.

        Args:
            req_status: the request that holds the group.
            config_group_idx: the index of the group in the offloading config.

        Returns:
            The first live chunk, or None if this handler reads no chunks of
            the request.

        """

    @abstractmethod
    def build_store_jobs(
        self,
        scheduler_output: SchedulerOutput,
        req_states: Mapping[ReqId, RequestOffloadState],
        sink: StoreJobSink,
    ) -> None:
        """Offer the chunks of this trigger to the manager, and make the jobs.

        Args:
            scheduler_output: the output of the current scheduler step.
            req_states: the state of each tracked request.
            sink: the intake for the store jobs of this step.

        """

    def draining_req_ids(self) -> Collection[ReqId]:
        """The finished requests this handler still has chunks to offer for.

        A handler offers them from its build_store_jobs() before the requests
        it schedules. A request leaves this set when a pass offers nothing,
        either because its remaining chunks were stored or because a source
        block was overwritten.

        """
        return ()

    def _add_store_job(
        self,
        req_status: RequestOffloadState,
        offered_keys: Sequence[OffloadKey],
        offered_chunks: Sequence[tuple[int, int]],
        store_output: PrepareStoreOutput,
        sink: StoreJobSink,
        *,
        fence_all: bool = False,
    ) -> None:
        """Build the GPU spec and fencing lists for accepted keys and add the job."""
        req = req_status.req
        blocks_per_chunk = self._config.blocks_per_chunk
        ordered_keys = tuple(dict.fromkeys(store_output.keys_to_store))
        keys_to_store = set(ordered_keys)

        store_chunks: list[list[tuple[int, OffloadKey]]] = [
            [] for _ in self._config.kv_group_configs
        ]
        for key, (group_idx, chunk_idx) in zip(
            offered_keys, offered_chunks, strict=True
        ):
            if key in keys_to_store:
                store_chunks[group_idx].append((chunk_idx, key))

        group_sizes: list[int] = []
        block_indices: list[int] = []
        src_block_ids: list[int] = []
        fenced_block_ids: list[int] = []
        deferred_fence_block_ids: list[int] = []
        for group_config, group_state, chunks in zip(
            self._config.kv_group_configs,
            req_status.group_states,
            store_chunks,
        ):
            fence_now = fence_all or (
                group_config.sliding_window_size_in_chunks is not None
            )
            block_ids = group_state.block_ids
            num_group_blocks = 0
            start_gpu_block_idx: int | None = None
            for chunk_idx, offload_key in chunks:
                self._events_tracker.record_store(
                    req, group_config, chunk_idx, offload_key
                )
                gpu_block_idx = chunk_idx * blocks_per_chunk
                if start_gpu_block_idx is None:
                    start_gpu_block_idx = gpu_block_idx
                for i in range(blocks_per_chunk):
                    block_id = block_ids[gpu_block_idx + i]
                    # Keep null pages inside the chunk as placeholders so
                    # later blocks retain their logical offsets in the CPU
                    # chunk. The null GPU block is zeroed and can be copied
                    # safely; it must not be fenced as a live allocation.
                    src_block_ids.append(block_id)
                    num_group_blocks += 1
                    if block_id == 0:
                        continue
                    if fence_now:
                        fenced_block_ids.append(block_id)
                    else:
                        deferred_fence_block_ids.append(block_id)

            group_sizes.append(num_group_blocks)
            block_indices.append(start_gpu_block_idx or 0)

        sink.add_job(
            req.request_id,
            ordered_keys,
            GPULoadStoreSpec(
                src_block_ids,
                group_sizes=group_sizes,
                block_indices=block_indices,
            ),
            store_output.store_spec,
            fenced_block_ids=fenced_block_ids or None,
            deferred_fence_block_ids=deferred_fence_block_ids or None,
        )
