# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping, Sequence
from typing import ClassVar, Protocol

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    ReqId,
    TransferJobStatus,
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
        req_context: ReqContext | None,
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

    @property
    def transfers_completed(self) -> bool:
        """Whether a transfer completed since the previous pass while a drain
        was pending, so the tier may have room the previous pass did not."""
        ...

    def record_allocation_failure(self) -> None:
        """Count a store attempt whose keys are not offered again."""
        ...

    def record_dropped_chunks(self, num_chunks: int) -> None:
        """Count chunks dropped because a source block was reused."""
        ...

    def add_job(
        self,
        req_id: ReqId | None,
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
        load_chunk_ranges: Sequence[tuple[int, int]],
        load_block_ids: Sequence[Sequence[int]],
    ) -> None:
        """Called when the scheduler makes a load job for a request.

        Args:
            req_status: the request of the load.
            num_cached_tokens: the number of tokens on the GPU after the load.
            load_chunk_ranges: per group, the [start, end) range of the
                loaded chunks. An empty range if the group loads nothing.
            load_block_ids: per group, the GPU block ids of the request after
                the allocation. The request state gets them in a later step.

        """
        return

    def on_load_complete(self, job_status: TransferJobStatus) -> None:
        """Called when a load job of a tracked request completes.

        Args:
            job_status: the status of the completed load job.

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

    def reset(self, req_states: Mapping[ReqId, RequestOffloadState]) -> None:
        """Called when the scheduler resets the cache, after it clears the jobs.

        Args:
            req_states: the requests that stay active after the reset.

        """
        return

    def on_request_blocks_allocated(
        self,
        req_status: RequestOffloadState,
        block_ids: Sequence[Sequence[int]],
        start_block_idxs: Sequence[int],
    ) -> None:
        """Called when the block pool gives blocks to a request.

        Called before on_blocks_allocated() of the same step, also for a
        request that is not in the scheduler output of the step.

        Args:
            req_status: the request that gets the blocks.
            block_ids: per offloaded group, the allocated block ids, starting
                at start_block_idxs[g]. 0 is the null block.
            start_block_idxs: per offloaded group, the position in the request
                of the first id of block_ids.

        """
        return

    def on_blocks_allocated(self, block_ids: Collection[int]) -> None:
        """Receive the blocks that the pool gave out in the current step.

        Called once per step, after the step's allocations and before
        build_store_jobs(). Includes the blocks of all KV cache groups and the
        destinations of block copies.

        Args:
            block_ids: the allocated block ids, without the null block. A
                read-only snapshot: the scheduler keeps its own set.

        """
        return

    def on_blocks_zeroed(self, block_ids: Collection[int]) -> None:
        """Receive the blocks that the runner zeroes in the current step.

        Called once per step, after on_blocks_allocated() and before the
        step's chunks are recorded.

        Args:
            block_ids: the zeroed block ids, without the null block. A
                read-only snapshot: the scheduler keeps its own set.

        """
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

    def record_step_chunks(
        self,
        scheduler_output: SchedulerOutput,
        req_states: Mapping[ReqId, RequestOffloadState],
    ) -> None:
        """Record the chunks that this step completes.

        Called before the scheduler drops the block ids that a reused block
        made stale, so a handler can still read the tail of a finished
        request.

        Args:
            scheduler_output: the output of the current scheduler step.
            req_states: the state of each tracked request.

        """
        return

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
