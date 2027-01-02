# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import ClassVar, Protocol

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import ReqId
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.events import (
    OffloadingEventsTracker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.state import (
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.v1.core.kv_cache_utils import BlockHash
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

    def get_cached_block_ids(
        self, block_hash: BlockHash, group_ids: list[int]
    ) -> list[int] | None:
        """Look up materialized Core blocks for the requested hash and groups."""
        ...

    def prepare_store(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
        *,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        """Offer keys to the manager, with the trigger of this handler.

        Args:
            keys: the chunks to store.
            positions: each key's end-token position.
            req_context: per-request context.
            drain: whether this offer continues a finished request's tail.

        """
        ...

    @property
    def transfers_completed(self) -> bool:
        """Whether a transfer completed since the previous pass while a drain
        was pending, so the tier may have room the previous pass did not."""
        ...

    @property
    def may_free_room(self) -> bool:
        """Whether a transfer or manager work is pending, so the tier may gain
        room for a declined drain."""
        ...

    @property
    def write_candidate_block_ids(self) -> AbstractSet[int]:
        """GPU block IDs that this step may overwrite.

        Populated when a handler's `needs_write_candidates()` returns True (or
        pending jobs / running-freed groups require tracking); otherwise empty.
        """
        ...

    def has_in_flight_load(self, req_id: ReqId) -> bool:
        """Whether the request currently has any in-flight load transfer job."""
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
        positions: Mapping[OffloadKey, int],
        src_spec: GPULoadStoreSpec,
        dst_spec: LoadStoreSpec,
        *,
        fenced_block_ids: list[int] | None = None,
        deferred_fence_block_ids: list[int] | None = None,
    ) -> None:
        """Track the accepted keys and their positions in transfer order."""
        ...


class StoreTriggerHandler(ABC):
    """Makes the store jobs of one StoreTrigger.

    The handler offers chunks to the manager through the sink, and describes
    the store jobs. The scheduler gives the jobs their IDs, tracks them, and
    completes them.

    Handlers do not share state. Their order only decides which one stores a
    chunk that several offer in the same step. The scheduler holds only global
    state, and gives the same hooks to each handler.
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

    def on_request_admitted(
        self,
        req_status: RequestOffloadState,
        num_hit_tokens: int,
    ) -> None:
        """Called on the first step that schedules a request after a lookup.

        Any async load has completed.

        Args:
            req_status: the admitted request.
            num_hit_tokens: the number of tokens served from the GPU prefix
                cache and the load, 0 on a miss.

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

    def on_load_failed(self, req_status: RequestOffloadState) -> None:
        """Called when a load fails after Core has updated computed tokens.

        Args:
            req_status: the request whose load failed.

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

        The scheduler zeroes stale block ids of groups that free running
        blocks only from the lowest of these chunks on.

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

    def needs_write_candidates(self, scheduler_output: SchedulerOutput) -> bool:
        """Whether this step needs write-candidate block tracking (or
        stale-block zeroing on finished/draining requests) for this handler.

        Defaults to True so new triggers are safe by default; handlers that
        read write candidates or finished-request blocks only on specific steps
        can override this to skip tracking on other steps.
        """
        return True
