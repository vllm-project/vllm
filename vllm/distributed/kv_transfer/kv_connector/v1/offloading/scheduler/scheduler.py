# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
import time
from collections import Counter
from collections.abc import (
    Callable,
    Collection,
    Generator,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from collections.abc import Set as AbstractSet
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, NamedTuple

from vllm.config import VllmConfig
from vllm.distributed.kv_events import KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVLoadRange,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    CachedBlockIds,
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    ReqId,
    TransferJob,
    TransferJobStatus,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
    _ConnectorMetricName,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.events import (
    OffloadingEventsTracker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.state import (  # noqa: E501
    CommittedLoadPlan,
    GroupOffloadConfig,
    KeyBatch,
    LoadPlanInputs,
    RequestGroupState,
    RequestOffloadState,
    SchedulerOffloadConfig,
    _ChunkKeys,
    parse_load_tier_filter,
    resolve_mamba_align_size,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers import (  # noqa: E501
    OnComputeStoreHandler,
    OnHandoffStoreHandler,
    OnHitStoreHandler,
    OnPreemptionStoreHandler,
    StoreTriggerHandler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.store_triggers.boundary import (  # noqa: E501
    collect_finished_decode_states,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    MambaManager,
    SlidingWindowManager,
    SparseSlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, get_reusable_prefix_length
from vllm.v1.kv_offload.base import (
    CompletedTransfer,
    GPULoadStoreSpec,
    LoadStoreSpec,
    LookupResult,
    OffloadingEvent,
    OffloadingManager,
    OffloadingParent,
    OffloadingSpec,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
    TierFilter,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.cpu.hints import parse_cpu_actions
from vllm.v1.kv_offload.stats import OffloadingStats
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)

# A cache reset fence held this long is reported once.
_RESET_FENCE_WARN_S = 60
# Admits no secondary tier, so a load reads only primary-tier chunks.
_PRIMARY_ONLY = TierFilter(matchers=())
_EMPTY_STEP_END_CONTEXT = StepEndContext()

_STORE_HANDLER_CLASSES: dict[StoreTrigger, type[StoreTriggerHandler]] = {
    cls.trigger: cls for cls in (OnComputeStoreHandler, OnPreemptionStoreHandler)
}


@dataclass(slots=True)
class _LookupProbe:
    """Inputs and findings for one lookup walk."""

    # Whether this walk belongs to a scheduling attempt. Off-step walks
    # suppress events, metrics and junction pinning.
    scheduling: bool = True
    # The tiers the walk may read; None reads every tier the request allows.
    load_tier_filter: TierFilter | None = None
    # Keys the walk saw readable.
    readable_keys: set[OffloadKey] = field(default_factory=set)
    # Leading readable chunks of the last full-attention scan.
    num_readable_prefix_chunks: int = 0
    # Readable tokens of the full-attention prefix. The tail search may extend
    # past it, but the shared-prefix junction may not.
    readable_full_attention_boundary: int | None = None


class _TailCandidate(NamedTuple):
    """Outcome of one probed partial-tail boundary."""

    # Every key this boundary loads was reported present.
    hit: bool
    # The boundary fits, but a chunk it also loads is not settled yet.
    pending: bool


def _ensure_results(
    manager: OffloadingManager,
    results: dict[OffloadKey, LookupResult],
    keys: Iterable[OffloadKey],
    req_context: ReqContext,
    *,
    record_sync: bool = True,
) -> None:
    """Fetch any keys the walk has not learned yet, in one manager call.

    Off-step refreshes pass `record_sync=False` so they stay out of the
    blocking-lookup metrics; omitting the argument on the normal path keeps
    simple manager doubles working.
    """
    missing = list(dict.fromkeys(key for key in keys if key not in results))
    if not missing:
        return
    if record_sync:
        fetched = manager.lookup(missing, req_context)
    else:
        fetched = manager.lookup(missing, req_context, record_sync=False)
    assert len(fetched) == len(missing), "lookup must answer every key"
    results.update(zip(missing, fetched))


def _probe_samples(num_keys: int) -> list[int]:
    """Slice positions the one-call miss test checks: the first key, powers of
    two, and the last. A prefix-shaped hit then costs at most twice its length
    plus a logarithmic number of extra keys."""
    indices = [0]
    step = 1
    while step < num_keys:
        indices.append(step)
        step *= 2
    if num_keys > 1 and indices[-1] != num_keys - 1:
        indices.append(num_keys - 1)
    return indices


class _GroupScan(NamedTuple):
    """The keys one walk step scans for a group, and the group's bounds."""

    keys: Sequence[OffloadKey]
    start_chunk_idx: int
    end_chunk_idx: int
    # The walk's max hit size after this group's chunk and load caps.
    max_hit_size_tokens: int


def _create_req_context(req: Request) -> ReqContext:
    params = req.kv_transfer_params
    return ReqContext(
        req_id=req.request_id,
        kv_transfer_params=params,
        kv_hints=req.kv_hints,
        session_id=req.session_id,
        load_tier_filter=parse_load_tier_filter(params),
        num_computed_tokens=req.num_computed_tokens,
        num_in_flight_tokens=req.num_in_flight_tokens,
        num_prompt_tokens=req.num_prompt_tokens,
        num_tokens=req.num_tokens,
    )


@dataclass(slots=True)
class _ResetFence:
    """Tracks jobs flushed by a single cache reset."""

    reset_id: int
    pending_jobs: int
    since: float
    fatal_keys: set[OffloadKey] = field(default_factory=set)


@dataclass(slots=True)
class _FlushedResetJob:
    """A pre-reset transfer job awaiting worker completion reports."""

    fence: _ResetFence
    job: TransferJobStatus


class _LoadAllocation(NamedTuple):
    """An allocation that may include another connector's load."""

    state: RequestOffloadState
    groups: tuple[list[int], ...]
    own_destinations: Sequence[int] = ()


@dataclass(slots=True)
class _ManagerResults:
    """Manager results that take_events() and get_stats() have not handed out."""

    # The latest of StepResult.pending and on_schedule_end()'s answer. True
    # until the first one, so the engine steps once to ask the manager.
    pending: bool = True
    events: list[OffloadingEvent] = field(default_factory=list)
    stats: OffloadingStats | None = None
    # Whether the cached events / stats need a new StepResult: before the first
    # one, after take_events() / take_stats() consumes them, or after a
    # schedule() runs so what is cached predates it.
    events_stale: bool = True
    stats_stale: bool = True

    def add(self, result: StepResult) -> None:
        self.pending = result.pending
        self.events.extend(result.events)
        if result.stats is not None:
            if self.stats is None:
                self.stats = result.stats
            else:
                self.stats.aggregate(result.stats)
        self.events_stale = False
        self.stats_stale = False

    def take_events(self) -> list[OffloadingEvent]:
        events, self.events = self.events, []
        self.events_stale = True
        return events

    def take_stats(self) -> OffloadingStats | None:
        stats, self.stats = self.stats, None
        self.stats_stale = True
        return stats


class _StoreJobSink:
    """The store-job intake of one handler in one scheduler step."""

    def __init__(
        self, scheduler: "OffloadingConnectorScheduler", trigger: StoreTrigger
    ):
        self._scheduler = scheduler
        self._trigger = trigger
        self.jobs: dict[int, TransferJob] = {}

    def get_cached_block_ids(
        self, block_hash: BlockHash, group_ids: list[int]
    ) -> list[int] | None:
        return self._scheduler.get_cached_block_ids(block_hash, group_ids)

    def prepare_store(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
        *,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        scheduler = self._scheduler
        manager = scheduler.manager
        scheduler._report_request_keys(scheduler._req_status[req_context.req_id])
        if drain:
            return manager.prepare_store(
                keys, positions, req_context, trigger=self._trigger, drain=True
            )
        return manager.prepare_store(
            keys, positions, req_context, trigger=self._trigger
        )

    @property
    def transfers_completed(self) -> bool:
        return self._scheduler._transfers_since_pass

    @property
    def may_free_room(self) -> bool:
        # A stalled drain cannot free its own space. Counting it here
        # would make it wait for itself forever.
        return self._scheduler._has_pending_work()

    @property
    def write_candidate_block_ids(self) -> AbstractSet[int]:
        return self._scheduler._current_batch_write_candidate_block_ids

    def record_allocation_failure(self) -> None:
        self._scheduler._connector_stats.increase_counter(
            _ConnectorMetricName.ALLOCATION_FAILURE
        )

    def record_dropped_chunks(self, num_chunks: int) -> None:
        self._scheduler._connector_stats.increase_counter(
            _ConnectorMetricName.DROPPED_CHUNKS, num_chunks
        )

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
        job_id = self._scheduler._track_store_job(
            req_id,
            positions,
            trigger=self._trigger,
            fenced_block_ids=fenced_block_ids,
            deferred_fence_block_ids=deferred_fence_block_ids,
        )
        self.jobs[job_id] = TransferJob(
            req_id=req_id, src_spec=src_spec, dst_spec=dst_spec
        )


class OffloadingConnectorScheduler(OffloadingParent):
    """Implementation of Scheduler side methods"""

    _offloading_enabled = True

    def __init__(
        self,
        spec: OffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
    ):
        self.config = SchedulerOffloadConfig.from_spec(
            spec, vllm_config, kv_cache_config
        )
        self._group_configs_by_id = {
            config.group_idx: config for config in self.config.kv_group_configs
        }
        # Block IDs are pool-local. Track every group sharing a pool with an
        # offloaded group so other-pool allocations cannot trigger its fences.
        offload_pool_kinds = {
            kv_cache_config.kv_cache_groups[group.group_idx].host_resident
            for group in self.config.kv_group_configs
        }
        self._groups_sharing_offload_pool = tuple(
            group_idx
            for group_idx, group in enumerate(kv_cache_config.kv_cache_groups)
            if group.host_resident in offload_pool_kinds
        )
        self.manager: OffloadingManager = spec.get_manager(self)
        # Under async_init the engine serves without offloading until every
        # worker has reported ready.
        self._offloading_enabled = not spec.async_init
        self._ready_ranks: set[int] = set()
        if not self._offloading_enabled:
            logger.info("KV offloading is off until every worker is ready")
        # Direction(s) in which this manager may transfer data. Lookups are
        # skipped when it cannot read, and the store handlers do not run when
        # it cannot write.
        self.access_mode: OffloadAccessMode = spec.access_mode
        self._connector_stats = OffloadingConnectorStats()
        self._manager_results = _ManagerResults()
        self.num_hash_lookahead_tokens = vllm_config.num_hash_lookahead_tokens

        # The static config facts ride on the first stats payload of this
        # process. A Prometheus child holds the values it received, so one
        # payload is enough.
        self._info_sent = False

        full_attention_groups: list[int] = []
        sliding_window_groups: list[int] = []
        for config_group_idx, group_config in enumerate(self.config.kv_group_configs):
            if group_config.sliding_window_size_in_chunks is None:
                full_attention_groups.append(config_group_idx)
            else:
                sliding_window_groups.append(config_group_idx)

        # sort sliding window groups by window size in decreasing order
        def _sliding_window_sort_key(i: int) -> int:
            val = self.config.kv_group_configs[i].sliding_window_size_in_chunks
            assert val is not None
            return val

        sliding_window_groups.sort(key=_sliding_window_sort_key, reverse=True)

        # used by _lookup
        self._full_attention_groups: tuple[int, ...] = tuple(full_attention_groups)
        self._sliding_window_groups: tuple[int, ...] = tuple(sliding_window_groups)
        self._window_group_ids: tuple[int, ...] = tuple(
            g.group_idx
            for g in self.config.kv_group_configs
            if g.sliding_window_size_in_chunks is not None
        )
        # Bound by the connector once the scheduler's KV cache manager exists.
        self._core_block_ids: Callable[[ReqId], tuple[list[int], ...]] | None = None
        self._cached_block_ids: CachedBlockIds | None = None
        self._lookup_groups = self._full_attention_groups + self._sliding_window_groups
        # Groups whose blocks can be freed and reused while a request runs.
        self._running_freed_groups: tuple[int, ...] = tuple(
            i
            for i, group_config in enumerate(self.config.kv_group_configs)
            if group_config.frees_running_blocks
        )
        self._swa_reach = {
            i: group.manager_cls.sliding_window_reach(group.manager_config)
            for i, group in enumerate(self.config.kv_group_configs)
            if group.manager_cls in (SlidingWindowManager, SparseSlidingWindowManager)
        }
        self._mamba_align_size: int | None = resolve_mamba_align_size(
            spec, kv_cache_config
        )

        self._req_status: dict[ReqId, RequestOffloadState] = {}
        # A preemption spill stores the recurrent states itself, so the eager
        # hand-off and finished-decode stores are off in that mode.
        store_handoffs = (
            self.config.supports_handoff
            and StoreTrigger.ON_PREEMPTION not in self.config.store_triggers
        )
        # Core keeps the latest common-grid decode state only when retention
        # is 0. Snapshot that block in request_finished, before it is freed.
        self._store_finished_decode = (
            vllm_config.cache_config.enable_prefix_caching
            and self.config.retention_interval == 0
            and store_handoffs
            and not self.config.offload_prompt_only
        )
        self._current_batch_load_jobs: dict[int, TransferJob] = {}
        # Requests loading synchronously in the current engine step
        self._current_batch_sync_loads: set[ReqId] = set()
        self._current_batch_sync_load_bytes = 0
        self._current_batch_jobs_to_flush: set[int] = set()
        # Blocks that may be written in the current engine step.
        # update_state_after_alloc adds this connector's load destinations.
        # Every step also takes zeroing and CoW ids from SchedulerOutput.
        # A scheduled forward, including a same-step sync load, also adds
        # every post-prefix block in its block table, including MTP reservations.
        self._current_batch_write_candidate_block_ids: set[int] = set()
        # Core finalizes the adopted prefix and request status after allocation.
        self._possible_peer_loads: list[_LoadAllocation] = []
        # if GPU prefix caching is enabled,
        # Track loaded chunks to avoid redundant loads.
        self._chunks_being_loaded: set[OffloadKey] | None = (
            set() if vllm_config.cache_config.enable_prefix_caching else None
        )

        # Job ID counter shared by loads and stores.
        self._job_counter: int = 0
        # Threshold value for stale jobs. All job ids >= _stale_job_threshold are
        # active jobs.
        self._stale_job_threshold: int = 0
        # Jobs flushed by a cache reset waiting on worker reports. Their chunks
        # stay reserved in the manager under their reset's id while workers may
        # still read or write them; on_reset_flushed() releases them once every
        # job from that reset has reported, keeping fatal jobs' chunks out.
        self._reset_fence: dict[int, _FlushedResetJob] = {}
        self._next_reset_id: int = 0
        self._job_statuses: dict[int, TransferJobStatus] = {}
        self._transfers_since_pass = False
        # Requests whose committed load plan currently holds load_sources.
        self._reqs_with_load_sources: set[ReqId] = set()
        # Requests reported finished via request_finished() awaiting final
        # manager.on_request_finished() once any drain completes.
        self._finished_unfinalized_req_ids: set[ReqId] = set()
        self._next_req_order: int = 0

        # block_id -> pending store job_ids. Used to track jobs that need
        # flushing in case a block is re-allocated by the KV cache manager.
        # Populated for finished requests (running-request blocks are
        # protected by their ref_cnt), preempted requests (whose blocks are
        # already freed), and blocks of groups that free running blocks (which
        # can be freed before a request finishes).
        self._block_id_to_pending_jobs: dict[int, set[int]] = {}

        self._events_tracker = OffloadingEventsTracker(
            spec.kv_events_config,
            {
                group.group_idx: group.kv_event_group_spec
                for group in self.config.kv_group_configs
            },
            num_hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
        )

        handler_classes: list[type[StoreTriggerHandler]] = []
        if store_handoffs:
            handler_classes.append(OnHandoffStoreHandler)
        for trigger in self.config.store_triggers:
            handler_cls = _STORE_HANDLER_CLASSES.get(trigger)
            if handler_cls is None:
                raise ValueError(f"Unsupported store trigger: {trigger!r}")
            handler_classes.append(handler_cls)
        if StoreTrigger.ON_COMPUTE in self.config.store_triggers:
            # After ON_COMPUTE, so that a chunk offered by both counts as new
            # and reaches the tiers that take only new chunks.
            handler_classes.append(OnHitStoreHandler)
        self._store_handlers: dict[StoreTrigger, StoreTriggerHandler] = {
            handler_cls.trigger: handler_cls(self.config, self._events_tracker)
            for handler_cls in handler_classes
        }
        if StoreTrigger.ON_HIT in self._store_handlers:
            order = list(self._store_handlers)
            assert order.index(StoreTrigger.ON_COMPUTE) < order.index(
                StoreTrigger.ON_HIT
            )

    # Zeroing reads the previous store pass's drains. The immutable default
    # also lets has_pending_push_work() run on instances built without __init__.
    _draining_req_ids: AbstractSet[ReqId] = frozenset()

    # Holds the manager lock for the current schedule(), or None between steps.
    # Read and written only by the scheduler thread, so it needs no
    # synchronization of its own. Declared on the class so an instance built
    # without __init__ still reads None rather than raising.
    _step_region: AbstractContextManager[Any] | None = None

    # ------------------------------------------------------------------
    # Manager exclusion
    #
    # The manager is entered from the scheduler thread and, for managers that
    # run one, from a tier-poll thread. Manager methods never take their
    # own lock, so the exclusion boundary lives here. manager.lock may be a
    # no-op for a manager that needs no exclusion; it is entered regardless.
    #
    # schedule() holds one region for the whole step: opened by the first
    # manager-touching hook and closed at the end of build_connector_meta.
    # That span is required, not tidiness -- get_num_new_matched_tokens
    # establishes lookup() HITs that update_state_after_alloc later pins with
    # prepare_load(), and prepare_store() evicts after both. Releasing between
    # them would let another thread evict a block the step already treated as
    # present.
    #
    # Hooks outside schedule() use a short region instead, so the manager is
    # free while the engine runs the model.
    #
    # The step region outlives any single call, so it cannot be a with-block;
    # the entered lock context manager is carried from open to close instead.
    # ------------------------------------------------------------------

    def _acquire_step(self) -> None:
        """Open the step-scoped region. Idempotent within a step."""
        if self._step_region is not None:
            return
        lock = self.manager.lock
        lock.__enter__()
        self._step_region = lock

    def _release_step(self) -> None:
        """Close the step-scoped region, letting other threads in."""
        region = self._step_region
        if region is None:
            return
        self._step_region = None
        region.__exit__(None, None, None)

    def _manager_locked(self) -> AbstractContextManager[Any]:
        """Hold the manager for the duration of one hook outside schedule().

        None of these hooks can legitimately run inside the step-scoped region:
        on_new_request comes from add_request, the rest from output processing
        or a client RPC. So finding the region open here means a
        previous schedule() raised between _acquire_step() and the release in
        build_connector_meta. Recover instead of deadlocking.
        """
        if self._step_region is None:
            return self.manager.lock
        return self._recover_and_lock()

    @contextmanager
    def _recover_and_lock(self) -> Generator[None]:
        logger.error(
            "Offloading manager lock was left held by a previous "
            "schedule(); releasing it before continuing."
        )
        self._release_step()
        with self.manager.lock:
            yield

    def _maybe_observe_lookup_async_delay(
        self, req_status: RequestOffloadState
    ) -> None:
        start_time = req_status.deferred_lookup_start_time
        if start_time is None:
            return
        req_status.deferred_lookup_start_time = None
        self._connector_stats.observe_histogram(
            _ConnectorMetricName.LOOKUP_ASYNC_DELAY,
            time.monotonic() - start_time,
        )

    def _generate_job_id(self) -> int:
        job_id = self._job_counter
        self._job_counter += 1
        return job_id

    def _remove_pending_job(self, job_id: int, block_ids: list[int] | None) -> None:
        for bid in block_ids or ():
            pending = self._block_id_to_pending_jobs[bid]
            pending.remove(job_id)
            if not pending:
                del self._block_id_to_pending_jobs[bid]

    def _set_load_sources(
        self,
        req_status: RequestOffloadState,
        sources: dict[OffloadKey, CacheHitSource],
    ) -> None:
        req_status.load_sources = sources
        req_id = req_status.req.request_id
        if sources:
            self._reqs_with_load_sources.add(req_id)
        else:
            self._reqs_with_load_sources.discard(req_id)

    def _remove_request(self, req_id: ReqId) -> None:
        """Remove the state of a request, and tell each store handler."""
        del self._req_status[req_id]
        self._reqs_with_load_sources.discard(req_id)
        self._finished_unfinalized_req_ids.discard(req_id)
        self._events_tracker.on_request_removed(req_id)
        for handler in self._store_handlers.values():
            handler.on_request_removed(req_id)

    def _initial_max_hit_size_tokens(
        self, req_status: RequestOffloadState, max_num_new_tokens: int | None
    ) -> int:
        num_computed_tokens = req_status.num_locally_computed_tokens
        max_hit_size_tokens: int = req_status.req.num_tokens
        if self._sliding_window_groups:
            # the last prompt token has to be recomputed to get the logprobs
            # for sliding window attention, we must reduce by 1 to make sure
            # we still have a hit after reduction. Tighter caps below are
            # already supported boundaries and are not reduced.
            max_hit_size_tokens -= 1
        if max_num_new_tokens is not None:
            max_hit_size_tokens = min(
                max_hit_size_tokens, num_computed_tokens + max_num_new_tokens
            )
        if req_status.max_load_tokens is not None:
            max_hit_size_tokens = min(
                max_hit_size_tokens,
                num_computed_tokens + req_status.max_load_tokens,
            )
        if self._sliding_window_groups and self._mamba_align_size is not None:
            # Constrain hit-window to the mamba block size.
            max_hit_size_tokens = round_down(
                max_hit_size_tokens, self._mamba_align_size
            )
        return max_hit_size_tokens

    def _group_scan_slice(
        self,
        req_status: RequestOffloadState,
        group_idx: int,
        max_hit_size_tokens: int,
    ) -> _GroupScan:
        """The group's keys this walk step scans, and the bounds it applies."""
        group_config = self.config.kv_group_configs[group_idx]
        group_state = req_status.group_states[group_idx]
        tokens_per_chunk = group_config.tokens_per_chunk
        offload_keys = group_state.offload_keys
        max_for_group = min(max_hit_size_tokens, len(offload_keys) * tokens_per_chunk)
        # Whole chunks only: a cap must not be exceeded, and a recurrent state is
        # only valid at the end of its chunk.
        if req_status.max_load_tokens is not None or group_config.requires_cow_source:
            max_for_group = round_down(max_for_group, tokens_per_chunk)
        start_chunk_idx = req_status.num_locally_computed_tokens // tokens_per_chunk
        if max_for_group - req_status.num_locally_computed_tokens < tokens_per_chunk:
            # Less than a whole chunk remains: the walk loads nothing here.
            return _GroupScan(
                offload_keys[:0], start_chunk_idx, start_chunk_idx, max_for_group
            )
        num_chunks = min(cdiv(max_for_group, tokens_per_chunk), len(offload_keys))
        return _GroupScan(
            offload_keys[start_chunk_idx:num_chunks],
            start_chunk_idx,
            num_chunks,
            max_for_group,
        )

    def _sliding_window_keys(
        self, req_status: RequestOffloadState, max_hit_size_tokens: int
    ) -> list[OffloadKey]:
        """The keys every sliding group's scan reads first under this cap."""
        keys: list[OffloadKey] = []
        for group_idx in self._sliding_window_groups:
            group_config = self.config.kv_group_configs[group_idx]
            scan = self._group_scan_slice(req_status, group_idx, max_hit_size_tokens)
            candidate_end = min(
                max_hit_size_tokens,
                scan.end_chunk_idx * group_config.tokens_per_chunk,
            )
            start_chunk_idx = group_config.load_start_chunk(
                candidate_end, req_status.req.num_tokens
            )
            keys.extend(scan.keys[max(start_chunk_idx - scan.start_chunk_idx, 0) :])
        return keys

    def _prefetch_lookup(
        self,
        req_status: RequestOffloadState,
        max_num_new_tokens: int | None,
        req_context: ReqContext,
        results: dict[OffloadKey, LookupResult],
        *,
        probe: _LookupProbe,
    ) -> None:
        """Probe the miss test and the full-hit guess.

        Stops early if the first uncomputed full-attention chunk missed: the
        complete-chunk prefix is then zero, and the cached miss makes the scan
        stop there without another manager call.
        """
        max_hit_size_tokens = self._initial_max_hit_size_tokens(
            req_status, max_num_new_tokens
        )
        if not self._lookup_groups:
            return

        def scan_groups(cap: int) -> dict[int, _GroupScan]:
            return {
                group_idx: self._group_scan_slice(req_status, group_idx, cap)
                for group_idx in self._lookup_groups
            }

        scans = scan_groups(max_hit_size_tokens)
        # The walk skips groups with no whole chunk left, and it sees the
        # first group first: nothing below it is reachable. Sliding-only models
        # reach the tail windows in the guess, so they still need this test.
        first_keys = scans[self._lookup_groups[0]].keys
        if not first_keys:
            return
        group_cap = scans[self._lookup_groups[0]].max_hit_size_tokens

        # Miss test: a miss on the first uncomputed full-attention chunk settles
        # the complete prefix. The slice is sampled geometrically, so a short
        # hit costs a few probes instead of a whole-slice guess. Sliding-only
        # models have no such sentinel: their last run can sit anywhere, so
        # their tail windows are the first guess below.
        if self._full_attention_groups:
            first_config = self.config.kv_group_configs[self._lookup_groups[0]]
            first_scan = scans[self._lookup_groups[0]]
            samples = _probe_samples(len(first_keys))
            _ensure_results(
                self.manager,
                results,
                [first_keys[i] for i in samples],
                req_context,
                record_sync=probe.scheduling,
            )
            if results[first_keys[0]] is LookupResult.MISS:
                return
            stop_idx = next(
                (i for i in samples if results[first_keys[i]] is LookupResult.MISS),
                len(first_keys),
            )
            # Guess: a full hit up to the first sampled miss.
            max_hit_size_tokens = min(
                group_cap,
                first_config.tokens_per_chunk * (first_scan.start_chunk_idx + stop_idx),
            )
            first_scan = self._group_scan_slice(
                req_status, self._lookup_groups[0], max_hit_size_tokens
            )
            capped_keys = list(first_scan.keys)
            _ensure_results(
                self.manager,
                results,
                capped_keys,
                req_context,
                record_sync=probe.scheduling,
            )
            statuses = [results[key] for key in capped_keys]
            try:
                hit_chunks = statuses.index(LookupResult.MISS)
            except ValueError:
                hit_chunks = len(statuses)
            # The walk stops at the first miss; a RETRY past it is unreachable.
            deferred = LookupResult.RETRY in statuses[:hit_chunks]
            if deferred:
                max_hit_size_tokens = group_cap
            else:
                max_hit_size_tokens = min(
                    group_cap,
                    first_config.tokens_per_chunk
                    * (first_scan.start_chunk_idx + hit_chunks),
                )
            # The walk caps a sliding scan at the full-attention hit, or at
            # the group cap when it defers. Place the sliding scans there.
            scans = scan_groups(max_hit_size_tokens)

        # The first full-attention group's capped slice is cached above; only
        # later groups and the sliding tail windows still need a guess. A gap
        # there self-fetches the shifted windows, then the whole slices.
        guess: list[OffloadKey] = [
            key
            for group_idx in self._full_attention_groups[1:]
            for key in scans[group_idx].keys
        ]
        guess.extend(self._sliding_window_keys(req_status, max_hit_size_tokens))
        _ensure_results(
            self.manager,
            results,
            guess,
            req_context,
            record_sync=probe.scheduling,
        )

    def _maximal_prefix_lookup(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        req: Request,
        group_config: GroupOffloadConfig,
        start_chunk_idx: int,
        *,
        probe: _LookupProbe,
        results: dict[OffloadKey, LookupResult],
    ) -> int | None:
        """Return the number of consecutive offloaded chunks from the start,
        or None if the backend deferred a lookup."""

        def known_prefix() -> tuple[list[LookupResult], list[OffloadKey]] | None:
            """Statuses and keys up to the first miss; None on a cache gap."""
            statuses: list[LookupResult] = []
            prefix_keys: list[OffloadKey] = []
            for key in keys:
                result = results.get(key)
                if result is None:
                    return None
                if result is LookupResult.MISS:
                    break
                statuses.append(result)
                prefix_keys.append(key)
            return statuses, prefix_keys

        known = known_prefix()
        if known is None:
            # The prefetch missed a key: fetch the unfetched remainder once.
            _ensure_results(
                self.manager,
                results,
                keys,
                req_context,
                record_sync=probe.scheduling,
            )
            known = known_prefix()
            assert known is not None
        prefix, prefix_keys = known
        # Common case: a run of readable hits. The loop below keeps the
        # pending/retry bookkeeping for everything else.
        if prefix.count(LookupResult.HIT) == len(prefix):
            if prefix:
                probe.readable_keys.update(prefix_keys)
                if probe.scheduling:
                    for offset, key in enumerate(prefix_keys):
                        self._events_tracker.record_lookup(
                            req, group_config, start_chunk_idx + offset, key
                        )
            probe.num_readable_prefix_chunks = len(prefix)
            return len(prefix)
        hit_count = 0
        # Leading readable hits; a pending key does not confirm the junction.
        num_readable_prefix = 0
        in_readable_prefix = True
        defer_lookup = False
        for offset, key in enumerate(keys):
            result = results[key]
            match result:
                case LookupResult.HIT | LookupResult.HIT_PENDING:
                    # HIT_PENDING is present, just not readable yet (a store
                    # or promotion is in flight). It counts as a hit, and the
                    # request defers until the committed set is readable.
                    if probe.scheduling:
                        self._events_tracker.record_lookup(
                            req,
                            group_config,
                            start_chunk_idx + offset,
                            key,
                        )
                    if result is LookupResult.HIT_PENDING:
                        # A later walk re-queries the key.
                        probe.readable_keys.discard(key)
                        in_readable_prefix = False
                    else:
                        probe.readable_keys.add(key)
                        if in_readable_prefix:
                            num_readable_prefix += 1
                    hit_count += 1
                case LookupResult.RETRY:
                    # Not converged. Don't break: keep scanning to let the
                    # manager kick off async lookups (until a miss is seen).
                    in_readable_prefix = False
                    defer_lookup = True
                case LookupResult.MISS:
                    probe.num_readable_prefix_chunks = num_readable_prefix
                    return hit_count if not defer_lookup else None
        probe.num_readable_prefix_chunks = num_readable_prefix
        return hit_count if not defer_lookup else None

    def _suffix_lookup(
        self,
        req_status: RequestOffloadState,
        scan: _GroupScan,
        group_config: GroupOffloadConfig,
        *,
        fetch_gap: Callable[[int], None],
        probe: _LookupProbe,
        results: dict[OffloadKey, LookupResult],
    ) -> int | None:
        """Return the end index (in `scan.keys`) of the longest hit, scanning
        from the end. A hit needs its chunks from `load_start_chunk` on.
        Returns 0 on miss, None if a lookup has not converged.

        `fetch_gap` fetches what a hit of that many tokens needs.
        """
        keys = scan.keys
        tokens_per_chunk = group_config.tokens_per_chunk
        # A sliding-window hit reads its last chunk, wherever it ends.
        can_read_nothing = (
            group_config.attention_chunk_size is not None
            or group_config.reaches_from_request_end
        )

        def longest_load(end_idx: int) -> tuple[int, int, int]:
            """Start, end and tokens of the longest hit up to `end_idx`."""
            while end_idx:
                num_tokens = min(
                    scan.max_hit_size_tokens,
                    tokens_per_chunk * (scan.start_chunk_idx + end_idx),
                )
                start_chunk_idx = group_config.load_start_chunk(
                    num_tokens, req_status.req.num_tokens
                )
                start_idx = max(start_chunk_idx - scan.start_chunk_idx, 0)
                # A hit that reads no chunk of this group needs another group
                # that loads something.
                if start_idx < end_idx or self._loads_any_chunk(req_status, num_tokens):
                    return start_idx, end_idx, num_tokens
                end_idx -= 1
            return 0, 0, 0

        # Start of a longer hit that waits for a lookup, None without one.
        retry_start_idx: int | None = None
        start_idx, end_idx, num_tokens = longest_load(len(keys))
        idx = end_idx
        while idx > start_idx:
            idx -= 1
            key = keys[idx]
            while (result := results.get(key)) is None:
                fetch_gap(num_tokens)
            match result:
                case LookupResult.HIT:
                    probe.readable_keys.add(key)
                    continue
                case LookupResult.HIT_PENDING:
                    # Present, just not readable yet; it counts as a hit.
                    probe.readable_keys.discard(key)
                    continue
                case LookupResult.RETRY:
                    # Not converged. Keep scanning to let the manager kick off
                    # async lookups.
                    if retry_start_idx is None:
                        retry_start_idx = start_idx
                case LookupResult.MISS:
                    if retry_start_idx is not None and idx >= retry_start_idx:
                        # The longer hit needs this chunk too.
                        retry_start_idx = None
                    # Skip the ends that miss their last chunk too.
                    min_idx = start_idx if can_read_nothing else 0
                    while (
                        idx > min_idx
                        and results.get(keys[idx - 1]) is LookupResult.MISS
                    ):
                        idx -= 1
            start_idx, end_idx, num_tokens = longest_load(idx)
            idx = end_idx
        return None if retry_start_idx is not None else end_idx

    def _lookup_complete_chunks(
        self,
        req_status: RequestOffloadState,
        max_num_new_tokens: int | None,
        results: dict[OffloadKey, LookupResult],
        req_context: ReqContext,
        *,
        probe: _LookupProbe,
    ) -> tuple[int | None, int | None]:
        """Find how many tokens beyond num_locally_computed_tokens can be loaded.

        Iterates full-attention groups first (prefix lookup), then sliding-window
        groups (suffix lookup). Each group may tighten max_hit_size_tokens, which
        can invalidate an earlier group's result, so the loop re-runs when that
        happens until num_hit_tokens converges.

        Returns the number of hit tokens (None to defer) and the hit boundary
        the full-attention groups reached, pending chunks included, before
        any sliding-window/Mamba group narrowed it (None if not reached).
        """
        num_computed_tokens = req_status.num_locally_computed_tokens
        max_hit_size_tokens = self._initial_max_hit_size_tokens(
            req_status, max_num_new_tokens
        )

        num_hit_tokens: int = 0
        defer_lookup = False
        lookup_groups = self._lookup_groups
        for state in req_status.group_states:
            state.lookup_hit_end_chunk_idx = 0

        full_attention_hit_boundary: int | None = None
        shifted_windows_fetched = False

        def fetch_sliding_gap(run_end_tokens: int) -> None:
            """One call per gap for all sliding groups: their windows at the
            run's end first, then their whole slices."""
            nonlocal shifted_windows_fetched
            if shifted_windows_fetched:
                keys = [
                    key
                    for group_idx in self._sliding_window_groups
                    for key in self._group_scan_slice(
                        req_status, group_idx, max_hit_size_tokens
                    ).keys
                ]
            else:
                keys = self._sliding_window_keys(req_status, run_end_tokens)
                shifted_windows_fetched = True
            _ensure_results(
                self.manager,
                results,
                keys,
                req_context,
                record_sync=probe.scheduling,
            )

        while lookup_groups:
            looked_up_sliding_window: bool = False
            full_attention_deferred = False
            looked_up_full_attention = False
            groups_iter = iter(lookup_groups)
            lookup_groups = ()
            for config_group_idx in groups_iter:
                group_config: GroupOffloadConfig = self.config.kv_group_configs[
                    config_group_idx
                ]
                group_state: RequestGroupState = req_status.group_states[
                    config_group_idx
                ]
                tokens_per_chunk = group_config.tokens_per_chunk

                num_keyed_tokens = (
                    len(req_status.req.block_hashes) * self.config.tokens_per_hash
                )
                assert (
                    len(group_state.offload_keys)
                    >= num_keyed_tokens // tokens_per_chunk
                )

                scan = self._group_scan_slice(
                    req_status, config_group_idx, max_hit_size_tokens
                )
                if not scan.keys:
                    # We can only load less than a chunk, so skip.
                    return 0, full_attention_hit_boundary
                max_hit_size_tokens = scan.max_hit_size_tokens

                sliding_window_size_in_chunks = (
                    group_config.sliding_window_size_in_chunks
                )
                # Zero cannot pin a junction, so a later confirmed hit may replace it.
                if (
                    sliding_window_size_in_chunks is not None
                    and not full_attention_hit_boundary
                    and not full_attention_deferred
                    and (looked_up_full_attention or not self._full_attention_groups)
                ):
                    # Groups before the first sparse group are full attention.
                    full_attention_hit_boundary = (
                        max_hit_size_tokens if self._full_attention_groups else 0
                    )

                # end index (in the sliced offload_keys) up to which we
                # have backend-confirmed hits
                num_hit_chunks: int | None
                if sliding_window_size_in_chunks is None:
                    looked_up_full_attention = True
                    num_hit_chunks = self._maximal_prefix_lookup(
                        scan.keys,
                        req_context,
                        req_status.req,
                        group_config,
                        scan.start_chunk_idx,
                        probe=probe,
                        results=results,
                    )
                    full_attention_deferred |= num_hit_chunks is None
                    group_state.lookup_hit_end_chunk_idx = scan.start_chunk_idx + (
                        num_hit_chunks or 0
                    )
                    # Set by the first pass only: a re-scan after a deferral is
                    # capped by the sparse groups' hit and would pull it down.
                    # A pending chunk must not extend the shared-prefix junction.
                    if not full_attention_hit_boundary:
                        readable_end_chunk = (
                            scan.start_chunk_idx + probe.num_readable_prefix_chunks
                        )
                        readable_tokens = min(
                            tokens_per_chunk * readable_end_chunk,
                            max_hit_size_tokens,
                        )
                        previous = probe.readable_full_attention_boundary
                        if previous is not None:
                            readable_tokens = min(previous, readable_tokens)
                        probe.readable_full_attention_boundary = readable_tokens
                else:
                    num_hit_chunks = self._suffix_lookup(
                        req_status,
                        scan,
                        group_config,
                        fetch_gap=fetch_sliding_gap,
                        probe=probe,
                        results=results,
                    )
                if num_hit_chunks == 0:
                    return 0, full_attention_hit_boundary

                if num_hit_chunks is None:
                    defer_lookup = True
                else:
                    max_hit_size_tokens = min(
                        max_hit_size_tokens,
                        tokens_per_chunk * (scan.start_chunk_idx + num_hit_chunks),
                    )

                new_num_hit_tokens = max_hit_size_tokens - num_computed_tokens
                if new_num_hit_tokens < tokens_per_chunk:
                    # We can only load less than a chunk, so skip.
                    return 0, full_attention_hit_boundary

                if new_num_hit_tokens < num_hit_tokens:
                    if defer_lookup:
                        # make another iteration on all groups to check
                        # if we still need to defer lookup
                        defer_lookup = False
                        lookup_groups = self._lookup_groups
                    elif looked_up_sliding_window and not lookup_groups:
                        # we need another iteration to confirm previously looked up
                        # sliding window works with the new_num_hit_tokens
                        lookup_groups = self._sliding_window_groups

                looked_up_sliding_window |= sliding_window_size_in_chunks is not None
                num_hit_tokens = new_num_hit_tokens

        if defer_lookup:
            logger.debug(
                "Offloading manager delayed request %s as backend requested",
                req_status.req.request_id,
            )
            return None, full_attention_hit_boundary

        # Possibly delay the request if any hit chunk is already being loaded.
        if self._chunks_being_loaded:
            num_cached_tokens = num_computed_tokens + num_hit_tokens
            for group_config, group_state, start_chunk_idx in self._load_ranges(
                req_status.group_states,
                req_status.req.num_tokens,
                num_cached_tokens,
                req_status.num_locally_computed_tokens,
            ):
                num_chunks = cdiv(num_cached_tokens, group_config.tokens_per_chunk)
                offload_keys = group_state.offload_keys[start_chunk_idx:num_chunks]
                if any(key in self._chunks_being_loaded for key in offload_keys):
                    # Hit chunks are being loaded, so delay the request.
                    logger.debug(
                        "Delaying request %s since some of its"
                        " chunks are already being loaded",
                        req_status.req.request_id,
                    )
                    return None, full_attention_hit_boundary

        logger.debug(
            "Request %s hit %s offloaded tokens after %s GPU hit tokens",
            req_status.req.request_id,
            num_hit_tokens,
            num_computed_tokens,
        )

        return num_hit_tokens, full_attention_hit_boundary

    def _lookup(
        self,
        req_status: RequestOffloadState,
        max_num_new_tokens: int | None = None,
        *,
        probe: _LookupProbe,
    ) -> int | None:
        """Plan and walk one admission in at most seven manager calls."""
        req_context = req_status.make_req_context(probe.load_tier_filter)
        results: dict[OffloadKey, LookupResult] = {}
        self._prefetch_lookup(
            req_status, max_num_new_tokens, req_context, results, probe=probe
        )
        complete_hit, full_attention_hit_boundary = self._lookup_complete_chunks(
            req_status,
            max_num_new_tokens,
            results,
            req_context,
            probe=probe,
        )
        num_hit_tokens = self._lookup_partial_tail_hit(
            req_status,
            complete_hit,
            full_attention_hit_boundary,
            max_num_new_tokens,
            probe=probe,
            results=results,
            req_context=req_context,
        )
        if probe.scheduling:
            # The tail search may look past the readable prefix; the junction
            # may not, since a pending chunk would pin state the recompute
            # lacks.
            junction_boundary = probe.readable_full_attention_boundary
            if junction_boundary is None:
                junction_boundary = full_attention_hit_boundary
            req_status.junction_boundary = junction_boundary
            if num_hit_tokens is not None and junction_boundary is not None:
                self._maybe_register_shared_prefix_junction(
                    req_status, junction_boundary, num_hit_tokens
                )
        return num_hit_tokens

    def _lookup_partial_tail_hit(
        self,
        req_status: RequestOffloadState,
        complete_hit: int | None,
        full_attention_hit_boundary: int | None,
        max_num_new_tokens: int | None,
        *,
        probe: _LookupProbe,
        results: dict[OffloadKey, LookupResult],
        req_context: ReqContext,
    ) -> int | None:
        """Extend a complete-chunk hit with a partial tail, if supported."""
        req_status.partial_tail_boundary = None
        if complete_hit is None or not self.config.supports_partial_tail:
            return complete_hit

        local_tokens = req_status.num_locally_computed_tokens
        complete_boundary = local_tokens + complete_hit
        tokens_per_hash = self.config.tokens_per_hash
        block_size = self.config.partial_tail_block_size
        # A recurrent group holds state only at a producer's tail, so the
        # full-attention prefix, not the complete hit, bounds the search.
        anchor_boundary = max(complete_boundary, full_attention_hit_boundary or 0)
        anchor_pending = anchor_boundary > complete_boundary and any(
            key in (self._chunks_being_loaded or ())
            for group_config, group_state in zip(
                self.config.kv_group_configs, req_status.group_states
            )
            if not group_config.requires_cow_source
            for key in group_state.offload_keys[
                complete_boundary // block_size : anchor_boundary // block_size
            ]
        )
        if anchor_pending:
            anchor_boundary = complete_boundary
        block_end = anchor_boundary + block_size
        max_boundary = min(
            get_reusable_prefix_length(
                req_status.req.num_prompt_tokens,
                num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
                alignment_tokens=tokens_per_hash,
            ),
            len(req_status.req.block_hashes) * tokens_per_hash,
            block_end - 1,
        )
        if max_num_new_tokens is not None:
            max_boundary = min(max_boundary, local_tokens + max_num_new_tokens)
        if req_status.max_load_tokens is not None:
            max_boundary = min(
                max_boundary,
                local_tokens + req_status.max_load_tokens,
            )
        max_boundary = round_down(max_boundary, tokens_per_hash)
        if max_boundary <= complete_boundary:
            return complete_hit

        # A boundary past the block of anchor_boundary also loads that
        # block's complete chunk. Probe it with the highest candidate first;
        # the rest is only probed when that boundary misses. Partial tails use
        # one block per chunk, so a block index is a chunk index.
        bridge_chunk_idx = anchor_boundary // block_size
        bridge_boundary = (bridge_chunk_idx + 1) * block_size
        # Bridge keys that the complete-chunk lookup did not confirm.
        bridge_keys: list[OffloadKey] = []
        unconfirmed_bridge_keys: list[tuple[GroupOffloadConfig, OffloadKey]] = []
        pending = anchor_pending
        if max_boundary >= bridge_boundary:
            for group_config, group_state in zip(
                self.config.kv_group_configs, req_status.group_states
            ):
                if group_config.requires_cow_source:
                    continue
                key = group_state.offload_keys[bridge_chunk_idx]
                pending |= key in (self._chunks_being_loaded or ())
                if group_state.lookup_hit_end_chunk_idx <= bridge_chunk_idx:
                    unconfirmed_bridge_keys.append((group_config, key))
            bridge_keys = [key for _, key in unconfirmed_bridge_keys]
        # Tails above the anchor extend it and share its block, so all of them
        # fit one probe.
        boundaries = range(max_boundary, complete_boundary, -tokens_per_hash)
        extending_boundaries = [
            boundary for boundary in boundaries if boundary > anchor_boundary
        ]
        # A tail of this request may lie below a sibling's longer full-attention
        # prefix. A block-aligned boundary there is a complete chunk, which the
        # complete-chunk lookup already missed.
        sibling_boundaries = [
            boundary
            for boundary in boundaries
            if boundary <= anchor_boundary and boundary % block_size != 0
        ]

        def boundary_keys_for(
            boundary: int,
        ) -> list[tuple[GroupOffloadConfig, OffloadKey]]:
            """The keys one boundary loads, built only when it is probed."""
            return [
                (
                    group_config,
                    req_status.boundary_key(group_config.group_idx, boundary),
                )
                for group_config in self.config.kv_group_configs
            ]

        def apply_boundary(
            boundary: int,
            keys_for_boundary: Sequence[tuple[GroupOffloadConfig, OffloadKey]],
        ) -> _TailCandidate:
            """Record one probed boundary, accepting it when every key fits."""
            outcome = self._apply_partial_tail_candidate(
                req_status,
                boundary,
                keys_for_boundary,
                [results[key] for _, key in keys_for_boundary],
                bridge_pending=boundary >= bridge_boundary and bridge_pending,
                probe=probe,
            )
            if outcome.hit:
                req_status.partial_tail_boundary = boundary
            return outcome

        # Probe the bridge and the extending boundaries first: a tail hit
        # usually sits at the last boundary.
        extending = [
            (boundary, boundary_keys_for(boundary)) for boundary in extending_boundaries
        ]
        _ensure_results(
            self.manager,
            results,
            [
                *bridge_keys,
                *(
                    key
                    for _, keys_for_boundary in extending
                    for _, key in keys_for_boundary
                ),
            ],
            req_context,
            record_sync=probe.scheduling,
        )

        for group_config, key in unconfirmed_bridge_keys:
            result = results[key]
            if result is LookupResult.MISS:
                max_boundary = bridge_boundary - tokens_per_hash
                break
            if result in (LookupResult.HIT, LookupResult.HIT_PENDING) and (
                probe.scheduling
            ):
                self._events_tracker.record_lookup(
                    req_status.req, group_config, bridge_chunk_idx, key
                )
            if result is LookupResult.HIT:
                probe.readable_keys.add(key)
            else:
                probe.readable_keys.discard(key)
            pending |= result is LookupResult.RETRY
        bridge_pending = pending

        # Try the highest boundary before walking back over the rest; the
        # bridge may have tightened the bound below some of them.
        for boundary, keys_for_boundary in extending:
            if boundary > max_boundary:
                continue
            outcome = apply_boundary(boundary, keys_for_boundary)
            if outcome.hit:
                return boundary - local_tokens
            pending |= outcome.pending

        # A tail below the anchor is only needed on a miss: build and probe the
        # rest in one call, skipping those the bridge tightened the bound below.
        remaining = [
            (boundary, boundary_keys_for(boundary))
            for boundary in sibling_boundaries
            if boundary <= max_boundary
        ]
        if remaining:
            _ensure_results(
                self.manager,
                results,
                [
                    key
                    for _, keys_for_boundary in remaining
                    for _, key in keys_for_boundary
                ],
                req_context,
                record_sync=probe.scheduling,
            )
        for boundary, keys_for_boundary in remaining:
            # A complete chunk this boundary also loads must be pending too.
            outcome = apply_boundary(boundary, keys_for_boundary)
            if outcome.hit:
                return boundary - local_tokens
            pending |= outcome.pending

        if pending and complete_hit == 0:
            return None
        return complete_hit

    def _apply_partial_tail_candidate(
        self,
        req_status: RequestOffloadState,
        boundary: int,
        keys_for_boundary: Sequence[tuple[GroupOffloadConfig, OffloadKey]],
        results: Sequence[LookupResult],
        *,
        bridge_pending: bool,
        probe: _LookupProbe,
    ) -> _TailCandidate:
        """Record one probed partial-tail candidate.

        `bridge_pending` is True if a complete chunk the hit also loads is
        still pending. `hit` is False if any required key missed; `pending` is
        True only when the candidate fits but something still holds it back.
        """
        pending = bridge_pending
        req = req_status.req
        for (group_config, key), result in zip(keys_for_boundary, results):
            if result is LookupResult.MISS:
                return _TailCandidate(hit=False, pending=False)
            # The offload manager can report HIT as soon as the source chunk
            # is ready, while its earlier GPU load is still in flight. Do not
            # schedule the same transfer twice.
            pending |= key in (self._chunks_being_loaded or ())
            if result in (LookupResult.HIT, LookupResult.HIT_PENDING) and (
                probe.scheduling
            ):
                self._events_tracker.record_partial_lookup(
                    req, group_config, boundary, key
                )
            if result is LookupResult.HIT:
                probe.readable_keys.add(key)
            else:
                probe.readable_keys.discard(key)
            pending |= result is LookupResult.RETRY
        return _TailCandidate(hit=not pending, pending=pending)

    def _maybe_register_shared_prefix_junction(
        self, req_status: RequestOffloadState, boundary: int, num_hit_tokens: int
    ) -> None:
        """Pin a shared-prefix junction where a sparse group cut the hit, as
        `get_computed_blocks` does for a local hit, so the recompute retains
        the sliding-window/Mamba state at the full-attention hit boundary."""
        if self.config.retention_interval is None:
            return
        if boundary <= req_status.num_locally_computed_tokens + num_hit_tokens:
            return
        request = req_status.req
        # Never lower a junction the local prefix cache already set.
        if boundary > request.shared_prefix_boundary:
            request.shared_prefix_boundary = boundary

    def _pin_junction_for_recompute(self, req_status: RequestOffloadState) -> None:
        """A refused commit recomputes the hit, so pin the junction the load
        would have covered."""
        if req_status.junction_boundary is not None:
            self._maybe_register_shared_prefix_junction(
                req_status, req_status.junction_boundary, 0
            )

    def on_new_request(self, request: Request) -> None:
        """Called when a new request is added to the scheduler."""
        self._next_req_order += 1
        req_status = RequestOffloadState(
            config=self.config,
            req=request,
            offloading_context=RequestOffloadingContext(),
            order=self._next_req_order,
        )
        self._req_status[request.request_id] = req_status
        req_context: ReqContext | None = None
        registered = False
        try:
            with self._manager_locked():
                req_context = req_status.make_req_context()
                req_status.offloading_context = self.manager.on_new_request(req_context)
                registered = True
                self._hand_over_prefetch_hints(request, req_context)
        except BaseException:
            try:
                if registered:
                    assert req_context is not None
                    with self._manager_locked():
                        self.manager.on_request_finished(req_context)
            finally:
                self._req_status.pop(request.request_id, None)
            raise
        self._events_tracker.on_new_request(request, self.config.kv_group_configs)

    def _hand_over_prefetch_hints(
        self, request: Request, req_context: ReqContext
    ) -> None:
        """Hand the request's first `cpu.prefetch` actions to the manager.

        A hint only warms the cache for a load still to come. Parsing and
        planning failures are bugs and surface; a manager refusal is advisory
        and logged at debug. The parser bounds the number of prefetches and
        hashes before decoding them.
        """
        if (
            request.kv_hints is None
            or not self._offloading_enabled
            or not self.access_mode.can_read
        ):
            return
        prefetches = parse_cpu_actions(request.kv_hints, request.session_id).prefetches
        for hashes in prefetches:
            batch = self._plan_prefetch(hashes)
            try:
                self.manager.prefetch(batch.keys, batch.positions, req_context)
            except AssertionError:
                raise
            except Exception:
                logger.debug(
                    "Dropping a prefetch hint of request %s",
                    request.request_id,
                    exc_info=True,
                )

    def refresh_request(self, req_id: str) -> None:
        """Refresh one deferred lookup at the manager's safe point.

        The request's last poll deferred, so re-running the walk now lets
        commit_hits() queue the promotions; the manager flushes them
        afterwards.
        """
        if not self._offloading_enabled or not self.access_mode.can_read:
            return
        req_status = self._req_status.get(req_id)
        if req_status is None or req_status.finished_signaled:
            return
        if req_status.finished_context is not None:
            return
        if req_status.req.is_finished():
            return
        if req_status.deferred_lookup_start_time is None:
            return
        if req_status.transfer_jobs or req_status.load_failed:
            return
        num_hit_tokens = self._plan_load(
            req_status,
            req_status.last_max_num_new_tokens,
            _LookupProbe(scheduling=False),
            req_status.last_commit_readable_hits,
        )
        if num_hit_tokens == 0:
            self._release_plan(req_status)

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
        max_num_new_tokens: int | None = None,
        commit_readable_hits: bool = True,
    ) -> tuple[int | None, bool]:
        """Get number of new tokens that can be loaded beyond the
        num_computed_tokens.

        Args:
            request (Request): the request object.
            num_computed_tokens (int): the number of locally
                computed tokens for this request
            max_num_new_tokens (int | None): cap on the number of tokens that
                may be loaded beyond `num_computed_tokens`, if any.
            commit_readable_hits (bool): if False, a hit that is readable
                now is returned without committing it.

        Returns:
            A tuple with the following elements:
                - The number of tokens that can be loaded beyond what is
                  already computed.
                  If None, it means that the connector needs more time to
                  determine the number of matched tokens, and the scheduler
                  should query for this request again later.
                - `True` if tokens will be loaded asynchronously
                  (between scheduler steps).

        """
        # First manager-touching hook of a step: opens the step-scoped region,
        # closed at the end of build_connector_meta.
        self._acquire_step()

        req_status = self._req_status[request.request_id]
        for group_state in req_status.group_states:
            group_state.block_ids.clear()
        for handler in self._store_handlers.values():
            handler.on_request_restarted(request.request_id)
        req_status.admission_pending = True
        req_status.num_offload_hit_tokens = 0

        if req_status.transfer_jobs:
            logger.debug(
                "Delaying request %s since it still has in-flight transfers",
                request.request_id,
            )
            return None, False

        req_status.num_locally_computed_tokens = num_computed_tokens
        req_status.last_max_num_new_tokens = max_num_new_tokens
        req_status.last_commit_readable_hits = commit_readable_hits

        num_hit_tokens: int | None
        if (
            request.skip_reading_external_kv
            or req_status.load_failed
            or not self._offloading_enabled
            or not self.access_mode.can_read
        ):
            # A manager that cannot read is never asked for hits, so it serves
            # no external hits; nor does an engine still waiting for its workers
            # (async_init).
            num_hit_tokens = 0
        else:
            lookup_start = time.monotonic()
            num_hit_tokens = self._plan_load(
                req_status, max_num_new_tokens, _LookupProbe(), commit_readable_hits
            )
            self._connector_stats.observe_histogram(
                _ConnectorMetricName.LOOKUP_SYNC_DELAY,
                time.monotonic() - lookup_start,
            )
            if num_hit_tokens is None:
                if req_status.deferred_lookup_start_time is None:
                    req_status.deferred_lookup_start_time = lookup_start
            else:
                self._maybe_observe_lookup_async_delay(req_status)
        if num_hit_tokens == 0:
            self._release_plan(req_status)
        # The tokens this connector's own lookup committed are readable from
        # its tiers, so the store path may start after them.
        req_status.num_offload_hit_tokens = num_hit_tokens or 0

        sync_load = self._reserve_sync_load(
            req_status, num_computed_tokens, num_hit_tokens
        )
        return num_hit_tokens, bool(num_hit_tokens) and not sync_load

    def _report_request_keys(self, req_status: RequestOffloadState) -> None:
        """Report the keys the request gained to the manager. Call this before
        the manager can start a job for them, and before the request finishes."""
        batches = req_status.take_unreported_keys()
        if not batches:
            return
        req_context = req_status.make_req_context()
        for batch in batches:
            self.manager.on_request_keys(*batch, req_context)

    def _release_plan(self, req_status: RequestOffloadState) -> None:
        """Release any prior committed load plan for this request."""
        if req_status.load_sources:
            self.manager.commit_hits((), (), req_status.make_req_context())
            self._set_load_sources(req_status, {})
        req_status.committed_plan = None
        req_status.partial_tail_boundary = None

    def _plan_load(
        self,
        req_status: RequestOffloadState,
        max_num_new_tokens: int | None,
        probe: _LookupProbe,
        commit_readable_hits: bool,
    ) -> int | None:
        """Commit a waiting plan again while its keys are pending; otherwise
        walk and commit a new one, as the tiers may have changed meanwhile.

        Returns the hit count once the committed set is readable, None while
        pending, and 0 if nothing can be committed. Unless
        `commit_readable_hits`, a readable hit is returned uncommitted:
        `prepare_load` pins it once its GPU blocks are allocated, so a request
        that waits for them pins nothing. An unreadable one is committed, so
        its promotion starts while the request waits.
        """
        plan = req_status.committed_plan
        inputs: LoadPlanInputs | None = None
        if plan is not None:
            inputs = req_status.load_plan_inputs(max_num_new_tokens)
            if plan.inputs != inputs:
                # The local prefix grew, a cap moved, or the request changed.
                self._release_plan(req_status)
            elif self._recommit_pending_plan(req_status, plan):
                return None
        num_hit_tokens = self._lookup(req_status, max_num_new_tokens, probe=probe)
        if not num_hit_tokens:
            return num_hit_tokens
        batch = self._keys_to_commit(
            req_status, req_status.num_locally_computed_tokens + num_hit_tokens
        )
        if (
            not commit_readable_hits
            and batch.keys
            and probe.readable_keys.issuperset(batch.keys)
        ):
            # A plan that became readable is not committed again, so its
            # pins go at the end of the step.
            req_status.committed_plan = None
            return num_hit_tokens
        if inputs is None:
            inputs = req_status.load_plan_inputs(max_num_new_tokens)
        return self._commit_load(
            req_status, num_hit_tokens, batch, max_num_new_tokens, probe, inputs
        )

    def _recommit_pending_plan(
        self, req_status: RequestOffloadState, plan: CommittedLoadPlan
    ) -> bool:
        """Commit a waiting plan's keys again, without re-walking them, and
        return whether the request should keep waiting on them."""
        if self._chunks_being_loaded and not self._chunks_being_loaded.isdisjoint(
            plan.keys
        ):
            # Another request is loading some of these chunks; wait for it.
            return True
        committed = self.manager.commit_hits(
            plan.keys, plan.positions, req_status.make_req_context()
        )
        self._set_load_sources(req_status, dict(committed.sources) if committed else {})
        if committed is None or committed.readable:
            req_status.committed_plan = None
            return False
        return True

    def _commit_load(
        self,
        req_status: RequestOffloadState,
        num_hit_tokens: int,
        batch: KeyBatch,
        max_num_new_tokens: int | None,
        probe: _LookupProbe,
        inputs: LoadPlanInputs,
    ) -> int | None:
        """Commit `batch`, the keys the load will read.

        Returns the hit count once the committed set is readable, None while
        pending, and 0 if the set cannot be committed. A refused set falls
        back to the largest load below it that commits.
        """
        keys, positions = batch
        if not keys:
            # Nothing to read from offloaded memory; prefill instead.
            return 0

        self._report_request_keys(req_status)
        # Commit to the keys this load reads; None means they cannot all be served.
        committed = self.manager.commit_hits(
            keys, positions, req_status.make_req_context(probe.load_tier_filter)
        )
        if committed is None and probe.load_tier_filter is not _PRIMARY_ONLY:
            logger.debug(
                "Offloading manager refused to commit %d keys for %s; "
                "planning the largest load that commits",
                len(keys),
                req_status.req.request_id,
            )
            return self._plan_largest_load(
                req_status, num_hit_tokens, max_num_new_tokens, probe, inputs
            )
        if committed is None:
            logger.debug(
                "Offloading manager refused to commit %d keys for %s; "
                "recomputing instead of waiting",
                len(keys),
                req_status.req.request_id,
            )
            req_status.partial_tail_boundary = None
            self._set_load_sources(req_status, {})
            if probe.scheduling:
                self._pin_junction_for_recompute(req_status)
            return 0

        self._set_load_sources(req_status, dict(committed.sources))
        # The walk just looked up every committed key; one it saw pending is
        # still pending, so wait and commit the plan again next step.
        unreadable = [key for key in keys if key not in probe.readable_keys]
        if unreadable or not committed.readable:
            req_status.committed_plan = CommittedLoadPlan(
                tuple(keys), tuple(positions), inputs
            )
            logger.debug(
                "Offloading manager committed %d keys for %s with %d unreadable; "
                "deferring until the committed set is readable",
                len(keys),
                req_status.req.request_id,
                len(unreadable),
            )
            return None
        return num_hit_tokens

    def _plan_largest_load(
        self,
        req_status: RequestOffloadState,
        refused_hit_tokens: int,
        max_num_new_tokens: int | None,
        probe: _LookupProbe,
        inputs: LoadPlanInputs,
    ) -> int | None:
        """Plan the largest load below a refused hit that the manager commits.

        The floor is the hit primary-tier chunks give, whose commit needs no
        promotion. Boundaries every group can load, between the floor and the
        refused hit, are bisected with `commit_hits` as the oracle. Exact while
        smaller boundaries keep committing; a sparse group's holes can stop it
        short.
        """
        primary_only = _LookupProbe(
            scheduling=probe.scheduling, load_tier_filter=_PRIMARY_ONLY
        )
        commit_readable_hits = req_status.last_commit_readable_hits
        floor = self._plan_load(
            req_status, max_num_new_tokens, primary_only, commit_readable_hits
        )
        if floor is None:
            return None
        probe.readable_keys |= primary_only.readable_keys
        local_tokens = req_status.num_locally_computed_tokens
        unit = math.lcm(
            self._mamba_align_size or 1,
            *(group.tokens_per_chunk for group in self.config.kv_group_configs),
        )
        # Boundary indices: `lo` commits; `hi` is refused or past the hit.
        lo = floor_idx = (local_tokens + floor) // unit
        hi = cdiv(local_tokens + refused_hit_tokens, unit)
        if hi - lo <= 1:
            return floor

        floor_tail = req_status.partial_tail_boundary
        req_status.partial_tail_boundary = None
        req_context = req_status.make_req_context()
        committed = None
        while hi - lo > 1:
            mid = (lo + hi) // 2
            keys, positions = self._keys_to_commit(req_status, mid * unit)
            committed = self.manager.commit_hits(keys, positions, req_context)
            if committed is None:
                hi = mid
            else:
                lo = mid

        if lo > floor_idx:
            num_cached_tokens = lo * unit
        else:
            req_status.partial_tail_boundary = floor_tail
            num_cached_tokens = local_tokens + floor
        if (
            committed is None
            and num_cached_tokens > local_tokens
            and (commit_readable_hits or lo > floor_idx)
        ):
            # The refused probe released the plan; commit the winner again.
            keys, positions = self._keys_to_commit(req_status, num_cached_tokens)
            committed = self.manager.commit_hits(keys, positions, req_context)
            if committed is None:
                req_status.partial_tail_boundary = None
                self._set_load_sources(req_status, {})
                return 0
        self._set_load_sources(req_status, dict(committed.sources) if committed else {})
        if lo == floor_idx:
            return floor
        # The winner holds a commit: its own probe or the re-commit above.
        assert committed is not None
        num_hit_tokens = num_cached_tokens - local_tokens
        readable = self._confirm_readable(req_status, num_cached_tokens, probe)
        if not (readable and committed.readable):
            req_status.committed_plan = CommittedLoadPlan(
                tuple(keys), tuple(positions), inputs
            )
            return None
        return num_hit_tokens

    def _confirm_readable(
        self,
        req_status: RequestOffloadState,
        num_cached_tokens: int,
        probe: _LookupProbe,
    ) -> bool:
        """Return whether every key a load to the chunk-aligned
        `num_cached_tokens` reads is readable, looking up the keys the walks
        have not seen readable."""
        req_context = req_status.make_req_context(probe.load_tier_filter)
        missing: list[tuple[GroupOffloadConfig, int, OffloadKey]] = []
        for group_config, group_state, start_chunk_idx in self._load_ranges(
            req_status.group_states,
            req_status.req.num_tokens,
            num_cached_tokens,
            req_status.num_locally_computed_tokens,
        ):
            end_chunk_idx = num_cached_tokens // group_config.tokens_per_chunk
            for chunk_idx in range(start_chunk_idx, end_chunk_idx):
                key = group_state.offload_keys[chunk_idx]
                if key not in probe.readable_keys:
                    missing.append((group_config, chunk_idx, key))
        results: dict[OffloadKey, LookupResult] = {}
        _ensure_results(
            self.manager,
            results,
            [key for _, _, key in missing],
            req_context,
            record_sync=probe.scheduling,
        )
        readable = True
        for group_config, chunk_idx, key in missing:
            result = results[key]
            if probe.scheduling and result in (
                LookupResult.HIT,
                LookupResult.HIT_PENDING,
            ):
                self._events_tracker.record_lookup(
                    req_status.req, group_config, chunk_idx, key
                )
            if result is LookupResult.HIT:
                probe.readable_keys.add(key)
            else:
                readable = False
        return readable

    def _load_ranges(
        self,
        group_states: Sequence[RequestGroupState],
        num_tokens: int,
        num_cached_tokens: int,
        num_locally_computed_tokens: int,
        *,
        group_configs: Sequence[GroupOffloadConfig] | None = None,
    ) -> Iterator[tuple[GroupOffloadConfig, RequestGroupState, int]]:
        """Yield each group with the first chunk a load to `num_cached_tokens`
        reads.

        Args:
            group_states: One state per KV cache group, in config order.
            num_tokens: Tokens the request holds; a DFlash group's anchor is
                taken from it.
            num_cached_tokens: The load's boundary.
            num_locally_computed_tokens: Tokens the request holds on device.
            group_configs: Configs paired with `group_states`; defaults to all
                KV cache groups.

        """
        if group_configs is None:
            group_configs = self.config.kv_group_configs
        local_tokens = num_locally_computed_tokens
        for group_config, group_state in zip(group_configs, group_states):
            # Device blocks are not allocated yet: sparse groups load only
            # their window.
            yield (
                group_config,
                group_state,
                max(
                    local_tokens // group_config.tokens_per_chunk,
                    group_config.load_start_chunk(num_cached_tokens, num_tokens),
                ),
            )

    def _loads_any_chunk(
        self, req_status: RequestOffloadState, num_cached_tokens: int
    ) -> bool:
        """Whether a hit that ends past the locally computed tokens loads a chunk
        of any group."""
        return bool(self._full_attention_groups) or any(
            start_chunk_idx < cdiv(num_cached_tokens, group_config.tokens_per_chunk)
            for group_config, _, start_chunk_idx in self._load_ranges(
                req_status.group_states,
                req_status.req.num_tokens,
                num_cached_tokens,
                req_status.num_locally_computed_tokens,
            )
        )

    def _keys_to_commit(
        self, req_status: RequestOffloadState, num_cached_tokens: int
    ) -> KeyBatch:
        """Return the keys and end tokens a load to num_cached_tokens reads."""
        keys: list[OffloadKey] = []
        positions: list[int] = []
        for group_config, group_state, start_chunk_idx in self._load_ranges(
            req_status.group_states,
            req_status.req.num_tokens,
            num_cached_tokens,
            req_status.num_locally_computed_tokens,
        ):
            group = self._group_load_keys(
                req_status,
                group_config,
                group_state,
                num_cached_tokens,
                start_chunk_idx,
            )
            keys.extend(group.keys)
            positions.extend(group.positions)
        return KeyBatch(keys, positions)

    @staticmethod
    def _chunk_keys(
        group_config: GroupOffloadConfig,
        offload_keys: Sequence[OffloadKey],
        start_chunk_idx: int,
        end_chunk_idx: int,
    ) -> KeyBatch:
        """Return one group's keys and end tokens for chunks in
        [start_chunk_idx, end_chunk_idx)."""
        stride = group_config.tokens_per_chunk
        return KeyBatch(
            list(offload_keys[start_chunk_idx:end_chunk_idx]),
            list(
                range(
                    (start_chunk_idx + 1) * stride,
                    (end_chunk_idx + 1) * stride,
                    stride,
                )
            ),
        )

    def _group_load_keys(
        self,
        req_status: RequestOffloadState,
        group_config: GroupOffloadConfig,
        group_state: RequestGroupState,
        num_cached_tokens: int,
        start_chunk_idx: int,
    ) -> KeyBatch:
        """Return one group's keys for a load from `start_chunk_idx` up to
        `num_cached_tokens`, ending with the partial tail's key if there is one."""
        partial_tail_boundary = req_status.partial_tail_boundary
        stride = group_config.tokens_per_chunk
        num_chunks = cdiv(num_cached_tokens, stride)
        tail: int | None = None
        if (
            partial_tail_boundary is not None
            and num_cached_tokens == partial_tail_boundary
        ):
            tail = partial_tail_boundary
        end_chunk_idx = num_chunks - (tail is not None)
        offload_keys = group_state.offload_keys
        assert len(offload_keys) >= end_chunk_idx, (
            f"request {req_status.req.request_id} has "
            f"{len(offload_keys)} offload keys, needs {end_chunk_idx}"
        )
        keys = list(offload_keys[start_chunk_idx:end_chunk_idx])
        positions = list(
            range((start_chunk_idx + 1) * stride, (end_chunk_idx + 1) * stride, stride)
        )
        if tail is not None:
            positions.append(tail)
            keys.append(req_status.register_boundary_key(group_config, tail))
        return KeyBatch(keys, positions)

    def _reserve_sync_load(
        self,
        req_status: RequestOffloadState,
        num_computed_tokens: int,
        num_hit_tokens: int | None,
    ) -> bool:
        """Reserve the step's sync-load budget for a hit, if it fits."""
        req_id = req_status.req.request_id
        self._current_batch_sync_loads.discard(req_id)
        # Keep at least one token to compute, or the request can't be scheduled.
        if (
            not self.config.sync_load_budget_bytes
            or not num_hit_tokens
            or num_computed_tokens + num_hit_tokens >= req_status.req.num_tokens
        ):
            return False
        # Overestimates sliding-window and recurrent groups, which load less.
        num_bytes = num_hit_tokens * self.config.kv_bytes_per_token
        budget = self.config.sync_load_budget_bytes
        if self._current_batch_sync_load_bytes + num_bytes > budget:
            return False
        self._current_batch_sync_load_bytes += num_bytes
        self._current_batch_sync_loads.add(req_id)
        return True

    def get_external_cache_hit_sources(
        self,
        request: Request,
        num_external_tokens: int,
    ) -> dict[CacheHitSource, int]:
        """Split the accepted external hit by the tier each loaded key came from.

        Attention keys cover only their loaded token ranges; recurrent state
        covers the whole reused prefix. Overlaps report the outermost tier.
        Uncovered tokens, including omitted sliding-window history, are
        `external_unspecified`.
        """
        sources: dict[CacheHitSource, int] = {}
        if num_external_tokens == 0:
            return sources
        req_status = self._req_status[request.request_id]
        start = req_status.load_start_token
        if start is None:
            start = req_status.num_locally_computed_tokens
        end = start + num_external_tokens

        events: list[tuple[int, int, CacheHitSource]] = [
            (end, 0, CacheHitSource.EXTERNAL_UNSPECIFIED)
        ]
        # Adjacent chunks from the same tier need only one pair of endpoints.
        # Overlapping ranges still go through the sweep below.
        run_start = run_end = start
        run_source = CacheHitSource.EXTERNAL_UNSPECIFIED
        load_sources = req_status.load_sources
        for lo, hi, key in req_status.load_key_ranges:
            if lo < start:
                lo = start
            if hi > end:
                hi = end
            if lo >= hi:
                continue
            source = CacheHitSource(
                load_sources.get(key, CacheHitSource.EXTERNAL_UNSPECIFIED)
            )
            if lo == run_end and source == run_source:
                run_end = hi
                continue
            if run_start < run_end:
                events.extend(((run_start, 1, run_source), (run_end, -1, run_source)))
            run_start, run_end, run_source = lo, hi, source
        if run_start < run_end:
            events.extend(((run_start, 1, run_source), (run_end, -1, run_source)))

        # Sweep endpoints instead of rescanning every range for each interval.
        active: Counter[CacheHitSource] = Counter()
        position = start
        for boundary, delta, source in sorted(events):
            if boundary > position:
                tiers = [tier for tier, count in active.items() if count > 0]
                tier = (
                    CacheHitSource.outermost(tiers)
                    if tiers
                    else CacheHitSource.EXTERNAL_UNSPECIFIED
                )
                sources[tier] = sources.get(tier, 0) + boundary - position
            active[source] += delta
            position = boundary
        return sources

    def _num_prefix_blocks(self, group_idx: int, local_prefix_tokens: int) -> int:
        """Return leading blocks covered by a local GPU hit.

        The length includes leading nulls. Mamba state stays a write candidate.
        """
        group_config = self._group_configs_by_id.get(group_idx)
        if group_config is None or issubclass(group_config.manager_cls, MambaManager):
            return 0
        return local_prefix_tokens // group_config.tokens_per_block

    def get_loadable_window_group_ids(
        self, request: Request, end_token: int
    ) -> tuple[int, ...]:
        """Return offloaded sliding-window or Mamba group IDs loadable at
        `end_token`.

        Mamba groups are offered only when `end_token` is the full offload hit
        end (aligned or at `partial_tail_boundary`), never when shortened.
        """
        req_status = self._req_status.get(request.request_id)
        if req_status is None or req_status.num_offload_hit_tokens == 0:
            return ()
        local = req_status.num_locally_computed_tokens
        hit_end = local + req_status.num_offload_hit_tokens
        if end_token <= local or end_token > hit_end:
            return ()
        if end_token == hit_end and (
            self._mamba_align_size is None
            or end_token % self._mamba_align_size == 0
            or req_status.partial_tail_boundary == end_token
        ):
            return self._window_group_ids
        blocks_per_chunk = self.config.blocks_per_chunk
        loadable: list[int] = []
        for group_config, _, hit_start_chunk in self._load_ranges(
            req_status.group_states,
            req_status.req.num_tokens,
            hit_end,
            req_status.num_locally_computed_tokens,
        ):
            if not issubclass(group_config.manager_cls, SlidingWindowManager):
                continue
            tpb = group_config.tokens_per_block
            reach = group_config.sliding_window_reach
            first_block = max(local, end_token - reach) // tpb
            end_block = cdiv(end_token, tpb)
            required_from = max(
                0, blocks_per_chunk - group_config.required_suffix_blocks
            )
            if (
                required_from
                and first_block < end_block
                and (
                    first_block // blocks_per_chunk
                    != (end_block - 1) // blocks_per_chunk
                    or first_block % blocks_per_chunk < required_from
                )
            ):
                continue
            start_chunk = first_block // blocks_per_chunk
            if first_block >= end_block or start_chunk >= hit_start_chunk:
                loadable.append(group_config.group_idx)
        return tuple(loadable)

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
        *,
        load_range: KVLoadRange | None = None,
    ):
        # A deferred async load arrives from update_from_output(), outside
        # schedule(): hold the manager for this call only.
        if self._step_region is not None:
            self._update_state_after_alloc(
                request, blocks, num_external_tokens, load_range
            )
            return
        with self.manager.lock:
            self._update_state_after_alloc(
                request, blocks, num_external_tokens, load_range
            )

    def _update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
        load_range: KVLoadRange | None,
    ):
        req_status = self._req_status[request.request_id]
        local = req_status.num_locally_computed_tokens
        window_group_ids = load_range.window_group_ids if load_range is not None else ()
        shared_groups: tuple[list[int], ...] = ()
        if (load_range is not None or num_external_tokens == 0) and (
            self.access_mode.can_write or self._block_id_to_pending_jobs
        ):
            # Includes sibling-managed loads, whose destinations are unknown here.
            # Record whenever can_write is enabled (even while async_init has not
            # flipped _offloading_enabled yet) so sliding-window stores see them.
            group_ids = self._groups_sharing_offload_pool
            shared_groups = blocks.get_block_ids(group_ids=group_ids)
            for group_idx, group_blocks in zip(group_ids, shared_groups, strict=True):
                num_prefix_blocks = self._num_prefix_blocks(group_idx, local)
                self._current_batch_write_candidate_block_ids.update(
                    bid for bid in group_blocks[num_prefix_blocks:] if bid != 0
                )
        if num_external_tokens == 0 and not window_group_ids:
            # Core skips lookup when resuming with resident KV. A deferred
            # async load is already parked when this hook first runs.
            may_load = (
                request.num_computed_tokens == 0
                or request.status is RequestStatus.WAITING_FOR_REMOTE_KVS
            )
            if may_load and shared_groups and self._offloading_enabled:
                self._possible_peer_loads.append(
                    _LoadAllocation(req_status, shared_groups)
                )
            self._release_plan(req_status)
            return

        # prepare_load() below pins keys that get_num_new_matched_tokens()
        # already saw as HIT, so both must sit inside the same region.

        sync_load = request.request_id in self._current_batch_sync_loads
        block_ids = blocks.get_block_ids()
        unhashed = None if sync_load else blocks.get_unhashed_block_mask()

        if load_range is None:
            start = local
            end = local + num_external_tokens
            window_end = end
            if req_status.partial_tail_boundary is not None:
                assert req_status.partial_tail_boundary == end
        else:
            start = load_range.start_token
            end = load_range.end_token
            hit_end = local + req_status.num_offload_hit_tokens
            if num_external_tokens:
                assert local <= start < end <= hit_end
            if window_group_ids:
                assert load_range.window_end_token is not None
                window_end = load_range.window_end_token
                assert local < window_end <= hit_end
            else:
                window_end = end

        keys_to_load: list[OffloadKey] = []
        positions: list[int] = []
        req_status.load_start_token = (
            load_range.start_token if load_range is not None else None
        )
        req_status.load_key_ranges.clear()
        dst_block_ids: list[int] = []
        # per group
        group_sizes: list[int] = []
        block_indices: list[int] = []
        for group_config, group_state in zip(
            self.config.kv_group_configs, req_status.group_states
        ):
            group_blocks = block_ids[group_config.group_idx]
            if load_range is not None:
                if group_config.sliding_window_size_in_chunks is not None:
                    if group_config.group_idx not in window_group_ids:
                        group_sizes.append(0)
                        block_indices.append(0)
                        continue
                    group_start = local
                    group_end = window_end
                else:
                    if not num_external_tokens:
                        group_sizes.append(0)
                        block_indices.append(0)
                        continue
                    group_start = start
                    group_end = end
            else:
                group_start = start
                group_end = end

            tokens_per_block = group_config.tokens_per_block
            tokens_per_chunk = group_config.tokens_per_chunk
            num_gpu_blocks = cdiv(group_end, tokens_per_block)

            assert len(group_blocks) >= num_gpu_blocks
            # ``load_start_gpu_block_idx``: the index in ``group_blocks`` where the
            # load region begins -- a slice bound, not a count of computed blocks.
            # Unhashed blocks below the load start can belong to another
            # connector or to sparse groups (Mamba, SWA).
            # Skip nulls (sentinel / out-of-retention padding).
            first_fresh_gpu_block_idx = cdiv(group_start, tokens_per_block)
            load_start_gpu_block_idx = num_gpu_blocks
            for i in range(first_fresh_gpu_block_idx, num_gpu_blocks):
                # Sync-load blocks are hashed at allocation: match by position.
                if group_blocks[i] and (
                    unhashed is None or unhashed[group_config.group_idx][i]
                ):
                    load_start_gpu_block_idx = i
                    break

            anchor_chunk = group_config.cache_hit_first_chunk(request.num_tokens)
            if anchor_chunk is not None:
                # prepare_load asserts every key is cached; none is below the anchor.
                anchor_block = anchor_chunk * tokens_per_chunk // tokens_per_block
                load_start_gpu_block_idx = min(
                    max(load_start_gpu_block_idx, anchor_block), num_gpu_blocks
                )

            assert group_start % tokens_per_block == 0
            num_pending_gpu_blocks = num_gpu_blocks - load_start_gpu_block_idx

            if group_config.sliding_window_size_in_chunks is not None:
                assert (
                    num_pending_gpu_blocks
                    <= group_config.sliding_window_size_in_chunks
                    * self.config.blocks_per_chunk
                    + 1
                )

            if num_pending_gpu_blocks:
                start_chunk_idx = (
                    load_start_gpu_block_idx // self.config.blocks_per_chunk
                )
                group_keys_to_load, group_positions = self._group_load_keys(
                    req_status,
                    group_config,
                    group_state,
                    group_end,
                    start_chunk_idx,
                )
                keys_to_load.extend(group_keys_to_load)
                positions.extend(group_positions)
                if issubclass(group_config.manager_cls, MambaManager):
                    req_status.load_key_ranges.extend(
                        (group_start, group_end, key) for key in group_keys_to_load
                    )
                else:
                    for chunk_idx, key in enumerate(
                        group_keys_to_load, start_chunk_idx
                    ):
                        range_start = max(
                            load_start_gpu_block_idx * tokens_per_block,
                            chunk_idx * tokens_per_chunk,
                        )
                        range_end = min(group_end, (chunk_idx + 1) * tokens_per_chunk)
                        req_status.load_key_ranges.append((range_start, range_end, key))

            dst_block_ids.extend(group_blocks[load_start_gpu_block_idx:num_gpu_blocks])
            group_sizes.append(num_pending_gpu_blocks)
            block_indices.append(load_start_gpu_block_idx)

        req_context = req_status.make_req_context()
        if not keys_to_load:
            self._release_plan(req_status)
        elif req_status.committed_plan is None:
            # The hit was returned uncommitted. Commit it for its sources; the
            # load below takes over the pins.
            self._report_request_keys(req_status)
            committed = self.manager.commit_hits(keys_to_load, positions, req_context)
            assert committed is not None
            self._set_load_sources(req_status, dict(committed.sources))
        src_spec = self.manager.prepare_load(keys_to_load, positions, req_context)
        dst_spec = GPULoadStoreSpec(
            dst_block_ids, group_sizes=group_sizes, block_indices=block_indices
        )

        # Null slots preserve transfer offsets and are excluded from fences.
        if load_range is None:
            self._current_batch_write_candidate_block_ids.update(
                bid for bid in dst_block_ids if bid != 0
            )
        elif shared_groups:
            self._possible_peer_loads.append(
                _LoadAllocation(req_status, shared_groups, dst_block_ids)
            )

        load_job_id = self._generate_job_id()
        self._current_batch_load_jobs[load_job_id] = TransferJob(
            req_id=request.request_id,
            src_spec=src_spec,
            dst_spec=dst_spec,
            sync=sync_load,
        )
        # a load can only be issued when no other jobs are pending.
        assert not req_status.transfer_jobs
        req_status.transfer_jobs.add(load_job_id)
        loaded = dict(zip(keys_to_load, positions, strict=True))
        self._job_statuses[load_job_id] = TransferJobStatus(
            req_id=request.request_id,
            pending_count=self.config.num_workers,
            keys=tuple(loaded),
            positions=tuple(loaded.values()),
            is_store=False,
            is_sync_load=sync_load,
        )

        # A sync load completes before this step's forward pass.
        if self._chunks_being_loaded is not None and not sync_load:
            self._chunks_being_loaded.update(keys_to_load)
        req_status.partial_tail_boundary = None

    def _first_live_block_idx(
        self, req_status: RequestOffloadState, config_group_idx: int
    ) -> int:
        """The first block position a handler may still read."""
        first = None
        for handler in self._store_handlers.values():
            idx = handler.first_live_chunk_idx(req_status, config_group_idx)
            if idx is not None and (first is None or idx < first):
                first = idx
        return 0 if first is None else first * self.config.blocks_per_chunk

    def _update_req_states(self, scheduler_output: SchedulerOutput) -> None:
        """Update request states from the Scheduler's output."""
        if not self.access_mode.can_write and not self._block_id_to_pending_jobs:
            return
        track_write_candidates = (
            bool(self._block_id_to_pending_jobs)
            or bool(self._running_freed_groups)
            or (
                self._offloading_enabled
                and self.access_mode.can_write
                and any(
                    handler.needs_write_candidates(scheduler_output)
                    for handler in self._store_handlers.values()
                )
            )
        )
        # new_block_ids_end[req_id][i] = end of pre-existing block_ids for
        # the i-th group in _running_freed_groups (before this step's extend).
        # Used to detect freed blocks that got re-allocated.
        new_block_ids_end: dict[str, tuple[int, ...]] = {}
        write_candidates = self._current_batch_write_candidate_block_ids

        for req_data in scheduler_output.scheduled_new_reqs:
            req_id = req_data.req_id
            block_id_groups = req_data.block_ids
            req_status = self._req_status[req_id]
            for group_state in req_status.group_states:
                group_state.block_ids.clear()
            if block_id_groups:
                if self._running_freed_groups:
                    new_block_ids_end[req_id] = (0,) * len(self._running_freed_groups)
                req_status.update_block_id_groups(block_id_groups)
                local_prefix_tokens = req_status.num_locally_computed_tokens
                # Core can refuse or shorten the hit after the lookup. Only
                # the adopted external tokens may advance the store cursor;
                # a bounded replay moves execution without dropping the hit.
                if not req_status.req.replay_start:
                    num_computed_tokens = req_status.req.num_computed_tokens
                    local_prefix_tokens = min(local_prefix_tokens, num_computed_tokens)
                    hit_tokens = req_status.num_offload_hit_tokens
                    adopted_tokens = num_computed_tokens - local_prefix_tokens
                    if adopted_tokens < hit_tokens:
                        req_status.num_offload_hit_tokens = adopted_tokens
                if track_write_candidates:
                    for group_idx, group_blocks in enumerate(block_id_groups):
                        if group_idx not in self._groups_sharing_offload_pool:
                            continue
                        num_prefix_blocks = self._num_prefix_blocks(
                            group_idx, local_prefix_tokens
                        )
                        write_candidates.update(group_blocks[num_prefix_blocks:])
            if req_status.admission_pending:
                # Only now is the hit final: Core can shorten it after the
                # lookup, and an async load can fail.
                req_status.admission_pending = False
                # A sibling connector can load tokens that our tiers lack.
                hit_tokens = min(
                    req_status.req.num_computed_tokens,
                    req_status.num_locally_computed_tokens
                    + req_status.num_offload_hit_tokens,
                )
                for handler in self._store_handlers.values():
                    handler.on_request_admitted(req_status, hit_tokens)

        cached_reqs = scheduler_output.scheduled_cached_reqs
        for req_id, block_id_groups in zip(
            cached_reqs.req_ids, cached_reqs.new_block_ids
        ):
            if not block_id_groups:
                continue
            req_status = self._req_status[req_id]
            if self._running_freed_groups:
                new_block_ids_end[req_id] = tuple(
                    len(req_status.group_states[config_group_idx].block_ids)
                    for config_group_idx in self._running_freed_groups
                )
            req_status.update_block_id_groups(block_id_groups)
            if not track_write_candidates:
                continue
            for group_idx, group_blocks in enumerate(block_id_groups):
                if group_idx in self._groups_sharing_offload_pool:
                    write_candidates.update(group_blocks)

        if not track_write_candidates:
            write_candidates.clear()
            return

        if scheduler_output.new_block_ids_to_zero:
            write_candidates.update(scheduler_output.new_block_ids_to_zero)
        for copy in scheduler_output.kv_cache_block_copies or ():
            self._current_batch_write_candidate_block_ids.add(copy.dst_block_id)

        for group_ckpts in (scheduler_output.mamba_prefill_checkpoints or {}).values():
            for _, block_id in group_ckpts.values():
                self._current_batch_write_candidate_block_ids.add(block_id)
        write_candidates.discard(0)

        # Zero out stale block_ids in pending-store positions.
        # A running request keeps its other blocks, so only groups that free
        # running blocks can have stale entries (blocks freed by
        # remove_skipped_blocks then reallocated).
        # A draining request's blocks are free, so every group
        # can hold stale entries. A request that finished this step is already
        # draining in effect: its blocks were freed after the previous step,
        # so this step's allocations can reuse them. Only positions from the
        # first live block on need checking: earlier ones were offloaded, and
        # positions past the request's offload token limit are never stored,
        # unless a streaming update raises the limit of a resumable request.
        if self._current_batch_write_candidate_block_ids:
            write_candidates = self._current_batch_write_candidate_block_ids
            blocks_per_chunk = self.config.blocks_per_chunk
            drains = set(scheduler_output.finished_req_ids or ()) | (
                self._draining_req_ids
            )
            for req_id in drains:
                drain_status = self._req_status.get(req_id)
                if drain_status is None:
                    continue
                limit = (
                    None
                    if drain_status.req.resumable
                    else drain_status.offload_token_limit
                )
                for config_group_idx, group_state in enumerate(
                    drain_status.group_states
                ):
                    end = len(group_state.block_ids)
                    if limit is not None:
                        group_config = self.config.kv_group_configs[config_group_idx]
                        # A handoff can still read the block containing the
                        # partial prompt tail after the request finishes.
                        limit_chunks = (
                            cdiv(limit, group_config.tokens_per_chunk)
                            if self.config.supports_partial_tail
                            else limit // group_config.tokens_per_chunk
                        )
                        end = min(end, limit_chunks * blocks_per_chunk)
                    block_ids = group_state.block_ids
                    start = self._first_live_block_idx(drain_status, config_group_idx)
                    # A drained chunk is copied whole, null pages included as
                    # placeholders, so one reused block must drop the chunk.
                    for chunk_start in range(start, end, blocks_per_chunk):
                        chunk_end = min(chunk_start + blocks_per_chunk, end)
                        if not write_candidates.isdisjoint(
                            block_ids[chunk_start:chunk_end]
                        ):
                            block_ids[chunk_start:chunk_end] = [0] * (
                                chunk_end - chunk_start
                            )
            if self._running_freed_groups:
                preempted = (
                    scheduler_output.preempted_req_ids or ()
                    if StoreTrigger.ON_PREEMPTION in self._store_handlers
                    else ()
                )
                for req_id, req_status in self._req_status.items():
                    if req_id in drains or req_id in preempted:
                        continue
                    # ends is the pre-extend length: later positions are fresh
                    # allocations from this step.
                    ends = new_block_ids_end.get(req_id)
                    req = req_status.req
                    running = req.status is RequestStatus.RUNNING
                    limit = None if req.resumable else req_status.offload_token_limit
                    for group_pos, config_group_idx in enumerate(
                        self._running_freed_groups
                    ):
                        group_state = req_status.group_states[config_group_idx]
                        end = (
                            len(group_state.block_ids)
                            if ends is None
                            else ends[group_pos]
                        )
                        group_config = self.config.kv_group_configs[config_group_idx]
                        reach = self._swa_reach.get(config_group_idx)
                        if running and reach is not None:
                            # Core frees only whole blocks before the retained
                            # suffix. In-flight tokens can only delay that free.
                            skipped = req.num_computed_tokens - reach
                            end = min(end, skipped // group_config.tokens_per_block)
                            if end <= 0:
                                continue
                        if limit is not None:
                            limit_chunks = limit // group_config.tokens_per_chunk
                            end = min(end, limit_chunks * blocks_per_chunk)
                        start = self._first_live_block_idx(req_status, config_group_idx)
                        if start >= end:
                            continue
                        block_ids = group_state.block_ids
                        for j in range(start, end):
                            if block_ids[j] in write_candidates:
                                block_ids[j] = 0

    def _track_store_job(
        self,
        req_id: ReqId,
        positions: Mapping[OffloadKey, int],
        *,
        trigger: StoreTrigger,
        fenced_block_ids: list[int] | None,
        deferred_fence_block_ids: list[int] | None,
    ) -> int:
        """Give a store job a job ID, track it, and return the ID."""
        if trigger is StoreTrigger.ON_PREEMPTION and deferred_fence_block_ids:
            # A preempted request no longer protects its source blocks; track
            # all of them from store creation (cleaned up on completion).
            fenced_block_ids = (
                [*fenced_block_ids, *deferred_fence_block_ids]
                if fenced_block_ids
                else deferred_fence_block_ids
            )
            deferred_fence_block_ids = None

        job_status = TransferJobStatus(
            req_id=req_id,
            pending_count=self.config.num_workers,
            keys=tuple(positions),
            positions=tuple(positions.values()),
            is_store=True,
            deferred_fence_block_ids=deferred_fence_block_ids,
            fenced_block_ids=fenced_block_ids,
            trigger=trigger,
        )
        job_id = self._generate_job_id()
        req_status = self._req_status[req_id]
        # a store can only be issued when no load is pending.
        if req_status.transfer_jobs:
            any_jid = next(iter(req_status.transfer_jobs))
            any_job = self._job_statuses[any_jid]
            assert any_job.is_store or any_job.is_sync_load
        req_status.transfer_jobs.add(job_id)

        # Watch blocks that may be evicted or reused before request finish.
        for bid in job_status.fenced_block_ids or ():
            self._block_id_to_pending_jobs.setdefault(bid, set()).add(job_id)

        self._job_statuses[job_id] = job_status
        logger.debug(
            "Request %s offloading %d chunks (job %d)",
            job_status.req_id,
            len(job_status.keys),
            job_id,
        )

        # This step's pending-job scan ran before these stores were created;
        # flush any conflicting ON_PREEMPTION store now. Future steps fence on
        # reuse via _block_id_to_pending_jobs.
        if (
            trigger is StoreTrigger.ON_PREEMPTION
            and job_status.fenced_block_ids
            and not self._current_batch_write_candidate_block_ids.isdisjoint(
                job_status.fenced_block_ids
            )
        ):
            self._current_batch_jobs_to_flush.add(job_id)

        if req_status.req.is_finished():
            # A finished source can already be allocated this step.
            for bid in job_status.deferred_fence_block_ids or ():
                self._block_id_to_pending_jobs.setdefault(bid, set()).add(job_id)
                if bid in self._current_batch_write_candidate_block_ids:
                    self._current_batch_jobs_to_flush.add(job_id)
        return job_id

    def _peer_load_destinations(self, output: SchedulerOutput) -> set[int]:
        """Return the blocks a peer may write outside our own load."""
        destinations: set[int] = set()
        for state, groups, own in self._possible_peer_loads:
            req = state.req
            local = state.num_locally_computed_tokens
            if req.status is RequestStatus.RUNNING and (
                not output.has_sync_kv_loads or req.num_computed_tokens <= local
            ):
                continue
            for group_idx, blocks in zip(
                self._groups_sharing_offload_pool, groups, strict=True
            ):
                prefix = self._num_prefix_blocks(group_idx, local)
                # A sync peer can also write the block of a recomputed tail token.
                destinations.update(blocks[prefix:])
            # A sibling may own either side of our range.
            destinations.difference_update(own)
        self._possible_peer_loads.clear()
        destinations.discard(0)
        return destinations

    def _stores_before_peer_loads(
        self, output: SchedulerOutput, store_jobs: dict[int, TransferJob]
    ) -> set[int]:
        if not self._possible_peer_loads:
            return set()
        destinations = self._peer_load_destinations(output)
        if not destinations:
            return set()

        # Use the original job sources even after a preemption, resume or reset.
        flushed = ((jid, entry.job) for jid, entry in self._reset_fence.items())
        waits: set[int] = set()
        for job_id, job in chain(self._job_statuses.items(), flushed):
            if not job.is_store:
                continue
            # A fresh store of this forward must run after its KV is produced.
            if job_id in store_jobs and job_id not in self._current_batch_jobs_to_flush:
                continue
            sources = chain(
                job.fenced_block_ids or (), job.deferred_fence_block_ids or ()
            )
            if not destinations.isdisjoint(sources):
                waits.add(job_id)
        return waits

    def _live_plan_req_ids(self, scheduler_output: SchedulerOutput) -> Collection[str]:
        """Requests whose committed plan must keep its pins this step.

        A scheduled request reads its plan now. A request whose async load the
        core accepted but deferred `update_state_after_alloc` still waits on
        that callback, so its plan must survive until the deferred drain.
        """
        if not self._reqs_with_load_sources:
            return scheduler_output.num_scheduled_tokens.keys()
        live = set(scheduler_output.num_scheduled_tokens)
        for req_id in self._reqs_with_load_sources:
            req_status = self._req_status.get(req_id)
            if (
                req_status is not None
                and req_status.load_sources
                and req_status.req.status is RequestStatus.WAITING_FOR_REMOTE_KVS
            ):
                live.add(req_id)
        return live

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        # A step that scheduled nothing reaches build_connector_meta without
        # any earlier manager touch, so open the region here too.
        self._acquire_step()
        try:
            return self._build_connector_meta(scheduler_output)
        finally:
            # The step is over: hand the manager back.
            self._release_step()

    def _build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> KVConnectorMetadata:
        # Every step reaches here, including the empty steps a held fence
        # keeps the engine taking when no request is left.
        if (
            self._reset_fence
            and time.monotonic() - next(iter(self._reset_fence.values())).fence.since
            > _RESET_FENCE_WARN_S
        ):
            logger.warning_once(
                "KV offloading: workers have not reported %d jobs a cache "
                "reset flushed for over %d s",
                len(self._reset_fence),
                _RESET_FENCE_WARN_S,
            )
        self._update_req_states(scheduler_output)
        schedule_end_context = ScheduleEndContext(
            new_req_ids=[req.req_id for req in scheduler_output.scheduled_new_reqs],
            preempted_req_ids=scheduler_output.preempted_req_ids or (),
            live_plan_req_ids=self._live_plan_req_ids(scheduler_output),
        )

        # Flush jobs for preempted requests.
        for req_id in scheduler_output.preempted_req_ids or ():
            req_status = self._req_status.get(req_id)
            if req_status is None:
                continue
            # A cache reset can preempt and reload a request in the same step.
            # These new loads have not been submitted to the worker yet.
            jobs_to_flush = (
                req_status.transfer_jobs - self._current_batch_load_jobs.keys()
            )
            if not jobs_to_flush:
                continue
            any_jid = next(iter(jobs_to_flush))
            any_job = self._job_statuses[any_jid]
            assert any_job.is_store or any_job.is_sync_load
            self._current_batch_jobs_to_flush.update(jobs_to_flush)

        # Fence stores whose source blocks may be written in this step.
        if (
            self._block_id_to_pending_jobs
            and not self._block_id_to_pending_jobs.keys().isdisjoint(
                self._current_batch_write_candidate_block_ids
            )
        ):
            self._current_batch_jobs_to_flush.update(
                jid
                for bid in self._current_batch_write_candidate_block_ids
                if bid in self._block_id_to_pending_jobs
                for jid in self._block_id_to_pending_jobs[bid]
            )

        store_jobs: dict[int, TransferJob] = {}
        if self._offloading_enabled and self.access_mode.can_write:
            # Chunks skipped while offloading was off are still offered:
            # stored indices have not moved. A manager that cannot write is
            # offered no chunks, so it issues no store, and no GPU block is
            # fenced for a transfer that would never happen.
            for handler in self._store_handlers.values():
                sink = _StoreJobSink(self, handler.trigger)
                handler.build_store_jobs(scheduler_output, self._req_status, sink)
                store_jobs |= sink.jobs

        # A spill may have been created in this very step.
        jobs_to_wait = self._stores_before_peer_loads(scheduler_output, store_jobs)
        self._current_batch_jobs_to_flush.update(jobs_to_wait)
        previous_drains = self._draining_req_ids
        self._draining_req_ids = frozenset(
            req_id
            for handler in self._store_handlers.values()
            for req_id in handler.draining_req_ids()
        )
        self._transfers_since_pass = False
        meta = OffloadingConnectorMetadata(
            load_jobs=self._current_batch_load_jobs,
            store_jobs=store_jobs,
            jobs_to_flush=self._current_batch_jobs_to_flush,
            jobs_to_wait=jobs_to_wait,
            offloading_enabled=self._offloading_enabled,
        )

        # A finished request outlives its schedule slot while a handler still
        # offers its tail. Once none does, no more prepare_store will be issued
        # for it, so the manager is told it is over.
        finished_candidates = scheduler_output.finished_req_ids
        if finished_candidates or previous_drains or self._finished_unfinalized_req_ids:
            candidates: set[ReqId] = set()
            if finished_candidates:
                candidates.update(finished_candidates)
            if previous_drains:
                candidates.update(previous_drains)
            if self._finished_unfinalized_req_ids:
                candidates.update(self._finished_unfinalized_req_ids)
            ready: list[tuple[ReqId, RequestOffloadState]] = []
            for req_id in candidates:
                req_status = self._req_status.get(req_id)
                if (
                    req_status is None
                    or not req_status.req.is_finished()
                    or req_status.finished_signaled
                ):
                    self._finished_unfinalized_req_ids.discard(req_id)
                    continue
                if req_id in self._draining_req_ids:
                    continue
                ready.append((req_id, req_status))
            if len(ready) > 1:
                ready.sort(key=lambda item: item[1].order)
            for req_id, req_status in ready:
                req_status.finished_signaled = True
                self._finished_unfinalized_req_ids.discard(req_id)
                self._report_request_keys(req_status)
                self.manager.on_request_finished(req_status.make_req_context())
                if not req_status.transfer_jobs:
                    self._remove_request(req_id)
        self._current_batch_load_jobs = {}
        self._current_batch_sync_loads = set()
        self._current_batch_sync_load_bytes = 0
        self._current_batch_jobs_to_flush = set()
        self._current_batch_write_candidate_block_ids.clear()

        # Last manager call of schedule(), after every prepare_store and
        # on_request_finished above. on_schedule_end is documented as running at
        # the end of schedule(), and callers rely on that to bound the step's
        # exclusive access to the manager.
        self._manager_results.pending = self.manager.on_schedule_end(
            schedule_end_context
        )
        # A result reported before this schedule() predates it, so the step's
        # first reader asks again unless update_connector_output() reports.
        self._manager_results.events_stale = True
        self._manager_results.stats_stale = True
        return meta

    def has_pending_push_work(self) -> bool:
        """Whether the engine must keep stepping.

        While True, build_connector_meta() and update_connector_output()
        continue to be called even when no requests are scheduled.

        The manager's part is the pending flag it last reported, from
        on_schedule_end() or a StepResult.

        A cache reset fence also keeps it stepping: the flush must reach the
        workers and their reports come back before on_reset_flushed().

        A drain needs a final pass even if the manager goes idle without
        a worker completion. Drains are excluded from _has_pending_work().
        """
        return bool(self._draining_req_ids) or self._has_pending_work()

    def _has_pending_work(self) -> bool:
        return (
            bool(self._job_statuses)
            or bool(self._reset_fence)
            or self._manager_results.pending
        )

    def update_connector_output(self, connector_output: KVConnectorOutput):
        """Update KVConnector state from worker-side connectors output.

        Args:
            connector_output (KVConnectorOutput): the worker-side
                connectors output.

        """
        with self._manager_locked():
            self._update_connector_output(connector_output)

    def _report_reset_job(self, job_id: int, count: int, *, fatal: bool) -> None:
        flushed = self._reset_fence.get(job_id)
        if flushed is None:
            return
        job = flushed.job
        assert count <= job.pending_count
        fence = flushed.fence
        if fatal:
            fence.fatal_keys.update(job.keys)
        job.pending_count -= count
        if job.pending_count > 0:
            return
        del self._reset_fence[job_id]
        fence.pending_jobs -= 1
        if fence.pending_jobs > 0:
            return
        if fence.fatal_keys:
            logger.warning_once(
                "KV offloading: a store flushed by a cache reset failed "
                "fatally; quarantining its chunks"
            )
        else:
            logger.info(
                "KV offloading: workers reported every job the cache reset flushed"
            )
        self.manager.on_reset_flushed(fence.fatal_keys, reset_id=fence.reset_id)
        if self._draining_req_ids:
            self._transfers_since_pass = True

    def _update_connector_output(self, connector_output: KVConnectorOutput):
        meta = connector_output.kv_connector_worker_meta
        if meta is None:
            self._manager_results.add(self.manager.on_step_end(_EMPTY_STEP_END_CONTEXT))
            return
        assert isinstance(meta, OffloadingWorkerMetadata)
        if not self._offloading_enabled and meta.ready_ranks:
            self._ready_ranks |= meta.ready_ranks
            if len(self._ready_ranks) >= self.config.num_workers:
                self._offloading_enabled = True
                self.manager.on_workers_ready()
                logger.info(
                    "KV offloading enabled: all %d workers ready",
                    self.config.num_workers,
                )
        self._connector_stats.aggregate(meta.transfer_stats)

        transfers: list[CompletedTransfer] = []
        done_req_ids: list[ReqId] = []
        for job_id, count in meta.completed_jobs.items():
            assert count > 0
            if job_id < self._stale_job_threshold:
                self._report_reset_job(job_id, count, fatal=job_id in meta.fatal_jobs)
                logger.debug(
                    "Skipping stale completed job %d (pre-reset counter: %d)",
                    job_id,
                    self._stale_job_threshold,
                )
                continue
            job_status = self._job_statuses[job_id]
            if job_id in meta.failed_jobs:
                job_status.failed = True
            if job_id in meta.fatal_jobs:
                job_status.fatal = True
            job_status.pending_count -= count
            if job_status.pending_count > 0:
                continue
            assert job_status.pending_count == 0

            req_status = self._req_status[job_status.req_id]
            if job_status.is_store:
                if job_status.failed:
                    logger.warning(
                        "KV offload store job %d failed; dropping %d chunk(s) "
                        "from the CPU cache rather than publishing them.",
                        job_id,
                        len(job_status.keys),
                    )
                assert job_status.trigger is not None
                transfers.append(
                    CompletedTransfer(
                        keys=job_status.keys,
                        positions=job_status.positions,
                        req_context=req_status.make_req_context(),
                        trigger=job_status.trigger,
                        success=not job_status.failed,
                        fatal=job_status.fatal,
                    )
                )
            else:
                if job_status.failed:
                    logger.warning(
                        "KV offload load job %d failed; request %s will not "
                        "load from the offloaded cache again.",
                        job_id,
                        job_status.req_id,
                    )
                    req_status.load_failed = True
                    # Core has already truncated computed tokens. Lower the
                    # store cursor to that surviving prefix.
                    for handler in self._store_handlers.values():
                        handler.on_load_failed(req_status)
                transfers.append(
                    CompletedTransfer(
                        keys=job_status.keys,
                        positions=job_status.positions,
                        req_context=req_status.make_req_context(),
                        trigger=None,
                        success=not job_status.failed,
                        fatal=job_status.fatal,
                    )
                )
                if self._chunks_being_loaded:
                    self._chunks_being_loaded.difference_update(job_status.keys)
            if self._block_id_to_pending_jobs:
                # Blocks tracked from store creation (those of preempted requests
                # and of groups that free running blocks) must be cleaned up
                # unconditionally.
                self._remove_pending_job(job_id, job_status.fenced_block_ids)
                # Deferred-fence blocks are tracked only after request_finished.
                if req_status.req.is_finished():
                    self._remove_pending_job(
                        job_id, job_status.deferred_fence_block_ids
                    )

            del self._job_statuses[job_id]
            req_status.transfer_jobs.remove(job_id)
            if req_status.finished_signaled and not req_status.transfer_jobs:
                done_req_ids.append(job_status.req_id)

        if transfers and self._draining_req_ids:
            # A completion can free tier room for a drain a pass declined.
            self._transfers_since_pass = True
        self._manager_results.add(
            self.manager.on_step_end(StepEndContext(transfers=transfers))
        )
        for req_id in done_req_ids:
            self._remove_request(req_id)

    def _poll_manager_results(self) -> None:
        """Get a StepResult when the cached view is stale (e.g. the step
        reported no transfers, or its result was already consumed)."""
        with self._manager_locked():
            self._manager_results.add(self.manager.on_step_end(StepEndContext()))

    def _plan_prefetch(self, hashes: Sequence[bytes]) -> KeyBatch:
        """Return the keys and end tokens of the load a prefetch hint precedes.

        The hint names the block-hash prefix of a request still on its way.
        That load ends at the longest whole-chunk boundary every non-DFlash KV
        cache group shares within the prefix, and reads the range the load path
        reads for it. DFlash groups are skipped: their anchor needs the
        request's length, not the hinted prefix. The batch is empty when the
        prefix holds no such boundary or reads no key.
        """
        tokens_per_hash = self.config.tokens_per_hash
        prefetch_group_configs = [
            config for config in self.config.kv_group_configs if not config.is_dflash
        ]
        assert tokens_per_hash > 0
        if not prefetch_group_configs:
            return KeyBatch((), ())
        boundary_hashes = math.lcm(
            *(config.hashes_per_chunk for config in prefetch_group_configs)
        )
        assert boundary_hashes > 0
        num_hashes = len(hashes) // boundary_hashes * boundary_hashes
        if num_hashes == 0:
            return KeyBatch((), ())
        num_cached_tokens = num_hashes * tokens_per_hash
        group_states = tuple(
            RequestGroupState(
                _ChunkKeys(hashes, config.group_idx, config.hashes_per_chunk)
            )
            for config in prefetch_group_configs
        )
        keys: list[OffloadKey] = []
        positions: list[int] = []
        for group_config, group_state, start_chunk_idx in self._load_ranges(
            group_states,
            len(hashes) * tokens_per_hash,
            num_cached_tokens,
            0,
            group_configs=prefetch_group_configs,
        ):
            batch = self._chunk_keys(
                group_config,
                group_state.offload_keys,
                start_chunk_idx,
                cdiv(num_cached_tokens, group_config.tokens_per_chunk),
            )
            keys.extend(batch.keys)
            positions.extend(batch.positions)
        if not keys:
            return KeyBatch((), ())
        return KeyBatch(keys, positions)

    def get_stats(self) -> OffloadingConnectorStats | None:
        stats: OffloadingConnectorStats | None = None
        if not self._connector_stats.is_empty():
            stats = self._connector_stats
            self._connector_stats = OffloadingConnectorStats()

        if self._manager_results.stats_stale:
            self._poll_manager_results()
        manager_stats = self._manager_results.take_stats()
        if manager_stats is not None:
            if stats is None:
                stats = OffloadingConnectorStats(data=manager_stats.data)
            else:
                stats.aggregate(manager_stats)

        if stats is None:
            stats = OffloadingConnectorStats()
        if not self._info_sent:
            # Sent even when the manager reports no facts, so that the metric
            # exists whenever offloading runs.
            stats.set_info(self.manager.config_info())
            self._info_sent = True

        # Set on every payload: each payload reaches one API server, so a
        # value sent only on change could be overwritten by an older one.
        stats.set_gauge(_ConnectorMetricName.READY, int(self._offloading_enabled))
        return stats

    def request_finished(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        """Called when a request has finished, before its blocks are freed.

        Returns:
            True if the request is being saved/sent asynchronously and blocks
            should not be freed until the request_id is returned from
            get_finished().
            Optional KVTransferParams to be included in the request outputs
            returned by the engine.

        """
        # The tier-poll thread may be draining an off-step lookup for this
        # request. Hold the manager lock across the finish bookkeeping so its
        # eligibility check and lookup cannot interleave with this.
        with self._manager_locked():
            req_status = self._req_status.get(request.request_id)
            if req_status is None:
                # Untracked request (offloading never started): no in-flight
                # jobs, nothing was deferred, so finalize immediately.
                req_context = _create_req_context(request)
                self.manager.on_new_request(req_context)
                self.manager.on_request_finished(req_context)
                return False, None

            # Freeze at logical completion, independent of deferred tier
            # callbacks.
            req_status.freeze_context()
            self._finished_unfinalized_req_ids.add(request.request_id)

            self._maybe_observe_lookup_async_delay(req_status)

            if self._store_finished_decode and block_ids:
                # Resolve recovered sources from Core's cache before its
                # request block table is dropped.
                req_status.finished_boundary_state_offloads = (
                    collect_finished_decode_states(
                        self.config, req_status, block_ids, self.get_cached_block_ids
                    )
                )

            # Keep req_status alive: the store handlers process finished_req_ids
            # on the next step, and the cleanup follows their store jobs.
            # Register deferred fences so future block reuse triggers a flush
            # via _block_id_to_pending_jobs.
            for job_id in req_status.transfer_jobs:
                job_status = self._job_statuses[job_id]
                for bid in job_status.deferred_fence_block_ids or ():
                    self._block_id_to_pending_jobs.setdefault(bid, set()).add(job_id)

        return False, None

    def take_events(self) -> Iterable[KVCacheEvent]:
        """Drain pending KV cache events.

        Complete metadata is available only when self-describing KV events
        are enabled. A chunk the events tracker cannot describe retains the
        placeholder payload so consumers can ignore it.

        Yields:
            `BlockStored` or `BlockRemoved` events corresponding to
            the underlying `OffloadingEvent` stream.

        """
        if self._manager_results.events_stale:
            self._poll_manager_results()
        manager_events = self._manager_results.take_events()
        # Pending work can still emit events for requests already removed.
        can_prune_retired = not self._manager_results.pending
        # Still a generator, so callers testing the result for truthiness keep
        # seeing a non-empty object the way they do today.
        yield from self._events_tracker.take_events(manager_events)
        if can_prune_retired:
            self._events_tracker.prune_retired_requests()

    def bind_core_block_ids(
        self, core_block_ids: Callable[[ReqId], tuple[list[int], ...]]
    ) -> None:
        """Bind the scheduler's lookup of a request's current block ids.

        Args:
            core_block_ids: returns one list of block ids per KV cache group.

        """
        self._core_block_ids = core_block_ids

    def bind_cached_block_ids(self, cached_block_ids: CachedBlockIds) -> None:
        """Bind Core's cached-block lookup for finish and preemption stores.

        Args:
            cached_block_ids: returns the ids of the blocks cached under a hash.

        """
        self._cached_block_ids = cached_block_ids

    def get_cached_block_ids(
        self, block_hash: BlockHash, group_ids: list[int]
    ) -> list[int] | None:
        assert self._cached_block_ids is not None, (
            "bind_cached_block_ids was not called"
        )
        return self._cached_block_ids(block_hash, group_ids)

    def reset_cache(self) -> None:
        """Reset the offloading manager cache, evicting all stored chunks."""
        # reset_cache cannot be called in the middle of a schedule step.
        # _current_batch_jobs_to_flush may still hold a previous reset's flush
        # set if no step ran since; the new ids are merged into it.
        assert not self._current_batch_load_jobs
        assert not self._current_batch_sync_loads
        assert not self._possible_peer_loads
        assert not self._current_batch_write_candidate_block_ids
        # Checked before anything is reset, so an unbound scheduler fails
        # without leaving the manager and request state half reset.
        core_block_ids = self._core_block_ids
        if self._running_freed_groups:
            assert core_block_ids is not None, "bind_core_block_ids was not called"

        # Held for the whole reset. manager.reset_cache() drains tiers by
        # polling them itself, so a tier-poll thread locked out here loses
        # nothing; it simply skips rounds until the reset completes.
        with self._manager_locked():
            self._reset_cache(core_block_ids)

    def _reset_cache(
        self, core_block_ids: Callable[[ReqId], tuple[list[int], ...]] | None
    ) -> None:
        # Flush all in-flight jobs
        self._current_batch_jobs_to_flush.update(self._job_statuses.keys())

        for req_id, status in list(self._req_status.items()):
            if status.req.is_finished():
                if not status.finished_signaled:
                    self._report_request_keys(status)
                    self.manager.on_request_finished(status.make_req_context())
                self._remove_request(req_id)

        # Reset offloading manager cache, reserving chunks of in-flight jobs
        # until workers report them.
        flushed_keys = [key for job in self._job_statuses.values() for key in job.keys]
        reset_id = self._next_reset_id
        self._next_reset_id += 1
        self.manager.reset_cache(flushed_keys, reset_id=reset_id)

        for req_id, status in self._req_status.items():
            status.transfer_jobs.clear()
            # The reset evicts every stored chunk, including the ones this
            # admission's lookup had confirmed.
            status.num_offload_hit_tokens = 0
            status.partial_tail_boundary = None
            status.committed_plan = None
            # The ON_COMPUTE store handler restarts from chunk 0 below.
            # In groups that free running blocks, blocks before its progress may
            # have been freed and reused without being zeroed, so take the
            # scheduler's ids.
            if self._running_freed_groups:
                # reset_cache checked the binding before anything was reset.
                assert core_block_ids is not None
                core_ids = core_block_ids(req_id)
                for config_group_idx in self._running_freed_groups:
                    group_config = self.config.kv_group_configs[config_group_idx]
                    ids = core_ids[group_config.group_idx]
                    block_ids = status.group_states[config_group_idx].block_ids
                    block_ids[:] = [
                        ids[j] if j < len(ids) else 0 for j in range(len(block_ids))
                    ]

        # Discard jobs and save job_counter to be able to discard worker responses
        self._stale_job_threshold = self._job_counter
        if self._job_statuses:
            fence = _ResetFence(
                reset_id=reset_id,
                pending_jobs=len(self._job_statuses),
                since=time.monotonic(),
            )
            for job_id, job in self._job_statuses.items():
                self._reset_fence[job_id] = _FlushedResetJob(fence, job)
                if job.fatal:
                    fence.fatal_keys.update(job.keys)
            logger.info(
                "KV offloading: waiting for workers to report %d jobs "
                "flushed by the cache reset",
                fence.pending_jobs,
            )
        elif not self._reset_fence:
            self.manager.on_reset_flushed(reset_id=reset_id)
        self._job_statuses.clear()
        self._block_id_to_pending_jobs.clear()
        self._transfers_since_pass = False
        self._draining_req_ids = frozenset()
        for handler in self._store_handlers.values():
            handler.reset()

        # The manager pool is empty; pending event payloads and announced
        # reference counts are stale.
        self._events_tracker.reset()

        # Note: _current_batch_jobs_to_flush is intentionally NOT cleared.
        # The load flush IDs collected above must be delivered to workers.
        if self._chunks_being_loaded is not None:
            self._chunks_being_loaded.clear()

        # The reset can end the manager's pending work, e.g. by draining the
        # cascades in flight, so refresh the flag has_pending_push_work() reads.
        self._manager_results.add(self.manager.on_step_end(StepEndContext()))

    def shutdown(self) -> None:
        self.manager.shutdown()
