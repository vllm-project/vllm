# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Abstract interfaces and data types for the secondary tiering layer."""

import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np

from vllm.v1.kv_offload.base import (
    ConfigInfoMapping,
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadingMetricMetadata,
    OffloadKey,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    SharingScope,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.tiering.backpressure import (
    BackpressureDetector,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
        OffloadingConnectorStats,
    )
    from vllm.v1.kv_offload.base import OffloadingSpec


# Type alias for job IDs used in async transfer tracking.
JobId = int

TIER_LABEL = "tier"


@dataclass(slots=True)
class SecondaryTierRequestContext(RequestOffloadingContext):
    """Per-request offloading preferences of a secondary tier."""

    # Whether newly stored primary chunks are cascaded to this tier.
    receives_stores: bool = True


class TieringOffloadingMetrics:
    """Metric names for TieringOffloadingManager."""

    LOOKUP_SYNC_DELAY = "vllm:kv_offload_tiering_lookup_sync_delay_seconds"
    LOOKUP_SYNC_TIME = "vllm:kv_offload_tiering_lookup_sync_time_seconds"
    LOOKUP_KEYS_QUERIED = "vllm:kv_offload_tiering_lookup_keys_queried"
    LOOKUP_ASYNC_DELAY = "vllm:kv_offload_tiering_lookup_async_delay_seconds"
    READ_BYTES = "vllm:kv_offload_tiering_read_bytes"
    READ_TIME = "vllm:kv_offload_tiering_read_time"
    WRITE_BYTES = "vllm:kv_offload_tiering_write_bytes"
    WRITE_TIME = "vllm:kv_offload_tiering_write_time"
    PROMOTION_JOB_FAILURES = "vllm:kv_offload_tiering_promotion_job_failures"
    CASCADE_JOB_FAILURES = "vllm:kv_offload_tiering_cascade_job_failures"
    CHUNK_QUERIES = "vllm:kv_offload_tiering_chunk_queries"
    CHUNK_HITS = "vllm:kv_offload_tiering_chunk_hits"
    PRIMARY_WRITE_USAGE_PERC = "vllm:kv_offload_tiering_primary_write_usage_perc"
    PRIMARY_READ_USAGE_PERC = "vllm:kv_offload_tiering_primary_read_usage_perc"
    PROMOTION_ALLOCATION_FAILURES = (
        "vllm:kv_offload_tiering_promotion_allocation_failures"
    )
    ACTIVE_PROMOTION_JOBS = "vllm:kv_offload_tiering_active_promotion_jobs"
    ACTIVE_CASCADE_JOBS = "vllm:kv_offload_tiering_active_cascade_jobs"
    BACKPRESSURE_STORE_LATENCY_EMA = (
        "vllm:kv_offload_tiering_backpressure_store_latency_ema"
    )
    BACKPRESSURE_STORES_DROPPED = "vllm:kv_offload_tiering_backpressure_stores_dropped"
    BACKPRESSURE_BLOCKS_DROPPED = "vllm:kv_offload_tiering_backpressure_blocks_dropped"
    PROMOTION_LATENCY = "vllm:kv_offload_tiering_promotion_latency_seconds"
    DEFERRED_RELEASE_CHUNKS = "vllm:kv_offload_tiering_deferred_release_chunks"
    DEFERRED_RELEASE_HOLD = "vllm:kv_offload_tiering_deferred_release_hold_seconds"
    TIER_READY = "vllm:kv_offload_tiering_tier_ready"


class TransferJob(ABC):
    """Handle to an async transfer between the primary tier and a secondary
    tier.
    """

    def __init__(
        self,
        job_id: JobId,
        req_context: ReqContext,
        is_promotion: bool,
        positions: Mapping[OffloadKey, int],
    ):
        self.job_id = job_id
        self.req_context = req_context
        self.is_promotion = is_promotion
        # End-token positions may include extra keys or omit some job keys.
        # Look up each of the job's keys with positions.get(key).
        self.positions = positions
        self.submit_time = time.monotonic()

    @abstractmethod
    def materialize(self) -> bool:
        """Materialize transfer keys and chunk-ids for this TransferJob.

        materialize() may only be called once and only by the tiers, when
        they wish to access the keys and chunk_ids for this TransferJob.

        Callers not running under the manager lock should take the manager lock.
        (for an example look at fs/manager.py)

        Returns:
            True if the job is materialized after the call (acquisition
            succeeded, or the job was materialized at construction); False
            if acquisition failed, in which case keys/chunk_ids stay
            unavailable (they raise ValueError).

        """

    @property
    @abstractmethod
    def keys(self) -> Collection[OffloadKey]:
        """Transfer keys. Raise ValueError if not materialized."""
        pass

    @property
    @abstractmethod
    def chunk_ids(self) -> np.ndarray:
        """Transfer chunk_ids. Raise ValueError if not materialized."""
        pass


class ClaimResult(NamedTuple):
    """Outcome of `ParentManager.claim_hits()` over a set of keys.

    A claim pins the chunks it can serve and reports the rest, so a caller
    never has to retry a rejected key on its own.

    Attributes:
        job: The transfer job covering the keys pinned by this claim, or None if
            no key could be pinned.
        pending_keys: Keys that are present but not yet readable, or whose
            asynchronous lookup has not converged. The caller keeps waiting
            for these and claims them once readable.
        missing_keys: Keys that are absent, or that would need a promotion the
            claim is not allowed to start.
        rejected_keys: Keys that are present but could not be promoted now,
            e.g. because the primary tier had no room.

    """

    job: TransferJob | None
    pending_keys: list[OffloadKey]
    missing_keys: list[OffloadKey]
    rejected_keys: list[OffloadKey]


@dataclass(slots=True)
class JobResult:
    """Result of an async transfer job."""

    job_id: JobId
    # True if all keys succeeded; False if all or some failed.
    success: bool
    # Only applicable to promotion jobs. On partial failure, identifies the
    # keys that were successfully loaded. None means all keys share the fate
    # indicated by `success`. Must be a subset of the job's original keys.
    successful_keys: Collection[OffloadKey] | None = None
    # Transfer seconds the tier measured; None when not measured.
    transfer_time: float | None = None
    transfer_bytes: int | None = None
    # `time.monotonic()` when the job finished; None means when it was polled.
    finished_at: float | None = None
    # Only applicable to failed promotion jobs. Set when the tier's I/O may
    # still write into the primary chunks of the failed keys: the manager fails
    # those keys now but defers releasing their chunks to the free pool until
    # the tier sets the event. The tier may set it from any thread, once its
    # I/O can no longer touch those chunks; the manager applies the release on
    # its own polling path.
    deferred_release: threading.Event | None = None


@dataclass(frozen=True)
class ParentContext:
    """Handles into the composing manager, shared by all its secondary tiers."""

    # Held while calling back into the parent, e.g. when a tier worker thread
    # materializes a promotion's deferred CPU allocation.
    lock: threading.Lock
    # The primary tier's KV buffer.
    kv_view: memoryview


class ParentManager(ABC):
    """Interface for secondary tiers to call back into the tiering manager.

    Passed to secondary tiers via serve_external_requests() each step.
    The _SecondaryTierFacingParent wrapper implements this, automatically
    excluding the calling tier from fan-out operations.

    Required call sequence for each remote request:
        1. on_new_request(req_context)  — set up per-request state
        2. lookup(keys, req_context) — check chunk availability, one result
           per key
        3. claim_hits(keys, req_context) — claim chunks and get a job
        4. on_request_finished(req_context) — clean up per-request state

    Steps 2-3 may be interleaved. Step 4 must be called even if no
    chunks were found, to avoid leaking async lookup state (e.g. in
    the fs tier's AsyncLookupManager). `lookup()` never promotes, so a
    caller that wants a secondary copy promoted claims it through
    `claim_hits()`.
    """

    @abstractmethod
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext: ...

    @abstractmethod
    def lookup(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
    ) -> Sequence[LookupResult]:
        """Check which of `keys` this manager holds, one result per key.

        Args:
            keys: the keys to look up.
            req_context: per-request context.

        Returns:
            One result per key, in order.

        """
        ...

    @abstractmethod
    def claim_hits(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        promote: bool = True,
    ) -> ClaimResult:
        """Claim chunks in the primary tier for a peer transfer.

        `HIT` keys are pinned and included in the job. `HIT_PENDING` keys are
        reported pending. With `promote`, a key held only by a secondary tier
        is queued for promotion and reported pending (its primary slot is
        claimed when the promotion materializes), or rejected when the primary
        tier has no room for it; without `promote`, such a key is missing. A
        `RETRY` key is reported pending for a later claim.

        A caller does not claim again a key its earlier claim still pins.

        Args:
            keys: Chunks to claim.
            req_context: Per-request context.
            promote: Whether a secondary-only key may be promoted.

        Returns:
            The job pinning the claimed keys (None if nothing was pinned),
            and the keys reported pending, missing and rejected.

        """
        ...

    @abstractmethod
    def is_landing(self, key: OffloadKey, req_context: ReqContext) -> bool:
        """Whether `key` is on its way into the primary tier: a promotion of
        it is queued or running, or a write into the primary is in flight. A
        `HIT_PENDING` key that is not landing needs another claim."""
        ...

    @abstractmethod
    def on_request_finished(self, req_context: ReqContext) -> None: ...

    @abstractmethod
    def on_demand(self, keys: Collection[OffloadKey], at: float) -> None:
        """A consumer demanded these keys at local monotonic time `at`.

        Call it while the keys are pinned: when the demand arrives, or from
        report_demand().
        """

    @abstractmethod
    def refresh_request(self, req_id: str) -> None:
        """Enqueue a refresh request for this request.

        Called under the manager's lock. Enqueue-only: it runs no connector
        code on the caller's thread; the manager decides when to ask the
        connector to refresh the lookup.
        """


class SecondaryTierManager(ABC):
    """Abstract interface for managing a single non-primary offloading tier.

    Secondary tiers cannot directly access GPU memory. All data transfers
    must go through the CPU (primary) tier:
      - Store: GPU → CPU (primary) → secondary  (cascade)
      - Load:  secondary → CPU (primary) → GPU  (promotion)

    IMPORTANT: All methods run in the Scheduler process and must be
    lightweight and non-blocking. submit_load() and submit_store() submit
    async jobs; get_finished_jobs() polls for completion.

    Methods are called under the tiering manager's lock, so they are never
    entered concurrently -- but not always from the same thread. A tier that
    sets tolerates_off_thread_polling is also serviced from the manager's
    tier-poll thread, and any tier can be reached from there via
    ParentManager fan-out. Keep per-thread assumptions out of tier state.
    """

    medium: ClassVar[Medium | None] = None
    # Cache tier reported for hits served from this tier. Derived from
    # ``medium`` unless a subclass sets it; ``None`` medium means unknown.
    cache_hit_source: ClassVar[CacheHitSource] = CacheHitSource.EXTERNAL_UNSPECIFIED

    # Opt-in tiers must defer primary-memory access until workers finish pinning.
    allows_deferred_primary: ClassVar[bool] = False

    # Whether peers can fetch chunks directly from this tier's primary cache.
    serves_primary_tier_to_peers: ClassVar[bool] = False

    def start_background_init(self) -> None:
        """Start deferred registration after all CPU workers finish pinning."""
        return

    def is_ready(self) -> bool:
        return True

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if "cache_hit_source" not in cls.__dict__ and cls.medium is not None:
            cls.cache_hit_source = {
                Medium.CPU: CacheHitSource.HOST,
                Medium.STORAGE: CacheHitSource.DISK,
            }[cls.medium]

    # Whether the tiering manager may also service this tier from its
    # tier-poll thread, between engine steps, rather than only from
    # on_schedule_end(). That thread calls both get_finished_jobs() and
    # serve_external_requests(); see poll_tiers(). Set it on a tier that
    # answers a counterpart the engine does not drive -- a remote peer, say --
    # whose requests would otherwise wait for a step boundary. Overriding
    # serve_external_requests() alone does not opt in: setting this asserts
    # the tier tolerates those calls off the scheduler thread.
    tolerates_off_thread_polling: ClassVar[bool] = False

    # Direction(s) in which this tier may transfer data. The default keeps an
    # instance built without __init__ (a stub, a test double) readable as
    # readwrite instead of raising; __init__ overrides it from config.
    access_mode: OffloadAccessMode = OffloadAccessMode.READWRITE
    # None when the tier emits no events, also for an instance without __init__.
    events: list[OffloadingEvent] | None = None
    sharing_scope: SharingScope | None = None

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        parent_ctx: "ParentContext",
        tier_type: str,
        backpressure_detector: BackpressureDetector | None = None,
        access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,
        enable_kv_events: bool = False,
        locality: Locality | str | None = None,
        sharing_scope: SharingScope | None = None,
    ) -> None:
        """Args:
        offloading_spec: Offloading configuration.
        parent_ctx: Handles into the composing TieringOffloadingManager.
        tier_type: Tier type identifier, set by SecondaryTierFactory
            from the registered tier type.
        backpressure_detector: Optional `BackpressureDetector`.
        access_mode: Direction(s) in which this tier may transfer data. The
            tiering manager skips stores to a tier whose access_mode cannot
            write, and lookups of a tier whose access_mode cannot read.
        enable_kv_events: Emit BlockStored KV events for blocks
            successfully stored to this tier.
        locality: Whether this tier's storage is LOCAL or REMOTE relative
            to the publishing vLLM instance.
        sharing_scope: Resource sharing contract. Use `instance`, `shared`, or
            `None` for unknown.

        """
        self._offloading_spec = offloading_spec
        self._primary_kv_view: memoryview = parent_ctx.kv_view
        assert self._primary_kv_view.strides is not None, (
            "primary_kv_view.strides cannot be None"
        )
        self._block_size_bytes: int = self._primary_kv_view.strides[0]
        self.tier_type = tier_type
        self.locality = Locality(locality) if locality is not None else None
        if sharing_scope is not None and sharing_scope not in ("instance", "shared"):
            raise ValueError("sharing_scope must be instance, shared, or None")
        self.sharing_scope = sharing_scope
        if enable_kv_events:
            assert self.medium is not None
            self.events = []
        self._bp_detector = backpressure_detector
        self.access_mode: OffloadAccessMode = OffloadAccessMode.from_config(access_mode)
        # Held while calling back into the manager, e.g. when a tier worker
        # thread materializes a promotion's deferred CPU allocation.
        self.manager_lock: threading.Lock = parent_ctx.lock

    @property
    def block_size_bytes(self) -> int:
        return self._block_size_bytes

    @property
    def bp_detector(self) -> BackpressureDetector | None:
        return self._bp_detector

    @abstractmethod
    def lookup(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
    ) -> Sequence[LookupResult]:
        """Check which of `keys` exist in this secondary tier.

        Args:
            keys: Offload keys to look up.
            req_context: per-request context (e.g. kv_transfer_params).

        May run on the tier-poll thread under the manager's lock; it must not
        block.

        Returns:
            One result per key, in order: HIT if the chunk is present and
            ready, HIT_PENDING if it is present but not yet readable, MISS if
            not found, or RETRY if the lookup has not converged (retry later).

        """
        pass

    @abstractmethod
    def submit_store(self, job_metadata: TransferJob) -> None:
        """Submit an async job to store chunks from the primary tier to this
        secondary tier.

        This method must be lightweight and non-blocking: allocate metadata
        and submit the transfer, but do NOT perform the data copy on the
        calling thread.

        Preconditions (guaranteed by the framework):
          - the job's chunk_ids (see `TransferJob.materialize()`) are valid
            primary-tier slots, pinned (ref-counted) for the duration of the
            transfer.

        The implementation is responsible for:
          1. Filtering out chunks already present in this tier
          2. Evicting chunks if capacity is needed
          3. Allocating space in this tier
          4. Submitting the async transfer (read from primary via chunk_ids)

        Report completion via `get_finished_jobs()`.

        A store that cannot be submitted is reported as a failed `JobResult`,
        not raised.

        Args:
            job_metadata: Job metadata including job_id, keys, and chunk_ids
                          identifying the primary-tier slots to read from.

        """
        pass

    @abstractmethod
    def submit_load(self, job_metadata: TransferJob) -> None:
        """Submit an async job to load chunks from this secondary tier to the
        primary tier.

        This method must be lightweight and non-blocking: mark chunks as
        in-flight and submit the transfer, but do NOT perform the data copy
        on the calling thread.

        Preconditions (guaranteed by the framework):
          - The job's chunk_ids are not allocated by the caller.
            Implementations must call job_metadata.materialize() to
            materialize the keys and chunk_ids. materialize() may fail
            (primary allocation failure), in which case no transfer happens
            and the tier must report success.

        The implementation must copy data from this tier into the
        primary-tier slots identified by `chunk_ids`.

        Report completion via `get_finished_jobs()`.

        If this method raises, it must not retain the job or write into the
        materialized primary slots: the framework fails the primary write and
        releases those slots.

        Args:
            job_metadata: Job metadata including job_id, keys, and chunk_ids
                          identifying the primary-tier slots to write into.

        """
        pass

    @abstractmethod
    def get_finished_jobs(self) -> Iterable[JobResult]:
        """Return all jobs (loads and stores) that completed since the last call.

        The framework uses these results to release resources and finalize
        transfers.

        Returns:
            Iterable of JobResult objects for jobs finished since the
            last call.

        """
        pass

    def has_pending_work(self) -> bool:
        """Whether this tier needs the engine to keep stepping.

        While True, on_schedule_end() and get_finished_jobs() continue
        to be called even when no requests are scheduled.
        """
        return False

    def take_events(self) -> Iterable[OffloadingEvent]:
        """Take KV events for storage state owned by this tier."""
        if self.events is None:
            return ()
        events, self.events = self.events, []
        return events

    def _add_stored_event(
        self,
        keys: Collection[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
    ) -> None:
        if self.events is not None and keys:
            assert self.medium is not None
            self.events.append(
                OffloadingEvent.stored(
                    keys,
                    [positions.get(key) for key in keys],
                    req_context,
                    self.medium,
                    self.locality,
                    sharing_scope=self.sharing_scope,
                )
            )

    def on_new_request(self, req_context: ReqContext) -> SecondaryTierRequestContext:
        """Called when a new request is first seen by the scheduler.

        Returns a SecondaryTierRequestContext expressing this tier's preference
        for how chunks should be offloaded for this request.

        Args:
            req_context: Per-request context.

        """
        return SecondaryTierRequestContext()

    def on_request_keys(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> None:
        """Called with the keys a request gained since the previous report,
        including keys that no job of this tier transfers.

        See OffloadingManager.on_request_keys().
        """
        return

    def on_request_finished(self, req_context: ReqContext) -> None:
        """Called when a request has finished.

        By the time this is called, all per-request calls for this request
        (submit_store, submit_load) have already been issued, and none
        will follow. Note this does NOT imply the tier's transfers have
        completed: jobs already submitted may still be in flight and will
        report via get_finished_jobs(). This is the right place to release
        per-request bookkeeping.

        Args:
            req_context: per-request context.

        """
        return

    def report_demand(self, parent: ParentManager) -> None:
        """Report demand seen outside serve_external_requests() to the parent.

        Called after get_finished_jobs() and before the primary pins of the
        finished jobs are released, so a demanded chunk is still cached.
        """
        return

    def serve_external_requests(self, parent: ParentManager) -> None:
        """Process remotely-originated requests using the parent manager.

        Called once per scheduler step, BEFORE _flush_pending_promotions(), and
        additionally once per tier-poll round for tiers that set
        tolerates_off_thread_polling. The _flush_pending_promotions() ordering
        holds only for the per-step call: a promotion this method initiates from
        a tier-poll round is submitted at the next on_schedule_end().

        The parent handle is valid only for the duration of this call, and the
        caller holds the manager lock throughout it -- so a lookup() HIT taken
        here stays valid until this call pins it. An implementation must not
        release that lock partway through.

        Tiers that don't serve external requests leave this as a no-op. A tier
        that overrides it without setting tolerates_off_thread_polling is served
        once per step only.
        """
        return

    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        """Called once at the end of each scheduler step.

        Args:
            context: Per-step context from the scheduler.

        """
        return

    @abstractmethod
    def drain_jobs(self) -> None:
        """Block until every submitted load/store job has completed or failed.

        After this returns, no tier I/O is touching the primary memoryview,
        and every submitted job's result is available from `get_finished_jobs()`
        (yielded by a prior call or queued for the next one). Used by
        `TieringOffloadingManager.reset_cache` to release primary slots
        without racing with in-flight transfers.

        Implementations must not abort a mid-flight transfer: a partial copy
        would corrupt either the primary memoryview or the secondary backing
        store. Queued (not-yet-started) transfers may be cancelled, but their
        failure result must still appear in `get_finished_jobs()`.

        Likewise, every `JobResult.deferred_release` event must be set
        before this returns, so the tier must bound how long it can defer a
        release.
        """
        pass

    def shutdown(self) -> None:
        """Release resources held by this tier (threads, connections, etc.)."""
        return

    @classmethod
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, OffloadingMetricMetadata]:
        """Return Prometheus metric definitions emitted by this tier.

        TieringOffloadingSpec adds TIER_LABEL as the first label name of each
        metric, so a tier must not declare it.
        """
        return {}

    def get_stats(self) -> "OffloadingConnectorStats | None":
        """Return and reset metric observations collected by this tier.

        TieringOffloadingManager adds the TIER_LABEL value as the first label
        value of each observation.
        """
        return None

    @classmethod
    def config_info_keys(cls, tier_config: dict[str, Any]) -> tuple[str, ...]:
        """Return the info metric label names of this tier.

        TieringOffloadingSpec merges the names of all tiers and adds
        TIER_LABEL, so a tier must not declare it. See ConfigInfo.

        Args:
            tier_config: Configuration dict of this tier.

        """
        return ()

    def config_info(self) -> ConfigInfoMapping:
        """Return the info metric labels of this tier, for its one series.

        TieringOffloadingManager adds TIER_LABEL. See ConfigInfo.
        """
        return {}
