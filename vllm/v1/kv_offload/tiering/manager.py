# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TieringOffloadingManager: Multi-tier KV cache offloading orchestrator.

This manager coordinates between a CPU primary tier (with direct GPU access)
and zero or more secondary tiers (Storage, Network, etc.) to provide
hierarchical KV cache offloading.

Key Design Principles:
1. When a chunk is stored to the primary tier, cascade it to secondary tiers
   that accept stores for the request
2. Primary tier is the gateway — Secondary tiers cannot access GPU memory
   directly; all data flows through the CPU primary tier
3. Staged promotion — Chunks in secondary tiers must be promoted to the
   primary tier before GPU can access them
4. Transparent retry mechanism — Return None from lookup() to signal
   "data is being promoted, try later"
5. ref_cnt as eviction protection — primary.prepare_read() increments ref_cnt,
   protecting chunks from eviction until complete_read() is called
"""

import functools
import math
import threading
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum, auto
from itertools import chain
from typing import Any, NamedTuple

import numpy as np
from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    CommittedHits,
    ConfigInfoMapping,
    LoadStoreSpec,
    LookupResult,
    OffloadingEvent,
    OffloadingManager,
    OffloadingParent,
    OffloadKey,
    OffloadPolicy,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
    StepEndContext,
    StepResult,
    StoreTrigger,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager, key_positions
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.stats import OffloadingStats
from vllm.v1.kv_offload.tiering.base import (
    TIER_LABEL,
    ClaimResult,
    JobId,
    JobResult,
    ParentManager,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.metrics import TieringMetricsTracker, TierLabel
from vllm.v1.metrics.cache_hit_source import CacheHitSource

logger = init_logger(__name__)


# Default pause between tier-poll rounds; the user-facing default of the
# ``tier_poll_interval_s`` extra-config key. A round is a non-blocking sweep, so
# this sets how long a peer's request can sit unserved; 1 ms is three orders of
# magnitude below the model step it hides, and matches the pause the p2p tier's
# own drain loops and EngineCoreProc's GIL-yield sleep already use.
DEFAULT_TIER_POLL_INTERVAL_S = 0.001
# How long a round waits for the manager lock before giving up and retrying.
# Bounded so the thread stays responsive to shutdown even if a caller holds the
# lock for a long time, or leaked it.
_TIER_POLL_LOCK_TIMEOUT_S = 1.0
# Warn after this much continuous failure to acquire the lock. Above the 5 s
# warning drain_jobs() emits, so a slow reset_cache() does not warn twice.
_TIER_POLL_STALL_WARN_S = 30.0
# Back off after this much continuous failure (time, not rounds, so a brief
# fault doesn't trip it). Never exit: an idle engine would leave peers unserved.
_TIER_POLL_BACK_OFF_AFTER_S = 30.0
# Minimum wait between rounds while backing off.
_TIER_POLL_BACKOFF_S = 1.0
# Minimum spacing between failure logs.
_TIER_POLL_ERROR_LOG_INTERVAL_S = 30.0
# How long shutdown() waits for the thread to finish its round.
_TIER_POLL_JOIN_TIMEOUT_S = 5.0
# Bounded per-tier queue of requests with read-paused cascade stores awaiting retry.
_MAX_PAUSED_CASCADES_PER_TIER = 64
# Anti-starvation cap: maximum continuous store pause as a multiple of
# secondary_store_pause_after_read_s before paused cascades flush under steady reads.
_SECONDARY_STORE_MAX_PAUSE_FACTOR = 2.0


@dataclass(slots=True)
class PendingPromotion:
    """Accumulator for chunks awaiting submit_load() for one (tier, request)."""

    req_context: ReqContext
    keys: list[OffloadKey] = field(default_factory=list)
    positions: dict[OffloadKey, int] = field(default_factory=dict)
    # The submitted jobs of this attempt, shared by the request's tiers.
    attempt: list["TieringTransferJob"] = field(default_factory=list)


class _PendingCommit(NamedTuple):
    keys: tuple[OffloadKey, ...]
    unlanded: tuple[OffloadKey, ...]
    invalidation_epoch: int


@dataclass(slots=True)
class RequestState:
    # Context from the request's latest manager call, forwarded on the calls
    # the manager makes for it later (cascades, plan pins, finalization).
    req_context: ReqContext
    pending_primary_store_keys: int = 0
    is_finished: bool = False
    request_level_tiers: set[int] | None = None
    skip_cascade_tiers: set[int] | None = None
    pending_cascade_keys: list[OffloadKey] = field(default_factory=list)
    pending_cascade_positions: dict[OffloadKey, int] = field(default_factory=dict)
    # Committed plan's key -> source map, populated only by commit_hits().
    plan_sources: dict[OffloadKey, CacheHitSource] = field(default_factory=dict)
    # Pins held on readable chunks of the committed plan: taken by the commit,
    # or by its promotion as it claims primary slots, and as each key lands.
    commit_pins: set[OffloadKey] = field(default_factory=set)
    pending_commit: _PendingCommit | None = None

    # Promotion jobs submitted on account of this request.
    promotion_job_ids: set[JobId] = field(default_factory=set)
    # Attempts to promote that are not settled yet, each with its submitted jobs.
    promotion_attempts: list[list["TieringTransferJob"]] = field(default_factory=list)
    # Settled attempts in a row that got no primary slots. A preemption and a
    # cache reset start the count again.
    num_lost_attempts: int = 0

    # Per-request latched skip decisions for cost-aware recompute-vs-load gating.
    skip_lookup_tiers: set[int] | None = None
    # Secondary tiers whose promotion was rejected by commit_hits (blocks both
    # further lookups and _locate during _plan_largest_load bisection without
    # discarding earlier gap-filling hits when a later tail skips lookup).
    skip_promo_tiers: set[int] | None = None
    # Secondary tiers whose matched promotion passed the crossover this step,
    # keeping _plan_largest_load bisection monotonic across capacity/tier splits.
    admitted_promo_tiers_this_step: set[int] | None = None
    # Per-tier contiguous prefix keys resolved by primary or earlier tiers.
    resolved_keys_before_tier: dict[int, set[OffloadKey]] | None = None
    # Per-tier total keys resolved by primary or earlier tiers (including past gaps).
    all_resolved_keys_before_tier: dict[int, set[OffloadKey]] | None = None
    # Per-tier first RETRY timestamp for live async lookup latency EMA.
    lookup_retry_since: dict[int, float] | None = None

    def restart_promotion_attempts(self) -> None:
        """Start the count of lost attempts again, without those still open."""
        self.promotion_attempts.clear()
        self.num_lost_attempts = 0


PrimaryAllocFn = Callable[
    [Collection[OffloadKey], Mapping[OffloadKey, int], ReqContext],
    tuple[list[OffloadKey], np.ndarray] | None,
]


class JobKind(Enum):
    """What a tiering transfer job does with its chunks."""

    PROMOTION = auto()
    """Load chunks from a secondary tier into the primary tier."""

    STORE = auto()
    """Store primary chunks to a secondary tier."""

    SERVE = auto()
    """Pin primary chunks that a secondary tier serves, e.g. to a peer."""


class TieringTransferJob(TransferJob):
    """TransferJob whose keys/chunk_ids are memoized in `_keys_chunks`.

    A promotion job passes `alloc_fn` and materializes lazily, on the
    tier's first access, by claiming primary slots through it. A store
    or serve job passes `chunk_ids` instead and is materialized at
    construction.
    `_keys_chunks is None` means the claim has not been materialized yet.
    """

    def __init__(
        self,
        job_id: JobId,
        req_context: ReqContext,
        keys: Collection[OffloadKey],
        kind: JobKind,
        alloc_fn: PrimaryAllocFn | None = None,
        chunk_ids: np.ndarray | None = None,
        positions: Mapping[OffloadKey, int] | None = None,
    ):
        super().__init__(
            job_id,
            req_context,
            is_promotion=kind is JobKind.PROMOTION,
            positions={} if positions is None else positions,
        )
        self.kind = kind
        self.requested_keys = keys
        self._alloc_fn = alloc_fn
        self._is_alloc_failed = False
        self._is_cancelled = False
        self._keys_chunks: tuple[Collection[OffloadKey], np.ndarray] | None = None

        if self.is_promotion:
            assert alloc_fn is not None and chunk_ids is None, (
                "Promotion jobs materialize lazily"
            )
        else:
            # Materialized at construction
            assert chunk_ids is not None and alloc_fn is None, (
                "Store and serve jobs must materialize at construction"
            )
            assert len(chunk_ids) == len(keys), "Mismatch between chunk IDs and keys"
            self._keys_chunks = (keys, chunk_ids)

    def is_materialized(self) -> bool:
        return self._keys_chunks is not None

    def maybe_cancel(self) -> bool:
        """Cancel if not already materialized. Cancellation denies job
        materialization. Run under manager lock.
        """
        if self._is_cancelled or self.is_materialized():
            return False
        self._is_cancelled = True
        return True

    def materialize(self) -> bool:
        if not self.is_promotion:
            # Store and serve jobs materialize at construction
            return True

        if self.is_cancelled:
            return False

        assert self._keys_chunks is None and not self._is_alloc_failed, (
            f"TransferJob {self.job_id} materialized more than once"
        )
        assert self._alloc_fn is not None
        alloc = self._alloc_fn(self.requested_keys, self.positions, self.req_context)
        if alloc is None:
            self._is_alloc_failed = True
            return False
        self._keys_chunks = alloc
        return True

    @property
    def is_cancelled(self) -> bool:
        return self._is_cancelled

    @property
    def is_pending_alloc(self) -> bool:
        return (
            self.is_promotion
            and not self.is_materialized()
            and not self.is_cancelled
            and not self._is_alloc_failed
        )

    @property
    def keys(self) -> Collection[OffloadKey]:
        if self._keys_chunks is None:
            raise ValueError("TransferJob not materialized; call materialize() first")
        return self._keys_chunks[0]

    @property
    def chunk_ids(self) -> np.ndarray:
        if self._keys_chunks is None:
            raise ValueError("TransferJob not materialized; call materialize() first")
        return self._keys_chunks[1]


class JobMetadata(NamedTuple):
    transfer_job: TieringTransferJob
    tier_idx: int


class _DeferredRelease(NamedTuple):
    event: threading.Event
    tier_idx: int
    chunk_ids: list[int]
    deferred_at: float


class CPUPrimaryTierOffloadingManager(CPUOffloadingManager):
    """CPUOffloadingManager with a primary/secondary transfer interface.

    The inherited prepare_store/complete_store/prepare_load/complete_load are the
    GPU-facing operations. These aliases expose the same operations
    from the secondary tier perspective, where read/write refers to secondary
    accessing primary. This avoids confusion when reading TieringOffloadingManager
    code (e.g. calling prepare_load inside a cascade/store path would be misleading).
    """

    def __init__(
        self,
        num_chunks: int,
        mmap_region: SharedOffloadRegion | None,
        **cpu_manager_kwargs: Any,
    ):
        super().__init__(num_chunks=num_chunks, **cpu_manager_kwargs)
        self._mmap_region = mmap_region
        # read/write is for CPU<->secondary transfers,
        # load/store is for CPU<->GPU transfers.
        # These aliases avoid calling prepare_load inside a store path.
        self.complete_read = self.complete_load
        # Chunks of failed writes the writer may still be filling; their
        # release to the free pool is deferred until release_deferred_write().
        self._deferred_release_chunk_ids: set[int] = set()

        self._kv_memoryview = (
            mmap_region.create_kv_memoryview()
            if mmap_region is not None
            else memoryview(b"")
        )

    def prepare_write(
        self,
        keys: Collection[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
        *,
        extra_protected: Iterable[OffloadKey] = (),
    ) -> PrepareStoreOutput | None:
        """Prepare a secondary-to-primary write. It has no store trigger.

        Positions may be empty, e.g. for a peer's claim. Eviction spares the
        keys in `extra_protected`, unless the write would fail without them.
        """
        return self._prepare_store(
            keys, positions, req_context, extra_protected=extra_protected
        )

    def complete_write(
        self,
        keys: Collection[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
        success: bool = True,
    ) -> None:
        """Complete a secondary-to-primary write."""
        event_positions = (
            [positions.get(key) for key in keys]
            if self.events is not None and success
            else None
        )
        self._complete_store(keys, event_positions, req_context, success)

    def prepare_read(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> LoadStoreSpec:
        """Pin chunks without recording a request access: for a
        CPU-to-secondary transfer, or to hold a committed plan until its load.

        Cascade reads and commit pins are implementation details of tiering,
        not request accesses, so they must not alter request-scoped recency.
        """
        chunks = self._get_ready_chunks(keys)
        for key, chunk in zip(keys, chunks):
            self._pin(key, chunk)
        return self._get_load_store_spec(keys, chunks)

    def defer_write_release(self, keys: Collection[OffloadKey]) -> list[int]:
        """Fail pending writes like `complete_write(False)`, deferring the release.

        The keys leave the cache (lookups miss and a later store allocates a
        fresh chunk), while the chunks stay counted as write-pending and out
        of the free pool. Returns the deferred chunk ids, to be passed to
        `release_deferred_write` once the writer can no longer touch them.
        """
        chunk_ids: list[int] = []
        for key in keys:
            chunk = self._policy.get(key)
            # Every key must still be pending, or a chunk the tier may still
            # write to would go unheld.
            assert chunk is not None and not chunk.is_ready, (
                f"defer_write_release: key {key!r} is not a pending write"
            )
            self._policy.remove(key)
            self._retention.on_chunk_evicted(key)
            self._deferred_release_chunk_ids.add(chunk.chunk_id)
            chunk_ids.append(chunk.chunk_id)
        if chunk_ids and self.events is not None:
            self.events.append(
                OffloadingEvent(
                    keys=list(keys),
                    medium=self.medium,
                    removed=True,
                    metadata_only=True,
                )
            )
        return chunk_ids

    def release_deferred_write(self, chunk_ids: Iterable[int]) -> None:
        """Complete a deferred release: return the chunks to the free pool."""
        for chunk_id in chunk_ids:
            self._deferred_release_chunk_ids.remove(chunk_id)
            self._num_write_pending_chunks -= 1
            self._free_list.append(chunk_id)

    @property
    def num_deferred_release_chunks(self) -> int:
        return len(self._deferred_release_chunk_ids)

    @override
    def reset_cache(
        self, flushed_keys: Collection[OffloadKey] = (), *, reset_id: int = 0
    ) -> None:
        assert not self._deferred_release_chunk_ids, (
            "reset_cache with deferred-release chunks: a tier may still write to them"
        )
        super().reset_cache(flushed_keys, reset_id=reset_id)

    def get_kv_memoryview(self) -> memoryview:
        """Return the primary KV view, or an empty view if the scheduler has no mapping.

        A mapped view has shape (num_chunks, row_stride_bytes) and is backed by the
        SharedOffloadRegion mmap.  Secondary tiers address chunk *c* as
        `view[c]`.
        """
        return self._kv_memoryview

    @override
    def shutdown(self) -> None:
        super().shutdown()
        self._kv_memoryview.release()
        if self._mmap_region is not None:
            self._mmap_region.cleanup()


class _SecondaryTierFacingParent(ParentManager):
    """Wrapper that implements ParentManager by delegating to the
    TieringOffloadingManager with exclude_tier_idx set to the origin tier."""

    __slots__ = ("_m", "_origin_idx")

    def __init__(
        self,
        manager: "TieringOffloadingManager",
        tier_idx: int,
    ):
        self._m = manager
        self._origin_idx = tier_idx

    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return self._m.on_new_request(req_context, exclude_tier_idx=self._origin_idx)

    def lookup(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
    ) -> Sequence[LookupResult]:
        return self._m.lookup(keys, req_context, exclude_tier_idx=self._origin_idx)

    def claim_hits(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        promote: bool = True,
    ) -> ClaimResult:
        # Settle finished jobs first, as lookup does.
        self._m._maybe_process_finished_jobs()
        # A peer's claim has no positions for the keys.
        return self._m._claim(
            keys, {}, req_context, self._origin_idx, kind=JobKind.SERVE, promote=promote
        )

    def on_request_finished(self, req_context: ReqContext) -> None:
        return self._m.on_request_finished(
            req_context, exclude_tier_idx=self._origin_idx
        )

    def on_demand(self, keys: Collection[OffloadKey], at: float) -> None:
        self._m.primary_tier.on_demand(keys, at)

    def refresh_request(self, req_id: str) -> None:
        self._m._ready_lookups.add(req_id)


class TieringOffloadingManager(OffloadingManager):
    """Orchestrates multi-tier KV cache offloading.

    This manager coordinates between a CPU primary tier (with direct GPU access)
    and zero or more secondary tiers (Storage, Network, etc.) to provide
    hierarchical KV cache offloading.

    Key internal state:
      - Minimal state tracking; relies on secondary tiers to report completion
        via get_finished_jobs()
      - Secondary tiers return JobResult objects containing all necessary
        information
      - job_id_counter: monotonically increasing counter for job IDs
    """

    def __init__(
        self,
        lock: threading.Lock,
        primary_tier: CPUPrimaryTierOffloadingManager,
        secondary_tiers: list[SecondaryTierManager] | None = None,
        tier_poll_interval_s: float = DEFAULT_TIER_POLL_INTERVAL_S,
        offloading_parent: OffloadingParent | None = None,
        secondary_min_load_tokens: int = 0,
        recompute_ms_per_1k_tokens: float = 0.0,
        h2d_ms_per_1k_tokens: float = 1.2,
        secondary_latency_ema_alpha: float = 0.25,
        secondary_latency_decay_s: float = 5.0,
        secondary_store_pause_after_read_s: float = 0.0,
        group_tokens_per_chunk: Sequence[int] = (),
    ):
        """Initialize the TieringOffloadingManager.

        Args:
            lock: Manager lock, to be held when calling into this Manager's
                functions (for example by the secondary tiers).
            primary_tier: The primary tier manager (CPU-based).
            secondary_tiers: List of secondary tier managers (e.g., Storage,
                            Network). Can be None or empty list.
            tier_poll_interval_s: Pause between tier-poll rounds for
                tiers that set tolerates_off_thread_polling. Zero or negative
                disables the thread, leaving those tiers serviced once per
                engine step as before.
            offloading_parent: The layer that owns GPU access and scheduler
                state. The manager calls it at its poll safe points when a
                tier signals, through its parent handle, that an async lookup
                has resolved.
            secondary_min_load_tokens: Minimum remaining uncomputed prompt
                tokens required before probing secondary tiers. Zero disables
                the static floor.
            recompute_ms_per_1k_tokens: Estimated GPU prefill recompute time
                in milliseconds per 1k tokens for dynamic recompute-vs-load
                gating. Zero disables dynamic gating.
            h2d_ms_per_1k_tokens: Estimated CPU-to-GPU H2D copy time in
                milliseconds per 1k tokens subtracted from recompute savings.
            secondary_latency_ema_alpha: Smoothing factor for per-tier lookup
                and token-normalized promotion latency EMAs.
            secondary_latency_decay_s: Exponential decay constant in seconds
                for per-tier latency EMAs when a tier goes idle.
            secondary_store_pause_after_read_s: When positive, defer
                best-effort cascade stores to a secondary tier while promotion
                reads are active on that tier and for this many seconds after
                the last promotion completes, retrying once reads clear or
                after a 2x anti-starvation cap. Zero disables read-priority
                store pausing.
            group_tokens_per_chunk: Tokens represented by one offload chunk for
                each KV cache group index, used to normalize promotion latency
                EMAs by tokens loaded.

        """
        # Guards this manager and every tier it composes, the primary tier
        # included. A real lock because the tier-poll thread enters the
        # manager too; the primary tier has none of its own.
        self._lock = lock
        self.primary_tier: CPUPrimaryTierOffloadingManager = primary_tier
        self.secondary_tiers = secondary_tiers or []
        self._offloading_parent = offloading_parent
        # Requests whose async probes resolved and that should be re-looked-up
        # at the next safe point. Filled by ParentManager.refresh_request from
        # a tier, always under this manager's lock.
        self._ready_lookups: set[str] = set()
        # Requests already handed to the parent. A deferred parent may run
        # them after returning, so their promotions are flushed on later safe
        # points until the request finishes.
        self._issued_lookups: set[str] = set()
        # Guards against re-entering the connector through a lookup the
        # queued-work drain itself starts.
        self._processing_ready_lookups = False

        self._job_id_counter: int = 0
        # Job tracking: maps job_id to metadata for all in-flight transfers.
        # TieringTransferJob.kind tells them apart:
        #   PROMOTION: secondary → primary
        #   STORE:     primary → secondary
        #   SERVE:     primary chunks pinned for a tier to serve
        self._jobs: dict[JobId, JobMetadata] = {}
        # Finished promotions whose failed chunks await release until the tier
        # sets their JobResult.deferred_release event.
        self._deferred_releases: dict[JobId, _DeferredRelease] = {}
        primary_chunk_size = 0
        if self.secondary_tiers:
            primary_view = self.primary_tier.get_kv_memoryview()
            assert primary_view.strides is not None
            primary_chunk_size = primary_view.strides[0]
        self._metrics = TieringMetricsTracker(
            tier_types=[tier.tier_type for tier in self.secondary_tiers],
            num_primary_chunks=self.primary_tier.num_chunks,
            primary_chunk_size=primary_chunk_size,
        )

        # Pending promotion requests accumulated during lookup() calls; flushed
        # as one batched submit_load() per (tier, request) in on_schedule_end().
        # Keyed by (tier_idx, req_context.req_id) so multiple lookup() calls for
        # the same request within a step coalesce into one PendingPromotion.
        self._pending_load_submissions: dict[int, dict[str, PendingPromotion]] = {}

        # Gate for once-per-step execution of _maybe_process_finished_jobs().
        # Reset at the end of each step in on_schedule_end().
        self._processed_jobs_this_step: bool = False

        # Per-request state for prepared GPU->primary stores and finalization.
        # Secondary tiers are finalized only after pending primary stores reach
        # complete_store(), since complete_store() can still submit cascades.
        self._req_state: dict[str, RequestState] = {}

        # Cached ParentManager wrappers for each secondary tier.
        self._tier_parents: dict[SecondaryTierManager, _SecondaryTierFacingParent] = {
            tier: _SecondaryTierFacingParent(self, tier_idx)
            for tier_idx, tier in enumerate(self.secondary_tiers)
        }
        self._tier_index: dict[SecondaryTierManager, int] = {
            tier: i for i, tier in enumerate(self.secondary_tiers)
        }

        # Tiers that serve external requests, and so must also be serviced
        # between engine steps.
        self._polled_tiers: list[SecondaryTierManager] = [
            tier for tier in self.secondary_tiers if tier.tolerates_off_thread_polling
        ]
        # A refresh walks every readable tier; run it off-thread only when
        # they all tolerate that.
        self._refresh_off_thread = all(
            tier.tolerates_off_thread_polling
            for tier in self.secondary_tiers
            if tier.access_mode.can_read
        )
        self._tier_poll_interval_s = tier_poll_interval_s
        self._secondary_min_load_tokens = max(0, int(secondary_min_load_tokens))
        self._recompute_ms_per_1k_tokens = max(0.0, float(recompute_ms_per_1k_tokens))
        self._h2d_ms_per_1k_tokens = max(0.0, float(h2d_ms_per_1k_tokens))
        self._latency_ema_alpha = min(
            1.0, max(0.01, float(secondary_latency_ema_alpha))
        )
        self._latency_decay_s = max(0.5, float(secondary_latency_decay_s))
        self._group_tokens_per_chunk: tuple[int, ...] = tuple(
            max(0, int(t)) for t in group_tokens_per_chunk
        )
        n_sec = len(self.secondary_tiers)
        self._tier_lookup_ema_s: list[float] = [0.0] * n_sec
        self._tier_promo_s_per_1k_ema: list[float] = [0.0] * n_sec
        self._tier_lookup_updated_at: list[float] = [0.0] * n_sec
        self._tier_promo_updated_at: list[float] = [0.0] * n_sec
        self._secondary_store_pause_after_read_s = max(
            0.0, float(secondary_store_pause_after_read_s)
        )
        self._tier_active_promotions: list[int] = [0] * n_sec
        self._tier_last_promo_at: list[float] = [0.0] * n_sec
        self._tier_store_pause_started_at: list[float | None] = [None] * n_sec
        # Per-tier FIFO map req_id -> {key: position_or_None} for cascades
        # paused by read-priority gating (holds no primary pins).
        self._paused_cascades: list[dict[str, dict[OffloadKey, int | None]]] = [
            {} for _ in range(n_sec)
        ]
        self._tier_poll_stop = threading.Event()
        self._tier_poll_thread: threading.Thread | None = None
        self._start_tier_poll_thread()

        # set of keys being promoted
        self._inflight_promotion_keys: set[OffloadKey] = set()
        # Keys of in-flight promotions that have not claimed a primary slot.
        self._unallocated_promotion_keys: set[OffloadKey] = set()
        # Requests that promote no more: a tier never materialized their
        # promotion, or they lost their room twice in a row. Discarded in
        # _maybe_finalize_request.
        self._promotion_failed_requests: set[str] = set()

    @override
    def on_workers_ready(self) -> None:
        for tier in self.secondary_tiers:
            tier.start_background_init()

    @property
    @override
    def lock(self) -> threading.Lock:
        return self._lock

    # ------------------------------------------------------------------
    # Tier polling
    # ------------------------------------------------------------------

    def _start_tier_poll_thread(self) -> None:
        """Start the tier-poll thread, if any tier asked for one."""
        if not self._polled_tiers or self._tier_poll_interval_s <= 0:
            return
        self._tier_poll_thread = threading.Thread(
            target=self._tier_poll_loop,
            name="vllm_offload_tier_poll",
            daemon=True,
        )
        self._tier_poll_thread.start()
        logger.info(
            "KV offload tier-poll thread started for tier(s) %s, interval %.3fs",
            [tier.tier_type for tier in self._polled_tiers],
            self._tier_poll_interval_s,
        )

    def _stop_tier_poll_thread(self) -> None:
        """Stop and join the tier-poll thread.

        Must run before any tier teardown: the thread drives tier transports,
        and closing one underneath it can crash the process rather than raise.
        """
        self._tier_poll_stop.set()
        thread = self._tier_poll_thread
        if thread is None:
            return
        thread.join(timeout=_TIER_POLL_JOIN_TIMEOUT_S)
        if thread.is_alive():
            logger.error(
                "KV offload tier-poll thread did not exit within %.1fs",
                _TIER_POLL_JOIN_TIMEOUT_S,
            )
        else:
            self._tier_poll_thread = None

    def _tier_poll_loop(self) -> None:
        stalled_since: float | None = None
        # Current failure run: start, count, and last log time.
        failing_since: float | None = None
        failures = 0
        last_error_log = 0.0
        backing_off = False
        backoff_s = max(self._tier_poll_interval_s, _TIER_POLL_BACKOFF_S)
        while not self._tier_poll_stop.is_set():
            if not self._lock.acquire(timeout=_TIER_POLL_LOCK_TIMEOUT_S):
                now = time.monotonic()
                if stalled_since is None:
                    stalled_since = now
                elif now - stalled_since > _TIER_POLL_STALL_WARN_S:
                    logger.warning(
                        "KV offload tier-poll thread has not acquired the "
                        "manager lock for %.0fs; peer requests are only being "
                        "served at engine-step boundaries.",
                        now - stalled_since,
                    )
                    stalled_since = None
                continue
            stalled_since = None
            try:
                if self._tier_poll_stop.is_set():
                    return
                self.poll_tiers()
                failing_since = None
                failures = 0
            except Exception:
                # Keep retrying so peers are served while idle. Rate-limit
                # logs: traceback on the first failure, a summary after.
                now = time.monotonic()
                if failing_since is None:
                    failing_since = now
                failures += 1
                if now - last_error_log >= _TIER_POLL_ERROR_LOG_INTERVAL_S:
                    last_error_log = now
                    if failures == 1:
                        logger.exception("KV offload tier-poll round failed")
                    else:
                        logger.warning(
                            "KV offload tier-poll thread has failed %d "
                            "consecutive rounds (%.0fs); still retrying so "
                            "peers are served while the engine is idle.",
                            failures,
                            now - failing_since,
                        )
            finally:
                self._lock.release()
            if (
                failing_since is not None
                and time.monotonic() - failing_since >= _TIER_POLL_BACK_OFF_AFTER_S
            ):
                if not backing_off:
                    logger.error(
                        "KV offload tier-poll thread backing off to %.1fs "
                        "after %.0fs of consecutive failures; it keeps "
                        "retrying so peers are still served while the engine "
                        "is idle.",
                        backoff_s,
                        _TIER_POLL_BACK_OFF_AFTER_S,
                    )
                    backing_off = True
                self._tier_poll_stop.wait(backoff_s)
                continue
            backing_off = False
            # Yield unconditionally, and only after release(). Python locks are
            # not fair, so a release-then-reacquire loop could starve the
            # scheduler thread; this pause is what bounds its wait to one round.
            self._tier_poll_stop.wait(self._tier_poll_interval_s)

    def poll_tiers(self) -> None:
        """Advance the control plane of tiers that cannot wait for a step.

        Polls those tiers for finished jobs and lets them serve whatever their
        counterpart has asked for -- the same two steps on_schedule_end() runs,
        narrowed to the tiers that opted in.

        Excludes _flush_pending_cascades() and the unfiltered
        _flush_pending_promotions() by design: both are per-step batching
        points, and running them here would fragment batches the scheduler
        thread accumulated during schedule(). The exception is the filtered
        flush for a request a tier asked to re-look-up: that request's own
        batch is submitted here so its fetch does not wait for the step
        boundary.

        The caller must hold self.lock for the whole call. serve_external_requests()
        relies on that: it establishes lookup() HITs and then pins them, and the
        two must not be separated by an eviction.

        Serving can look keys up through the parent, and lookup() runs the
        step's once-per-step poll. From here that poll would reach every tier
        off-thread, re-enter the serving tier's get_finished_jobs() from inside
        its own serve, and leave the gate set so the next step skips its poll.
        The round has just polled its tiers itself, so it holds the gate shut
        for its duration and then puts it back untouched.
        """
        gate = self._processed_jobs_this_step
        self._processed_jobs_this_step = True
        try:
            self._process_finished_jobs(self._polled_tiers)
            for tier in self._polled_tiers:
                tier.serve_external_requests(self._tier_parents[tier])
            if self._refresh_off_thread:
                self._process_ready_lookups(self._polled_tiers)
        finally:
            self._processed_jobs_this_step = gate

    @property
    def _transfer_jobs(self) -> dict[JobId, JobMetadata]:
        return self._jobs

    def _next_job_id(self) -> JobId:
        """Generate a unique job ID for async transfer tracking."""
        job_id = self._job_id_counter
        self._job_id_counter += 1
        return job_id

    def _register_job(self, transfer_job: TieringTransferJob, tier_idx: int) -> None:
        job_metadata = JobMetadata(transfer_job, tier_idx)
        self._jobs[transfer_job.job_id] = job_metadata
        if transfer_job.is_promotion:
            state = self._req_state[transfer_job.req_context.req_id]
            state.promotion_job_ids.add(transfer_job.job_id)
            self._tier_active_promotions[tier_idx] += 1
            self._tier_last_promo_at[tier_idx] = time.monotonic()
        self._metrics.on_job_registered(job_metadata)

    def _pop_job(self, job_id: JobId) -> JobMetadata | None:
        job_metadata = self._jobs.pop(job_id, None)
        if job_metadata is not None and job_metadata.transfer_job.is_promotion:
            state = self._req_state.get(job_metadata.transfer_job.req_context.req_id)
            if state is not None:
                state.promotion_job_ids.discard(job_id)
            tidx = job_metadata.tier_idx
            self._tier_active_promotions[tidx] = max(
                0, self._tier_active_promotions[tidx] - 1
            )
            self._tier_last_promo_at[tidx] = time.monotonic()
        return job_metadata

    def _maybe_process_finished_jobs(self):
        """Poll secondary tiers for completed jobs (at most once per step).

        Guarded by _processed_jobs_this_step: the first call in an engine step
        does the actual polling; subsequent calls are no-ops. The flag is reset
        in on_schedule_end() at the end of each step.
        """
        if self._processed_jobs_this_step:
            return
        self._processed_jobs_this_step = True
        self._process_finished_jobs()

    def _maybe_update_plan_sources(
        self,
        job_metadata: JobMetadata,
        failed_keys: Collection[OffloadKey],
        skipped_keys: Collection[OffloadKey] = (),
    ):
        """Update request load sources for the keys a transfer job failed to
        deliver, or skipped because another store had taken their slots."""
        transfer_job = job_metadata.transfer_job
        state = self._req_state.get(transfer_job.req_context.req_id)
        if state is not None:
            source = self.secondary_tiers[job_metadata.tier_idx].cache_hit_source
            for key in (*failed_keys, *skipped_keys):
                if state.plan_sources.get(key) == source:
                    state.pending_commit = None
                    if key in skipped_keys or key in state.commit_pins:
                        # A host hit: another store lands it in the primary tier.
                        state.plan_sources[key] = CacheHitSource.HOST
                    else:
                        del state.plan_sources[key]

    def _complete_promotion(
        self, job_metadata: JobMetadata, completed_job: JobResult
    ) -> None:
        transfer_job = job_metadata.transfer_job

        if transfer_job.is_cancelled:
            assert not transfer_job.is_materialized()
            return

        self._forget_promotions(transfer_job.requested_keys)
        req_id = transfer_job.req_context.req_id
        state = self._req_state.get(req_id)
        if state is not None:
            self._settle_promotion_attempts(req_id, state)

        if not transfer_job.is_materialized():
            # The room its commit counted on can go to someone else, so one lost
            # attempt is retried. A second one would doom the request to a retry
            # loop. A job that is still pending never asked for slots.
            if state is not None and (
                transfer_job.is_pending_alloc or state.num_lost_attempts > 1
            ):
                self._promotion_failed_requests.add(req_id)
            self._maybe_update_plan_sources(
                job_metadata, set(transfer_job.requested_keys)
            )
            return

        if completed_job.success:
            successful_keys = transfer_job.keys
        else:
            successful_keys = completed_job.successful_keys or ()
            assert set(transfer_job.keys).issuperset(successful_keys), (
                f"Finished promotion job_id {completed_job.job_id} "
                "reported unknown successful keys"
            )
        failed_keys = set(transfer_job.keys) - set(successful_keys)

        # Keys the promotion skipped because another store had taken their
        # slots were not fetched from the tier for this request: host hits.
        skipped_keys = set(transfer_job.requested_keys) - set(transfer_job.keys)
        self._maybe_update_plan_sources(job_metadata, failed_keys, skipped_keys)

        if successful_keys:
            now = time.monotonic()
            finished_at = (
                completed_job.finished_at
                if completed_job.finished_at is not None
                else now
            )
            promoted_tokens = self._estimate_promoted_tokens(
                transfer_job, successful_keys
            )
            self._observe_secondary_promo_latency(
                job_metadata.tier_idx,
                finished_at - transfer_job.submit_time,
                promoted_tokens,
                now,
            )
            self.primary_tier.complete_write(
                successful_keys,
                transfer_job.positions,
                transfer_job.req_context,
                True,
            )
            self._pin_for_plans(successful_keys)
        if not failed_keys:
            assert completed_job.deferred_release is None
        elif completed_job.deferred_release is not None:
            chunk_ids = self.primary_tier.defer_write_release(failed_keys)
            self._deferred_releases[completed_job.job_id] = _DeferredRelease(
                event=completed_job.deferred_release,
                tier_idx=job_metadata.tier_idx,
                chunk_ids=chunk_ids,
                deferred_at=time.monotonic(),
            )
            self._metrics.on_release_deferred(job_metadata.tier_idx, len(chunk_ids))
        else:
            self.primary_tier.complete_write(
                failed_keys,
                transfer_job.positions,
                transfer_job.req_context,
                False,
            )

    def _settle_promotion_attempts(self, req_id: str, state: RequestState) -> None:
        """Count each attempt once it is known whether a job of it got slots."""
        queued = {
            id(tier_pending[req_id].attempt)
            for tier_pending in self._pending_load_submissions.values()
            if req_id in tier_pending
        }
        unsettled = []
        for jobs in state.promotion_attempts:
            if any(job.is_materialized() for job in jobs):
                state.num_lost_attempts = 0
            elif id(jobs) in queued or any(job.is_pending_alloc for job in jobs):
                unsettled.append(jobs)
            elif jobs:
                state.num_lost_attempts += 1
        state.promotion_attempts = unsettled

    def _process_finished_jobs(
        self,
        tiers: Sequence[SecondaryTierManager] | None = None,
    ):
        """Unconditionally poll secondary tiers for completed jobs.

        This method:
        1. Calls get_finished_jobs() on each secondary tier
        2. For completed stores (primary→secondary): calls primary.complete_read()
           to decrement ref_cnt
        3. For completed loads (secondary→primary): calls primary.complete_write()
           to make chunks available

        Args:
            tiers: Tiers to poll. Defaults to every secondary tier. Pass a
                subset to poll only the tiers a caller is responsible for, so
                a tier that expects to be polled on the scheduler thread is
                not dragged elsewhere.

        """
        if tiers is None:
            tiers = self.secondary_tiers
        for tier in tiers:
            i = self._tier_index[tier]
            finished_jobs = list(tier.get_finished_jobs())
            tier.report_demand(self._tier_parents[tier])
            for completed_job in finished_jobs:
                job_id = completed_job.job_id
                job_metadata = self._pop_job(job_id)
                assert job_metadata is not None, (
                    f"Finished job_id {job_id} from tier #{i}"
                    f" ({tier.tier_type}) not in _jobs"
                )
                assert job_metadata.tier_idx == i, (
                    f"Finished job_id {job_id} reported by tier #{i}"
                    f" but belongs to tier #{job_metadata.tier_idx}"
                )
                transfer_job = job_metadata.transfer_job
                assert (
                    transfer_job.is_promotion or completed_job.deferred_release is None
                )
                self._metrics.on_job_finished(job_metadata, completed_job)

                if transfer_job.is_promotion:
                    # secondary→primary transfer (promotion) completed.
                    # Make chunks available in primary tier.
                    self._complete_promotion(job_metadata, completed_job)
                else:
                    # primary→secondary transfer completed.
                    # Decrement ref_cnt on primary chunks.
                    self.primary_tier.complete_read(
                        transfer_job.keys, transfer_job.req_context
                    )
                    if transfer_job.kind is JobKind.STORE:
                        self._update_backpressure(tier, job_metadata, completed_job)
            if self._deferred_releases:
                self._complete_deferred_releases(i)

    def _complete_deferred_releases(self, tier_idx: int) -> None:
        released = [
            job_id
            for job_id, deferred in self._deferred_releases.items()
            if deferred.tier_idx == tier_idx and deferred.event.is_set()
        ]
        now = time.monotonic()
        for job_id in released:
            deferred = self._deferred_releases.pop(job_id)
            self.primary_tier.release_deferred_write(deferred.chunk_ids)
            self._metrics.on_deferred_release_done(
                tier_idx, len(deferred.chunk_ids), now - deferred.deferred_at
            )

    def _is_secondary_read_active(
        self, tier_idx: int, now: float | None = None
    ) -> bool:
        if self._tier_active_promotions[tier_idx] > 0:
            return True
        if self._pending_load_submissions.get(tier_idx):
            return True
        last_at = self._tier_last_promo_at[tier_idx]
        if last_at <= 0.0:
            return False
        if now is None:
            now = time.monotonic()
        return (now - last_at) < self._secondary_store_pause_after_read_s

    def _is_secondary_store_starved(self, tier_idx: int, now: float) -> bool:
        started_at = self._tier_store_pause_started_at[tier_idx]
        if started_at is None or self._secondary_store_pause_after_read_s <= 0.0:
            return False
        max_pause_s = (
            self._secondary_store_pause_after_read_s * _SECONDARY_STORE_MAX_PAUSE_FACTOR
        )
        return (now - started_at) >= max_pause_s

    def _park_paused_cascade(
        self,
        tier_idx: int,
        keys: Collection[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
        now: float,
    ) -> None:
        queue = self._paused_cascades[tier_idx]
        req_id = req_context.req_id
        entry = queue.get(req_id)
        if entry is None:
            while len(queue) >= _MAX_PAUSED_CASCADES_PER_TIER:
                oldest_req_id = next(iter(queue))
                del queue[oldest_req_id]
                if oldest_req_id in self._req_state:
                    self._maybe_finalize_request(oldest_req_id)
            entry = {}
            queue[req_id] = entry
        for key in keys:
            pos = positions.get(key)
            if key not in entry or pos is not None:
                entry[key] = pos
        if self._tier_store_pause_started_at[tier_idx] is None:
            self._tier_store_pause_started_at[tier_idx] = now

    def _flush_paused_cascades_for_tier(
        self, tier_idx: int, *, exclude_finalize_req_id: str | None = None
    ) -> None:
        self._tier_store_pause_started_at[tier_idx] = None
        queue = self._paused_cascades[tier_idx]
        if not queue:
            return
        tier = self.secondary_tiers[tier_idx]
        entries = list(queue.items())
        queue.clear()
        for req_id, key_pos in entries:
            state = self._req_state.get(req_id)
            if state is None:
                continue
            keys = list(key_pos)
            ready_keys = [
                key
                for key, res in zip(
                    keys, self.primary_tier.lookup(keys, state.req_context)
                )
                if res is LookupResult.HIT
            ]
            if ready_keys and self._should_store_to_tier(tier, len(ready_keys)):
                positions = {k: p for k, p in key_pos.items() if p is not None}
                self._store_to_tier(tier_idx, ready_keys, positions, state.req_context)
            if req_id != exclude_finalize_req_id:
                self._maybe_finalize_request(req_id)

    def _flush_paused_cascades(self) -> None:
        if self._secondary_store_pause_after_read_s <= 0.0:
            return
        now = time.monotonic()
        for tier_idx, queue in enumerate(self._paused_cascades):
            read_active = self._is_secondary_read_active(tier_idx, now)
            if not read_active or (
                queue and self._is_secondary_store_starved(tier_idx, now)
            ):
                self._flush_paused_cascades_for_tier(tier_idx)

    def _cascade_to_tier(
        self,
        tier_idx: int,
        keys: Sequence[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
    ) -> None:
        tier = self.secondary_tiers[tier_idx]
        if not tier.access_mode.can_write:
            return
        if self._secondary_store_pause_after_read_s > 0.0:
            now = time.monotonic()
            if self._is_secondary_read_active(tier_idx, now):
                if self._is_secondary_store_starved(tier_idx, now):
                    # Anti-starvation cap elapsed under steady reads: flush
                    # deferred cascades (without finalizing req_context early)
                    # and allow this batch through.
                    self._flush_paused_cascades_for_tier(
                        tier_idx, exclude_finalize_req_id=req_context.req_id
                    )
                else:
                    self._park_paused_cascade(
                        tier_idx, keys, positions, req_context, now
                    )
                    return
            else:
                self._flush_paused_cascades_for_tier(
                    tier_idx, exclude_finalize_req_id=req_context.req_id
                )
        if self._should_store_to_tier(tier, len(keys)):
            self._store_to_tier(tier_idx, keys, positions, req_context)

    def _should_store_to_tier(
        self, tier: SecondaryTierManager, num_blocks: int
    ) -> bool:
        # A read-only tier never accepts stores; skipping the job here (rather
        # than in the tier) avoids pinning primary chunks for a job that would
        # never complete.
        if not tier.access_mode.can_write:
            return False
        detector = tier.bp_detector
        if detector is None:
            return True
        return detector.should_store(num_blocks)

    def _store_to_tier(
        self,
        tier_idx: int,
        keys: Collection[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
    ) -> None:
        claim = self._claim(
            keys, positions, req_context, tier_idx, kind=JobKind.STORE, promote=False
        )
        assert not claim.pending_keys and not claim.missing_keys
        if claim.job is not None:
            self.secondary_tiers[tier_idx].submit_store(claim.job)

    def _update_backpressure(
        self,
        tier: SecondaryTierManager,
        job_metadata: JobMetadata,
        completed_job: JobResult,
    ) -> None:
        detector = tier.bp_detector
        if detector is None:
            return
        was_under_pressure = detector.is_under_pressure()
        if completed_job.success:
            tj = job_metadata.transfer_job
            num_bytes = (
                completed_job.transfer_bytes
                if completed_job.transfer_bytes is not None
                else len(tj.keys) * tier.block_size_bytes
            )
            finished_at = completed_job.finished_at
            if finished_at is None:
                finished_at = time.monotonic()
            detector.update(finished_at - tj.submit_time, num_bytes)
        else:
            detector.on_store_failed()
        if detector.is_under_pressure() != was_under_pressure:
            tier_idx = self._tier_index[tier]
            logger.info(
                "Tier #%d (%s) back-pressure %s (stats=%s)",
                tier_idx,
                tier.tier_type,
                "activated" if detector.is_under_pressure() else "cleared",
                detector.stats,
            )

    @override
    def lookup(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
        record_sync: bool = True,
    ) -> Sequence[LookupResult]:
        """Check which of `keys` are offloaded and ready.

        Discovery only: nothing is promoted here; commit_hits() promotes a
        chunk held only by a secondary tier.

        Algorithm:
            1. Process any completed async jobs once for the whole slice.
            2. Query the primary tier for every key — short-circuit on hit or
               in-flight.
            3. Query each permitted secondary tier once, for the keys still
               unresolved, in tier order — stop on the first hit. A
               secondary-only key is reported HIT_PENDING; commit_hits()
               decides whether its promotion fits the request's budget.

        Args:
            keys: Chunk hashes to look up.
            req_context: Per-request context.
            exclude_tier_idx: Skip this tier index during the lookup.
            record_sync: Record blocking lookup time and queried keys. False
                for an off-step refresh.

        Returns:
            One result per key, in order:
            HIT       — chunk is ready in the primary tier.
            HIT_PENDING — chunk found but not yet readable: a write in
                        flight on the primary tier, a promotion queued
                        or started, or a copy only on a secondary tier.
            RETRY     — a secondary tier has not converged.
            MISS      — chunk not found in any tier, or held only by a
                        secondary tier for a request whose promotion
                        failed.

        """
        # Poll first so a promotion that finished since the last call is
        # already reflected as HIT (not stale HIT_PENDING/MISS) below.
        self._maybe_process_finished_jobs()
        self._record_req_context(req_context)

        primary_results = self._lookup_tier(
            self.primary_tier,
            self._metrics.primary_tier_label,
            keys,
            req_context,
            record_sync=record_sync,
        )
        results = [LookupResult.MISS] * len(keys)
        unresolved: list[int] = []
        for idx, result in enumerate(primary_results):
            if result is LookupResult.HIT or result is LookupResult.HIT_PENDING:
                results[idx] = result
                continue
            key = keys[idx]
            if self._promotion_cannot_hit(key):
                continue
            if key in self._inflight_promotion_keys:
                results[idx] = LookupResult.HIT_PENDING
            else:
                unresolved.append(idx)

        if unresolved:
            failed = req_context.req_id in self._promotion_failed_requests
            self._lookup_secondary(
                keys,
                req_context,
                exclude_tier_idx,
                unresolved,
                results,
                probe=lambda i, batch: self._lookup_tier(
                    self.secondary_tiers[i],
                    self._metrics.tier_label(i),
                    batch,
                    req_context,
                    record_sync=record_sync,
                ),
                hit_result=LookupResult.MISS if failed else LookupResult.HIT_PENDING,
            )
        return results

    def _lookup_tier(
        self,
        tier: CPUPrimaryTierOffloadingManager | SecondaryTierManager,
        label: TierLabel,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        *,
        record_sync: bool,
    ) -> Sequence[LookupResult]:
        start_time = time.monotonic()
        results = tier.lookup(keys, req_context)
        assert len(results) == len(keys)
        per_key_duration = (time.monotonic() - start_time) / max(1, len(keys))
        for key, result in zip(keys, results):
            self._metrics.on_lookup(
                req_context,
                key,
                label,
                result,
                per_key_duration,
                record_sync=record_sync,
            )
        return results

    def _decayed_ema(self, val: float, updated_at: float, now: float) -> float:
        if val <= 0.0 or updated_at <= 0.0:
            return 0.0
        dt = max(0.0, now - updated_at)
        return val * math.exp(-dt / self._latency_decay_s)

    def _observe_secondary_lookup_latency(
        self, tier_idx: int, elapsed_s: float, now: float
    ) -> None:
        if elapsed_s < 0.0:
            return
        prev = self._decayed_ema(
            self._tier_lookup_ema_s[tier_idx],
            self._tier_lookup_updated_at[tier_idx],
            now,
        )
        a = self._latency_ema_alpha
        self._tier_lookup_ema_s[tier_idx] = (
            elapsed_s if prev == 0.0 else (1.0 - a) * prev + a * elapsed_s
        )
        self._tier_lookup_updated_at[tier_idx] = now

    @property
    @override
    def has_secondary_lookup_gate(self) -> bool:
        return bool(
            self.secondary_tiers
            and (
                self._secondary_min_load_tokens > 0
                or self._recompute_ms_per_1k_tokens > 0.0
            )
        )

    def _estimate_keys_tokens(
        self,
        keys: Collection[OffloadKey],
        target_groups: Collection[int] | None = None,
    ) -> int:
        if not keys or not self._group_tokens_per_chunk:
            return 0
        counts: dict[int, int] = {}
        for key in keys:
            gidx = get_offload_group_idx(key)
            if gidx < len(self._group_tokens_per_chunk):
                counts[gidx] = counts.get(gidx, 0) + 1
        if target_groups:
            valid = [g for g in target_groups if g < len(self._group_tokens_per_chunk)]
            if valid:
                return min(
                    counts.get(g, 0) * self._group_tokens_per_chunk[g] for g in valid
                )
        if not counts:
            return 0
        return max(
            count * self._group_tokens_per_chunk[gidx] for gidx, count in counts.items()
        )

    def _estimate_tokens_for_keys(
        self,
        keys: Collection[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
    ) -> int:
        if not keys:
            return 0
        if (group_tokens := self._estimate_keys_tokens(keys)) > 0:
            return group_tokens
        pos_vals = sorted(
            {pos for key in keys if (pos := positions.get(key)) is not None and pos > 0}
        )
        if len(pos_vals) >= 2:
            min_step = min(b - a for a, b in zip(pos_vals, pos_vals[1:]))
            return (pos_vals[-1] - pos_vals[0]) + min(pos_vals[0], min_step)
        if len(pos_vals) == 1:
            num_comp = req_context.num_computed_tokens or 0
            if pos_vals[0] > num_comp:
                return pos_vals[0] - num_comp
            return pos_vals[0]
        num_prompt = req_context.num_prompt_tokens
        num_comp = req_context.num_computed_tokens
        if num_prompt is not None and num_comp is not None:
            return max(0, num_prompt - num_comp)
        return 0

    def _estimate_promoted_tokens(
        self,
        transfer_job: TieringTransferJob,
        keys: Collection[OffloadKey],
    ) -> int:
        return self._estimate_tokens_for_keys(
            keys, transfer_job.positions, transfer_job.req_context
        )

    def _should_skip_secondary_promotion(
        self,
        tier_idx: int,
        promo_tokens: int,
        unlocked_tokens: int | None = None,
    ) -> bool:
        if (
            self._secondary_min_load_tokens <= 0
            and self._recompute_ms_per_1k_tokens <= 0.0
        ):
            return False
        if promo_tokens <= 0:
            return False
        benefit_tokens = (
            max(promo_tokens, unlocked_tokens)
            if unlocked_tokens is not None
            else promo_tokens
        )
        if (
            self._secondary_min_load_tokens > 0
            and benefit_tokens < self._secondary_min_load_tokens
        ):
            return True
        if self._recompute_ms_per_1k_tokens > self._h2d_ms_per_1k_tokens:
            now = time.monotonic()
            est_promo_s_per_1k = self._decayed_ema(
                self._tier_promo_s_per_1k_ema[tier_idx],
                self._tier_promo_updated_at[tier_idx],
                now,
            )
            est_promo_s = (promo_tokens / 1000.0) * est_promo_s_per_1k
            net_recomp_s = (
                (benefit_tokens / 1000.0)
                * (self._recompute_ms_per_1k_tokens - self._h2d_ms_per_1k_tokens)
                / 1000.0
            )
            if est_promo_s > net_recomp_s:
                return True
        return False

    def _observe_secondary_promo_latency(
        self,
        tier_idx: int,
        elapsed_s: float,
        num_tokens: int,
        now: float,
    ) -> None:
        if elapsed_s < 0.0 or num_tokens <= 0:
            return
        # Normalize promotion duration by tokens loaded (s per 1k tokens),
        # flooring the denominator at 1k tokens so tiny tail-chunk promotions
        # dominated by fixed seek/open latency do not extrapolate into
        # artificially huge per-1k rates.
        rate_s_per_1k = elapsed_s / max(1.0, num_tokens / 1000.0)
        prev = self._decayed_ema(
            self._tier_promo_s_per_1k_ema[tier_idx],
            self._tier_promo_updated_at[tier_idx],
            now,
        )
        a = self._latency_ema_alpha
        self._tier_promo_s_per_1k_ema[tier_idx] = (
            rate_s_per_1k if prev == 0.0 else (1.0 - a) * prev + a * rate_s_per_1k
        )
        self._tier_promo_updated_at[tier_idx] = now

    def _should_skip_secondary_lookup(
        self,
        tier_idx: int,
        req_context: ReqContext,
        keys: Sequence[OffloadKey],
        results: Sequence[LookupResult],
        sources: Sequence[int | None] | None = None,
        unresolved: Sequence[int] | None = None,
    ) -> bool:
        if (
            self._secondary_min_load_tokens <= 0
            and self._recompute_ms_per_1k_tokens <= 0.0
        ):
            return False
        state = self._req_state.get(req_context.req_id)
        if state is not None and (
            (state.skip_lookup_tiers and tier_idx in state.skip_lookup_tiers)
            or (state.skip_promo_tiers and tier_idx in state.skip_promo_tiers)
        ):
            return True

        # Track two earlier-tier hit sets per group:
        # 1. `resolved_in_call`: contiguous prefix before the first gap -> sets
        #    `rem` (tokens at risk of recompute if this tier is skipped).
        # 2. `all_resolved_in_call`: all hits including past a gap -> sets
        #    `load_tokens` (tokens this tier would actually need to promote).
        resolved_in_call: list[OffloadKey] = []
        all_resolved_in_call: list[OffloadKey] = []
        gapped_groups: set[int] = set()
        for idx, res in enumerate(results):
            key = keys[idx]
            gidx = get_offload_group_idx(key)
            is_earlier_hit = (
                res is LookupResult.HIT or res is LookupResult.HIT_PENDING
            ) and (sources is None or sources[idx] is None or sources[idx] < tier_idx)
            if is_earlier_hit:
                all_resolved_in_call.append(key)
                if gidx not in gapped_groups:
                    resolved_in_call.append(key)
            else:
                gapped_groups.add(gidx)
        known = (
            state.resolved_keys_before_tier.get(tier_idx)
            if state is not None and state.resolved_keys_before_tier
            else None
        )
        all_known = (
            state.all_resolved_keys_before_tier.get(tier_idx)
            if state is not None and state.all_resolved_keys_before_tier
            else None
        )
        known_grew = False
        if state is not None and resolved_in_call:
            if state.resolved_keys_before_tier is None:
                state.resolved_keys_before_tier = {}
            known = state.resolved_keys_before_tier.setdefault(tier_idx, set())
            prev_len = len(known)
            known.update(resolved_in_call)
            known_grew = len(known) > prev_len
        if state is not None and all_resolved_in_call:
            if state.all_resolved_keys_before_tier is None:
                state.all_resolved_keys_before_tier = {}
            all_known = state.all_resolved_keys_before_tier.setdefault(tier_idx, set())
            prev_all_len = len(all_known)
            all_known.update(all_resolved_in_call)
            if len(all_known) > prev_all_len:
                known_grew = True
        resolved_keys: Collection[OffloadKey] = (
            known if known is not None else resolved_in_call
        )
        all_resolved_keys: Collection[OffloadKey] = (
            all_known if all_known is not None else all_resolved_in_call
        )

        num_prompt = req_context.num_prompt_tokens
        num_comp = req_context.num_computed_tokens
        if num_prompt is None or num_comp is None:
            return False

        upper_tokens = num_prompt
        cap_narrowed = False
        if (
            req_context.max_hit_tokens is not None
            and req_context.max_hit_tokens < upper_tokens
        ):
            upper_tokens = req_context.max_hit_tokens
            cap_narrowed = True

        if (
            state is not None
            and not known_grew
            and not cap_narrowed
            and state.lookup_retry_since
            and tier_idx in state.lookup_retry_since
        ):
            # Let an already-issued async lookup finish unless newly resolved
            # primary/earlier-tier hits or a post-sample cap narrowed the tail.
            return False

        prompt_rem = max(0, upper_tokens - num_comp)

        target_groups = (
            {get_offload_group_idx(keys[idx]) for idx in unresolved}
            if unresolved
            else None
        )
        resolved_tokens = (
            self._estimate_keys_tokens(resolved_keys, target_groups)
            if self._group_tokens_per_chunk
            else 0
        )
        if req_context.primary_hit_tokens > resolved_tokens:
            resolved_tokens = req_context.primary_hit_tokens

        total_resolved_tokens = (
            self._estimate_keys_tokens(all_resolved_keys, target_groups)
            if self._group_tokens_per_chunk
            else 0
        )
        if req_context.primary_total_hit_tokens > total_resolved_tokens:
            total_resolved_tokens = req_context.primary_total_hit_tokens
        if resolved_tokens > total_resolved_tokens:
            total_resolved_tokens = resolved_tokens

        if self._group_tokens_per_chunk or resolved_tokens > 0:
            rem = max(0, prompt_rem - resolved_tokens)
        elif resolved_in_call and keys:
            rem = int(prompt_rem * ((len(keys) - len(resolved_in_call)) / len(keys)))
        else:
            rem = prompt_rem

        if self._group_tokens_per_chunk or total_resolved_tokens > 0:
            unresolved_tokens = (
                self._estimate_keys_tokens(
                    [keys[idx] for idx in unresolved], target_groups
                )
                if unresolved and self._group_tokens_per_chunk
                else 0
            )
            load_tokens = min(
                rem, max(0, prompt_rem - total_resolved_tokens, unresolved_tokens)
            )
        elif all_resolved_in_call and keys:
            load_tokens = min(
                rem,
                int(prompt_rem * ((len(keys) - len(all_resolved_in_call)) / len(keys))),
            )
        else:
            load_tokens = rem

        skip = False
        if (
            self._secondary_min_load_tokens > 0
            and rem < self._secondary_min_load_tokens
        ):
            skip = True
        elif self._recompute_ms_per_1k_tokens > self._h2d_ms_per_1k_tokens:
            now = time.monotonic()
            est_lookup = self._decayed_ema(
                self._tier_lookup_ema_s[tier_idx],
                self._tier_lookup_updated_at[tier_idx],
                now,
            )
            est_promo_s_per_1k = self._decayed_ema(
                self._tier_promo_s_per_1k_ema[tier_idx],
                self._tier_promo_updated_at[tier_idx],
                now,
            )
            est_load_overhead_s = (
                est_lookup + (load_tokens / 1000.0) * est_promo_s_per_1k
            )
            net_recomp_s = (
                (rem / 1000.0)
                * (self._recompute_ms_per_1k_tokens - self._h2d_ms_per_1k_tokens)
                / 1000.0
            )
            if est_load_overhead_s > net_recomp_s:
                skip = True

        if skip and state is not None:
            if state.skip_lookup_tiers is None:
                state.skip_lookup_tiers = set()
            state.skip_lookup_tiers.add(tier_idx)
            if state.lookup_retry_since:
                state.lookup_retry_since.pop(tier_idx, None)
        return skip

    def _lookup_secondary(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        exclude_tier_idx: int | None,
        unresolved: list[int],
        results: list[LookupResult],
        *,
        probe: Callable[[int, Sequence[OffloadKey]], Sequence[LookupResult]],
        hit_result: LookupResult,
        sources: list[int | None] | None = None,
    ) -> list[int]:
        """Record the first eligible hit per key and return unresolved indices."""
        req_state = self._req_state.get(req_context.req_id)
        for i, tier in enumerate(self.secondary_tiers):
            if i == exclude_tier_idx or not tier.access_mode.can_read:
                continue
            if not req_context.load_tier_filter.allows(tier.medium, tier.locality):
                continue
            if sources is not None:
                # Inside _locate (commit_hits / _claim), honor tiers whose
                # promotion was rejected (skip_promo_tiers) rather than
                # skip_lookup_tiers, so an earlier gap-filling hit stays
                # committable even if a later tail skipped lookup.
                if (
                    req_state is not None
                    and req_state.skip_promo_tiers
                    and i in req_state.skip_promo_tiers
                ):
                    continue
            elif self._should_skip_secondary_lookup(
                i, req_context, keys, results, sources, unresolved
            ):
                continue
            tier_keys = [keys[idx] for idx in unresolved]
            probe_start = time.monotonic()
            tier_results = probe(i, tier_keys)
            now = time.monotonic()

            any_retry = False
            remaining: list[int] = []
            for idx, result in zip(unresolved, tier_results, strict=True):
                if result is LookupResult.HIT:
                    results[idx] = hit_result
                    if sources is not None:
                        sources[idx] = i
                else:
                    # A later hit supersedes a retry; a miss does not.
                    if result is LookupResult.RETRY:
                        results[idx] = result
                        any_retry = True
                    remaining.append(idx)
            if req_state is not None:
                if any_retry:
                    if req_state.lookup_retry_since is None:
                        req_state.lookup_retry_since = {}
                    req_state.lookup_retry_since.setdefault(i, probe_start)
                elif req_state.lookup_retry_since and i in req_state.lookup_retry_since:
                    first_t = req_state.lookup_retry_since.pop(i)
                    self._observe_secondary_lookup_latency(i, now - first_t, now)
            unresolved = remaining
            if not unresolved:
                break
        return unresolved

    @override
    def commit_hits(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> CommittedHits | None:
        """Record the set a request will read and return its provenance.

        Promotes every key held only by a secondary tier, all or nothing: if
        a key is not present, or the primary tier cannot fit every promotion
        the set needs, the whole set is released, nothing is queued, and None
        is returned. Readable keys are pinned now if nothing is promoted;
        otherwise the promotion pins them as it claims primary slots, so the
        request holds both or neither. A promoted key is pinned when it lands.

        Runs while the request is considered for scheduling, or right before
        `prepare_load` for a set that was readable then; an unscheduled
        request's pins are released at the end of the step. A repeat call
        reconciles the plan, promotes a key evicted since, or else re-pins
        readable keys; an empty set releases it. A repeat call for the same
        set rechecks only its unlanded keys and returns the recorded plan
        while all of them are still pending.

        Args:
            keys: Every key the load will read.
            positions: Each key's end-token position.
            req_context: Per-request context.

        Returns:
            The committed set, readable once every key is pinned, or None if
            part of it cannot be served from offloaded cache.

        """
        self._maybe_process_finished_jobs()
        req_id = req_context.req_id
        state = self._get_req_state(req_context)
        waiting = state.pending_commit
        if (
            waiting is not None
            and self.primary_tier.invalidation_epoch == waiting.invalidation_epoch
            and tuple(keys) == waiting.keys
            and len(positions) == len(keys)
            and all(
                result is LookupResult.HIT_PENDING
                for result in self._lookup_primary(waiting.unlanded, req_context)
            )
        ):
            return CommittedHits(state.plan_sources.copy(), readable=False)
        state.pending_commit = None
        # Deduplicate once, retaining each key's position for promotion.
        position_of = key_positions(keys, positions)
        wanted = position_of.keys()
        if not wanted or len(wanted) > self.primary_tier.num_chunks:
            if not self._metrics.has_promotion_without_space(req_context) and any(
                source_tier is not None
                for _, _, source_tier in self._locate(list(wanted), req_context)
            ):
                # The set needs a promotion of its own, besides any it waits on.
                self._metrics.on_promotion_without_space(req_context)
            self._release_plan(req_id)
            if wanted and (
                self._secondary_min_load_tokens > 0
                or self._recompute_ms_per_1k_tokens > 0.0
            ):
                avail_chunks = max(
                    0,
                    self.primary_tier.get_num_available_chunks()
                    - len(self._unallocated_promotion_keys),
                )
                if avail_chunks > 0:
                    est_wanted = self._estimate_tokens_for_keys(
                        wanted, position_of, req_context
                    )
                    max_fit_tokens = int(
                        est_wanted * min(1.0, avail_chunks / len(wanted))
                    )
                    admitted = state.admitted_promo_tiers_this_step
                    for tier_idx, tier in enumerate(self.secondary_tiers):
                        if not tier.access_mode.can_read:
                            continue
                        if admitted and tier_idx in admitted:
                            continue
                        if self._should_skip_secondary_promotion(
                            tier_idx, max_fit_tokens
                        ):
                            if state.skip_promo_tiers is None:
                                state.skip_promo_tiers = set()
                            state.skip_promo_tiers.add(tier_idx)
                        else:
                            if state.admitted_promo_tiers_this_step is None:
                                state.admitted_promo_tiers_this_step = set()
                            state.admitted_promo_tiers_this_step.add(tier_idx)
            return None
        for key in [k for k in state.plan_sources if k not in wanted]:
            del state.plan_sources[key]
        # A key the re-commit dropped needs no protection or promotion.
        self._unpin(state, [k for k in state.commit_pins if k not in wanted])
        self._drop_unshared_queued_promotions(req_id, keep=wanted)
        # Keys added to a plan compete with the promotions it waits on, which
        # another request may have queued.
        adds_keys_among_pending_promotions = len(state.plan_sources) < len(
            wanted
        ) and not wanted.isdisjoint(self._unallocated_promotion_keys)

        # A recorded key can be evicted while the plan waits; check every key.
        to_promote: list[tuple[int, OffloadKey]] = []
        to_pin: list[OffloadKey] = []
        for key, result, source_tier in self._locate(
            list(wanted), req_context, stop_on_miss=True
        ):
            if result is LookupResult.HIT:
                if key not in state.commit_pins:
                    to_pin.append(key)
                if key in self._inflight_promotion_keys:
                    # The CPU copy became ready before the promotion finished.
                    state.plan_sources[key] = CacheHitSource.HOST
            elif result is LookupResult.HIT_PENDING:
                if source_tier is not None:
                    to_promote.append((source_tier, key))
            else:
                self._release_plan(req_id)
                return None

        promo_by_tier: dict[int, list[OffloadKey]] = {}
        promo_tokens_by_tier: dict[int, int] = {}
        gating_enabled = (
            self._secondary_min_load_tokens > 0
            or self._recompute_ms_per_1k_tokens > 0.0
        )
        if to_promote and gating_enabled:
            for tier_idx, key in to_promote:
                promo_by_tier.setdefault(tier_idx, []).append(key)
            admitted_tiers = state.admitted_promo_tiers_this_step
            rejected_tiers: list[int] = []
            passed_tiers: list[int] = []
            max_wanted_pos = max((p for p in position_of.values() if p > 0), default=0)
            for tier_idx, tier_keys in promo_by_tier.items():
                promo_tokens = self._estimate_tokens_for_keys(
                    tier_keys, position_of, req_context
                )
                promo_tokens_by_tier[tier_idx] = promo_tokens
                unlocked_tokens = promo_tokens
                tier_pos_pairs = [
                    (p, k)
                    for k in tier_keys
                    if (p := position_of.get(k)) is not None and p > 0
                ]
                if tier_pos_pairs and max_wanted_pos > 0:
                    min_pos, min_key = min(tier_pos_pairs, key=lambda pair: pair[0])
                    gidx = get_offload_group_idx(min_key)
                    chunk_toks = (
                        self._group_tokens_per_chunk[gidx]
                        if gidx < len(self._group_tokens_per_chunk)
                        else 0
                    )
                    start_tok = max(0, min_pos - chunk_toks)
                    unlocked_tokens = max(promo_tokens, max_wanted_pos - start_tok)
                if admitted_tiers and tier_idx in admitted_tiers:
                    passed_tiers.append(tier_idx)
                elif self._should_skip_secondary_promotion(
                    tier_idx, promo_tokens, unlocked_tokens
                ):
                    rejected_tiers.append(tier_idx)
                else:
                    passed_tiers.append(tier_idx)
            if rejected_tiers:
                if state.skip_promo_tiers is None:
                    state.skip_promo_tiers = set()
                state.skip_promo_tiers.update(rejected_tiers)
                if passed_tiers:
                    if state.admitted_promo_tiers_this_step is None:
                        state.admitted_promo_tiers_this_step = set()
                    state.admitted_promo_tiers_this_step.update(passed_tiers)
                self._release_plan(req_id)
                return None

        num_pending_residents = (
            self._count_pending_evictable_residents(to_pin)
            if (to_promote or adds_keys_among_pending_promotions)
            else 0
        )
        if (
            to_promote or adds_keys_among_pending_promotions
        ) and not self._admit_promotions(
            state,
            [key for _, key in to_promote],
            num_pending_residents,
        ):
            self._release_plan(req_id)
            if to_promote and gating_enabled:
                avail_chunks = max(
                    0,
                    self.primary_tier.get_num_available_chunks()
                    - num_pending_residents
                    - len(self._unallocated_promotion_keys),
                )
                if avail_chunks > 0:
                    admitted = state.admitted_promo_tiers_this_step
                    for tier_idx, tier_keys in promo_by_tier.items():
                        if admitted and tier_idx in admitted:
                            continue
                        promo_tokens = promo_tokens_by_tier[tier_idx]
                        max_fit_tokens = int(
                            promo_tokens * min(1.0, avail_chunks / len(tier_keys))
                        )
                        if self._should_skip_secondary_promotion(
                            tier_idx, max_fit_tokens
                        ):
                            if state.skip_promo_tiers is None:
                                state.skip_promo_tiers = set()
                            state.skip_promo_tiers.add(tier_idx)
                        else:
                            if state.admitted_promo_tiers_this_step is None:
                                state.admitted_promo_tiers_this_step = set()
                            state.admitted_promo_tiers_this_step.add(tier_idx)
            return None
        for tier_idx, key in to_promote:
            self._queue_promotion(tier_idx, key, position_of[key], req_context)
            state.plan_sources[key] = self.secondary_tiers[tier_idx].cache_hit_source

        for key in wanted:
            state.plan_sources.setdefault(key, CacheHitSource.HOST)
        if not to_promote:
            self._pin_hits(state, to_pin)
            if len(state.commit_pins) < len(wanted):
                state.pending_commit = _PendingCommit(
                    tuple(keys),
                    tuple(key for key in wanted if key not in state.commit_pins),
                    self.primary_tier.invalidation_epoch,
                )
        return CommittedHits(
            {key: state.plan_sources[key] for key in wanted},
            readable=len(state.commit_pins) == len(wanted),
        )

    def _pin_readable(self, state: RequestState, keys: Collection[OffloadKey]) -> None:
        """Pin the plan's `keys` that are readable and not pinned yet."""
        req_context = state.req_context
        candidates = [
            key for key in dict.fromkeys(keys) if key not in state.commit_pins
        ]
        if not candidates:
            return
        to_pin = [
            key
            for key, result in zip(
                candidates, self.primary_tier.lookup(candidates, req_context)
            )
            if result is LookupResult.HIT
        ]
        self._pin_hits(state, to_pin)

    def _pin_hits(self, state: RequestState, to_pin: Collection[OffloadKey]) -> None:
        """Pin fresh primary hits while the manager lock keeps them readable."""
        if not to_pin:
            return
        # Internal housekeeping; prepare_load records the request access.
        self.primary_tier.prepare_read(to_pin, state.req_context)
        state.commit_pins.update(to_pin)

    def _unpin(self, state: RequestState, keys: Collection[OffloadKey]) -> None:
        """Release the plan's commit pins on `keys`; a load's own pins are
        separate."""
        to_release = [key for key in dict.fromkeys(keys) if key in state.commit_pins]
        if not to_release:
            return
        state.pending_commit = None
        state.commit_pins.difference_update(to_release)
        # Drops the one reference `_pin_hits`'s prepare_read took per key.
        self.primary_tier.complete_load(to_release, state.req_context)

    def _get_req_state(self, req_context: ReqContext) -> RequestState:
        """Return the request's state, storing this call's context on it."""
        state = self._req_state[req_context.req_id]
        state.req_context = req_context
        return state

    def _record_req_context(self, req_context: ReqContext) -> None:
        """Store this call's context on the request's state, if it is tracked."""
        state = self._req_state.get(req_context.req_id)
        if state is not None:
            state.req_context = req_context

    def _release_plan(self, req_id: str) -> None:
        """Drop a request's committed plan, releasing everything it took."""
        state = self._req_state.get(req_id)
        if state is not None:
            self._unpin(state, list(state.commit_pins))
            state.plan_sources.clear()
            state.pending_commit = None
        self._drop_unshared_queued_promotions(req_id)

    def _promotion_req_state(
        self,
        req_id: str,
        offload_keys: Collection[OffloadKey],
    ) -> RequestState | None:
        """Return `req_id`'s state if its current plan awaits any unpinned
        key in `offload_keys`."""
        state = self._req_state.get(req_id)
        if state is not None and any(
            key in state.plan_sources and key not in state.commit_pins
            for key in offload_keys
        ):
            return state
        return None

    def _promotion_allocation(
        self,
        tier_idx: int,
        offload_keys: Collection[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
    ) -> tuple[list[OffloadKey], np.ndarray] | None:
        """Allocate primary tier slots for promotion, after pinning the
        request's readable plan keys so the allocation cannot evict them.
        If the allocation fails, the request keeps no pins."""
        self._unallocated_promotion_keys.difference_update(offload_keys)
        # A job submitted for a plan since replaced leaves the new plan's pins.
        state = self._promotion_req_state(req_context.req_id, offload_keys)
        if state is not None:
            self._pin_readable(state, list(state.plan_sources))
        primary_write_result = self.primary_tier.prepare_write(
            offload_keys,
            positions,
            req_context,
            extra_protected=chain.from_iterable(
                plan.plan_sources for plan in self._pending_promotion_plans()
            ),
        )

        if primary_write_result is None:
            # Primary tier is full
            if state is not None:
                self._unpin(state, list(state.commit_pins))
            self._metrics.on_promotion_allocation_failure(req_context)
            return None

        store_spec = primary_write_result.store_spec
        assert isinstance(store_spec, CPULoadStoreSpec)

        self._metrics.on_promotion_allocated(tier_idx, len(store_spec.chunk_ids))
        return primary_write_result.keys_to_store, store_spec.chunk_ids

    def _initiate_promotion(
        self,
        tier_idx: int,
        key: OffloadKey,
        position: int | None,
        req_context: ReqContext,
        *,
        num_pending_residents: int,
    ) -> bool:
        """Queue a chunk for promotion if the request may promote it.

        Args:
            tier_idx: The secondary tier index to promote from
            key: Chunk to promote
            position: The key's end-token position, if known.
            req_context: Per-request context forwarded to the promotion job.
            num_pending_residents: Precomputed count of evictable residents
                that pending promotions will pin before allocating.

        Returns:
            True if promotion was scheduled or already in flight.
            False if the primary tier cannot fit it, if promotion already
            failed for the request, or if primary still holds an invalidated
            chunk of the key.

        """
        if self._promotion_cannot_hit(key):
            return False
        if key in self._inflight_promotion_keys:
            return True
        if not self._admit_promotions(
            self._req_state[req_context.req_id],
            [key],
            num_pending_residents,
        ):
            return False
        self._queue_promotion(tier_idx, key, position, req_context)
        return True

    def _promotion_cannot_hit(self, key: OffloadKey) -> bool:
        """An invalidated chunk stays in primary until its transfers finish
        and drops what is written into it, so promoting the key cannot hit.
        """
        return self.primary_tier.is_invalidated(key)

    def _pending_promotion_plans(self) -> Iterable[RequestState]:
        """Yield the state of each request whose current plan has an
        unmaterialized promotion, once per such promotion. Cancelled and
        allocation-failed promotion jobs are excluded via `is_pending_alloc`,
        since they will never claim primary slots."""
        pending_promotions = chain(
            (
                (req_id, entry.keys)
                for pending_by_ctx in self._pending_load_submissions.values()
                for req_id, entry in pending_by_ctx.items()
            ),
            (
                (job.req_context.req_id, job.requested_keys)
                for job_meta in self._jobs.values()
                if (job := job_meta.transfer_job).is_pending_alloc
            ),
        )
        for req_id, offload_keys in pending_promotions:
            if (state := self._promotion_req_state(req_id, offload_keys)) is not None:
                yield state

    def _count_pending_evictable_residents(
        self,
        residents: Collection[OffloadKey] = (),
    ) -> int:
        """Count evictable primary chunks that `residents` and plans with
        unmaterialized promotions will pin before allocating."""
        pending_residents = set(residents)
        for state in self._pending_promotion_plans():
            pending_residents.update(state.plan_sources)
        return sum(
            bool(self.primary_tier.is_evictable(key)) for key in pending_residents
        )

    def _admit_promotions(
        self,
        state: RequestState,
        keys: Collection[OffloadKey],
        num_pending_residents: int,
    ) -> bool:
        """Whether the request may promote every one of `keys` and the primary
        tier fits them besides the promotions yet to claim a slot.
        `num_pending_residents` counts the evictable residents of this request
        and other plans with unmaterialized promotions, since each claim pins
        its plan's residents before allocating. An earlier failed promotion
        refuses the request only if `keys` is non-empty."""
        if keys and state.req_context.req_id in self._promotion_failed_requests:
            return False
        if any(self._promotion_cannot_hit(key) for key in keys):
            return False
        num_needed = (
            len(keys) + num_pending_residents + len(self._unallocated_promotion_keys)
        )
        has_space = num_needed <= self.primary_tier.get_num_available_chunks()
        if keys and not has_space:
            self._metrics.on_promotion_without_space(state.req_context)
        return has_space

    def _queue_promotion(
        self,
        tier_idx: int,
        key: OffloadKey,
        position: int | None,
        req_context: ReqContext,
    ) -> None:
        """Queue a chunk for promotion from a secondary tier to the primary tier.

        No primary slots are allocated here. The chunk is recorded in
        _inflight_promotion_keys (so subsequent lookups see it as in-flight),
        and _flush_pending_promotions() later submits one batched job per
        (tier, request). Primary slots are allocated lazily by
        TieringTransferJob.materialize(), when the tier first needs them.
        """
        # Defer submit_load to on_schedule_end(). Group by (tier, request) so
        # each request's chunks are submitted as one batched job per tier.
        tier_pending = self._pending_load_submissions.setdefault(tier_idx, {})
        ctx_id = req_context.req_id
        if ctx_id not in tier_pending:
            attempts = self._req_state[ctx_id].promotion_attempts
            if not attempts or attempts[-1]:
                # The last attempt was submitted, so this starts a new one.
                attempts.append([])
            tier_pending[ctx_id] = PendingPromotion(
                keys=[],
                req_context=req_context,
                attempt=attempts[-1],
            )
        pending = tier_pending[ctx_id]
        pending.keys.append(key)
        if position is not None:
            pending.positions[key] = position
        self._inflight_promotion_keys.add(key)
        self._unallocated_promotion_keys.add(key)

    def _drop_unshared_queued_promotions(
        self, req_id: str, keep: Collection[OffloadKey] = ()
    ) -> None:
        """Drop the request's promotions not submitted yet, except those in
        `keep` and those another request's plan waits on."""
        queued = [
            key
            for pending_by_ctx in self._pending_load_submissions.values()
            if req_id in pending_by_ctx
            for key in pending_by_ctx[req_id].keys
            if key not in keep
        ]
        shared = {
            key
            for state, keys in self._plans_containing(queued)
            if state.req_context.req_id != req_id
            for key in keys
        }
        self._drop_queued_promotions(req_id, keep={*keep, *shared})

    def _drop_queued_promotions(
        self, req_id: str, keep: Collection[OffloadKey] = ()
    ) -> None:
        """Drop the request's promotions not submitted yet, except those in
        `keep`."""
        for tier_idx, pending_by_ctx in list(self._pending_load_submissions.items()):
            entry = pending_by_ctx.get(req_id)
            if entry is not None:
                kept: list[OffloadKey] = []
                dropped: list[OffloadKey] = []
                for key in entry.keys:
                    (kept if key in keep else dropped).append(key)
                for key in dropped:
                    entry.positions.pop(key, None)
                self._forget_promotions(dropped)
                entry.keys = kept
                if not entry.keys:
                    del pending_by_ctx[req_id]
            if not pending_by_ctx:
                del self._pending_load_submissions[tier_idx]

    def _forget_promotions(self, keys: Collection[OffloadKey]) -> None:
        """Stop tracking promotions of `keys` that finished or never ran."""
        self._inflight_promotion_keys.difference_update(keys)
        self._unallocated_promotion_keys.difference_update(keys)

    def _plans_containing(
        self, keys: Collection[OffloadKey]
    ) -> list[tuple[RequestState, list[OffloadKey]]]:
        """Committed plans holding any of `keys`, each with those keys."""
        plans: list[tuple[RequestState, list[OffloadKey]]] = []
        for state in self._req_state.values():
            if not state.plan_sources:
                continue
            common = [key for key in keys if key in state.plan_sources]
            if common:
                plans.append((state, common))
        return plans

    def _plan_has_pending_key(self, state: RequestState) -> bool:
        """Whether a committed key has not landed yet.

        A plan whose keys are all pinned waits on nothing. Otherwise an
        unpinned key may be in flight, or resident or gone once the plan's
        pins were released, so check where each one is.
        """
        if len(state.plan_sources) == len(state.commit_pins):
            return False

        def has_pending(keys: list[OffloadKey]) -> bool:
            return any(
                result is LookupResult.HIT_PENDING
                for _, result, _ in self._locate(keys, state.req_context, promote=False)
            )

        # A waiting plan often stops at the first unpinned key.
        unpinned = (k for k in state.plan_sources if k not in state.commit_pins)
        return has_pending([next(unpinned)]) or has_pending(list(unpinned))

    def _lookup_primary(
        self, keys: Sequence[OffloadKey], req_context: ReqContext
    ) -> list[LookupResult]:
        """Count queued promotions as pending before they take a primary slot."""
        results = list(self.primary_tier.lookup(keys, req_context))
        assert len(keys) == len(results)
        if self._inflight_promotion_keys:
            for idx, result in enumerate(results):
                if (
                    result is LookupResult.MISS
                    and keys[idx] in self._inflight_promotion_keys
                    and not self._promotion_cannot_hit(keys[idx])
                ):
                    results[idx] = LookupResult.HIT_PENDING
        return results

    def _pin_for_plans(self, keys: Collection[OffloadKey]) -> None:
        """Pin newly readable chunks for every plan that committed them."""
        for state, plan_keys in self._plans_containing(keys):
            self._pin_readable(state, plan_keys)

    def _locate(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        exclude_tier_idx: int | None = None,
        *,
        promote: bool = True,
        stop_on_miss: bool = False,
    ) -> Iterable[tuple[OffloadKey, LookupResult, int | None]]:
        """Batch the primary lookup. Only commits can stop secondary probes early."""
        if not keys:
            return zip((), (), ())
        results = self._lookup_primary(keys, req_context)
        sources: list[int | None] = [None] * len(keys)
        if promote and LookupResult.MISS in results:
            misses = (
                idx for idx, result in enumerate(results) if result is LookupResult.MISS
            )

            def probe(i: int, batch: Sequence[OffloadKey]) -> Sequence[LookupResult]:
                return self.secondary_tiers[i].lookup(batch, req_context)

            # A commit stops at the first unavailable key. Claims need every result.
            batches = ([idx] for idx in misses) if stop_on_miss else (list(misses),)
            for batch in batches:
                if stop_on_miss and self._promotion_cannot_hit(keys[batch[0]]):
                    break
                remaining = self._lookup_secondary(
                    keys,
                    req_context,
                    exclude_tier_idx,
                    batch,
                    results,
                    probe=probe,
                    hit_result=LookupResult.HIT_PENDING,
                    sources=sources,
                )
                if remaining:
                    break
        return zip(keys, results, sources, strict=True)

    def _flush_pending_promotions(
        self,
        req_ids: Collection[str] | None = None,
        *,
        tiers: Collection[SecondaryTierManager] | None = None,
    ) -> set[str]:
        """Submit one batched submit_load() per (tier, request).

        Called from on_schedule_end() at the end of each scheduler step,
        flushing all promotions queued by commit_hits() and serve claims. A
        ready-triggered re-run passes its own request ids so the fetch starts
        immediately instead of waiting for the step boundary; `tiers`
        restricts an off-thread call to tiers that tolerate it. Returns the
        request ids whose promotions were submitted.
        """
        if not self._pending_load_submissions:
            return set()
        assert tiers is None or req_ids is not None

        allowed: set[int] | None = None
        if tiers is not None:
            allowed = {self._tier_index[tier] for tier in tiers}

        wanted = set(req_ids) if req_ids is not None else None
        entries = [
            (tier_idx, req_id)
            for tier_idx, pending_by_ctx in self._pending_load_submissions.items()
            if allowed is None or tier_idx in allowed
            for req_id in pending_by_ctx
            if wanted is None or req_id in wanted
        ]
        submitted: set[str] = set()
        for tier_idx, req_id in entries:
            pending_by_ctx = self._pending_load_submissions[tier_idx]
            entry = pending_by_ctx.pop(req_id)
            if not pending_by_ctx:
                del self._pending_load_submissions[tier_idx]
            tier = self.secondary_tiers[tier_idx]
            alloc_fn = functools.partial(self._promotion_allocation, tier_idx)
            job_id = self._next_job_id()
            job_metadata = TieringTransferJob(
                kind=JobKind.PROMOTION,
                job_id=job_id,
                req_context=entry.req_context,
                keys=entry.keys,
                positions=entry.positions,
                alloc_fn=alloc_fn,
            )
            self._register_job(job_metadata, tier_idx)
            entry.attempt.append(job_metadata)
            try:
                tier.submit_load(job_metadata)
            except Exception:
                popped = self._pop_job(job_id)
                if job_metadata.is_materialized():
                    # Raised after materialize(): fail the primary write so
                    # its slots are not left write-pending.
                    self.primary_tier.complete_write(
                        job_metadata.keys,
                        job_metadata.positions,
                        job_metadata.req_context,
                        False,
                    )
                if popped is not None:
                    self._metrics.on_job_unregistered(popped)
                    self._metrics.on_promotion_transfer_failure(job_metadata)
                    self._maybe_update_plan_sources(popped, job_metadata.requested_keys)
                # Drop this batch: its keys are no longer in flight, so the
                # request reports them missing and recomputes instead of
                # retrying a failing submit forever.
                self._forget_promotions(entry.keys)
                self._promotion_failed_requests.add(entry.req_context.req_id)
                raise
            submitted.add(entry.req_context.req_id)
        return submitted

    def _process_ready_lookups(
        self, tiers: Collection[SecondaryTierManager] | None = None
    ) -> None:
        """Ask the parent to refresh queued requests, then submit promotions.

        Called at the manager's safe points, with the lock held. The parent
        call only requests the work; it does not guarantee the lookup has run
        when it returns, so requests already issued are flushed on every
        following round until their promotions are submitted. Passing `tiers`
        restricts the immediate flush to tiers that tolerate off-thread
        servicing; on the scheduler path (`tiers=None`) promotions are left to
        the step-end flush, which runs after unscheduled pins are released.
        """
        parent = self._offloading_parent
        if parent is None:
            return
        if self._processing_ready_lookups:
            return
        if not self._ready_lookups and not self._issued_lookups:
            return
        # A signal can arrive after its request was finalized; drop those so
        # the sets stay bounded by live requests.
        live = self._req_state.keys()
        self._issued_lookups.intersection_update(live)
        ready = list(self._ready_lookups & live)
        self._ready_lookups = set()
        if not ready and not self._issued_lookups:
            return
        self._processing_ready_lookups = True
        try:
            if tiers is not None:
                # A deferred parent may have queued promotions for requests
                # issued on a previous round.
                try:
                    flushed = self._flush_pending_promotions(
                        self._issued_lookups, tiers=tiers
                    )
                    self._issued_lookups.difference_update(flushed)
                except Exception:
                    self._ready_lookups.update(ready)
                    raise
            for idx, req_id in enumerate(ready):
                try:
                    parent.refresh_request(req_id)
                except Exception:
                    # The tier signals once. Drop the id that keeps failing and
                    # retry the rest on the next round.
                    self._ready_lookups.update(ready[idx + 1 :])
                    raise
                self._issued_lookups.add(req_id)
            if tiers is not None:
                # An in-process lookup already queued its promotions.
                flushed = self._flush_pending_promotions(ready, tiers=tiers)
                self._issued_lookups.difference_update(flushed)
        finally:
            self._processing_ready_lookups = False

    @override
    def prepare_load(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        """Prepare chunks to be loaded from primary tier to GPU.

        Callers only pass keys already confirmed HIT by lookup() earlier this
        step.

        This increments ref_cnt on the chunks in the primary tier, protecting
        them from eviction during the transfer.

        Args:
            keys: Chunks to prepare for loading.
            positions: Each key's end-token position.
            req_context: Per-request context.

        Returns:
            LoadStoreSpec for reading from primary tier.

        """
        spec = self.primary_tier.prepare_load(keys, positions, req_context)
        self._record_req_context(req_context)
        # The load now pins its own chunks; the plan's pins can go.
        self._release_plan(req_context.req_id)
        return spec

    def complete_load(self, keys: Collection[OffloadKey], req_context: ReqContext):
        """Mark chunks as done loading from primary tier to GPU.

        This decrements ref_cnt on the chunks in the primary tier, allowing
        them to be evicted again.

        Args:
            keys: Chunks that finished loading.
            req_context: Per-request context.

        """
        self.primary_tier.complete_load(keys, req_context)
        self._record_req_context(req_context)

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
        """Prepare chunks to be stored from GPU to primary tier.

        CRITICAL: This method polls for finished jobs FIRST to ensure that any
        completed async transfers have their ref_cnt decremented before the
        primary tier makes eviction decisions.

        For request-level tiers, chunks already present in the primary tier
        are immediately cascaded via submit_store().

        Args:
            keys: Chunks to prepare for storing.
            positions: Each key's end-token position.
            req_context: Per-request context.
            trigger: Why the connector asks for the store.
            drain: Whether the store continues a finished request's tail.

        Returns:
            PrepareStoreOutput describing where to store chunks and what was
            evicted, or None if store cannot proceed.

        """
        # Step 1: Poll for completed async jobs FIRST
        # _process_finished_jobs() handles two kinds of completions here:
        #  - Cascade completions (store to a secondary tier, either a local
        #    cascade or a store job created for a remote requester via
        #    claim_hits()): decrements ref_cnt on the primary chunks
        #    that were read, making them evictable again once ref_cnt hits 0.
        #  - Promotion completions (secondary->primary loads): sets a
        #    not-yet-ready chunk's ref_cnt from -1 to 0 via complete_write(),
        #    making it evictable for the first time.
        # Both must be accounted for before the eviction decision below.
        # Unconditional, not _maybe_process_finished_jobs(): eviction must see
        # the freshest completions, and on_schedule_end now runs at the very end
        # of the step, so the once-per-step gate would otherwise still be set by
        # this step's first lookup() and skip the poll.
        self._processed_jobs_this_step = True
        self._process_finished_jobs()
        state = self._get_req_state(req_context)

        # Step 2: Store to primary tier (new chunks only).
        # Cascading of these newly-stored chunks to participating tiers
        # happens later in complete_store(), after the GPU→Primary transfer
        # completes.
        if drain:
            skip_tiers = state.skip_cascade_tiers
            drain = not any(
                (skip_tiers is None or tier_idx not in skip_tiers)
                and tier.access_mode.can_read
                and tier.access_mode.can_write
                for tier_idx, tier in enumerate(self.secondary_tiers)
            )
        primary_result = self.primary_tier.prepare_store(
            keys, positions, req_context, trigger=trigger, drain=drain
        )

        if primary_result is None:
            return None

        if primary_result.keys_to_store:
            state.pending_primary_store_keys += len(primary_result.keys_to_store)
            # A queued promotion skips a key this store writes, so the store
            # holds that key's slot instead.
            self._unallocated_promotion_keys.difference_update(
                primary_result.keys_to_store
            )

        # Step 3: For request-level tiers, cascade chunks already in primary
        request_level_tiers = state.request_level_tiers
        if request_level_tiers:
            # Keys to store cascade once stored, and keys to retry when offered
            # again.
            deferred_keys = set(primary_result.keys_to_store)
            deferred_keys.update(primary_result.keys_to_retry)
            keys_already_in_primary = tuple(k for k in keys if k not in deferred_keys)
            if keys_already_in_primary:
                self._cascade_existing_chunks_to_request_level_tiers(
                    keys_already_in_primary,
                    key_positions(keys, positions),
                    req_context,
                    request_level_tiers,
                )
                self._maybe_finalize_request(req_context.req_id)

        return primary_result

    def _cascade_existing_chunks_to_request_level_tiers(
        self,
        keys: Sequence[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
        request_level_tiers: set[int],
    ) -> None:
        """For tiers that requested request-level policy, submit_store() for
        chunks that are already present in the primary tier.

        A key whose primary write is still in flight (HIT_PENDING) cannot be
        dropped: prepare_store already excluded it as present, and the
        scheduler advances past its chunk, so no path offers it again. Park it
        instead. MISS keys are dropped, since nothing is there to read.

        The primary tier resolves every key it holds, so RETRY cannot reach
        here. Parking on it would have no guarantee of ever draining, which is
        what makes parking HIT_PENDING safe, so it is rejected rather than
        guessed at.
        """
        state = self._req_state[req_context.req_id]
        ready_keys = []
        for key, result in zip(keys, self.primary_tier.lookup(keys, req_context)):
            if result is LookupResult.HIT:
                ready_keys.append(key)
            elif result is LookupResult.HIT_PENDING:
                state.pending_cascade_keys.append(key)
                if (position := positions.get(key)) is not None:
                    state.pending_cascade_positions[key] = position
            else:
                assert result is LookupResult.MISS, (
                    f"primary tier returned {result} for a cascade key"
                )
        if not ready_keys:
            return

        for tier_idx in request_level_tiers:
            self._cascade_to_tier(tier_idx, ready_keys, positions, req_context)

    def _flush_pending_cascades(self) -> None:
        """Retry request-level cascades parked on an in-flight primary write.

        A parked key always resolves, to HIT or to MISS, so the set drains and
        a request cannot be held from finalization forever.
        """
        for req_id, state in list(self._req_state.items()):
            if not state.pending_cascade_keys:
                continue
            assert state.request_level_tiers
            keys, state.pending_cascade_keys = state.pending_cascade_keys, []
            positions, state.pending_cascade_positions = (
                state.pending_cascade_positions,
                {},
            )
            self._cascade_existing_chunks_to_request_level_tiers(
                keys, positions, state.req_context, state.request_level_tiers
            )
            self._maybe_finalize_request(req_id)

    def complete_store(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        success: bool = True,
    ) -> None:
        """Mark chunks as done storing from GPU to primary tier.

        This is where secondary tier cascading happens — after chunks are
        confirmed to be in the primary tier, they are cascaded to secondary
        tiers that accept stores for this request.

        For each secondary tier:
        1. Call primary.prepare_read() to get LoadStoreSpec AND increment
           ref_cnt (protecting chunks during async transfer)
        2. Call tier.submit_store() to start async transfer: primary→secondary
        3. Track the job in _store_jobs dictionary

        Args:
            keys: Chunks that finished storing.
            positions: The positions given to the matching prepare_store().
            req_context: Per-request context forwarded to primary.prepare_read().
            trigger: The trigger given to the matching prepare_store().
            success: Whether the GPU→primary transfer succeeded.

        """
        req_id = req_context.req_id
        state = self._get_req_state(req_context)

        # Step 1: Complete store in primary tier (makes chunks loadable)
        dropped_keys = self.primary_tier.complete_store(
            keys, positions, req_context, trigger=trigger, success=success
        )
        if success:
            self._pin_for_plans(keys)

        stored = keys
        if success and dropped_keys:
            # Invalidated keys were dropped instead of stored.
            dropped = set(dropped_keys)
            stored = [key for key in keys if key not in dropped]
        if success and stored:
            # A resumed ON_HIT offer can park this request's own pending
            # compute write. The cascade below already covers those keys.
            if state.pending_cascade_keys:
                completed = set(stored)
                state.pending_cascade_keys = [
                    key for key in state.pending_cascade_keys if key not in completed
                ]
                for key in completed:
                    state.pending_cascade_positions.pop(key, None)
            # Each participating tier gets its own pin for the async transfer.
            skip_tiers = state.skip_cascade_tiers
            position_of = None
            for tier_idx, tier in enumerate(self.secondary_tiers):
                if skip_tiers is not None and tier_idx in skip_tiers:
                    continue
                # An earlier request computed a hit's chunks, so only a
                # request-level tier takes them.
                if trigger is StoreTrigger.ON_HIT and (
                    state.request_level_tiers is None
                    or tier_idx not in state.request_level_tiers
                ):
                    continue
                if not tier.access_mode.can_write:
                    continue
                if position_of is None:
                    position_of = key_positions(keys, positions)
                self._cascade_to_tier(tier_idx, stored, position_of, req_context)

        # Note: The async transfers are now in flight. Their completion is
        # tracked via get_finished_jobs() / _maybe_process_finished_jobs().
        assert state.pending_primary_store_keys >= len(keys)
        state.pending_primary_store_keys -= len(keys)
        self._maybe_finalize_request(req_id)

    def _quarantine_store(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        """Hold the primary chunks: a late write may still reach them."""
        self.primary_tier.quarantine_store(keys)
        req_id = req_context.req_id
        state = self._get_req_state(req_context)
        assert state.pending_primary_store_keys >= len(keys)
        state.pending_primary_store_keys -= len(keys)
        self._maybe_finalize_request(req_id)

    def _claim(
        self,
        keys: Collection[OffloadKey],
        positions: Mapping[OffloadKey, int],
        req_context: ReqContext,
        tier_idx: int,
        *,
        kind: JobKind,
        promote: bool = True,
    ) -> ClaimResult:
        """Shared claim path. `tier_idx` is excluded from promotion discovery."""
        assert kind is not JobKind.PROMOTION
        keys = list(dict.fromkeys(keys))

        resident: list[OffloadKey] = []
        pending: list[OffloadKey] = []
        missing: list[OffloadKey] = []
        to_promote: list[tuple[int, OffloadKey]] = []

        for key, result, source_tier in self._locate(
            keys, req_context, tier_idx, promote=promote
        ):
            if result is LookupResult.HIT:
                resident.append(key)
            elif result is LookupResult.HIT_PENDING:
                if source_tier is None:
                    pending.append(key)
                else:
                    to_promote.append((source_tier, key))
            else:
                (pending if result is LookupResult.RETRY else missing).append(key)

        job: TieringTransferJob | None = None
        # Pin residents now: a promotion claims its primary slot later, when it
        # materializes, and that allocation can evict idle chunks.
        if resident:
            # A serve claim is not a local load: pin without touching the
            # request's recency.
            primary_chunks_spec = self.primary_tier.prepare_read(resident, req_context)
            assert isinstance(primary_chunks_spec, CPULoadStoreSpec)
            job = TieringTransferJob(
                kind=kind,
                job_id=self._next_job_id(),
                req_context=req_context,
                keys=resident,
                chunk_ids=primary_chunks_spec.chunk_ids,
                positions=positions,
            )
            self._register_job(job, tier_idx)

        rejected: list[OffloadKey] = []
        # A key the primary tier cannot fit is rejected.
        num_pending_residents = (
            self._count_pending_evictable_residents() if to_promote else 0
        )
        for source_tier, key in to_promote:
            if self._initiate_promotion(
                source_tier,
                key,
                positions.get(key),
                req_context,
                num_pending_residents=num_pending_residents,
            ):
                pending.append(key)
            else:
                rejected.append(key)
        return ClaimResult(job, pending, missing, rejected)

    @override
    def on_new_request(
        self,
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
    ) -> RequestOffloadingContext:
        """Query each secondary tier for its offload policy preference.

        Returns REQUEST_LEVEL if ANY secondary tier wants request-level.
        Record request-level and cascade opt-out decisions separately.
        """
        state = RequestState(req_context=req_context)
        self._metrics.on_new_request(req_context)
        for tier_idx, tier in enumerate(self.secondary_tiers):
            if tier_idx == exclude_tier_idx:
                continue
            tier_ctx = tier.on_new_request(req_context)
            if not tier_ctx.receives_stores:
                if state.skip_cascade_tiers is None:
                    state.skip_cascade_tiers = set()
                state.skip_cascade_tiers.add(tier_idx)
            if tier_ctx.policy == OffloadPolicy.REQUEST_LEVEL:
                if state.request_level_tiers is None:
                    state.request_level_tiers = set()
                state.request_level_tiers.add(tier_idx)
        self.primary_tier.on_new_request(req_context)
        self._req_state[req_context.req_id] = state

        policy = (
            OffloadPolicy.REQUEST_LEVEL
            if state.request_level_tiers
            else OffloadPolicy.CHUNK_LEVEL
        )
        return RequestOffloadingContext(policy=policy)

    @override
    def on_request_keys(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> None:
        self.primary_tier.on_request_keys(keys, positions, req_context)
        for tier in self.secondary_tiers:
            tier.on_request_keys(keys, positions, req_context)

    @override
    def on_request_finished(
        self,
        req_context: ReqContext,
        *,
        exclude_tier_idx: int | None = None,
    ) -> None:
        self.primary_tier.on_request_finished(req_context)
        state = self._get_req_state(req_context)
        state.is_finished = True
        # A plan that never reached prepare_load gives its pins back now.
        self._release_plan(req_context.req_id)
        self._cancel_request_promotions(req_context.req_id)
        self._maybe_finalize_request(req_context.req_id, exclude_tier_idx)

    def _maybe_cancel_promotion(self, job_id: JobId) -> None:
        job_meta = self._jobs[job_id]
        transfer_job = job_meta.transfer_job
        assert transfer_job.is_promotion
        if transfer_job.maybe_cancel():
            assert not transfer_job.is_materialized()
            # Cancellation prevents materialization. Safe to update
            # inflight promotion keys book-keeping.
            self._forget_promotions(transfer_job.requested_keys)
            self._maybe_update_plan_sources(job_meta, transfer_job.requested_keys)

    def _cancel_request_promotions(self, req_id: str) -> None:
        """Stop a finished request's promotions before they materialize.

        Drops queued (not yet submitted) promotions and cancels
        unmaterialized in-flight promotion jobs.
        """
        self._drop_queued_promotions(req_id)

        # Cancel submitted promotions, that are still unmaterialized
        # for the request.
        state = self._req_state[req_id]
        for job_id in state.promotion_job_ids:
            self._maybe_cancel_promotion(job_id)

    def _maybe_finalize_request(
        self,
        req_id: str,
        exclude_tier_idx: int | None = None,
    ) -> None:
        """Finalize secondary tiers once no more cascades can be submitted.

        Their finalization is delayed until pending GPU->primary stores
        finish, since those callbacks may still submit secondary stores.
        """
        state = self._req_state[req_id]
        if not state.is_finished:
            return
        if state.pending_primary_store_keys != 0:
            return
        if state.pending_cascade_keys:
            return
        if any(req_id in queue for queue in self._paused_cascades):
            return

        for tier_idx, tier in enumerate(self.secondary_tiers):
            if tier_idx == exclude_tier_idx:
                continue
            tier.on_request_finished(state.req_context)
        self._metrics.on_request_finished(state.req_context)
        del self._req_state[req_id]
        self._promotion_failed_requests.discard(req_id)
        self._ready_lookups.discard(req_id)
        self._issued_lookups.discard(req_id)

    @override
    def on_step_end(self, context: StepEndContext) -> StepResult:
        for transfer in context.transfers:
            if transfer.fatal:
                # A fatal load is terminal in the worker, so it never completes.
                assert transfer.trigger is not None
                self._quarantine_store(transfer.keys, transfer.req_context)
                continue
            if transfer.trigger is None:
                self.complete_load(transfer.keys, transfer.req_context)
            else:
                self.complete_store(
                    transfer.keys,
                    transfer.positions,
                    transfer.req_context,
                    trigger=transfer.trigger,
                    success=transfer.success,
                )
        return StepResult(
            pending=self.has_pending_work(),
            events=list(self.take_events()),
            stats=self.get_stats(),
        )

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> bool:
        """End-of-schedule hook: process finished jobs, flush deferred
        promotions, and reset the per-step gate.

        Called once per scheduler step, as the last manager call of the step,
        from OffloadingConnectorScheduler.build_connector_meta().
        """
        # Catch-all poll: guarantees jobs are processed even on steps where
        # lookup()/prepare_store() were never called (e.g. no requests
        # scheduled but a tier still has_pending_work()).
        self._maybe_process_finished_jobs()

        for tier in self.secondary_tiers:
            tier.serve_external_requests(self._tier_parents[tier])

        # A plan whose request was not scheduled this step must not hold pins
        # while it waits for device blocks. A plan still waiting for one of its
        # chunks to land (its own promotion, or another request's promotion or
        # store) keeps them: it waits on data, and dropping the pins only
        # invites evictions that the next commit would have to repair.
        # Release before the flush, so a promotion that claims its slot as it is
        # submitted finds the space these pins held.
        live = context.live_plan_req_ids
        for req_id, req_state in self._req_state.items():
            req_state.admitted_promo_tiers_this_step = None
            if req_id in live or not req_state.commit_pins:
                continue
            if self._plan_has_pending_key(req_state):
                continue
            self._unpin(req_state, list(req_state.commit_pins))

        # Retries may queue promotions; submit them after the release above,
        # so a promotion finds the space those pins held.
        try:
            self._process_ready_lookups()
            flushed = self._flush_pending_promotions()
            self._issued_lookups.difference_update(flushed)
        finally:
            # Keep the gate shut through the drain so its commit_hits() calls
            # skip a second tier poll.
            self._processed_jobs_this_step = False
        self._promotion_failed_requests.difference_update(context.preempted_req_ids)
        for req_id in context.preempted_req_ids:
            if (state := self._req_state.get(req_id)) is not None:
                state.restart_promotion_attempts()

        # Keys parked by this step's prepare_store cannot have completed yet, so
        # they are simply re-parked here and retried on the next step. That is
        # safe: _maybe_finalize_request() holds off while pending_cascade_keys is
        # non-empty, so nothing finalizes early and the list still drains.
        self._flush_pending_cascades()
        self._flush_paused_cascades()
        self.primary_tier.on_schedule_end(context)
        for tier in self.secondary_tiers:
            tier.on_schedule_end(context)

        for req_id in context.new_req_ids:
            state = self._req_state.get(req_id)
            if state is None:
                continue
            self._metrics.on_request_allocated(state.req_context)

        return self.has_pending_work()

    def has_pending_work(self) -> bool:
        """Report whether outstanding work needs an engine step to finish.

        Work a live tier-poll thread finishes on its own, other than
        promotions, is excluded, so an engine that only serves peers can go
        idle.
        """
        if self._polled_tiers:
            # Without a live thread, or with another tier a peer lookup can
            # promote from, only a step makes progress.
            thread = self._tier_poll_thread
            if thread is None or not thread.is_alive() or len(self.secondary_tiers) > 1:
                return True
            # Promotions emit stored events; see StepResult.pending.
            return (
                any(state.pending_cascade_keys for state in self._req_state.values())
                or any(self._paused_cascades)
                or any(job.transfer_job.is_promotion for job in self._jobs.values())
            )
        return (
            bool(self._jobs)
            or bool(self._deferred_releases)
            or any(state.pending_cascade_keys for state in self._req_state.values())
            or any(self._paused_cascades)
            or any(tier.has_pending_work() for tier in self.secondary_tiers)
        )

    def take_events(self) -> Iterable[OffloadingEvent]:
        """Yield events owned by the primary and secondary tiers.

        Yields:
            New OffloadingEvents collected by each tier since the last call.

        """
        yield from self.primary_tier.take_events()
        for tier in self.secondary_tiers:
            yield from tier.take_events()

    @override
    def reset_cache(
        self, flushed_keys: Collection[OffloadKey] = (), *, reset_id: int = 0
    ) -> None:
        """Reset transfer bookkeeping and primary-tier cache.

        Called during sleep, weight update, or resume. Each secondary tier
        drains its in-flight transfers via drain_jobs() so no tier I/O is
        touching primary memory before the primary tier is reset. A stuck
        tier will block here visibly — preferable to silent corruption
        from reusing primary slots while a transfer is mid-copy.

        Secondary tiers are intentionally not reset: persistent stores
        (FS, network) keep their data across resets. Active request state is
        retained so those requests can continue after the reset; finished
        requests are finalized and removed.

        `flushed_keys` are passed to the primary tier so chunks of in-flight
        worker transfers stay off its free list until on_reset_flushed(),
        preventing both new stores and promotions from reusing them while a
        worker may still read or write them.
        """
        for tier in self.secondary_tiers:
            tier.drain_jobs()
        # All tier I/O has stopped; consume their completion notifications
        # so manager bookkeeping is consistent before the primary reset.
        self._process_finished_jobs()
        assert not self._jobs
        assert not self._deferred_releases, (
            "drain_jobs() returned with deferred releases still pending"
        )

        # _inflight_promotion_keys are updated as soon as promotions are initiated.
        # Work in _pending_load_submissions are never submitted (cleared below).
        for _, pending_by_ctx in self._pending_load_submissions.items():
            for entry in pending_by_ctx.values():
                self._forget_promotions(entry.keys)
        assert not self._inflight_promotion_keys, (
            "inflight promotion keys survived drain + pending-submission removal"
        )

        # Deferred promotion submissions reserve primary slots that the
        # reset below invalidates; their submit_load() has not yet been
        # called so no tier I/O is touching that memory.
        self._pending_load_submissions.clear()
        self._ready_lookups.clear()
        self._issued_lookups.clear()
        for state in self._req_state.values():
            state.plan_sources.clear()
            state.pending_commit = None
            state.commit_pins.clear()
            state.skip_lookup_tiers = None
            state.skip_promo_tiers = None
            state.resolved_keys_before_tier = None
            state.all_resolved_keys_before_tier = None
            state.admitted_promo_tiers_this_step = None
            state.restart_promotion_attempts()
        self._promotion_failed_requests.clear()
        self._metrics.assert_idle()

        for queue in self._paused_cascades:
            queue.clear()
        finished_req_ids = []
        for req_id, state in self._req_state.items():
            state.pending_primary_store_keys = 0
            state.pending_cascade_keys.clear()
            state.pending_cascade_positions.clear()
            if not state.is_finished:
                continue
            for tier in self.secondary_tiers:
                tier.on_request_finished(state.req_context)
            self._metrics.on_request_finished(state.req_context)
            finished_req_ids.append(req_id)

        self.primary_tier.reset_cache(flushed_keys, reset_id=reset_id)

        for req_id in finished_req_ids:
            del self._req_state[req_id]
        self._processed_jobs_this_step = False

        for tier in self.secondary_tiers:
            if tier.bp_detector is not None:
                tier.bp_detector.reset()
        for i in range(len(self._tier_active_promotions)):
            self._tier_active_promotions[i] = 0
            self._tier_last_promo_at[i] = 0.0
            self._tier_store_pause_started_at[i] = None

    @override
    def on_reset_flushed(
        self, fatal_keys: Collection[OffloadKey] = (), *, reset_id: int = 0
    ) -> None:
        self.primary_tier.on_reset_flushed(fatal_keys, reset_id=reset_id)

    def get_stats(self) -> OffloadingStats | None:
        stats = self.primary_tier.get_stats()

        if stats is not None and stats.is_empty():
            stats = None

        self._metrics.record_backpressure(self.secondary_tiers)
        self._metrics.record_tier_ready(self.secondary_tiers)
        metrics_stats = self._metrics.take_stats()
        if metrics_stats is not None:
            if stats is None:
                stats = metrics_stats
            else:
                stats.aggregate(metrics_stats)

        for tier in self.secondary_tiers:
            tier_stats = tier.get_stats()
            if tier_stats is None or tier_stats.is_empty():
                continue
            self._metrics.add_tier_label(self._tier_index[tier], tier_stats)
            if stats is None:
                stats = tier_stats
            else:
                stats.aggregate(tier_stats)

        return stats

    @override
    def config_info(self) -> Sequence[ConfigInfoMapping]:
        """Return one mapping for each tier, primary tier first, with TIER_LABEL.

        Raises:
            ValueError: If the primary tier returns more than one mapping.

        """
        (primary_info,) = self.primary_tier.config_info()
        primary_tier_info = dict(primary_info)
        primary_tier_info[TIER_LABEL] = self._metrics.primary_tier_label[0]
        tier_infos = [primary_tier_info]

        for tier in self.secondary_tiers:
            tier_info = dict(tier.config_info())
            tier_info[TIER_LABEL] = self._metrics.tier_label(self._tier_index[tier])[0]
            tier_infos.append(tier_info)

        return tier_infos

    @override
    def shutdown(self) -> None:
        """Shut down secondary tiers before releasing primary resources.

        Stops the tier-poll thread first: it drives tier transports, and
        tearing one down underneath it (closing a socket, destroying a ZMQ
        context) can take the process down rather than raise. If the thread
        will not exit, hold the manager lock across tier teardown so it cannot
        be mid-round, and raise if even that is unavailable -- tearing a tier
        down under a live round risks a crash, and skipping it silently would
        leak the primary's shared memory region.

        Unlike every other manager method, call this WITHOUT holding
        self.lock: it takes the lock itself, which is not reentrant, and the
        tier-poll thread needs the lock free to notice the stop request
        and exit. A caller that does hold it only gets the RuntimeError above,
        after waiting out the timeout.

        Every secondary tier is given a shutdown attempt. If any shutdown
        fails, preserve the primary mmap because a failed tier may still use it.
        """
        self._stop_tier_poll_thread()
        if self._tier_poll_thread is not None:
            if not self._lock.acquire(timeout=_TIER_POLL_JOIN_TIMEOUT_S):
                raise RuntimeError(
                    "KV offload tier-poll thread is still running and the "
                    "manager lock is unavailable; secondary tiers were not "
                    "shut down. shutdown() must be called without holding "
                    "manager.lock."
                )
            try:
                self._shutdown_tiers()
            finally:
                self._lock.release()
            return
        self._shutdown_tiers()

    def _shutdown_tiers(self) -> None:
        failed = False
        for tier_idx, tier in enumerate(self.secondary_tiers):
            try:
                tier.shutdown()
            except Exception:
                failed = True
                logger.exception(
                    "Failed to shut down secondary tier #%d "
                    "(tier_type=%s, impl_class=%s)",
                    tier_idx,
                    tier.tier_type,
                    type(tier).__name__,
                )

        if not failed:
            self.primary_tier.shutdown()
