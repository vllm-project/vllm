# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Core abstractions for KV cache offloading in vLLM v1."""

from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, fields
from enum import Enum, auto
from typing import (
    Any,
    ClassVar,
    Generic,
    NamedTuple,
    NewType,
    Protocol,
    runtime_checkable,
)

import numpy as np
import torch
from typing_extensions import TypeVar

from vllm.v1.kv_hints import KvHintsEnvelope
from vllm.v1.kv_offload.config import (
    OffloadAccessMode,
    OffloadingConfig,
    get_bool_option,
)
from vllm.v1.kv_offload.stats import OffloadingStats
from vllm.v1.metrics.cache_hit_source import CacheHitSource

# `OffloadKey` identifies an offloaded block. It combines a block hash with
# its KV cache group index, encoded as raw bytes to avoid tuple GC overhead.
# Use the helper functions below to construct / decompose keys.
OffloadKey = NewType("OffloadKey", bytes)


def make_offload_key(block_hash: bytes, group_idx: int) -> OffloadKey:
    """Pack a block hash and group index into an `OffloadKey`."""
    return OffloadKey(block_hash + group_idx.to_bytes(4, "big", signed=False))


def get_offload_block_hash(key: OffloadKey) -> bytes:
    """Extract the block hash from an `OffloadKey`."""
    return key[:-4]


def get_offload_group_idx(key: OffloadKey) -> int:
    """Extract the group index from an `OffloadKey`."""
    return int.from_bytes(key[-4:], "big", signed=False)


class Medium(Enum):
    """Storage medium of an offloading tier."""

    CPU = "CPU"
    STORAGE = "STORAGE"


class KVCacheAccess(Enum):
    """How an offloading worker accesses the device KV cache."""

    IN_PROCESS = auto()
    """In-process only (torch ops, copy kernels): any allocation works."""

    REGISTERS = auto()
    """Registers it with an I/O library: one physical allocation per segment."""


class Locality(Enum):
    """Locality of a tier's storage relative to the publishing instance."""

    LOCAL = "LOCAL"
    REMOTE = "REMOTE"


class TierMatcher(NamedTuple):
    medium: Medium | None = None
    locality: Locality | None = None

    def matches(self, medium: Medium | None, locality: Locality | None) -> bool:
        medium_matches = self.medium is None or medium is None or self.medium == medium
        locality_matches = (
            self.locality is None or locality is None or self.locality == locality
        )
        return medium_matches and locality_matches


@dataclass(frozen=True, slots=True)
class TierFilter:
    """Per-request filter controlling which tiers participate."""

    matchers: tuple[TierMatcher, ...] = ()

    ALL: ClassVar["TierFilter"]

    def allows(self, medium: Medium | None, locality: Locality | None) -> bool:
        if self is TierFilter.ALL:
            return True
        return any(m.matches(medium, locality) for m in self.matchers)


TierFilter.ALL = TierFilter(matchers=(TierMatcher(),))


@dataclass(frozen=True, slots=True)
class ReqContext:
    """Call-scoped request metadata passed to the offloading manager."""

    req_id: str
    kv_transfer_params: dict[str, Any] | None = None
    kv_hints: KvHintsEnvelope | None = None
    # Stable session identity the caller set on the request, if any. Keyword
    # only: a positional field here would shift `load_tier_filter`.
    session_id: str | None = field(default=None, kw_only=True)
    load_tier_filter: TierFilter = TierFilter.ALL
    # Scheduler's computed token count, including in-flight work.
    num_computed_tokens: int | None = None
    # Scheduled tokens whose output has not yet been processed.
    num_in_flight_tokens: int | None = None
    # Number of prompt tokens.
    num_prompt_tokens: int | None = None
    # Number of prompt and output tokens, excluding speculative tokens.
    num_tokens: int | None = None


class LookupResult(Enum):
    """Result of OffloadingManager.lookup()."""

    MISS = auto()
    HIT = auto()
    HIT_PENDING = auto()
    RETRY = auto()


class OffloadingParent(ABC):
    """The connector-side layer above the offloading manager.

    The manager calls it for operations it cannot perform itself. A call is a
    request, not a completion barrier: the caller may not depend on the work
    having finished when it returns.
    """

    @abstractmethod
    def refresh_request(self, req_id: str) -> None:
        """Ask for a deferred lookup on this request to be retried.

        The implementation retries the deferred lookup and commits the
        resulting load plan, unless that plan is readable and the connector
        leaves readable hits uncommitted. It does not report completion; the
        caller may not assume the work has run when it returns. Requests with
        no deferred lookup are skipped.
        """

    @abstractmethod
    def lookup(
        self, keys: Sequence[OffloadKey], req_context: ReqContext
    ) -> Sequence[LookupResult]:
        """Whether the device holds each of `keys`, one result per key.

        HIT if every block of the chunk is prefix-cached and computed, MISS if
        not, RETRY if the answer is not available yet; ask again later. RETRY
        is for an asynchronous parent. Advisory: blocks may be evicted at any
        time. Callable from any thread under the manager lock; it never waits
        on the scheduler. Discovery only: no pins.
        """

    @abstractmethod
    def request_store(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        """Ask the parent to store the device copies of `keys` into the manager.

        At its next step, the parent calls
        `prepare_store(keys, positions, req_context, trigger=StoreTrigger.ON_DEMAND)`
        with the positions it reads from the device, for the keys the device
        still holds; a key it does not hold, or whose position it cannot tell,
        is dropped with no such call and no error. No on_request_keys() report
        precedes this prepare_store(), and a key the manager declines in it
        (absent from keys_to_store, including keys_to_retry) is not offered
        again. `req_context` must name a request the manager keeps tracking
        until the store completes. Does not call the manager. Scheduler thread
        only.
        """


class StoreTrigger(Enum):
    """Why the connector asks the manager to store the keys."""

    # The chunks are complete. The eager store.
    ON_COMPUTE = "on_compute"
    # The chunks a request hit. Refreshes the ones the manager holds and
    # stores the ones it lost. Internal: it accompanies ON_COMPUTE.
    ON_HIT = "on_hit"
    # The KV cache manager hands off a state block that is about to be reused.
    # The source is short-lived, so the store cannot be postponed.
    ON_HANDOFF = "on_handoff"
    # The request is preempted and its GPU blocks are about to be freed.
    ON_PREEMPTION = "on_preemption"
    # A consumer demanded keys that only the device holds.
    ON_DEMAND = "on_demand"


class OffloadPolicy(Enum):
    # Offload only newly-computed chunks as they arrive; prefix-hit
    # chunks (already offloaded by a prior request) are skipped.
    CHUNK_LEVEL = "chunk_level"
    # Offload all chunks for the request, including prefix hits.
    # Used by tiers that need the complete KV context for a request.
    REQUEST_LEVEL = "request_level"


@dataclass(slots=True)
class RequestOffloadingContext:
    policy: OffloadPolicy = OffloadPolicy.CHUNK_LEVEL


class ScheduleEndContext(NamedTuple):
    """Per-step scheduling info passed to on_schedule_end()."""

    # Request IDs scheduled for the first time this step.
    new_req_ids: Collection[str]
    # Request IDs preempted this step.
    preempted_req_ids: Collection[str]
    # Requests whose committed plan stays live this step: those scheduled,
    # and those whose async load was accepted but deferred. A plan whose
    # request is absent releases its commit pins.
    live_plan_req_ids: Collection[str]


class CommittedHits(NamedTuple):
    """A committed load set, returned by OffloadingManager.commit_hits()."""

    # The tier each key is read from.
    sources: Mapping[OffloadKey, CacheHitSource]
    # Every key can be read now. Otherwise the caller commits the same keys
    # again later and loads them once they are.
    readable: bool


class LoadStoreSpec:
    """Metadata that encapsulates information allowing a worker
    to load, and optionally also to store, blocks of KV data.
    """


_LoadStoreSpecT = TypeVar("_LoadStoreSpecT", bound=LoadStoreSpec, default=LoadStoreSpec)


@runtime_checkable
class SupportsChunkSelection(Protocol):
    """Select destination chunks by index in PrepareStoreOutput.keys_to_store."""

    def select_chunks(self, indices: Sequence[int]) -> LoadStoreSpec: ...


@dataclass(slots=True)
class PrepareStoreOutput(Generic[_LoadStoreSpecT]):
    # Accepted keys in offered order. When store_spec implements
    # SupportsChunkSelection, keys are unique with one destination chunk per key.
    keys_to_store: list[OffloadKey]
    store_spec: _LoadStoreSpecT
    evicted_keys: list[OffloadKey]
    # Offered keys to offer again because the manager had no room. Within a
    # group (get_offload_group_idx), they are the offered keys from the first
    # one that did not fit on, by token position, including keys that are
    # already stored. Disjoint from keys_to_store.
    keys_to_retry: list[OffloadKey] = field(default_factory=list)


@dataclass(slots=True)
class OffloadingEvent:
    keys: list[OffloadKey]
    medium: Medium
    # True if blocks are removed, False if stored
    removed: bool
    locality: Locality | None = None
    # Secondary tier identifier that generated the event, or None for primary.
    ownership: str | None = None
    removal_expected: bool = False
    # Failed allocations release metadata without announcing a public eviction.
    metadata_only: bool = False
    # Originating request ID and per-key end-token positions for stored events.
    # A key without a recorded position has None.
    req_id: str | None = None
    positions: list[int | None] | None = field(default=None, repr=False)

    @classmethod
    def stored(
        cls,
        keys: Collection[OffloadKey],
        positions: Sequence[int | None],
        req_context: ReqContext,
        medium: Medium,
        locality: Locality | None = None,
        removal_expected: bool = False,
    ) -> "OffloadingEvent":
        """Build the stored event for keys a request stored."""
        return cls(
            keys=list(keys),
            medium=medium,
            removed=False,
            locality=locality,
            removal_expected=removal_expected,
            req_id=req_context.req_id,
            positions=list(positions),
        )


@dataclass(frozen=True, slots=True)
class CompletedTransfer:
    """A store or load job that every worker has finished."""

    keys: Sequence[OffloadKey]
    # The positions given to prepare_store() or prepare_load() for `keys`.
    positions: Sequence[int]
    req_context: ReqContext
    # The trigger given to prepare_store(), or None for a load.
    trigger: StoreTrigger | None
    # False if a worker reported the job as failed.
    success: bool = True
    # The failure was fatal: the job's memory must not be released or reused.
    fatal: bool = False


@dataclass(frozen=True, slots=True)
class StepEndContext:
    """Completion info passed to on_step_end()."""

    # The jobs workers finished since the previous call, in report order.
    transfers: Sequence[CompletedTransfer] = ()


@dataclass(frozen=True, slots=True)
class StepResult:
    """What on_step_end() reports to the connector."""

    # Whether the engine must keep stepping with no requests scheduled.
    # Must stay True while any job the manager runs can still emit stored
    # events: once False, the connector drops the contexts of removed requests.
    pending: bool = False
    # Events collected since the previous StepResult, in emission order.
    events: list[OffloadingEvent] = field(default_factory=list)
    # Metrics collected since the previous StepResult, or None if disabled.
    stats: OffloadingStats | None = None


"""
OffloadingManager class for managing KV data offloading in vLLM v1

This class runs in the scheduler, tracks which blocks are offloaded
and their address.

The class provides the following primitives:
    lookup() - check whether the given blocks are offloaded and ready.
    prepare_load() - prepare given blocks to be read.
        The given blocks will be protected from eviction.
        This function returns a LoadSpec which encapsulates
        information required for performing the load.
    prepare_store() - prepare the given blocks to be written.
        Returns a StoreSpec encapsulating offloading information,
        as well as a list of blocks that were evicted as a result.
    on_step_end() - completes the loads and stores workers finished, and
        returns the manager's pending work, events and stats.

Exclusion:
    lock is a context manager guarding a manager's whole state subtree: the
    manager itself, every tier it composes, and any front-end state those
    tiers own. Manager methods never take the lock themselves, so a caller
    holds it across as many operations as its invariants need -- notably a
    lookup() HIT and the prepare_load() that pins the result, which must not
    be separated by another thread's eviction. The default is a no-op;
    managers that can be entered from more than one thread supply a real
    lock.
"""


@dataclass(frozen=True, slots=True)
class OffloadingMetricMetadata:
    documentation: str
    labelnames: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OffloadingCounterMetadata(OffloadingMetricMetadata):
    pass


@dataclass(frozen=True, slots=True)
class OffloadingGaugeMetadata(OffloadingMetricMetadata):
    # Gauge-only in prometheus_client: how MultiProcessCollector merges samples
    # written by different API-server processes. Offloading stats reach one
    # frontend per step as complete per-engine snapshots, so the freshest write
    # is the correct value and summing would multiply it by the number of
    # participating frontends.
    multiprocess_mode: str = "mostrecent"


@dataclass(frozen=True, slots=True)
class OffloadingHistogramMetadata(OffloadingMetricMetadata):
    buckets: tuple[float, ...] | None = None


@dataclass(frozen=True, slots=True)
class OffloadingKVEventsConfig:
    # Global vLLM KV event publishing flag. When false, connector-specific
    # event capture must stay inert because take_events() is not drained.
    enable_kv_cache_events: bool
    # OffloadingConnector opt-in for self-describing BlockStored payloads.
    # Effective only when enable_kv_cache_events is true.
    self_describing_kv_events: bool
    primary_removal_expected: bool = True


# The labels of one info metric series: a label name mapped to its value.
ConfigInfoMapping = Mapping[str, str | int | float | bool]


@dataclass(frozen=True, slots=True)
class ConfigInfo:
    """Static facts that one component publishes on vllm:kv_offload_config_info.

    Each field is one label. The OffloadingSpec declares the names with
    config_info_keys(), and the OffloadingManager fills the values with
    as_config_info(). A declared name that the manager does not fill reads
    empty, and an undeclared name is dropped. The values must stay fixed for
    the process lifetime. Document each field in
    docs/features/kv_offloading_usage.md. See CPUOffloadingInfo for an example.
    """

    @classmethod
    def config_info_keys(cls) -> tuple[str, ...]:
        """Return one label name for each field, in field order."""
        return tuple(info.name for info in fields(cls))

    def as_config_info(self) -> ConfigInfoMapping:
        """Return the label values. A None value becomes "None", not empty."""
        values = (getattr(self, info.name) for info in fields(self))
        return {
            key: "None" if value is None else value
            for key, value in zip(self.config_info_keys(), values)
        }


class OffloadingManager(ABC):
    @property
    def lock(self) -> AbstractContextManager[Any]:
        """Context manager granting exclusive access to this manager's state.

        Scope is the manager, every tier it composes, and any front-end state
        those tiers own (e.g. a tier's async lookup front end). Every caller of
        an OffloadingManager method, except shutdown(), must hold it. Manager
        methods never enter it themselves, so a caller may hold it across an
        arbitrary sequence of operations -- which is required wherever one call
        establishes a fact a later call relies on, such as a lookup() HIT
        followed by the prepare_load() that pins it.

        The default is a no-op, for managers that are only ever entered from
        one thread. A manager that may be entered from another thread -- its
        own background thread, say -- returns a real lock instead. Callers must
        not assume either: always enter it, and never re-enter it while held,
        since a real lock need not be reentrant.
        """
        return nullcontext()

    @abstractmethod
    def lookup(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
        *,
        record_sync: bool = True,
    ) -> Sequence[LookupResult]:
        """Checks whether the given blocks are offloaded and ready to be read.

        The call is total: it returns exactly one result per key, in order,
        and never stops at a miss or searches for a window. Those scan rules
        depend on the group type and stay with the caller, which also decides
        how the keys are sliced and paged. A batch may probe past the point
        where the caller's scan stops, so a manager can be asked about keys
        that will not be loaded; work it does ahead of that stop must stay
        discovery-only, with no pins or reservations. A key is addressed by
        its value alone: lookup must not depend on per-key positions carried
        by the request context.

        Args:
            keys: the keys identifying the blocks to look up.
            req_context: per-request context (e.g. kv_transfer_params).
            record_sync: record blocking lookup time and queried keys. False
                for an off-step refresh, which does not block the scheduler.

        Returns:
            One result per key: HIT if the block is offloaded and ready, MISS
            if not found, HIT_PENDING if found but not yet readable, or RETRY
            if the lookup should be retried later.

        """
        pass

    @abstractmethod
    def commit_hits(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> CommittedHits | None:
        """Commit to reading `keys` after a converged `lookup`.

        The caller looks keys up first, then commits to the set it will read.
        Keys may still be HIT_PENDING; the caller loads them only once all
        are readable, and may learn that by committing the same keys again.
        A manager that must bring a present key into readable memory starts
        that here, all or nothing: if it cannot do so for every such key, it
        commits none of the set.

        Timing: this runs while the request is being considered for
        scheduling, after `on_new_request` and before its device blocks are
        allocated. A set that is readable then may instead be committed once
        they are allocated, right before `prepare_load`. A manager that pins
        reserves the offloaded side only: an unscheduled request's pins are
        released at the end of the step, and its plan at finish or cache
        reset. An empty `keys` releases the plan, so it must be handled as a
        release, not a no-op. A repeat call re-pins recorded keys that are
        readable now.

        Args:
            keys: Every key the load will read.
            positions: each key's end-token position, parallel to `keys`.
            req_context: per-request context (e.g. kv_transfer_params).

        Returns:
            The committed set, or None if it cannot be committed. None means
            the caller prefills; a committed set is never empty, so an empty
            `keys` returns None.

        """
        pass

    @abstractmethod
    def prepare_load(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        """Prepare the given blocks to be read.
        The given blocks will be protected from eviction until
        on_step_end() completes the load.
        It assumes all given blocks are offloaded.

        Args:
            keys: the keys identifying the blocks.
            positions: as for commit_hits().
            req_context: per-request context (e.g. kv_transfer_params).

        Returns:
            A LoadStoreSpec that can be used by a worker to locate and load
            the actual offloaded KV data.

        """
        pass

    @abstractmethod
    def prepare_store(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        drain: bool = False,
    ) -> PrepareStoreOutput | None:
        """Prepare the given blocks to be offloaded.
        Each accepted key is protected from eviction until on_step_end()
        completes its transfer. Disjoint subsets may complete in any order
        and across steps, each with its own outcome.

        Args:
            keys: the keys identifying the blocks.
            positions: as for commit_hits().
            req_context: per-request context (e.g. kv_transfer_params).
            trigger: why the connector asks for the store.
            drain: whether the store continues a finished request's tail. A
                manager that evicts should not evict the request's own chunks
                for it: the suffix cannot be hit without the prefix.

        Returns:
            A PrepareStoreOutput indicating which blocks need storing,
            where to store them (LoadStoreSpec), and list of blocks that
            were evicted as a result. A manager short on room may store
            only some of the keys and report the rest in keys_to_retry,
            under the constraints documented on that field.
            None is returned if the blocks cannot be stored.

        """
        pass

    @abstractmethod
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        """Called when a new request is first seen by the scheduler.

        Returns a RequestOffloadingContext indicating how this request's
        blocks should be offloaded.

        Args:
            req_context: per-request context.

        """
        pass

    def on_request_keys(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> None:
        """Called with the keys a request gained since the previous report.
        One report may take several calls.

        This covers all complete chunks of the request, including those it never
        loads or stores, such as a prefix that is already on the GPU, and any
        other key it selects for a load or a store. It runs before the
        commit_hits() or prepare_store() that first passes the keys, and before
        on_request_finished(), except for an ON_DEMAND store requested through
        the parent's request_store(), which no report precedes. A key is
        reported again only after the request's tokens change. The sequences
        are valid only during the call, so copy what must outlive it.

        Args:
            keys: The new keys.
            positions: Each key's end-token position.
            req_context: Per-request context.

        """
        return

    def on_request_finished(self, req_context: ReqContext) -> None:
        """Called when a request has finished.

        By the time this is called, the scheduler will issue no more
        submit-side calls for this request, such as prepare_store() and
        prepare_load(). on_step_end() may still complete transfers already
        submitted for it afterward.

        This hook does NOT imply the data has been persisted. Asynchronous
        transfers already submitted for this request may still be in flight.
        Managers that cascade to lower tiers should delay those tiers'
        on_request_finished() calls until no more lower-tier submit calls can
        be issued for this request.

        Args:
            req_context: per-request context.

        """
        return

    @abstractmethod
    def on_step_end(self, context: StepEndContext) -> StepResult:
        """Complete the transfers workers finished since the previous call.

        A completed load re-allows eviction of its blocks. A completed store
        makes its blocks loadable, or removes the ones not stored if it failed.

        The connector calls this after each worker report. It also calls it
        with no transfers when it needs a newer result: on a step whose output
        carried no report, and outside a step, such as on a cache reset.

        A tier manager reports only events for storage state it owns. A
        composing manager may aggregate child event streams, but should not
        synthesize events on behalf of a child tier.

        Args:
            context: the transfers to complete.

        Returns:
            The pending work, events and stats that follow these completions.

        """
        pass

    def on_schedule_end(self, context: ScheduleEndContext) -> bool:
        """Called once at the end of each schedule().

        This is the last manager call of schedule(): every lookup(),
        prepare_load(), prepare_store() and on_request_finished() for the step
        has already been issued.

        Managers may override this to flush deferred work accumulated
        during the step (e.g., batched promotions).

        `ScheduleEndContext.live_plan_req_ids` names the requests whose
        committed plan is still live, so a manager that pins committed keys can
        release the rest.

        Returns:
            Whether the engine must keep stepping with no requests scheduled,
            as StepResult.pending.

        """
        return False

    def on_workers_ready(self) -> None:
        """Called with `lock` held once all workers can take transfers."""
        return

    def reset_cache(
        self, flushed_keys: Collection[OffloadKey] = (), *, reset_id: int = 0
    ) -> None:
        """Evict all tracked blocks and reset internal state.

        `flushed_keys` are the keys of transfers still in flight at the reset;
        their chunks stay reserved under `reset_id` until `on_reset_flushed()`.
        Overlapping resets must use distinct `reset_id` values.
        """
        return

    def on_reset_flushed(
        self, fatal_keys: Collection[OffloadKey] = (), *, reset_id: int = 0
    ) -> None:
        """Release chunks reserved by `reset_id` once its flushed jobs report.

        Reserved chunks for `fatal_keys` remain permanently unavailable.
        """
        return

    def config_info(self) -> Sequence[ConfigInfoMapping]:
        """Return the info metric labels, one mapping for each series.

        The scheduler reads this once. See ConfigInfo.
        """
        return [{}]

    def shutdown(self) -> None:
        """Shutdown the manager and release any resources.

        The one exception to the rule that callers hold `lock`: call this
        without it. A manager with a background thread stops that thread here
        and may need the lock to do so.
        """
        return


class BlockIDsLoadStoreSpec(LoadStoreSpec, ABC):
    """Spec for loading/storing KV blocks from given block numbers.

    Subclass semantics differ: GPULoadStoreSpec.block_ids are GPU block
    indices; CPULoadStoreSpec.block_ids are CPU cache chunk indices.
    """

    def __init__(self, block_ids: list[int]):
        self.block_ids = np.array(block_ids, dtype=np.int32)

    def __repr__(self) -> str:
        return repr(self.block_ids)


class GPULoadStoreSpec(BlockIDsLoadStoreSpec):
    """Spec for loading/storing a KV block to GPU memory.

    If there are multiple KV groups, the blocks are expected to be
    ordered by the group index.
    In that case, group_sizes[i] determines the number of blocks
    per the i-th KV group, and thus sum(group_sizes) == len(block_ids).
    group_sizes=None indicates a single KV group.

    If block_indices is given, each group (determined by group_sizes) of block IDs
    corresponds to logically contiguous blocks, e.g. blocks 5-10 of a request,
    except that a spec may omit whole chunks while preserving each
    retained chunk's within-chunk block layout.
    block_indices[i] is the block index of the first block in group #i.
    Thus, len(block_indices) == len(group_sizes) = number of KV cache groups.
    This information is required in order to support off/loading from offloaded blocks
    which are larger than GPU blocks.
    In such cases, the first GPU block per each group may be unaligned to the offloaded
    block size, and so knowing block_indices[i] allows the worker to correctly
    skip part of the first matching offloaded block.
    """

    def __init__(
        self,
        block_ids: list[int],
        group_sizes: Sequence[int],
        block_indices: Sequence[int],
    ):
        super().__init__(block_ids)
        assert sum(group_sizes) == len(block_ids)
        assert len(block_indices) == len(group_sizes)
        self.group_sizes: Sequence[int] = group_sizes
        self.block_indices: Sequence[int] = block_indices


@dataclass(slots=True)
class CanonicalKVCacheTensor:
    """A canonicalized KV cache tensor whose first dimension is num_blocks.

    For attention backends where the raw tensor has num_blocks at a
    non-leading physical dimension (e.g. FlashAttention's
    (2, num_blocks, ...) layout), the tensor is split so that each
    resulting CanonicalKVCacheTensor starts with (num_blocks, ...).
    """

    # The KV cache tensor with shape (num_blocks, ...)
    tensor: torch.Tensor
    # The (possibly padded) page size per block in bytes
    page_size_bytes: int


@dataclass(frozen=True, slots=True)
class CopyRun:
    """A strided byte correspondence between this worker's physical page and
    a canonical page: for i in range(num_fragments), fragment i spans
    [local_offset + i * local_stride, +fragment_size) in the worker's page and
    [canonical_offset + i * canonical_stride, +fragment_size) canonically."""

    local_offset: int
    canonical_offset: int
    fragment_size: int
    num_fragments: int
    local_stride: int
    canonical_stride: int


@dataclass(frozen=True, slots=True)
class CanonicalPageMapping:
    """How this worker's page maps into a canonical (parallelism-free) page.
    In-process only, never serialized. Runs cover the full local page in both
    directions; ranks holding identical bytes take turns writing them.
    """

    # Size of the canonical page in bytes
    canonical_page_size_bytes: int
    # Size of this worker's (un-padded) page in bytes
    local_page_size_bytes: int
    # Byte correspondences between this worker's page and a canonical page
    runs: tuple[CopyRun, ...]
    # Number of ranks holding these exact bytes
    num_writers: int
    # This worker's index among those ranks
    writer_index: int
    # Canonical bytes identical under any parallel config with this block span
    parallelism_agnostic: bool

    def is_writer(self, block_id: int) -> bool:
        """Whether this worker stores the canonical page of the given block.
        Rotating by block spreads writes across ranks holding identical bytes.
        """
        return block_id % self.num_writers == self.writer_index


@dataclass(slots=True)
class CanonicalKVCacheRef:
    """Per-layer (or group of layers) reference to a specific (by index)
    CanonicalKVCacheTensor and records the un-padded page size used by that layer.
    """

    # Index into the list of CanonicalKVCacheTensor objects
    tensor_idx: int
    # The un-padded page size per block in bytes
    page_size_bytes: int
    # How this worker's page maps into a canonical page; None = uncertified
    mapping: CanonicalPageMapping | None = None


@dataclass(slots=True)
class CanonicalKVCaches:
    """Canonicalized block-level representation of the KV caches.

    Composed of:
        - Unique list of KV cache data tensors,
          each with shape (num_blocks, page_size_in_bytes) and int8 dtype.
        - Per-group data references of the tensors.
          i.e. how each KV cache group maps to the tensors.
    """

    # Ordered list of unique block tensors, each with shape
    # (num_blocks, ...).
    tensors: list[CanonicalKVCacheTensor]
    # Per-KV-cache-group list of data references that map each layer
    # in the group to the appropriate entry in the tensors list.
    group_data_refs: list[list[CanonicalKVCacheRef]]
    # True when layers are packed into one shared block segment (e.g. BLHNC /
    # BLNHC) and each group's canonical tensors are disjoint per-layer slices.
    packed: bool = False


@dataclass(slots=True)
class DevicePointers:
    """Pre-resolved device pointers for a transfer.

    Flat arrays in canonical order:
        for each group:
            for each data_ref in group:
                for each block in group:
                    ptrs[i], sizes[i]
    """

    ptrs: np.ndarray  # uint64, device memory addresses
    sizes: np.ndarray  # uint64, byte sizes per copy op
    group_block_counts: tuple[int, ...]  # device blocks per group
    group_data_ref_counts: tuple[int, ...]  # data_refs per group
    block_indices: tuple[int, ...]  # logical block offset per group


class DevicePointerGroupInfo(NamedTuple):
    group_idx: int
    group_size: int
    skip: int
    n_chunks: int
    dev_ptr_offset: int


@runtime_checkable
class IOCompletion(Protocol):
    """Completion handle for an async I/O operation.

    `concurrent.futures.Future` satisfies this unchanged.  Stream-ordered
    backends can implement this with a CUDA event, avoiding a thread.
    """

    def done(self) -> bool: ...
    def result(self, timeout: float | None = None) -> object: ...


@dataclass(slots=True)
class TransferResult:
    job_id: int
    success: bool
    transfer_size: int | None = None
    transfer_time: float | None = None
    # The mechanism gave up on this job; its memory may still be touched.
    fatal: bool = False


class OffloadingWorker(ABC):
    """Runs in the worker process. Performs async KV transfers for ONE
    offloaded medium (e.g. CPU). Direction is explicit via submit_store /
    submit_load, so there is no (src_medium, dst_medium) routing."""

    @abstractmethod
    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        """Async device -> offloaded medium."""

    @abstractmethod
    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        """Async offloaded medium -> device.

        An expedited load is waited on within the step, so it should not queue
        behind regular loads. Submission itself must still not block.
        """

    @abstractmethod
    def get_finished(self) -> list[TransferResult]: ...

    @abstractmethod
    def wait(self, job_ids: set[int]) -> None: ...

    @abstractmethod
    def make_compute_wait(self, job_ids: set[int]) -> None:
        """Order the compute work submitted next after these transfers end."""

    def start_deferred_setup(self) -> None:
        """Start setup deferred by async_init.

        No transfers are submitted until is_ready().
        """
        return

    def is_ready(self) -> bool:
        """Whether this worker can take transfers."""
        return True

    def shutdown(self) -> None:
        return


class OffloadingSpec(ABC):
    """Spec for an offloading connector"""

    supports_canonical_layout: ClassVar[bool] = False
    # Whether the spec can keep one CPU copy of TP-replicated groups next to
    # per-rank copies of split groups.
    supports_per_group_layout: ClassVar[bool] = False
    STORE_TRIGGERS_ALLOWED: ClassVar[tuple[StoreTrigger, ...]] = (
        StoreTrigger.ON_COMPUTE,
    )
    extra_config_keys: ClassVar[frozenset[str]] = frozenset(
        {
            "access_mode",
            "offload_prompt_only",
            "self_describing_kv_events",
            "store_trigger",
        }
    )

    @classmethod
    def get_extra_config_keys(cls, extra_config: Mapping[str, Any]) -> frozenset[str]:
        """Return the keys accepted by this spec and its selected backend."""
        return cls.extra_config_keys

    @classmethod
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, "OffloadingMetricMetadata"]:
        """Return Prometheus metric definitions emitted by this spec."""
        return {}

    @classmethod
    def config_info_keys(cls, extra_config: dict[str, Any]) -> tuple[str, ...]:
        """Return the info metric label names that the manager fills.

        See ConfigInfo.

        Args:
            extra_config: kv_connector_extra_config of this instance.

        """
        return ()

    @classmethod
    def kv_cache_access(cls, extra_config: Mapping[str, Any]) -> KVCacheAccess:
        """How this spec's worker accesses the device KV cache."""
        return KVCacheAccess.IN_PROCESS

    def __init__(self, config: OffloadingConfig):
        if config.canonical_layout and not self.supports_canonical_layout:
            raise ValueError(
                f"canonical_layout is not supported by {type(self).__name__}. "
                "Remove canonical_layout from kv_connector_extra_config or use "
                "a spec that supports it."
            )
        self.config = config
        self.extra_config = config.extra_config
        self.replicated_layout: bool = False
        # When True, the worker finishes its setup in the background and the
        # engine serves without offloading until every worker is ready.
        self.async_init: bool = False
        self.kv_events_config = OffloadingKVEventsConfig(
            enable_kv_cache_events=config.enable_kv_cache_events,
            self_describing_kv_events=get_bool_option(
                self.extra_config, "self_describing_kv_events", False
            ),
        )

        # When to initiate KV offload stores (e.g. "on_compute", "on_preemption").
        raw_trigger = self.extra_config.get(
            "store_trigger", StoreTrigger.ON_COMPUTE.value
        )
        try:
            store_trigger = StoreTrigger(raw_trigger)
        except ValueError:
            store_trigger = None
        if store_trigger is None or store_trigger not in self.STORE_TRIGGERS_ALLOWED:
            valid = ", ".join(repr(t.value) for t in self.STORE_TRIGGERS_ALLOWED)
            raise ValueError(
                f"Invalid store_trigger {raw_trigger!r} for {type(self).__name__}; "
                f"expected one of {valid}"
            )
        self.store_triggers: tuple[StoreTrigger, ...] = (store_trigger,)
        if (
            StoreTrigger.ON_PREEMPTION in self.store_triggers
            and "offload_prompt_only" in self.extra_config
        ):
            raise ValueError(
                "offload_prompt_only cannot be set when store_trigger='on_preemption'"
            )

        # When True, only prompt (prefill) blocks are offloaded; decode-phase
        # blocks (KV generated after the prompt) are skipped. Useful when prior
        # turns' generated tokens are dropped before the next turn (e.g.
        # reasoning models that strip thinking). Does not apply to
        # on_preemption, which always spills both prompt and decode KV.
        self.offload_prompt_only: bool = (
            False
            if StoreTrigger.ON_PREEMPTION in self.store_triggers
            else get_bool_option(self.extra_config, "offload_prompt_only", True)
        )

        # Direction(s) in which this connector's managers may transfer data.
        # A read-only manager never accepts stores; a write-only manager never
        # serves loads.
        self.access_mode: OffloadAccessMode = OffloadAccessMode.from_config(
            self.extra_config.get("access_mode")
        )

        self.tokens_per_block = tuple(group.tokens_per_block for group in config.groups)
        self.tokens_per_hash = config.cache.tokens_per_hash
        self.blocks_per_chunk = config.cache.blocks_per_chunk

    @abstractmethod
    def get_manager(
        self, offloading_parent: OffloadingParent | None
    ) -> OffloadingManager:
        """Get an OffloadingManager that will be used
        by the scheduler-side offloading connector to track
        offloaded blocks and manage evictions.

        Args:
            offloading_parent: The object the manager calls for operations it
                cannot perform itself. A manager that needs asynchronous
                lookups stores it and calls `refresh_request()` at a safe
                point.

        """
        pass

    @abstractmethod
    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        """Get an OffloadingWorker that handles async KV transfers for this spec.

        Args:
            kv_caches: Canonicalized KV caches.

        Returns:
            An OffloadingWorker instance for this medium.

        """
        pass
