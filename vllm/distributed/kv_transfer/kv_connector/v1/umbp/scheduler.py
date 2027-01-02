# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared scheduler-side UMBP connector behavior."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import lru_cache
from itertools import islice
from typing import Any, cast

from vllm.config import VllmConfig
from vllm.distributed.kv_events import BlockRemoved, BlockStored, KVCacheEvent
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVLoadRange
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import (
    get_kv_cache_coordinator,
    replay_boundaries,
)
from vllm.v1.core.kv_cache_manager import (
    BlockHashInfo,
    KVCacheBlocks,
    KVCacheManager,
)
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
    is_mamba_group,
    is_mamba_prefix_caching_group,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
    resolve_dcp_kv_block_size,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.sched.output import KVConnectorBlockState, SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    MambaSpec,
    SparseCacheRole,
    prefix_lookup_groups,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from .data import (
    BlockIdentityCodec,
    BlockLoadBatch,
    BlockStoreBatch,
    BlockTransferPlan,
    LoadSpec,
    RankTopology,
    RequestTracker,
    StoreEventResult,
    UMBPConnectorMetadata,
    UMBPConnectorWorkerMetadata,
)
from .runtime import UMBPSchedulerHandle

logger = init_logger(__name__)

_LAZY_RETRY_INITIAL_S = 0.1
_LAZY_RETRY_MAX_S = 5.0
_LAZY_RECHECK_S = 1.0


@lru_cache(maxsize=8192)
def _rank_keys(
    codec: BlockIdentityCodec,
    topology: RankTopology,
    block_hash: bytes,
    group_id: int,
) -> tuple[str, ...]:
    """Reuse immutable object identities, not runtime residency."""
    return codec.keys_for_topology(block_hash, topology, (group_id,))


@lru_cache(maxsize=8192)
def _decode_lazy_block_hash(
    codec: BlockIdentityCodec, block_hash_with_group: BlockHashWithGroupId
) -> tuple[int, bytes, str]:
    """Decode an immutable block identity for lazy candidate selection."""
    group_id = get_group_id(block_hash_with_group)
    block_hash = get_block_hash(block_hash_with_group)
    return group_id, block_hash, codec.key(block_hash, group_id)


@dataclass(slots=True)
class _StoreEvent:
    plan_groups: tuple[Sequence[BlockTransferPlan], ...]
    result: StoreEventResult = field(default_factory=StoreEventResult)
    # Free-queue blocks pinned by a lazy scan.
    lazy_block_ids: tuple[int, ...] = ()
    # Those the scan found in its window, in free-queue order. The others are
    # prefix blocks pulled in from elsewhere in the queue.
    lazy_window_block_ids: tuple[int, ...] = ()

    def iter_plans(self):
        for plans in self.plan_groups:
            yield from plans

    def iter_keys(self):
        for plans in self.plan_groups:
            if isinstance(plans, BlockStoreBatch):
                yield from plans.keys
            else:
                yield from (plan.key for plan in plans)

    def block_ids(self):
        for plans in self.plan_groups:
            if isinstance(plans, BlockStoreBatch):
                yield from plans.block_ids
            else:
                yield from (plan.block_id for plan in plans)


@dataclass(frozen=True, slots=True)
class _LookupContext:
    request: Request
    local_tokens: int
    num_tokens: int
    hashes: tuple[bytes, ...]
    full_only: bool
    objects: dict[int, list[tuple[bytes, tuple[str, ...]]]]
    keys: list[str]

    @property
    def object_keys(self) -> list[tuple[str, ...]]:
        return [keys for group in self.objects.values() for _, keys in group]


@dataclass(frozen=True, slots=True)
class _PendingLookup:
    context: _LookupContext
    future: Future[Sequence[bool | None]]
    # monotonic submit time of a prefetch lookup; None for admission's own
    prefetched_at: float | None = None


@dataclass(frozen=True, slots=True)
class _HitResidencyLookup:
    """Residency of a request's local prefix-hit blocks, looked up off the
    scheduler thread together with its pool lookup (`lookup_async`)."""

    request: Request
    hit_tokens: int
    # (group ID, block index) of each object, in lookup order
    blocks: tuple[tuple[int, int], ...]
    future: Future[Sequence[bool | None]]


@dataclass(frozen=True, slots=True)
class _StagedStore:
    """A prefill's storable block indices, before residency is known."""

    request: Any
    request_id: str
    block_groups: tuple[list[int], ...]
    block_ranges: dict[int, tuple[int, ...]]


@dataclass(slots=True)
class _EventObject:
    serial: int
    plan: BlockTransferPlan | None
    published: bool = False


@dataclass(frozen=True, slots=True)
class _EventLookup:
    objects: tuple[tuple[tuple[int, bytes], int], ...]
    future: Future[Sequence[bool | None]]


_LazyCandidate = tuple[int, str, int, bytes]
"""Block ID, key, group and hash of one lazy store candidate."""


class _LookupBlockPool(BlockPool):
    """Request-scoped residency view for the core hit-window algorithms."""

    def __init__(self, hash_block_size: int, num_hash_lookahead_tokens: int) -> None:
        super().__init__(
            num_gpu_blocks=1,
            enable_caching=True,
            hash_block_size=hash_block_size,
            enable_kv_cache_events=False,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self.hits: list[set[bytes]] = []
        self.hit_blocks: dict[bytes, KVCacheBlock] = {}

    def get_cached_block(
        self, block_hash: bytes, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        if any(block_hash not in self.hits[group] for group in kv_cache_group_ids):
            return None
        block = self.hit_blocks.get(block_hash)
        if block is None:
            block = KVCacheBlock(
                block_id=len(self.hit_blocks) + 1,
                block_hash=make_block_hash_with_group_id(
                    BlockHash(block_hash), kv_cache_group_ids[0]
                ),
            )
            self.hit_blocks[block_hash] = block
        return [block] * len(kv_cache_group_ids)

    def clear_lookup(self) -> None:
        self.hits = []
        self.hit_blocks.clear()


class UMBPStoreConnectorScheduler:
    """Own vLLM prefix matching while the runtime owns lookup transport.

    Without a runtime and codec the scheduler neither looks up nor stores
    until `bind_namespace` supplies them.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        runtime: UMBPSchedulerHandle | None,
        codec: BlockIdentityCodec | None,
        topology: RankTopology | None = None,
    ) -> None:
        self.block_size, resolved_hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        self.kv_cache_config = kv_cache_config
        dcp_size = vllm_config.parallel_config.max_dcp_size
        self._dcp_size = dcp_size
        self._retention_interval = kv_cache_config.prefix_cache_retention_interval
        self._pd_load_ends_early = any(
            issubclass(group.manager_cls, (SlidingWindowManager, MambaManager))
            for group in kv_cache_config.kv_cache_groups
        )
        self.group_block_sizes = {
            group_id: resolve_dcp_kv_block_size(group, dcp_size)
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
        }
        # Mamba block tables are not append-only: a position may hold the live
        # state the next step writes, or a speculative block core will
        # relocate, so positional stores would read or pin the wrong block.
        # Core hands off each committed boundary state instead
        # (_add_boundary_state_plans).
        self._boundary_handoff_groups = frozenset(
            group_id
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            if is_mamba_prefix_caching_group(group)
        )
        self.runtime = runtime
        self.enable_kv_cache_events = bool(
            vllm_config.kv_events_config
            and vllm_config.kv_events_config.enable_kv_cache_events
        )
        self.codec = codec
        self.topology = topology or RankTopology()
        transfer_config = vllm_config.kv_transfer_config
        assert transfer_config is not None
        extra = transfer_config.kv_connector_extra_config
        self.load_async = bool(extra.get("load_async", True))
        if not self.load_async and (
            len(kv_cache_config.kv_cache_groups) > 1
            or any(
                isinstance(spec, MambaSpec)
                or getattr(spec, "cache_role", None) == SparseCacheRole.INDEXER
                for group in kv_cache_config.kv_cache_groups
                for spec in group.kv_cache_specs.values()
            )
        ):
            # Core accepts only request-level load failures for several cache
            # groups, and acts on them only while the request waits for an
            # asynchronous load. Mamba-style and sparse-attention indexer
            # layers also read restored state before any wait_for_layer_load.
            logger.warning(
                "UMBP loads asynchronously for models with several KV cache "
                "groups, Mamba-style or sparse-attention indexer layers; "
                "load_async=false is ignored"
            )
            self.load_async = True
        # `enable_lookup=false`: never restore from the pool, and never ask it
        # anything; every computed or prefix-hit block is stored.
        self.enable_lookup = bool(extra.get("enable_lookup", True))
        # `lookup_async=true`: the scheduler thread never waits on a lookup the
        # connector starts for a request. Pool lookups, and the residency of a
        # local prefix hit, run on `umbp-lookup` threads; a request waits for
        # its pool lookup, and a hit whose residency is not back by the time
        # it is scheduled is stored whole.
        self.lookup_async = bool(extra.get("lookup_async", False))
        # Lookups started ahead of admission (see
        # lookahead_num_new_matched_tokens): at most this many in flight, and
        # results older than the TTL are looked up afresh before a load.
        self.lookup_prefetch_limit = int(extra.get("lookup_prefetch_limit", 0))
        self.lookup_prefetch_ttl_s = float(extra.get("lookup_prefetch_ttl_s", 2.0))
        self.save_decode_cache = bool(extra.get("save_decode_cache", False))
        # A kv_consumer only restores from the pool, as with other store
        # connectors; it never offloads its own KV.
        self.store_enabled = getattr(transfer_config, "kv_role", None) != "kv_consumer"
        self.lazy_offload = self.store_enabled and bool(
            extra.get("lazy_offload", False)
        )
        # Request.block_hashes are computed at this size; keys index into them.
        self.hash_block_size = resolved_hash_block_size
        # Mamba checkpoints sit on prompt-tail hash boundaries, which
        # block-granular lookups almost never reach.
        self.enable_partial_hash_hits = bool(
            extra.get(
                "enable_partial_hash_hits",
                bool(self._boundary_handoff_groups)
                and self.hash_block_size < self.block_size,
            )
        )
        lookup_groups = [
            kv_cache_config.kv_cache_groups[group_id]
            for group_id in kv_cache_config.prefix_cacheable_group_ids
        ]
        model_config = getattr(vllm_config, "model_config", None)
        self.num_hash_lookahead_tokens = vllm_config.num_hash_lookahead_tokens
        max_model_len = getattr(
            model_config,
            "max_model_len",
            kv_cache_config.num_blocks * self.block_size,
        )
        lookup_config = replace(
            kv_cache_config,
            kv_cache_groups=lookup_groups,
            num_blocks=1,
        )
        self._lookup_coordinator = (
            get_kv_cache_coordinator(
                kv_cache_config=lookup_config,
                max_model_len=max_model_len,
                max_in_flight_tokens=vllm_config.max_in_flight_tokens,
                enable_caching=True,
                enable_kv_cache_events=False,
                dcp_world_size=dcp_size,
                scheduler_block_size=self.block_size,
                hash_block_size=self.hash_block_size,
                allow_partial_hash_hits=self.enable_partial_hash_hits,
            )
            if lookup_groups
            and (
                len(lookup_groups) > 1
                or not issubclass(lookup_groups[0].manager_cls, FullAttentionManager)
            )
            else None
        )
        self._lookup_pool = _LookupBlockPool(
            self.hash_block_size, self.num_hash_lookahead_tokens
        )
        if self._lookup_coordinator is not None:
            self._lookup_coordinator.block_pool = self._lookup_pool
            for manager in self._lookup_coordinator.single_type_managers:
                manager.block_pool = self._lookup_pool
                manager._null_block = self._lookup_pool.null_block
        self._pending_loads: dict[str, list[BlockTransferPlan] | BlockLoadBatch] = {}
        self._load_specs: dict[str, LoadSpec] = {}
        self._lookup_units = {
            group_id: (
                self.hash_block_size
                if self.enable_partial_hash_hits
                and (
                    self._lookup_coordinator is None
                    or self._lookup_coordinator.enable_partial_hash_hits
                )
                else self.group_block_sizes[group_id]
            )
            for group_id in kv_cache_config.prefix_cacheable_group_ids
        }
        self._full_attention_block_sizes = {
            group_id: self.group_block_sizes[group_id]
            for group_id in self._lookup_units
            if issubclass(
                kv_cache_config.kv_cache_groups[group_id].manager_cls,
                FullAttentionManager,
            )
        }
        # Set by a range-aware MultiConnector.
        self._range_aware_load = bool(extra.get("range_aware_load", False))
        # A load range starts at the one local hit that core reports for every
        # full-attention group, so those groups must share one prefix lookup.
        self._one_full_attention_lookup = (
            sum(
                issubclass(lookup.manager_cls, FullAttentionManager)
                for lookup in prefix_lookup_groups(kv_cache_config.kv_cache_groups)
            )
            == 1
        )
        self._pending_lookups: dict[str, _PendingLookup] = {}
        self._hit_residency_lookups: dict[str, _HitResidencyLookup] = {}
        self._lookup_executor = ThreadPoolExecutor(
            max_workers=int(extra.get("lookup_workers", 2)),
            thread_name_prefix="umbp-lookup",
        )
        self._requests: dict[str, Request] = {}
        self._request_trackers: dict[str, RequestTracker] = {}
        self._pending_finished_stores: dict[str, list[BlockTransferPlan]] = {}
        self._kv_cache_manager: KVCacheManager | None = None
        self._store_events: dict[int, _StoreEvent] = {}
        self._kv_events: list[KVCacheEvent] = []
        self._event_objects: dict[tuple[int, bytes], _EventObject] = {}
        self._pending_event_objects: dict[tuple[int, bytes], int] = {}
        self._event_lookup: _EventLookup | None = None
        self._event_serial = 0
        self._next_event_reconcile = 0.0
        self._event_max_objects = extra.get("kv_event_max_objects", 65536)
        if type(self._event_max_objects) is not int or self._event_max_objects <= 0:
            raise ValueError("kv_event_max_objects must be a positive integer")
        self._event_check_batch_size = 256
        self._event_publications_suppressed = 0
        self._num_workers = getattr(vllm_config.parallel_config, "world_size", 1)
        self._lazy_scan_pending = False
        self._lazy_lookup_failures = 0
        self._lazy_retry_at = 0.0
        self._lazy_store_failures = 0
        self._lazy_store_retry_at = 0.0
        self._lazy_recheck_at = 0.0
        # Keys a lookup or a completed store showed resident, with the block
        # and hash they were seen on.
        self._lazy_confirmed: dict[str, tuple[int, bytes]] = {}
        # Free-queue blocks whose keys and prefix chain are all confirmed, by
        # the block hash they had then. A scan skips them until the recheck.
        self._lazy_settled: dict[int, BlockHashWithGroupId] = {}
        self._lazy_prefix_chains_by_block: dict[
            int,
            tuple[tuple[tuple[int, str, int, bytes], ...], int],
        ] = {}
        configured_lazy_target = extra.get("lazy_offload_max_blocks")
        if configured_lazy_target is not None and (
            type(configured_lazy_target) is not int or configured_lazy_target < 0
        ):
            raise ValueError("lazy_offload_max_blocks must be a non-negative integer")
        self._lazy_target_blocks = (
            configured_lazy_target
            if configured_lazy_target is not None
            else self._estimate_lazy_target_blocks(
                kv_cache_config,
                getattr(
                    getattr(vllm_config, "scheduler_config", None),
                    "max_num_batched_tokens",
                    self.block_size,
                ),
                dcp_size,
            )
        )
        self._store_event_counter = 0

    @staticmethod
    def _estimate_lazy_target_blocks(
        kv_cache_config: KVCacheConfig,
        max_num_batched_tokens: int,
        dcp_size: int,
    ) -> int:
        target = 0
        prefix_group_ids = set(kv_cache_config.prefix_cacheable_group_ids)
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
            if group_id not in prefix_group_ids:
                continue
            block_size = resolve_dcp_kv_block_size(group, dcp_size)
            if is_mamba_group(group):
                target += 2
            elif isinstance(
                p := group.manager_config.params, SlidingWindowManager.Params
            ):
                target += cdiv(p.sliding_window, block_size) + 1
            else:
                target += cdiv(max_num_batched_tokens, block_size)
        return 2 * target

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        self._kv_cache_manager = kv_cache_manager

    def _has_local_block(self, group_id: int, block_hash: bytes) -> bool:
        kv_cache_manager = self._kv_cache_manager
        return kv_cache_manager is not None and kv_cache_manager.has_cached_block(
            cast(BlockHash, block_hash), group_id
        )

    def bind_namespace(
        self, runtime: UMBPSchedulerHandle, codec: BlockIdentityCodec
    ) -> None:
        self.runtime = runtime
        self.codec = codec

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        if not self.enable_lookup:
            return 0, False
        if self.runtime is None:
            logger.warning_once(
                "UMBP lookup is disabled until workers report their namespace"
            )
            return 0, False
        pending = self._pending_lookups.get(request.request_id)
        if pending is not None and (
            not self._lookup_matches(pending.context, request, num_computed_tokens)
            or (
                pending.prefetched_at is not None
                and time.monotonic() - pending.prefetched_at
                > self.lookup_prefetch_ttl_s
            )
        ):
            self._pending_lookups.pop(request.request_id)
            pending.future.cancel()
            pending = None
        if not self._can_look_up(request, num_computed_tokens):
            self._load_specs.pop(request.request_id, None)
            return 0, False
        if pending is not None and not pending.future.done() and self.lookup_async:
            return None, False
        if pending is None:
            context = self._build_lookup_context(request, num_computed_tokens)
            if self.lookup_async:
                self._pending_lookups[request.request_id] = _PendingLookup(
                    context,
                    self._lookup_executor.submit(
                        self._lookup_all_ranks, context.object_keys
                    ),
                )
                self._submit_hit_residency(request, num_computed_tokens)
                return None, False
        else:
            # A lookahead lookup in sync-lookup mode: waiting for it replaces
            # the synchronous lookup below.
            context = self._pending_lookups.pop(request.request_id).context
        try:
            # An unavailable rank cannot serve a load, so it counts as a miss.
            hits = [
                bool(hit)
                for hit in (
                    pending.future.result()
                    if pending is not None
                    else self._lookup_all_ranks(context.object_keys)
                )
            ]
        except Exception as exc:
            logger.debug("UMBP lookup failed request=%s: %s", request.request_id, exc)
            return 0, False
        counted = self._count_external_hit(context, hits)
        if counted is None:
            return 0, False
        need_to_load, block_hashes_by_group, logical_hits_by_group = counted
        keys = context.keys
        group_ids = self.kv_cache_config.prefix_cacheable_group_ids
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "UMBP lookup result request=%s keys=%s group_hits=%s load_tokens=%d",
                request.request_id,
                keys,
                logical_hits_by_group,
                need_to_load,
            )
        matched_tokens = num_computed_tokens + need_to_load
        if need_to_load <= 0:
            return 0, False
        self._load_specs[request.request_id] = LoadSpec(
            local_tokens=num_computed_tokens,
            external_tokens=matched_tokens,
            block_hashes_by_group=block_hashes_by_group,
        )
        load_async = self.load_async
        if block_hashes_by_group and not any(
            block_hash is not None
            for group_id, group_hashes in zip(
                group_ids, block_hashes_by_group, strict=True
            )
            for index, block_hash in enumerate(group_hashes)
            if index >= num_computed_tokens // self.group_block_sizes[group_id]
        ):
            load_async = False
        return need_to_load, load_async

    def lookahead_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> int | None:
        """Non-blocking: start a lookup for a waiting request ahead of
        admission, or read its result once finished without consuming it.

        Off unless `lookup_prefetch_limit` > 0. The lookup is the one a later
        get_num_new_matched_tokens with the same arguments uses.
        """
        if not self.enable_lookup:
            return 0
        if self.lookup_prefetch_limit <= 0 or self.runtime is None:
            return None
        if not self._can_look_up(request, num_computed_tokens):
            return 0
        pending = self._pending_lookups.get(request.request_id)
        if pending is None:
            in_flight = sum(
                p.prefetched_at is not None and not p.future.done()
                for p in self._pending_lookups.values()
            )
            if in_flight >= self.lookup_prefetch_limit:
                return None
            context = self._build_lookup_context(request, num_computed_tokens)
            self._pending_lookups[request.request_id] = _PendingLookup(
                context,
                self._lookup_executor.submit(
                    self._lookup_all_ranks, context.object_keys
                ),
                time.monotonic(),
            )
            return None
        if not (
            pending.future.done()
            and self._lookup_matches(pending.context, request, num_computed_tokens)
        ):
            return None
        try:
            hits = [bool(hit) for hit in pending.future.result()]
        except Exception:
            return 0
        counted = self._count_external_hit(pending.context, hits)
        return 0 if counted is None else counted[0]

    def _lookup_matches(
        self, context: _LookupContext, request: Request, num_computed_tokens: int
    ) -> bool:
        return (
            context.request is request
            and context.local_tokens == num_computed_tokens
            and context.num_tokens == request.num_tokens
            and context.full_only == self._full_attention_lookup(request)
            and context.hashes == tuple(request.block_hashes)
        )

    def _can_look_up(self, request: Request, num_computed_tokens: int) -> bool:
        align = (
            self.hash_block_size if self.enable_partial_hash_hits else self.block_size
        )
        return (
            bool(request.block_hashes)
            and request.num_tokens >= align
            and num_computed_tokens % self.block_size == 0
            and bool(self.kv_cache_config.prefix_cacheable_group_ids)
            and self._max_external_token(request) > num_computed_tokens
        )

    def _max_external_token(self, request: Request) -> int:
        """The most prompt tokens a load may leave computed."""
        # vLLM must execute at least the final prompt token. Returning a hit
        # for the entire prompt leaves the scheduler with no new token to run.
        max_external_token = request.num_tokens - 1
        if self._pd_load_ends_early and self._full_attention_lookup(request):
            # The P/D connector restores windows and Mamba states one token
            # before the prompt end, where P stops. Stop short of it to leave
            # that connector a range.
            max_external_token -= 1
        return max_external_token

    def _count_external_hit(
        self, context: _LookupContext, hits: list[bool]
    ) -> tuple[int, tuple[tuple[bytes | None, ...], ...], dict[int, list[bool]]] | None:
        """Tokens to load past context.local_tokens given a finished lookup's
        per-key hits, with the per-group block hashes to load and the
        per-object hits; None if the result is malformed."""
        group_ids = self.kv_cache_config.prefix_cacheable_group_ids
        num_computed_tokens = context.local_tokens
        max_external_token = self._max_external_token(context.request)
        logical_objects_by_group = context.objects
        if len(hits) != len(context.keys):
            logger.debug(
                "UMBP lookup returned an invalid result length request=%s",
                context.request.request_id,
            )
            return None
        assert self.codec is not None
        offset = 0
        logical_hits_by_group: dict[int, list[bool]] = {}
        for group_id, objects in logical_objects_by_group.items():
            per_rank = self.codec.keys_per_object(self.topology, group_id)
            group_size = len(objects) * per_rank
            group_hits = hits[offset : offset + group_size]
            offset += group_size
            logical_hits_by_group[group_id] = (
                group_hits
                if per_rank == 1
                else [
                    all(group_hits[index : index + per_rank])
                    for index in range(0, len(group_hits), per_rank)
                ]
            )
        if self._lookup_coordinator is None:
            group_id = group_ids[0]
            group_hits = logical_hits_by_group[group_id]
            units_per_block = (
                self.group_block_sizes[group_id] // self._lookup_units[group_id]
            )
            matched_units = 0
            for index in range(units_per_block - 1, len(group_hits), units_per_block):
                if not group_hits[index]:
                    break
                matched_units = index + 1
            # Interior hashes are sparse: only the saved tail needs to exist.
            for index in range(
                min(matched_units + units_per_block - 1, len(group_hits)) - 1,
                matched_units - 1,
                -1,
            ):
                if group_hits[index]:
                    matched_units = index + 1
                    break
            need_to_load = matched_units * self._lookup_units[group_id]
            block_hashes_by_group: tuple[tuple[bytes | None, ...], ...] = ()
        elif context.full_only:
            need_to_load, block_hashes_by_group = self._full_attention_hit(
                context, logical_hits_by_group
            )
        else:
            need_to_load, block_hashes_by_group = self._coordinate_external_hits(
                list(context.hashes),
                num_computed_tokens,
                max_external_token - num_computed_tokens,
                logical_objects_by_group,
                logical_hits_by_group,
            )
        return need_to_load, block_hashes_by_group, logical_hits_by_group

    def _build_lookup_context(
        self, request: Request, local_tokens: int
    ) -> _LookupContext:
        assert self.codec is not None
        hashes = tuple(request.block_hashes)
        full_only = self._full_attention_lookup(request)
        max_external_token = self._max_external_token(request)
        objects: dict[int, list[tuple[bytes, tuple[str, ...]]]] = {}
        keys: list[str] = []
        # Hybrid range hits consume only complete full-attention blocks.
        # The single-group path can still use a partial tail.
        if full_only and self._lookup_coordinator is not None:
            units = self._full_attention_block_sizes
        else:
            units = self._lookup_units
            max_external_token = request.num_tokens - 1
        lookup_limit = min(max_external_token, len(hashes) * self.hash_block_size)
        for group_id, unit in units.items():
            group_objects = []
            for token_end in range(local_tokens + unit, lookup_limit + 1, unit):
                block_hash = self._object_hash_at_token_end(hashes, token_end)
                rank_keys = _rank_keys(self.codec, self.topology, block_hash, group_id)
                group_objects.append((block_hash, rank_keys))
                keys.extend(rank_keys)
            objects[group_id] = group_objects
        return _LookupContext(
            request, local_tokens, request.num_tokens, hashes, full_only, objects, keys
        )

    def _lookup_all_ranks(self, objects: Sequence[Sequence[str]]) -> list[bool | None]:
        """Look up each object's rank keys, first rank first, as one flat list.

        Callers only use whether every rank holds an object. Ranks store an
        object together, and a hash-granular lookup probes far more positions
        than hold anything, so the first rank is asked about every object and
        the other ranks only about the objects it holds. Every key of any other
        object repeats the first rank's answer: missing, or `None` when that
        rank is unavailable.
        """
        assert self.runtime is not None
        if not objects:
            return []
        first = list(self.runtime.lookup([keys[0] for keys in objects]))
        if len(first) != len(objects):
            raise ValueError("lookup returned an invalid result length")
        others = [
            key
            for keys, held in zip(objects, first, strict=True)
            if held
            for key in keys[1:]
        ]
        rest = list(self.runtime.lookup(others)) if others else []
        if len(rest) != len(others):
            raise ValueError("lookup returned an invalid result length")
        hits: list[bool | None] = []
        position = 0
        for keys, held in zip(objects, first, strict=True):
            if held:
                hits.append(held)
                hits.extend(rest[position : position + len(keys) - 1])
                position += len(keys) - 1
            else:
                hits.extend([held] * len(keys))
        return hits

    def _coordinate_external_hits(
        self,
        request_hashes: list[bytes],
        local_tokens: int,
        max_external_tokens: int,
        logical_objects_by_group: dict[int, list[tuple[bytes, tuple[str, ...]]]],
        logical_hits_by_group: dict[int, list[bool]],
    ) -> tuple[int, tuple[tuple[bytes | None, ...], ...]]:
        """Apply the core KV cache coordinator to runtime lookup results."""
        coordinator = self._lookup_coordinator
        assert coordinator is not None
        pool = self._lookup_pool
        try:
            pool.hits = [
                {
                    block_hash
                    for (block_hash, _), hit in zip(
                        logical_objects_by_group[group_id],
                        logical_hits_by_group[group_id],
                        strict=True,
                    )
                    if hit
                }
                for group_id in self.kv_cache_config.prefix_cacheable_group_ids
            ]
            if local_tokens:
                groups = self.kv_cache_config.kv_cache_groups
                for group_index, group_id in enumerate(
                    self.kv_cache_config.prefix_cacheable_group_ids
                ):
                    if self.completes_divergent_hits and not issubclass(
                        groups[group_id].manager_cls, FullAttentionManager
                    ):
                        # A diverged local hit gives lagging groups fresh blocks.
                        continue
                    for token_end in range(
                        self._lookup_units[group_id],
                        local_tokens + 1,
                        self._lookup_units[group_id],
                    ):
                        block_hash = self._object_hash_at_token_end(
                            request_hashes, token_end
                        )
                        if self._has_local_block(group_id, block_hash):
                            pool.hits[group_index].add(block_hash)
            hit_blocks, hit_length, _ = coordinator.find_longest_cache_hit(
                cast(list[BlockHash], request_hashes),
                local_tokens + max_external_tokens,
            )
            block_hashes_by_group = tuple(
                tuple(
                    None
                    if block.is_null or block.block_hash is None
                    else get_block_hash(block.block_hash)
                    for block in group_blocks
                )
                for group_blocks in hit_blocks
            )
            return max(0, hit_length - local_tokens), block_hashes_by_group
        finally:
            self._reset_lookup_coordinator()

    def _full_attention_lookup(self, request: Request) -> bool:
        """Whether the lookup matches full-attention groups only: a
        range-aware remote prefill, whose P/D connector restores the other
        groups."""
        return self._range_aware_load and bool(
            (request.kv_transfer_params or {}).get("do_remote_prefill")
        )

    def loaded_group_ids(self, request: Request) -> tuple[int, ...]:
        """Groups that a load of the lookup hit for `request` restores."""
        if self._full_attention_lookup(request):
            return tuple(self._full_attention_block_sizes)
        return self.kv_cache_config.prefix_cacheable_group_ids

    def _full_attention_hit(
        self,
        context: _LookupContext,
        logical_hits_by_group: dict[int, list[bool]],
    ) -> tuple[int, tuple[tuple[bytes | None, ...], ...]]:
        """Whole blocks that every full-attention group holds.

        The P/D connector that loads the rest of a remote-prefill request
        restores the other groups at the prompt end, so their objects need not
        be in the pool.
        """
        group_ids = self.kv_cache_config.prefix_cacheable_group_ids
        full = self._full_attention_block_sizes
        if not full:
            return 0, ()
        alignment = math.lcm(*full.values())
        local_tokens = context.local_tokens
        if local_tokens % alignment:
            return 0, ()
        matched = min(
            (hits.index(False) if False in hits else len(hits)) * full[group_id]
            for group_id, hits in logical_hits_by_group.items()
        )
        matched -= matched % alignment
        # Preserve absolute block indices without rehashing the local prefix.
        return matched, tuple(
            (None,) * (local_tokens // full[group_id])
            + tuple(
                h for h, _ in context.objects[group_id][: matched // full[group_id]]
            )
            if group_id in full
            else ()
            for group_id in group_ids
        )

    def _reset_lookup_coordinator(self) -> None:
        self._lookup_pool.clear_lookup()

    @property
    def supports_load_range(self) -> bool:
        # The range covers full-attention groups only, so the other groups must
        # be sliding windows or Mamba states that another connector restores.
        return self.enable_lookup and all(
            issubclass(
                self.kv_cache_config.kv_cache_groups[group_id].manager_cls,
                (FullAttentionManager, SlidingWindowManager, MambaManager),
            )
            for group_id in self.kv_cache_config.prefix_cacheable_group_ids
        )

    @property
    def completes_divergent_hits(self) -> bool:
        """Whether a local hit that only full-attention groups reach may stand:
        as a range-aware child, the P/D connector restores the other groups.
        Core keeps such a hit only on models with Mamba layers."""
        return (
            self._range_aware_load
            and self.supports_load_range
            and self.kv_cache_config.has_mamba_layers
            and self._one_full_attention_lookup
        )

    def update_state_after_alloc_for_range(
        self, request: Request, blocks: KVCacheBlocks, load_range: KVLoadRange
    ) -> None:
        """Load only the full-attention part of the lookup hit inside
        `load_range`. A range ending inside a block loads that block's whole
        object; D recomputes the tokens past the range."""
        num_tokens = load_range.num_tokens
        if num_tokens:
            spec = self._load_specs[request.request_id]
            end = load_range.end_token
            if not spec.block_hashes_by_group:
                # One full-attention group, whose keys are positional.
                block_size = self.group_block_sizes[0]
                end = min(cdiv(end, block_size) * block_size, spec.external_tokens)
            groups = self.kv_cache_config.kv_cache_groups
            narrowed = []
            for group_id, hashes in zip(
                self.kv_cache_config.prefix_cacheable_group_ids,
                spec.block_hashes_by_group,
            ):
                if not issubclass(groups[group_id].manager_cls, FullAttentionManager):
                    narrowed.append((None,) * len(hashes))
                    continue
                narrowed.append(hashes[: cdiv(end, self.group_block_sizes[group_id])])
            self._load_specs[request.request_id] = LoadSpec(
                load_range.start_token, end, tuple(narrowed)
            )
            num_tokens = end - load_range.start_token
        self.update_state_after_alloc(request, blocks, num_tokens)

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        self._requests[request.request_id] = request
        block_groups = blocks.get_block_ids(
            group_ids=self.kv_cache_config.prefix_cacheable_group_ids
        )
        if not block_groups:
            return
        tracker = self._tracker_for_request(request.request_id)
        # Core passes the request's whole table on every admission. A request
        # whose load failed is recomputed into newly allocated blocks.
        tracker.replace_blocks(tuple(list(group) for group in block_groups))
        if num_external_tokens <= 0:
            self._pending_loads.pop(request.request_id, None)
            self._load_specs.pop(request.request_id, None)
            return
        spec = self._load_specs.get(request.request_id)
        if spec is not None:
            tracker.load_spec = spec
            # A request admitted without its load would wait for it forever.
            assert num_external_tokens == spec.num_tokens_to_load, (
                f"UMBP matched {spec.num_tokens_to_load} external tokens for "
                f"request {request.request_id} but {num_external_tokens} were "
                "allocated"
            )
        plans = self._load_plans_for_external_tokens(
            request,
            tracker,
            block_groups,
            num_external_tokens,
        )
        self._pending_loads[request.request_id] = plans

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> UMBPConnectorMetadata:
        meta = UMBPConnectorMetadata(async_load=self.load_async)
        reserved_store_keys = {
            key for event in self._store_events.values() for key in event.iter_keys()
        }
        for request_id in scheduler_output.finished_req_ids:
            self._pending_loads.pop(request_id, None)
            self._load_specs.pop(request_id, None)
            self._request_trackers.pop(request_id, None)
            self._requests.pop(request_id, None)
            pending = self._pending_lookups.pop(request_id, None)
            if pending is not None:
                pending.future.cancel()
            self._drop_hit_residency(request_id)
        staged_stores: list[tuple[_StagedStore, int, dict[int, set[int]] | None]] = []
        for request in scheduler_output.scheduled_new_reqs:
            load_plans = self._pending_loads.pop(request.req_id, [])
            self._load_specs.pop(request.req_id, None)
            if load_plans:
                meta.load_requests[request.req_id] = load_plans
                continue
            tracker = self._tracker_for_request(request.req_id)
            total_tokens = (
                request.num_computed_tokens
                + scheduler_output.num_scheduled_tokens[request.req_id]
            )
            tracked_request = self._requests.get(request.req_id)
            if not self.store_enabled or self.lazy_offload or tracked_request is None:
                self._drop_hit_residency(request.req_id)
                logger.debug(
                    "UMBP store planning request=%s tokens=%d plans=0 keys=()",
                    request.req_id,
                    total_tokens,
                )
                continue
            staged = self._stage_store(
                tracked_request,
                tracker,
                total_tokens,
                block_ids_override=tuple(
                    request.block_ids[group_id]
                    for group_id in (self.kv_cache_config.prefix_cacheable_group_ids)
                ),
            )
            # Blocks of a restored hit are checked as before. A local prefix
            # hit is checked only while lookups are on: in this batch, or with
            # `lookup_async` by the lookup that ran with its pool lookup.
            restored = tracker.load_spec.external_tokens if tracker.load_spec else 0
            local = request.num_computed_tokens if self.enable_lookup else 0
            background = self._take_hit_residency(tracked_request, local)
            if self.lookup_async and not restored:
                staged_stores.append((staged, 0, background or {}))
            else:
                staged_stores.append((staged, max(restored, local), None))
        resident_by_request = self._batched_hit_residency(
            [(staged, hit_tokens) for staged, hit_tokens, _ in staged_stores]
        )
        for staged, _, background in staged_stores:
            store_plans = self._plan_staged_store(
                staged,
                (
                    background
                    if background is not None
                    else resident_by_request.get(staged.request_id, {})
                ),
                skip_keys=reserved_store_keys,
            )
            logger.debug(
                "UMBP store planning request=%s plans=%d keys=%s",
                staged.request_id,
                len(store_plans),
                tuple(store_plans.keys),
            )
            if store_plans:
                meta.store_requests[staged.request_id] = store_plans
                reserved_store_keys.update(store_plans.keys)

        block_state = getattr(scheduler_output, "kv_connector_block_state", None)
        cached_reqs = scheduler_output.scheduled_cached_reqs
        for request_index, request_id in enumerate(cached_reqs.req_ids):
            load_plans = self._pending_loads.pop(request_id, [])
            self._load_specs.pop(request_id, None)
            if load_plans:
                meta.load_requests[request_id] = load_plans
            elif self.store_enabled and not self.lazy_offload:
                cached_request = self._requests.get(request_id)
                cached_tracker = self._request_trackers.get(request_id)
                if cached_request is not None and cached_tracker is not None:
                    num_computed_tokens = cached_reqs.num_computed_tokens[request_index]
                    # num_tokens counts sampled tokens, so a decode step is still
                    # short of it; only the prompt bounds the prefill.
                    is_prefill = num_computed_tokens < cached_request.num_prompt_tokens
                    if not is_prefill and not self.save_decode_cache:
                        continue
                    new_block_ids = cached_reqs.new_block_ids[request_index]
                    if new_block_ids:
                        selected = tuple(
                            new_block_ids[group_id]
                            for group_id in (
                                self.kv_cache_config.prefix_cacheable_group_ids
                            )
                        )
                        cached_tracker.update_blocks(selected)
                    # The appended table keeps blocks core has since freed, such
                    # as sliding-window blocks out of the window, which a store
                    # would read; core's current table does not.
                    current = (
                        block_state.get_block_ids(request_id)
                        if block_state is not None
                        else None
                    )
                    if current is not None:
                        cached_tracker.block_ids = tuple(
                            list(current[group_id])
                            for group_id in (
                                self.kv_cache_config.prefix_cacheable_group_ids
                            )
                        )
                    total_tokens = (
                        num_computed_tokens
                        + scheduler_output.num_scheduled_tokens[request_id]
                    )
                    if not self.save_decode_cache:
                        total_tokens = min(
                            total_tokens, cached_request.num_prompt_tokens
                        )
                    store_plans = self._store_plans(
                        cached_request,
                        cached_tracker,
                        total_tokens,
                        block_ids_override=cached_tracker.block_ids,
                        skip_keys=reserved_store_keys,
                    )
                    if store_plans:
                        meta.store_requests[request_id] = store_plans
                        reserved_store_keys.update(store_plans.keys)

        # Async loads are admitted without scheduling model tokens, so those
        # requests are absent from both scheduled request collections above.
        # Forward their plans explicitly so workers can start the transfer and
        # eventually move the request out of WAITING_FOR_REMOTE_KVS.
        for request_id, load_plans in list(self._pending_loads.items()):
            self._pending_loads.pop(request_id, None)
            self._load_specs.pop(request_id, None)
            if load_plans:
                meta.load_requests[request_id] = load_plans

        if not self.load_async and scheduler_output.new_block_ids_to_zero:
            # Zeroing is queued on the forward stream, which a transfer is not
            # ordered behind, so it could wipe a synchronous load. The load
            # overwrites its blocks whole, as core relies on for async loads.
            # Blocks a load fails to fill need no zeroing either: core zeroes
            # them when it reallocates them, and with one cache group (the only
            # layout loaded synchronously) their bytes never change precision.
            loaded = {
                block_id
                for plans in meta.load_requests.values()
                for block_id in (
                    plans.block_ids
                    if isinstance(plans, BlockLoadBatch)
                    else (plan.block_id for plan in plans)
                )
            }
            scheduler_output.new_block_ids_to_zero = [
                block_id
                for block_id in scheduler_output.new_block_ids_to_zero
                if block_id not in loaded
            ]

        for request_id in scheduler_output.preempted_req_ids or set():
            meta.preempted_request_ids.add(request_id)
            self._load_specs.pop(request_id, None)
            if preempted_tracker := self._request_trackers.get(request_id):
                preempted_tracker.reset()

        if (
            self.store_enabled
            and block_state is not None
            and block_state.boundary_state_offloads
        ):
            self._add_boundary_state_plans(
                block_state,
                meta,
                set(scheduler_output.finished_req_ids),
                set(scheduler_output.preempted_req_ids or ()),
            )

        finished_stores = self._pending_finished_stores
        self._pending_finished_stores = {}
        for plans in finished_stores.values():
            meta.store_plans.extend(plans)
        lazy_plans: list[BlockTransferPlan] = []
        lazy_window: tuple[int, ...] = ()
        if self.lazy_offload:
            # Requests finishing (request_finished), admitted or preempted, or
            # growing into new blocks are what move the eviction end of the
            # free queue. Steps without them skip the scan.
            if (
                scheduler_output.scheduled_new_reqs
                or scheduler_output.preempted_req_ids
                or any(
                    (block_ids := cached_reqs.new_block_ids[index]) is not None
                    and any(block_ids)
                    for index in range(len(cached_reqs.req_ids))
                )
            ):
                self._lazy_scan_pending = True
            now = time.monotonic()
            if now >= self._lazy_retry_at and now >= self._lazy_store_retry_at:
                lazy_plans, lazy_window, lookup_succeeded = (
                    self._prepare_lazy_store_plans()
                )
                meta.store_plans.extend(lazy_plans)
                self._record_lazy_lookup(lookup_succeeded)
                if lazy_plans:
                    # Pinning shifts later blocks into the window.
                    self._lazy_scan_pending = True
        event_plan_groups = tuple(meta.store_plan_groups())
        if event_plan_groups:
            event = self._store_event_counter
            self._store_event_counter += 1
            meta.store_event = event
            self._store_events[event] = _StoreEvent(
                event_plan_groups,
                lazy_block_ids=tuple(
                    dict.fromkeys(plan.block_id for plan in lazy_plans)
                ),
                lazy_window_block_ids=lazy_window,
            )
            if self._kv_cache_manager is not None:
                self._kv_cache_manager.touch_block_ids(
                    dict.fromkeys(
                        block_id
                        for plans in event_plan_groups
                        for block_id in (
                            plans.block_ids
                            if isinstance(plans, BlockStoreBatch)
                            else (plan.block_id for plan in plans)
                        )
                    )
                )
                # Transfer ownership from request-finish pins to the event.
                for plans in finished_stores.values():
                    self._kv_cache_manager.free_block_ids(
                        dict.fromkeys(plan.block_id for plan in plans)
                    )
        return meta

    def _prepare_lazy_store_plans(
        self,
    ) -> tuple[list[BlockTransferPlan], tuple[int, ...], bool]:
        """Return plans, their blocks found in the window, and lookup success."""
        kv_cache_manager = self._kv_cache_manager
        if (
            kv_cache_manager is None
            or self.runtime is None
            or self.codec is None
            or self._lazy_target_blocks <= 0
        ):
            self._lazy_scan_pending = False
            return [], (), True
        now = time.monotonic()
        if now < self._lazy_store_retry_at:
            return [], (), True
        recheck = now >= self._lazy_recheck_at
        if not self._lazy_scan_pending and not recheck:
            return [], (), True
        self._lazy_scan_pending = False
        candidates: list[_LazyCandidate] = []
        seen_keys: set[str] = set()
        observed_keys: set[str] = set()
        expanded_chains: dict[int, int] = {}
        visited_by_group: dict[int, int] = {}
        unhashed = 0
        walked: list[BlockHashInfo] = []
        window_position: dict[int, int] = {}
        in_flight_keys = {
            key for event in self._store_events.values() for key in event.iter_keys()
        }
        prefix_groups = self.kv_cache_config.prefix_cacheable_group_ids
        settled = self._lazy_settled
        if recheck:
            settled.clear()

        def add_candidate(
            block_id: int,
            key: str,
            group_id: int,
            block_hash: bytes,
        ) -> None:
            observed_keys.add(key)
            if not recheck and self._lazy_confirmed.get(key) == (
                block_id,
                block_hash,
            ):
                return
            if key in seen_keys or key in in_flight_keys:
                return
            seen_keys.add(key)
            candidates.append((block_id, key, group_id, block_hash))

        for covered, info in enumerate(
            kv_cache_manager.iter_free_block_hashes(self._lazy_target_blocks)
        ):
            if info.block_id == NULL_BLOCK_ID or info.block_hash is None:
                unhashed += 1
                continue
            window_position[info.block_id] = covered
            # Allocation moves this window nearly every step under load, so
            # most blocks were already resolved by an earlier scan.
            if settled.get(info.block_id) == info.block_hash:
                continue
            walked.append(info)
            block_hashes = (info.block_hash, *info.secondary_hashes)
            for block_hash_with_group in block_hashes:
                group_id, block_hash, key = _decode_lazy_block_hash(
                    self.codec, block_hash_with_group
                )
                if group_id not in prefix_groups:
                    continue
                visited_by_group[group_id] = visited_by_group.get(group_id, 0) + 1
                add_candidate(info.block_id, key, group_id, block_hash)

            chain_entry = self._lazy_prefix_chains_by_block.get(info.block_id)
            if chain_entry is None:
                continue
            chain, chain_index = chain_entry
            _, _, tail_group_id, tail_hash = chain[chain_index]
            expected_tail_hash = make_block_hash_with_group_id(
                BlockHash(tail_hash), tail_group_id
            )
            if (
                expected_tail_hash != info.block_hash
                and expected_tail_hash not in info.secondary_hashes
            ):
                # Block IDs are recycled. Do not expand a prefix chain whose
                # tail identity no longer matches the free-queue block.
                del self._lazy_prefix_chains_by_block[info.block_id]
                continue
            start = expanded_chains.get(id(chain), 0)
            if chain_index < start:
                continue
            expanded_chains[id(chain)] = chain_index + 1
            # Tail first, as core freed them, so completed stores return the
            # chain to the free queue in its original eviction order.
            for block_id, key, group_id, block_hash in reversed(
                chain[start : chain_index + 1]
            ):
                if key in seen_keys or key in in_flight_keys:
                    continue
                if block_id == NULL_BLOCK_ID:
                    continue
                prefix_info = kv_cache_manager.get_block_hash_info(block_id)
                expected_hash = make_block_hash_with_group_id(
                    BlockHash(block_hash), group_id
                )
                if (
                    expected_hash != prefix_info.block_hash
                    and expected_hash not in prefix_info.secondary_hashes
                ):
                    continue
                add_candidate(block_id, key, group_id, block_hash)

        logger.debug(
            "UMBP lazy scan target=%d free=%d unhashed=%d walked=%d "
            "keys_by_group=%s candidates=%d",
            self._lazy_target_blocks,
            kv_cache_manager.get_num_free_blocks(),
            unhashed,
            len(walked),
            tuple(sorted(visited_by_group.items())),
            len(candidates),
        )
        if recheck:
            # Settled blocks skip the walk above, so only a full scan sees
            # every key still in the window and can bound the cache.
            self._lazy_confirmed = {
                key: identity
                for key, identity in self._lazy_confirmed.items()
                if key in observed_keys or key in in_flight_keys
            }
            self._lazy_recheck_at = now + _LAZY_RECHECK_S
        if not candidates:
            self._settle_lazy_blocks(walked)
            return [], (), True
        keys = [
            rank_key
            for _, _, group_id, block_hash in candidates
            for rank_key in _rank_keys(self.codec, self.topology, block_hash, group_id)
        ]
        # Synchronous on purpose: this step's pins move later blocks toward
        # eviction, so a miss must be pinned now, and a lookup thread left to
        # compete with the engine loop can stall into a false "unavailable".
        # Confirmed keys make this lookup small except for the periodic
        # recheck.
        try:
            hits = list(self.runtime.lookup(keys))
        except Exception as exc:
            logger.warning("UMBP lazy residency lookup failed: %s", exc)
            return [], (), False
        plans, ok = self._lazy_plans_for_hits(candidates, hits)
        if ok:
            self._settle_lazy_blocks(walked)
        window = sorted(
            {plan.block_id for plan in plans} & window_position.keys(),
            key=window_position.__getitem__,
        )
        return plans, tuple(window), ok

    def _settle_lazy_blocks(self, walked: Sequence[BlockHashInfo]) -> None:
        """Mark walked blocks whose keys and prefix chain are all confirmed."""
        assert self.codec is not None and self._kv_cache_manager is not None
        kv_cache_manager = self._kv_cache_manager
        prefix_groups = self.kv_cache_config.prefix_cacheable_group_ids
        confirmed = self._lazy_confirmed
        closed: dict[int, int] = {}
        for info in walked:
            block_id = info.block_id
            block_hash = info.block_hash
            # Aliases can gain keys while the block is reused, which its
            # primary hash would not show.
            if block_hash is None or info.secondary_hashes:
                continue
            group_id, raw_hash, key = _decode_lazy_block_hash(self.codec, block_hash)
            if group_id in prefix_groups and confirmed.get(key) != (
                block_id,
                raw_hash,
            ):
                continue
            chain_entry = self._lazy_prefix_chains_by_block.get(block_id)
            if chain_entry is not None:
                chain, chain_index = chain_entry
                done = closed.get(id(chain))
                if done is None:
                    done = 0
                    for prefix_id, chain_key, chain_group, chain_hash in chain:
                        if (
                            confirmed.get(chain_key) != (prefix_id, chain_hash)
                            and prefix_id != NULL_BLOCK_ID
                        ):
                            # The walk skips a recycled prefix block, so
                            # nothing is left to store for it.
                            prefix_info = kv_cache_manager.get_block_hash_info(
                                prefix_id
                            )
                            expected = make_block_hash_with_group_id(
                                BlockHash(chain_hash), chain_group
                            )
                            if (
                                expected == prefix_info.block_hash
                                or expected in prefix_info.secondary_hashes
                            ):
                                break
                        done += 1
                    closed[id(chain)] = done
                if done <= chain_index:
                    continue
            self._lazy_settled[block_id] = block_hash

    def _lazy_plans_for_hits(
        self,
        candidates: Sequence[_LazyCandidate],
        hits: Sequence[bool | None],
    ) -> tuple[list[BlockTransferPlan], bool]:
        assert self.codec is not None
        widths = [
            self.codec.keys_per_object(self.topology, group_id)
            for _, _, group_id, _ in candidates
        ]
        expected = sum(widths)
        if len(hits) != expected or any(hit is None for hit in hits):
            # Unreachable is not absent. Storing the window on it would
            # resubmit every block each step while the pool is down.
            logger.warning(
                "UMBP lazy residency lookup unavailable (%d results for %d keys)",
                len(hits),
                expected,
            )
            return [], False
        plans: list[BlockTransferPlan] = []
        offset = 0
        for (block_id, key, group_id, block_hash), width in zip(
            candidates, widths, strict=True
        ):
            start = offset
            offset += width
            if all(hits[start : start + width]):
                self._lazy_confirmed[key] = (block_id, block_hash)
                continue
            self._lazy_confirmed.pop(key, None)
            plans.append(
                BlockTransferPlan(
                    key=key,
                    block_id=block_id,
                    group_id=group_id,
                    block_hash=block_hash,
                    block_size=self.group_block_sizes[group_id],
                )
            )
        return plans, True

    @staticmethod
    def _lazy_backoff(failures: int) -> float:
        return min(_LAZY_RETRY_MAX_S, _LAZY_RETRY_INITIAL_S * 2 ** min(failures, 16))

    def _record_lazy_lookup(self, succeeded: bool) -> None:
        if succeeded:
            self._lazy_lookup_failures = 0
            self._lazy_retry_at = 0.0
            return
        self._lazy_retry_at = time.monotonic() + self._lazy_backoff(
            self._lazy_lookup_failures
        )
        self._lazy_lookup_failures += 1
        self._lazy_scan_pending = True

    def _record_lazy_store(self, event: _StoreEvent) -> None:
        lazy_block_ids = set(event.lazy_block_ids)
        failed = False
        for plan in event.iter_plans():
            if plan.block_id not in lazy_block_ids or plan.block_hash is None:
                continue
            if (plan.group_id, plan.block_hash) in event.result.failed_objects:
                failed = True
                self._lazy_confirmed.pop(plan.key, None)
            else:
                self._lazy_confirmed[plan.key] = (plan.block_id, plan.block_hash)
        if not failed:
            self._lazy_store_failures = 0
            self._lazy_store_retry_at = 0.0
            return
        self._lazy_store_retry_at = time.monotonic() + self._lazy_backoff(
            self._lazy_store_failures
        )
        self._lazy_store_failures += 1
        self._lazy_scan_pending = True

    def _add_boundary_state_plans(
        self,
        block_state: KVConnectorBlockState,
        meta: UMBPConnectorMetadata,
        finished: set[str],
        preempted: set[str],
    ) -> None:
        """Store exact Mamba/hybrid boundary blocks handed off by core."""
        if self.codec is None:
            return
        prefix_groups = set(self.kv_cache_config.prefix_cacheable_group_ids)
        for request_id, entries in block_state.boundary_state_offloads.items():
            if request_id in finished or request_id in preempted:
                logger.debug(
                    "UMBP boundary offloads dropped request=%s entries=%d: %s",
                    request_id,
                    len(entries),
                    "finished" if request_id in finished else "preempted",
                )
                continue
            request = self._requests.get(request_id)
            tracker = self._request_trackers.get(request_id)
            if request is None or tracker is None:
                logger.debug(
                    "UMBP boundary offloads dropped request=%s entries=%d: untracked",
                    request_id,
                    len(entries),
                )
                continue
            boundaries = sorted({boundary for _, _, boundary in entries})
            # Core hands off only state pages; a boundary inside an attention
            # block also needs that block's page. It comes from core's current
            # table: the tracker's grows only with eager stores.
            pages: list[tuple[int, int, int]] = []
            block_ids: tuple[list[int], ...] | None = None
            for group_id in self.kv_cache_config.prefix_cacheable_group_ids:
                group = self.kv_cache_config.kv_cache_groups[group_id]
                if not issubclass(group.manager_cls, FullAttentionManager):
                    continue
                block_size = self.group_block_sizes[group_id]
                for boundary in boundaries:
                    if not boundary % block_size:
                        continue
                    if block_ids is None:
                        block_ids = block_state.get_block_ids(request_id) or ()
                    index = boundary // block_size
                    if group_id < len(block_ids) and index < len(block_ids[group_id]):
                        pages.append((group_id, block_ids[group_id][index], boundary))
            plans: list[BlockTransferPlan] = []
            for group_id, block_id, boundary_tokens in [*entries, *pages]:
                if group_id not in prefix_groups or block_id == NULL_BLOCK_ID:
                    continue
                if boundary_tokens <= 0:
                    continue
                hash_index = boundary_tokens // self.hash_block_size - 1
                if not 0 <= hash_index < len(request.block_hashes):
                    continue
                block_hash = request.block_hashes[hash_index]
                plans.append(
                    BlockTransferPlan(
                        key=self.codec.key(block_hash, group_id),
                        block_id=block_id,
                        request_id=request_id,
                        group_id=group_id,
                        block_hash=block_hash,
                        parent_block_hash=(
                            request.block_hashes[hash_index - 1]
                            if self.enable_kv_cache_events and hash_index > 0
                            else None
                        ),
                        block_size=self.group_block_sizes[group_id],
                    )
                )
            logger.debug(
                "UMBP boundary offloads request=%s offered=%d stored=%d boundaries=%s",
                request_id,
                len(entries),
                len(plans),
                boundaries,
            )
            if plans:
                meta.store_plans.extend(plans)

    def _tracker_for_request(self, request_id: str) -> RequestTracker:
        return self._request_trackers.setdefault(request_id, RequestTracker())

    def _load_plans_for_external_tokens(
        self,
        request: Any,
        tracker: RequestTracker,
        block_groups: tuple[list[int], ...],
        num_external_tokens: int,
    ) -> BlockLoadBatch:
        """Batch the logical objects selected by the external hit window."""
        assert self.codec is not None
        group_ids = self.kv_cache_config.prefix_cacheable_group_ids
        spec = tracker.load_spec
        local_tokens = spec.local_tokens if spec is not None else 0
        end_tokens = local_tokens + num_external_tokens
        keys: list[str] = []
        destinations: list[int] = []
        groups: list[int] = []
        if spec is not None and spec.block_hashes_by_group:
            for group_index, group_id in enumerate(group_ids):
                group_block_size = self.group_block_sizes[group_id]
                start_block = local_tokens // group_block_size
                for block_index, block_hash in enumerate(
                    spec.block_hashes_by_group[group_index]
                ):
                    if block_index < start_block or block_hash is None:
                        continue
                    block_id = block_groups[group_index][block_index]
                    if block_id == NULL_BLOCK_ID:
                        raise RuntimeError(
                            "UMBP external hit mapped a runtime object to a null "
                            f"destination block for group {group_id}"
                        )
                    keys.append(self.codec.key(block_hash, group_id=group_id))
                    destinations.append(block_id)
                    groups.append(group_id)
            return BlockLoadBatch(keys, destinations, groups, request.request_id)
        for group_index, group_id in enumerate(group_ids):
            group_block_size = self.group_block_sizes[group_id]
            start_block = local_tokens // group_block_size
            num_full_blocks = end_tokens // group_block_size
            for block_index in range(start_block, num_full_blocks):
                token_end = (block_index + 1) * group_block_size
                keys.append(
                    self.codec.key(
                        self._object_hash_at_token_end(request.block_hashes, token_end),
                        group_id=group_id,
                    )
                )
                destinations.append(block_groups[group_index][block_index])
                groups.append(group_id)
        partial_tokens = end_tokens % self.block_size
        if partial_tokens and self.enable_partial_hash_hits:
            hash_index = end_tokens // self.hash_block_size - 1
            for group_index, group_id in enumerate(group_ids):
                block_index = end_tokens // self.group_block_sizes[group_id]
                group_block_ids = block_groups[group_index]
                if (
                    block_index >= len(group_block_ids)
                    or group_block_ids[block_index] == NULL_BLOCK_ID
                ):
                    raise RuntimeError("UMBP partial hit has no destination block")
                keys.append(self.codec.key(request.block_hashes[hash_index], group_id))
                destinations.append(group_block_ids[block_index])
                groups.append(group_id)
        return BlockLoadBatch(keys, destinations, groups, request.request_id)

    def _object_hash_at_token_end(
        self, hashes: Sequence[bytes], token_end: int
    ) -> bytes:
        hash_index = token_end // self.hash_block_size - 1
        if hash_index < 0 or hash_index >= len(hashes):
            raise ValueError(
                f"request has {len(hashes)} hashes, needs index {hash_index}"
            )
        return hashes[hash_index]

    def _store_plans(
        self,
        request: Any,
        tracker: RequestTracker,
        token_count: int,
        block_ids_override: tuple[list[int], ...] | None = None,
        skip_keys: set[str] | None = None,
    ) -> BlockStoreBatch:
        """Describe full blocks produced by a scheduled prefill. Blocks of a
        restored hit are stored only if the pool no longer holds them."""
        staged = self._stage_store(request, tracker, token_count, block_ids_override)
        resident = (
            self._restored_store_blocks(
                staged.request,
                staged.block_ranges,
                tracker.load_spec.external_tokens,
                staged.block_groups,
            )
            if tracker.load_spec is not None and self.codec is not None
            else {}
        )
        return self._plan_staged_store(staged, resident, skip_keys)

    def _stage_store(
        self,
        request: Any,
        tracker: RequestTracker,
        token_count: int,
        block_ids_override: tuple[list[int], ...] | None = None,
    ) -> _StagedStore:
        """Advance the save watermark and pick the blocks a prefill stores."""
        request_id = getattr(request, "request_id", None) or request.req_id
        group_ids = self.kv_cache_config.prefix_cacheable_group_ids
        block_groups = (
            block_ids_override
            if block_ids_override is not None
            else tuple(request.block_ids[group_id] for group_id in group_ids)
        )
        if self.codec is None:
            return _StagedStore(request, request_id, block_groups, {})
        # Scheduled speculative tokens are not yet verified and have no block
        # hash; a block is storable only once its hash exists.
        token_count = min(token_count, len(request.block_hashes) * self.hash_block_size)
        previous_saved_tokens = tracker.saved_tokens
        # Hash-aligned rather than block-aligned: a group with smaller blocks
        # than the largest must not wait for that group's block to fill.
        save_to = tracker.mark_saved(token_count, self.hash_block_size)
        candidate_ranges = {
            group_id: range(
                previous_saved_tokens // self.group_block_sizes[group_id],
                min(save_to // self.group_block_sizes[group_id], len(block_ids)),
            )
            for group_id, block_ids in zip(group_ids, block_groups)
            if group_id not in self._boundary_handoff_groups
        }
        block_ranges = {
            group_id: tuple(
                index
                for relative_index, index in enumerate(indices)
                if mask is None or mask[relative_index]
            )
            for group_id, indices in candidate_ranges.items()
            for mask in (self._store_mask(request, group_id, indices),)
        }
        return _StagedStore(request, request_id, block_groups, block_ranges)

    def _plan_staged_store(
        self,
        staged: _StagedStore,
        resident_blocks: Mapping[int, set[int]],
        skip_keys: set[str] | None = None,
    ) -> BlockStoreBatch:
        """Describe the staged blocks, except those the pool still holds."""
        request = staged.request
        keys: list[str] = []
        source_block_ids: list[int] = []
        plan_group_ids: list[int] = []
        block_hashes: list[bytes] = []
        parent_block_hashes: list[bytes | None] = []
        token_ids_by_block: list[tuple[int, ...]] = []
        block_sizes: list[int] = []
        group_ids = self.kv_cache_config.prefix_cacheable_group_ids
        for group_id, block_ids in zip(group_ids, staged.block_groups):
            if group_id not in staged.block_ranges:
                continue
            assert self.codec is not None
            group_block_size = self.group_block_sizes[group_id]
            resident = resident_blocks.get(group_id, ())
            for index in staged.block_ranges[group_id]:
                if block_ids[index] == NULL_BLOCK_ID or index in resident:
                    continue
                token_end = (index + 1) * group_block_size
                block_hash = self._object_hash_at_token_end(
                    request.block_hashes, token_end
                )
                key = self.codec.key(block_hash, group_id=group_id)
                if skip_keys is not None and key in skip_keys:
                    continue
                keys.append(key)
                source_block_ids.append(block_ids[index])
                plan_group_ids.append(group_id)
                block_hashes.append(block_hash)
                parent_block_hashes.append(
                    self._object_hash_at_token_end(
                        request.block_hashes, token_end - group_block_size
                    )
                    if self.enable_kv_cache_events and index > 0
                    else None
                )
                # The hash also covers the next lookahead tokens.
                hash_end = token_end + self.num_hash_lookahead_tokens
                token_ids_by_block.append(
                    tuple(request.all_token_ids[index * group_block_size : hash_end])
                    if self.enable_kv_cache_events
                    else ()
                )
                block_sizes.append(group_block_size)
        return BlockStoreBatch(
            keys,
            source_block_ids,
            plan_group_ids,
            block_hashes,
            parent_block_hashes,
            token_ids_by_block,
            block_sizes,
            staged.request_id,
        )

    def _submit_hit_residency(self, request: Request, hit_tokens: int) -> None:
        """Look up, off the scheduler thread, whether the pool still holds the
        blocks of a request's local prefix hit (`lookup_async`)."""
        if not self.store_enabled or self.lazy_offload or hit_tokens <= 0:
            return
        current = self._hit_residency_lookups.get(request.request_id)
        if (
            current is not None
            and current.request is request
            and current.hit_tokens == hit_tokens
        ):
            return
        self._drop_hit_residency(request.request_id)
        assert self.codec is not None
        blocks = tuple(
            (group_id, index)
            for group_id in self.kv_cache_config.prefix_cacheable_group_ids
            if group_id not in self._boundary_handoff_groups
            for index in range(hit_tokens // self.group_block_sizes[group_id])
        )
        objects = [
            _rank_keys(
                self.codec,
                self.topology,
                self._object_hash_at_token_end(
                    request.block_hashes,
                    (index + 1) * self.group_block_sizes[group_id],
                ),
                group_id,
            )
            for group_id, index in blocks
        ]
        if objects:
            self._hit_residency_lookups[request.request_id] = _HitResidencyLookup(
                request,
                hit_tokens,
                blocks,
                self._lookup_executor.submit(self._lookup_all_ranks, objects),
            )

    def _drop_hit_residency(self, request_id: str) -> None:
        lookup = self._hit_residency_lookups.pop(request_id, None)
        if lookup is not None:
            lookup.future.cancel()

    def _take_hit_residency(
        self, request: Request, hit_tokens: int
    ) -> dict[int, set[int]] | None:
        """Resident local prefix-hit blocks per group, from a background
        lookup of this hit that has completed; None without one."""
        lookup = self._hit_residency_lookups.pop(request.request_id, None)
        if lookup is None:
            return None
        if (
            lookup.request is not request
            or lookup.hit_tokens != hit_tokens
            or not lookup.future.done()
        ):
            lookup.future.cancel()
            return None
        try:
            hits = lookup.future.result()
        except Exception as exc:
            logger.debug("UMBP hit residency lookup failed: %s", exc)
            return None
        assert self.codec is not None
        resident: dict[int, set[int]] = {}
        offset = 0
        for group_id, index in lookup.blocks:
            ranks = self.codec.keys_per_object(self.topology, group_id)
            if all(hits[offset : offset + ranks]):
                resident.setdefault(group_id, set()).add(index)
            offset += ranks
        return resident

    def _batched_hit_residency(
        self, staged: Sequence[tuple[_StagedStore, int]]
    ) -> dict[str, dict[int, set[int]]]:
        """Resident prefix-hit blocks of every staged store, by request, from
        one lookup: blocks of the first `hit_tokens` of each."""
        if self.runtime is None:
            return {}
        candidates = [
            (
                stage,
                self._hit_candidates(
                    stage.request, stage.block_ranges, hit_tokens, stage.block_groups
                ),
            )
            for stage, hit_tokens in staged
            if hit_tokens and stage.block_ranges
        ]
        objects = [
            object_keys
            for stage, by_group in candidates
            for object_keys in self._hit_objects(stage.request, by_group)
        ]
        if not objects:
            return {}
        try:
            hits = self._lookup_all_ranks(objects)
        except Exception as exc:
            logger.debug("UMBP store residency check failed: %s", exc)
            return {}
        resident: dict[str, dict[int, set[int]]] = {}
        offset = 0
        for stage, by_group in candidates:
            resident[stage.request_id], offset = self._resident_from_hits(
                by_group, hits, offset
            )
        return resident

    def _restored_store_blocks(
        self,
        request: Any,
        block_ranges: Mapping[int, Sequence[int]],
        hit_tokens: int,
        block_groups: tuple[list[int], ...],
    ) -> dict[int, set[int]]:
        """Query residency before constructing plans for prefix-hit blocks."""
        by_group = self._hit_candidates(request, block_ranges, hit_tokens, block_groups)
        objects = self._hit_objects(request, by_group)
        if not objects:
            return {}
        try:
            hits = self._lookup_all_ranks(objects)
        except Exception as exc:
            logger.debug("UMBP store residency check failed: %s", exc)
            return {}
        return self._resident_from_hits(by_group, hits, 0)[0]

    def _hit_candidates(
        self,
        request: Any,
        block_ranges: Mapping[int, Sequence[int]],
        hit_tokens: int,
        block_groups: tuple[list[int], ...],
    ) -> dict[int, list[int]]:
        """Staged block indices within the first `hit_tokens`, per group."""
        # block_ranges covers only positionally stored groups; block_groups
        # follows prefix_cacheable_group_ids.
        blocks_of = dict(
            zip(
                self.kv_cache_config.prefix_cacheable_group_ids,
                block_groups,
                strict=True,
            )
        )
        return {
            group_id: [
                index
                for index in indices
                if index < hit_tokens // self.group_block_sizes[group_id]
                if blocks_of[group_id][index] != NULL_BLOCK_ID
            ]
            for group_id, indices in block_ranges.items()
        }

    def _hit_objects(
        self, request: Any, by_group: Mapping[int, Sequence[int]]
    ) -> list[tuple[str, ...]]:
        assert self.runtime is not None and self.codec is not None
        return [
            _rank_keys(
                self.codec,
                self.topology,
                self._object_hash_at_token_end(
                    request.block_hashes, (index + 1) * self.group_block_sizes[group_id]
                ),
                group_id,
            )
            for group_id, indices in by_group.items()
            for index in indices
        ]

    def _resident_from_hits(
        self,
        by_group: Mapping[int, Sequence[int]],
        hits: Sequence[bool | None],
        offset: int,
    ) -> tuple[dict[int, set[int]], int]:
        """Blocks of `by_group` whose every rank key hit, reading `hits` from
        `offset`; also the offset after them."""
        assert self.codec is not None
        resident = {}
        for group_id, indices in by_group.items():
            ranks = self.codec.keys_per_object(self.topology, group_id)
            resident[group_id] = {
                index
                for position, index in enumerate(indices)
                if all(
                    hits[offset + position * ranks : offset + (position + 1) * ranks]
                )
            }
            offset += len(indices) * ranks
        return resident, offset

    def _store_mask(
        self,
        request: Any,
        group_id: int,
        indices: range,
    ) -> list[bool] | None:
        """Keep only blocks that core's cache semantics can later reuse."""
        if not indices:
            return []
        group = self.kv_cache_config.kv_cache_groups[group_id]
        num_prompt_tokens = getattr(request, "num_prompt_tokens", None)
        reachable_boundaries = (
            ()
            if num_prompt_tokens is None
            else replay_boundaries(
                num_prompt_tokens,
                num_hash_lookahead_tokens=self.num_hash_lookahead_tokens,
            )
        )
        mask = group.manager_cls.reachable_block_mask(
            start_block=indices.start,
            end_block=indices.stop,
            alignment_tokens=self.block_size,
            block_size=group.block_size,
            manager_config=group.manager_config,
            retention_interval=self._retention_interval,
            reachable_boundaries=reachable_boundaries,
            dcp_world_size=self._dcp_size,
        )
        if mask is not None and len(mask) != len(indices):
            raise RuntimeError(
                f"UMBP store mask for group {group_id} returned {len(mask)} "
                f"entries for {len(indices)} blocks"
            )
        return mask

    def request_finished(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        self._register_finished_lookahead_save(request, block_ids)
        self._pending_loads.pop(request.request_id, None)
        self._load_specs.pop(request.request_id, None)
        self._requests.pop(request.request_id, None)
        pending = self._pending_lookups.pop(request.request_id, None)
        if pending is not None:
            pending.future.cancel()
        self._drop_hit_residency(request.request_id)
        if self.lazy_offload:
            self._register_lazy_prefix_chains(request, block_ids)
            self._request_trackers.pop(request.request_id, None)
            self._lazy_scan_pending = True
        return False, None

    def _register_finished_lookahead_save(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> None:
        """Pin completed KV whose hash became available with the last sample."""
        tracker = self._request_trackers.get(request.request_id)
        # Only a request that computed KV has saved any; one still waiting for
        # its load has not.
        if (
            not self.store_enabled
            or not self.num_hash_lookahead_tokens
            or tracker is None
            or not tracker.saved_tokens
        ):
            return
        completed_tokens = request.num_computed_tokens - (
            request.num_in_flight_tokens - request.num_stale_output_tokens
        )
        save_limit = (
            request.num_tokens if self.save_decode_cache else request.num_prompt_tokens
        )
        reserved_keys = {
            key for event in self._store_events.values() for key in event.iter_keys()
        }
        plans = self._store_plans(
            request,
            tracker,
            min(completed_tokens, save_limit),
            block_ids_override=tuple(
                block_ids[group_id]
                for group_id in self.kv_cache_config.prefix_cacheable_group_ids
            ),
            skip_keys=reserved_keys,
        )
        if not plans:
            return
        kv_cache_manager = self._kv_cache_manager
        assert kv_cache_manager is not None
        # Full blocks end before the partial tail, so their pins never overlap.
        kv_cache_manager.touch_block_ids(dict.fromkeys(plans.block_ids))
        self._pending_finished_stores.setdefault(request.request_id, []).extend(plans)

    def _register_lazy_prefix_chains(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> None:
        """Remember full-attention chains so an at-risk tail stores its prefix."""
        if self.codec is None:
            return
        prompt_tokens = request.num_prompt_tokens
        hashes = list(request.block_hashes)
        # A lookahead hash needs tokens past its block, so the tail may have none.
        save_to = min(
            prompt_tokens,
            request.num_computed_tokens,
            len(hashes) * self.hash_block_size,
        )
        if save_to <= 0 or not hashes:
            return

        for group_id in self.kv_cache_config.prefix_cacheable_group_ids:
            group = self.kv_cache_config.kv_cache_groups[group_id]
            if not issubclass(
                group.manager_cls, FullAttentionManager
            ) or group_id >= len(block_ids):
                continue
            group_block_size = self.group_block_sizes[group_id]
            num_blocks = min(save_to // group_block_size, len(block_ids[group_id]))
            chain: list[tuple[int, str, int, bytes]] = []
            for index, block_id in enumerate(block_ids[group_id][:num_blocks]):
                if block_id == NULL_BLOCK_ID:
                    continue
                token_end = (index + 1) * group_block_size
                block_hash = self._object_hash_at_token_end(hashes, token_end)
                chain.append(
                    (
                        block_id,
                        self.codec.key(block_hash, group_id),
                        group_id,
                        block_hash,
                    )
                )
            frozen_chain = tuple(chain)
            for index, (block_id, _, _, _) in enumerate(frozen_chain):
                self._lazy_prefix_chains_by_block[block_id] = (frozen_chain, index)

    def register_finished_partial_tail(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
        partial_tail_offloads: list[tuple[int, int, int]],
    ) -> bool:
        """Pin finished boundary pages without delaying core request cleanup."""
        kv_cache_manager = self._kv_cache_manager
        if (
            not self.store_enabled
            or self.codec is None
            or not partial_tail_offloads
            or kv_cache_manager is None
        ):
            return False
        if request.request_id in self._pending_finished_stores:
            return False
        prefix_groups = set(self.kv_cache_config.prefix_cacheable_group_ids)
        tracker = self._request_trackers.get(request.request_id)
        if tracker is None:
            return False
        boundaries = {entry[2] for entry in partial_tail_offloads}
        if len(boundaries) != 1:
            logger.warning("UMBP partial tail entries span several boundaries")
            return False
        boundary = boundaries.pop()
        if (
            boundary <= 0
            or boundary % self.hash_block_size != 0
            or boundary != request.num_computed_tokens
            or bool(getattr(request, "num_in_flight_tokens", 0))
        ):
            return False
        hash_index = boundary // self.hash_block_size - 1
        if hash_index >= len(request.block_hashes):
            return False
        sources = {
            group_id: block_id for group_id, block_id, _ in partial_tail_offloads
        }
        if not sources.keys() <= prefix_groups:
            return False
        # Core hands off Mamba state pages. Include the matching FA tail page
        # so every group can resolve the same fine-grained prefix boundary.
        for group_id in prefix_groups:
            if (
                issubclass(
                    self.kv_cache_config.kv_cache_groups[group_id].manager_cls,
                    FullAttentionManager,
                )
                and boundary % self.group_block_sizes[group_id]
            ):
                index = boundary // self.group_block_sizes[group_id]
                if index >= len(block_ids[group_id]):
                    return False
                sources.setdefault(group_id, block_ids[group_id][index])
        plans: list[BlockTransferPlan] = []
        num_gpu_blocks = kv_cache_manager.kv_cache_config.num_blocks
        for group_id, block_id in sources.items():
            if block_id == NULL_BLOCK_ID or not 0 <= block_id < num_gpu_blocks:
                return False
            group_block_size = self.group_block_sizes[group_id]
            plans.append(
                BlockTransferPlan(
                    request_id=request.request_id,
                    block_id=block_id,
                    group_id=group_id,
                    key=self.codec.key(request.block_hashes[hash_index], group_id),
                    block_hash=request.block_hashes[hash_index],
                    block_size=group_block_size,
                )
            )
        # A Mamba page is a state snapshot, not a token-addressable byte array.
        # Store full pages for both state and attention, matching restore.
        kv_cache_manager.touch_block_ids(dict.fromkeys(sources.values()))
        self._pending_finished_stores[request.request_id] = plans
        return False

    def update_connector_output(self, output: KVConnectorOutput) -> None:
        metadata = output.kv_connector_worker_meta
        if not isinstance(metadata, UMBPConnectorWorkerMetadata):
            return
        kv_cache_manager = self._kv_cache_manager
        for event_id, result in metadata.store_events.items():
            event = self._store_events.get(event_id)
            if event is None:
                continue
            event.result.merge(result)
            if event.result.completed_workers < self._num_workers:
                continue
            del self._store_events[event_id]
            if event.lazy_block_ids:
                self._record_lazy_store(event)
            if kv_cache_manager is not None:
                lazy_block_ids = set(event.lazy_block_ids)
                window = set(event.lazy_window_block_ids)
                block_ids = [
                    block_id
                    for block_id in dict.fromkeys(event.block_ids())
                    if block_id not in lazy_block_ids
                ]
                kv_cache_manager.free_block_ids(reversed(block_ids))
                # Prefix blocks may come from the MRU end, so they are freed
                # like a request's, tail first, not to the eviction end.
                kv_cache_manager.free_block_ids(
                    block_id
                    for block_id in event.lazy_block_ids
                    if block_id not in window
                )
                if event.lazy_window_block_ids:
                    # These were picked because they were next to be evicted.
                    kv_cache_manager.free_block_ids(event.lazy_window_block_ids)
                    kv_cache_manager.deprioritize_block_ids(event.lazy_window_block_ids)
            if self.enable_kv_cache_events:
                self._queue_event_objects(event)
        self._reconcile_kv_events()

    def _queue_event_objects(self, event: _StoreEvent) -> None:
        seen: set[tuple[int, bytes]] = set()
        for plan in event.iter_plans():
            if plan.group_id is None or plan.block_hash is None:
                continue
            identity = (plan.group_id, plan.block_hash)
            if identity in seen or identity in event.result.failed_objects:
                continue
            seen.add(identity)
            previous = self._event_objects.get(identity)
            if previous is None and len(self._event_objects) >= self._event_max_objects:
                self._event_publications_suppressed += 1
                logger.warning_once(
                    "UMBP KV event tracking limit reached; suppressing new "
                    "BlockStored events until tracked objects are evicted"
                )
                continue
            self._event_serial += 1
            self._event_objects[identity] = _EventObject(
                self._event_serial, plan, previous.published if previous else False
            )
            self._pending_event_objects[identity] = self._event_serial

    def invalidate_kv_events(self, events: Sequence[KVCacheEvent]) -> None:
        removed = {
            (event.group_idx, block_hash)
            for event in events
            if isinstance(event, BlockRemoved)
            for block_hash in event.block_hashes
        }
        if not removed:
            return
        for identity in list(self._event_objects):
            group_id, block_hash = identity
            if (
                group_id,
                maybe_convert_block_hash(cast(BlockHash, block_hash)),
            ) in removed:
                del self._event_objects[identity]
                self._pending_event_objects.pop(identity, None)

    def _reconcile_kv_events(self) -> None:
        if (
            not self.enable_kv_cache_events
            or self.runtime is None
            or self.codec is None
        ):
            return
        pending = self._event_lookup
        if pending is not None:
            if not pending.future.done():
                return
            self._event_lookup = None
            widths = [
                self.codec.keys_per_object(self.topology, group_id)
                for (group_id, _), _ in pending.objects
            ]
            try:
                hits = list(pending.future.result())
                if len(hits) != sum(widths):
                    raise ValueError("invalid UMBP event residency result length")
            except Exception as exc:
                logger.debug("UMBP event residency check failed: %s", exc)
                hits = None
            offset = 0
            for (identity, serial), width in zip(pending.objects, widths, strict=True):
                start = offset
                offset += width
                record = self._event_objects.get(identity)
                if record is None or record.serial != serial:
                    continue
                # Rotate completed checks so a bounded batch visits every object.
                del self._event_objects[identity]
                self._pending_event_objects.pop(identity, None)
                if hits is None:
                    if record.published:
                        self._event_objects[identity] = record
                    continue
                rank_hits = hits[start : start + width]
                if any(hit is None for hit in rank_hits):
                    # Unreachable is not a removal; check again later.
                    self._event_objects[identity] = record
                    if not record.published:
                        self._pending_event_objects[identity] = serial
                    continue
                resident = all(rank_hits)
                if not resident:
                    if record.published:
                        group_id, block_hash = identity
                        self._kv_events.append(
                            BlockRemoved(
                                block_hashes=[
                                    maybe_convert_block_hash(
                                        cast(BlockHash, block_hash)
                                    )
                                ],
                                medium="CPU",
                                group_idx=group_id,
                                locality="LOCAL",
                            )
                        )
                    continue
                if not record.published:
                    plan = record.plan
                    assert plan is not None and plan.block_hash is not None
                    self._kv_events.append(
                        BlockStored(
                            block_hashes=[
                                maybe_convert_block_hash(
                                    cast(BlockHash, plan.block_hash)
                                )
                            ],
                            parent_block_hash=(
                                maybe_convert_block_hash(
                                    cast(BlockHash, plan.parent_block_hash)
                                )
                                if plan.parent_block_hash is not None
                                else None
                            ),
                            token_ids=list(plan.token_ids[: plan.block_size]),
                            lookahead_token_ids=(
                                [list(lookahead)]
                                if (lookahead := plan.token_ids[plan.block_size :])
                                else None
                            ),
                            block_size=plan.block_size,
                            lora_id=None,
                            medium=plan.medium,
                            lora_name=None,
                            group_idx=plan.group_id,
                            locality="LOCAL",
                        )
                    )
                record.published = True
                record.plan = None
                self._event_objects[identity] = record
        if not self._event_objects:
            return
        now = time.monotonic()
        candidates = []
        if now >= self._next_event_reconcile:
            candidates = list(
                islice(
                    (
                        (identity, record.serial)
                        for identity, record in self._event_objects.items()
                        if record.published
                    ),
                    max(1, self._event_check_batch_size // 2),
                )
            )
            self._next_event_reconcile = now + 1.0
        selected = {identity for identity, _ in candidates}
        candidates.extend(
            islice(
                (
                    (identity, serial)
                    for identity, serial in self._pending_event_objects.items()
                    if identity not in selected
                ),
                self._event_check_batch_size - len(candidates),
            )
        )
        if not candidates:
            return
        objects = [
            _rank_keys(self.codec, self.topology, block_hash, group_id)
            for (group_id, block_hash), _ in candidates
        ]
        self._event_lookup = _EventLookup(
            tuple(candidates),
            self._lookup_executor.submit(self._lookup_all_ranks, objects),
        )

    def take_events(self) -> list[KVCacheEvent]:
        self._reconcile_kv_events()
        events = self._kv_events
        self._kv_events = []
        return events

    def has_pending_push_work(self) -> bool:
        return (
            # A failing pool must not keep an idle engine stepping.
            (
                self._lazy_scan_pending
                and not self._lazy_lookup_failures
                and time.monotonic() >= self._lazy_store_retry_at
            )
            or bool(self._pending_finished_stores)
            or bool(self._store_events)
            or self._event_lookup is not None
            or bool(self._pending_event_objects)
        )

    def reset_store(self) -> bool:
        if self._store_events or self._pending_finished_stores:
            return False
        for pending in self._pending_lookups.values():
            pending.future.cancel()
        self._pending_lookups.clear()
        for residency in self._hit_residency_lookups.values():
            residency.future.cancel()
        self._hit_residency_lookups.clear()
        self._load_specs.clear()
        self._pending_loads.clear()
        self._lazy_scan_pending = False
        self._lazy_lookup_failures = 0
        self._lazy_retry_at = 0.0
        self._lazy_store_failures = 0
        self._lazy_store_retry_at = 0.0
        self._lazy_recheck_at = 0.0
        self._lazy_confirmed.clear()
        self._lazy_settled.clear()
        self._lazy_prefix_chains_by_block.clear()
        cleared = True if self.runtime is None else self.runtime.clear()
        if cleared:
            self._event_objects.clear()
            self._pending_event_objects.clear()
            if self._event_lookup is not None:
                self._event_lookup.future.cancel()
                self._event_lookup = None
        return cleared

    def close(self) -> None:
        self._lookup_executor.shutdown(wait=True, cancel_futures=True)
        self._pending_lookups.clear()
        self._hit_residency_lookups.clear()
        if self.runtime is not None:
            self.runtime.close()
