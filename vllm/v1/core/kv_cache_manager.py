# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
from array import array
from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass
from math import lcm
from typing import TYPE_CHECKING, Literal, NamedTuple, overload

from vllm.distributed.kv_events import BlockStored, KVCacheEvent
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    get_kv_cache_coordinator,
    replay_boundaries,
)
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    KVCacheBlockCopy,
    trim_null_head,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CrossAttentionManager,
    FullAttentionManager,
    MambaManager,
    get_kv_cache_kind,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    get_reusable_prefix_length,
)
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.request import Request, RequestStatus

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1

logger = init_logger(__name__)


class BlockAllocation(NamedTuple):
    request: Request
    num_tokens: int
    new_computed_blocks: tuple[Sequence[KVCacheBlock], ...]
    total_computed_tokens: int
    num_local_computed_tokens: int
    num_tokens_main_model: int
    num_local_computed_tokens_by_group: Sequence[int] | None


_FinishReservation = Callable[[bool], None]
_ReserveBlocks = Callable[
    [BlockAllocation, bool, int, "KVConnectorBase_V1 | None"], _FinishReservation | None
]


@dataclass
class KVCacheBlocks:
    """The allocation result of KVCacheManager, work as the interface between
    Scheduler and KVCacheManager, to hide KVCacheManager's internal data
    structure from the Scheduler.
    """

    blocks: tuple[Sequence[KVCacheBlock], ...]
    """
    `blocks[i][j]` refers to the i-th kv_cache_group
    and the j-th block of tokens.We don't use block of
    tokens as the outer dimension because it assumes all
    kv_cache_groups have the same number of blocks, which is true for now but
    will be broken if we want to give different block_size to different
    kv_cache_groups in the future.

    Each single type KVCacheBlocks could be represented as:
    - list[KVCacheBlock] for more than one KVCacheBlock
    - an empty tuple for requests without KVCacheBlock
      (a precomputed KVCacheBlocks is in KVCacheManager to avoid GC overhead)
    """

    def __add__(self, other: "KVCacheBlocks") -> "KVCacheBlocks":
        """Adds two KVCacheBlocks instances."""
        return KVCacheBlocks(
            tuple(
                list(itertools.chain(blk1, blk2))
                for blk1, blk2 in zip(self.blocks, other.blocks)
            )
        )

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[False] = False,
    ) -> tuple[list[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[False] = False,
    ) -> tuple[list[int], ...] | None: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[False] = False,
        *,
        group_ids: Sequence[int] | None = None,
        packed: Literal[True],
    ) -> "tuple[array[int], ...]": ...

    def get_block_ids(
        self,
        allow_none: bool = False,
        *,
        group_ids: Sequence[int] | None = None,
        packed: bool = False,
    ) -> "tuple[list[int], ...] | tuple[array[int], ...] | None":
        """Converts the KVCacheBlocks instance to block_ids.

        Args:
            allow_none: Return None when every selected group is empty.
            group_ids: KV cache groups to include. Includes all groups by default.
            packed: Return int32 arrays instead of lists.

        Returns:
            A tuple of lists (or arrays) where:
                - the outer tuple corresponds to KV cache groups
                - each inner list contains the block_ids of the blocks in that
                  group

        """
        groups = (
            self.blocks
            if group_ids is None
            else tuple(self.blocks[group_id] for group_id in group_ids)
        )
        if allow_none and all(len(group) == 0 for group in groups):
            return None
        block_ids = tuple([blk.block_id for blk in group] for group in groups)
        return tuple(array("i", ids) for ids in block_ids) if packed else block_ids

    def get_unhashed_block_ids(self) -> list[int]:
        """Get block_ids of unhashed blocks from KVCacheBlocks instance."""
        assert len(self.blocks) == 1, "Only one group is supported"
        return [block.block_id for block in self.blocks[0] if block.block_hash is None]

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        """Get block_ids of unhashed blocks from KVCacheBlocks instance."""
        # Skip padding blocks.
        return [
            [
                block.block_id
                for block in trim_null_head(group)
                if block.block_hash is None and not block.is_null
            ]
            for group in self.blocks
        ]

    def get_num_hashed_blocks_per_group(self) -> tuple[int, ...]:
        """Return the number of non-null hashed blocks in each KV cache group."""
        return tuple(
            sum(
                1
                for block in group
                if block.block_hash is not None and not block.is_null
            )
            for group in self.blocks
        )

    def new_empty(self) -> "KVCacheBlocks":
        """Creates a new KVCacheBlocks instance with no blocks."""
        return KVCacheBlocks(tuple(() for _ in range(len(self.blocks))))


class BlockHashInfo(NamedTuple):
    """Prefix-cache hash metadata for a physical KV cache block.

    Used by KV connectors to inspect block hashes without accessing
    `BlockPool` internals.
    """

    block_id: int
    block_hash: BlockHashWithGroupId | None
    secondary_hashes: tuple[BlockHashWithGroupId, ...] = ()
    num_tokens: int | None = None


class KVCacheManager:
    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        scheduler_block_size: int,
        hash_block_size: int,
        max_in_flight_tokens: int | None = None,
        enable_caching: bool = True,
        num_hash_lookahead_tokens: int = 0,
        collect_stats: bool = False,
        enable_kv_cache_events: bool = False,
        dcp_world_size: int = 1,
        metrics_collector: KVCacheMetricsCollector | None = None,
        watermark: float = 0.0,
        enable_mamba_shared_prefix_checkpoint: bool = False,
    ) -> None:
        self.max_model_len = max_model_len
        # When unset, fall back to `max_model_len` so the recycling-aware cap
        # collapses to the prior (uncapped) admission behavior. The scheduler
        # always supplies the real value at runtime.
        if max_in_flight_tokens is None:
            max_in_flight_tokens = max_model_len

        self.enable_caching = enable_caching
        self.enable_kv_cache_events = enable_kv_cache_events
        self.collect_stats = collect_stats
        self.metrics_collector = metrics_collector
        # FIXME: make prefix cache stats conditional on collect_stats. We still need
        # this comment because when the log stats is enabled there are still
        # potential configs we could expose in the future.
        self.prefix_cache_stats = PrefixCacheStats() if collect_stats else None

        self.coordinator = get_kv_cache_coordinator(
            kv_cache_config=kv_cache_config,
            max_model_len=self.max_model_len,
            max_in_flight_tokens=max_in_flight_tokens,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
            enable_caching=self.enable_caching,
            enable_kv_cache_events=enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=self.metrics_collector,
        )
        # One predicate, read by both sides of the feature, so the scheduler
        # cannot end a chunk at a junction the manager would refuse -- a refused
        # junction costs a forward pass and displaces the block-boundary stop.
        self.mamba_shared_prefix_checkpoint = (
            enable_mamba_shared_prefix_checkpoint
            and self.coordinator.enable_partial_hash_hits
        )
        if self.mamba_shared_prefix_checkpoint:
            for manager in self.coordinator.single_type_managers:
                if isinstance(manager, MambaManager):
                    manager.shared_prefix_checkpoint = True
        self.num_kv_cache_groups = len(kv_cache_config.kv_cache_groups)
        self.block_pool = self.coordinator.block_pool
        # Called when an allocation is short; returns True only if it can now proceed.
        self.reclaim_blocks: Callable[[str, int, int], bool] | None = None
        self.reserve_block_capacity: _ReserveBlocks | None = None
        self.get_load_connector: (
            Callable[[Request], KVConnectorBase_V1 | None] | None
        ) = None
        self.retained_hit_group_ids = tuple(
            manager.kv_cache_group_id
            for manager in self.coordinator.single_type_managers
            if manager.retains_longer_hit
        )
        self.kv_cache_config = kv_cache_config
        # Full-attention groups hashed per block: their cached prefix of a
        # request grows one hash block at a time.
        self.prefix_probe_group_ids = [
            manager.kv_cache_group_id
            for manager in self.coordinator.single_type_managers
            if isinstance(manager, FullAttentionManager)
            and manager.block_size == hash_block_size
        ]
        # Alignment of the prefix-cached Mamba states, or None without one.
        self.state_checkpoint_alignment = next(
            (
                manager.cache_hit_alignment_tokens
                for manager in self.coordinator.single_type_managers
                if isinstance(manager, MambaManager) and manager.prefix_caching
            ),
            None,
        )

        # Watermark: minimum number of KV cache blocks to keep free when
        # admitting waiting/preempted requests, to avoid frequent preemptions.
        assert watermark >= 0.0, "watermark must be non-negative"
        self.watermark_blocks = int(watermark * kv_cache_config.num_blocks)
        self.kv_cache_event_metadata = tuple(
            (
                get_kv_cache_kind(
                    group.manager_config, group.kv_cache_specs.values()
                ).value,
                getattr(group.manager_config.params, "sliding_window", None),
            )
            for group in kv_cache_config.kv_cache_groups
        )

        # Pre-constructed KVCacheBlocks with no blocks, callers should use this
        # via create_kv_cache_blocks instead of creating new ones to avoid GC
        # overhead.
        #
        # We use nested tuples to ensure the empty KVCacheBlocks is immutable.
        self.empty_kv_cache_blocks = KVCacheBlocks(
            tuple(() for _ in range(self.num_kv_cache_groups))
        )

    @property
    def usage(self) -> float:
        """Get the KV cache usage.

        Returns:
            The KV cache usage (between 0.0 and 1.0).

        """
        return self.block_pool.get_usage()

    def get_num_free_blocks(self) -> int:
        """Return the number of free blocks in the pool."""
        return self.block_pool.get_num_free_blocks()

    @property
    def hash_block_size(self) -> int:
        """Token granularity at which block hashes are computed."""
        return self.block_pool.hash_block_size

    @property
    def enable_partial_hash_hits(self) -> bool:
        """Whether fine-grained sub-block partial hash hits are enabled."""
        return self.coordinator.enable_partial_hash_hits

    @property
    def group_block_sizes(self) -> tuple[int, ...]:
        """Effective block size of each KV cache group."""
        return self.coordinator.group_block_sizes

    def get_request_remaining_blocks(
        self, request: Request, num_extra_tokens: int = 0
    ) -> int:
        """Return blocks `request` still needs to hold its full sequence plus
        `num_extra_tokens`, within max_model_len."""
        full_num_tokens = min(request.num_tokens, self.max_model_len)
        return self.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=min(full_num_tokens + num_extra_tokens, self.max_model_len),
            new_computed_blocks=self.empty_kv_cache_blocks.blocks,
            num_encoder_tokens=0,
            total_computed_tokens=request.num_computed_tokens,
            num_local_computed_tokens=request.num_computed_tokens,
            num_tokens_main_model=full_num_tokens,
            apply_admission_cap=True,
            prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
            num_prompt_tokens=request.num_prompt_tokens,
        )

    def num_recyclable_hit_blocks(self, new_computed_blocks: KVCacheBlocks) -> int:
        """Hit blocks other requests will recycle; adopting the hit raises
        their remaining blocks by as many."""
        return self.coordinator.num_recyclable_hit_blocks(new_computed_blocks.blocks)

    def get_cached_block_id(self, block_hash: BlockHash, group_id: int) -> int | None:
        """Return a cached block ID for `(block_hash, group_id)`, or None."""
        blocks = self.block_pool.get_cached_block(block_hash, [group_id])
        return blocks[0].block_id if blocks else None

    def is_block_unmaterialized(self, block_id: int) -> bool:
        """Return whether `block_id` was cached in the current step and does not
        yet hold materialized contents before forward()."""
        return self.block_pool.is_block_unmaterialized(self.block_pool.blocks[block_id])

    def has_cached_block(self, block_hash: BlockHash, group_id: int) -> bool:
        """Return whether `block_hash` is currently prefix-cached in `group_id`."""
        return self.get_cached_block_id(block_hash, group_id) is not None

    def get_block_hash_info(self, block_id: int) -> BlockHashInfo:
        """Return prefix-cache hash metadata for `block_id`."""
        pool = self.block_pool
        block = pool.blocks[block_id]
        aliases = pool.cached_block_hashes_by_block.get(block_id)
        return BlockHashInfo(
            block_id=block_id,
            block_hash=block.block_hash,
            secondary_hashes=tuple(aliases) if aliases else (),
            num_tokens=block.block_hash_num_tokens,
        )

    def iter_free_block_hashes(self, max_blocks: int) -> Iterator[BlockHashInfo]:
        """Yield hash metadata for up to `max_blocks` free blocks in eviction order."""
        if max_blocks <= 0:
            return
        pool = self.block_pool
        aliases = pool.cached_block_hashes_by_block
        for block in itertools.islice(
            pool.free_block_queue.iter_blocks_after(None), max_blocks
        ):
            bid = block.block_id
            secondary = aliases.get(bid) if aliases else None
            yield BlockHashInfo(
                block_id=bid,
                block_hash=block.block_hash,
                secondary_hashes=tuple(secondary) if secondary else (),
                num_tokens=block.block_hash_num_tokens,
            )

    def make_prefix_cache_stats(self) -> PrefixCacheStats | None:
        """Get (and reset) the prefix cache stats.

        Returns:
            The current prefix caching stats, or None if logging is disabled.

        """
        if not self.collect_stats:
            return None
        stats = self.prefix_cache_stats
        self.prefix_cache_stats = PrefixCacheStats()
        return stats

    def prefix_cache_lookup_enabled(self, request: Request) -> bool:
        """Whether a local prefix cache lookup may be run for this request."""
        return self.enable_caching and request.prefix_cache_hit_limit != 0

    def get_num_cached_tokens(self, request: Request) -> int:
        """How many of a request's tokens are already in the prefix cache.

        Unlike `get_computed_blocks`, this only probes the cache: it takes no
        references, allocates no blocks and emits no events, so it is safe to
        call for a request that may not be scheduled.

        Args:
            request: The request to probe.

        Returns:
            The number of cached tokens, or 0 if lookup is disabled.

        """
        if not self.prefix_cache_lookup_enabled(request):
            return 0
        # Mirrors `get_computed_blocks`: the last token is always recomputed.
        _, num_computed_tokens, _ = self.coordinator.find_longest_cache_hit(
            request.block_hashes, request.num_tokens - 1
        )
        return num_computed_tokens

    def get_num_cached_tokens_per_group(self, request: Request) -> tuple[int, ...]:
        """Return the prefix-cached token count for each KV cache group without
        taking block references."""
        if not self.prefix_cache_lookup_enabled(request):
            return (0,) * self.num_kv_cache_groups
        coordinator = self.coordinator
        if isinstance(coordinator, HybridKVCacheCoordinator):
            _, per_group_hits = coordinator.find_longest_cache_hit_per_group(
                request.block_hashes, request.num_tokens - 1
            )
            return per_group_hits
        _, num_computed_tokens, _ = coordinator.find_longest_cache_hit(
            request.block_hashes, request.num_tokens - 1
        )
        return (num_computed_tokens,) * self.num_kv_cache_groups

    def extend_cached_prefix(self, request: Request, num_tokens: int) -> int:
        """Extends `num_tokens`, a cached prefix length of the request, by the
        full-attention blocks cached after it (if any such groups)."""
        if not self.prefix_probe_group_ids or not self.prefix_cache_lookup_enabled(
            request
        ):
            return num_tokens
        block_size = self.block_pool.hash_block_size
        block_hashes = request.block_hashes
        # The last token is always recomputed.
        max_blocks = min(len(block_hashes), (request.num_tokens - 1) // block_size)
        num_blocks = num_tokens // block_size
        while num_blocks < max_blocks and self.block_pool.get_cached_block(
            block_hashes[num_blocks], self.prefix_probe_group_ids
        ):
            num_blocks += 1
        return num_blocks * block_size

    def record_prefix_cache_stats(self, request: Request, num_hits: int) -> None:
        # Don't count a request that skipped the cache lookup.
        if not self.collect_stats or not self.prefix_cache_lookup_enabled(request):
            return
        assert self.prefix_cache_stats is not None
        self.prefix_cache_stats.record(
            num_tokens=request.num_tokens,
            num_hits=num_hits,
            preempted=request.num_preemptions > 0,
        )

    def get_computed_blocks(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int]:
        """Get the computed (cached) blocks for the request.
        Note that the computed blocks must be full.

        Args:
            request: The request to get the computed blocks.
            max_cache_hit_length: Upper bound on the hit length. Defaults to
                `request.get_max_cache_hit_length()`; explicit bounds can only
                reduce the request's cache hit limit.

        Returns:
            A tuple containing:
                - A list of blocks that are computed for the request.
                - The number of computed tokens.
                - `shared_prefix_boundary`: the block-aligned token position of
                  a shared prefix that a sparse-retention group (Mamba / sliding
                  window) has not cached yet (Marconi-style APC), or 0 if none.
                  Pinned so sparse prefix-cache retention does not drop
                  the junction and defeat cross-request reuse.

        """
        # We skip finding the prefix cache hit when prefix caching is
        # disabled or the request is marked as skipping kv cache read
        # (which happens when the request requires prompt logprobs
        # or calls a pooling model with all pooling).
        if not self.prefix_cache_lookup_enabled(request):
            return self.empty_kv_cache_blocks, 0, 0

        # NOTE: When all tokens hit the cache, we must recompute the last token
        # to obtain logits. Thus, set max_cache_hit_length to prompt_length - 1.
        # This can trigger recomputation of an entire block, rather than just
        # the single last token, because allocate_slots() requires
        # num_computed_tokens to be block-size aligned. Removing this limitation
        # could slightly improve performance in the future.
        max_cache_hit_length = request.get_max_cache_hit_length(max_cache_hit_length)
        computed_blocks, num_new_computed_tokens, num_uncached = (
            self.coordinator.find_longest_cache_hit(
                request.block_hashes, max_cache_hit_length, request.num_tokens
            )
        )

        # When kv_cache_report_mode is "full", emit BlockStored events
        # for the reused prefix cache blocks so that external consumers
        # (e.g. gateway) can learn about them.
        if (
            num_new_computed_tokens > 0
            and self.enable_kv_cache_events
            and getattr(request, "kv_cache_report_mode", "incremental") == "full"
        ):
            self.coordinator.emit_cached_block_events(request, computed_blocks)

        # The junction to pin is where the lagging sparse-retention group stops
        # (``num_new_computed_tokens``) plus the uncached shared prefix -- i.e.
        # the longest single-group hit. Sub-block gaps are left to the mask,
        # which floors to the alignment boundary (a no-op there).
        shared_prefix_boundary = (
            num_new_computed_tokens + num_uncached if num_uncached else 0
        )

        blocks = self.create_kv_cache_blocks(computed_blocks)
        return blocks, num_new_computed_tokens, shared_prefix_boundary

    def get_computed_blocks_for_connector(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, int, bool]:
        """Local prefix-cache lookup for a request scheduled with a KV connector.

        Hybrid (Mamba + full-attention) models can have per-group prefix hits
        diverge under block pressure: the full-attention tail may be evicted
        while a deeper Mamba state survives, or vice versa. Report the
        full-attention hit as the local prefix only when all attention groups
        agree. The connector transfers the remaining suffix, and Mamba state
        is transferred unconditionally by
        nixl's `_apply_prefix_caching` - and flag when that hit ran deeper
        than a lagging group. Such a hit only has a valid Mamba state at its
        boundary if the connector supplies it, so the caller must fall back to
        `get_computed_blocks` to reconcile when no external tokens are found.

        Non-hybrid models and divergent attention hits use the reconciled lookup.

        Returns:
            The `get_computed_blocks` triple (blocks, number of local computed
            tokens, shared-prefix boundary) plus `hit_diverged`.

        """
        coordinator = self.coordinator
        if not (
            self.kv_cache_config.has_mamba_layers
            and isinstance(coordinator, HybridKVCacheCoordinator)
            and coordinator.full_attention_group_id is not None
        ):
            return *self.get_computed_blocks(request, max_cache_hit_length), False

        if not self.prefix_cache_lookup_enabled(request):
            return self.empty_kv_cache_blocks, 0, 0, False

        max_cache_hit_length = request.get_max_cache_hit_length(max_cache_hit_length)
        fa_group_id = coordinator.full_attention_group_id
        computed, per_group_hits = coordinator.find_longest_cache_hit_per_group(
            request.block_hashes, max_cache_hit_length, request.num_tokens
        )
        if any(hit > per_group_hits[fa_group_id] for hit in per_group_hits) or any(
            hit < per_group_hits[fa_group_id]
            for hit, group in zip(
                per_group_hits, self.kv_cache_config.kv_cache_groups, strict=True
            )
            if group.prefix_cacheable
            and not issubclass(group.manager_cls, MambaManager)
        ):
            # Attention KV must cover the local boundary; only a shorter Mamba
            # state can be supplied by the connector.
            return *self.get_computed_blocks(request, max_cache_hit_length), False

        num_local = per_group_hits[fa_group_id]
        blocks = self.create_kv_cache_blocks(computed)
        # Per-group lookups do not detect an uncached shared prefix (boundary 0).
        return blocks, num_local, 0, min(per_group_hits) < num_local

    @property
    def supports_per_group_prefix_allocation(self) -> bool:
        """Whether this KV layout supports asymmetric per-group local/external
        prefix allocation."""
        return self.num_kv_cache_groups > 1

    def get_computed_blocks_per_group(
        self, request: Request, max_cache_hit_length: int | None = None
    ) -> tuple[KVCacheBlocks, int, tuple[int, ...], int]:
        """Single-pass local prefix lookup retaining independent hits per
        downward-closed group until external KV coverage is combined.

        Does not emit `kv_cache_report_mode == "full"` events; those are
        emitted once blocks are adopted in `allocate_slots`.
        """
        if not self.prefix_cache_lookup_enabled(request):
            return (
                self.empty_kv_cache_blocks,
                0,
                (0,) * self.num_kv_cache_groups,
                0,
            )
        coordinator = self.coordinator
        max_cache_hit_length = request.get_max_cache_hit_length(max_cache_hit_length)
        if not isinstance(coordinator, HybridKVCacheCoordinator):
            computed_blocks, num_local, num_uncached = (
                coordinator.find_longest_cache_hit(
                    request.block_hashes, max_cache_hit_length, request.num_tokens
                )
            )
            shared_boundary = num_local + num_uncached if num_uncached else 0
            return (
                self.create_kv_cache_blocks(computed_blocks),
                num_local,
                (num_local,) * self.num_kv_cache_groups,
                shared_boundary,
            )
        computed_blocks, per_group_hits, reconciled, num_uncached = (
            coordinator.find_longest_cache_hit_per_group_and_common(
                request.block_hashes, max_cache_hit_length, request.num_tokens
            )
        )
        shared_prefix_boundary = reconciled + num_uncached if num_uncached else 0
        return (
            self.create_kv_cache_blocks(computed_blocks),
            reconciled,
            per_group_hits,
            shared_prefix_boundary,
        )

    def align_local_computed_tokens_per_group(
        self,
        local_tokens_by_group: Sequence[int],
        block_aligned_local: int,
    ) -> tuple[int, ...]:
        """Round per-group local hits down to group block boundaries so an
        external load extending past a partial tail never races CoW."""
        return tuple(
            (local_g - local_g % mgr.block_size)
            if group.prefix_cacheable and mgr.is_downward_closed
            else (block_aligned_local if group.prefix_cacheable else 0)
            for local_g, mgr, group in zip(
                local_tokens_by_group,
                self.coordinator.single_type_managers,
                self.kv_cache_config.kv_cache_groups,
                strict=True,
            )
        )

    def align_external_prefix_target(
        self, target_tokens: int, local_tokens_by_group: Sequence[int]
    ) -> int:
        """Keep writable external tails, but never split a whole-block local hit."""
        if target_tokens % self.coordinator.scheduler_block_size == 0:
            return target_tokens

        # Shortening the target can bring another local hit into scope.
        # Visit longer hits first and preserve their alignment as we go.
        whole_block_hits = (
            (local, mgr.block_size)
            for local, mgr in zip(
                local_tokens_by_group,
                self.coordinator.single_type_managers,
                strict=True,
            )
            if mgr.is_downward_closed and not mgr.supports_fine_grained_hash_lookup
        )
        alignment = 1
        for local, size in sorted(whole_block_hits, reverse=True):
            if local <= target_tokens:
                break
            alignment = lcm(alignment, size)
            target_tokens -= target_tokens % alignment
        return target_tokens

    def truncate_computed_blocks_for_target(
        self,
        blocks: KVCacheBlocks,
        target_tokens: int | None,
        local_tokens_by_group: Sequence[int],
        block_hashes: Sequence[BlockHash] | None = None,
    ) -> tuple[KVCacheBlocks, tuple[int, ...]]:
        """Truncate per-group local hit blocks to `target_tokens` (or to each
        group's own `local_tokens_by_group[g]` when `target_tokens is None`)
        without mutating `blocks` or touching refcounts."""
        truncated: list[list[KVCacheBlock]] = []
        effective_local: list[int] = []
        hash_bs = self.block_pool.hash_block_size
        for gid, (group_blocks, local_g, manager, group) in enumerate(
            zip(
                blocks.blocks,
                local_tokens_by_group,
                self.coordinator.single_type_managers,
                self.kv_cache_config.kv_cache_groups,
                strict=True,
            )
        ):
            if not group.prefix_cacheable:
                assert not group_blocks
                truncated.append([])
                effective_local.append(0)
                continue
            if not manager.is_downward_closed:
                if target_tokens is not None:
                    assert local_g <= target_tokens, (
                        f"Non-downward-closed group {gid} ({type(manager).__name__}) "
                        f"local hit {local_g} exceeds target {target_tokens}."
                    )
                truncated.append(
                    list(group_blocks[: cdiv(local_g, manager.block_size)])
                )
                effective_local.append(local_g)
                continue
            eff_g = local_g if target_tokens is None else min(local_g, target_tokens)
            if eff_g < local_g and eff_g % manager.block_size != 0:
                assert manager.supports_fine_grained_hash_lookup
            blks = list(group_blocks[: cdiv(eff_g, manager.block_size)])
            if (
                eff_g >= hash_bs
                and eff_g % hash_bs == 0
                and eff_g % manager.block_size != 0
                and blks
                and block_hashes is not None
                and manager.block_pool.is_block_unmaterialized(blks[-1])
            ):
                cached = manager.block_pool.get_cached_block(
                    block_hashes[eff_g // hash_bs - 1], [gid]
                )
                if cached and not manager.block_pool.is_block_unmaterialized(cached[0]):
                    blks[-1] = cached[0]
            truncated.append(blks)
            effective_local.append(eff_g)
        return self.create_kv_cache_blocks(tuple(truncated)), tuple(effective_local)

    def _emit_full_cached_block_events(
        self,
        request: Request,
        new_computed_block_list: tuple[Sequence[KVCacheBlock], ...],
        num_new_computed_tokens: int,
        effective_local_by_group: tuple[int, ...] | None,
    ) -> None:
        total_hashed_tokens = (
            len(request.block_hashes) * self.block_pool.hash_block_size
        )
        full_blocks = tuple(
            list(
                blks[
                    : min(
                        len(blks),
                        total_hashed_tokens // mgr.block_size,
                        (
                            effective_local_by_group[gid]
                            if effective_local_by_group is not None
                            else num_new_computed_tokens
                        )
                        // mgr.block_size,
                    )
                ]
            )
            for gid, (blks, mgr) in enumerate(
                zip(
                    new_computed_block_list,
                    self.coordinator.single_type_managers,
                    strict=True,
                )
            )
        )
        self.coordinator.emit_cached_block_events(request, full_blocks)

    def allocate_slots(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks: KVCacheBlocks | None = None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
        num_decode_step_tokens: int = 0,
        num_local_computed_tokens_by_group: Sequence[int] | None = None,
        emit_cached_block_events: bool = False,
        is_async_external_load: bool | None = None,
    ) -> KVCacheBlocks | None:
        """Add slots for a request with new tokens to append.

        Args:
            request: The request to allocate slots.
            num_new_tokens: The number of new tokens to be allocated and computed.
            num_new_computed_tokens: The number of new computed tokens just
                hitting the prefix caching, excluding external tokens.
            new_computed_blocks: The cached blocks for the above new computed
                tokens, grouped as a tuple by kv cache groups.
            num_lookahead_tokens: The number of speculative tokens to allocate.
                This is used by spec decode proposers with kv-cache such
                as eagle.
            num_external_computed_tokens: The number of tokens that their
                KV caches are not cached by vLLM but cached by the connector.
            delay_cache_blocks: Whether to skip caching the blocks. This is
                used by P/D when allocating blocks used in a KV transfer
                which will complete in a future step.
            num_encoder_tokens: The number of encoder tokens to allocate for
                cross-attention in encoder-decoder models(e.g., Whisper).
                For decoder-only models, this should be 0.
            full_sequence_must_fit: Only allocate blocks if the KV cache has enough
                free blocks to hold the full sequence and its first decode step
                (`num_decode_step_tokens`), accounting for prefix cache hits
                and sliding window. Used as an admission gate to prevent over-admitting
                requests when chunked prefill would otherwise only check the first chunk
            reserved_blocks: Number of free blocks that must be left available for
                other in-flight sequences to complete. The allocation and the
                full-sequence check must fit within (free blocks - reserved_blocks).
            has_scheduled_reqs: Whether any requests are already scheduled to run
                this step, controls whether watermark is applied.
            skip_zeroing_group_ids: Groups whose external-token blocks will be
                written by an async load and must not be zeroed concurrently.
            num_decode_step_tokens: Slots the first decode step adds past the
                full sequence (1 + spec + lookahead tokens with spec decoding).
            num_local_computed_tokens_by_group: Optional per-group local prefix
                cache hit lengths (in tokens) when a connector plans external
                coverage per KV cache group. `None` preserves the legacy
                scalar `num_new_computed_tokens` allocation path.
            emit_cached_block_events: When True (used after
                `get_computed_blocks_per_group`), emit deferred
                `kv_cache_report_mode == "full"` block events for the final
                adopted local prefix blocks, even if the scheduler fell back to
                the scalar allocation path.
            is_async_external_load: Whether external computed tokens load
                asynchronously (`True`) or synchronously (`False`). When
                omitted (`None`) with positive external tokens, defaults to
                `True` for legacy direct callers.

        Blocks layout:
        ```
        ----------------------------------------------------------------------
        | < comp > | < new_comp > | < ext_comp >  | < new >  | < lookahead > |
        ----------------------------------------------------------------------
                                                  |   < to be computed >     |
        ----------------------------------------------------------------------
                                  |            < to be allocated >           |
        ----------------------------------------------------------------------
                                  | < to be cached (roughly, |
                                  | details below)>          |
        ----------------------------------------------------------------------
        | Prefix-cached tokens from either vLLM   |
        | or connector. Can be safely removed if  |
        | they are outside sliding window.        |
        ----------------------------------------------------------------------
        |   < cached by vLLM >    | not cached by |
                                  | vLLM, but     |
        | ref_cnt  | ref_cnt not  | cached by     |
        | increased| increased yet| connector     |
        ----------------------------------------------------------------------
        ```

        Abbreviations:

        ```
        comp      = request.num_computed_tokens
        new_comp  = num_new_computed_tokens
                  = len(new_computed_blocks) * block_size
        ext_comp  = num_external_computed_tokens, cached by the connector
        new       = num_new_tokens, including unverified draft tokens
        lookahead = num_lookahead_tokens
        ```

        NOTE: for new tokens which include both verified and unverified draft
        tokens, we only cache the verified tokens (by capping the number at
        `request.num_tokens`).

        The allocation has three stages:
        - Free unnecessary blocks in `comp` and check
           if we have sufficient free blocks (return None if not).
        - Handle prefix tokens (`comp + new_comp + ext_comp`):
            - Free unnecessary blocks (e.g. outside sliding window)
            - Allocate new blocks for `ext_comp` tokens inside
              sliding window
        - Allocate new blocks for tokens to be computed (`new + lookahead`)

        Returns:
            A list of new allocated blocks.

        """
        # A step may need no slots of its own while still adopting computed
        # tokens: an async KV load, or a chunk that ends inside the replayed
        # range of a hit (SWA bounded replay).
        if (
            num_new_tokens == 0
            and num_external_computed_tokens == 0
            and num_new_computed_tokens == 0
        ):
            raise ValueError(
                "num_new_tokens must be greater than 0 when there are no "
                "computed tokens to adopt"
            )

        # The number of computed tokens is the number of computed tokens plus
        # the new prefix caching hits
        num_local_computed_tokens = (
            request.num_computed_tokens + num_new_computed_tokens
        )
        total_computed_tokens = min(
            num_local_computed_tokens + num_external_computed_tokens,
            self.max_model_len,
        )

        effective_local_by_group: tuple[int, ...] | None = None
        if num_local_computed_tokens_by_group is not None:
            assert request.num_computed_tokens == 0, (
                "num_local_computed_tokens_by_group is only valid on initial "
                f"allocation (got num_computed_tokens={request.num_computed_tokens})."
            )
        if new_computed_blocks is not None:
            if num_local_computed_tokens_by_group is not None:
                truncated_blocks, effective_local_by_group = (
                    self.truncate_computed_blocks_for_target(
                        new_computed_blocks,
                        total_computed_tokens,
                        num_local_computed_tokens_by_group,
                        block_hashes=request.block_hashes,
                    )
                )
                new_computed_block_list = truncated_blocks.blocks
            else:
                new_computed_block_list = new_computed_blocks.blocks
                if self.retained_hit_group_ids:
                    # Only retain the prefix covered by the local and external hits.
                    reused = num_new_computed_tokens + num_external_computed_tokens
                    groups = list(new_computed_block_list)
                    for group_id in self.retained_hit_group_ids:
                        manager = self.coordinator.single_type_managers[group_id]
                        groups[group_id] = groups[group_id][
                            : cdiv(reused, manager.block_size)
                        ]
                    new_computed_block_list = tuple(groups)
        else:
            new_computed_block_list = self.empty_kv_cache_blocks.blocks
            if num_local_computed_tokens_by_group is not None:
                assert (
                    len(num_local_computed_tokens_by_group) == self.num_kv_cache_groups
                )
                assert not any(num_local_computed_tokens_by_group), (
                    "Non-zero num_local_computed_tokens_by_group requires "
                    "new_computed_blocks."
                )
                effective_local_by_group = (0,) * self.num_kv_cache_groups

        if (
            num_new_computed_tokens > 0
            or (effective_local_by_group is not None and any(new_computed_block_list))
        ) and self.coordinator.has_unmaterialized_hit(
            new_computed_block_list,
            num_local_computed_tokens,
            effective_local_by_group,
        ):
            return None

        watermark_blocks = 0
        # The watermark is applied to waiting/preempted requests only, and only
        # when there's at least one request already scheduled.
        if has_scheduled_reqs and request.status in (
            RequestStatus.WAITING,
            RequestStatus.PREEMPTED,
        ):
            watermark_blocks = self.watermark_blocks

        # Matches the scheduler's own prefill boundary: `num_tokens - 1`
        # extends it to resumed requests replaying their output tokens.
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        boundaries = (
            *replay_boundaries(
                request.num_prompt_tokens, self.block_pool.num_hash_lookahead_tokens
            ),
            request.shared_prefix_boundary,
        )

        resolved_async_external_load = (
            (is_async_external_load if is_async_external_load is not None else True)
            if num_external_computed_tokens > 0
            else None
        )

        full_sequence_shortfall = 0
        if full_sequence_must_fit:
            # First check whether the full request sequence fits.
            full_num_tokens = min(request.num_tokens, self.max_model_len)

            num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=min(
                    full_num_tokens + num_decode_step_tokens, self.max_model_len
                ),
                new_computed_blocks=new_computed_block_list,
                num_encoder_tokens=num_encoder_tokens,
                total_computed_tokens=total_computed_tokens,
                num_local_computed_tokens=num_local_computed_tokens,
                num_tokens_main_model=full_num_tokens,
                apply_admission_cap=True,
                prefill_end=prefill_end,
                num_prompt_tokens=request.num_prompt_tokens,
                num_local_computed_tokens_by_group=effective_local_by_group,
                is_async_external_load=resolved_async_external_load,
            )
            required_blocks = num_blocks_to_allocate + watermark_blocks
            full_sequence_shortfall = required_blocks - (
                self.block_pool.get_num_free_blocks() - reserved_blocks
            )
            if full_sequence_shortfall > 0 and self.reclaim_blocks is None:
                return None

        num_tokens_main_model = total_computed_tokens + num_new_tokens
        num_tokens_need_slot = min(
            num_tokens_main_model + num_lookahead_tokens, self.max_model_len
        )

        # Free the blocks that are skipped during the attention computation
        # (e.g., tokens outside the sliding window).
        # We can do this even if we cannot schedule this request due to
        # insufficient free blocks.
        # Should call this function before allocating new blocks to reduce
        # the number of evicted blocks.
        # Free on the processed-token basis: in-flight steps' attention windows
        # still read blocks below the optimistic boundary, and rejected spec
        # tokens can roll it back.
        self.coordinator.remove_skipped_blocks(
            request.request_id,
            max(0, total_computed_tokens - request.num_in_flight_tokens),
            num_prompt_tokens=request.num_prompt_tokens,
        )

        num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=num_tokens_need_slot,
            new_computed_blocks=new_computed_block_list,
            num_encoder_tokens=num_encoder_tokens,
            total_computed_tokens=num_local_computed_tokens
            + num_external_computed_tokens,
            num_local_computed_tokens=num_local_computed_tokens,
            num_tokens_main_model=num_tokens_main_model,
            prefill_end=prefill_end,
            num_prompt_tokens=request.num_prompt_tokens,
            reachable_boundaries=boundaries,
            num_local_computed_tokens_by_group=effective_local_by_group,
            is_async_external_load=resolved_async_external_load,
        )

        # Keep `reserved_blocks` free for other in-flight sequences, and an
        # additional watermark of headroom for waiting/preempted admissions.
        available_blocks = self.block_pool.get_num_free_blocks() - reserved_blocks
        required_blocks = num_blocks_to_allocate + watermark_blocks
        deficit = required_blocks - available_blocks
        if full_sequence_shortfall > 0:
            deficit = max(deficit, full_sequence_shortfall)
        # Blocks taken by the hook could evict this request's untouched hits.
        if deficit > 0 and (
            self.reclaim_blocks is None
            or any(new_computed_block_list)
            or not self.reclaim_blocks(
                request.request_id,
                deficit,
                available_blocks - watermark_blocks,
            )
        ):
            return None

        finish = None
        if self.reserve_block_capacity is not None:
            reserve_end = full_num_tokens if full_sequence_must_fit else 0
            if num_external_computed_tokens:
                reserve_end = max(reserve_end, total_computed_tokens)
            if reserve_end:
                reserve_end = min(
                    reserve_end + num_decode_step_tokens, self.max_model_len
                )
            source = (
                self.get_load_connector(request)
                if num_external_computed_tokens and self.get_load_connector is not None
                else None
            )
            allocation = BlockAllocation(
                request=request,
                num_tokens=num_tokens_need_slot,
                new_computed_blocks=new_computed_block_list,
                total_computed_tokens=num_local_computed_tokens
                + num_external_computed_tokens,
                num_local_computed_tokens=num_local_computed_tokens,
                num_tokens_main_model=num_tokens_main_model,
                num_local_computed_tokens_by_group=effective_local_by_group,
            )
            finish = self.reserve_block_capacity(
                allocation, deficit > 0, reserve_end, source
            )
            if finish is None:
                return None
        new_blocks = None
        try:
            if (
                new_computed_block_list is not self.empty_kv_cache_blocks.blocks
                or num_external_computed_tokens > 0
            ):
                # Append the new computed blocks to the request blocks until now to
                # avoid the case where the new blocks cannot be allocated.
                self.coordinator.allocate_new_computed_blocks(
                    request_id=request.request_id,
                    new_computed_blocks=new_computed_block_list,
                    num_local_computed_tokens=num_local_computed_tokens,
                    num_external_computed_tokens=num_external_computed_tokens,
                    num_tokens_main_model=num_tokens_main_model,
                    skip_zeroing_group_ids=skip_zeroing_group_ids,
                    num_local_computed_tokens_by_group=effective_local_by_group,
                    is_async_external_load=bool(resolved_async_external_load),
                )
                if (
                    (emit_cached_block_events or effective_local_by_group is not None)
                    and any(new_computed_block_list)
                    and self.enable_kv_cache_events
                    and getattr(request, "kv_cache_report_mode", "incremental")
                    == "full"
                ):
                    self._emit_full_cached_block_events(
                        request,
                        new_computed_block_list,
                        num_new_computed_tokens,
                        effective_local_by_group,
                    )

            new_blocks = self.coordinator.allocate_new_blocks(
                request.request_id,
                num_tokens_need_slot,
                num_tokens_main_model,
                num_encoder_tokens,
                reachable_boundaries=boundaries,
            )
        finally:
            if finish is not None:
                finish(new_blocks is not None)

        # P/D: delay caching blocks if we have to recv from
        # remote. Update state for locally cached blocks.
        if delay_cache_blocks:
            return self.create_kv_cache_blocks(new_blocks)

        for mgr in self.coordinator.single_type_managers:
            if isinstance(mgr, MambaManager):
                mgr.prepare_prefill_checkpoint(
                    request=request,
                    total_computed_tokens=num_local_computed_tokens
                    + num_external_computed_tokens,
                    num_tokens_main_model=num_tokens_main_model,
                    prefill_end=prefill_end,
                    retention_interval=self.coordinator.retention_interval,
                )

        # NOTE(woosuk): We want to commit (cache) up to num_local_computed_tokens
        # + num_external_computed_tokens + num_new_tokens, but must exclude
        # "non-committable" tokens (e.g., draft tokens that could be rejected).
        # Therefore, we cap the number at `request.num_tokens`, ensuring only
        # "finalized" tokens are cached.
        num_tokens_to_cache = min(
            total_computed_tokens + num_new_tokens,
            request.num_tokens,
        )
        self.coordinator.cache_blocks(request, num_tokens_to_cache)

        return self.create_kv_cache_blocks(new_blocks)

    def cache_retained_blocks(self, request: Request) -> None:
        """Publish retained checkpoint keys before a connector stores them."""
        if self.enable_caching:
            self.coordinator.cache_retained_blocks(request)

    def free(self, request: Request) -> None:
        """Free the request's blocks in tail-first eviction order.

        Args:
            request: The request to free the blocks.

        """
        self.coordinator.free(request)

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        """Remove the blocks that are no longer needed from `blocks` and replace
        the removed blocks with null_block.

        Args:
            request_id: The request ID.
            processed_computed_tokens: Computed-token prefix length covering
                fully processed and committed tokens only (safe to free).
            num_prompt_tokens: Optional prompt length for R-SWA gap eviction.

        """
        self.coordinator.remove_skipped_blocks(
            request_id, processed_computed_tokens, num_prompt_tokens
        )

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        """Detach the request's blocks without releasing their references.

        Pass the result to `block_pool.free_blocks` in the returned order.
        """
        return self.coordinator.pop_blocks_for_free(request)

    def free_blocks(self, blocks: Iterable[KVCacheBlock]) -> None:
        """Return previously popped or retained blocks to the block pool."""
        self.block_pool.free_blocks(blocks)

    def touch_block_ids(self, block_ids: Iterable[int]) -> None:
        """Increment refcounts on GPU blocks by block ID."""
        pool = self.block_pool
        pool.touch([pool.blocks[bid] for bid in block_ids])

    def free_block_ids(self, block_ids: Iterable[int]) -> None:
        """Release refcounts on GPU blocks by block ID."""
        pool = self.block_pool
        pool.free_blocks(pool.blocks[bid] for bid in block_ids)

    def deprioritize_block_ids(self, block_ids: Iterable[int]) -> None:
        """Move free cached GPU blocks ahead of normal LRU blocks for eviction."""
        pool = self.block_pool
        pool.deprioritize_blocks(
            b for bid in block_ids if (b := pool.blocks[bid]).block_hash is not None
        )

    def evict_blocks(self, block_ids: set[int]) -> None:
        """Evict blocks from the prefix cache by their block IDs.

        Args:
            block_ids: Set of block IDs to evict from cache.

        """
        self.block_pool.evict_blocks(block_ids)

    def evict_uncomputed_blocks(
        self, request_id: str, num_computed_tokens: int
    ) -> None:
        """Evict cached blocks for `request_id` past `num_computed_tokens`."""
        self.coordinator.evict_uncomputed_blocks(request_id, num_computed_tokens)

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache. This function may be used in RLHF
        flows to invalidate prefix caching after the weights are updated,
        or used for resetting prefix caching status for benchmarking.

        Returns:
            bool: True if the prefix cache is successfully reset,
            False otherwise.

        """
        if not self.coordinator.reset_prefix_cache():
            return False
        if self.collect_stats:
            assert self.prefix_cache_stats is not None
            self.prefix_cache_stats.reset = True
        return True

    def take_events(self) -> list[KVCacheEvent]:
        """Take the KV cache events from the block pool.

        Returns:
            A list of KV cache events.

        """
        events = self.block_pool.take_events()
        for event in events:
            if not isinstance(event, BlockStored):
                continue
            if event.group_idx is None:
                continue
            if event.group_idx < 0 or event.group_idx >= len(
                self.kv_cache_event_metadata
            ):
                logger.warning(
                    "Group index `%s` not in KV cache metadata", event.group_idx
                )
                continue
            # Annotate here so BlockPool can keep emitting structural cache
            # events without owning semantic KV cache spec metadata.
            kind, sliding_window = self.kv_cache_event_metadata[event.group_idx]
            event.kv_cache_spec_kind = kind
            event.kv_cache_spec_sliding_window = sliding_window
        return events

    def get_blocks(self, request_id: str) -> KVCacheBlocks:
        """Get the blocks of a request."""
        return self.create_kv_cache_blocks(self.coordinator.get_blocks(request_id))

    def get_block_ids(self, request_id: str) -> tuple[list[int], ...]:
        """Get the block ids of a request."""
        return self.get_blocks(request_id).get_block_ids()

    def get_block_ids_for_computed_tokens(
        self,
        request_id: str,
        num_computed_tokens: int,
    ) -> tuple[list[int], ...]:
        """Get block ids covering the request's computed tokens."""
        block_ids = self.get_block_ids(request_id)
        clipped_block_ids: list[list[int]] = []
        for group, manager, ids in zip(
            self.kv_cache_config.kv_cache_groups,
            self.coordinator.single_type_managers,
            block_ids,
        ):
            is_attention = all(
                isinstance(spec, AttentionSpec)
                for spec in group.kv_cache_specs.values()
            )
            if not is_attention or issubclass(group.manager_cls, CrossAttentionManager):
                clipped_block_ids.append(ids)
                continue

            num_valid_blocks = cdiv(num_computed_tokens, manager.block_size)
            clipped_block_ids.append(ids[:num_valid_blocks])
        return tuple(clipped_block_ids)

    def get_block_ids_from_token(
        self, request_id: str, start_token: int
    ) -> tuple[list[int], ...]:
        """Get the non-null block ids holding the request's KV from
        `start_token` on, in every KV cache group. Recurrent-state blocks
        before `start_token` are prefix-cache checkpoints, not later state."""
        return KVCacheManager.get_block_ids_from_tokens(self, request_id, start_token)

    def get_block_ids_from_tokens(
        self, request_id: str, start_tokens_by_group: int | Sequence[int]
    ) -> tuple[list[int], ...]:
        """Get non-null block IDs from a common or per-group load start."""
        if not isinstance(start_tokens_by_group, int):
            assert len(start_tokens_by_group) == len(
                self.coordinator.single_type_managers
            )
        block_ids: list[list[int]] = []
        for manager, blocks in zip(
            self.coordinator.single_type_managers,
            self.get_blocks(request_id).blocks,
            strict=True,
        ):
            start_token = (
                start_tokens_by_group
                if isinstance(start_tokens_by_group, int)
                else start_tokens_by_group[manager.local_hit_group_id]
            )
            if not isinstance(manager, CrossAttentionManager):
                # The manager's block size includes DCP sharding.
                blocks = blocks[start_token // manager.block_size :]
            block_ids.append([b.block_id for b in blocks if not b.is_null])
        return tuple(block_ids)

    def get_block_ids_from_first_of(
        self, request_id: str, block_ids: Sequence[Collection[int]]
    ) -> tuple[list[int], ...] | None:
        """Get the request's non-null block ids, in every KV cache group, from
        the first token it holds in `block_ids` (one collection per group)
        on. Returns None if the request holds none of them."""
        first_token: int | None = None
        for manager, blocks, group_block_ids in zip(
            self.coordinator.single_type_managers,
            self.get_blocks(request_id).blocks,
            block_ids,
        ):
            for idx, block in enumerate(blocks):
                if block.is_null or block.block_id not in group_block_ids:
                    continue
                token = (
                    0
                    if isinstance(manager, CrossAttentionManager)
                    else idx * manager.block_size
                )
                if first_token is None or token < first_token:
                    first_token = token
                break
        if first_token is None:
            return None
        return self.get_block_ids_from_token(request_id, first_token)

    def evict_blocks_by_group(self, block_ids: Sequence[set[int]]) -> None:
        """Evict blocks from the prefix cache, given one set of block IDs per
        KV cache group. Each group is evicted from its own block pool."""
        for manager, ids in zip(self.coordinator.single_type_managers, block_ids):
            manager.block_pool.evict_blocks(ids)

    def estimate_cached_tokens(self, request: Request) -> int:
        """Estimate the number of tokens cached by the request."""
        cached_tokens: int | None = None
        for group, manager in zip(
            self.kv_cache_config.kv_cache_groups,
            self.coordinator.single_type_managers,
        ):
            if not group.prefix_cacheable:
                continue
            if issubclass(group.manager_cls, CrossAttentionManager):
                # Cross-attention groups are not prefix cached.
                continue

            group_cached_tokens = manager.estimate_cached_tokens(request.request_id)
            cached_tokens = (
                group_cached_tokens
                if cached_tokens is None
                else min(cached_tokens, group_cached_tokens)
            )

        return cached_tokens or 0

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """Cache the blocks for the request, if enabled.

        Args:
            request: The request to cache the blocks.
            num_computed_tokens: The number of computed tokens, including tokens
                that are already cached and tokens to be cached.

        """
        if self.enable_caching:
            self.coordinator.cache_blocks(request, num_computed_tokens)

    def create_kv_cache_blocks(
        self, blocks: tuple[list[KVCacheBlock], ...]
    ) -> KVCacheBlocks:
        # Only create new KVCacheBlocks for non-empty blocks
        return KVCacheBlocks(blocks) if any(blocks) else self.empty_kv_cache_blocks

    def truncate_computed_blocks(
        self, blocks: KVCacheBlocks, num_computed_tokens: int
    ) -> KVCacheBlocks:
        """Return a lookup-result view truncated at an aligned token endpoint.

        An external hit can supply the final Mamba state even when the local
        Mamba group ends before this endpoint. Other groups must cover it.
        Pure slicing: refcounts are untouched and `blocks` is not mutated.
        """
        truncated: list[list[KVCacheBlock]] = []
        for group_blocks, manager, group in zip(
            blocks.blocks,
            self.coordinator.single_type_managers,
            self.kv_cache_config.kv_cache_groups,
            strict=True,
        ):
            if not group.prefix_cacheable:
                # Scratch groups (e.g. the CSA compressor ring) hold a fixed
                # block covering no token range, so a lookup result never
                # carries computed blocks for them and their block size does
                # not divide the endpoint.
                assert not group_blocks
                truncated.append([])
                continue
            assert num_computed_tokens % manager.block_size == 0
            num_blocks = num_computed_tokens // manager.block_size
            if issubclass(group.manager_cls, MambaManager):
                num_blocks = min(num_blocks, len(group_blocks))
            else:
                assert num_blocks <= len(group_blocks)
            truncated.append(list(group_blocks[:num_blocks]))
        return self.create_kv_cache_blocks(tuple(truncated))

    def take_new_block_ids(self) -> list[int]:
        """Drain and return new attention block IDs for zeroing."""
        ids: list[int] = []
        for mgr in self.coordinator.single_type_managers:
            ids.extend(mgr.take_new_block_ids())
        return ids

    def record_blocks_for_zeroing(self, request_id: str, start_token: int) -> None:
        """Re-record the request's blocks from start_token onwards for
        zeroing, e.g. blocks a failed async KV load left unwritten.

        start_token must be block-aligned: zeroing a partially-valid block
        would wipe its valid prefix.
        """
        for mgr in self.coordinator.single_type_managers:
            if mgr.records_new_block_ids:
                assert start_token % mgr.block_size == 0
                start_idx = start_token // mgr.block_size
                blocks = mgr.req_to_blocks[request_id]
                mgr.new_block_ids.extend(blk.block_id for blk in blocks[start_idx:])

    def take_kv_cache_block_copies(
        self,
    ) -> tuple[list[KVCacheBlockCopy], list[KVCacheBlock]]:
        """Drain pending copies and return their retained endpoints."""
        pending_copies: list[tuple[KVCacheBlock, KVCacheBlock]] = []
        for mgr in self.coordinator.single_type_managers:
            pending_copies.extend(mgr.take_pending_cow_copies())
        copies = [
            KVCacheBlockCopy(
                src_block_id=source_block.block_id,
                dst_block_id=cow_block.block_id,
            )
            for source_block, cow_block in pending_copies
        ]
        retained_blocks = [block for pair in pending_copies for block in pair]
        return copies, retained_blocks

    def get_state_checkpoint_tokens(self, num_tokens: int) -> int:
        """Prompt position whose Mamba state a prefill of `num_tokens`
        tokens leaves prefix-cached (the boundary a later request can hit),
        or 0 if no group prefix-caches recurrent states at block boundaries.
        Accounts for the hash lookahead."""
        if self.state_checkpoint_alignment is None:
            return 0
        return get_reusable_prefix_length(
            num_tokens,
            num_hash_lookahead_tokens=self.block_pool.num_hash_lookahead_tokens,
            alignment_tokens=self.state_checkpoint_alignment,
        )

    def take_mamba_prefill_checkpoints(
        self,
    ) -> tuple[dict[int, dict[str, tuple[int, int]]], list[KVCacheBlock]]:
        """Drain pending detached prefill checkpoints and return their retained
        blocks."""
        checkpoints: dict[int, dict[str, tuple[int, int]]] = {}
        retained_blocks: list[KVCacheBlock] = []
        for group_id, mgr in enumerate(self.coordinator.single_type_managers):
            if not isinstance(mgr, MambaManager):
                continue
            pending = mgr.take_pending_prefill_checkpoints()
            if not pending:
                continue
            checkpoints[group_id] = {
                req_id: (offset, block.block_id)
                for req_id, (offset, block) in pending.items()
            }
            retained_blocks.extend(block for _, block in pending.values())
        return checkpoints, retained_blocks

    def take_boundary_state_offloads(
        self,
    ) -> dict[str, list[tuple[int, int, int]]]:
        """Drain this step's boundary-state hand-offs for a KV connector.

        Returns `{request_id: [(group_id, block_id, boundary_tokens), ...]}`
        for mamba boundary states: the
        request's committed boundary-state snapshots and, on a sub-block partial
        hit, the CoW copy of its last-prompt-boundary state. Only mamba
        groups contribute; empty otherwise. A connector reads the referenced
        blocks — never resolving them positionally — and offloads them so a
        later request can hit that prefix.
        """
        offloads: dict[str, list[tuple[int, int, int]]] = {}
        for mgr in self.coordinator.single_type_managers:
            for (
                req_id,
                group_id,
                block,
                boundary_tokens,
            ) in mgr.take_pending_boundary_state_offloads():
                offloads.setdefault(req_id, []).append(
                    (group_id, block.block_id, boundary_tokens)
                )
        return offloads

    def finalize_partial_tail_offloads(
        self, request: Request
    ) -> list[tuple[int, int, int]]:
        """Consume safe producer partial tails when a request finishes.

        A mamba align table block is a valid boundary source only if no later
        token was forwarded. The connector pins and queues the exact table
        block before request cleanup, then releases the pin when every worker
        reports the store job complete.
        """
        offloads: list[tuple[int, int, int]] = []
        for mgr in self.coordinator.single_type_managers:
            finalized = mgr.finalize_partial_tail_offload(
                request.request_id,
                request.num_computed_tokens,
                request.num_in_flight_tokens,
            )
            if finalized is None:
                continue
            group_id, block, boundary_tokens = finalized
            offloads.append((group_id, block.block_id, boundary_tokens))
        return offloads

    def new_step_starts(self) -> None:
        """Notify the coordinator that a new step is starting."""
        self.coordinator.new_step_starts()

    def defers_hit(self, new_computed_blocks: KVCacheBlocks) -> bool:
        """Whether any group must wait a step to take this prefix-cache hit."""
        return self.coordinator.defers_hit(new_computed_blocks.blocks)
