# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import enum
import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, overload

from vllm.distributed.kv_events import BlockStored, KVCacheEvent
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    UnitaryKVCacheCoordinator,
    get_kv_cache_coordinator,
)
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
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
    KVCacheSpecKind,
)
from vllm.v1.metrics.stats import PrefixCacheStats
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)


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
    ) -> tuple[list[int], ...]: ...

    @overload
    def get_block_ids(
        self,
        allow_none: Literal[True] = True,
        *,
        group_ids: Sequence[int] | None = None,
    ) -> tuple[list[int], ...] | None: ...

    def get_block_ids(
        self,
        allow_none: bool = False,
        *,
        group_ids: Sequence[int] | None = None,
    ) -> tuple[list[int], ...] | None:
        """Converts the KVCacheBlocks instance to block_ids.

        Args:
            allow_none: Return None when every selected group is empty.
            group_ids: KV cache groups to include. Includes all groups by default.

        Returns:
            tuple[list[int], ...]: A tuple of lists where:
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
        return tuple([blk.block_id for blk in group] for group in groups)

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

    def new_empty(self) -> "KVCacheBlocks":
        """Creates a new KVCacheBlocks instance with no blocks."""
        return KVCacheBlocks(tuple(() for _ in range(len(self.blocks))))


class PrefixPinMiss(enum.Enum):
    """Why `KVCacheManager.lookup_and_pin` stopped before the last hash."""

    NONE = "none"  # Every requested block was pinned.
    NOT_CACHED = "not_cached"  # The first missing hash was never cached here.
    EVICTED = "evicted"  # The first missing hash was evicted recently.
    REFUSED = "refused"  # Cached, but pinning it would cross a block budget.
    UNSUPPORTED = "unsupported"  # This cache layout cannot be pinned by hash.


@dataclass(eq=False)
class PrefixPin:
    """Blocks of a cached prefix held for a reader that is not a request.

    The blocks stay allocated, so they cannot be evicted or handed to another
    request, until `KVCacheManager.release_pin`. Two caveats for a caller
    that exposes them to a reader outside this engine:

    - A block is cached when the step that computes it is scheduled, not when
      that step finishes. With async scheduling, batch N is scheduled while
      batch N-1 runs, so its blocks are cached (and their KV events sent when
      N-1 finishes) before N has run. Expose the block ids only after every
      step scheduled before the pin has finished on the device.
    - A block whose KV load failed can be recomputed in place or invalidated
      while pinned. `KVCacheManager.pins_holding` finds the pins to revoke.

    Treat `blocks` as read-only.

    After the run in `blocks`, a single-group pin can extend with `tail`:
    blocks at the next positions, each either a GPU-cached block pinned in
    place or a fresh unhashed `staged` block that the caller fills
    (`KVCacheManager.extend_pin`). Block ids are per position and need not be
    contiguous. Staged blocks are in flight, and are never freed back to the
    pool while a copy may still write them, until the caller calls
    `KVCacheManager.mark_staged_written`.
    """

    # Per KV cache group, the pinned blocks in prefix order.
    blocks: tuple[list[KVCacheBlock], ...]
    num_tokens: int
    miss: PrefixPinMiss
    released: bool = field(default=False, init=False)
    # Group 0 only: blocks after the run, in position order. Contains `staged`.
    tail: list[KVCacheBlock] = field(default_factory=list, init=False)
    # The unhashed blocks in `tail`, in order.
    staged: list[KVCacheBlock] = field(default_factory=list, init=False)
    # False while a copy may still be writing `staged`.
    staged_written: bool = field(default=False, init=False)

    @property
    def num_blocks(self) -> int:
        return sum(len(group) for group in self.blocks) + len(self.tail)

    def get_block_ids(self) -> list[list[int]]:
        ids = [[block.block_id for block in group] for group in self.blocks]
        if self.tail:
            ids[0].extend(block.block_id for block in self.tail)
        return ids


@dataclass(eq=False)
class DetachedBlocks:
    """Blocks that left a pin but are still allocated.

    From `detach_staged`, or from `release_pin` for staged blocks still in
    flight. The caller must drain them with `free_detached`, or they leak and
    keep counting in `num_draining_blocks`.
    """

    # Staged blocks. Someone may still be writing them: free only once that
    # write is done.
    staged: list[KVCacheBlock]
    # GPU-cached blocks that were pinned in place after the first staged one.
    # Nothing writes them, so they can be freed at once.
    in_place: list[KVCacheBlock]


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

        # Watermark: minimum number of KV cache blocks to keep free when
        # admitting waiting/preempted requests, to avoid frequent preemptions.
        assert watermark >= 0.0, "watermark must be non-negative"
        self.watermark_blocks = int(watermark * kv_cache_config.num_blocks)
        self.kv_cache_event_metadata = tuple(
            (
                get_kv_cache_kind(group.manager_config, group.distinct_specs).value,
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
        coordinator = self.coordinator
        self._supports_prefix_pinning = (
            isinstance(coordinator, UnitaryKVCacheCoordinator)
            and get_kv_cache_kind(
                kv_cache_config.kv_cache_groups[0].manager_config,
                kv_cache_config.kv_cache_groups[0].distinct_specs,
            )
            in (KVCacheSpecKind.FULL_ATTENTION, KVCacheSpecKind.MLA_ATTENTION)
            and type(coordinator.single_type_managers[0]) is FullAttentionManager
            and coordinator.dcp_world_size == 1
        )
        # Live lookup_and_pin results, so they can be found and revoked.
        self._pins: set[PrefixPin] = set()
        self._num_pinned_blocks = 0
        self._num_draining_blocks = 0

    @property
    def usage(self) -> float:
        """Get the KV cache usage.

        Returns:
            The KV cache usage (between 0.0 and 1.0).

        """
        return self.block_pool.get_usage()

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
        full-attention hit as the local prefix - the connector transfers the
        remaining suffix and the Mamba state is transferred unconditionally by
        nixl's `_apply_prefix_caching` - and flag when that hit ran deeper
        than a lagging group. Such a hit only has a valid Mamba state at its
        boundary if the connector supplies it, so the caller must fall back to
        `get_computed_blocks` to reconcile when no external tokens are found.

        Non-hybrid models and already-convergent hits use `get_computed_blocks`.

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
        if any(hit > per_group_hits[fa_group_id] for hit in per_group_hits):
            # A lagging group hit deeper than full attention means its
            # full-attention blocks were evicted; use the reconciled boundary
            # that every group agrees on.
            return *self.get_computed_blocks(request, max_cache_hit_length), False

        num_local = per_group_hits[fa_group_id]
        blocks = self.create_kv_cache_blocks(computed)
        # Per-group lookups do not detect an uncached shared prefix (boundary 0).
        return blocks, num_local, 0, min(per_group_hits) < num_local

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
                free blocks to hold the full sequence, accounting for prefix cache hits
                and sliding window. Used as an admission gate to prevent over-admitting
                requests when chunked prefill would otherwise only check the first chunk
            reserved_blocks: Number of free blocks that must be left available for
                other in-flight sequences to complete. The actual allocation is only
                made if it fits within (free blocks - reserved_blocks). Used to gate
                async KV-connector loads so their initial allocation cannot consume
                blocks an already in-flight (prefilling) sequence is relying on.
            has_scheduled_reqs: Whether any requests are already scheduled to run
                this step, controls whether watermark is applied.
            skip_zeroing_group_ids: Groups whose external-token blocks will be
                written by an async load and must not be zeroed concurrently.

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

        if new_computed_blocks is not None:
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

        # The number of computed tokens is the number of computed tokens plus
        # the new prefix caching hits
        num_local_computed_tokens = (
            request.num_computed_tokens + num_new_computed_tokens
        )
        total_computed_tokens = min(
            num_local_computed_tokens + num_external_computed_tokens,
            self.max_model_len,
        )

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

        full_sequence_shortfall = 0
        if full_sequence_must_fit:
            # First check whether the full request sequence fits.
            full_num_tokens = min(request.num_tokens, self.max_model_len)

            num_blocks_to_allocate = self.coordinator.get_num_blocks_to_allocate(
                request_id=request.request_id,
                num_tokens=full_num_tokens,
                new_computed_blocks=new_computed_block_list,
                num_encoder_tokens=num_encoder_tokens,
                total_computed_tokens=total_computed_tokens,
                num_local_computed_tokens=num_local_computed_tokens,
                num_tokens_main_model=full_num_tokens,
                apply_admission_cap=True,
                prefill_end=prefill_end,
            )
            required_blocks = num_blocks_to_allocate + watermark_blocks
            full_sequence_shortfall = (
                required_blocks - self.block_pool.get_num_free_blocks()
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
            )

        new_blocks = self.coordinator.allocate_new_blocks(
            request.request_id,
            num_tokens_need_slot,
            num_tokens_main_model,
            num_encoder_tokens,
        )

        # P/D: delay caching blocks if we have to recv from
        # remote. Update state for locally cached blocks.
        if delay_cache_blocks:
            return self.create_kv_cache_blocks(new_blocks)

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

    def free(self, request: Request) -> None:
        """Free the blocks allocated for the request.
        We free the blocks in reverse order so that the tail blocks are evicted
        first when caching is enabled.

        Args:
            request: The request to free the blocks.

        """
        self.coordinator.free(request)

    def supports_prefix_pinning(self) -> bool:
        """Whether `lookup_and_pin` can pin prefixes of this cache layout.

        Only a single full-attention group without context parallelism: there a
        prefix of N full blocks is exactly the KV of the first N blocks'
        tokens. Sliding-window and Mamba groups keep a different state per
        position, and DCP/PCP shard blocks across ranks.
        """
        return self._supports_prefix_pinning

    @property
    def num_pinned_blocks(self) -> int:
        """Blocks held by live pins, counted once per pin that holds them."""
        return self._num_pinned_blocks

    def lookup_and_pin(
        self,
        block_hashes: Sequence[BlockHash],
        max_blocks: int | None = None,
        min_free_blocks: int = 0,
    ) -> PrefixPin:
        """Pin the longest cached run of `block_hashes` from the start.

        Unlike `get_computed_blocks` this serves a reader outside this engine,
        so nothing is scheduled or computed, the hit is not capped below the
        last token and no block is dropped for EAGLE: the reader recomputes
        what it needs. Call only from the scheduler thread, and eventually
        `release_pin` the result, even when it pins nothing.

        Args:
            block_hashes: Prefix-cache hashes of consecutive full blocks,
                starting at the first block, chained as `Request.block_hashes`.
            max_blocks: Pin at most this many blocks; the hit stops there.
            min_free_blocks: Refuse (pin nothing) if the pin would leave fewer
                free blocks than this, e.g. the admission watermark.

        Returns:
            The pin, its hit length in tokens, and why it stopped short.

        """
        empty: tuple[list[KVCacheBlock], ...] = tuple(
            [] for _ in range(self.num_kv_cache_groups)
        )
        if not self._supports_prefix_pinning:
            return PrefixPin(empty, 0, PrefixPinMiss.UNSUPPORTED)
        coordinator = self.coordinator
        assert isinstance(coordinator, UnitaryKVCacheCoordinator)
        hashes = list(block_hashes)
        capped = max_blocks is not None and max_blocks < len(hashes)
        if capped:
            hashes = hashes[:max_blocks]
        hit_blocks, num_tokens = coordinator.single_type_managers[
            0
        ].find_longest_cache_hit(
            block_hashes=hashes,
            max_length=len(hashes) * coordinator.block_size,
            kv_cache_group_ids=[0],
            block_pool=self.block_pool,
            block_size=coordinator.group_block_size,
            manager_config=coordinator.manager_config,
            alignment_tokens=coordinator.block_size,
        )
        blocks = tuple(list(group) for group in hit_blocks)
        num_hit = len(blocks[0])

        # Blocks with no other holder leave the free queue when touched.
        num_taken = sum(block.ref_cnt == 0 for block in blocks[0])
        if (
            num_taken
            and self.block_pool.get_num_free_blocks() - num_taken < min_free_blocks
        ):
            return PrefixPin(empty, 0, PrefixPinMiss.REFUSED)

        if num_hit == len(hashes):
            miss = PrefixPinMiss.REFUSED if capped else PrefixPinMiss.NONE
        elif self.block_pool.was_evicted(hashes[num_hit], kv_cache_group_id=0):
            miss = PrefixPinMiss.EVICTED
        else:
            miss = PrefixPinMiss.NOT_CACHED
        pin = PrefixPin(blocks, num_tokens, miss)
        for group in blocks:
            self.block_pool.touch(group)
        self._pins.add(pin)
        self._num_pinned_blocks += pin.num_blocks
        return pin

    @property
    def num_draining_blocks(self) -> int:
        """Blocks taken out of pins (`detach_staged`, `release_pin`) that are
        still allocated until `free_detached`."""
        return self._num_draining_blocks

    @property
    def num_peer_held_blocks(self) -> int:
        """Pinned plus draining blocks: what peers hold, for budget checks."""
        return self._num_pinned_blocks + self._num_draining_blocks

    def _tail_block_size(self) -> int:
        coordinator = self.coordinator
        assert isinstance(coordinator, UnitaryKVCacheCoordinator)
        return coordinator.group_block_size

    def extend_pin(
        self,
        pin: PrefixPin,
        entries: Sequence[BlockHash | None],
        min_free_blocks: int = 0,
        capped: bool = False,
    ) -> int | None:
        """Append blocks at the pin's next positions, all or nothing.

        `entries[i]` is for position `pin.num_blocks + i`: a block hash pins
        the GPU-cached block with that hash in place (a reference, no
        allocation), and None allocates a fresh unhashed staged block for the
        caller to fill. The walk stops at the first hash that is not cached
        (staged entries before it are kept). References on the in-place
        blocks are taken before the staged blocks are allocated, so staging
        cannot evict a block meant to be pinned.

        Staged blocks are allocated from the block pool directly, not through
        a single-type manager: that would queue them for zeroing
        (`take_new_block_ids`), and the copy that fills them may already be
        queued when that zeroing runs, wiping the copied KV. They are never
        hashed, so no request or event can match a block still being written.
        They count as in flight until `mark_staged_written`.

        `pin.miss` is updated: NONE if every entry was added, REFUSED if
        `capped` (the caller cut `entries` short for a budget), else why the
        walk stopped (NOT_CACHED or EVICTED).

        Args:
            pin: A live pin from `lookup_and_pin`.
            entries: One per new position: a block hash, or None for a staged
                block.
            min_free_blocks: Refuse if the extension would leave fewer free
                blocks than this. Blocks already held by someone else do not
                count against it.
            capped: The caller cut `entries` short for a budget.

        Returns:
            The number of positions added, or None, changing nothing, if the
            pin cannot be extended (released or unsupported layout) or the
            free-block floor, or the number of free blocks, does not allow it.

        """
        if not (
            self._supports_prefix_pinning
            and not pin.released
            and pin in self._pins
            and len(pin.blocks) == 1
        ):
            return None
        pool = self.block_pool
        in_place: dict[int, KVCacheBlock] = {}
        stop: BlockHash | None = None
        stopped = False
        for i, block_hash in enumerate(entries):
            if block_hash is None:
                continue
            cached = pool.get_cached_block(block_hash, [0])
            if cached is None:
                entries = entries[:i]
                stop, stopped = block_hash, True
                break
            in_place[i] = cached[0]
        num_staged = sum(h is None for h in entries)
        # Blocks with no other holder leave the free queue when touched.
        num_taken = sum(b.ref_cnt == 0 for b in in_place.values())
        left = pool.get_num_free_blocks() - num_taken - num_staged
        if left < max(min_free_blocks, 0):
            return None

        pool.touch(list(in_place.values()))
        fresh = iter(pool.get_new_blocks(num_staged) if num_staged else [])
        added = [
            in_place[i] if i in in_place else next(fresh) for i in range(len(entries))
        ]
        pin.tail.extend(added)
        staged = [b for i, b in enumerate(added) if i not in in_place]
        if staged:
            pin.staged.extend(staged)
            pin.staged_written = False
        pin.num_tokens += len(added) * self._tail_block_size()
        self._num_pinned_blocks += len(added)
        if not stopped:
            pin.miss = PrefixPinMiss.REFUSED if capped else PrefixPinMiss.NONE
        elif stop is not None and pool.was_evicted(stop, kv_cache_group_id=0):
            pin.miss = PrefixPinMiss.EVICTED
        else:
            pin.miss = PrefixPinMiss.NOT_CACHED
        return len(added)

    def mark_staged_written(self, pin: PrefixPin) -> None:
        """The copy into the pin's staged blocks is done (every worker
        reported it). From now on `release_pin` frees them like any block."""
        pin.staged_written = True

    def detach_staged(self, pin: PrefixPin) -> DetachedBlocks:
        """Cut the pin back to the positions before its first staged block.

        Removes the staged blocks and every later in-place block from the pin
        and from `num_pinned_blocks`, moving them to `num_draining_blocks`.
        Nothing is freed; the caller drains the result with `free_detached`.
        Returns both kinds apart because they are freed at different times
        (see `DetachedBlocks`). In-place blocks before the first staged one
        stay in the pin.
        """
        if pin.released or not pin.staged:
            return DetachedBlocks([], [])
        staged = list(pin.staged)
        staged_ids = {b.block_id for b in staged}
        first = next(i for i, b in enumerate(pin.tail) if b.block_id in staged_ids)
        dropped = pin.tail[first:]
        in_place = [b for b in dropped if b.block_id not in staged_ids]
        del pin.tail[first:]
        pin.staged.clear()
        pin.num_tokens -= len(dropped) * self._tail_block_size()
        self._num_pinned_blocks -= len(dropped)
        self._num_draining_blocks += len(dropped)
        return DetachedBlocks(staged, in_place)

    def free_detached(
        self, detached: DetachedBlocks, in_place_only: bool = False
    ) -> None:
        """Free what `detach_staged` or `release_pin` returned, and consume it.

        With `in_place_only`, free just the in-place blocks (safe at once) and
        keep the staged ones for later. A second call frees nothing.
        """
        blocks = list(reversed(detached.in_place))
        detached.in_place.clear()
        if not in_place_only:
            blocks.extend(reversed(detached.staged))
            detached.staged.clear()
        assert all(b.ref_cnt > 0 for b in blocks), "detached block freed twice"
        self._num_draining_blocks -= len(blocks)
        self.block_pool.free_blocks(blocks)

    def release_pin(self, pin: PrefixPin) -> DetachedBlocks:
        """Release the blocks of a `lookup_and_pin` result. Idempotent.

        Staged blocks whose copy is not marked written may still be written
        to, so they are not freed. They are returned (and stay in `pin.staged`)
        and count in `num_draining_blocks`; the caller must free them with
        `free_detached` once the copy is done. Everything else is freed.
        """
        if pin.released:
            return DetachedBlocks([], [])
        pin.released = True
        in_flight = [] if pin.staged_written else list(pin.staged)
        in_flight_ids = {b.block_id for b in in_flight}
        if pin in self._pins:
            self._pins.discard(pin)
            self._num_pinned_blocks -= pin.num_blocks
            self._num_draining_blocks += len(in_flight)
        if pin.tail:
            # Later positions first, so they are evicted first.
            self.block_pool.free_blocks(
                b for b in reversed(pin.tail) if b.block_id not in in_flight_ids
            )
        for group in pin.blocks:
            # Tail blocks first, so they are evicted first, as in ``free``.
            self.block_pool.free_blocks(reversed(group))
        return DetachedBlocks(in_flight, [])

    def pins_holding(self, block_ids: set[int]) -> list[PrefixPin]:
        """Live pins that hold any of `block_ids`, e.g. blocks whose KV load
        failed. The caller revokes them and tells their readers."""
        return [
            pin
            for pin in self._pins
            if any(
                b.block_id in block_ids
                for b in (*(b for group in pin.blocks for b in group), *pin.tail)
            )
        ]

    def release_all_pins(self) -> list[PrefixPin]:
        """Release every live pin, e.g. before a prefix cache reset or sleep.

        Returns the released pins so the caller can tell their readers. No pin
        may hold a staged block whose copy is still in flight (see
        `release_pin`): there is nobody to drain it, so this asserts.

        Only safe when no peer can still be reading the pinned blocks: they go
        back to the free queue and can be overwritten under a NIXL read in
        flight. Nothing calls this for that reason. While pins are live the
        pinned blocks are not free, so `reset_prefix_cache` returns False, and
        the scheduler's reset with `reset_running_requests=True` (pause, sleep,
        checkpoint prepare) raises; see docs/design/nixl_peer_lookup_pin.md.
        """
        pins = list(self._pins)
        assert not any(pin.staged and not pin.staged_written for pin in pins), (
            "release_all_pins with a staged copy in flight"
        )
        for pin in pins:
            self.release_pin(pin)
        return pins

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
        """Pop the request's bookkeeping and return its blocks without
        returning them to the block pool. The caller must eventually free
        them in reverse order (so that tail blocks are evicted first).

        Args:
            request: The request to pop the blocks for.

        Returns:
            The request's blocks in allocation order.

        """
        return self.coordinator.pop_blocks_for_free(request)

    def evict_blocks(self, block_ids: set[int]) -> None:
        """Evict blocks from the prefix cache by their block IDs.

        Args:
            block_ids: Set of block IDs to evict from cache.

        """
        self.block_pool.evict_blocks(block_ids)

    def reset_prefix_cache(self) -> bool:
        """Reset prefix cache. This function may be used in RLHF
        flows to invalidate prefix caching after the weights are updated,
        or used for resetting prefix caching status for benchmarking.

        Returns:
            bool: True if the prefix cache is successfully reset,
            False otherwise, e.g. while requests or live peer pins hold blocks.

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
        for group, ids in zip(self.kv_cache_config.kv_cache_groups, block_ids):
            is_attention = all(
                isinstance(spec, AttentionSpec) for spec in group.distinct_specs
            )
            if not is_attention or issubclass(group.manager_cls, CrossAttentionManager):
                clipped_block_ids.append(ids)
                continue

            num_valid_blocks = cdiv(num_computed_tokens, group.block_size)
            clipped_block_ids.append(ids[:num_valid_blocks])
        return tuple(clipped_block_ids)

    def estimate_cached_tokens(self, request: Request) -> int:
        """Estimate the number of tokens cached by the request."""
        cached_tokens: int | None = None
        for group, blocks in zip(
            self.kv_cache_config.kv_cache_groups,
            self.get_blocks(request.request_id).blocks,
        ):
            if not group.prefix_cacheable:
                continue
            if issubclass(group.manager_cls, CrossAttentionManager):
                # Cross-attention groups are not prefix cached.
                continue

            # Coverage grows along the block table: the last hashed block has the most.
            group_cached_tokens = 0
            for block in reversed(blocks):
                if block.block_hash_num_tokens:
                    group_cached_tokens = block.block_hash_num_tokens
                    break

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
