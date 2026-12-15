# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping, Sequence
from itertools import groupby

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    trim_null_head,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CrossAttentionManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
    SparseSlidingWindowManager,
    create_single_type_manager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    get_reusable_prefix_length,
    prefix_lookup_groups,
)
from vllm.v1.request import Request


def _validate_prefix_cache_retention_interval(
    retention_interval: int | None,
    scheduler_block_size: int,
    kv_cache_config: KVCacheConfig,
) -> None:
    if retention_interval is None or retention_interval == 0:
        return

    # Mamba models only support dense (None) or semantic-boundary (0)
    # retention; positive periodic intervals apply only to sliding-window
    # attention.
    if any(
        issubclass(g.manager_cls, MambaManager) for g in kv_cache_config.kv_cache_groups
    ):
        raise ValueError(
            f"prefix_cache_retention_interval ({retention_interval}) "
            "must be 0 or None for models with Mamba KV cache groups."
        )

    # Positive retention intervals sparsify sliding-window checkpoints;
    # full-attention and chunked-local groups cache densely and ignore it
    # (their hit granularity must stay fine).
    if not any(
        issubclass(g.manager_cls, SlidingWindowManager)
        for g in kv_cache_config.kv_cache_groups
    ):
        raise ValueError(
            "prefix_cache_retention_interval is set but this model has "
            "no sliding-window KV cache group, so retention has no "
            "effect. Set it to 0 or None (positive values only apply to "
            "sliding-window attention)."
        )

    if retention_interval < 0 or retention_interval % scheduler_block_size != 0:
        raise ValueError(
            f"prefix_cache_retention_interval ({retention_interval}) "
            "must be non-negative and a multiple of scheduler_block_size "
            f"({scheduler_block_size})."
        )


def replay_boundaries(
    num_prompt_tokens: int,
    num_hash_lookahead_tokens: int,
) -> tuple[int, int]:
    """Prompt positions that sparse retention keeps reachable.

    - Resend of the same prompt: `get_reusable_prefix_length`, which leaves
      the last token for logits and the lookahead tokens for the hash.
    - Request extending the prompt (e.g. the next turn): the full prompt. With
      Mamba and L >= 2 this adds nothing: the state is freed before its
      lookahead hash exists.

    `reachable_block_mask` floors both to the hit alignment, so they keep
    different tails only when a boundary falls in the prompt's last
    `max(1, num_hash_lookahead_tokens)` tokens.
    """
    resend = get_reusable_prefix_length(
        num_prompt_tokens, num_hash_lookahead_tokens=num_hash_lookahead_tokens
    )
    return resend, num_prompt_tokens


class KVCacheCoordinator(ABC):
    """Coordinate the KV cache of different KV cache groups."""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
    ):
        self.kv_cache_config = kv_cache_config
        self.max_model_len = max_model_len
        self.scheduler_block_size = scheduler_block_size

        # 0 = keep only semantic boundaries (replay / shared-prefix); None = dense.
        # Positive intervals apply only to sliding-window attention and must be a
        # multiple of `scheduler_block_size`.
        self.retention_interval = kv_cache_config.prefix_cache_retention_interval
        _validate_prefix_cache_retention_interval(
            self.retention_interval, self.scheduler_block_size, kv_cache_config
        )

        self.block_pool = BlockPool(
            num_gpu_blocks=kv_cache_config.num_blocks,
            enable_caching=enable_caching,
            block_size=scheduler_block_size,
            blocks_per_slab=tuple(
                g.blocks_per_slab for g in kv_cache_config.kv_cache_groups
            ),
            enable_kv_cache_events=enable_kv_cache_events,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )

        self.single_type_managers = tuple(
            create_single_type_manager(
                kv_cache_group,
                max_in_flight_tokens=max_in_flight_tokens,
                max_model_len=max_model_len,
                block_pool=self.block_pool,
                enable_caching=enable_caching,
                kv_cache_group_id=i,
                dcp_world_size=dcp_world_size,
                scheduler_block_size=self.scheduler_block_size,
                needs_kv_cache_zeroing=self.kv_cache_config.needs_kv_cache_zeroing,
                retention_interval=self.retention_interval,
            )
            for i, kv_cache_group in enumerate(self.kv_cache_config.kv_cache_groups)
        )
        self.group_block_sizes = tuple(
            manager.block_size for manager in self.single_type_managers
        )

    def keep_hits(
        self, request_id: str, hits: tuple[Sequence[KVCacheBlock], ...], total: int
    ) -> tuple[Sequence[KVCacheBlock], ...]:
        return tuple(
            m.keep_hits(request_id, blocks, total)
            for m, blocks in zip(self.single_type_managers, hits)
        )

    def get_num_blocks_to_allocate(
        self,
        request: Request,
        hits: tuple[Sequence[KVCacheBlock], ...],
        total: int,
        local: int,
        end: int,
        main_end: int,
        encoder: int = 0,
        *,
        full: bool = False,
        reachable_boundaries: Sequence[int] = (),
    ) -> Counter[int]:
        """Return writable blocks needed per group, excluding prefix hits.

        Only full-sequence admission applies the recycling cap.
        """
        counts: Counter[int] = Counter()
        rid = request.request_id
        prefill_end = max(request.num_prompt_tokens, request.num_tokens - 1)
        for i, m in enumerate(self.single_type_managers):
            if isinstance(m, CrossAttentionManager):
                counts[i] = m.get_num_blocks_to_allocate(
                    rid, encoder, (), 0, 0, encoder
                )
            elif isinstance(m, MambaManager):
                counts[i] = m.get_num_blocks_to_allocate(
                    rid,
                    end,
                    hits[i],
                    total,
                    local,
                    main_end,
                    full,
                    prefill_end,
                    request.num_prompt_tokens,
                    self.retention_interval,
                )
            else:
                counts[i] = m.get_num_blocks_to_allocate(
                    rid,
                    end,
                    hits[i],
                    total,
                    local,
                    main_end,
                    full,
                    prefill_end,
                    **(
                        {"reachable_boundaries": reachable_boundaries}
                        if isinstance(m, SparseSlidingWindowManager)
                        else {}
                    ),
                )
        return counts

    def reserved_slabs(self, blocks: Mapping[int, int] | None) -> int:
        if not blocks:
            return 0
        return sum(
            cdiv(n, self.block_pool.blocks_per_slab[i]) for i, n in blocks.items()
        )

    def headroom(self, request_id: str, tokens: int) -> int:
        return sum(
            cdiv(
                (len(m.req_to_blocks) - (request_id in m.req_to_blocks)) * tokens,
                self.scheduler_block_size * self.block_pool.blocks_per_slab[i],
            )
            for i, m in enumerate(self.single_type_managers)
            if isinstance(m, MambaManager) and m.prefix_caching
        )

    def fits_alone(
        self,
        request: Request,
        kept: tuple[Sequence[KVCacheBlock], ...],
        num_hit_tokens: int,
        num_lookahead_tokens: int,
    ) -> bool:
        """Check a scattered hit without borrowing slots held by other requests."""
        new = self.get_num_blocks_to_allocate(
            request,
            kept,
            num_hit_tokens,
            num_hit_tokens,
            min(request.num_tokens + num_lookahead_tokens, self.max_model_len),
            request.num_tokens,
            full=True,
        )
        slots = self.block_pool.blocks_per_slab
        # Even if every hit occupies its own slab, the request fits.
        if (
            sum(len(kept[i]) + cdiv(new[i], k) for i, k in enumerate(slots))
            < self.kv_cache_config.num_blocks
        ):
            return True
        required = 0
        for i, k in enumerate(slots):
            if self.kv_cache_config.kv_cache_groups[i].host_resident:
                continue
            ids = {b.block_id for b in kept[i] if not b.is_null}
            required += max(len({bid // k for bid in ids}), cdiv(len(ids) + new[i], k))
        return required < self.kv_cache_config.num_blocks

    def find_cache_hit(
        self, request: Request, limit: int, num_lookahead_tokens: int
    ) -> tuple[tuple[Sequence[KVCacheBlock], ...], int, int]:
        """Sliding and recurrent hits can change slabs at every boundary."""
        while True:
            hits, length, uncached = self.find_longest_cache_hit(
                request.block_hashes, limit, request.num_tokens
            )
            if not length:
                return hits, length, uncached
            kept = self.keep_hits(request.request_id, hits, length)
            if self.fits_alone(request, kept, length, num_lookahead_tokens):
                return kept, length, uncached
            limit = length - self.scheduler_block_size

    def allocate_new_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        num_tokens_main_model: int,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ) -> None:
        """Add the new computed blocks to the request. Optionally allocate new
            blocks for external computed tokens (if any).

        Args:
            request_id: The request ID.
            new_computed_blocks: The new computed blocks just hitting the
                prefix cache.
            num_local_computed_tokens: The number of local computed tokens.
            num_external_computed_tokens: The number of external computed tokens.
            num_tokens_main_model: The target-token end of this step.
            skip_zeroing_group_ids: Groups whose external-token blocks are
                written by an async load and must not be zeroed.

        """
        # A running request is already tracked in num_cached_block and won't
        # have new prefix-cache hits, so this is a no-op for it.
        if any(
            request_id in manager.num_cached_block
            for manager in self.single_type_managers
        ):
            assert all(len(blocks) == 0 for blocks in new_computed_blocks)
            return

        # Two-phase allocation (issue #33775): first touch every group's local
        # cache-hit blocks, then allocate external blocks for every group. This
        # ensures an earlier group's external `get_new_blocks` cannot evict a
        # later group's not-yet-touched cache-hit blocks.
        for i, manager in enumerate(self.single_type_managers):
            manager.add_local_computed_blocks(
                request_id,
                new_computed_blocks[i],
                num_local_computed_tokens,
                num_external_computed_tokens,
            )
        if num_external_computed_tokens > 0:
            for i, manager in enumerate(self.single_type_managers):
                manager.allocate_external_computed_blocks(
                    request_id,
                    num_local_computed_tokens,
                    num_external_computed_tokens,
                    record_for_zeroing=i not in skip_zeroing_group_ids,
                    num_tokens_main_model=num_tokens_main_model,
                )

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
        num_encoder_tokens: int = 0,
        reachable_boundaries: Sequence[int] = (),
    ) -> tuple[list[KVCacheBlock], ...]:
        """Allocate new blocks for the request to give it at least `num_tokens`
        token slots.

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            num_encoder_tokens: The number of encoder tokens for allocating
                blocks for cross-attention.
            reachable_boundaries: Token positions a sparse sliding-window
                manager's cached prefix can be hit at.

        Returns:
            The new allocated blocks.

        """
        return tuple(
            manager.allocate_new_blocks(
                request_id,
                num_encoder_tokens
                if isinstance(manager, CrossAttentionManager)
                else num_tokens,
                num_tokens_main_model,
                **(
                    {"reachable_boundaries": reachable_boundaries}
                    if isinstance(manager, SparseSlidingWindowManager)
                    else {}
                ),
            )
            for manager in self.single_type_managers
        )

    def get_num_cacheable_tokens(self, num_computed_tokens: int) -> int:
        """Return the prefix eligible for hashing."""
        return num_computed_tokens

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """Cache the blocks for the request.

        Args:
            request: The request.
            num_computed_tokens: The total number of tokens
                that need to be cached
                (including tokens that are already cached).

        """
        boundaries = replay_boundaries(
            request.num_prompt_tokens,
            num_hash_lookahead_tokens=self.block_pool.num_hash_lookahead_tokens,
        )
        num_cacheable_tokens = self.get_num_cacheable_tokens(num_computed_tokens)
        for manager in self.single_type_managers:
            if not manager.enable_caching:
                continue
            manager.cache_blocks(
                request,
                num_cacheable_tokens,
                retention_interval=self.retention_interval,
                replay_boundaries=boundaries,
            )

    def emit_cached_block_events(
        self, request: Request, computed_blocks: tuple[Sequence[KVCacheBlock], ...]
    ) -> None:
        for group_idx, blocks in enumerate(computed_blocks):
            if not self.kv_cache_config.kv_cache_groups[group_idx].prefix_cacheable:
                continue
            manager = self.single_type_managers[group_idx]
            # Each event describes a contiguous token range with one parent hash.
            start = 0
            for is_null, run in groupby(blocks, key=lambda block: block.is_null):
                count = sum(1 for _ in run)
                if not is_null:
                    manager.block_pool.emit_cached_block_events(
                        request, count, manager.block_size, group_idx, start
                    )
                start += count

    def reset_prefix_cache(self) -> bool:
        """Reset each manager's pool once."""
        pools = dict.fromkeys(
            manager.block_pool for manager in self.single_type_managers
        )
        if not all(pool.can_reset_prefix_cache() for pool in pools):
            return False
        for pool in pools:
            pool.reset_prefix_cache()
        for manager in self.single_type_managers:
            manager.reset_prefix_cache()
        return True

    def free(self, request: Request) -> None:
        self.block_pool.free_blocks(self.pop_blocks_for_free(request))

    def drop_unreachable_tail(self, request: Request) -> None:
        # A future request may extend through every existing hash, including
        # the last one. Supply enough proof tokens for logits and lookahead.
        hashes = request.block_hashes
        limit = len(hashes) * self.scheduler_block_size
        margin = max(1, self.block_pool.num_hash_lookahead_tokens)
        _, hit, _ = self.find_longest_cache_hit(hashes, limit, limit + margin)
        tables = self.get_blocks(request.request_id)
        for i in range(len(hashes) - 1, hit // self.scheduler_block_size - 1, -1):
            for table in tables:
                if i < len(table) and table[i].block_hash is not None:
                    self.block_pool.evict_private_leaf(table[i], hashes[i])

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        """Publish all checkpoints before detaching any group's table."""
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
        if self.block_pool.prefix_index is not None:
            self.drop_unreachable_tail(request)
        tables = [
            manager.pop_blocks_for_free(request.request_id)
            for manager in self.single_type_managers
        ]
        if len(tables) == 1:
            return trim_null_head(tables[0])[::-1]
        return [
            table[i]
            for i in reversed(range(max(map(len, tables), default=0)))
            for table in tables
            if i < len(table) and not table[i].is_null
        ]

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
            num_prompt_tokens: Optional prompt length. R-SWA managers use this to
                free gap blocks between the prefill tail and decode window; other
                manager types ignore it.

        """
        for manager in self.single_type_managers:
            manager.remove_skipped_blocks(
                request_id, processed_computed_tokens, num_prompt_tokens
            )

    def get_blocks(self, request_id: str) -> tuple[list[KVCacheBlock], ...]:
        """Get the blocks for the request."""
        return tuple(
            manager.req_to_blocks.get(request_id) or []
            for manager in self.single_type_managers
        )

    @abstractmethod
    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Returns the per-group hit blocks, the hit length, and the number of
        `num_uncached_common_prefix_tokens` (a shared prefix that a
        sparse-retention group has not cached yet; 0 unless hybrid).

        `num_request_tokens` is the request length in the coordinates of
        `block_hashes`. `None` means `max_cache_hit_length + 1`, which is
        at most the request length: an underestimate only asks for more blocks,
        while an overestimate could skip blocks a draft reads.
        """
        pass

    def has_unmaterialized_hit(
        self,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_local_computed_tokens: int,
    ) -> bool:
        """Whether adopting `new_computed_blocks` would read a block cached in
        the current step before its contents are materialized on device."""
        return any(
            manager.has_unmaterialized_hit(blocks, num_local_computed_tokens)
            for manager, blocks in zip(self.single_type_managers, new_computed_blocks)
        )

    def new_step_starts(self) -> None:
        """Notify each pool and manager that a new step is starting."""
        self.block_pool.new_step_starts()
        for manager in self.single_type_managers:
            manager.new_step_starts()

    def defers_hit(
        self, new_computed_blocks: tuple[Sequence[KVCacheBlock], ...]
    ) -> bool:
        """Whether any group must wait a step to take this hit."""
        return any(
            manager.defers_hit(blocks)
            for manager, blocks in zip(
                self.single_type_managers, new_computed_blocks, strict=True
            )
        )


class KVCacheCoordinatorNoPrefixCache(KVCacheCoordinator):
    """KV cache coordinator to use if prefix caching is disabled or unsupported.
    In contrast to UnitaryKVCacheCoordinator and HybridKVCacheCoordinator,
    supports arbitrary numbers of KV cache groups (including 0 groups).
    Does not implement any features related to prefix caching.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            False,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self.num_single_type_manager = len(self.single_type_managers)

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        blocks: tuple[list[KVCacheBlock], ...] = tuple(
            [] for _ in range(self.num_single_type_manager)
        )
        return blocks, 0, 0


class UnitaryKVCacheCoordinator(KVCacheCoordinator):
    """KV cache coordinator for models with only one KV cache group. This is the
    case for models with only one KV cache type, e.g., all attention layers use
    full attention or all attention layers use sliding window attention.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self.group_block_size = self.kv_cache_config.kv_cache_groups[0].block_size
        self.manager_config = self.kv_cache_config.kv_cache_groups[0].manager_config
        self.dcp_world_size = self.single_type_managers[0].dcp_world_size
        self.block_size = self.single_type_managers[0].block_size
        assert len(self.kv_cache_config.kv_cache_groups) == 1, (
            "UnitaryKVCacheCoordinator assumes only one kv cache group"
        )

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        hit_blocks, hit_length = self.single_type_managers[0].find_longest_cache_hit(
            block_hashes=block_hashes,
            max_length=max_cache_hit_length,
            kv_cache_group_ids=[0],
            block_pool=self.block_pool,
            block_size=self.group_block_size,
            manager_config=self.manager_config,
            alignment_tokens=self.block_size,
            dcp_world_size=self.dcp_world_size,
            num_request_tokens=num_request_tokens,
        )
        # Single group: nothing "uncached common" -- no other group to lag it.
        return hit_blocks, hit_length, 0


class HybridKVCacheCoordinator(KVCacheCoordinator):
    """KV cache coordinator for hybrid models with multiple KV cache types, and
    thus multiple kv cache groups.
    """

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        if dcp_world_size > 1:
            for g in kv_cache_config.kv_cache_groups:
                assert issubclass(g.manager_cls, FullAttentionManager) or (
                    not g.dcp_sharded
                ), (
                    "DCP with hybrid KV cache layouts only supports "
                    "full-attention, Mamba, and replicated draft groups, got: "
                    f"{g.manager_cls.__name__}."
                )
        self.verify_and_split_kv_cache_groups()

    def verify_and_split_kv_cache_groups(self) -> None:
        """Groups KV cache groups by their manager policy for efficient batch processing
        during cache hit lookup.
        """
        # Groups that opt out of prefix caching (e.g. circular buffers) hold
        # per-request scratch and never take part in hit lookup; their slot in
        # the per-group hit tuple stays empty.
        groups = self.kv_cache_config.kv_cache_groups
        self.attention_groups = prefix_lookup_groups(groups)

        assert self.attention_groups, (
            "HybridKVCacheCoordinator requires at least one cacheable group."
        )

        # Put full attention first: its efficient left-to-right scan provides
        # a tighter initial bound, reducing work for subsequent groups.
        self.attention_groups.sort(
            key=lambda g: not issubclass(g.manager_cls, FullAttentionManager)
        )

        # Dense reference group for per-group lookups (None when the model
        # has no full-attention layers): full attention is downward-closed,
        # so any group reporting a longer per-group hit implies the union of
        # per-group hits is not consistent at a single boundary (#46453).
        first = self.attention_groups[0]
        self.full_attention_group_id: int | None = (
            first.group_ids[0]
            if issubclass(first.manager_cls, FullAttentionManager)
            else None
        )

    def get_num_cacheable_tokens(self, num_computed_tokens: int) -> int:
        """Largest finalized prefix a future cache hit could match."""
        return round_down(num_computed_tokens, self.scheduler_block_size)

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        """Find the longest cache hit using an iterative fixed-point algorithm.

        Each attention type either accepts the current candidate length or
        reduces it. If any type reduces the length, restart checks over all
        types. This converges because length monotonically decreases and is
        bounded below by 0.

        Args:
            block_hashes: The block hashes of the request.
            max_cache_hit_length: The maximum length of the cache hit.
            num_request_tokens: The request length; see the base class.

        Returns:
            A tuple containing:
                - A tuple of the cache hit blocks for each single type manager.
                - The number of tokens of the reconciled (combined) cache hit.
                - `num_uncached_common_prefix_tokens`: a shared prefix that a
                  sparse-retention group has not cached yet (0 unless hybrid).

        """
        num_groups = len(self.kv_cache_config.kv_cache_groups)
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        hit_length = max_cache_hit_length
        longest_hit_length = 0
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * num_groups

        # Simple hybrid (1 full attn + 1 other): one iteration suffices.
        # Full attn is always first if it exists.
        is_simple_hybrid = len(self.attention_groups) == 2 and issubclass(
            self.attention_groups[0].manager_cls, FullAttentionManager
        )

        while True:
            curr_hit_length = hit_length

            for manager_config, block_size, group_ids in self.attention_groups:
                manager_cls = manager_config.manager_cls
                first_group_id = group_ids[0]
                cached_blocks = hit_blocks_by_group[first_group_id]
                if (
                    issubclass(manager_cls, FullAttentionManager)
                    and cached_blocks is not None
                ):
                    # Full attention is downward-closed: we only need to look
                    # up cached blocks once; on subsequent iterations just trim
                    # to the (reduced) current hit length.
                    continue

                hit_blocks, _new_hit_length = manager_cls.find_longest_cache_hit(
                    block_hashes=block_hashes,
                    max_length=curr_hit_length,
                    kv_cache_group_ids=group_ids,
                    block_pool=self.single_type_managers[first_group_id].block_pool,
                    block_size=block_size,
                    manager_config=manager_config,
                    alignment_tokens=self.scheduler_block_size,
                    dcp_world_size=self.single_type_managers[
                        first_group_id
                    ].dcp_world_size,
                    num_request_tokens=num_request_tokens,
                )
                curr_hit_length = _new_hit_length
                for group_id, blocks in zip(group_ids, hit_blocks):
                    hit_blocks_by_group[group_id] = blocks

                longest_hit_length = max(longest_hit_length, curr_hit_length)

            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break

        # Truncate every full-attention group (target and draft) blocks
        # to final hit_length.
        for group in self.attention_groups:
            if not issubclass(group.manager_cls, FullAttentionManager):
                continue
            manager = self.single_type_managers[group.group_ids[0]]
            if manager.retains_longer_hit:
                continue
            group_block_size = manager.block_size
            num_blocks = cdiv(hit_length, group_block_size)
            for group_id in group.group_ids:
                if (blks := hit_blocks_by_group[group_id]) is not None:
                    del blks[num_blocks:]

        # Uncached shared prefix detection: if any attn. group cached a longer
        # prefix than the reconciled hit, it is an uncached common prefix across
        # requests that a sparse-retention group hasn't cached yet.
        num_uncached_common_prefix_tokens = longest_hit_length - hit_length
        cache_hit_blocks = tuple(
            blocks if blocks is not None else [] for blocks in hit_blocks_by_group
        )
        return cache_hit_blocks, hit_length, num_uncached_common_prefix_tokens

    def find_longest_cache_hit_per_group(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], tuple[int, ...]]:
        """Like find_longest_cache_hit but evaluates each group independently.

        Returns:
            (blocks_per_group, hit_lengths_per_group)

        """
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        num_groups = len(self.kv_cache_config.kv_cache_groups)
        hit_blocks: list[list[KVCacheBlock]] = [[] for _ in range(num_groups)]
        hit_lengths: list[int] = [0] * num_groups
        max_cache_hit_length = min(
            max_cache_hit_length, len(block_hashes) * self.scheduler_block_size
        )

        for manager_config, block_size, group_ids in self.attention_groups:
            manager_cls = manager_config.manager_cls
            manager = self.single_type_managers[group_ids[0]]
            blocks, group_hit = manager_cls.find_longest_cache_hit(
                block_hashes=block_hashes,
                max_length=max_cache_hit_length,
                kv_cache_group_ids=group_ids,
                block_pool=manager.block_pool,
                block_size=block_size,
                manager_config=manager_config,
                alignment_tokens=self.scheduler_block_size,
                dcp_world_size=manager.dcp_world_size,
                num_request_tokens=num_request_tokens,
            )
            for gid, blks in zip(group_ids, blocks):
                hit_blocks[gid] = blks
                hit_lengths[gid] = group_hit

        return tuple(hit_blocks), tuple(hit_lengths)


def get_kv_cache_coordinator(
    kv_cache_config: KVCacheConfig,
    max_model_len: int,
    max_in_flight_tokens: int,
    enable_caching: bool,
    enable_kv_cache_events: bool,
    dcp_world_size: int,
    scheduler_block_size: int,
    metrics_collector: KVCacheMetricsCollector | None = None,
    num_hash_lookahead_tokens: int = 0,
) -> KVCacheCoordinator:
    if not enable_caching:
        return KVCacheCoordinatorNoPrefixCache(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
    if len(kv_cache_config.kv_cache_groups) == 1:
        return UnitaryKVCacheCoordinator(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
    return HybridKVCacheCoordinator(
        kv_cache_config,
        max_model_len,
        max_in_flight_tokens,
        enable_caching,
        enable_kv_cache_events,
        dcp_world_size=dcp_world_size,
        scheduler_block_size=scheduler_block_size,
        metrics_collector=metrics_collector,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
    )
