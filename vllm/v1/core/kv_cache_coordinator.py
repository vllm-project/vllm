# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from collections.abc import Sequence
from itertools import chain
from operator import itemgetter

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    null_head_len,
    partial_hash_hits_enabled,
    trim_null_head,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CrossAttentionManager,
    FullAttentionManager,
    MambaManager,
    SingleTypeKVCacheManager,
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

    enable_partial_hash_hits = False

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        max_model_len: int,
        max_in_flight_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        dcp_world_size: int,
        scheduler_block_size: int,
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
    ):
        self.kv_cache_config = kv_cache_config
        # The scheduling granularity (LCM of all group block sizes), must be a multiple
        # of the hash_block_size and the block size of each group.
        assert scheduler_block_size % hash_block_size == 0 and all(
            scheduler_block_size % g.block_size == 0
            for g in kv_cache_config.kv_cache_groups
        )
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
            hash_block_size=hash_block_size,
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
        self._twin_groups = self._build_twin_groups()

    def _build_twin_groups(
        self,
    ) -> tuple[tuple[int, tuple[int, ...]], ...] | None:
        """Group contiguous identical FullAttention/SlidingWindow managers.

        Returns ``((rep_idx, (twin_idx, ...)), ...)`` in group order when at
        least one class has twins and every class is contiguous; otherwise
        ``None`` (zero runtime overhead).
        """
        managers = self.single_type_managers
        if len(managers) < 2:
            return None
        classes: dict[object, list[int]] = {}
        for i, m in enumerate(managers):
            if type(m) in (FullAttentionManager, SlidingWindowManager):
                key: object = (
                    type(m),
                    self.kv_cache_config.kv_cache_groups[i].manager_config,
                    m.block_size,
                    m.enable_caching,
                    m.dcp_world_size,
                    id(m.block_pool),
                )
            else:
                key = (id(m),)
            classes.setdefault(key, []).append(i)
        if not any(len(idxs) > 1 for idxs in classes.values()):
            return None
        for idxs in classes.values():
            if idxs != list(range(idxs[0], idxs[0] + len(idxs))):
                return None
        ordered = sorted(classes.values(), key=lambda idxs: idxs[0])
        return tuple((idxs[0], tuple(idxs[1:])) for idxs in ordered)

    def _get_num_blocks_to_allocate_for_manager(
        self,
        group_idx: int,
        manager: SingleTypeKVCacheManager,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool,
        prefill_end: int,
        num_prompt_tokens: int | None,
        reachable_boundaries: Sequence[int],
    ) -> int:
        if isinstance(manager, CrossAttentionManager):
            # For cross-attention, we issue a single static allocation
            # of blocks based on the number of encoder input tokens.
            return manager.get_num_blocks_to_allocate(
                request_id,
                num_encoder_tokens,
                [],
                0,
                0,
                num_encoder_tokens,
                apply_admission_cap=apply_admission_cap,
            )
        if isinstance(manager, MambaManager):
            return manager.get_num_blocks_to_allocate(
                request_id,
                num_tokens,
                new_computed_blocks[group_idx],
                total_computed_tokens,
                num_local_computed_tokens,
                num_tokens_main_model,
                apply_admission_cap=apply_admission_cap,
                prefill_end=prefill_end,
                num_prompt_tokens=num_prompt_tokens,
                retention_interval=self.retention_interval,
            )
        return manager.get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks[group_idx],
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            apply_admission_cap=apply_admission_cap,
            prefill_end=prefill_end,
            **(
                {"reachable_boundaries": reachable_boundaries}
                if isinstance(manager, SparseSlidingWindowManager)
                else {}
            ),
        )

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Sequence[KVCacheBlock], ...],
        num_encoder_tokens: int,
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
        num_prompt_tokens: int | None = None,
        reachable_boundaries: Sequence[int] = (),
    ) -> int:
        """Get the number of device blocks needed to be allocated for the request.

        Args:
            request_id: The request ID.
            num_tokens: The total number of tokens that need a slot (including
                tokens that are already allocated).
            new_computed_blocks: The new computed blocks just hitting the
                prefix caching.
            num_encoder_tokens: The number of encoder tokens for allocating
                blocks for cross-attention.
            total_computed_tokens: Include both local and external tokens.
            num_local_computed_tokens: The number of local prefix-cache computed
                tokens.
            num_tokens_main_model: The number of tokens for the main model (aka target
                model in spec decode). w/o spec decode, it is num_tokens;
                with spec decode, it is num_tokens - num_lookahead_tokens.
            apply_admission_cap: If True, apply the recycling-aware
                per-request admission cap (SWA / chunked-local). Set only by
                the full-sequence admission gate; per-step allocation must
                leave it False so the predictor matches `allocate_new_blocks`.
            prefill_end: The token index the request's prefill ends at, the
                same value the scheduler splits chunks against.
            num_prompt_tokens: Prompt token count of the request, used by Mamba
                to select reusable prefill checkpoints.
            reachable_boundaries: Token positions a sparse sliding-window
                manager's cached prefix can be hit at.

        Returns:
            The number of blocks to allocate.

        """
        if self._twin_groups is not None and not any(new_computed_blocks):
            return sum(
                self._get_num_blocks_to_allocate_for_manager(
                    rep_idx,
                    self.single_type_managers[rep_idx],
                    request_id,
                    num_tokens,
                    new_computed_blocks,
                    num_encoder_tokens,
                    total_computed_tokens,
                    num_local_computed_tokens,
                    num_tokens_main_model,
                    apply_admission_cap,
                    prefill_end,
                    num_prompt_tokens,
                    reachable_boundaries,
                )
                * (1 + len(twin_idxs))
                for rep_idx, twin_idxs in self._twin_groups
            )
        return sum(
            self._get_num_blocks_to_allocate_for_manager(
                i,
                manager,
                request_id,
                num_tokens,
                new_computed_blocks,
                num_encoder_tokens,
                total_computed_tokens,
                num_local_computed_tokens,
                num_tokens_main_model,
                apply_admission_cap,
                prefill_end,
                num_prompt_tokens,
                reachable_boundaries,
            )
            for i, manager in enumerate(self.single_type_managers)
        )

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
        if self._twin_groups is not None:
            out: list[list[KVCacheBlock]] = [[] for _ in self.single_type_managers]
            for rep_idx, twin_idxs in self._twin_groups:
                rep = self.single_type_managers[rep_idx]
                rep_blocks = rep.allocate_new_blocks(
                    request_id,
                    num_encoder_tokens
                    if isinstance(rep, CrossAttentionManager)
                    else num_tokens,
                    num_tokens_main_model,
                    **(
                        {"reachable_boundaries": reachable_boundaries}
                        if isinstance(rep, SparseSlidingWindowManager)
                        else {}
                    ),
                )
                out[rep_idx] = rep_blocks
                if rep_blocks and twin_idxs:
                    for twin_idx in twin_idxs:
                        out[twin_idx] = self.single_type_managers[
                            twin_idx
                        ].allocate_new_blocks(
                            request_id,
                            num_tokens,
                            num_tokens_main_model,
                        )
            return tuple(out)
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
        if self._twin_groups is not None:
            for rep_idx, twin_idxs in self._twin_groups:
                rep = self.single_type_managers[rep_idx]
                if not rep.enable_caching:
                    continue
                before_cached = rep.num_cached_block.get(request.request_id, 0)
                before_step = (
                    len(rep.cached_block_ids_this_step)
                    if type(rep) is SlidingWindowManager
                    else 0
                )
                partial_block: KVCacheBlock | None = None
                before_partial: tuple[object, int | None, int] | None = None
                if (
                    twin_idxs
                    and type(rep) is FullAttentionManager
                    and rep.block_size != rep.block_pool.hash_block_size
                ):
                    rep_blocks = rep.req_to_blocks.get(request.request_id)
                    if rep_blocks:
                        hash_bs = rep.block_pool.hash_block_size
                        boundary = min(
                            get_reusable_prefix_length(
                                request.num_prompt_tokens,
                                num_hash_lookahead_tokens=(
                                    rep.block_pool.num_hash_lookahead_tokens
                                ),
                                alignment_tokens=hash_bs,
                            ),
                            len(request.block_hashes) * hash_bs,
                        )
                        if (
                            0 < boundary <= num_cacheable_tokens
                            and boundary % rep.block_size != 0
                        ):
                            block_idx = boundary // rep.block_size
                            if block_idx < len(rep_blocks):
                                partial_block = rep_blocks[block_idx]
                                before_partial = (
                                    partial_block.block_hash,
                                    partial_block.block_hash_num_tokens,
                                    len(
                                        rep.block_pool.cached_block_hashes_by_block.get(
                                            partial_block.block_id, ()
                                        )
                                    ),
                                )
                rep.cache_blocks(
                    request,
                    num_cacheable_tokens,
                    retention_interval=self.retention_interval,
                    replay_boundaries=boundaries,
                )
                if not twin_idxs:
                    continue
                partial_changed = (
                    partial_block is not None
                    and (
                        partial_block.block_hash,
                        partial_block.block_hash_num_tokens,
                        len(
                            rep.block_pool.cached_block_hashes_by_block.get(
                                partial_block.block_id, ()
                            )
                        ),
                    )
                    != before_partial
                )
                changed = (
                    rep.num_cached_block.get(request.request_id, 0) != before_cached
                    or partial_changed
                    or (
                        type(rep) is SlidingWindowManager
                        and len(rep.cached_block_ids_this_step) != before_step
                    )
                )
                if changed:
                    for twin_idx in twin_idxs:
                        self.single_type_managers[twin_idx].cache_blocks(
                            request,
                            num_cacheable_tokens,
                            retention_interval=self.retention_interval,
                            replay_boundaries=boundaries,
                        )
            return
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
        self, request: Request, computed_blocks: tuple[list[KVCacheBlock], ...]
    ) -> None:
        for group_idx, group_blocks in enumerate(computed_blocks):
            if group_blocks:
                manager = self.single_type_managers[group_idx]
                manager.block_pool.emit_cached_block_events(
                    request,
                    len(group_blocks),
                    manager.block_size,
                    group_idx,
                )

    def reset_prefix_cache(self) -> bool:
        """Reset each manager's pool once."""
        pools = dict.fromkeys(
            manager.block_pool for manager in self.single_type_managers
        )
        if not all([pool.reset_prefix_cache() for pool in pools]):
            return False
        for manager in self.single_type_managers:
            manager.reset_prefix_cache()
        return True

    def evict_uncomputed_blocks(
        self, request_id: str, num_computed_tokens: int
    ) -> None:
        """Evict cached blocks whose hashed prefix extends past
        `num_computed_tokens` (e.g. a request scheduled and then preempted in
        the same step before execution)."""
        for manager in self.single_type_managers:
            pool = manager.block_pool
            pool.evict_blocks(
                {
                    block.block_id
                    for block in manager.req_to_blocks.get(request_id, ())
                    if pool.is_block_unmaterialized(block)
                    and (block.block_hash_num_tokens or 0) > num_computed_tokens
                }
            )

    def cache_retained_blocks(self, request: Request) -> None:
        """Publish retained checkpoint keys without releasing blocks."""
        for manager in self.single_type_managers:
            manager.cache_retained_blocks(request)

    def free(self, request: Request) -> None:
        """Free the blocks for the request.

        Args:
            request: The request.

        """
        self.block_pool.free_blocks(self.pop_blocks_for_free(request))

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        """Detach the request's blocks without releasing their references.

        Pass the result to `block_pool.free_blocks` in the returned order.
        """
        tables = []
        for manager in self.single_type_managers:
            manager.cache_blocks_on_free(request)
            tables.append(manager.pop_blocks_for_free(request.request_id))
        return self._order_blocks_for_free(tables)

    def _order_blocks_for_free(
        self, tables: list[list[KVCacheBlock]]
    ) -> list[KVCacheBlock]:
        return list(chain.from_iterable(reversed(trim_null_head(t)) for t in tables))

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
        if self._twin_groups is not None:
            for rep_idx, twin_idxs in self._twin_groups:
                rep = self.single_type_managers[rep_idx]
                if type(rep) is FullAttentionManager:
                    continue
                free_before = rep.block_pool.get_num_free_blocks()
                rep.remove_skipped_blocks(
                    request_id, processed_computed_tokens, num_prompt_tokens
                )
                if twin_idxs and rep.block_pool.get_num_free_blocks() != free_before:
                    for twin_idx in twin_idxs:
                        self.single_type_managers[twin_idx].remove_skipped_blocks(
                            request_id, processed_computed_tokens, num_prompt_tokens
                        )
            return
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

    def num_recyclable_hit_blocks(
        self, new_computed_blocks: tuple[Sequence[KVCacheBlock], ...]
    ) -> int:
        """Hit blocks other requests will recycle, summed over groups."""
        return sum(
            manager.num_recyclable_hit_blocks(blocks)
            for manager, blocks in zip(self.single_type_managers, new_computed_blocks)
        )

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
        hash_block_size: int,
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
            hash_block_size=hash_block_size,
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
        hash_block_size: int,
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
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        self.group_block_size = self.kv_cache_config.kv_cache_groups[0].block_size
        self.manager_config = self.kv_cache_config.kv_cache_groups[0].manager_config
        self.dcp_world_size = self.single_type_managers[0].dcp_world_size
        self.block_size = self.single_type_managers[0].block_size
        # For models using only Mamba, block_size is set to max_model_len when
        # prefix caching is disabled, and hash_block_size validation is skipped.
        assert not enable_caching or (hash_block_size == self.block_size), (
            "UnitaryKVCacheCoordinator assumes hash_block_size == block_size"
        )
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
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        allow_partial_hash_hits: bool = True,
    ):
        super().__init__(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_caching,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
            metrics_collector=metrics_collector,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        # hash_block_size: the block size used to compute block hashes.
        # The actual block size usually equals hash_block_size, but in cases where
        # different KV cache groups have different block sizes, the actual block size
        # can be a multiple of hash_block_size.
        self.hash_block_size = hash_block_size
        self.dcp_world_size = dcp_world_size
        # Only groups that participate in prefix caching must satisfy the
        # divisibility constraint; groups that opt out (e.g. circular buffers
        # such as the GLM-5.3-Flash indexer tail) are scratch and excluded.
        cacheable_block_sizes = [
            manager.block_size
            for manager, group in zip(
                self.single_type_managers, kv_cache_config.kv_cache_groups
            )
            if group.prefix_cacheable
        ]
        assert all(
            block_size % hash_block_size == 0 for block_size in cacheable_block_sizes
        ), (
            "Each KV cache group's real block_size must be divisible by "
            f"hash_block_size. block_sizes={cacheable_block_sizes}, "
            f"hash_block_size={hash_block_size}"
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
        # Fine-grained hash hits require compatible cache managers in every
        # group. TP needs hashing finer than the Mamba block;
        # DCP accepts equality because it scales the effective full-attention
        # block instead.
        self.enable_partial_hash_hits = (
            allow_partial_hash_hits
            and partial_hash_hits_enabled(
                kv_cache_config.kv_cache_groups,
                hash_block_size,
                dcp_world_size,
                [type(manager) for manager in self.single_type_managers],
            )
        )
        cache_hit_alignment_tokens = self._cache_hit_alignment_tokens
        for manager in self.single_type_managers:
            manager.cache_hit_alignment_tokens = cache_hit_alignment_tokens
        self.verify_and_split_kv_cache_groups()

    @property
    def _cache_hit_alignment_tokens(self) -> int:
        # Fine-grained partial hits may return hash-block-aligned lengths;
        # otherwise it must stay scheduler-block-aligned.
        return (
            self.hash_block_size
            if self.enable_partial_hash_hits
            else self.scheduler_block_size
        )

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
        # Hits are scheduler-block aligned, except partial hits: their sub-block
        # Mamba tails publish only at the exact chunk end, so keep it unrounded.
        if self.enable_partial_hash_hits:
            return num_computed_tokens
        return round_down(num_computed_tokens, self.scheduler_block_size)

    def _order_blocks_for_free(
        self, tables: list[list[KVCacheBlock]]
    ) -> list[KVCacheBlock]:
        """Evict later token positions first across all groups.

        A hybrid hit needs every group. Evicting one entire group first can
        lose the whole prefix while other groups still cache its tail.
        """
        # Merge into the longest table in slices so we only sort the others.
        # Keep original indices: a sliding window can have a long null prefix.
        starts = [null_head_len(table) for table in tables]
        base = max(range(len(tables)), key=lambda i: len(tables[i]) - starts[i])
        base_table, base_start = tables[base], starts[base]
        base_size = self.group_block_sizes[base]
        inserts = [
            ((i + 1) * self.group_block_sizes[group], table[i])
            for group, table in enumerate(tables)
            if group != base
            for i in range(starts[group], len(table))
            if not table[i].is_null
        ]
        inserts.sort(key=itemgetter(0), reverse=True)

        ordered: list[KVCacheBlock] = []
        hi = len(base_table)
        for end, block in inserts:
            # Emit base blocks ending strictly after this block.
            lo = max(base_start, end // base_size)
            if lo < hi:
                ordered.extend(reversed(base_table[lo:hi]))
                hi = lo
            ordered.append(block)
        ordered.extend(reversed(base_table[base_start:hi]))
        return ordered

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
                    alignment_tokens=self._cache_hit_alignment_tokens,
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
            partial_hash = (
                block_hashes[hit_length // self.hash_block_size - 1]
                if hit_length % group_block_size != 0
                else None
            )
            block_pool = manager.block_pool
            for group_id in group.group_ids:
                if (blks := hit_blocks_by_group[group_id]) is not None:
                    del blks[num_blocks:]
                    if (
                        partial_hash is not None
                        and blks
                        and block_pool.is_block_unmaterialized(blks[-1])
                    ):
                        # Full attention is downward-closed only for
                        # materialized blocks: an unmaterialized block from
                        # this step cannot back a pre-forward CoW. Fall back to
                        # an already-materialized partial block at `hit_length`
                        # if one is cached.
                        cached = block_pool.get_cached_block(partial_hash, [group_id])
                        if cached and not block_pool.is_block_unmaterialized(cached[0]):
                            blks[-1] = cached[0]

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
                alignment_tokens=self._cache_hit_alignment_tokens,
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
    hash_block_size: int,
    metrics_collector: KVCacheMetricsCollector | None = None,
    num_hash_lookahead_tokens: int = 0,
    allow_partial_hash_hits: bool = True,
) -> KVCacheCoordinator:
    if not enable_caching:
        return KVCacheCoordinatorNoPrefixCache(
            kv_cache_config,
            max_model_len,
            max_in_flight_tokens,
            enable_kv_cache_events,
            dcp_world_size=dcp_world_size,
            scheduler_block_size=scheduler_block_size,
            hash_block_size=hash_block_size,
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
            hash_block_size=hash_block_size,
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
        hash_block_size=hash_block_size,
        metrics_collector=metrics_collector,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        allow_partial_hash_hits=allow_partial_hash_hits,
    )
