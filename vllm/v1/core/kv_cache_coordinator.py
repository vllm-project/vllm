# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Sequence

from vllm.utils.math_utils import cdiv, round_down
from vllm.v1.core.block_pool import BlockPool, CheckpointNode
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    partial_hash_hits_enabled,
)
from vllm.v1.core.prefix_cache_lookup import (
    find_common_state_hit,
    find_full_attention_hit,
    find_group_cache_hit,
    get_first_required_block,
    split_lookup_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CrossAttentionManager,
    DFlashSlidingWindowManager,
    MambaManager,
    SlidingWindowManager,
    create_single_type_manager,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    get_reusable_prefix_length,
    prefix_lookup_groups,
)
from vllm.v1.request import Request, RequestStatus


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


class KVCacheCoordinator:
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
        self.hash_block_size = hash_block_size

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
        self.group_block_sizes = tuple(m.block_size for m in self.single_type_managers)
        self.attention_groups = prefix_lookup_groups(kv_cache_config.kv_cache_groups)
        if dcp_world_size > 1:
            # Managers have already resolved the token span of each sharded block.
            self.attention_groups = [
                g._replace(block_size=self.group_block_sizes[g.group_ids[0]])
                for g in self.attention_groups
            ]

        self.full_attention_groups, self.state_groups = split_lookup_groups(
            self.attention_groups
        )

        # Next boundary to index per request, and the last checkpoint before it.
        self._next_checkpoint: dict[str, tuple[int, BlockHash | None]] = {}
        if not enable_caching:
            return
        # One group can already check the whole prefix directly.
        if len(self.single_type_managers) == 1 and (
            self.full_attention_groups
            or isinstance(self.single_type_managers[0], SlidingWindowManager)
        ):
            return
        assert all(
            self.single_type_managers[i].dcp_world_size == 1
            for group in self.state_groups
            for i in group.group_ids
        )
        # Indexing every overlapping window costs more than looking up
        # the blocks directly when dense retention spans several steps.
        if self.retention_interval is None and any(
            g.manager_cls is SlidingWindowManager
            and SlidingWindowManager.sliding_window_reach(g.manager_config)
            >= 2 * self.scheduler_block_size
            for g in self.state_groups
        ):
            return
        # A node must describe a fixed set of blocks in one pool.
        if any(
            isinstance(m, DFlashSlidingWindowManager) or m.retains_longer_hit
            for m in self.single_type_managers
        ):
            return
        cache = self.block_pool.checkpoint_cache
        cache.full_attention_only = not self.state_groups
        cache.has_sliding_window = any(
            g.manager_cls is SlidingWindowManager for g in self.state_groups
        )
        cache.block_sizes = {
            i: group.block_size
            for group in (*self.state_groups, *self.full_attention_groups)
            for i in group.group_ids
        }
        cache.detached_groups = {
            i
            for i, m in enumerate(self.single_type_managers)
            if isinstance(m, MambaManager) and m.has_prefill_checkpoint_blocks
        }
        if self.retention_interval == 0 and (
            cache.detached_groups or cache.has_sliding_window
        ):
            cache.live_groups = tuple(
                i for i in cache.block_sizes if i not in cache.detached_groups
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

        Returns:
            The number of blocks to allocate.

        """
        num_blocks_to_allocate = 0
        for i, manager in enumerate(self.single_type_managers):
            if isinstance(manager, CrossAttentionManager):
                # For cross-attention, we issue a single static allocation
                # of blocks based on the number of encoder input tokens.
                num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                    request_id,
                    num_encoder_tokens,
                    [],
                    0,
                    0,
                    num_encoder_tokens,
                    apply_admission_cap=apply_admission_cap,
                )
            elif isinstance(manager, MambaManager):
                num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                    request_id,
                    num_tokens,
                    new_computed_blocks[i],
                    total_computed_tokens,
                    num_local_computed_tokens,
                    num_tokens_main_model,
                    apply_admission_cap=apply_admission_cap,
                    prefill_end=prefill_end,
                    num_prompt_tokens=num_prompt_tokens,
                    retention_interval=self.retention_interval,
                )
            else:
                if apply_admission_cap:
                    reservation = manager.get_num_blocks_to_reserve(
                        request_id, num_tokens
                    )
                    if reservation is not None:
                        num_blocks_to_allocate += reservation
                        continue
                num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                    request_id,
                    num_tokens,
                    new_computed_blocks[i],
                    total_computed_tokens,
                    num_local_computed_tokens,
                    num_tokens_main_model,
                    apply_admission_cap=apply_admission_cap,
                    prefill_end=prefill_end,
                )
        return num_blocks_to_allocate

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
        if self.block_pool.checkpoint_cache.block_sizes:
            step = self._cache_hit_alignment_tokens
            self._next_checkpoint[request_id] = (
                round_down(num_local_computed_tokens, step) + step,
                None,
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
            )
            for manager in self.single_type_managers
        )

    @property
    def _cache_hit_alignment_tokens(self) -> int:
        if self.enable_partial_hash_hits:
            return self.block_pool.hash_block_size
        return self.scheduler_block_size

    def get_num_cacheable_tokens(self, num_computed_tokens: int) -> int:
        """Return the prefix eligible for hashing."""
        return num_computed_tokens

    def cache_blocks(self, request: Request, num_computed_tokens: int) -> None:
        """Index individual block hashes optimistically during scheduling."""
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

    def cache_checkpoints(self, request: Request) -> None:
        """Index only completed work, even when later steps are already scheduled."""
        if not self.block_pool.checkpoint_cache.block_sizes:
            return
        step = self._cache_hit_alignment_tokens
        start, parent = self._next_checkpoint.get(request.request_id, (step, None))
        end = min(
            request.num_computed_tokens - request.num_in_flight_tokens,
            len(request.block_hashes) * self.block_pool.hash_block_size,
        )
        if start <= end:
            self._next_checkpoint[request.request_id] = (
                round_down(end, step) + step,
                self._cache_prefixes(request, start, end, parent),
            )

    def _cache_prefixes(
        self, request: Request, start: int, end: int, parent: BlockHash | None
    ) -> BlockHash | None:
        """Index each resumable boundary, extending the last valid checkpoint."""
        cache = self.block_pool.checkpoint_cache
        if not cache.block_sizes:
            return None
        block_hashes = request.block_hashes
        hash_size = self.block_pool.hash_block_size
        step = self._cache_hit_alignment_tokens
        if parent is not None and (
            parent not in cache.nodes or cache.nodes[parent].num_tokens >= start
        ):
            parent = None
        for pos in range(start, end + 1, step):
            key = block_hashes[pos // hash_size - 1]
            if key in cache.nodes:
                parent = key
                continue

            first_block = [0] * len(self.single_type_managers)
            for group in self.state_groups:
                first = get_first_required_block(group, pos, pos)
                for gid in group.group_ids:
                    first_block[gid] = first

            # Check sparse state first. The parent covers the overlap, except
            # for a partial tail which this checkpoint must supply itself.
            previous = cache.nodes[parent].num_tokens if parent is not None else 0
            rows: list[list[KVCacheBlock]] = [[] for _ in self.single_type_managers]
            for gid, size in cache.block_sizes.items():
                first = max(first_block[gid], previous // size)
                blocks = self.single_type_managers[gid].get_cached_blocks(
                    request, first, pos
                )
                if blocks is None:
                    break
                rows[gid] = blocks
            else:
                # Another request may have indexed a longer prefix since.
                latest = cache.find_checkpoint(block_hashes, pos - 1, step, previous)
                if latest is not None:
                    parent = latest
                    covered = cache.nodes[latest].num_tokens
                    for gid, size in cache.block_sizes.items():
                        first = max(first_block[gid], previous // size)
                        rows[gid] = rows[gid][max(covered // size - first, 0) :]
                if any(rows):
                    node = CheckpointNode(parent, pos, first_block, rows)
                    if pos > request.num_prompt_tokens:
                        node.decode_request_id = request.request_id
                    cache.insert(key, node)
                    parent = key
        return parent

    def emit_cached_block_events(
        self,
        request: Request,
        computed_blocks: tuple[list[KVCacheBlock], ...],
        num_computed_tokens: int,
    ) -> None:
        for group_idx, blocks in enumerate(computed_blocks):
            if not blocks:
                continue
            manager = self.single_type_managers[group_idx]
            pool = manager.block_pool
            num_full, tail = divmod(num_computed_tokens, manager.block_size)
            indices = [
                i
                for i, block in enumerate(blocks)
                if i < num_full and not block.is_null
            ]
            pool.emit_cached_block_events(
                request, indices, manager.block_size, group_idx
            )
            # A longer attention hit can be truncated without caching the tail.
            if tail and manager.get_cached_blocks(
                request, num_full, num_computed_tokens
            ):
                idx = num_computed_tokens // pool.hash_block_size - 1
                pool.emit_cached_block_events(
                    request, [idx], pool.hash_block_size, group_idx
                )

    def reset_prefix_cache(self) -> bool:
        """Reset each manager's pool once."""
        pools = dict.fromkeys(
            manager.block_pool for manager in self.single_type_managers
        )
        return all([pool.reset_prefix_cache() for pool in pools])

    def _cache_prefix_on_free(self, request: Request) -> None:
        _, parent = self._next_checkpoint.pop(request.request_id, (0, None))
        cache = self.block_pool.checkpoint_cache
        if not self.block_pool.enable_caching or not (self.state_groups or cache.nodes):
            return
        hash_size = self.block_pool.hash_block_size
        processed = min(
            request.num_computed_tokens - request.num_in_flight_tokens,
            len(request.block_hashes) * hash_size,
        )
        self._finish_prompt(request, processed)
        boundary = round_down(processed, self.scheduler_block_size)
        # The decode tail stays in plain LRU order: chat templates that drop
        # reasoning never reuse it, while agent and RL clients replay it.
        if (
            self.retention_interval is not None
            and boundary > request.num_prompt_tokens
            and request.block_hashes[boundary // hash_size - 1] not in cache.nodes
        ):
            for group in self.state_groups:
                first = get_first_required_block(group, boundary, boundary)
                for gid in group.group_ids:
                    self.single_type_managers[gid].cache_blocks_on_free(
                        request, first, boundary // group.block_size
                    )
            self._cache_prefixes(request, boundary, boundary, parent)

    def _finish_prompt(self, request: Request, processed: int) -> None:
        cache = self.block_pool.checkpoint_cache
        hash_size = self.block_pool.hash_block_size
        if not cache.nodes or request.status not in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        ):
            return
        alignment = self._cache_hit_alignment_tokens
        key = cache.find_checkpoint(request.block_hashes, processed, alignment)
        if key is None:
            return
        branch = round_down(request.shared_prefix_boundary, alignment) // hash_size
        cache.finish(
            key,
            request.block_hashes[branch - 1]
            if 0 < branch <= len(request.block_hashes)
            else None,
        )

    def free(self, request: Request) -> None:
        """Free the blocks for the request.

        Args:
            request: The request.

        """
        self._cache_prefix_on_free(request)
        for manager in self.single_type_managers:
            manager.free(request.request_id)

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        """Pop the request's bookkeeping from all single-type managers and
        return its blocks without returning them to the block pool. The
        caller must eventually pass the returned blocks to
        `block_pool.free_blocks`, freeing them in reverse order (so that
        tail blocks are evicted first).

        Args:
            request: The request.

        Returns:
            The request's blocks in allocation order.

        """
        blocks: list[KVCacheBlock] = []
        self._cache_prefix_on_free(request)
        for manager in self.single_type_managers:
            blocks.extend(manager.pop_blocks_for_free(request.request_id))
        return blocks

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
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        alignment = self._cache_hit_alignment_tokens
        hit_length = round_down(
            min(max_cache_hit_length, len(block_hashes) * self.hash_block_size),
            alignment,
        )
        hit_blocks_by_group: list[list[KVCacheBlock]] = [
            [] for _ in self.single_type_managers
        ]
        cached_length = 0
        cache = self.block_pool.checkpoint_cache
        if cache.nodes:
            cached_length = cache.find_longest_cache_hit(
                block_hashes, hit_length, alignment, hit_blocks_by_group
            )
            if cached_length == hit_length:
                return tuple(hit_blocks_by_group), cached_length, 0

        # A shared prompt or a refilled range may extend beyond the last node.
        longest_hit_length = cached_length
        for group in self.full_attention_groups:
            manager = self.single_type_managers[group.group_ids[0]]
            start = cached_length // group.block_size
            blocks, hit_length = find_full_attention_hit(
                group,
                manager.block_pool,
                block_hashes,
                hit_length,
                alignment,
                start=start,
            )
            for group_id, group_blocks in zip(group.group_ids, blocks):
                hit_blocks_by_group[group_id][start:] = group_blocks
            longest_hit_length = max(longest_hit_length, hit_length)

        if self.state_groups and hit_length > cached_length:
            state_blocks, hit_length, first_hit_length = find_common_state_hit(
                self.state_groups,
                self.block_pool,
                block_hashes,
                hit_length,
                alignment,
                num_request_tokens,
                min_length=cached_length,
            )
            longest_hit_length = max(longest_hit_length, first_hit_length)
            for group_id, group_blocks in state_blocks.items():
                hit_blocks_by_group[group_id] = group_blocks

        for group in self.full_attention_groups:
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
                group_blocks = hit_blocks_by_group[group_id]
                del group_blocks[num_blocks:]
                if (
                    partial_hash is not None
                    and group_blocks
                    and block_pool.is_block_unmaterialized(group_blocks[-1])
                ):
                    # A same-step block cannot be copied before the forward pass.
                    # Prefer a materialized partial block at the exact hit length.
                    cached = block_pool.get_cached_block(partial_hash, [group_id])
                    if cached and not block_pool.is_block_unmaterialized(cached[0]):
                        group_blocks[-1] = cached[0]
        return tuple(hit_blocks_by_group), hit_length, longest_hit_length - hit_length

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
        (self.block_size,) = self.group_block_sizes
        assert not enable_caching or hash_block_size == self.block_size, (
            "UnitaryKVCacheCoordinator assumes hash_block_size == block_size"
        )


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
        assert self.attention_groups
        self.full_attention_group_id = (
            self.full_attention_groups[0].group_ids[0]
            if self.full_attention_groups
            else None
        )

    def get_num_cacheable_tokens(self, num_computed_tokens: int) -> int:
        """Largest finalized prefix a future cache hit could match."""
        # Hits are scheduler-block aligned, except partial hits: their sub-block
        # Mamba tails publish only at the exact chunk end, so keep it unrounded.
        if self.enable_partial_hash_hits:
            return num_computed_tokens
        return round_down(num_computed_tokens, self.scheduler_block_size)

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

        for group in self.attention_groups:
            manager = self.single_type_managers[group.group_ids[0]]
            blocks, group_hit = find_group_cache_hit(
                group,
                manager.block_pool,
                block_hashes,
                max_cache_hit_length,
                self._cache_hit_alignment_tokens,
                num_request_tokens,
            )
            for group_id, group_blocks in zip(group.group_ids, blocks):
                hit_blocks[group_id] = group_blocks
                hit_lengths[group_id] = group_hit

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
    groups = kv_cache_config.kv_cache_groups
    if not enable_caching or not any(group.prefix_cacheable for group in groups):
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
    if len(groups) == 1:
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
