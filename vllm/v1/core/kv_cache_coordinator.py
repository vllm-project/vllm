# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from abc import ABC, abstractmethod
from collections.abc import Sequence
from functools import partial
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
    resolve_dcp_kv_block_size,
    trim_null_head,
)
from vllm.v1.core.prefix_cache_lookup import (
    extend_full_context_hit,
    find_shared_prefix,
    lookup_limited_context,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CrossAttentionManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
    SparseSlidingWindowManager,
    create_single_type_manager,
)
from vllm.v1.core.snapshot_block_pool import SnapshotBlockPool
from vllm.v1.core.snapshot_cache import SnapshotCache, SnapshotNode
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

    # Positive retention intervals sparsify sliding-window snapshots.
    # Full-attention and chunked-local groups cache densely and ignore it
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
        hash_block_size: int,
        metrics_collector: KVCacheMetricsCollector | None = None,
        num_hash_lookahead_tokens: int = 0,
        *,
        index_snapshots: bool = False,
        enable_snapshot_cache: bool = True,
        allow_partial_hash_hits: bool = True,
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
        self.enable_partial_hash_hits = False
        self._cache_hit_alignment_tokens = scheduler_block_size

        # 0 = keep only semantic boundaries (replay / shared-prefix); None = dense.
        # Positive intervals apply only to sliding-window attention and must be a
        # multiple of `scheduler_block_size`.
        retention = kv_cache_config.prefix_cache_retention_interval
        _validate_prefix_cache_retention_interval(
            retention, scheduler_block_size, kv_cache_config
        )
        groups = kv_cache_config.kv_cache_groups
        full, limited = [], []
        for group in prefix_lookup_groups(groups):
            if group.manager_cls.requires_full_context:
                full.append(group)
            else:
                limited.append(group)
        # Put full attention first to bound the search for other groups.
        self.attention_groups = full + limited
        if enable_snapshot_cache and not any(
            g.manager_cls.supports_sparse_retention for g in self.attention_groups
        ):
            retention = None
        self.retention_interval = retention

        # Block lookup applies DCP scaling in the managers. Snapshots need
        # the effective block size when they record their dependencies.
        if index_snapshots and dcp_world_size > 1:
            full = [
                g._replace(
                    block_size=resolve_dcp_kv_block_size(
                        groups[g.group_ids[0]], dcp_world_size
                    )
                )
                for g in full
            ]
        self.full_context_groups = full
        self.limited_context_groups = limited
        self.snapshot_cache: SnapshotCache | None = None
        if index_snapshots:
            windows = [g for g in limited if not g.manager_cls.can_refill_context]
            # Dense overlapping windows are cheaper to look up directly.
            dense = retention is None and any(
                g.manager_cls.sliding_window_reach(g.manager_config)
                >= 2 * scheduler_block_size
                for g in windows
            )
            # One full-context group already indexes every block.
            if not dense and (windows or sum(len(g.group_ids) for g in full) > 1):
                self.snapshot_cache = SnapshotCache(hash_block_size, limited + full)
        # Per request, how far we have checked completed tokens for snapshots.
        self._snapshot_cursor: dict[str, int] = {}
        if enable_snapshot_cache:
            pool_cls = partial(SnapshotBlockPool, snapshot_cache=self.snapshot_cache)
        else:
            pool_cls = BlockPool
        self.block_pool = pool_cls(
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
                retention_interval=retention,
            )
            for i, kv_cache_group in enumerate(groups)
        )
        self.group_block_sizes = tuple(m.block_size for m in self.single_type_managers)

        # For models using only Mamba, block_size is set to max_model_len when
        # prefix caching is disabled, and hash_block_size validation is skipped.
        if not enable_caching:
            return

        managers = self.single_type_managers
        if len(managers) == 1:
            assert hash_block_size == self.group_block_sizes[0], (
                "UnitaryKVCacheCoordinator assumes hash_block_size == block_size"
            )
            return

        assert self.attention_groups, (
            "HybridKVCacheCoordinator requires at least one cacheable group."
        )
        # Only cacheable groups constrain hashing. Scratch groups such as
        # the GLM-5.3-Flash indexer tail may use a different block size.
        for group in self.attention_groups:
            block_size = self.group_block_sizes[group.group_ids[0]]
            assert block_size % hash_block_size == 0, (
                f"Group block size {block_size} must be divisible by "
                f"hash_block_size={hash_block_size}"
            )
        if dcp_world_size > 1:
            for g in groups:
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
                groups,
                hash_block_size,
                dcp_world_size,
                [type(manager) for manager in managers],
            )
        )
        if self.enable_partial_hash_hits:
            self._cache_hit_alignment_tokens = hash_block_size
            for manager in managers:
                manager.cache_hit_alignment_tokens = hash_block_size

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
                num_blocks_to_allocate += manager.get_num_blocks_to_allocate(
                    request_id,
                    num_tokens,
                    new_computed_blocks[i],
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

        if self.snapshot_cache is not None:
            self._snapshot_cursor[request_id] = num_local_computed_tokens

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

    def get_replay_boundaries(self, request: Request) -> tuple[int, ...]:
        boundaries = replay_boundaries(
            request.num_prompt_tokens, self.block_pool.num_hash_lookahead_tokens
        )
        if request.shared_prefix_boundary:
            return (*boundaries, request.shared_prefix_boundary)
        return boundaries

    def cache_blocks(
        self,
        request: Request,
        num_computed_tokens: int,
        *,
        scheduled_from: int | None = None,
    ) -> None:
        """Cache the blocks for the request.

        Index prompt boundaries for same-step reuse. Decode snapshots
        wait for the model output to confirm which tokens were accepted.

        Args:
            request: The request.
            num_computed_tokens: The total number of tokens
                that need to be cached
                (including tokens that are already cached).
            scheduled_from: Start of a scheduled chunk. When omitted, cache
                completed tokens since the last model output.

        """
        boundaries = self.get_replay_boundaries(request)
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

        cache = self.snapshot_cache
        if cache is None:
            return

        step = self._cache_hit_alignment_tokens
        hash_size = self.hash_block_size
        end = min(num_cacheable_tokens, len(request.block_hashes) * hash_size)
        interval = self.retention_interval
        if scheduled_from is not None:
            # Recheck optimistic prompt hits on completion in case a duplicate
            # was invalidated between scheduling and execution.
            start = scheduled_from
            end = min(end, request.num_prompt_tokens)
        else:
            start = self._snapshot_cursor.get(request.request_id, 0)
            self._snapshot_cursor[request.request_id] = end
            if interval is not None:
                # Refresh the shared prefix or the resend boundary while in use.
                pos = round_down(request.shared_prefix_boundary, step)
                pos = pos or round_down(boundaries[0], step)
                if 0 < pos <= end:
                    cache.touch(request.block_hashes[pos // hash_size - 1])

        first = round_down(start, step) + step
        if first > end:
            return

        if interval is None or not cache.has_fixed_window:
            self.cache_snapshots(request, start, end)
            return

        # The sparse mask retains replay positions and optional periodic windows.
        if first <= request.num_prompt_tokens or interval:
            positions = {round_down(n, step) for n in boundaries}
            if self.enable_partial_hash_hits:
                # A prefill chunk can leave a full block before a partial snapshot.
                positions.update(
                    round_down(n, self.scheduler_block_size) for n in boundaries
                )
            if interval:
                periodic_start = round_down(start, interval) + interval
                positions.update(range(periodic_start, end + 1, interval))
            for pos in sorted(positions):
                if start < pos <= end:
                    self._cache_snapshot(request, pos)

        if interval == 0 and end > request.num_prompt_tokens:
            size = self.scheduler_block_size
            first_decode = (
                round_down(max(start, request.num_prompt_tokens), size) + size
            )
            for pos in range(first_decode, end + 1, size):
                self._cache_window(request, pos)

    def cache_snapshots(self, request: Request, start: int, end: int) -> None:
        """Index complete boundaries, including delayed host write-backs."""
        if self.snapshot_cache is not None:
            step = self._cache_hit_alignment_tokens
            for pos in range(round_down(start, step) + step, end + 1, step):
                self._cache_snapshot(request, pos)

    def _cache_window(self, request: Request, pos: int) -> None:
        # The last window may include blocks skipped by sparse retention.
        for group in self.limited_context_groups:
            first, end = group.get_required_context_block_range(pos, pos)
            for gid in group.group_ids:
                manager = self.single_type_managers[gid]
                if manager.can_cache_block(request.request_id, end - 1):
                    manager.block_pool.cache_full_blocks(
                        request,
                        manager.req_to_blocks[request.request_id],
                        first,
                        end,
                        group.block_size,
                        gid,
                        materialized=True,
                    )
        if self.snapshot_cache is not None:
            self._cache_snapshot(request, pos)

    def _cache_snapshot(self, request: Request, pos: int) -> None:
        """Index the prefix and attach any newly cached optional blocks."""
        cache = self.snapshot_cache
        assert cache is not None
        step = self._cache_hit_alignment_tokens
        hashes = request.block_hashes
        key = hashes[pos // self.hash_block_size - 1]
        node = cache.nodes.get(key)
        if node is None:
            parent = cache.find_snapshot(hashes, pos - step, step)
            node = self._build_snapshot(hashes, pos, parent, request)
            if node is None:
                return
            cache.insert(key, node, request.num_prompt_tokens)

        for group in cache.optional_context_groups:
            start = cache.nodes[node.parent].num_tokens if node.parent else 0
            size = group.block_size
            for gid in group.group_ids:
                manager = self.single_type_managers[gid]
                table = manager.req_to_blocks[request.request_id]
                cache.add_optional_blocks(node, gid, table[start // size : pos // size])

    def _build_snapshot(
        self,
        hashes: list[BlockHash],
        pos: int,
        parent: BlockHash | None,
        request: Request | None = None,
    ) -> SnapshotNode | None:
        managers = self.single_type_managers
        cache = self.snapshot_cache
        assert cache is not None
        hash_size = self.hash_block_size
        first_block = [0] * len(managers)
        parent_tokens = cache.nodes[parent].num_tokens if parent is not None else 0

        blocks_by_group: list[list[KVCacheBlock]] = [[] for _ in managers]
        for group in cache.fixed_context_groups:
            size = group.block_size
            first, end = group.get_required_context_block_range(pos, pos)
            # Only complete blocks can be inherited from the parent.
            start = max(first, parent_tokens // size)
            for gid in group.group_ids:
                first_block[gid] = first
                manager = managers[gid]
                pool = manager.block_pool
                table = (
                    manager.req_to_blocks.get(request.request_id, ()) if request else ()
                )
                blocks = blocks_by_group[gid]
                for i in range(start, end):
                    stop = (i + 1) * size
                    if (
                        stop <= pos
                        and i < len(table)
                        and table[i].block_hash_num_tokens == stop
                    ):
                        blocks.append(table[i])
                        continue

                    # Detached states, retired windows and partial tails may
                    # only be available by hash.
                    key = hashes[min(stop, pos) // hash_size - 1]
                    cached = pool.get_cached_block(key, [gid])
                    # A complete attention block also covers its shorter prefixes.
                    if (
                        not cached
                        and pos < stop <= len(hashes) * hash_size
                        and manager.requires_full_context
                    ):
                        key = hashes[stop // hash_size - 1]
                        cached = pool.get_cached_block(key, [gid])
                    # A lookup can only borrow blocks held by existing snapshots.
                    if not cached or (request is None and not cached[0].cache_ref_cnt):
                        return None
                    blocks.append(cached[0])
        if not any(blocks_by_group):
            return None
        return SnapshotNode(parent, pos, first_block, blocks_by_group)

    def emit_cached_block_events(
        self,
        request: Request,
        computed_blocks: tuple[list[KVCacheBlock], ...],
        num_computed_tokens: int,
    ) -> None:
        if self.block_pool.use_legacy_cache:
            for group_idx, group_blocks in enumerate(computed_blocks):
                if group_blocks:
                    manager = self.single_type_managers[group_idx]
                    manager.block_pool.emit_cached_block_events(
                        request,
                        len(group_blocks),
                        manager.block_size,
                        group_idx,
                    )
            return

        # Hits contain a contiguous suffix per group. Use the same bounds as
        # lookup to skip null padding without scanning the reused blocks.
        first_block = [0] * len(computed_blocks)
        for group in self.limited_context_groups:
            first, _ = group.get_required_context_block_range(
                num_computed_tokens, request.num_tokens
            )
            for gid in group.group_ids:
                first_block[gid] = first

        for group_idx, blocks in enumerate(computed_blocks):
            first = first_block[group_idx]
            if first >= len(blocks):
                continue
            manager = self.single_type_managers[group_idx]
            pool = manager.block_pool
            num_full, tail = divmod(num_computed_tokens, manager.block_size)
            pool.emit_cached_block_events(
                request,
                num_full - first,
                manager.block_size,
                group_idx,
                start_block=first,
            )
            if tail:
                idx = num_computed_tokens // pool.hash_block_size - 1
                # A complete block may cover the tail without a partial hash.
                if pool.get_cached_block(request.block_hashes[idx], [group_idx]):
                    pool.emit_cached_block_events(
                        request, 1, pool.hash_block_size, group_idx, start_block=idx
                    )

    def reset_prefix_cache(self) -> bool:
        """Reset each manager's pool once."""
        pools = dict.fromkeys(
            manager.block_pool for manager in self.single_type_managers
        )
        if not all([pool.reset_prefix_cache() for pool in pools]):
            return False
        if self.block_pool.use_legacy_cache:
            for manager in self.single_type_managers:
                manager.reset_prefix_cache()
        return True

    def _cache_prefix_on_free(self, request: Request) -> None:
        self._snapshot_cursor.pop(request.request_id, None)
        if not self.block_pool.enable_caching:
            return
        if self.retention_interval is None and not self.block_pool.max_snapshot_tokens:
            return

        processed = min(
            request.num_computed_tokens - request.num_in_flight_tokens,
            len(request.block_hashes) * self.hash_block_size,
        )
        if self.retention_interval is not None:
            # Save the last complete window before releasing its blocks.
            boundary = round_down(processed, self.scheduler_block_size)
            if boundary > request.num_prompt_tokens:
                self._cache_window(request, boundary)

        # Only count completed requests that extended the shared prefix.
        if self.snapshot_cache is not None and request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        ):
            prompt = min(request.num_prompt_tokens, processed)
            pos = round_down(prompt, self._cache_hit_alignment_tokens)
            if pos > request.shared_prefix_boundary:
                self.snapshot_cache.finish_request(
                    request.block_hashes[pos // self.hash_block_size - 1]
                )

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
        if not self.block_pool.use_legacy_cache:
            self._cache_prefix_on_free(request)
        tables = []
        for manager in self.single_type_managers:
            if self.block_pool.use_legacy_cache:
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

    def _find_snapshot_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        cache = self.snapshot_cache
        assert cache is not None
        alignment = self._cache_hit_alignment_tokens
        end = round_down(
            min(max_cache_hit_length, len(block_hashes) * self.hash_block_size),
            alignment,
        )
        blocks: list[list[KVCacheBlock]] = [[] for _ in self.single_type_managers]
        limit = end
        if cache.optional_context_groups and cache.nodes:
            # Shortening a hit only shrinks the required context, so each
            # group can narrow the search without revisiting earlier ones.
            limit = min(end, cache.max_tokens)
            for group in cache.optional_context_groups:
                limit = lookup_limited_context(
                    group,
                    self.block_pool,
                    block_hashes,
                    0,
                    limit,
                    alignment,
                    num_request_tokens,
                    blocks,
                )
        key = cache.find_snapshot(block_hashes, limit, alignment)
        node = cache.nodes[key] if key is not None else None
        indexed = node.num_tokens if node else 0
        shared = indexed
        full = self.full_context_groups
        group = full[0] if full else None
        if (
            indexed < end
            and group is not None
            and self.limited_context_groups
            and not group.manager_cls.retains_longer_hit
        ):
            # A longer shared prefix tells prefill where to save state.
            shared = find_shared_prefix(
                group, self.block_pool, block_hashes, indexed, end, alignment
            )
            boundary = min(shared, limit)
            if boundary > indexed and self.retention_interval is not None:
                # A sibling may branch inside a retained window. Borrow its
                # blocks for this lookup without inserting another snapshot.
                node = self._build_snapshot(block_hashes, boundary, key) or node

        hit = cache.get_snapshot_blocks(node, blocks, self.block_pool.null_block)
        for _, size, gids in cache.optional_context_groups:
            for gid in gids:
                del blocks[gid][hit // size :]
        return tuple(blocks), hit, shared - hit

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

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        return tuple([] for _ in self.single_type_managers), 0, 0


class UnitaryKVCacheCoordinator(KVCacheCoordinator):
    """KV cache coordinator for models with only one KV cache group. This is the
    case for models with only one KV cache type, e.g., all attention layers use
    full attention or all attention layers use sliding window attention.
    """

    def find_longest_cache_hit(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        if self.snapshot_cache is not None:
            return self._find_snapshot_hit(
                block_hashes, max_cache_hit_length, num_request_tokens
            )

        hit_blocks, hit_length = self.single_type_managers[0].find_longest_cache_hit(
            block_hashes=block_hashes,
            max_length=max_cache_hit_length,
            kv_cache_group_ids=[0],
            block_pool=self.block_pool,
            block_size=self.kv_cache_config.kv_cache_groups[0].block_size,
            manager_config=self.kv_cache_config.kv_cache_groups[0].manager_config,
            alignment_tokens=self.group_block_sizes[0],
            dcp_world_size=self.single_type_managers[0].dcp_world_size,
            num_request_tokens=num_request_tokens,
        )
        # Single group: nothing "uncached common" -- no other group to lag it.
        return hit_blocks, hit_length, 0


class HybridKVCacheCoordinator(KVCacheCoordinator):
    """KV cache coordinator for hybrid models with multiple KV cache types, and
    thus multiple kv cache groups.
    """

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
        if self.snapshot_cache is not None:
            return self._find_snapshot_hit(
                block_hashes, max_cache_hit_length, num_request_tokens
            )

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
        if self.snapshot_cache is not None:
            return self._find_snapshot_hits_per_group(
                block_hashes, max_cache_hit_length, num_request_tokens
            )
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

    def _find_snapshot_hits_per_group(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int,
    ) -> tuple[tuple[list[KVCacheBlock], ...], tuple[int, ...]]:
        """Find how much of each group a connector can skip transferring.

        All groups can reuse the matching snapshot. Beyond it, keep each
        group's longest hit so the connector can supply missing state.
        The longest of these hits may be unsafe to resume from locally.

        Returns:
            Blocks and hit lengths in tokens, both indexed by KV cache group
            ID. Groups that opt out of prefix caching have no blocks and a
            hit length of zero.

        """
        cache = self.snapshot_cache
        assert cache is not None
        alignment = self._cache_hit_alignment_tokens
        end = round_down(
            min(max_cache_hit_length, len(block_hashes) * self.hash_block_size),
            alignment,
        )
        managers = self.single_type_managers
        blocks: list[list[KVCacheBlock]] = [[] for _ in managers]
        key = cache.find_snapshot(block_hashes, end, alignment)
        node = cache.nodes[key] if key is not None else None
        start = cache.get_snapshot_blocks(node, blocks, self.block_pool.null_block)
        hit_lengths = [0] * len(managers)
        for group in self.full_context_groups:
            pool = managers[group.group_ids[0]].block_pool
            hit = extend_full_context_hit(
                group, pool, block_hashes, start, end, alignment, blocks
            )
            for gid in group.group_ids:
                hit_lengths[gid] = hit
        for group in self.limited_context_groups:
            hit = lookup_limited_context(
                group,
                managers[group.group_ids[0]].block_pool,
                block_hashes,
                0 if group.manager_cls.can_refill_context else start,
                end,
                alignment,
                num_request_tokens,
                blocks,
            )
            for gid in group.group_ids:
                hit_lengths[gid] = hit
        return tuple(blocks), tuple(hit_lengths)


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
    index_snapshots: bool = False,
    enable_snapshot_cache: bool = True,
) -> KVCacheCoordinator:
    groups = kv_cache_config.kv_cache_groups
    coordinator_cls: type[KVCacheCoordinator]
    if enable_snapshot_cache and not any(
        g.prefix_cacheable and not issubclass(g.manager_cls, CrossAttentionManager)
        for g in groups
    ):
        enable_caching = False
    if not enable_caching:
        coordinator_cls = KVCacheCoordinatorNoPrefixCache
    elif len(groups) == 1:
        coordinator_cls = UnitaryKVCacheCoordinator
        # A single sliding window is already indexed by its blocks.
        if issubclass(groups[0].manager_cls, SlidingWindowManager):
            index_snapshots = False
    else:
        coordinator_cls = HybridKVCacheCoordinator
    return coordinator_cls(
        kv_cache_config,
        max_model_len,
        max_in_flight_tokens,
        enable_caching,
        enable_kv_cache_events,
        dcp_world_size=dcp_world_size,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        metrics_collector=metrics_collector,
        # External stores use block hashes directly.
        index_snapshots=enable_caching and enable_snapshot_cache and index_snapshots,
        enable_snapshot_cache=enable_snapshot_cache,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        allow_partial_hash_hits=allow_partial_hash_hits,
    )
