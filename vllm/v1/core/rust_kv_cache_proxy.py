# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compatibility proxies and facades for `RustKVCacheManager`.

Isolates legacy `BlockPool`, `KVCacheCoordinator`, and `KVCacheBlock` object
views needed by unmodified tests and legacy pool-only KV connectors so the core
`rust_kv_cache_manager.py` module stays focused on the top-level contract.

TODO: Migrate remaining external/legacy `BlockPool` and `coordinator` callers
(e.g. `LMCacheMPConnector`'s `bind_block_pool(kv_cache_manager.block_pool)`,
legacy `bind_gpu_block_pool` callers, `ForwardAnchoredSends.arm`'s
`coordinator.single_type_managers` access, and internal-access tests) onto
top-level `KVCacheManager` APIs so this compatibility module can be removed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, overload

from vllm.distributed.kv_events import MEDIUM_GPU, BlockStored, KVCacheEvent
from vllm.multimodal.utils import get_mm_features_in_window
from vllm.v1.core.kv_cache_metrics import KVCacheMetricsCollector
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    ExternalBlockHash,
    KVCacheBlock,
    generate_block_hash_extra_keys,
    generate_lookahead_block_hash_extra_keys,
    make_block_hash_with_group_id,
    maybe_convert_block_hash,
    resolve_block_hashes,
    to_event_extra_keys,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.request import Request

if TYPE_CHECKING:
    from vllm._rust_kv_cache import KVCacheManagerCore as _NativeKVCacheManagerCore
    from vllm._rust_kv_cache import NativeBlockView as _NativeBlockView
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager


class _BlockIdSequence(Sequence[KVCacheBlock]):
    """Lazily expose raw block IDs through the legacy block-object interface."""

    def __init__(
        self,
        block_ids: Sequence[int],
        block_lookup: Sequence[KVCacheBlock] | None = None,
    ) -> None:
        self.block_ids = block_ids
        self._block_lookup = block_lookup

    @overload
    def __getitem__(self, index: int) -> KVCacheBlock: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[KVCacheBlock]: ...

    def __getitem__(self, index: int | slice) -> KVCacheBlock | Sequence[KVCacheBlock]:
        if isinstance(index, slice):
            return _BlockIdSequence(self.block_ids[index], self._block_lookup)
        block_id = int(self.block_ids[index])
        if self._block_lookup is not None:
            return self._block_lookup[block_id]
        return KVCacheBlock(block_id, is_null=block_id == 0)

    def __len__(self) -> int:
        return len(self.block_ids)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, _BlockIdSequence):
            return len(self.block_ids) == len(other.block_ids) and all(
                int(a) == int(b) for a, b in zip(self.block_ids, other.block_ids)
            )
        if isinstance(other, Sequence):
            return len(self) == len(other) and all(a == b for a, b in zip(self, other))
        return NotImplemented


class _LiveGroupBlockSequence(Sequence[KVCacheBlock]):
    """Live per-group block sequence bound to a single request generation."""

    def __init__(
        self,
        core: _NativeKVCacheManagerCore,
        request_id: str,
        generation: int,
        group_id: int,
        block_lookup: Sequence[KVCacheBlock],
    ) -> None:
        self._core = core
        self._request_id = request_id
        self._generation = generation
        self._group_id = group_id
        self._block_lookup = block_lookup
        self._cached_version = -1
        self._cached_ids: list[int] = []

    def _ids(self) -> list[int]:
        ver = self._core.block_table_version
        if ver != self._cached_version:
            self._cached_ids = (
                self._core.get_group_block_ids(
                    self._request_id, self._group_id, self._generation
                )
                or []
            )
            self._cached_version = ver
        return self._cached_ids

    @overload
    def __getitem__(self, index: int) -> KVCacheBlock: ...

    @overload
    def __getitem__(self, index: slice) -> Sequence[KVCacheBlock]: ...

    def __getitem__(self, index: int | slice) -> KVCacheBlock | Sequence[KVCacheBlock]:
        ids = self._ids()
        if isinstance(index, slice):
            return _BlockIdSequence(ids[index], self._block_lookup)
        return self._block_lookup[ids[index]]

    def __iter__(self) -> Iterator[KVCacheBlock]:
        lookup = self._block_lookup
        for bid in self._ids():
            yield lookup[bid]

    def __len__(self) -> int:
        return len(self._ids())


class _ReqToBlocksProxy:
    """Lazy mapping proxy exposing a group's per-request block table."""

    def __init__(self, manager: RustKVCacheManager, group_id: int) -> None:
        self._manager = manager
        self._group_id = group_id

    def get(self, request_id: str, default: Any = None) -> Sequence[KVCacheBlock] | Any:
        block_ids = self._manager._core.get_group_block_ids(request_id, self._group_id)
        if block_ids is None:
            return default
        return _BlockIdSequence(block_ids, self._manager.block_pool.blocks)

    def __getitem__(self, request_id: str) -> Sequence[KVCacheBlock]:
        block_ids = self._manager._core.get_group_block_ids(request_id, self._group_id)
        if block_ids is None:
            return ()
        return _BlockIdSequence(block_ids, self._manager.block_pool.blocks)

    def __contains__(self, request_id: object) -> bool:
        return isinstance(request_id, str) and self._manager._core.has_request(
            request_id
        )

    def __len__(self) -> int:
        return self._manager._core.num_requests()

    def __iter__(self) -> Iterator[str]:
        return iter(self._manager._core.request_ids())

    def keys(self) -> list[str]:
        return self._manager._core.request_ids()

    def values(self) -> list[Sequence[KVCacheBlock]]:
        return [self[rid] for rid in self._manager._core.request_ids()]

    def items(self) -> list[tuple[str, Sequence[KVCacheBlock]]]:
        return [(rid, self[rid]) for rid in self._manager._core.request_ids()]


class _NumCachedBlockProxy:
    """Lazy mapping proxy exposing a group's per-request cached block counts."""

    def __init__(self, manager: RustKVCacheManager, group_id: int) -> None:
        self._manager = manager
        self._group_id = group_id

    def get(self, request_id: str, default: Any = None) -> int | Any:
        count = self._manager._core.get_num_cached_blocks(request_id, self._group_id)
        return default if count is None else count

    def __getitem__(self, request_id: str) -> int:
        count = self._manager._core.get_num_cached_blocks(request_id, self._group_id)
        if count is None:
            raise KeyError(request_id)
        return count

    def __contains__(self, request_id: object) -> bool:
        return (
            isinstance(request_id, str)
            and self._manager._core.get_num_cached_blocks(request_id, self._group_id)
            is not None
        )

    def __len__(self) -> int:
        return self._manager._core.num_cached_entries(self._group_id)


class _FreeBlockQueueProxy:
    def __init__(self, manager: RustKVCacheManager) -> None:
        self._manager = manager

    @property
    def num_free_blocks(self) -> int:
        return self._manager._core.num_free_blocks

    def get_all_free_blocks(self) -> list[KVCacheBlock]:
        blocks = self._manager.block_pool.blocks
        return [blocks[bid] for bid in self._manager._core.free_queue_block_ids()]

    def iter_blocks_after(self, cursor: KVCacheBlock | None) -> Iterator[KVCacheBlock]:
        core = self._manager._core
        blocks = self._manager.block_pool.blocks
        curr = core.next_free_block_id(None if cursor is None else cursor.block_id)
        while curr is not None:
            yield blocks[curr]
            curr = core.next_free_block_id(curr)


class _SecondaryBlockHashesProxy:
    """Read-only mapping view over secondary prefix hashes per block ID."""

    def __init__(self, core: _NativeKVCacheManagerCore) -> None:
        self._core = core

    def get(
        self, block_id: int, default: Any = None
    ) -> set[BlockHashWithGroupId] | Any:
        raw_keys = self._core.get_secondary_block_hashes(block_id)
        if not raw_keys:
            return default
        return {
            make_block_hash_with_group_id(BlockHash(raw_hash), group_id)
            for group_id, raw_hash in raw_keys
        }

    def __getitem__(self, block_id: int) -> set[BlockHashWithGroupId]:
        hashes = self.get(block_id)
        if hashes is None:
            raise KeyError(block_id)
        return hashes

    def __contains__(self, block_id: object) -> bool:
        return isinstance(block_id, int) and bool(
            self._core.get_secondary_block_hashes(block_id)
        )


class _GroupDescriptor:
    """Read-only group metadata exposed on `_CoordinatorFacade.single_type_managers`."""

    def __init__(
        self,
        *,
        manager: RustKVCacheManager,
        group: KVCacheGroup,
        group_id: int,
        effective_block_size: int,
        group_dcp_world_size: int,
        cache_hit_alignment_tokens: int,
        prefix_caching: bool = False,
    ) -> None:
        self._manager = manager
        self.manager_config = group.manager_config
        self.block_size = effective_block_size
        self.dcp_world_size = group_dcp_world_size
        self.kv_cache_group_id = group_id
        self.enable_caching = manager.enable_caching
        self.cache_hit_alignment_tokens = cache_hit_alignment_tokens
        self.block_pool = manager.block_pool
        self._null_block = manager.block_pool.null_block
        self.retains_longer_hit = False
        self.req_to_blocks = _ReqToBlocksProxy(manager, group_id)
        self.num_cached_block = _NumCachedBlockProxy(manager, group_id)
        if group.manager_cls is MambaManager:
            self.prefix_caching = prefix_caching

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        return self._manager._core.get_num_skipped_tokens(
            self.kv_cache_group_id, num_computed_tokens
        )


class _NativeKVCacheBlock(KVCacheBlock):
    """Read-only live view over a Rust block slot, allocated lazily when inspected."""

    __slots__ = ("_core",)

    def __init__(self, core: _NativeKVCacheManagerCore, block_id: int) -> None:
        self.block_id = block_id
        self.pool = None
        self.prev_free_block = None
        self.next_free_block = None
        self.is_null = block_id == 0
        self._core = core

    @property  # type: ignore[misc]
    def ref_cnt(self) -> int:
        return self._core.get_block_metadata(self.block_id)[0]

    @ref_cnt.setter
    def ref_cnt(self, _value: int) -> None:
        raise AttributeError("Rust-backed KVCacheBlock.ref_cnt is read-only")

    @property  # type: ignore[misc]
    def block_hash(self) -> BlockHashWithGroupId | None:
        key = self._core.get_block_metadata(self.block_id)[1]
        if key is None:
            return None
        group_id, raw_hash = key
        return make_block_hash_with_group_id(BlockHash(raw_hash), group_id)

    @block_hash.setter
    def block_hash(self, _value: BlockHashWithGroupId | None) -> None:
        raise AttributeError("Rust-backed KVCacheBlock.block_hash is read-only")

    @property  # type: ignore[misc]
    def block_hash_num_tokens(self) -> int | None:
        num_tokens = self._core.get_block_metadata(self.block_id)[2]
        return num_tokens if num_tokens > 0 else None

    @block_hash_num_tokens.setter
    def block_hash_num_tokens(self, _value: int | None) -> None:
        raise AttributeError(
            "Rust-backed KVCacheBlock.block_hash_num_tokens is read-only"
        )


class _LazyBlockList(Sequence[KVCacheBlock]):
    """Lazy indexable view mimicking `BlockPool.blocks` without pre-allocating."""

    def __init__(self, core: _NativeKVCacheManagerCore, num_blocks: int) -> None:
        self._core = core
        self._num_blocks = num_blocks
        self._cache: dict[int, KVCacheBlock] = {0: _NativeKVCacheBlock(core, 0)}

    def __len__(self) -> int:
        return self._num_blocks

    @overload
    def __getitem__(self, index: int) -> KVCacheBlock: ...

    @overload
    def __getitem__(self, index: slice) -> list[KVCacheBlock]: ...

    def __getitem__(self, index: int | slice) -> KVCacheBlock | list[KVCacheBlock]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._num_blocks))]
        if index < 0:
            index += self._num_blocks
        if not (0 <= index < self._num_blocks):
            raise IndexError(index)
        block = self._cache.get(index)
        if block is None:
            block = _NativeKVCacheBlock(self._core, index)
            self._cache[index] = block
        return block


class _CoordinatorFacade:
    def __init__(
        self,
        manager: RustKVCacheManager,
        kv_cache_groups: Sequence[KVCacheGroup],
        effective_block_sizes: Sequence[int],
        group_dcp_world_sizes: Sequence[int],
        cache_hit_alignment_tokens: int,
        enable_partial_hash_hits: bool,
        retention_interval: int | None,
    ) -> None:
        self._manager = manager
        self.kv_cache_config = manager.kv_cache_config
        self.scheduler_block_size = manager.block_size
        self.enable_partial_hash_hits = enable_partial_hash_hits
        self.retention_interval = retention_interval
        self.group_block_sizes = tuple(effective_block_sizes)
        self.block_pool = manager.block_pool
        self.full_attention_group_id: int | None = manager._core.full_attention_group_id
        self.single_type_managers: tuple[_GroupDescriptor, ...] = tuple(
            _GroupDescriptor(
                manager=manager,
                group=group,
                group_id=idx,
                effective_block_size=eff_bs,
                group_dcp_world_size=group_dcp,
                cache_hit_alignment_tokens=cache_hit_alignment_tokens,
                prefix_caching=(
                    isinstance(group.manager_config.params, MambaManager.Params)
                    and group.manager_config.params.enable_prefix_caching
                ),
            )
            for idx, (group, eff_bs, group_dcp) in enumerate(
                zip(
                    kv_cache_groups,
                    effective_block_sizes,
                    group_dcp_world_sizes,
                    strict=True,
                )
            )
        )

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: tuple[Iterable[KVCacheBlock], ...],
        num_encoder_tokens: int = 0,
        total_computed_tokens: int = 0,
        num_local_computed_tokens: int = 0,
        num_tokens_main_model: int | None = None,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
        num_prompt_tokens: int | None = None,
        reachable_boundaries: Sequence[int] = (),
        **_: Any,
    ) -> int:
        return self._manager._core.get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            num_tokens if num_tokens_main_model is None else num_tokens_main_model,
            num_encoder_tokens,
            total_computed_tokens,
            num_local_computed_tokens,
            tuple(
                [block.block_id for block in blocks] for blocks in new_computed_blocks
            ),
            prefill_end,
            num_prompt_tokens,
            apply_admission_cap,
            list(reachable_boundaries) if reachable_boundaries else None,
        )

    def _materialize_view(
        self, view: _NativeBlockView
    ) -> tuple[list[KVCacheBlock], ...]:
        blocks = self._manager.block_pool.blocks
        return tuple(
            [blocks[bid] for bid in group_ids] for group_ids in view.to_lists()
        )

    def find_longest_cache_hit(
        self,
        block_hashes: Sequence[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        view, hit_length, num_uncached = self._manager._core.match_prefix(
            block_hashes, max_cache_hit_length, num_request_tokens
        )
        return self._materialize_view(view), hit_length, num_uncached

    def find_longest_cache_hit_per_group(
        self,
        block_hashes: Sequence[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], tuple[int, ...]]:
        view, hit_lengths = self._manager._core.match_prefix_per_group(
            block_hashes, max_cache_hit_length, num_request_tokens
        )
        return self._materialize_view(view), tuple(hit_lengths)


class _BlockPoolFacade:
    def __init__(
        self,
        manager: RustKVCacheManager,
        num_gpu_blocks: int,
        hash_block_size: int,
        num_hash_lookahead_tokens: int,
        enable_caching: bool,
        enable_kv_cache_events: bool,
        metrics_collector: KVCacheMetricsCollector | None,
    ) -> None:
        self._manager = manager
        self.num_gpu_blocks = num_gpu_blocks
        self.hash_block_size = hash_block_size
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        self.enable_caching = enable_caching
        self.enable_kv_cache_events = enable_kv_cache_events
        self.kv_event_queue: list[KVCacheEvent] = []
        self.metrics_collector = metrics_collector
        self.medium = MEDIUM_GPU
        self.blocks = _LazyBlockList(manager._core, num_gpu_blocks)
        self.null_block = self.blocks[0]
        self.free_block_queue = _FreeBlockQueueProxy(manager)
        self.cached_block_hashes_by_block = _SecondaryBlockHashesProxy(manager._core)
        self._reuse_watchers: dict[int, Callable[[KVCacheBlock], None]] = {}

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        block_ids = self._manager._core.allocate_raw_blocks(num_blocks)
        if self._manager._has_post_hooks:
            self._manager._flush_post_hooks()
        return [self.blocks[bid] for bid in block_ids]

    def get_num_free_blocks(self) -> int:
        return self._manager._core.num_free_blocks

    def get_num_uncached_free_blocks(self, limit: int) -> int:
        return self._manager._core.num_uncached_free_blocks(limit)

    def get_usage(self) -> float:
        return self._manager._core.usage

    def get_cached_block(
        self, block_hash: BlockHash, kv_cache_group_ids: list[int]
    ) -> list[KVCacheBlock] | None:
        block_ids = self._manager._core.get_cached_block(block_hash, kv_cache_group_ids)
        if block_ids is None:
            return None
        return [self.blocks[bid] for bid in block_ids]

    def is_block_unmaterialized(self, block: KVCacheBlock) -> bool:
        return self._manager._core.is_block_unmaterialized(block.block_id)

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        block_ids = [block.block_id for block in blocks if not block.is_null]
        if block_ids:
            self._manager._core.touch_block_ids(block_ids)
            self._manager._flush_post_hooks()

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        block_ids = [block.block_id for block in ordered_blocks if not block.is_null]
        if block_ids:
            self._manager._core.free_block_ids(block_ids)

    def unpin_blocks(
        self,
        blocks: Iterable[KVCacheBlock],
        on_reuse: Callable[[KVCacheBlock], None],
    ) -> None:
        block_ids: list[int] = []
        for block in blocks:
            assert not block.is_null
            block_ids.append(block.block_id)
            self._reuse_watchers[block.block_id] = on_reuse
        if block_ids:
            self._manager._has_post_hooks = True
            self._manager._core.unpin_block_ids(block_ids)

    def deprioritize_blocks(self, blocks: Iterable[KVCacheBlock]) -> None:
        block_ids = [block.block_id for block in blocks if not block.is_null]
        if block_ids:
            self._manager._core.deprioritize_block_ids(block_ids)

    def evict_blocks(self, block_ids: set[int]) -> None:
        self._manager.evict_blocks(block_ids)

    def reset_prefix_cache(self) -> bool:
        return self._manager.reset_prefix_cache()

    def _generate_event_extra_keys(
        self, request: Request, start: int, end: int, start_mm_idx: int
    ) -> tuple[tuple[Any, ...] | None, int]:
        if self.num_hash_lookahead_tokens:
            return generate_lookahead_block_hash_extra_keys(
                request, start, end, end + self.num_hash_lookahead_tokens, start_mm_idx
            )
        return generate_block_hash_extra_keys(request, start, end, start_mm_idx)

    def _get_lookahead_token_ids(self, request: Request, block_end: int) -> list[int]:
        return request.all_token_ids[
            block_end : block_end + self.num_hash_lookahead_tokens
        ]

    def _build_block_stored_event(
        self,
        request: Request,
        *,
        block_hashes: list[ExternalBlockHash],
        parent_block_hash: ExternalBlockHash | None,
        start_token_idx: int,
        end_token_idx: int,
        block_size: int,
        kv_cache_group_id: int,
        extra_keys_list: list[tuple[Any, ...] | None],
        lookahead_token_ids: list[list[int]] | None,
    ) -> BlockStored:
        return BlockStored(
            block_hashes=block_hashes,
            parent_block_hash=parent_block_hash,
            token_ids=request.all_token_ids[start_token_idx:end_token_idx],
            block_size=block_size,
            lora_id=request.lora_request.adapter_id if request.lora_request else None,
            medium=self.medium,
            lora_name=request.lora_request.name if request.lora_request else None,
            extra_keys=to_event_extra_keys(extra_keys_list),
            group_idx=kv_cache_group_id,
            session_id=request.session_id,
            lookahead_token_ids=lookahead_token_ids,
        )

    def _append_full_stored_event(
        self,
        request: Request,
        group_id: int,
        block_size: int,
        num_cached_blocks: int,
        num_full_blocks: int,
        stored_indices: Sequence[int],
    ) -> None:
        block_hashes = resolve_block_hashes(
            request.block_hashes, self.hash_block_size, block_size
        )
        parent_block_hash = (
            maybe_convert_block_hash(block_hashes[num_cached_blocks - 1])
            if num_cached_blocks > 0
            else None
        )
        new_hashes: list[ExternalBlockHash] = []
        extra_keys_list: list[tuple[Any, ...] | None] = []
        lookahead_token_ids: list[list[int]] | None = (
            [] if self.num_hash_lookahead_tokens else None
        )
        curr_mm_idx = 0
        for idx in stored_indices:
            new_hashes.append(maybe_convert_block_hash(block_hashes[idx]))
            block_start = idx * block_size
            block_end = block_start + block_size
            extra_keys, curr_mm_idx = self._generate_event_extra_keys(
                request, block_start, block_end, curr_mm_idx
            )
            extra_keys_list.append(extra_keys)
            if lookahead_token_ids is not None:
                lookahead_token_ids.append(
                    self._get_lookahead_token_ids(request, block_end)
                )
        self.kv_event_queue.append(
            self._build_block_stored_event(
                request,
                block_hashes=new_hashes,
                parent_block_hash=parent_block_hash,
                start_token_idx=num_cached_blocks * block_size,
                end_token_idx=num_full_blocks * block_size,
                block_size=block_size,
                kv_cache_group_id=group_id,
                extra_keys_list=extra_keys_list,
                lookahead_token_ids=lookahead_token_ids,
            )
        )

    def _append_partial_stored_event(
        self, request: Request, group_id: int, num_tokens: int
    ) -> None:
        num_hash_blocks = num_tokens // self.hash_block_size
        block_hash = request.block_hashes[num_hash_blocks - 1]
        parent_block_hash = (
            maybe_convert_block_hash(request.block_hashes[num_hash_blocks - 2])
            if num_hash_blocks > 1
            else None
        )
        block_start = (num_hash_blocks - 1) * self.hash_block_size
        block_end = num_tokens
        curr_mm_idx = 0
        mm_features = request.mm_features
        if block_start > 0 and mm_features:
            last_mm_pos = mm_features[-1].mm_position
            if last_mm_pos.offset + last_mm_pos.length > block_start:
                curr_mm_idx, _ = get_mm_features_in_window(
                    mm_features, block_start, block_end
                )
        extra_keys, _ = self._generate_event_extra_keys(
            request, block_start, block_end, curr_mm_idx
        )
        self.kv_event_queue.append(
            self._build_block_stored_event(
                request,
                block_hashes=[maybe_convert_block_hash(block_hash)],
                parent_block_hash=parent_block_hash,
                start_token_idx=block_start,
                end_token_idx=block_end,
                block_size=block_end - block_start,
                kv_cache_group_id=group_id,
                extra_keys_list=[extra_keys],
                lookahead_token_ids=(
                    [self._get_lookahead_token_ids(request, block_end)]
                    if self.num_hash_lookahead_tokens
                    else None
                ),
            )
        )

    def emit_cached_block_events(
        self,
        request: Request,
        num_cached_blocks: int,
        block_size: int,
        kv_cache_group_id: int,
    ) -> None:
        if not self.enable_kv_cache_events or num_cached_blocks == 0:
            return
        self._append_full_stored_event(
            request,
            group_id=kv_cache_group_id,
            block_size=block_size,
            num_cached_blocks=0,
            num_full_blocks=num_cached_blocks,
            stored_indices=range(num_cached_blocks),
        )

    def take_events(self) -> list[KVCacheEvent]:
        if not self.enable_kv_cache_events:
            return []
        events = self.kv_event_queue
        self.kv_event_queue = []
        return events

    def _notify_triggered_reuse(self) -> None:
        if not self._reuse_watchers:
            return
        for bid in self._manager._core.take_triggered_reuse_ids():
            watcher = self._reuse_watchers.pop(bid, None)
            if watcher is not None:
                watcher(self.blocks[bid])
