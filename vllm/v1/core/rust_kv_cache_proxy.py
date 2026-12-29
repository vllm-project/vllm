# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live block views and compatibility adapters for legacy KV connectors."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, overload

from vllm.v1.core.block_pool import BlockPoolEvents
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    make_block_hash_with_group_id,
)

if TYPE_CHECKING:
    from vllm._rust_kv_cache import KVCacheManagerCore as _NativeKVCacheManagerCore
    from vllm.v1.core.rust_kv_cache_manager import RustKVCacheManager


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
            return [self._block_lookup[bid] for bid in ids[index]]
        return self._block_lookup[ids[index]]

    def __iter__(self) -> Iterator[KVCacheBlock]:
        lookup = self._block_lookup
        for bid in self._ids():
            yield lookup[bid]

    def __len__(self) -> int:
        return len(self._ids())


class _FreeBlockQueueProxy:
    def __init__(self, manager: RustKVCacheManager) -> None:
        self._manager = manager

    def iter_blocks_after(self, cursor: KVCacheBlock | None) -> Iterator[KVCacheBlock]:
        core = self._manager._core
        blocks = self._manager.block_pool.blocks
        curr = core.next_free_block_id(None if cursor is None else cursor.block_id)
        while curr is not None:
            yield blocks[curr]
            curr = core.next_free_block_id(curr)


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
        self._cache: dict[int, KVCacheBlock] = {}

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


class _BlockPoolFacade(BlockPoolEvents):
    def __init__(self, manager: RustKVCacheManager) -> None:
        super().__init__(
            manager.hash_block_size,
            manager.num_hash_lookahead_tokens,
            manager.enable_kv_cache_events,
        )
        self._manager = manager
        self.num_gpu_blocks = manager.kv_cache_config.num_blocks
        self.blocks = _LazyBlockList(manager._core, self.num_gpu_blocks)
        self.null_block = self.blocks[0]
        self.free_block_queue = _FreeBlockQueueProxy(manager)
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

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        self._manager.touch_block_ids(b.block_id for b in blocks if not b.is_null)

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        self._manager.free_blocks(ordered_blocks)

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

    def _notify_triggered_reuse(self) -> None:
        if not self._reuse_watchers:
            return
        for bid in self._manager._core.take_triggered_reuse_ids():
            watcher = self._reuse_watchers.pop(bid, None)
            if watcher is not None:
                watcher(self.blocks[bid])
