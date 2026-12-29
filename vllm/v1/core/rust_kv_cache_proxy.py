# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Live block views and compatibility adapters for legacy KV connectors."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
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
        self.blocks = _LazyBlockList(manager._core, manager.kv_cache_config.num_blocks)

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        self._manager.touch_block_ids(b.block_id for b in blocks if not b.is_null)

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        self._manager.free_blocks(ordered_blocks)
