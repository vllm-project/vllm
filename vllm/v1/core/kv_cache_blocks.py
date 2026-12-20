# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools
from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, overload

from vllm.v1.core.kv_cache_utils import KVCacheBlock, trim_null_head

if TYPE_CHECKING:
    from vllm.v1.core.snapshot import Snapshot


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


@dataclass
class SnapshotHit(KVCacheBlocks):
    """A borrowed prefix. Contiguous FA blocks need no explicit snapshot node.

    A connector can shorten the hit before allocation acquires the blocks.
    """

    snapshot: "Snapshot | None"
    num_tokens: int
    extra: int = 0
    # Legacy block lookups may already have emitted a full reuse report.
    reported: bool = False
