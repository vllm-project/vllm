# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Choose eviction order for cached decode blocks."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice, takewhile

import numpy as np

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock

from .session import make_peer_key
from .stats import PeerL1Stats


@dataclass(slots=True)
class _Idle:
    block: KVCacheBlock
    block_hash: bytes
    peer_key: bytes


class DecodeCacheOrder:
    """The scheduler moves free decode blocks towards eviction when a prefill peer has
    another copy.
    """

    def __init__(
        self,
        pool: BlockPool,
        query: Callable[[list[bytes]], np.ndarray | None],
        stats: PeerL1Stats,
        num_scan_blocks: int,
    ):
        self.pool, self.query, self.stats = pool, query, stats
        self.num_scan_blocks = num_scan_blocks
        self._under_pressure = False
        self._idle: dict[int, _Idle] = {}
        self._candidates: OrderedDict[int, _Idle] = OrderedDict()

    def forget(self, block: KVCacheBlock) -> None:
        self._candidates.pop(block.block_id, None)
        self._idle.pop(block.block_id, None)

    def on_reuse(self, block: KVCacheBlock) -> None:
        self.forget(block)

    def _has_spare_blocks(self) -> bool:
        leading = islice(
            self.pool.free_block_queue.iter_blocks_after(None), self.num_scan_blocks
        )
        empty = sum(1 for _ in takewhile(lambda b: b.block_hash is None, leading))
        return empty >= self.num_scan_blocks

    def classify(self, blocks: list[KVCacheBlock]) -> list[bool]:
        # block freed within this step can restore empty headroom. Recheck
        # before moving cached blocks ahead of those empty blocks.
        if self._under_pressure and self._has_spare_blocks():
            self._under_pressure = False
        if not self._under_pressure:
            return [False] * len(blocks)
        block_hashes, peer_keys = [], []
        for block in blocks:
            assert block.block_hash is not None
            block_hashes.append(block.block_hash)
            previous = self._idle.get(block.block_id)
            peer_keys.append(
                previous.peer_key
                if previous is not None and previous.block_hash == block.block_hash
                else make_peer_key(block.block_hash)
            )
        has_prefill_copy = self.query(peer_keys)
        if has_prefill_copy is None:
            flags = [False] * len(blocks)
        else:
            flags = [bool(value) for value in has_prefill_copy]
        for block, block_hash, redundant, peer_key in zip(
            blocks, block_hashes, flags, peer_keys, strict=True
        ):
            self.forget(block)
            entry = _Idle(block, block_hash, peer_key)
            self._idle[block.block_id] = entry
            if redundant:
                self._candidates[block.block_id] = entry
        for block, redundant in zip(reversed(blocks), reversed(flags), strict=True):
            if redundant:
                self._candidates.move_to_end(block.block_id, last=False)
        self.stats.inc("decode_order_blocks", action="front", value=sum(flags))
        return flags

    def scan(self) -> None:
        """Move free candidates to the tail when their prefill copy disappears."""
        queue = self.pool.free_block_queue
        batch = list(islice(self._candidates.values(), self.num_scan_blocks))
        has_prefill_copy = (
            self.query([entry.peer_key for entry in batch]) if batch else []
        )
        self.stats.inc("decode_order_blocks", action="scanned", value=len(batch))
        if has_prefill_copy is None:
            return
        for entry, present in zip(batch, has_prefill_copy, strict=True):
            block = entry.block
            # A block can be reused and freed again under the same block ID.
            # Only the exact record from this free period may move it.
            if self._idle.get(block.block_id) is not entry:
                continue
            if (
                block.ref_cnt
                or block.next_free_block is None
                or block.block_hash != entry.block_hash
            ):
                self.forget(block)
                continue
            if not present:
                queue.remove(block)
                queue.append(block)
                del self._candidates[block.block_id]
                self.stats.inc("decode_order_blocks", action="retired")
            else:
                self._candidates.move_to_end(block.block_id)

    def finish_step(self) -> None:
        """Scan candidates and check for empty blocks at the head of the free queue."""
        self.scan()
        self._under_pressure = not self._has_spare_blocks()

    def reset(self) -> None:
        self._under_pressure = False
        self._idle.clear()
        self._candidates.clear()
