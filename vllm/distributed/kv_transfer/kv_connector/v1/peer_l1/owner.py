# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import select
import threading
from collections.abc import Callable
from contextlib import contextmanager

import numpy as np

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock, get_group_id
from vllm.v1.kv_cache_interface import KVCacheConfig

from .config import PeerL1Config
from .data import PeerMemory
from .decode import DecodeRole
from .native import (
    RETIRE_ADOPT_REFERENCE,
    RETIRE_TAKE_REFERENCE,
    RETIRE_WITHHOLD,
    NativeOwner,
)
from .session import make_peer_key
from .stats import PeerL1Stats

# Keep reserve at or below one eighth of the remaining allocatable blocks.
_RESERVE_DIVISOR = 9
# Amortize native batch setup for larger pops.
_MIN_BATCH_RETIRE = 8
_WAKE_POLL_S = 0.1


_StagedHashes = BlockHashWithGroupId | dict[BlockHashWithGroupId, int]


class PeerOwner:
    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        supported_group_ids: tuple[int, ...],
        pin_window: int,
        pin_cap: int,
        stats: PeerL1Stats,
        decode: DecodeRole,
    ):
        self.kv_cache_config = kv_cache_config
        self.supported_group_ids = supported_group_ids
        self.pin_window = pin_window
        self.pin_cap = pin_cap
        self._stats = stats
        self.step = 0
        self.pool: BlockPool | None = None
        self.native: NativeOwner | None = None
        self.decode = decode
        self.engine_wakeup: Callable[[], None] | None = None
        self._forget: Callable[[KVCacheBlock], None] | None = None
        self._reserve = 0
        # Insertion order lets update stop at the first unfinished staging step.
        # Blocks with multiple hashes also track the staging step of each hash.
        self._pending: dict[int, tuple[int, _StagedHashes]] = {}
        self._wake_stop = threading.Event()
        self._wake_thread: threading.Thread | None = None

    def bind(
        self, pool: BlockPool, query: Callable[[list[bytes]], np.ndarray | None]
    ) -> None:
        if pool.lease_guard is not None:
            raise ValueError(
                "PeerL1Connector requires exclusive ownership of the block lease guard."
            )
        self.pool = pool
        pool.lease_guard = self
        self._forget = self.decode.bind(pool, query)

    def handshake(self, local: PeerMemory, peer_config: PeerL1Config) -> NativeOwner:
        assert self.pool is not None
        self._reserve = min(
            self.pin_window,
            self.pool.free_block_queue.num_free_blocks // _RESERVE_DIVISOR,
        )
        protected_cap = self.decode.protected_cap
        if protected_cap is not None:
            self._reserve = min(self._reserve, protected_cap // 2)
        self.native = NativeOwner(
            local.endpoint,
            local.epoch,
            self.kv_cache_config.num_blocks,
            pin_window=self.pin_window,
            pin_cap=self.pin_cap,
            initial_pin_window=self._reserve,
            protected_cap=protected_cap,
            lease_ms=peer_config.lease_ms,
            credential=peer_config.credential,
        )
        return self.native

    def set_engine_wakeup(self, callback: Callable[[], None]) -> None:
        self.engine_wakeup = callback
        assert self.native is not None
        fd = self.native.wake_fd

        def watch():
            while not self._wake_stop.is_set():
                if select.select([fd], [], [], _WAKE_POLL_S)[0]:
                    try:
                        os.eventfd_read(fd)
                    except BlockingIOError:
                        continue
                    if not self._wake_stop.is_set():
                        callback()

        self._wake_thread = threading.Thread(target=watch, daemon=True)
        self._wake_thread.start()
        if self.pending():
            callback()

    def on_cached(
        self,
        block: KVCacheBlock,
        block_hash: BlockHashWithGroupId,
        *,
        num_tokens: int | None,
    ) -> None:
        if self._forget is not None:
            self._forget(block)
        group = get_group_id(block_hash)
        if (
            group not in self.supported_group_ids
            or num_tokens is None
            or num_tokens % self.kv_cache_config.kv_cache_groups[group].block_size
        ):
            return
        block_id, step = block.block_id, self.step + 1
        entry = self._pending.get(block_id)
        if entry is None:
            self._pending[block_id] = step, block_hash
        else:
            first_step, block_hashes = entry
            if not isinstance(block_hashes, dict):
                block_hashes = {block_hashes: first_step}
                self._pending[block_id] = first_step, block_hashes
            block_hashes[block_hash] = step

    def on_uncached(self, block: KVCacheBlock) -> bool:
        if self._forget is not None:
            self._forget(block)
        self._pending.pop(block.block_id, None)
        # Only this scheduler changes publication flags, so the unlocked zero
        # check is safe. Nonzero blocks still require locked retirement for RPC pins.
        owner = self.native
        if owner is None or not owner.published_blocks[block.block_id]:
            return False
        result = owner.retire(
            block.block_id,
            RETIRE_WITHHOLD if block.ref_cnt == 0 else RETIRE_ADOPT_REFERENCE,
        )
        if result == RETIRE_TAKE_REFERENCE:
            assert self.pool is not None
            self.pool.touch([block])
        pinned = bool(result)
        if pinned and block.ref_cnt == 0:
            self._reserve -= 1
            assert self._reserve >= 0
        return pinned

    def on_uncached_batch(self, blocks: list[KVCacheBlock]) -> set[int]:
        if len(blocks) < _MIN_BATCH_RETIRE:
            return {b.block_id for b in blocks if self.on_uncached(b)}
        forget = self._forget
        if forget is not None or self._pending:
            for block in blocks:
                if forget is not None:
                    forget(block)
                self._pending.pop(block.block_id, None)
        owner = self.native
        if owner is None:
            return set()
        published = owner.published_blocks
        block_ids = [b.block_id for b in blocks if published[b.block_id]]
        withheld = owner.retire_popped(block_ids) if block_ids else set()
        self._reserve -= len(withheld)
        assert self._reserve >= 0
        return withheld

    def admission_reserve(self, max_reserve: int | None = None) -> int:
        if (
            max_reserve is not None
            and 0 <= max_reserve < self._reserve
            and self.native is not None
        ):
            self._reserve = self.native.admission_reserve(max_reserve)
        return self._reserve

    @contextmanager
    def reset_scope(self):
        """Pause new grants during a pool reset.

        The yielded flag indicates whether the pool can release its blocks.
        """
        if self.native is None:
            yield False
            return
        ready = self.native.freeze()
        ready = ready and not self._pending
        try:
            yield ready
        finally:
            assert self.pool is not None
            clear = ready and not len(self.pool.cached_block_hash_to_block)
            self.native.thaw(clear=clear)
            if clear:
                self.decode.reset()

    def pending(self) -> bool:
        return bool(
            self.decode.maintenance
            or self._pending
            or (self.native and self.native.pending())
        )

    def apply_owner_actions(self) -> None:
        owner = self.native
        if owner is None:
            return
        pool = self.pool
        assert pool is not None
        self.decode.update_gate(owner)
        touch, free, withheld, served = owner.absorb(
            num_free_blocks=pool.free_block_queue.num_free_blocks,
            in_use_block_ids=[
                block_id
                for block_id in owner.deferred_block_ids()
                if pool.blocks[block_id].ref_cnt > 0
            ],
        )
        pool.touch([pool.blocks[i] for i in touch])
        pool.free_blocks(pool.blocks[i] for i in free)
        if served:
            served_blocks = [pool.blocks[i] for i in served]
            pool.free_blocks(served_blocks)
            if pool.eviction_order_policy is None:
                pool.deprioritize_blocks(served_blocks)
        pool.return_withheld([pool.blocks[i] for i in withheld])
        num_free_blocks = pool.free_block_queue.num_free_blocks
        owner_stats = owner.absorb_stats()
        if (
            self.decode.protected_cap is not None
            or min(self.pin_window, num_free_blocks // _RESERVE_DIVISOR)
            > owner_stats["owner_effective_pin_window"]
        ):
            owner.complete_absorb(num_free_blocks)
            owner_stats = owner.absorb_stats()
        self._reserve = owner_stats["owner_reserve"]
        for key, kind, family, reason, stage in owner.stat_schema:
            value = owner_stats[key]
            if kind == "counter":
                if value:
                    self._stats.inc(family, value, reason=reason, stage=stage)
            elif kind == "gauge":
                self._stats.gauge(family, value)

    def publish_completed(self, completed_step: int) -> None:
        if not self._pending:
            return
        assert self.native is not None
        block_hashes_to_publish, block_ids, published_block_ids = [], [], []
        for block_id, (first_step, block_hashes) in self._pending.items():
            if first_step > completed_step:
                break
            if isinstance(block_hashes, dict):
                for block_hash, step in list(block_hashes.items()):
                    if step <= completed_step:
                        block_hashes_to_publish.append(block_hash)
                        block_ids.append(block_id)
                        del block_hashes[block_hash]
                if block_hashes:
                    continue
            else:
                block_hashes_to_publish.append(block_hashes)
                block_ids.append(block_id)
            published_block_ids.append(block_id)
        if len(published_block_ids) == len(self._pending):
            self._pending.clear()
        else:
            for block_id in published_block_ids:
                del self._pending[block_id]
        if block_hashes_to_publish:
            self.native.publish(
                list(map(make_peer_key, block_hashes_to_publish)), block_ids
            )

    def stop_wakeup(self) -> None:
        self._wake_stop.set()
        if self._wake_thread is not None:
            self._wake_thread.join()

    def close(self) -> None:
        if self.native is not None:
            self.native.close()
        if self.pool is not None:
            self.pool.lease_guard = None
            self.decode.close(self.pool)
