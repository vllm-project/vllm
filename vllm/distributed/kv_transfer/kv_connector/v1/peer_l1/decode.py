# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Choose eviction order for cached decode blocks."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice, takewhile

import numpy as np

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request, RequestStatus

from .config import PeerL1Config
from .data import PeerMemory
from .native import NativeOwner
from .session import make_peer_key
from .stats import PeerL1Stats

ORDER_SCAN_BLOCKS = 256
# Keep one percent of the pool free before admitting decode readers.
_DECODE_FREE_DIVISOR = 100
_MAX_DECODE_MIN_FREE = 256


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


class DecodeRole:
    def __init__(
        self,
        peer_config: PeerL1Config,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        supported_group_ids: tuple[int, ...],
        pin_cap: int,
        stats: PeerL1Stats,
    ):
        self.decode_only = peer_config.role == "decode"
        self.vllm_config = vllm_config
        self._stats = stats
        self._decode_requests: dict[str, Request] = {}
        self.maintenance = False
        self.order: DecodeCacheOrder | None = None
        self.decode_min_free = max(
            1,
            min(
                _MAX_DECODE_MIN_FREE, kv_cache_config.num_blocks // _DECODE_FREE_DIVISOR
            ),
        )
        self.protected_cap = (
            peer_config.protected_cap_blocks if self.decode_only else None
        )
        if self.decode_only and self.protected_cap is None:
            max_num_prefix_blocks = 0
            for group_id in supported_group_ids:
                group = kv_cache_config.kv_cache_groups[group_id]
                num_group_blocks = cdiv(
                    vllm_config.model_config.max_model_len, group.block_size
                )
                params = group.manager_config.params
                if isinstance(params, SlidingWindowManager.Params):
                    width = cdiv(params.sliding_window - 1, group.block_size)
                    num_group_blocks = min(num_group_blocks, 2 * width)
                max_num_prefix_blocks += num_group_blocks
            self.protected_cap = min(pin_cap, max(1, 2 * max_num_prefix_blocks))

    def accepts_peer(self, member: PeerMemory) -> bool:
        return not self.decode_only or member.role == "full"

    def bind(
        self, pool: BlockPool, query: Callable[[list[bytes]], np.ndarray | None]
    ) -> Callable[[KVCacheBlock], None] | None:
        if not self.decode_only:
            return None
        self.order = DecodeCacheOrder(pool, query, self._stats, ORDER_SCAN_BLOCKS)
        pool.eviction_order_policy = self.order
        return self.order.forget

    def new_request(self, request: Request, owner: NativeOwner | None) -> None:
        if self.decode_only:
            self._decode_requests[request.request_id] = request
            self.update_gate(owner)

    def update_gate(self, owner: NativeOwner | None) -> None:
        if not self.decode_only or owner is None:
            return
        assert self.order is not None
        running = sum(
            r.status == RequestStatus.RUNNING for r in self._decode_requests.values()
        )
        waiting = sum(
            r.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            and not (r.kv_transfer_params or {}).get("do_remote_prefill")
            for r in self._decode_requests.values()
        )
        gate_open = (
            self.order.pool.get_num_free_blocks() >= self.decode_min_free
            and running <= self.vllm_config.scheduler_config.max_num_seqs
            and waiting == 0
        )
        owner.set_gate(gate_open)
        self._stats.gauge("decode_gate_open", int(gate_open))

    def finished(self, request_id: str, wakeup: Callable[[], None] | None) -> None:
        self._decode_requests.pop(request_id, None)
        if self.decode_only and not self.maintenance:
            self.maintenance = True
            if wakeup is not None:
                wakeup()

    def finish_step(self, owner: NativeOwner | None) -> None:
        if self.order is not None:
            self.order.finish_step()
            self.update_gate(owner)
            self.maintenance = False

    def reset(self) -> None:
        if self.order is not None:
            self.order.reset()

    def close(self, pool: BlockPool) -> None:
        if self.decode_only:
            pool.eviction_order_policy = None
