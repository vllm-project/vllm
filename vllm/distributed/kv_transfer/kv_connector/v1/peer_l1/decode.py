# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Choose eviction order for cached decode blocks."""

from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice, takewhile

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import KVCacheBlock, get_block_hash, get_group_id
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.request import Request, RequestStatus

from .config import PeerL1Config
from .data import PeerMemory
from .placement import placement_key
from .stats import PeerL1Stats

ORDER_SCAN_BLOCKS = 256
# Keep one percent of the pool free before admitting decode readers.
_DECODE_FREE_DIVISOR = 100
_MAX_DECODE_MIN_FREE = 256


CopyQuery = Callable[[list[int]], tuple[int, list[bool] | None]]


@dataclass(slots=True)
class _Candidate:
    block: KVCacheBlock
    block_hash: bytes
    peer_key: int


class DecodeCacheOrder:
    """The scheduler moves free decode blocks towards eviction when a prefill peer has
    another copy.
    """

    def __init__(
        self,
        pool: BlockPool,
        query: CopyQuery,
        stats: PeerL1Stats,
        num_scan_blocks: int,
        block_sizes: dict[int, int],
    ):
        self.pool, self.query, self.stats = pool, query, stats
        self.num_scan_blocks = num_scan_blocks
        self._under_pressure = False
        self.block_sizes = block_sizes
        self._clear_count = 0
        self._candidates: OrderedDict[int, _Candidate] = OrderedDict()

    def on_reuse(self, block: KVCacheBlock) -> None:
        self._candidates.pop(block.block_id, None)

    def _has_spare_blocks(self) -> bool:
        leading = islice(
            self.pool.free_block_queue.iter_blocks_after(None), self.num_scan_blocks
        )
        empty = sum(1 for _ in takewhile(lambda b: b.block_hash is None, leading))
        return empty >= self.num_scan_blocks

    def _copies(self, keys: list[int]) -> list[bool] | None:
        clear_count, copies = self.query(keys)
        if clear_count != self._clear_count:
            # A clear can hide a surviving copy. Leave the free queue alone.
            self._candidates.clear()
            self._clear_count = clear_count
        return copies

    def classify(self, blocks: list[KVCacheBlock]) -> list[bool]:
        # Blocks freed within this step can restore empty headroom. Recheck
        # before moving cached blocks ahead of those empty blocks.
        if self._under_pressure and self._has_spare_blocks():
            self._under_pressure = False
        if not self._under_pressure:
            return [False] * len(blocks)
        flags = [False] * len(blocks)
        indices, keys = [], []
        for i, block in enumerate(blocks):
            h = block.block_hash
            assert h is not None
            group = get_group_id(h)
            size = self.block_sizes.get(group)
            if (
                size
                and block.block_hash_num_tokens
                and block.block_hash_num_tokens % size == 0
            ):
                indices.append(i)
                keys.append(placement_key(get_block_hash(h), group))
        copies = self._copies(keys) if keys else None
        if copies is not None:
            for i, key, present in reversed(
                list(zip(indices, keys, copies, strict=True))
            ):
                if present:
                    block = blocks[i]
                    assert block.block_hash is not None
                    flags[i] = True
                    self._candidates[block.block_id] = _Candidate(
                        block, block.block_hash, key
                    )
                    self._candidates.move_to_end(block.block_id, last=False)
        self.stats.inc("decode_order_blocks", action="front", value=sum(flags))
        return flags

    def scan(self) -> None:
        """Move free candidates to the tail when their prefill copy disappears."""
        queue = self.pool.free_block_queue
        batch = list(islice(self._candidates.values(), self.num_scan_blocks))
        if not batch:
            return
        has_prefill_copy = self._copies([entry.peer_key for entry in batch])
        self.stats.inc("decode_order_blocks", action="scanned", value=len(batch))
        if has_prefill_copy is None or not self._candidates:
            return
        for entry, present in zip(batch, has_prefill_copy, strict=True):
            block = entry.block
            if (
                block.ref_cnt
                or block.next_free_block is None
                or block.block_hash != entry.block_hash
            ):
                del self._candidates[block.block_id]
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
        self.block_sizes = {
            g: kv_cache_config.kv_cache_groups[g].block_size
            for g in supported_group_ids
        }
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

    def bind(self, pool: BlockPool, query: CopyQuery) -> None:
        if self.decode_only:
            self.order = DecodeCacheOrder(
                pool, query, self._stats, ORDER_SCAN_BLOCKS, self.block_sizes
            )
            pool.eviction_order_policy = self.order

    def new_request(self, request: Request) -> None:
        if self.decode_only:
            self._decode_requests[request.request_id] = request

    def gate_open(self) -> bool:
        assert self.order is not None
        running = 0
        for request in self._decode_requests.values():
            if request.status == RequestStatus.RUNNING:
                running += 1
            elif request.status in (
                RequestStatus.WAITING,
                RequestStatus.PREEMPTED,
            ) and not (request.kv_transfer_params or {}).get("do_remote_prefill"):
                return False
        return (
            running <= self.vllm_config.scheduler_config.max_num_seqs
            and self.order.pool.get_num_free_blocks() >= self.decode_min_free
        )

    def finished(self, request_id: str, wakeup: Callable[[], None]) -> None:
        if (
            self._decode_requests.pop(request_id, None) is not None
            and not self.maintenance
        ):
            self.maintenance = True
            wakeup()

    def finish_step(self) -> None:
        if self.order is not None:
            self.order.finish_step()
            self._stats.gauge("decode_gate_open", int(self.gate_open()))
            self.maintenance = False
