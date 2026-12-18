# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serve peer reads on the scheduler thread using block pool references."""

from collections import Counter
from dataclasses import dataclass
from time import monotonic

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_group_id,
    make_block_hash_with_group_id,
)
from vllm.v1.kv_cache_interface import KVCacheConfig

from .data import RDMA_LEASE_S
from .decode import DecodeRole
from .session import (
    Acquire,
    Busy,
    CapacityLimit,
    Gated,
    Granted,
    Header,
    Missed,
    OwnerServer,
    Reader,
    Rejected,
    Reply,
)
from .stats import PeerL1Stats

_MAX_PARKED = 16
_PARK_LIFETIME_S = 1.0


@dataclass
class _Resolved:
    ids: tuple[int, ...]
    distinct: dict[int, KVCacheBlock]
    latest_step: int


@dataclass
class _Parked:
    route: bytes
    header: Header
    request: Acquire
    step: int
    expiry: float


class PeerOwner:
    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        supported_group_ids: tuple[int, ...],
        pin_cap: int,
        stats: PeerL1Stats,
        decode: DecodeRole | None = None,
    ):
        self._sizes = {
            g: kv_cache_config.kv_cache_groups[g].block_size
            for g in supported_group_ids
        }
        self._num_blocks = kv_cache_config.num_blocks
        self._decode = decode
        self._protected_high_water = 0
        self._pins: Counter[int] = Counter()
        self._stats = stats
        self._pin_cap = pin_cap
        self.pool: BlockPool | None = None
        self.server: OwnerServer | None = None
        self.step = 0
        self.completed_step = 0
        self._last_staged = 0
        self._staged: dict[int, dict[BlockHashWithGroupId, int]] = {}
        self._grants: dict[tuple[Reader, int], list[KVCacheBlock]] = {}
        self._step_budget: int | None = None
        self._refs = 0
        self._parked: dict[tuple[Reader, int], _Parked] = {}
        self._leases: dict[tuple[Reader, int], float] = {}
        self._last_sequence: dict[Reader, int] = {}

    def bind(self, pool: BlockPool) -> None:
        if pool.on_block_cached is not None:
            raise ValueError(
                "Peer L1 requires exclusive use of the insertion callback."
            )
        self.pool = pool
        pool.on_block_cached = self.on_cached

    def on_cached(
        self, block: KVCacheBlock, key: BlockHashWithGroupId, num_tokens: int | None
    ) -> None:
        block_id = block.block_id
        if block.block_hash == key:
            # The first insertion after reuse invalidates every alias of the old block.
            self._staged.pop(block_id, None)
        size = self._sizes.get(get_group_id(key))
        if size and num_tokens is not None and num_tokens % size == 0:
            self._last_staged = self.step + 1
            self._staged.setdefault(block_id, {})[key] = self._last_staged

    @property
    def next_expiry(self) -> float | None:
        # All leases have the same duration and grants are inserted in order.
        return next(iter(self._leases.values()), None)

    def pending(self) -> bool:
        return (
            bool(self._parked)
            or (self.next_expiry is not None and monotonic() >= self.next_expiry)
            or self._last_staged > self.completed_step
            or bool(self.server and self.server.pending())
        )

    def serve(self, *, new_step: bool = False) -> None:
        if new_step:
            self._step_budget = None
        server = self.server
        while self._leases:
            key, expiry = next(iter(self._leases.items()))
            if monotonic() < expiry:
                break
            del self._leases[key]
            self._release(self._grants.pop(key))
        if server is None or (not self._parked and not server.pending()):
            return
        assert self.pool is not None
        budget = self.pool.get_num_free_blocks() // 2
        # Output updates spend what build left, subject to current free capacity.
        if self._step_budget is None:
            self._step_budget = budget
        budget = min(budget, self._step_budget)
        for route, header, request in server.batch():
            identity = header.reader, header.sequence
            # Sequences increase on one DEALER. A late acquire cannot resurrect
            # a sequence whose cancellation has already arrived.
            last = self._last_sequence.get(header.reader, 0)
            self._last_sequence[header.reader] = max(last, header.sequence)
            if isinstance(request, Acquire):
                if header.sequence <= last:
                    server.reply(
                        route,
                        Rejected(header.epoch, header.sequence, "invalid acquire"),
                    )
                    continue
                resolved = self._resolve(request)
                if resolved is None:
                    reply = Missed(header.epoch, header.sequence)
                elif resolved.latest_step > self.completed_step:
                    if len(self._parked) < _MAX_PARKED:
                        self._parked[identity] = _Parked(
                            route,
                            header,
                            request,
                            resolved.latest_step,
                            monotonic() + _PARK_LIFETIME_S,
                        )
                        continue
                    reply = Missed(header.epoch, header.sequence)
                else:
                    reply, cost = self._grant(header, resolved, budget, request.leased)
                    budget -= cost
                    self._step_budget -= cost
                server.reply(route, reply)
            elif self._parked.pop(identity, None) is not None:
                continue
            elif blocks := self._grants.pop(identity, None):
                self._leases.pop(identity, None)
                self._release(blocks)

        for identity, parked in list(self._parked.items()):
            header = parked.header
            if parked.step <= self.completed_step:
                resolved = self._resolve(parked.request)
                if resolved is None or resolved.latest_step > self.completed_step:
                    reply = Missed(header.epoch, header.sequence)
                else:
                    reply, cost = self._grant(
                        header, resolved, budget, parked.request.leased
                    )
                    budget -= cost
                    self._step_budget -= cost
                    if isinstance(reply, (Gated, CapacityLimit)):
                        reply = Busy(header.epoch, header.sequence)
            elif monotonic() >= parked.expiry:
                reply = Missed(header.epoch, header.sequence)
            else:
                continue
            del self._parked[identity]
            server.reply(parked.route, reply)

    def _resolve(self, request: Acquire) -> _Resolved | None:
        assert self.pool is not None
        latest_step = 0
        ids = []
        distinct: dict[int, KVCacheBlock] = {}
        for block_hash, group in request.keys:
            key = make_block_hash_with_group_id(BlockHash(block_hash), group)
            block = self.pool.cached_block_hash_to_block.get_one_block(key)
            block_id = block.block_id if block is not None else 0
            step = self._staged.get(block_id, {}).get(key)
            if block is None or not 0 < block_id < self._num_blocks or step is None:
                self._stats.inc("owner_rejections", reason="missing_peer_key")
                return None
            latest_step = max(latest_step, step)
            ids.append(block_id)
            distinct[block_id] = block
        return _Resolved(tuple(ids), distinct, latest_step)

    def _grant(
        self, header: Header, resolved: _Resolved, budget: int, leased: bool
    ) -> tuple[Reply, int]:
        assert self.pool is not None
        identity = header.epoch, header.sequence
        if self._decode is not None:
            if not self._decode.gate_open():
                self._stats.inc("owner_rejections", reason="gate")
                return Gated(*identity), 0
            cap = self._decode.protected_cap
            assert cap is not None
            available = min(cap - len(self._pins), self._pin_cap - self._refs)
            if len(resolved.ids) > available:
                self._stats.inc("owner_rejections", reason="protected_cap")
                return CapacityLimit(*identity, available), 0
        blocks = list(resolved.distinct.values())
        cost = sum(block.ref_cnt == 0 for block in blocks)
        if cost > budget or self._refs + len(blocks) > self._pin_cap:
            self._stats.inc(
                "owner_rejections", reason="budget" if cost > budget else "pin_cap"
            )
            return Busy(*identity), 0
        self.pool.touch(blocks)
        self._grants[header.reader, header.sequence] = blocks
        if leased:
            self._leases[header.reader, header.sequence] = monotonic() + RDMA_LEASE_S
        self._refs += len(blocks)
        if self._decode is not None:
            self._pins.update(resolved.distinct.keys())
            self._protected_high_water = max(
                self._protected_high_water, len(self._pins)
            )
            self._stats.gauge("owner_protected_high_water", self._protected_high_water)
            self._stats.gauge("owner_protected_blocks", len(self._pins))
        return Granted(*identity, resolved.ids), cost

    def _release(self, blocks: list[KVCacheBlock]) -> None:
        assert self.pool is not None
        self.pool.free_blocks(blocks)
        self._refs -= len(blocks)
        if self._decode is not None:
            for block in blocks:
                block_id = block.block_id
                self._pins[block_id] -= 1
                if self._pins[block_id] == 0:
                    del self._pins[block_id]
            self._stats.gauge("owner_protected_blocks", len(self._pins))

    def close(self) -> None:
        if self.server:
            self.server.close()
        if self.pool:
            self.pool.on_block_cached = None
            if self._decode is not None:
                self.pool.eviction_order_policy = None
