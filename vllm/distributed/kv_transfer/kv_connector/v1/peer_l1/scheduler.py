# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plan peer prefix reads and collect grants on later scheduler passes."""

import heapq
from collections import OrderedDict
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import accumulate, islice, repeat
from time import monotonic
from typing import NamedTuple

import zmq

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash, resolve_kv_cache_block_sizes
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, get_reusable_prefix_length
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request

from .data import (
    CopyJob,
    PeerHandshake,
    PeerMemory,
    PeerMetadata,
    PeerWorkerMetadata,
)
from .lookup import ExternalKVCacheLookup
from .owner import PeerOwner
from .placement import PlacementListener, PlacementReplica, placement_key
from .session import Granted, Key, OwnerServer, ReaderChannel, Reply
from .stats import PeerL1Stats

PIN_WINDOW = 16384
PIN_CAP = 65536
CONTROL_BACKOFF_S = 0.05
MATCH_CHUNK = 128
BUSY_TIMEOUT_S = 1.0
PREFETCH_REQUESTS = 16


class _SlidingCounts(NamedTuple):
    block_size: int
    num_blocks: int
    first: int
    prefix_counts: list[int]


@dataclass
class _Read:
    peer: int
    sequence: int
    block_ids: tuple[int, ...]
    tokens: int
    positions: tuple[tuple[int, int], ...]
    job: CopyJob | None = None


class _BlockPresence:
    """Cache local and peer block presence for one prefix lookup."""

    __slots__ = (
        "bound",
        "full_checked",
        "local",
        "local_tokens",
        "peer",
        "replica",
        "scheduler",
    )

    def __init__(
        self,
        scheduler: "PeerScheduler",
        replica: PlacementReplica,
        local_tokens: int,
    ):
        self.scheduler = scheduler
        self.replica = replica
        self.local_tokens = local_tokens
        self.local: dict[tuple[BlockHash, int], bool] = {}
        self.full_checked: dict[tuple[BlockHash, int], int] = {}
        self.peer: int
        self.bound: int

    def is_local(self, h: BlockHash, group: int) -> bool:
        if self.local_tokens == 0:
            return False
        pair = (h, group)
        if pair not in self.local:
            self.local[pair] = self.scheduler._local(h, group, self.local_tokens)
        return self.local[pair]

    def presence(self, h: BlockHash, group: int) -> bool:
        if self.is_local(h, group):
            return True
        pair = (h, group)
        if pair in self.full_checked:
            return self.full_checked[pair] < self.bound
        return placement_key(h, group) in self.replica.slots[self.peer]


class _ReadPlan(NamedTuple):
    length: int
    positions: tuple[tuple[int, int], ...]
    keys: list[Key]
    local: list[tuple[BlockHash, int]]


@dataclass
class _Pending:
    request: Request
    channel: ReaderChannel
    sequence: int
    plan: _ReadPlan
    local_tokens: int
    preemptions: int
    sent_at: float
    deadline: float
    tried: set[tuple[str, int]]
    origin: str
    reply: Reply | None = None
    read: _Read | None = None

    @property
    def expiry(self) -> float | None:
        return self.deadline if self.reply is None else None


@dataclass(slots=True)
class _PeerMatch:
    scheduler: "PeerScheduler"
    request: Request
    local_tokens: int
    replica: PlacementReplica
    limit: int
    block_budget: int
    previous_owner: ReaderChannel | None = None
    full_prefix_verified: bool = False
    sliding_counts: list[_SlidingCounts] | None = None

    def ordered_prefixes(
        self, eligible: list[int], blocks: _BlockPresence
    ) -> list[tuple[int, int]]:
        """Return (peer, prefix token bound) pairs in the order to try them."""
        scheduler = self.scheduler
        limit = self.limit
        full_sizes = scheduler._full_block_sizes
        local_tokens = self.local_tokens
        block_hashes = self.request.block_hashes
        hash_block_size = scheduler.hash_block_size
        is_local = blocks.is_local
        full_checked = blocks.full_checked
        # Full groups bound the prefix. Walk starts across groups so that a
        # cold placement miss also bounds the work done to construct keys.
        starts = heapq.merge(
            *(
                zip(
                    range(local_tokens // size * size, limit - size + 1, size),
                    repeat(group),
                    repeat(size),
                )
                for group, size in full_sizes
            )
        )
        num_checked_blocks = 0
        bounds = dict.fromkeys(eligible, limit)
        alive = eligible
        while alive:
            chunk = list(islice(starts, MATCH_CHUNK))
            if not chunk:
                break
            peer_keys, block_starts = [], []
            for start, group, size in chunk:
                h = block_hashes[(start + size) // hash_block_size - 1]
                if start < local_tokens and is_local(h, group):
                    continue
                peer_keys.append(placement_key(h, group))
                block_starts.append(start)
                full_checked[h, group] = start
            num_checked_blocks += len(peer_keys)
            misses = self.replica.first_misses(peer_keys, block_starts, alive)
            remaining = []
            for peer, miss in zip(alive, misses, strict=True):
                if miss < 0:
                    remaining.append(peer)
                else:
                    bounds[peer] = int(miss)
            alive = remaining
        order = sorted(
            bounds.items(),
            key=lambda item: (
                -item[1],
                scheduler._channels[item[0]] is self.previous_owner,
                (item[0] - scheduler._round_robin) % len(scheduler._channels),
            ),
        )
        self.full_prefix_verified = (
            bool(full_sizes)
            and num_checked_blocks == len(full_checked)
            and local_tokens % scheduler.alignment == 0
        )
        return order

    def _read_budget(self, blocks: _BlockPresence, bound: int) -> tuple[int, int]:
        scheduler, local_tokens = self.scheduler, self.local_tokens
        max_num_blocks = min(self.block_budget, scheduler.pin_cap)
        is_local = blocks.is_local
        if self.sliding_counts is None:
            if self.full_prefix_verified and local_tokens:
                # first_misses only checked blocks beyond the local prefix.
                self.full_prefix_verified = all(
                    is_local(
                        self.request.block_hashes[end // scheduler.hash_block_size - 1],
                        g,
                    )
                    for g, size in scheduler._full_block_sizes
                    for end in range(size, local_tokens + 1, size)
                )
            self.sliding_counts = scheduler._local_sliding_counts(
                self.request, local_tokens, is_local
            )
        length = scheduler._full_budget(
            bound, local_tokens, max_num_blocks, self.sliding_counts
        )
        return length, max_num_blocks

    def plan_read(
        self, peer: int, bound: int, best: int, blocks: _BlockPresence
    ) -> _ReadPlan | None:
        """Return a read plan, or None if this peer cannot improve the match."""
        scheduler, local_tokens = self.scheduler, self.local_tokens
        blocks.peer, blocks.bound = peer, bound
        length, max_num_blocks = self._read_budget(blocks, bound)
        budget_truncated = length < bound
        presence, is_local = blocks.presence, blocks.is_local
        num_requested_blocks = None
        positions: tuple[tuple[int, int], ...] = ()
        while length > local_tokens:
            length, hashes = scheduler._lookup.find_longest_cache_hit(
                self.request.block_hashes,
                length,
                presence,
                num_request_tokens=self.request.num_tokens,
                verified_full_groups=scheduler._full_groups
                if self.full_prefix_verified
                else (),
            )
            positions = tuple(
                (g, index)
                for g, group_hashes in enumerate(hashes)
                for index, h in enumerate(group_hashes)
                if h is not None and (not local_tokens or not is_local(h, g))
            )
            if num_requested_blocks is None:
                num_requested_blocks = len(positions)
            if len(positions) <= max_num_blocks:
                break
            length = (length // scheduler.alignment - 1) * scheduler.alignment
        if length <= best or not positions:
            return None
        if budget_truncated or (num_requested_blocks or 0) > len(positions):
            reason = (
                "pin_window" if self.block_budget <= scheduler.pin_cap else "pin_cap"
            )
            scheduler._stats.inc("reader_truncations", reason=reason)
        keys: list[Key] = []
        for group, index in positions:
            h = hashes[group][index]
            assert h is not None
            keys.append((h, group))
        local = [
            (h, group)
            for group, group_hashes in enumerate(hashes)
            for h in group_hashes
            if h is not None and is_local(h, group)
        ]
        return _ReadPlan(length, positions, keys, local)


class PeerScheduler:
    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        supported_group_ids: tuple[int, ...],
        *,
        pin_window: int = PIN_WINDOW,
        pin_cap: int = PIN_CAP,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.supported_group_ids = supported_group_ids
        self.rank = vllm_config.parallel_config.data_parallel_rank
        self.pin_window = pin_window
        self.pin_cap = pin_cap
        if min(pin_window, pin_cap) <= 0:
            raise ValueError("pin_window and pin_cap must be positive.")
        self._stats = PeerL1Stats()
        self._sliding_window_groups = self._sliding_windows()
        self.owner = PeerOwner(
            kv_cache_config,
            supported_group_ids,
            pin_cap,
            self._stats,
        )
        self._control_backoffs: dict[tuple[str, int], float] = {}
        self._reads: dict[str, _Read] = {}
        self._pending: dict[str, _Pending | None] = {}
        self._arrivals: OrderedDict[str, tuple[Request, ReaderChannel | None]] = (
            OrderedDict()
        )
        self._reader_deadline: float | None = None
        self._releases: dict[int, list[tuple[ReaderChannel, int]]] = {}
        self._drained = False
        self._wakeup: Callable[[], None] | None = None
        self._round_robin = 0
        self._replica: PlacementReplica | None = None
        self._listener: PlacementListener | None = None
        self._channels: list[ReaderChannel] = []
        self._members: list[PeerMemory] = []
        block_size, self.hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        self._block_size = block_size
        self.alignment = kv_cache_config.cache_hit_alignment_tokens or block_size
        groups = kv_cache_config.kv_cache_groups
        self._full_groups = tuple(
            g
            for g in supported_group_ids
            if issubclass(groups[g].manager_cls, FullAttentionManager)
        )
        self._full_block_sizes = tuple(
            (g, groups[g].block_size) for g in self._full_groups
        )
        self._lookup = ExternalKVCacheLookup(
            kv_cache_config,
            max_model_len=vllm_config.model_config.max_model_len,
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            scheduler_block_size=block_size,
            hash_block_size=self.hash_block_size,
            num_hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
        )

    def _sliding_windows(self) -> dict[int, tuple[int, int]]:
        sliding_windows: dict[int, tuple[int, int]] = {}
        for group_id in self.supported_group_ids:
            group = self.kv_cache_config.kv_cache_groups[group_id]
            if group.manager_cls is SlidingWindowManager:
                width = cdiv(group.sliding_window_reach, group.block_size)
                sliding_windows[group_id] = group.block_size, max(1, width)
        return sliding_windows

    def bind(self, manager: KVCacheManager) -> None:
        self._manager = manager
        self.owner.bind(manager.block_pool)

    def handshake(self, metadata: PeerHandshake) -> None:
        if self.owner.server is not None:
            raise RuntimeError("Peer L1 cannot replace a live memory session.")
        credential = metadata.credential
        local = next(member for member in metadata.members if member.rank == self.rank)
        peers = [member for member in metadata.members if member.rank != self.rank]
        replica = PlacementReplica(len(peers))
        with ExitStack() as stack:
            channels = []
            for member in peers:
                ch = ReaderChannel(
                    member.endpoint, member.epoch, local.epoch, credential, self._wake
                )
                stack.callback(ch.close)
                channels.append(ch)
            server = OwnerServer(local.endpoint, local.epoch, credential)
            stack.callback(server.close)
            server.wakeup = self._wake
            if peers:
                self._listener = PlacementListener(
                    replica,
                    [m.kv_events_endpoint for m in peers],
                    self.supported_group_ids,
                )
            self._channels, self._members, self._replica = channels, peers, replica
            self.owner.server = server
            stack.pop_all()
        if self.pending():
            self._wake()

    def _wake(self) -> None:
        if self._wakeup:
            self._wakeup()

    def set_engine_wakeup(self, callback: Callable[[], None]) -> None:
        self._wakeup = callback
        if self.pending():
            callback()

    def pending(self) -> bool:
        return bool(
            self._releases
            or self.owner.pending()
            or (
                self._reader_deadline is not None
                and monotonic() >= self._reader_deadline
            )
            or any(ch.retry_due() for ch in self._channels)
        )

    def _drain(self) -> None:
        for channel in self._channels:
            channel.drain()

    def _local(self, block_hash: BlockHash, group: int, local_tokens: int) -> bool:
        pool = self.owner.pool
        assert pool is not None
        blocks = pool.get_cached_block(block_hash, [group])
        return bool(
            blocks
            and blocks[0].block_hash_num_tokens is not None
            and blocks[0].block_hash_num_tokens <= local_tokens
        )

    def get_stats(self) -> PeerL1Stats:
        return self._stats.clone_and_reset()

    def _local_sliding_counts(
        self,
        request: Request,
        local_tokens: int,
        is_local: Callable[[BlockHash, int], bool],
    ) -> list[_SlidingCounts]:
        sliding_counts = []
        for group, (size, width) in self._sliding_window_groups.items():
            end = local_tokens // size
            first = max(0, end - width)
            counts = list(
                accumulate(
                    (
                        is_local(
                            request.block_hashes[
                                (block_index + 1) * size // self.hash_block_size - 1
                            ],
                            group,
                        )
                        for block_index in range(first, end)
                    ),
                    initial=0,
                )
            )
            sliding_counts.append(_SlidingCounts(size, width, first, counts))
        return sliding_counts

    def _full_budget(
        self,
        length: int,
        local_tokens: int,
        budget: int,
        sliding_counts: list[_SlidingCounts],
    ) -> int:
        """Return the longest aligned prefix whose locally missing blocks fit in the
        budget.
        """
        low, high = local_tokens // self.alignment, length // self.alignment
        while low < high:
            middle = (low + high + 1) // 2
            tokens = middle * self.alignment
            required = sum(
                tokens // size - local_tokens // size
                for _, size in self._full_block_sizes
            )
            for size, width, first, counts in sliding_counts:
                end = tokens // size
                start = max(0, end - width)
                num_local_blocks = (
                    counts[-1] - counts[min(start - first, len(counts) - 1)]
                )
                required += end - start - num_local_blocks
            if required <= budget:
                low = middle
            else:
                high = middle - 1
        return low * self.alignment

    def _limit(self, request: Request) -> int:
        return (
            min(
                get_reusable_prefix_length(
                    request.num_tokens, self.vllm_config.num_hash_lookahead_tokens
                ),
                len(request.block_hashes) * self.hash_block_size,
            )
            // self.alignment
            * self.alignment
        )

    def on_new_request(self, request: Request) -> None:
        if (
            not request.skip_reading_external_kv
            and request.kv_transfer_params is None
            and request.request_id not in self._pending
            and self._limit(request)
        ):
            self._arrivals[request.request_id] = (request, None)
            self._prefetch(request.request_id)

    def match(self, request: Request, local_tokens: int) -> tuple[int | None, bool]:
        if not self._drained:
            self._drain()
            self._drained = True
        request_id = request.request_id
        if request.skip_reading_external_kv:
            self.finished(request_id)
            return 0, False
        self._stats.inc("reader_lookups")
        if read := self._reads.get(request_id):
            return read.tokens, False
        limit = self._limit(request)
        if limit <= local_tokens or self._replica is None:
            self.finished(request_id)
            return 0, False

        pending = self._pending.get(request_id)
        if request_id in self._pending:
            if pending is None:
                return 0, False
            if not self._refresh(request_id, pending, at_lookup=True):
                return 0, False
            if (
                pending.channel.retired
                or pending.channel not in self._channels
                or pending.preemptions != request.num_preemptions
                or not pending.local_tokens <= local_tokens < pending.plan.length
            ):
                self._cancel_pending(request_id)
                if pending.origin != "retry":
                    pending = None
            elif pending.reply is None:
                return (0 if pending.origin == "retry" else None), False
            elif isinstance(pending.reply, Granted):
                result = self._collect(request_id, local_tokens, pending)
                if result is not None:
                    return result
            else:
                del self._pending[request_id]
            if pending is not None and pending.origin == "retry":
                self._pending[request_id] = None
                return 0, False

        self._arrivals.pop(request_id, None)
        match = _PeerMatch(
            self, request, local_tokens, self._replica, limit, self.pin_window
        )
        return self._request_grant(match, pending)

    def _refresh(
        self, request_id: str, pending: _Pending, *, at_lookup: bool = False
    ) -> bool:
        if pending.reply is None:
            pending.reply = pending.channel.collect(pending.sequence)
            if pending.reply is None and at_lookup:
                # A reply can arrive after the first lookup drained the channels.
                pending.channel.drain()
                pending.reply = pending.channel.collect(pending.sequence)
        if pending.reply is not None and not isinstance(pending.reply, Granted):
            if pending.origin == "demand":
                return True
            self._stats.inc("reader_prefetch_refusals")
        elif (expiry := pending.expiry) is None or monotonic() < expiry:
            return True
        else:
            self._stats.inc("reader_deadline_fallbacks")
        pending.channel.cleanup(pending.sequence)
        # Demand can take the local prefix while build replans a single retry.
        if pending.origin == "prefetch":
            self._arrivals[request_id] = (pending.request, pending.channel)
        self._pending[request_id] = None
        return False

    def _collect(
        self, request_id: str, local_tokens: int, pending: _Pending
    ) -> tuple[int, bool] | None:
        ch, plan = pending.channel, pending.plan
        peer = self._channels.index(ch)
        assert isinstance(pending.reply, Granted)
        ids = pending.reply.block_ids
        if len(ids) != len(plan.keys) or any(
            not 0 < i < self._members[peer].num_blocks for i in ids
        ):
            self._cancel_pending(request_id)
            return None
        if not all(self._local(h, g, local_tokens) for h, g in plan.local):
            self._cancel_pending(request_id)
            pending.tried.clear()
            pending.deadline = monotonic() + BUSY_TIMEOUT_S
            return None
        positions = plan.positions
        if local_tokens:
            missing = [
                (pos, src)
                for pos, (h, g), src in zip(positions, plan.keys, ids, strict=True)
                if not self._local(BlockHash(h), g, local_tokens)
            ]
            positions = tuple(pos for pos, _ in missing)
            ids = tuple(src for _, src in missing)
        tokens = plan.length - local_tokens
        if pending.read is None:
            self._round_robin = peer + 1
        pending.read = _Read(peer, pending.sequence, ids, tokens, positions)
        return tokens, False

    def _request_grant(
        self,
        match: _PeerMatch,
        pending: _Pending | None = None,
        *,
        origin: str = "demand",
    ) -> tuple[int | None, bool]:
        request, local_tokens = match.request, match.local_tokens
        tried = pending.tried if pending else set()
        deadline = pending.deadline if pending else None
        blocks = _BlockPresence(self, match.replica, local_tokens)
        eligible = [
            peer
            for peer, ch in enumerate(self._channels)
            if not ch.retired
            and (ch.endpoint, ch.epoch) not in tried
            and self._control_backoffs.get((ch.endpoint, ch.epoch), 0) <= monotonic()
        ]
        order = match.ordered_prefixes(eligible, blocks)
        while order:
            best = local_tokens
            selected = None
            for peer, bound in order:
                if bound <= best:
                    break
                plan = match.plan_read(peer, bound, best, blocks)
                if plan is not None:
                    best, selected = plan.length, (peer, plan)
            if selected is None:
                break
            peer, plan = selected
            ch = self._channels[peer]
            identity = ch.endpoint, ch.epoch
            tried.add(identity)
            sent_at = monotonic()
            if deadline is None:
                deadline = sent_at + BUSY_TIMEOUT_S
            elif sent_at >= deadline:
                self._pending[request.request_id] = None
                self._stats.inc("reader_deadline_fallbacks")
                break
            try:
                seq = ch.acquire(plan.keys)
            except zmq.Again:
                self._control_backoffs[identity] = sent_at + CONTROL_BACKOFF_S
                seq = None
            if seq is not None:
                self._pending[request.request_id] = _Pending(
                    request,
                    ch,
                    seq,
                    plan,
                    local_tokens,
                    request.num_preemptions,
                    sent_at,
                    deadline,
                    tried,
                    origin,
                )
                return None, False
            order = [(i, bound) for i, bound in order if i != peer]
        return 0, False

    def allocated(self, request: Request, blocks: KVCacheBlocks, tokens: int) -> None:
        self._arrivals.pop(request.request_id, None)
        if not tokens:
            self._cancel_pending(request.request_id)
            return
        pending = self._pending.get(request.request_id)
        if pending is None or pending.read is None:
            return
        read = pending.read
        if tokens != read.tokens:
            raise RuntimeError("Peer L1 allocation differs from the acquired prefix.")
        ids = blocks.get_block_ids()
        plan = tuple(
            (group, src, ids[group][index])
            for (group, index), src in zip(read.positions, read.block_ids, strict=True)
            if ids[group][index] != NULL_BLOCK_ID
        )
        if len(plan) != len(read.positions):
            raise RuntimeError(
                "Peer L1 acquired prefix maps to a null destination block."
            )
        identity = self._members[read.peer].rank
        read.job = CopyJob(
            peer=identity,
            blocks=plan,
        )

        del self._pending[request.request_id]
        self._reads[request.request_id] = read
        self._stats.inc("reader_tokens", tokens, transport="ipc")
        self._stats.inc("reader_granted_blocks", len(pending.plan.keys))

    def _prefetch(self, arrival: str | None = None) -> None:
        replica = self._replica
        if not self._arrivals or replica is None:
            return
        # Both unanswered acquires and held grants reserve prefetch capacity.
        slots = PREFETCH_REQUESTS - sum(
            1
            for p in self._pending.values()
            if p and (p.reply is None or isinstance(p.reply, Granted))
        )
        attempts = len(self._arrivals) if arrival is None else 1
        for _ in range(min(slots, attempts)):
            if arrival is None:
                _, (request, previous_owner) = self._arrivals.popitem(last=False)
            else:
                request, previous_owner = self._arrivals.pop(arrival)
            _, local_tokens, _ = self._manager.coordinator.find_longest_cache_hit(
                request.block_hashes,
                request.get_max_cache_hit_length(),
                request.num_tokens,
            )
            local_tokens -= local_tokens % self._block_size
            limit = self._limit(request)
            if limit <= local_tokens:
                continue
            match = _PeerMatch(
                self,
                request,
                local_tokens,
                replica,
                limit,
                self.pin_window,
                previous_owner,
            )
            self._request_grant(match, origin="retry" if previous_owner else "prefetch")

    def build(self, preempted: set[str] | None = None) -> PeerMetadata:
        self._drain()
        self._drained = False
        for request_id in preempted or ():
            self._arrivals.pop(request_id, None)
            self._cancel_pending(request_id)
        for request_id, pending in self._pending.items():
            if pending is not None:
                self._refresh(request_id, pending)
        self._prefetch()
        self._reader_deadline = min(
            (
                expiry
                for p in self._pending.values()
                if p and (expiry := p.expiry) is not None
            ),
            default=None,
        )
        if self.owner.server:
            self.owner.server.deadline = self._reader_deadline
        jobs = []
        step = self.owner.step + 1
        for read in self._reads.values():
            assert read.job is not None
            jobs.append(read.job)
            channel = self._channels[read.peer]
            self._releases.setdefault(step, []).append((channel, read.sequence))
        self._reads.clear()
        self.owner.serve(new_step=True)
        self.owner.step = step
        return PeerMetadata(step, tuple(jobs))

    def update(self, output: KVConnectorOutput) -> None:
        meta = output.kv_connector_worker_meta
        if isinstance(meta, PeerWorkerMetadata):
            self.owner.completed_step = max(
                self.owner.completed_step, meta.completed_step
            )
            while self._releases:
                step = next(iter(self._releases))
                if step > meta.completed_step:
                    break
                for channel, seq in self._releases.pop(step):
                    channel.cleanup(seq)
        self.owner.serve()

    def _cancel_pending(self, request_id: str) -> None:
        pending = self._pending.pop(request_id, None)
        if pending:
            pending.channel.cleanup(pending.sequence)

    def finished(self, request_id: str) -> None:
        self._arrivals.pop(request_id, None)
        self._cancel_pending(request_id)
        read = self._reads.pop(request_id, None)
        if read is not None:
            self._channels[read.peer].cleanup(read.sequence)

    def close(self) -> None:
        for request_id in self._reads.keys() | self._pending.keys():
            self.finished(request_id)
        for releases in self._releases.values():
            for channel, seq in releases:
                channel.cleanup(seq)
        self._releases.clear()
        if self._listener is not None:
            self._listener.close()
        for channel in self._channels:
            channel.close()
        self.owner.close()
