# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Plan peer prefix reads and collect grants on later scheduler passes."""

import heapq
from collections import OrderedDict
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from itertools import accumulate, islice, repeat
from time import monotonic
from typing import NamedTuple

import msgspec
import zmq

from vllm.config import VllmConfig
from vllm.logger import init_logger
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

from .config import MIN_GAIN_BLOCKS, PeerL1Config, feed_endpoint
from .data import (
    CopyJob,
    Grant,
    PeerHandshake,
    PeerMemory,
    PeerMetadata,
    PeerWorkerMetadata,
)
from .decode import DecodeRole
from .lookup import ExternalKVCacheLookup
from .owner import PeerOwner
from .placement import (
    ForwardedPlacement,
    PlacementListener,
    PlacementReplica,
    PlacementSlot,
    placement_key,
)
from .registry import (
    MANIFEST_VERSION,
    CandidateReplicas,
    Manifest,
    ReplicaResolver,
    Resolver,
)
from .session import (
    CREDENTIAL_BYTES,
    CapacityLimit,
    Gated,
    Granted,
    Key,
    OwnerServer,
    Reader,
    ReaderChannel,
    Reply,
)
from .stats import PeerL1Stats

logger = init_logger(__name__)

PIN_WINDOW = 16384
PIN_CAP = 65536
CONTROL_BACKOFF_S = 0.05
MATCH_CHUNK = 128
BUSY_TIMEOUT_S = 1.0
GRANT_HOLD_S = 10.0
PREFETCH_REQUESTS = 16


RDMA_COOLDOWN_S = 1.0
RDMA_COOLDOWN_MAX_S = 30.0
RDMA_QUARANTINE_FRACTION = 1 / 16


_MAX_BACKOFF_EXPONENT = 30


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
    sent_at: float
    blocks: tuple[tuple[int, int, int], ...] = ()


@dataclass
class _Cooldown:
    failures: int
    retry_after: float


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
    shortened: bool = False
    retry_capacity: int | None = None

    @property
    def expiry(self) -> float | None:
        if isinstance(self.reply, Granted) and self.channel.lease_s is not None:
            # Leave time to dispatch before the worker's half-lease cutoff.
            return self.sent_at + min(GRANT_HOLD_S, self.channel.lease_s / 2 - 5.0)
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
                scheduler._channels[item[0]].lease_s is not None,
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

    def _read_budget(
        self, blocks: _BlockPresence, bound: int, max_num_blocks: int
    ) -> int:
        scheduler, local_tokens = self.scheduler, self.local_tokens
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
        return scheduler._full_budget(
            bound, local_tokens, max_num_blocks, self.sliding_counts
        )

    def plan_read(
        self,
        peer: int,
        bound: int,
        best: int,
        blocks: _BlockPresence,
        capacity: int | None = None,
    ) -> _ReadPlan | None:
        """Return a read plan, or None if this peer cannot improve the match."""
        scheduler, local_tokens = self.scheduler, self.local_tokens
        blocks.peer, blocks.bound = peer, bound
        max_num_blocks = min(self.block_budget, scheduler.pin_cap)
        capacity_limited = capacity is not None and capacity < max_num_blocks
        if capacity is not None:
            max_num_blocks = min(max_num_blocks, capacity)
        length = self._read_budget(blocks, bound, max_num_blocks)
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
            scheduler._stats.inc(
                "reader_truncations",
                reason="protected_cap" if capacity_limited else reason,
            )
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
        peer_config: PeerL1Config | None = None,
        pin_window: int = PIN_WINDOW,
        pin_cap: int = PIN_CAP,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.supported_group_ids = supported_group_ids
        self.rank = vllm_config.parallel_config.data_parallel_rank
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        self.peer_config = (
            peer_config
            if peer_config is not None
            else PeerL1Config.from_options(transfer.kv_connector_extra_config)
        )
        self.pin_window = pin_window
        self.pin_cap = pin_cap
        if min(pin_window, pin_cap) <= 0:
            raise ValueError("pin_window and pin_cap must be positive.")
        self._stats = PeerL1Stats()
        self._sliding_window_groups = self._sliding_windows()
        self.decode = DecodeRole(
            self.peer_config,
            vllm_config,
            kv_cache_config,
            supported_group_ids,
            pin_cap,
            self._stats,
        )
        self.owner = PeerOwner(
            kv_cache_config,
            supported_group_ids,
            pin_cap,
            self._stats,
            self.decode if self.decode.decode_only else None,
        )
        self._quarantine_limit = int(
            max(0, kv_cache_config.num_blocks - 1) * RDMA_QUARANTINE_FRACTION
        )
        self._quarantined: dict[str, tuple[int, ...]] = {}
        self._num_quarantined_blocks = 0
        self._rdma_disabled = False
        self._cooldowns: dict[str, _Cooldown] = {}
        self._quarantine_poll: float | None = None
        self._resolver: ReplicaResolver | None = None
        self._local_replica: PlacementReplica | None = None
        self._remote_version = 0
        self._reader: Reader
        self._channels_by_owner: dict[tuple[str, int], ReaderChannel] = {}
        self._control_backoffs: dict[tuple[str, int], float] = {}
        self._capacity_hints: dict[tuple[str, int], tuple[int, float]] = {}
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
        pool = manager.block_pool
        self.owner.bind(pool)
        self.decode.bind(pool, self._prefill_copies)

    def _prefill_copies(self, keys: list[int]) -> tuple[int, list[bool] | None]:
        if self._listener is None or self._replica is None:
            return 0, None
        return self._listener.query_copies(self._replica, keys)

    def handshake(self, metadata: PeerHandshake) -> None:
        if self.owner.server is not None:
            raise RuntimeError("Peer L1 cannot replace a live memory session.")
        credential = self.peer_config.credential or metadata.credential
        if len(credential) != CREDENTIAL_BYTES or (
            metadata.credential and metadata.credential != credential
        ):
            raise ValueError(
                "Peer L1 requires a matching 32-byte handshake credential."
            )
        self.peer_config = replace(self.peer_config, credential=credential)

        local = next(member for member in metadata.members if member.rank == self.rank)
        peers = [
            m
            for m in metadata.members
            if m.rank != self.rank and self.decode.accepts_peer(m)
        ]
        peer_descriptors = [replace(m, ipc_endpoint="") for m in peers]
        replica = PlacementReplica(len(peers))
        self._reader = (local.instance_id, local.rank, local.epoch)
        self._local_replica = replica
        public = tuple(replace(m, ipc_endpoint="") for m in metadata.members)
        with ExitStack() as stack:
            channels = []
            for member in peers:
                ch = ReaderChannel(
                    (member.ipc_endpoint or member.endpoint)
                    if member.host == local.host
                    else member.endpoint,
                    member.epoch,
                    self._reader,
                    credential,
                    self._wake,
                    lease_s=None if member.host == local.host else member.lease_s,
                )
                stack.callback(ch.close)
                channels.append(ch)
            tcp = local.endpoint if local.endpoint.startswith("tcp://") else ""
            server = OwnerServer(
                local.ipc_endpoint or local.endpoint,
                local.epoch,
                credential,
                tcp_endpoint=tcp,
                descriptor=msgspec.json.encode(replace(local, ipc_endpoint=""))
                if tcp
                else b"",
                members=msgspec.json.encode(
                    Manifest(MANIFEST_VERSION, local.instance_id, public, len(public))
                )
                if tcp
                else b"",
            )
            stack.callback(server.close)
            server.wakeup = self._wake
            local_slots = tuple(
                PlacementSlot(m.kv_events_endpoint, replica, i)
                for i, m in enumerate(peers)
            )
            if self.peer_config.index_endpoint:
                from .index import IndexResolver

                feed = ForwardedPlacement(
                    feed_endpoint(self.peer_config.index_endpoint),
                    self.supported_group_ids,
                )
                self._listener = feed
                self._resolver = IndexResolver(
                    self.peer_config,
                    local,
                    peer_descriptors,
                    feed,
                    local_slots,
                )
            elif peers or self.peer_config.seeds:
                self._listener = PlacementListener(
                    local_slots, self.supported_group_ids
                )
                if self.peer_config.seeds:
                    self._resolver = Resolver(self.peer_config, local, self._listener)
            if self._resolver:
                self._resolver.start()
            self._channels = channels
            self._channels_by_owner = {(ch.endpoint, ch.epoch): ch for ch in channels}
            self._members = peer_descriptors
            self._replica = replica
            self.owner.server = server
            stack.pop_all()
        if self.pending():
            self._wake()

    def _adopt_remotes(self) -> None:
        if self._resolver is None or self._reads:
            return
        snapshot = self._resolver.snapshot()
        if snapshot is None or snapshot.version == self._remote_version:
            return
        assert self._local_replica is not None
        local_count = len(self._local_replica.slots)
        channels = []
        opened = {}
        try:
            for member in snapshot.members:
                key = member.endpoint, member.epoch
                ch = self._channels_by_owner.get(key) or opened.get(key)
                if ch is None:
                    ch = opened[key] = ReaderChannel(
                        member.endpoint,
                        member.epoch,
                        self._reader,
                        self.peer_config.credential,
                        self._wake,
                        member.lease_s,
                    )
                channels.append(ch)
            replica = CandidateReplicas(self._local_replica, snapshot.slots)
        except Exception as exc:
            for ch in opened.values():
                ch.close()
            logger.debug("Peer L1 could not adopt remote membership: %s", exc)
            return
        self._replica = replica
        self._channels_by_owner.update(opened)
        self._channels[local_count:] = channels
        self._members[local_count:] = snapshot.members
        self._remote_version = snapshot.version
        epochs = {m.endpoint: m.epoch for m in snapshot.members}
        for (endpoint, epoch), channel in self._channels_by_owner.items():
            if epochs.get(endpoint, epoch) != epoch:
                channel.retire()
        active = {(ch.endpoint, ch.epoch) for ch in self._channels}
        self._capacity_hints = {
            k: v for k, v in self._capacity_hints.items() if k in active
        }
        self._control_backoffs = {
            key: t for key, t in self._control_backoffs.items() if key in active
        }

    def _wake(self) -> None:
        if self._wakeup:
            self._wakeup()

    def set_engine_wakeup(self, callback: Callable[[], None]) -> None:
        self._wakeup = callback
        if self.pending():
            callback()

    def pending(self) -> bool:
        return bool(
            self.decode.maintenance
            or self._releases
            or self.owner.pending()
            or (
                self._reader_deadline is not None
                and monotonic() >= self._reader_deadline
            )
            or (
                self._quarantine_poll is not None
                and monotonic() >= self._quarantine_poll
            )
            or any(ch.retry_due() for ch in self._channels_by_owner.values())
        )

    def _drain_channel(self, channel: ReaderChannel) -> None:
        retired = channel.retired
        channel.drain()
        if not retired and channel.retired and isinstance(self._resolver, Resolver):
            self._resolver.invalidate(channel.endpoint)

    def _drain(self) -> None:
        self._adopt_remotes()
        for channel in self._channels_by_owner.values():
            self._drain_channel(channel)
        if len(self._channels_by_owner) != len(self._channels):
            active = set(self._channels)
            for key, channel in list(self._channels_by_owner.items()):
                if channel not in active and not channel.active():
                    channel.close()
                    del self._channels_by_owner[key]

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
        self.decode.new_request(request)
        if self.decode.decode_only:
            return
        if (
            not request.skip_reading_external_kv
            and request.kv_transfer_params is None
            and request.request_id not in self._pending
            and self._limit(request)
        ):
            self._arrivals[request.request_id] = (request, None)
            self._adopt_remotes()
            self._prefetch(request.request_id)

    def match(self, request: Request, local_tokens: int) -> tuple[int | None, bool]:
        if not self._drained:
            self._drain()
            self._drained = True
        if self.decode.decode_only:
            return 0, False
        request_id = request.request_id
        if request.skip_reading_external_kv:
            self.finished(request_id)
            return 0, False
        self._stats.inc("reader_lookups")
        if read := self._reads.get(request_id):
            return read.tokens, self._channels[read.peer].lease_s is not None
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
            ch = pending.channel
            reply = pending.reply = ch.collect(pending.sequence)
            if reply is None and at_lookup:
                # A reply can arrive after the first lookup drained the channels.
                self._drain_channel(ch)
                reply = pending.reply = ch.collect(pending.sequence)
            identity = ch.endpoint, ch.epoch
            if isinstance(reply, Gated):
                self._control_backoffs[identity] = monotonic() + CONTROL_BACKOFF_S
            elif isinstance(reply, CapacityLimit):
                self._capacity_hints[identity] = (
                    reply.available_blocks,
                    monotonic() + CONTROL_BACKOFF_S,
                )
                if reply.available_blocks and not pending.shortened:
                    pending.retry_capacity = reply.available_blocks
        if pending.reply is not None and not isinstance(pending.reply, Granted):
            if pending.origin == "demand":
                return True
            self._stats.inc("reader_prefetch_refusals")
        elif (expiry := pending.expiry) is None or monotonic() < expiry:
            return True
        else:
            self._stats.inc(
                "reader_deadline_fallbacks"
                if pending.reply is None
                else "reader_hold_expirations"
            )
        pending.channel.cleanup(pending.sequence)
        # Demand can take the local prefix while build replans a single retry.
        if pending.origin == "prefetch" or (
            pending.origin == "demand" and isinstance(pending.reply, Granted)
        ):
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
        if (
            self._rdma_blocked(peer)
            or len(ids) != len(plan.keys)
            or any(not 0 < i < self._members[peer].num_blocks for i in ids)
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
        pending.read = _Read(
            peer, pending.sequence, ids, tokens, positions, pending.sent_at
        )
        return tokens, ch.lease_s is not None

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
        now = monotonic()
        capacities = {
            key: cap
            for key, (cap, expiry) in self._capacity_hints.items()
            if now < expiry
        }
        retry = pending if pending and pending.retry_capacity is not None else None
        eligible = [
            peer
            for peer, ch in enumerate(self._channels)
            if not ch.retired
            and not self._rdma_blocked(peer)
            and capacities.get((ch.endpoint, ch.epoch)) != 0
            and (
                (ch.endpoint, ch.epoch) not in tried or (retry and ch is retry.channel)
            )
            and self._control_backoffs.get((ch.endpoint, ch.epoch), 0) <= now
        ]
        order = match.ordered_prefixes(eligible, blocks)
        while order:
            best = local_tokens
            selected = None
            for peer, bound in order:
                minimum = best
                if self._channels[peer].lease_s is not None:
                    minimum += MIN_GAIN_BLOCKS * self.alignment - 1
                if bound <= minimum:
                    continue
                channel = self._channels[peer]
                capacity = capacities.get((channel.endpoint, channel.epoch))
                if retry and channel is retry.channel:
                    capacity = retry.retry_capacity
                plan = match.plan_read(peer, bound, minimum, blocks, capacity)
                if (
                    retry
                    and channel is retry.channel
                    and plan
                    and plan.length >= retry.plan.length
                ):
                    continue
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
                    shortened=retry is not None and ch is retry.channel,
                )
                return None, False
            order = [(i, bound) for i, bound in order if i != peer]
        if pending and pending.shortened:
            # Allocation may be delayed after the shortened acquire also failed.
            self._pending[request.request_id] = None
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
        read.blocks = tuple(
            (group, src, ids[group][index])
            for (group, index), src in zip(read.positions, read.block_ids, strict=True)
            if ids[group][index] != NULL_BLOCK_ID
        )
        if len(read.blocks) != len(read.positions):
            raise RuntimeError(
                "Peer L1 acquired prefix maps to a null destination block."
            )
        del self._pending[request.request_id]
        self._reads[request.request_id] = read
        self._stats.inc(
            "reader_tokens",
            tokens,
            transport="rdma" if pending.channel.lease_s is not None else "ipc",
            owner_role=self._members[read.peer].role,
        )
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
        self.owner.serve(new_step=True)
        jobs = []
        step = self.owner.step + 1
        for request_id, read in self._reads.items():
            channel = self._channels[read.peer]
            member = self._members[read.peer]
            if channel.lease_s is None:
                self._releases.setdefault(step, []).append((channel, read.sequence))
                jobs.append(CopyJob(member.rank, read.blocks))
            else:
                remaining_s = read.sent_at + channel.lease_s / 2 - monotonic()
                grant = Grant(
                    channel.endpoint,
                    channel.epoch,
                    read.sequence,
                    read.sent_at,
                    remaining_s,
                )
                jobs.append(
                    CopyJob(member.rank, read.blocks, grant, request_id, member)
                )
        self._reads.clear()
        self.decode.finish_step()
        if self._quarantine_poll is not None and monotonic() >= self._quarantine_poll:
            self._quarantine_poll = monotonic() + 0.1
        self._set_deadline()
        self.owner.step = step
        return PeerMetadata(step, tuple(jobs))

    def update(self, output: KVConnectorOutput) -> None:
        meta = output.kv_connector_worker_meta
        if isinstance(meta, PeerWorkerMetadata):
            self.owner.completed_step = max(
                self.owner.completed_step, meta.completed_step
            )
            for endpoint, epoch, seq in meta.retired:
                ch = self._channels_by_owner.get((endpoint, epoch))
                if ch is not None:
                    ch.cleanup(seq)
            self._update_cooldowns(meta)
            if meta.quarantined or meta.drained:
                self._update_quarantine(meta)
            while self._releases:
                step = next(iter(self._releases))
                if step > meta.completed_step:
                    break
                for channel, seq in self._releases.pop(step):
                    channel.cleanup(seq)
        self.owner.serve()

        self._set_deadline()

    def _set_deadline(self) -> None:
        if self.owner.server:
            self.owner.server.deadline = min(
                (
                    t
                    for t in (
                        self._reader_deadline,
                        self.owner.next_expiry,
                        self._quarantine_poll,
                    )
                    if t is not None
                ),
                default=None,
            )

    def _rdma_blocked(self, peer: int) -> bool:
        channel = self._channels[peer]
        if channel.lease_s is None:
            return False
        cooldown = self._cooldowns.get(channel.endpoint)
        return self._rdma_disabled or (
            cooldown is not None and monotonic() < cooldown.retry_after
        )

    def _update_cooldowns(self, meta: PeerWorkerMetadata) -> None:
        if isinstance(self._resolver, Resolver):
            for endpoint in meta.failed_peers:
                self._resolver.invalidate(endpoint)
        for endpoint, acquired_before in meta.successful_peers.items():
            cooldown = self._cooldowns.get(endpoint)
            if (
                endpoint not in meta.failed_peers
                and cooldown is not None
                and acquired_before >= cooldown.retry_after
            ):
                del self._cooldowns[endpoint]
        for endpoint in meta.failed_peers:
            previous = self._cooldowns.get(endpoint)
            failures = 1 if previous is None else previous.failures + 1
            delay = min(
                RDMA_COOLDOWN_MAX_S,
                RDMA_COOLDOWN_S * 2 ** min(failures - 1, _MAX_BACKOFF_EXPONENT),
            )
            self._cooldowns[endpoint] = _Cooldown(failures, monotonic() + delay)

    def _update_quarantine(self, meta: PeerWorkerMetadata) -> None:
        for transfer, quarantined_block_ids in meta.quarantined.items():
            if transfer not in self._quarantined:
                block_ids = tuple(dict.fromkeys(quarantined_block_ids))
                self._manager.touch_block_ids(block_ids)
                self._quarantined[transfer] = block_ids
                self._num_quarantined_blocks += len(block_ids)
                logger.error(
                    "Peer L1 quarantined the targets until the transfer drains. "
                    "transfer=%s num_blocks=%d",
                    transfer,
                    len(block_ids),
                )
        for transfer in meta.drained:
            block_ids = self._quarantined.pop(transfer, ())
            self._manager.free_block_ids(block_ids)
            self._num_quarantined_blocks -= len(block_ids)
        self._stats.gauge("reader_quarantine_refs", self._num_quarantined_blocks)
        disabled = self._num_quarantined_blocks > self._quarantine_limit
        if disabled and not self._rdma_disabled:
            logger.error(
                "Peer L1 disabled RDMA after exceeding the quarantine limit. "
                "num_quarantined_blocks=%d limit=%d",
                self._num_quarantined_blocks,
                self._quarantine_limit,
            )
        self._rdma_disabled = disabled
        self._stats.gauge("reader_rdma_quarantine_disabled", int(self._rdma_disabled))

        if not self._quarantined:
            self._quarantine_poll = None
        elif self._quarantine_poll is None:
            self._quarantine_poll = monotonic() + 0.1

    def _cancel_pending(self, request_id: str) -> None:
        pending = self._pending.pop(request_id, None)
        if pending:
            pending.channel.cleanup(pending.sequence)

    def finished(self, request_id: str) -> None:
        self._arrivals.pop(request_id, None)
        self.decode.finished(request_id, self._wake)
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
        if self._resolver is not None:
            self._resolver.close()
        if self._listener is not None:
            self._listener.close()
        for channel in self._channels_by_owner.values():
            channel.close()
        self.owner.close()
