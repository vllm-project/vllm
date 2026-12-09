# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Share cached KV blocks between peer schedulers.

A grant authorizes a reader to copy source blocks. Each pin keeps a source
block from being reused. A lease limits how long a grant holds its pins.
At absorb, the scheduler reconciles pins with block-pool references. A
withheld block was popped while pinned and stays out of the free queue.
The reserve keeps free capacity for new pins until the next absorb.
Quarantine holds destination blocks until a failed read has drained.
"""

import heapq
import os
import select
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import accumulate, islice, repeat
from time import monotonic
from typing import NamedTuple

import msgspec
import numpy as np

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_group_id,
    make_block_hash_with_group_id,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, get_reusable_prefix_length
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import Request, RequestStatus

from .config import MIN_GAIN_BLOCKS, PeerL1Config
from .data import CopyJob, PeerHandshake, PeerMemory, PeerMetadata, PeerWorkerMetadata
from .decode import DecodeCacheOrder
from .lookup import ExternalKVCacheLookup
from .native import (
    CREDENTIAL_BYTES,
    RETIRE_ADOPT_REFERENCE,
    RETIRE_TAKE_REFERENCE,
    RETIRE_WITHHOLD,
    RPC_TIMEOUT_MS,
    CleanupQueue,
    NativeOwner,
    PlacementReplica,
)
from .registry import (
    MANIFEST_VERSION,
    CandidateReplicas,
    Manifest,
    Resolver,
)
from .session import (
    Grant,
    NativeOwnerChannel,
    OwnerBusy,
    OwnerDeferred,
    OwnerGated,
    OwnerTransportError,
    make_peer_key,
)
from .stats import PeerL1Stats

logger = init_logger(__name__)

PIN_WINDOW = 16384
PIN_CAP = 65536
CONTROL_BACKOFF_S = 0.05
MATCH_CHUNK = 128
BUSY_TIMEOUT_S = 1.0
RDMA_COOLDOWN_S = 1.0
RDMA_COOLDOWN_MAX_S = 30.0
RDMA_QUARANTINE_FRACTION = 1 / 16
ORDER_SCAN_BLOCKS = 256


# Keep reserve at or below one eighth of the remaining allocatable blocks.
_RESERVE_DIVISOR = 9
# Amortize native batch setup for larger pops.
_MIN_BATCH_RETIRE = 8
# Keep one percent of the pool free before admitting decode readers.
_DECODE_FREE_DIVISOR = 100
_MAX_DECODE_MIN_FREE = 256
_WAKE_POLL_S = 0.1
_MAX_BACKOFF_EXPONENT = 30


_StagedHashes = BlockHashWithGroupId | dict[BlockHashWithGroupId, int]


class _Selected(NamedTuple):
    length: int
    peer: int
    positions: tuple[tuple[int, int], ...]
    grant: Grant


class _SlidingCounts(NamedTuple):
    block_size: int
    num_blocks: int
    first: int
    prefix_counts: list[int]


@dataclass
class _Read:
    peer: int
    grant: Grant
    tokens: int
    positions: tuple[tuple[int, int], ...]
    job: CopyJob | None = None


@dataclass
class _Queued:
    peer: int
    sequence: int
    peer_keys: list[bytes]
    tokens: int
    local_tokens: int
    positions: tuple[tuple[int, int], ...]
    acquired_before: float


@dataclass
class _Waiting:
    deadline: float
    # Retry each busy or deferred peer after its placement generation advances.
    generations: dict[int, int]
    max_num_blocks: int = 0
    deadline_reported: bool = False
    queued: _Queued | None = None
    terminal: bool = False


@dataclass
class _Cooldown:
    failures: int
    retry_after: float


class _LookupExpired(Exception):
    pass


class _BlockPresence:
    """Cache local and peer block presence for one prefix lookup."""

    __slots__ = (
        "bound",
        "full_checked",
        "group_suffixes",
        "local",
        "local_tokens",
        "peer",
        "peer_keys",
        "remote",
        "replica",
        "scheduler",
    )

    def __init__(
        self,
        scheduler: "PeerScheduler",
        replica: PlacementReplica | CandidateReplicas,
        local_tokens: int,
    ):
        self.scheduler = scheduler
        self.replica = replica
        self.local_tokens = local_tokens
        self.group_suffixes = scheduler._group_suffixes
        self.peer_keys: list[dict[BlockHash, bytes]] = [{} for _ in self.group_suffixes]
        self.local: dict[tuple[BlockHash, int], bool] = {}
        self.remote: dict[tuple[BlockHash, int], np.ndarray] = {}
        self.full_checked: dict[tuple[BlockHash, int], int] = {}
        self.peer: int
        self.bound: int

    def peer_key_for(self, h: BlockHash, group: int) -> bytes:
        cache = self.peer_keys[group]
        key = cache.get(h)
        if key is None:
            cache[h] = key = make_peer_key(h + self.group_suffixes[group])
        return key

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
        if pair not in self.remote:
            self.remote[pair] = self.replica.query([self.peer_key_for(h, group)])[0]
        return bool(self.remote[pair][self.peer])


class _ReadPlan(NamedTuple):
    length: int
    positions: tuple[tuple[int, int], ...]
    peer_keys: list[bytes]
    advertised_pin_window: int
    decode_source: bool


@dataclass(slots=True)
class _PeerMatch:
    scheduler: "PeerScheduler"
    request: Request
    local_tokens: int
    replica: PlacementReplica | CandidateReplicas
    waiting: _Waiting | None
    limit: int
    selected: _Selected | None = None
    rpc_deadline: float | None = None
    expired: bool = False
    fallback_reason: str = "no_match"
    num_fallback_blocks: int = 0
    full_prefix_verified: bool = False
    sliding_counts: list[_SlidingCounts] | None = None

    def eligible_peers(self) -> list[int] | None:
        """Return eligible peers, or None to wait for a peer generation change."""
        scheduler, waiting = self.scheduler, self.waiting
        available = []
        for peer in range(len(scheduler._channels)):
            if waiting is not None and peer in waiting.generations:
                if self.replica.generation(peer) <= waiting.generations[peer]:
                    continue
                del waiting.generations[peer]
            available.append(peer)
        if not available:
            return None
        eligible = []
        for peer in available:
            if scheduler._rdma_blocked(peer, self.request.request_id):
                if scheduler._rdma_failed.get(self.request.request_id, False):
                    self.fallback_reason = "rdma_request_failed"
                elif scheduler._rdma_disabled:
                    self.fallback_reason = "rdma_quarantine_budget"
                else:
                    self.fallback_reason = "rdma_cooldown"
            elif scheduler._control_blocked(peer):
                self.fallback_reason = "control_backoff"
            else:
                eligible.append(peer)
        return eligible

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
        peer_key_for, is_local = blocks.peer_key_for, blocks.is_local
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
                peer_keys.append(peer_key_for(h, group))
                block_starts.append(start)
                full_checked[h, group] = start
            num_checked_blocks += len(peer_keys)
            misses = self.replica.first_misses(
                peer_keys, np.asarray(block_starts, dtype=np.int64), alive
            )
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
                int(scheduler._channels[item[0]].lease_s is not None),
                -item[1],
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
        self, blocks: _BlockPresence, peer: int, bound: int, decode_source: bool
    ) -> tuple[int, int, bool] | None:
        scheduler, local_tokens = self.scheduler, self.local_tokens
        max_num_blocks = min(scheduler.pin_window, scheduler.pin_cap)
        capacity_limited = False
        if decode_source:
            capacity = self.replica.capacity(peer)
            if capacity == 0:
                self.fallback_reason = "owner_capacity"
                return None
            capacity_limited = capacity < max_num_blocks
            max_num_blocks = min(max_num_blocks, capacity)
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
        return length, max_num_blocks, capacity_limited

    def plan_read(
        self, peer: int, bound: int, best: int, blocks: _BlockPresence
    ) -> _ReadPlan | None:
        """Return a read plan, or None if this peer cannot improve the match."""
        scheduler, local_tokens = self.scheduler, self.local_tokens
        blocks.peer, blocks.bound = peer, bound
        decode_source = scheduler._members[peer].role == "decode"
        advertised_pin_window = self.replica.pin_window(peer)
        budget = self._read_budget(blocks, peer, bound, decode_source)
        if budget is None:
            return None
        length, max_num_blocks, capacity_limited = budget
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
        num_granted_blocks = len(positions) if length > local_tokens else 0
        self._record_truncation(
            num_requested_blocks, num_granted_blocks, budget_truncated, capacity_limited
        )
        if length <= best:
            return None
        if (
            scheduler._channels[peer].lease_s is not None
            and length - best < MIN_GAIN_BLOCKS * scheduler.alignment
        ):
            return None
        peer_key_for = blocks.peer_key_for
        peer_keys = []
        for group, index in positions:
            block_hash = hashes[group][index]
            assert block_hash is not None
            peer_keys.append(peer_key_for(block_hash, group))
        if not peer_keys:
            return None
        return _ReadPlan(
            length, positions, peer_keys, advertised_pin_window, decode_source
        )

    def _record_truncation(
        self,
        num_requested_blocks: int | None,
        num_granted_blocks: int,
        budget_truncated: bool,
        capacity_limited: bool,
    ) -> None:
        self.num_fallback_blocks = max(
            self.num_fallback_blocks, num_requested_blocks or 0
        )
        if not budget_truncated and (num_requested_blocks or 0) <= num_granted_blocks:
            return
        if capacity_limited:
            reason = "protected_cap"
        elif self.scheduler.pin_window <= self.scheduler.pin_cap:
            reason = "pin_window"
        else:
            reason = "pin_cap"
        self.fallback_reason = reason
        self.scheduler._stats.inc("reader_truncations", reason=reason)
        logger.debug(
            "Peer L1 truncated the read. request=%s granted=%d reason=%s",
            self.request.request_id,
            num_granted_blocks,
            reason,
        )

    def _start_waiting(self) -> _Waiting:
        waiting = self.waiting
        if waiting is None:
            self.waiting = waiting = _Waiting(
                deadline=monotonic() + BUSY_TIMEOUT_S, generations={}
            )
            self.scheduler._waiting[self.request.request_id] = waiting
        return waiting

    def request_grant(self, peer: int, plan: _ReadPlan) -> bool:
        """Return True if the owner queued this read for a later retry."""
        if self.rpc_deadline is None:
            self.rpc_deadline = monotonic() + RPC_TIMEOUT_MS / 1000
        try:
            grant = self.scheduler._acquire(
                peer,
                plan.peer_keys,
                self.rpc_deadline,
                defer=self.selected is None
                and (
                    len(plan.peer_keys) > plan.advertised_pin_window
                    or plan.decode_source
                ),
            )
        except _LookupExpired:
            self.fallback_reason = "rpc_deadline"
            self.expired = True
        except OwnerDeferred as deferred:
            waiting = self._start_waiting()
            waiting.generations[peer] = deferred.generation
            waiting.max_num_blocks = max(waiting.max_num_blocks, len(plan.positions))
            waiting.queued = _Queued(
                peer=peer,
                sequence=deferred.sequence,
                peer_keys=plan.peer_keys,
                tokens=plan.length,
                local_tokens=self.local_tokens,
                positions=plan.positions,
                acquired_before=deferred.acquired_before,
            )
            return True
        except OwnerGated:
            self.fallback_reason = "gate"
        except OwnerBusy as busy:
            # A reply can reveal a smaller pin window than a stale replica.
            waiting = self._start_waiting()
            waiting.generations[peer] = busy.generation - int(
                busy.pin_window < plan.advertised_pin_window
            )
            waiting.max_num_blocks = max(waiting.max_num_blocks, len(plan.positions))
        else:
            if grant is None:
                self.fallback_reason = "authorization"
            else:
                if self.selected is not None:
                    self.scheduler._channels[self.selected.peer].cancel_unsubmitted(
                        self.selected.grant.sequence
                    )
                self.selected = _Selected(plan.length, peer, plan.positions, grant)
        return False

    def finish(self) -> tuple[int | None, bool]:
        """Return extra tokens (None to retry) and True if the load is asynchronous."""
        scheduler, request, waiting = self.scheduler, self.request, self.waiting
        if self.expired:
            scheduler._cancel_queued(waiting)
            scheduler._waiting.pop(request.request_id, None)
            waiting = None
        if self.selected is not None:
            length, peer, positions, grant = self.selected
            return scheduler._accept(
                request, self.local_tokens, peer, grant, length, positions
            )
        if waiting is not None and waiting.generations:
            return None, False
        scheduler._log_fallback(
            request,
            reason=self.fallback_reason,
            num_blocks=self.num_fallback_blocks,
        )
        scheduler._waiting.pop(request.request_id, None)
        return 0, False


class PeerScheduler:
    """The scheduler thread updates the block pool.

    Native threads serve peer requests and the wakeup thread asks the engine to schedule
    work.
    """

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
        transfer = vllm_config.kv_transfer_config
        assert transfer is not None
        self.peer_config = (
            peer_config
            if peer_config is not None
            else PeerL1Config.from_options(transfer.kv_connector_extra_config)
        )
        self.decode_only = self.peer_config.role == "decode"
        self.rank = vllm_config.parallel_config.data_parallel_rank
        self.pin_window = pin_window
        self.pin_cap = pin_cap
        if min(pin_window, pin_cap) <= 0:
            raise ValueError("pin_window and pin_cap must be positive.")
        self.step = 0
        self._stats = PeerL1Stats()
        self._sliding_window_groups, max_num_prefix_blocks = self._sliding_windows()
        self.protected_cap, self.decode_min_free, self._quarantine_limit = (
            self._pool_limits(max_num_prefix_blocks)
        )
        self._decode_requests: dict[str, Request] = {}
        self._decode_maintenance = False
        self._engine_wakeup: Callable[[], None] | None = None
        self._decode_order: DecodeCacheOrder | None = None
        self._reserve = 0
        # Insertion order lets update stop at the first unfinished staging step.
        # Blocks with multiple hashes also track the staging step of each hash.
        self._pending: dict[int, tuple[int, _StagedHashes]] = {}
        self._quarantined: dict[str, tuple[KVCacheBlock, ...]] = {}
        self._num_quarantined_blocks = 0
        self._rdma_disabled = False
        self._cooldowns: dict[str, _Cooldown] = {}
        self._control_backoffs: dict[tuple[str, int], float] = {}
        self._reads: dict[str, _Read] = {}
        # Late worker results must not reinsert finished requests.
        self._rdma_failed: dict[str, bool] = {}
        self._waiting: dict[str, _Waiting] = {}
        self._round_robin = 0
        self._pool: BlockPool | None = None
        self._owner: NativeOwner | None = None
        self._replica: PlacementReplica | CandidateReplicas | None = None
        self._local_replica: PlacementReplica | None = None
        self._local_count = 0
        self._resolver: Resolver | None = None
        self._remote_version = 0
        self._members: list[PeerMemory] = []
        self._cleanup: CleanupQueue | None = None
        self._channels: list[NativeOwnerChannel] = []
        self._remote_channels: dict[tuple[str, int], NativeOwnerChannel] = {}
        self._ranks: list[int | str] = []
        self._wake_stop = threading.Event()
        self._wake_thread: threading.Thread | None = None
        block_size, self.hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        self.alignment = kv_cache_config.cache_hit_alignment_tokens or block_size
        self._full_groups, self._full_block_sizes, self._group_suffixes = (
            self._match_tables()
        )
        self._lookup = ExternalKVCacheLookup(
            kv_cache_config,
            max_model_len=vllm_config.model_config.max_model_len,
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            scheduler_block_size=block_size,
            hash_block_size=self.hash_block_size,
            num_hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
        )

    def _sliding_windows(self) -> tuple[dict[int, tuple[int, int]], int]:
        sliding_windows: dict[int, tuple[int, int]] = {}
        max_num_prefix_blocks = 0
        for group_id in self.supported_group_ids:
            group = self.kv_cache_config.kv_cache_groups[group_id]
            params = group.manager_config.params
            width = None
            if isinstance(params, SlidingWindowManager.Params):
                width = cdiv(params.sliding_window - 1, group.block_size)
                if group.prefix_cacheable:
                    sliding_windows[group_id] = group.block_size, max(1, width)
            if self.decode_only:
                num_group_blocks = cdiv(
                    self.vllm_config.model_config.max_model_len, group.block_size
                )
                if width is not None:
                    num_group_blocks = min(num_group_blocks, 2 * width)
                max_num_prefix_blocks += num_group_blocks
        return sliding_windows, max_num_prefix_blocks

    def _pool_limits(self, max_num_prefix_blocks: int) -> tuple[int | None, int, int]:
        num_blocks = self.kv_cache_config.num_blocks
        protected_cap = None
        if self.decode_only:
            protected_cap = self.peer_config.protected_cap_blocks
            if protected_cap is None:
                protected_cap = min(self.pin_cap, max(1, 2 * max_num_prefix_blocks))
        decode_min_free = max(
            1,
            min(_MAX_DECODE_MIN_FREE, num_blocks // _DECODE_FREE_DIVISOR),
        )
        quarantine_limit = int(max(0, num_blocks - 1) * RDMA_QUARANTINE_FRACTION)
        return protected_cap, decode_min_free, quarantine_limit

    def _match_tables(
        self,
    ) -> tuple[
        tuple[int, ...], tuple[tuple[int, int], ...], tuple[BlockHashWithGroupId, ...]
    ]:
        groups = self.kv_cache_config.kv_cache_groups
        full_groups = tuple(
            group
            for group in self.supported_group_ids
            if issubclass(groups[group].manager_cls, FullAttentionManager)
        )
        full_block_sizes = tuple(
            (group, groups[group].block_size) for group in full_groups
        )
        group_suffixes = tuple(
            make_block_hash_with_group_id(BlockHash(b""), group)
            for group in range(len(groups))
        )
        return full_groups, full_block_sizes, group_suffixes

    def bind(self, manager: KVCacheManager) -> None:
        pool = manager.block_pool
        if pool.lease_guard is not None:
            raise ValueError(
                "PeerL1Connector requires exclusive ownership of the block lease guard."
            )
        self._pool = pool
        pool.lease_guard = self
        if self.decode_only:
            self._decode_order = DecodeCacheOrder(
                pool, self._prefill_copies, self._stats, ORDER_SCAN_BLOCKS
            )
            pool.eviction_order_policy = self._decode_order

    def new_request(self, request: Request) -> None:
        if self.decode_only:
            self._decode_requests[request.request_id] = request
            self._update_decode_gate()

    def _update_decode_gate(self) -> None:
        if not self.decode_only or self._owner is None:
            return
        assert self._pool is not None
        running = sum(
            r.status == RequestStatus.RUNNING for r in self._decode_requests.values()
        )
        waiting = sum(
            r.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
            and not (r.kv_transfer_params or {}).get("do_remote_prefill")
            for r in self._decode_requests.values()
        )
        gate_open = (
            self._pool.get_num_free_blocks() >= self.decode_min_free
            and running <= self.vllm_config.scheduler_config.max_num_seqs
            and waiting == 0
        )
        self._owner.set_gate(gate_open)
        self._stats.gauge("decode_gate_open", int(gate_open))

    def _prefill_copies(self, peer_keys: list[bytes]) -> np.ndarray | None:
        if self._replica is None:
            return np.zeros(len(peer_keys), dtype=np.uint8)
        return self._replica.try_query_any(peer_keys)

    def handshake(self, metadata: PeerHandshake) -> None:
        if self._owner is not None:
            raise RuntimeError("Peer L1 cannot replace a live memory session.")
        credential = self.peer_config.credential or metadata.credential
        if len(credential) != CREDENTIAL_BYTES or (
            metadata.credential and metadata.credential != credential
        ):
            raise ValueError(
                "Peer L1 requires the credential from its memory handshake."
            )
        self.peer_config = replace(self.peer_config, credential=credential)
        self._cleanup = CleanupQueue(RPC_TIMEOUT_MS, credential=credential)
        local = next(member for member in metadata.members if member.rank == self.rank)
        assert self._pool is not None
        self._reserve = min(
            self.pin_window,
            self._pool.free_block_queue.num_free_blocks // _RESERVE_DIVISOR,
        )
        if self.protected_cap is not None:
            self._reserve = min(self._reserve, self.protected_cap // 2)
        self._owner = NativeOwner(
            local.endpoint,
            local.epoch,
            self.kv_cache_config.num_blocks,
            pin_window=self.pin_window,
            pin_cap=self.pin_cap,
            initial_pin_window=self._reserve,
            protected_cap=self.protected_cap,
            lease_ms=self.peer_config.lease_ms,
            credential=self.peer_config.credential,
        )
        peers = [
            member
            for member in metadata.members
            if member.rank != self.rank
            and (not self.decode_only or member.role == "full")
        ]
        self._ranks = [member.rank for member in peers]
        self._local_count = len(peers)
        self._local_replica = PlacementReplica.for_members(
            peers, self.peer_config.credential
        )
        self._replica = self._local_replica
        self._members = peers
        self._channels = [
            NativeOwnerChannel(
                m.endpoint,
                m.epoch,
                local.epoch,
                self._cleanup,
                RPC_TIMEOUT_MS,
                lease_s=m.lease_s if m.host != local.host else None,
            )
            for m in peers
        ]
        self._owner.set_descriptors(
            msgspec.json.encode(local),
            msgspec.json.encode(
                Manifest(
                    schema_version=MANIFEST_VERSION,
                    instance_id=local.instance_id,
                    members=tuple(metadata.members),
                    world_size=len(metadata.members),
                )
            ),
        )
        if self.peer_config.instance_id and self.peer_config.seeds:
            self._resolver = Resolver(self.peer_config, local, RPC_TIMEOUT_MS)
            self._resolver.start()

    def _adopt_remotes(self) -> None:
        if self._resolver is None or self._reads:
            return
        snapshot = self._resolver.snapshot()
        if snapshot is None or snapshot.version == self._remote_version:
            return
        for waiting in self._waiting.values():
            if waiting.queued is not None and waiting.queued.peer >= self._local_count:
                self._cancel_queued(waiting)
            waiting.generations = {
                p: g for p, g in waiting.generations.items() if p < self._local_count
            }
        self._channels = self._channels[: self._local_count]
        self._ranks = self._ranks[: self._local_count]
        self._members = self._members[: self._local_count]
        assert self._owner is not None and self._local_replica is not None
        assert self._cleanup is not None
        for member in snapshot.members:
            identity = f"{member.instance_id}/{member.rank}/{member.epoch}"
            self._ranks.append(identity)
            self._members.append(member)
            key = member.endpoint, member.epoch
            channel = self._remote_channels.get(key)
            if channel is None:
                channel = NativeOwnerChannel(
                    member.endpoint,
                    member.epoch,
                    self._owner.epoch,
                    self._cleanup,
                    RPC_TIMEOUT_MS,
                    lease_s=member.lease_s,
                )
                self._remote_channels[key] = channel
            self._channels.append(channel)
        active = {(channel.endpoint, channel.epoch) for channel in self._channels}
        self._control_backoffs = {
            key: until for key, until in self._control_backoffs.items() if key in active
        }
        self._replica = CandidateReplicas(
            self._local_replica, self._local_count, snapshot.instances
        )
        self._remote_version = snapshot.version
        self._resolver.acknowledge(snapshot.version)

    def set_engine_wakeup(self, callback: Callable[[], None]) -> None:
        self._engine_wakeup = callback
        assert self._owner is not None
        fd = self._owner.wake_fd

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
        if self._decode_order is not None:
            self._decode_order.forget(block)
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
        if self._decode_order is not None:
            self._decode_order.forget(block)
        self._pending.pop(block.block_id, None)
        # Only this scheduler changes publication flags, so the unlocked zero
        # check is safe. Nonzero blocks still require locked retirement for RPC pins.
        owner = self._owner
        if owner is None or not owner.published_blocks[block.block_id]:
            return False
        result = owner.retire(
            block.block_id,
            RETIRE_WITHHOLD if block.ref_cnt == 0 else RETIRE_ADOPT_REFERENCE,
        )
        if result == RETIRE_TAKE_REFERENCE:
            assert self._pool is not None
            self._pool.touch([block])
        pinned = bool(result)
        if pinned and block.ref_cnt == 0:
            self._reserve -= 1
            assert self._reserve >= 0
        return pinned

    def on_uncached_batch(self, blocks: list[KVCacheBlock]) -> set[int]:
        if len(blocks) < _MIN_BATCH_RETIRE:
            return {b.block_id for b in blocks if self.on_uncached(b)}
        order = self._decode_order
        if order is not None or self._pending:
            for block in blocks:
                if order is not None:
                    order.forget(block)
                self._pending.pop(block.block_id, None)
        owner = self._owner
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
            and self._owner is not None
        ):
            self._reserve = self._owner.admission_reserve(max_reserve)
        return self._reserve

    @contextmanager
    def reset_scope(self):
        """Pause new grants during a pool reset.

        The yielded flag indicates whether the pool can release its blocks.
        """
        if self._owner is None:
            yield False
            return
        ready = self._owner.freeze()
        ready = ready and not self._pending
        try:
            yield ready
        finally:
            assert self._pool is not None
            clear = ready and not len(self._pool.cached_block_hash_to_block)
            self._owner.thaw(clear=clear)
            if clear and self._decode_order is not None:
                self._decode_order.reset()

    def pending(self) -> bool:
        return bool(
            self._decode_maintenance
            or self._pending
            or (self._owner and self._owner.pending())
        )

    def _local(self, block_hash: BlockHash, group: int, local_tokens: int) -> bool:
        assert self._pool is not None
        blocks = self._pool.get_cached_block(block_hash, [group])
        return bool(
            blocks
            and blocks[0].block_hash_num_tokens is not None
            and blocks[0].block_hash_num_tokens <= local_tokens
        )

    def get_stats(self) -> PeerL1Stats:
        return self._stats.clone_and_reset()

    def _cancel_queued(self, waiting: _Waiting | None) -> None:
        if waiting is not None and waiting.queued is not None:
            queued = waiting.queued
            self._channels[queued.peer].cancel_unsubmitted(queued.sequence)
            waiting.queued = None

    def _accept(
        self,
        request: Request,
        local_tokens: int,
        peer: int,
        grant: Grant,
        length: int,
        positions: tuple[tuple[int, int], ...],
    ) -> tuple[int, bool]:
        source = self._members[peer]
        self._stats.inc(
            "reader_tokens",
            length - local_tokens,
            transport="ipc" if grant.lease_s is None else "rdma",
            owner_role=source.role,
        )
        self._stats.inc("reader_granted_blocks", len(grant.block_ids))
        self._waiting.pop(request.request_id, None)
        self._round_robin = peer + 1
        self._reads[request.request_id] = _Read(
            peer=peer, grant=grant, tokens=length - local_tokens, positions=positions
        )
        return length - local_tokens, grant.lease_s is not None

    def _rdma_blocked(self, peer: int, request_id: str) -> bool:
        channel = self._channels[peer]
        if channel.lease_s is None:
            return False
        cooldown = self._cooldowns.get(channel.endpoint)
        return (
            self._rdma_failed.get(request_id, False)
            or self._rdma_disabled
            or (cooldown is not None and monotonic() < cooldown.retry_after)
        )

    def _deadline_fallback(
        self, request: Request, waiting: _Waiting
    ) -> tuple[int, bool]:
        if not waiting.deadline_reported:
            self._stats.inc("reader_deadline_fallbacks")
            self._log_fallback(
                request, reason="deadline", num_blocks=waiting.max_num_blocks
            )
            self._cancel_queued(waiting)
            waiting.deadline_reported = True
        return 0, False

    def _log_fallback(
        self,
        request: Request,
        *,
        reason: str,
        num_blocks: int = 0,
    ) -> None:
        logger.debug(
            "Peer L1 found no usable prefix. "
            "request=%s num_blocks=%d granted=0 reason=%s",
            request.request_id,
            num_blocks,
            reason,
        )

    def _control_blocked(self, peer: int) -> bool:
        channel = self._channels[peer]
        key = channel.endpoint, channel.epoch
        until = self._control_backoffs.get(key)
        if until is None:
            return False
        if monotonic() < until:
            return True
        del self._control_backoffs[key]
        return False

    def _acquire(
        self,
        peer: int,
        peer_keys: list[bytes],
        deadline: float,
        *,
        defer: bool,
        sequence: int | None = None,
        acquired_before: float | None = None,
    ) -> Grant | None:
        remaining_ms = int((deadline - monotonic()) * 1000)
        if remaining_ms <= 0:
            raise _LookupExpired()
        channel = self._channels[peer]
        try:
            grant = channel.acquire_exact(
                peer_keys,
                defer=defer,
                sequence=sequence,
                acquired_before=acquired_before,
                timeout_ms=min(RPC_TIMEOUT_MS, remaining_ms),
            )
        except OwnerTransportError as error:
            if error.epoch_changed:
                if self._resolver is not None:
                    self._resolver.invalidate(channel.endpoint)
            else:
                self._control_backoffs[channel.endpoint, channel.epoch] = (
                    monotonic() + CONTROL_BACKOFF_S
                )
            grant = None
        except OwnerDeferred as deferred:
            if monotonic() >= deadline:
                if sequence is None:
                    channel.cancel_unsubmitted(deferred.sequence)
                raise _LookupExpired() from None
            raise
        except (OwnerBusy, OwnerGated):
            if monotonic() >= deadline:
                raise _LookupExpired() from None
            raise
        if grant is None and monotonic() >= deadline:
            raise _LookupExpired()
        return grant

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

    def _retry_queued(
        self,
        request: Request,
        waiting: _Waiting,
        queued: _Queued,
        local_tokens: int,
        replica: PlacementReplica | CandidateReplicas,
    ) -> tuple[int | None, bool] | None:
        if self._rdma_blocked(queued.peer, request.request_id) or self._control_blocked(
            queued.peer
        ):
            self._cancel_queued(waiting)
            waiting.generations.pop(queued.peer, None)
            return None
        if queued.local_tokens != local_tokens:
            self._cancel_queued(waiting)
            waiting.generations.clear()
            return None
        if (
            replica.generation(queued.peer) <= waiting.generations[queued.peer]
            and monotonic() < waiting.deadline
        ):
            return None, False
        rpc_deadline = monotonic() + RPC_TIMEOUT_MS / 1000
        try:
            grant = self._acquire(
                queued.peer,
                queued.peer_keys,
                rpc_deadline,
                defer=True,
                sequence=queued.sequence,
                acquired_before=queued.acquired_before,
            )
        except OwnerDeferred as deferred:
            waiting.generations[queued.peer] = deferred.generation
            if monotonic() >= waiting.deadline:
                return self._deadline_fallback(request, waiting)
            return None, False
        except _LookupExpired:
            self._cancel_queued(waiting)
            self._waiting.pop(request.request_id, None)
            self._log_fallback(request, reason="rpc_deadline")
            return 0, False
        except (OwnerBusy, OwnerGated):
            grant = None
        if grant is not None:
            return self._accept(
                request,
                local_tokens,
                queued.peer,
                grant,
                queued.tokens,
                queued.positions,
            )
        self._cancel_queued(waiting)
        waiting.terminal = True
        self._log_fallback(
            request,
            reason="deferred_rejected",
            num_blocks=len(queued.positions),
        )
        return 0, False

    def _prepare_match(
        self, request: Request, local_tokens: int
    ) -> _PeerMatch | tuple[int | None, bool]:
        if self.decode_only or request.skip_reading_external_kv:
            return 0, False
        self._adopt_remotes()
        self._stats.inc("reader_lookups")
        saved = self._reads.get(request.request_id)
        if saved is not None:
            return saved.tokens, saved.grant.lease_s is not None
        limit = (
            min(
                get_reusable_prefix_length(
                    request.num_tokens, self.vllm_config.num_hash_lookahead_tokens
                ),
                len(request.block_hashes) * self.hash_block_size,
            )
            // self.alignment
            * self.alignment
        )
        if self._replica is None or not self._channels:
            if limit > local_tokens:
                self._log_fallback(request, reason="no_peers")
            return 0, False
        replica = self._replica
        waiting = self._waiting.get(request.request_id)
        if limit <= local_tokens:
            self._cancel_queued(waiting)
            return 0, False
        if waiting is not None and waiting.terminal:
            return 0, False
        if waiting is not None and waiting.queued is not None:
            retry = self._retry_queued(
                request, waiting, waiting.queued, local_tokens, replica
            )
            if retry is not None:
                return retry
        if waiting is not None and monotonic() >= waiting.deadline:
            return self._deadline_fallback(request, waiting)
        return _PeerMatch(self, request, local_tokens, replica, waiting, limit)

    def match(self, request: Request, local_tokens: int) -> tuple[int | None, bool]:
        """Return the additional prefix tokens and whether the worker must load them
        asynchronously.

        A token count of None asks the scheduler to retry.
        """
        match = self._prepare_match(request, local_tokens)
        if not isinstance(match, _PeerMatch):
            return match
        eligible = match.eligible_peers()
        if eligible is None:
            return None, False
        blocks = _BlockPresence(self, match.replica, local_tokens)
        for peer, bound in match.ordered_prefixes(eligible, blocks):
            if match.rpc_deadline is not None and monotonic() >= match.rpc_deadline:
                match.fallback_reason = "rpc_deadline"
                match.expired = True
                break
            best = local_tokens if match.selected is None else match.selected.length
            if bound <= best:
                continue
            plan = match.plan_read(peer, bound, best, blocks)
            if plan is not None and match.request_grant(peer, plan):
                return None, False
            if match.expired:
                break
        return match.finish()

    def allocated(self, request: Request, blocks: KVCacheBlocks, tokens: int) -> None:
        read = self._reads.get(request.request_id)
        if read is None:
            return
        if tokens == 0 and read.job is None:
            self._reads.pop(request.request_id)
            self._channels[read.peer].cancel_unsubmitted(read.grant.sequence)
            return
        if tokens != read.tokens:
            raise RuntimeError("Peer L1 allocation differs from the acquired prefix.")
        ids = blocks.get_block_ids()
        plan = tuple(
            (group, src, ids[group][index])
            for (group, index), src in zip(
                read.positions, read.grant.block_ids, strict=True
            )
            if ids[group][index] != NULL_BLOCK_ID
        )
        if len(plan) != len(read.positions):
            raise RuntimeError(
                "Peer L1 acquired prefix maps to a null destination block."
            )
        identity = self._ranks[read.peer]
        read.job = CopyJob(
            peer=identity,
            grant=read.grant,
            blocks=plan,
            request_id=request.request_id,
            memory=self._members[read.peer] if read.grant.lease_s is not None else None,
        )
        if read.grant.lease_s is not None:
            self._rdma_failed.setdefault(request.request_id, False)

    def build(self) -> PeerMetadata:
        """Collect copy jobs and reconcile peer pins with pool references before the
        next allocation.
        """
        self._stats.gauge("reader_rdma_quarantine_disabled", int(self._rdma_disabled))
        jobs = []
        for read in self._reads.values():
            if read.job is None:
                self._channels[read.peer].cancel_unsubmitted(read.grant.sequence)
            else:
                jobs.append(read.job)
        self._reads.clear()
        self._adopt_remotes()
        if self._owner is not None:
            self._apply_owner_actions(self._owner)
        if self._decode_order is not None:
            self._decode_order.finish_step()
            self._update_decode_gate()
            self._decode_maintenance = False
        self.step += 1
        return PeerMetadata(self.step, tuple(jobs))

    def _apply_owner_actions(self, owner: NativeOwner) -> None:
        pool = self._pool
        assert pool is not None
        self._update_decode_gate()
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
            self.decode_only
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

    def update(self, output: KVConnectorOutput) -> None:
        """Publish completed writes and protect failed receive targets before the
        scheduler frees their blocks.
        """
        for request_id in output.failed_recving or ():
            if request_id in self._rdma_failed:
                self._rdma_failed[request_id] = True
        meta = output.kv_connector_worker_meta
        if not isinstance(meta, PeerWorkerMetadata):
            return
        if meta.failed_peers or meta.successful_peers:
            self._update_cooldowns(meta)
        self._update_quarantine(meta)
        if self._pending:
            self._publish_completed(meta.completed_step)

    def _update_cooldowns(self, meta: PeerWorkerMetadata) -> None:
        if self._resolver is not None:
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
        assert self._pool is not None
        for transfer, quarantined_block_ids in meta.quarantined.items():
            if transfer not in self._quarantined:
                blocks = tuple(
                    self._pool.blocks[block_id]
                    for block_id in set(quarantined_block_ids)
                )
                self._pool.touch(blocks)
                self._quarantined[transfer] = blocks
                self._num_quarantined_blocks += len(blocks)
                logger.error(
                    "Peer L1 quarantined the targets until the transfer drains. "
                    "transfer=%s num_blocks=%d",
                    transfer,
                    len(blocks),
                )
        for transfer in meta.drained:
            blocks = self._quarantined.pop(transfer, ())
            self._pool.free_blocks(blocks)
            self._num_quarantined_blocks -= len(blocks)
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

    def _publish_completed(self, completed_step: int) -> None:
        assert self._owner is not None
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
            self._owner.publish(
                list(map(make_peer_key, block_hashes_to_publish)), block_ids
            )

    def finished(self, request_id: str) -> None:
        self._decode_requests.pop(request_id, None)
        if self.decode_only and not self._decode_maintenance:
            self._decode_maintenance = True
            if self._engine_wakeup is not None:
                self._engine_wakeup()
        self._rdma_failed.pop(request_id, None)
        waiting = self._waiting.pop(request_id, None)
        self._cancel_queued(waiting)
        read = self._reads.pop(request_id, None)
        if read is not None:
            self._channels[read.peer].cancel_unsubmitted(read.grant.sequence)

    def close(self) -> None:
        self._wake_stop.set()
        if self._wake_thread is not None:
            self._wake_thread.join()
        for request_id in self._reads.keys() | self._waiting.keys():
            self.finished(request_id)
        if self._resolver is not None:
            self._resolver.close()
        if self._local_replica is not None:
            self._local_replica.close()
        try:
            if self._cleanup is not None:
                self._cleanup.close(drain=True)
        finally:
            if self._owner is not None:
                self._owner.close()
            if self._pool is not None:
                self._pool.lease_guard = None
                if self.decode_only:
                    self._pool.eviction_order_policy = None
