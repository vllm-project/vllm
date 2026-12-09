# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler policy and external block leases for peer L1 sharing."""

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
    MIN_GAIN_BLOCKS,
    CandidateReplicas,
    Manifest,
    PeerL1Config,
    Resolver,
)
from .session import (
    Grant,
    NativeOwnerChannel,
    OwnerBusy,
    OwnerDeferred,
    OwnerGated,
    OwnerTransportError,
    peer_key,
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
# Cap decode headroom on large pools.
_MAX_DECODE_MIN_FREE = 256
# Bound shutdown latency while the watcher waits for an event.
_WAKE_POLL_S = 0.1
# Bound exponentiation after repeated transport failures.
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
    keys: list[bytes]
    tokens: int
    local_tokens: int
    positions: tuple[tuple[int, int], ...]
    acquired_before: float


@dataclass
class _Waiting:
    deadline: float
    # Retry each busy or deferred peer after its placement generation advances.
    generations: dict[int, int]
    max_blocks: int = 0
    deadline_reported: bool = False
    queued: _Queued | None = None
    terminal: bool = False


@dataclass
class _Cooldown:
    failures: int
    retry_after: float


class _LookupExpired(Exception):
    pass


class PeerScheduler:
    """Manage publication, source leases and target ownership on the scheduler thread.

    Only this thread mutates the block pool. Native threads serve owner RPCs
    and placement updates; the wakeup thread only requests engine work.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        supported: tuple[int, ...],
        *,
        peer_config: PeerL1Config | None = None,
        pin_window: int = PIN_WINDOW,
        pin_cap: int = PIN_CAP,
    ):
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.supported = supported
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
            raise ValueError("Peer L1 window and pin cap must be positive")
        self.step = 0
        self._stats = PeerL1Stats()
        self._sliding_window_groups: dict[int, tuple[int, int]] = {}
        max_prefix_rows = 0
        for group_id in supported:
            group = kv_cache_config.kv_cache_groups[group_id]
            params = group.manager_config.params
            width = None
            if isinstance(params, SlidingWindowManager.Params):
                width = cdiv(params.sliding_window - 1, group.block_size)
                if group.prefix_cacheable:
                    self._sliding_window_groups[group_id] = (
                        group.block_size,
                        max(1, width),
                    )
            if self.decode_only:
                rows = cdiv(vllm_config.model_config.max_model_len, group.block_size)
                if width is not None:
                    rows = min(rows, 2 * width)
                max_prefix_rows += rows
        self.protected_cap = None
        if self.decode_only:
            self.protected_cap = self.peer_config.protected_cap_blocks
            if self.protected_cap is None:
                self.protected_cap = min(self.pin_cap, max(1, 2 * max_prefix_rows))
        self.decode_min_free = max(
            1,
            min(
                _MAX_DECODE_MIN_FREE, kv_cache_config.num_blocks // _DECODE_FREE_DIVISOR
            ),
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
        self._quarantine_rows = 0
        self._rdma_disabled = False
        self._cooldowns: dict[str, _Cooldown] = {}
        self._control_backoffs: dict[tuple[str, int], float] = {}
        self._quarantine_limit = int(
            max(0, kv_cache_config.num_blocks - 1) * RDMA_QUARANTINE_FRACTION
        )
        self._reads: dict[str, _Read] = {}
        # Only allocated requests enter this map. True suppresses further RDMA
        # after failure; delayed worker results must not reinsert finished requests.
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
        self._full_groups = tuple(
            group
            for group in supported
            if issubclass(
                kv_cache_config.kv_cache_groups[group].manager_config.manager_cls,
                FullAttentionManager,
            )
        )
        self._full_block_sizes = tuple(
            (group, kv_cache_config.kv_cache_groups[group].block_size)
            for group in self._full_groups
        )
        self._group_suffixes = tuple(
            make_block_hash_with_group_id(BlockHash(b""), g)
            for g in range(len(kv_cache_config.kv_cache_groups))
        )
        self._lookup = ExternalKVCacheLookup(
            kv_cache_config,
            max_model_len=vllm_config.model_config.max_model_len,
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            scheduler_block_size=block_size,
            hash_block_size=self.hash_block_size,
            num_hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
        )

    def bind(self, manager: KVCacheManager) -> None:
        """Install the exclusive lease guard and optional decode eviction policy."""
        pool = manager.block_pool
        if pool.lease_guard is not None:
            raise ValueError(
                "Peer L1 requires exclusive ownership of the block lease guard"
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

    def _prefill_copies(self, keys: list[bytes]) -> np.ndarray | None:
        if self._replica is None:
            return np.zeros(len(keys), dtype=np.uint8)
        return self._replica.try_query_any(keys)

    def handshake(self, metadata: PeerHandshake) -> None:
        """Start native services after the worker supplies memory and credentials."""
        if self._owner is not None:
            raise RuntimeError("Peer L1 cannot replace a live memory session")
        credential = self.peer_config.credential or metadata.credential
        if len(credential) != CREDENTIAL_BYTES or (
            metadata.credential and metadata.credential != credential
        ):
            raise ValueError(
                "Peer L1 requires the credential from its memory handshake"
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
            window=self.pin_window,
            pin_cap=self.pin_cap,
            initial_window=self._reserve,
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
        self._owner.describe(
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
        """Install a callback safe to invoke from the eventfd watcher thread.

        The callback must enqueue engine work without accessing the block pool.
        """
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
        key: BlockHashWithGroupId,
        *,
        num_tokens: int | None,
    ) -> None:
        """Stage a full-block alias until the worker reports its writes complete."""
        if self._decode_order is not None:
            self._decode_order.forget(block)
        group = get_group_id(key)
        if (
            group not in self.supported
            or num_tokens is None
            or num_tokens % self.kv_cache_config.kv_cache_groups[group].block_size
        ):
            return
        row, step = block.block_id, self.step + 1
        entry = self._pending.get(row)
        if entry is None:
            self._pending[row] = step, key
        else:
            first_step, aliases = entry
            if not isinstance(aliases, dict):
                aliases = {aliases: first_step}
                self._pending[row] = first_step, aliases
            aliases[key] = step

    def on_uncached(self, block: KVCacheBlock) -> bool:
        """Remove aliases before reuse; return whether external pins prevent reuse.

        Adopt a pool reference for pinned in-use rows before local free, or
        withhold pinned free rows from allocation until a later absorb.
        """
        if self._decode_order is not None:
            self._decode_order.forget(block)
        self._pending.pop(block.block_id, None)
        # Only this scheduler changes publication flags, so the unlocked zero
        # check is safe. Nonzero rows still require locked retirement for RPC pins.
        owner = self._owner
        if owner is None or not owner.published_rows[block.block_id]:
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
        """Retire cached rows already popped from the free queue."""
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
        published = owner.published_rows
        rows = [b.block_id for b in blocks if published[b.block_id]]
        withheld = owner.retire_popped(rows) if rows else set()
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
        """Freeze new grants while the caller attempts a synchronous pool reset.

        The scheduler must not allocate or yield to another pool mutator inside
        this scope. The yielded flag says whether external ownership is clear.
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
        self._stats.inc("reader_granted_rows", len(grant.rows))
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
            self._log_fallback(request, reason="deadline", positions=waiting.max_blocks)
            self._cancel_queued(waiting)
            waiting.deadline_reported = True
        return 0, False

    def _log_fallback(
        self,
        request: Request,
        *,
        reason: str,
        positions: int = 0,
    ) -> None:
        logger.debug(
            "Peer L1 fallback request=%s positions=%d granted=0 reason=%s",
            request.request_id,
            positions,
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
        keys: list[bytes],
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
                keys,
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
                                (row + 1) * size // self.hash_block_size - 1
                            ],
                            group,
                        )
                        for row in range(first, end)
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
        """Return the longest aligned prefix whose nonlocal blocks fit in the budget."""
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
                local_rows = counts[-1] - counts[min(start - first, len(counts) - 1)]
                required += end - start - local_rows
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
                queued.keys,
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
            positions=len(queued.positions),
        )
        return 0, False

    def match(self, request: Request, local_tokens: int) -> tuple[int | None, bool]:
        """Return extra prefix tokens and whether the worker must load asynchronously.

        `None` tokens asks the scheduler to retry a busy or deferred owner.
        The first acquire starts a shared RPC deadline across owners. A selected
        grant pins all requested rows.
        """
        if self.decode_only or request.skip_reading_external_kv:
            return 0, False
        rpc_deadline: float | None = None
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
        available = []
        for peer in range(len(self._channels)):
            if waiting is not None and peer in waiting.generations:
                if replica.generation(peer) <= waiting.generations[peer]:
                    continue
                del waiting.generations[peer]
            available.append(peer)
        if not available:
            return None, False
        fallback_reason, fallback_positions = "no_match", 0
        eligible = []
        for peer in available:
            if self._rdma_blocked(peer, request.request_id):
                if self._rdma_failed.get(request.request_id, False):
                    fallback_reason = "rdma_request_failed"
                elif self._rdma_disabled:
                    fallback_reason = "rdma_quarantine_budget"
                else:
                    fallback_reason = "rdma_cooldown"
            elif self._control_blocked(peer):
                fallback_reason = "control_backoff"
            else:
                eligible.append(peer)

        group_suffixes = self._group_suffixes
        hash_block_size = self.hash_block_size
        peer_keys: list[dict[BlockHash, bytes]] = [{} for _ in group_suffixes]
        local: dict[tuple[BlockHash, int], bool] = {}
        remote: dict[tuple[BlockHash, int], np.ndarray] = {}

        def key_of(h: BlockHash, group: int) -> bytes:
            cache = peer_keys[group]
            key = cache.get(h)
            if key is None:
                cache[h] = key = peer_key(h + group_suffixes[group])
            return key

        def is_local(h: BlockHash, group: int) -> bool:
            if local_tokens == 0:
                return False
            pair = (h, group)
            if pair not in local:
                local[pair] = self._local(h, group, local_tokens)
            return local[pair]

        # Full groups bound the prefix. Walk starts across groups so that a
        # cold placement miss also bounds the work done to construct keys.
        full_sizes = self._full_block_sizes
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
        full_checked: dict[tuple[BlockHash, int], int] = {}
        num_checked = 0
        bounds = dict.fromkeys(eligible, limit)
        alive = eligible
        while alive:
            chunk = list(islice(starts, MATCH_CHUNK))
            if not chunk:
                break
            keys, block_starts = [], []
            for start, group, size in chunk:
                h = request.block_hashes[(start + size) // hash_block_size - 1]
                if start < local_tokens and is_local(h, group):
                    continue
                keys.append(key_of(h, group))
                block_starts.append(start)
                full_checked[h, group] = start
            num_checked += len(keys)
            misses = replica.first_misses(
                keys, np.asarray(block_starts, dtype=np.int64), alive
            )
            remaining = []
            for peer, miss in zip(alive, misses, strict=True):
                if miss < 0:
                    remaining.append(peer)
                else:
                    bounds[peer] = int(miss)
            alive = remaining
        selected = None
        order = sorted(
            eligible,
            key=lambda peer: (
                int(self._channels[peer].lease_s is not None),
                -bounds[peer],
                (peer - self._round_robin) % len(self._channels),
            ),
        )
        best = local_tokens
        sliding_counts = None
        expired = False
        full_prefix_verified = (
            bool(full_sizes)
            and num_checked == len(full_checked)
            and local_tokens % self.alignment == 0
        )
        for peer in order:
            if rpc_deadline is not None and monotonic() >= rpc_deadline:
                fallback_reason = "rpc_deadline"
                expired = True
                break
            if bounds[peer] <= best:
                continue

            def presence(h: BlockHash, group: int, peer_index: int = peer) -> bool:
                if is_local(h, group):
                    return True
                pair = (h, group)
                if pair in full_checked:
                    return full_checked[pair] < bounds[peer_index]
                if pair not in remote:
                    remote[pair] = replica.query([key_of(h, group)])[0]
                return bool(remote[pair][peer_index])

            source = self._members[peer]
            decode_source = source.role == "decode"
            advertised_pin_window = replica.window(peer)
            row_limit = min(self.pin_window, self.pin_cap)
            capacity_limited = False
            if decode_source:
                capacity = replica.capacity(peer)
                if capacity == 0:
                    fallback_reason = "owner_capacity"
                    continue
                capacity_limited = capacity < row_limit
                row_limit = min(row_limit, capacity)
            if sliding_counts is None:
                if full_prefix_verified and local_tokens:
                    # first_misses only checked rows beyond the local prefix.
                    full_prefix_verified = all(
                        is_local(
                            request.block_hashes[end // self.hash_block_size - 1], g
                        )
                        for g, size in full_sizes
                        for end in range(size, local_tokens + 1, size)
                    )
                sliding_counts = self._local_sliding_counts(
                    request, local_tokens, is_local
                )
            length = self._full_budget(
                bounds[peer], local_tokens, row_limit, sliding_counts
            )
            requested_positions = None
            budget_truncated = length < bounds[peer]
            while length > local_tokens:
                length, hashes = self._lookup.find_longest_cache_hit(
                    request.block_hashes,
                    length,
                    presence,
                    num_request_tokens=request.num_tokens,
                    verified_full_groups=self._full_groups
                    if full_prefix_verified
                    else (),
                )
                positions = tuple(
                    (g, index)
                    for g, group_hashes in enumerate(hashes)
                    for index, h in enumerate(group_hashes)
                    if h is not None and not is_local(h, g)
                )
                if requested_positions is None:
                    requested_positions = len(positions)
                if len(positions) <= row_limit:
                    break
                length = (length // self.alignment - 1) * self.alignment
            granted_positions = len(positions) if length > local_tokens else 0
            fallback_positions = max(fallback_positions, requested_positions or 0)
            if budget_truncated or (
                requested_positions is not None
                and requested_positions > granted_positions
            ):
                if capacity_limited:
                    reason = "protected_cap"
                elif self.pin_window <= self.pin_cap:
                    reason = "window"
                else:
                    reason = "pin_cap"
                fallback_reason = reason
                self._stats.inc("reader_truncations", reason=reason)
                logger.debug(
                    "Peer L1 truncation request=%s granted=%d reason=%s",
                    request.request_id,
                    granted_positions,
                    reason,
                )
            if length <= best:
                continue
            if (
                self._channels[peer].lease_s is not None
                and length - best < MIN_GAIN_BLOCKS * self.alignment
            ):
                continue
            keys = []
            for group, index in positions:
                block_hash = hashes[group][index]
                assert block_hash is not None
                keys.append(key_of(block_hash, group))
            if keys:
                if rpc_deadline is None:
                    rpc_deadline = monotonic() + RPC_TIMEOUT_MS / 1000
                try:
                    grant = self._acquire(
                        peer,
                        keys,
                        rpc_deadline,
                        defer=selected is None
                        and (len(keys) > advertised_pin_window or decode_source),
                    )
                except _LookupExpired:
                    fallback_reason = "rpc_deadline"
                    expired = True
                    break
                except OwnerDeferred as deferred:
                    if waiting is None:
                        waiting = _Waiting(
                            deadline=monotonic() + BUSY_TIMEOUT_S, generations={}
                        )
                        self._waiting[request.request_id] = waiting
                    waiting.generations[peer] = deferred.generation
                    waiting.max_blocks = max(waiting.max_blocks, len(positions))
                    waiting.queued = _Queued(
                        peer=peer,
                        sequence=deferred.sequence,
                        keys=keys,
                        tokens=length,
                        local_tokens=local_tokens,
                        positions=positions,
                        acquired_before=deferred.acquired_before,
                    )
                    return None, False
                except OwnerGated:
                    fallback_reason = "gate"
                    continue
                except OwnerBusy as busy:
                    if waiting is None:
                        waiting = _Waiting(
                            deadline=monotonic() + BUSY_TIMEOUT_S, generations={}
                        )
                        self._waiting[request.request_id] = waiting
                    # A reply can reveal a smaller window than a stale replica.
                    # Retry once that generation (and its budget) is visible.
                    waiting.generations[peer] = busy.generation - int(
                        busy.window < advertised_pin_window
                    )
                    waiting.max_blocks = max(waiting.max_blocks, len(positions))
                    continue
                if grant is not None:
                    if selected is not None:
                        self._channels[selected.peer].cancel_unsubmitted(
                            selected.grant.sequence
                        )
                    # A stale peer must not hide the next complete candidate.
                    best = length
                    selected = _Selected(length, peer, positions, grant)
                else:
                    fallback_reason = "authorization"
        if expired:
            self._cancel_queued(waiting)
            self._waiting.pop(request.request_id, None)
            waiting = None
        if selected is not None:
            length, peer, positions, grant = selected
            return self._accept(request, local_tokens, peer, grant, length, positions)
        if waiting is not None and waiting.generations:
            return None, False
        self._log_fallback(
            request,
            reason=fallback_reason,
            positions=fallback_positions,
        )
        self._waiting.pop(request.request_id, None)
        return 0, False

    def allocated(self, request: Request, blocks: KVCacheBlocks, tokens: int) -> None:
        """Pair source rows with allocated targets, or cancel an unused hit."""
        read = self._reads.get(request.request_id)
        if read is None:
            return
        if tokens == 0 and read.job is None:
            self._reads.pop(request.request_id)
            self._channels[read.peer].cancel_unsubmitted(read.grant.sequence)
            return
        if tokens != read.tokens:
            raise RuntimeError("Peer L1 allocation differs from the acquired prefix")
        ids = blocks.get_block_ids()
        plan = tuple(
            (group, src, ids[group][index])
            for (group, index), src in zip(read.positions, read.grant.rows, strict=True)
            if ids[group][index] != NULL_BLOCK_ID
        )
        if len(plan) != len(read.positions):
            raise RuntimeError("Peer L1 required a null destination block")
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
        """Emit copy jobs and reconcile native pins with pool references atomically.

        No pool allocation may interleave with the deferred-row snapshot,
        absorb actions and reserve update. Unallocated grants are cancelled.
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
            free_blocks=pool.free_block_queue.num_free_blocks,
            in_use_rows=[
                row for row in owner.deferred_rows() if pool.blocks[row].ref_cnt > 0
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
        physical_free = pool.free_block_queue.num_free_blocks
        owner_stats = owner.absorb_stats()
        if (
            self.decode_only
            or min(self.pin_window, physical_free // _RESERVE_DIVISOR)
            > owner_stats["owner_effective_window"]
        ):
            owner.complete_absorb(physical_free)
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
        """Apply worker results before core releases failed receive targets.

        Quarantine takes extra target references independently of the request.
        Only aliases covered by the completed-step watermark are published.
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
        for transfer, quarantined_rows in meta.quarantined.items():
            if transfer not in self._quarantined:
                blocks = tuple(self._pool.blocks[row] for row in set(quarantined_rows))
                self._pool.touch(blocks)
                self._quarantined[transfer] = blocks
                self._quarantine_rows += len(blocks)
                logger.error(
                    "Peer L1 quarantined transfer=%s rows=%d; "
                    "retaining targets until drain",
                    transfer,
                    len(blocks),
                )
        for transfer in meta.drained:
            blocks = self._quarantined.pop(transfer, ())
            self._pool.free_blocks(blocks)
            self._quarantine_rows -= len(blocks)
        self._stats.gauge("reader_quarantine_refs", self._quarantine_rows)
        disabled = self._quarantine_rows > self._quarantine_limit
        if disabled and not self._rdma_disabled:
            logger.error(
                "Peer L1 RDMA disabled: quarantined rows=%d limit=%d; "
                "inspect RDMA failures",
                self._quarantine_rows,
                self._quarantine_limit,
            )
        self._rdma_disabled = disabled
        self._stats.gauge("reader_rdma_quarantine_disabled", int(self._rdma_disabled))

    def _publish_completed(self, completed_step: int) -> None:
        assert self._owner is not None
        keys, rows, drained = [], [], []
        for row, (first_step, aliases) in self._pending.items():
            if first_step > completed_step:
                break
            if isinstance(aliases, dict):
                for key, step in list(aliases.items()):
                    if step <= completed_step:
                        keys.append(key)
                        rows.append(row)
                        del aliases[key]
                if aliases:
                    continue
            else:
                keys.append(aliases)
                rows.append(row)
            drained.append(row)
        if len(drained) == len(self._pending):
            self._pending.clear()
        else:
            for row in drained:
                del self._pending[row]
        if keys:
            self._owner.publish(list(map(peer_key, keys)), rows)

    def finished(self, request_id: str) -> None:
        """Cancel unsubmitted grants; submitted copies keep their cleanup state."""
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
        """Stop services after the caller has stopped engine hooks and pool work."""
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
