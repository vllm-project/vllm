# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bindings for the peer directory, placement replica and cleanup queue."""

import ctypes
import hashlib
import shlex
import shutil
import struct
from collections.abc import Callable, Sequence
from enum import IntEnum
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from vllm import envs
from vllm.logger import init_logger

if TYPE_CHECKING:
    from .data import PeerMemory

logger = init_logger(__name__)


# Must match Operation in native/wire.h.
class Operation(IntEnum):
    RELEASE = 3
    CANCEL = 4
    CLEANUPS = 6
    ACQUIRE_EXACT = 7
    HELLO = 8
    ACQUIRE_LEASED = 9
    SUBSCRIBE = 10
    ACQUIRE_DEFERRED = 11
    ACQUIRE_DEFERRED_LEASED = 12
    MEMBERS = 13


# Must match RetireMode in native/wire.h.
RETIRE_UNPUBLISH_ONLY = 0
RETIRE_WITHHOLD = 1
RETIRE_ADOPT_REFERENCE = 2

# Must match RetireResult::TakeReference in native/wire.h.
RETIRE_TAKE_REFERENCE = 2


# Must match AbsorbAction in native/wire.h, in the same order as AbsorbActions.
ABSORB_TOUCH = 1
ABSORB_FREE = 2
ABSORB_RETURN_WITHHELD = 3
ABSORB_FREE_SERVED = 4

# Control reply format in native/wire.h (kControlReplyWords through kGrantGated).
CONTROL_REPLY_WORDS = 2
CONTROL_REPLY_BASE = -3
GRANT_QUEUED = -1
GRANT_GATED = -2


# Must match kRpcFailed and kRpcEpochChanged in native/wire.h.
class RpcResult(IntEnum):
    FAILED = -1
    EPOCH_CHANGED = -2


class AbsorbActions(NamedTuple):
    touch: list[int]
    free: list[int]
    return_withheld: list[int]
    free_served: list[int]


RPC_TIMEOUT_MS = 50
# Retain IPC pins long enough for a reader to finish its local copy.
IPC_LEASE_MS = 1000
_DEFAULT_PIN_CAP = 4096
_DEFAULT_PIN_WINDOW = 512
_DEFAULT_LOG_CAPACITY = 1 << 20
# One native key holds a SHA-256 credential.
CREDENTIAL_BYTES = 32
# The HELLO and MEMBERS buffer includes an eight-byte length word.
_MAX_DESCRIPTOR_BYTES = 512 << 10
# Sizes of Envelope + Frame and Event in native/wire.h.
_FEED_HEADER_BYTES = 24 + 64
_EVENT_BYTES = 24
_MAX_DELTA_EVENTS = 1 << 20
# The native owner uses UINT64_MAX for an unbounded budget.
_NO_LIMIT = (1 << 64) - 1
# Converting short batches once costs less than building four NumPy masks.
_BULK_ABSORB_WORDS = 512
# The native fast path encodes eligible peers in one uint64.
_PEER_MASK_BITS = 64
# Empty absorbs need a valid zero-length range for the native owner.
_EMPTY_BLOCK_IDS = np.frombuffer(b"", dtype=np.int64)


@lru_cache(maxsize=1)
def library():
    from torch.utils.cpp_extension import get_cxx_compiler, is_ninja_available, load

    compiler = shlex.split(get_cxx_compiler())
    if not compiler or shutil.which(compiler[0]) is None:
        raise RuntimeError(
            "PeerL1Connector requires a C++17 compiler. Install one or set CXX."
        )
    if not is_ninja_available():
        raise RuntimeError(
            "PeerL1Connector requires Ninja to build its native library."
        )
    source_dir = Path(__file__).with_suffix("")
    digest = hashlib.sha256()
    for path in sorted(source_dir.rglob("*")):
        if path.suffix in (".h", ".cpp"):
            digest.update(path.relative_to(source_dir).as_posix().encode() + b"\0")
            digest.update(path.read_bytes() + b"\0")
    name = f"vllm_peer_l1_{digest.hexdigest()[:12]}"
    build_directory = Path(envs.VLLM_CACHE_ROOT) / "peer_l1" / name
    build_directory.mkdir(parents=True, exist_ok=True)
    load(
        name=name,
        sources=[str(source_dir / "c_api.cpp")],
        build_directory=str(build_directory),
        extra_cflags=["-std=c++17", "-O3", "-pthread"],
        extra_ldflags=["-pthread"],
        with_cuda=False,
        is_python_module=False,
    )
    lib = ctypes.CDLL(str(build_directory / f"{name}.so"))
    ptr, u64, size = ctypes.c_void_p, ctypes.c_uint64, ctypes.c_size_t
    string, integer = ctypes.c_char_p, ctypes.c_int
    signatures = {
        "owner_start": [
            string,
            u64,
            u64,
            u64,
            u64,
            integer,
            u64,
            u64,
            ptr,
            ptr,
            ptr,
            u64,
        ],
        "owner_gate": [ptr, integer],
        "owner_stop": [ptr],
        "owner_set_descriptors": [ptr, ptr, size, ptr, size],
        "owner_publish": [ptr, ptr, ptr, size],
        "owner_retire": [ptr, ctypes.c_int64, integer],
        "owner_retire_popped": [ptr, ptr, size],
        "owner_absorb": [ptr, ptr, size, ptr, u64, ptr, size, u64],
        "owner_deferred_block_ids": [ptr, ptr, size],
        "owner_complete_absorb": [ptr, u64, ptr],
        "owner_trim_reserve": [ptr, u64],
        "owner_reserve": [ptr],
        "owner_pending": [ptr],
        "owner_refs": [ptr],
        "owner_wake_fd": [ptr],
        "owner_freeze": [ptr],
        "owner_thaw": [ptr, integer],
        "owner_rpc": [string, u64, u64, u64, u64, ptr, ptr, size, integer, ptr],
        "replica_start": [ptr, ptr, ptr, size, ptr],
        "feed_replica_start": [string, u64, ptr, ptr, size, ptr, ptr, size],
        "relay_start": [string, ptr, ptr, ptr, size, ptr, size, ptr],
        "relay_check": [ptr],
        "relay_stop": [ptr],
        "replica_stop": [ptr],
        "replica_take_feed_frames": [ptr],
        "replica_take_invalidations": [ptr, ptr],
        "replica_generation": [ptr, size],
        "replica_pin_window": [ptr, size],
        "replica_capacity": [ptr, size],
        "replica_query": [ptr, ptr, size, ptr],
        "replica_first_misses": [ptr, ptr, ptr, size, u64, ptr],
        "replica_query_any": [ptr, ptr, size, ptr],
        "cleanup_start": [integer],
        "cleanup_stop": [ptr],
        "cleanup_drain": [ptr],
        "cleanup_pending": [ptr],
        "cleanup_create": [ptr, string, u64, u64, u64, u64, u64, ptr, ptr],
    }
    lib.l1_owner_stat_schema.argtypes = []
    lib.l1_owner_stat_schema.restype = ctypes.c_char_p
    lib.l1_owner_error.restype = ctypes.c_char_p

    def check(result, function, args):
        if result < 0:
            raise RuntimeError(lib.l1_owner_error().decode())
        return result

    for name, args in signatures.items():
        function = getattr(lib, f"l1_{name}")
        function.argtypes = args
        function.restype = ctypes.c_int64
        # RPC callers distinguish transport failure from an epoch change.
        if name != "owner_rpc":
            function.errcheck = check
    lib.l1_cleanup_enqueue.argtypes = [ptr]
    lib.l1_cleanup_enqueue.restype = None
    return lib


def peer_key_array(peer_keys: list[bytes]) -> np.ndarray:
    return np.frombuffer(b"".join(peer_keys), dtype=np.uint64).reshape(-1, 4)


def credential_array(credential: bytes) -> np.ndarray:
    if len(credential) != CREDENTIAL_BYTES:
        raise ValueError("Peer L1 credentials must contain 32 bytes.")
    return np.frombuffer(credential, dtype=np.uint64)


class DescriptorEpochChanged(ConnectionError):
    """The descriptor endpoint now serves another owner incarnation."""


def fetch_descriptor(
    endpoint: str,
    epoch: int,
    *,
    members: bool = False,
    credential: bytes,
    timeout_ms: int = RPC_TIMEOUT_MS,
) -> bytes:
    out = np.empty(_MAX_DESCRIPTOR_BYTES // 8, dtype=np.int64)
    auth = credential_array(credential)
    n = library().l1_owner_rpc(
        endpoint.encode(),
        Operation.MEMBERS if members else Operation.HELLO,
        epoch,
        0,
        0,
        0,
        out.ctypes.data,
        len(out),
        timeout_ms,
        auth.ctypes.data,
    )
    if n == RpcResult.EPOCH_CHANGED:
        raise DescriptorEpochChanged("Peer L1 descriptor epoch changed.")
    if n <= 0 or not 0 <= out[0] <= (n - 1) * 8:
        raise ConnectionError(
            "Peer L1 descriptor is unavailable or the request is unauthorized."
        )
    return out[1:n].tobytes()[: int(out[0])]


def _blob_words(data: bytes) -> np.ndarray:
    if len(data) > _MAX_DESCRIPTOR_BYTES - 8:
        raise ValueError("Peer L1 descriptor and length field exceed 512 KiB.")
    return np.frombuffer(
        struct.pack("<Q", len(data)) + data + bytes(-len(data) % 8), dtype=np.int64
    )


class NativeOwner:
    """The scheduler owns the block pool.

    The native service can grant pins between scheduler calls.
    """

    def __init__(
        self,
        endpoint: str,
        epoch: int,
        num_blocks: int,
        *,
        pin_cap: int = _DEFAULT_PIN_CAP,
        pin_window: int = _DEFAULT_PIN_WINDOW,
        lease_ms: int = IPC_LEASE_MS,
        log_capacity: int = _DEFAULT_LOG_CAPACITY,
        initial_pin_window: int | None = None,
        protected_cap: int | None = None,
        credential: bytes,
        clock: Callable[[], float] | None = None,
    ):
        if min(num_blocks, pin_cap, pin_window, lease_ms, log_capacity) <= 0:
            raise ValueError("Peer L1 owner limits must be positive.")
        if initial_pin_window is not None and not 0 <= initial_pin_window <= pin_window:
            raise ValueError("initial_pin_window must be between zero and pin_window.")
        if protected_cap is not None and protected_cap < 0:
            raise ValueError("protected_cap must be nonnegative.")
        self.endpoint = endpoint
        self.epoch = epoch
        self._lib = library()
        # Per-block publication flags followed by the deferred-grants-queued byte.
        self._published = bytearray(num_blocks + 1)
        self._published_buffer = (ctypes.c_uint8 * (num_blocks + 1)).from_buffer(
            self._published
        )
        self.published_blocks = memoryview(self._published)[:num_blocks].toreadonly()
        auth = credential_array(credential)
        self._clock = (
            ctypes.CFUNCTYPE(ctypes.c_int64)(lambda: int(clock() * 1_000_000_000))
            if clock is not None
            else None
        )
        self._handle = self._lib.l1_owner_start(
            endpoint.encode(),
            epoch,
            num_blocks,
            pin_cap,
            pin_window,
            lease_ms,
            log_capacity,
            pin_window if initial_pin_window is None else initial_pin_window,
            ctypes.addressof(self._published_buffer),
            auth.ctypes.data,
            self._clock,
            _NO_LIMIT if protected_cap is None else protected_cap,
        )
        self._absorbed = np.empty(num_blocks * 2, dtype=np.int64)
        self.stat_schema = [
            line.split(":")
            for line in self._lib.l1_owner_stat_schema().decode().splitlines()
        ]
        self._stats = np.zeros(len(self.stat_schema), dtype=np.uint64)
        self._deferred_snapshot = 0

    @property
    def wake_fd(self) -> int:
        return self._lib.l1_owner_wake_fd(self._handle)

    def set_descriptors(self, descriptor: bytes, members: bytes) -> None:
        h, m = _blob_words(descriptor), _blob_words(members)
        self._lib.l1_owner_set_descriptors(
            self._handle, h.ctypes.data, len(h), m.ctypes.data, len(m)
        )

    @property
    def refs(self) -> int:
        return self._lib.l1_owner_refs(self._handle)

    def publish(self, peer_keys: list[bytes], block_ids: list[int]) -> None:
        if len(peer_keys) != len(block_ids):
            raise ValueError("Peer L1 requires one block ID per peer key.")
        peer_key_words = peer_key_array(peer_keys)
        block_id_array = np.asarray(block_ids, dtype=np.int64)
        self._lib.l1_owner_publish(
            self._handle,
            peer_key_words.ctypes.data,
            block_id_array.ctypes.data,
            len(block_ids),
        )

    def retire(self, block_id: int, mode: int) -> int:
        return self._lib.l1_owner_retire(self._handle, block_id, mode)

    def retire_popped(self, block_ids: list[int]) -> set[int]:
        """Unpublish the popped blocks and return the IDs still pinned by readers."""
        block_id_array = np.asarray(block_ids, dtype=np.int64)
        n = self._lib.l1_owner_retire_popped(
            self._handle, block_id_array.ctypes.data, len(block_id_array)
        )
        return set(block_id_array[:n].tolist())

    def absorb(
        self,
        num_free_blocks: int | None = None,
        *,
        in_use_block_ids: list[int] | None = None,
    ) -> AbsorbActions:
        """Return the pool actions needed for outstanding pins and releases.

        Apply them before allocating again so the deferred snapshot stays valid.
        """
        if num_free_blocks is not None and num_free_blocks < 0:
            raise ValueError("Peer L1 free block count must be nonnegative.")
        if in_use_block_ids is None:
            self.deferred_block_ids()
        in_use = (
            np.asarray(in_use_block_ids, dtype=np.int64)
            if in_use_block_ids
            else _EMPTY_BLOCK_IDS
        )
        n = self._lib.l1_owner_absorb(
            self._handle,
            self._absorbed.ctypes.data,
            self._absorbed.size,
            self._stats.ctypes.data,
            _NO_LIMIT if num_free_blocks is None else num_free_blocks,
            in_use.ctypes.data,
            len(in_use),
            self._deferred_snapshot,
        )
        self._deferred_snapshot = 0
        if n < _BULK_ABSORB_WORDS:
            result = AbsorbActions([], [], [], [])
            if n == 0:
                return result
            words = iter(self._absorbed[:n].tolist())
            for action, block_id in zip(words, words):
                result[action - ABSORB_TOUCH].append(block_id)
            return result
        actions = self._absorbed[:n:2]
        block_ids = self._absorbed[1:n:2]
        return AbsorbActions(
            block_ids[actions == ABSORB_TOUCH].tolist(),
            block_ids[actions == ABSORB_FREE].tolist(),
            block_ids[actions == ABSORB_RETURN_WITHHELD].tolist(),
            block_ids[actions == ABSORB_FREE_SERVED].tolist(),
        )

    @property
    def has_deferred_blocks(self) -> bool:
        return bool(self._published[-1])

    def deferred_block_ids(self) -> list[int]:
        if not self._handle:
            raise RuntimeError("Peer L1 handle is closed.")
        if not self.has_deferred_blocks:
            self._deferred_snapshot = 0
            return []
        n = self._lib.l1_owner_deferred_block_ids(
            self._handle, self._absorbed.ctypes.data, self._absorbed.size
        )
        self._deferred_snapshot = int(self._absorbed[0])
        return self._absorbed[1:n].tolist()

    def absorb_stats(self) -> dict[str, int]:
        return dict(
            zip(
                (entry[0] for entry in self.stat_schema),
                self._stats.tolist(),
                strict=True,
            )
        )

    def complete_absorb(self, num_free_blocks: int) -> None:
        if num_free_blocks < 0:
            raise ValueError("Peer L1 free block count must be nonnegative.")
        self._lib.l1_owner_complete_absorb(
            self._handle, num_free_blocks, self._stats.ctypes.data
        )

    def set_gate(self, open: bool) -> None:
        self._lib.l1_owner_gate(self._handle, open)

    def admission_reserve(self, max_reserve: int | None = None) -> int:
        if max_reserve is None or max_reserve < 0:
            return self._lib.l1_owner_reserve(self._handle)
        return self._lib.l1_owner_trim_reserve(self._handle, max_reserve)

    def pending(self) -> bool:
        return bool(self._lib.l1_owner_pending(self._handle))

    def freeze(self) -> bool:
        return bool(self._lib.l1_owner_freeze(self._handle))

    def thaw(self, *, clear: bool = False) -> None:
        self._lib.l1_owner_thaw(self._handle, clear)

    def close(self) -> None:
        if self._handle:
            self._lib.l1_owner_stop(self._handle)
            self._handle = 0


class ReplicaPeer(NamedTuple):
    endpoint: str
    epoch: int
    peer_key_limit: int

    @classmethod
    def from_member(cls, m: "PeerMemory") -> "ReplicaPeer":
        return cls(m.endpoint, m.epoch, m.num_blocks * max(1, len(m.geometry)))


def _owner_arrays(peers: Sequence[tuple[str, int, int]]):
    endpoints = (ctypes.c_char_p * len(peers))(
        *(endpoint.encode() for endpoint, _, _ in peers)
    )
    epochs = np.asarray([epoch for _, epoch, _ in peers], dtype=np.uint64)
    peer_key_limits = np.asarray([limit for _, _, limit in peers], dtype=np.uint64)
    return endpoints, epochs, peer_key_limits


class PlacementRelay:
    """Serve placement for an ordered list of owners on one feed endpoint."""

    def __init__(
        self,
        endpoint: str,
        owners: Sequence[tuple[str, int, int]],
        *,
        credential: bytes,
        backlog_bytes: int | None = None,
    ):
        if backlog_bytes is None:
            snapshots = sum(
                _FEED_HEADER_BYTES + _EVENT_BYTES * limit for _, _, limit in owners
            )
            max_delta = _FEED_HEADER_BYTES + _EVENT_BYTES * _MAX_DELTA_EVENTS
            backlog_bytes = snapshots + max(snapshots // 4, max_delta)
        if not 0 < backlog_bytes <= _NO_LIMIT:
            raise ValueError("Peer L1 reader backlog must be a positive byte count.")
        self._lib = library()
        endpoints, epochs, limits = _owner_arrays(owners)
        auth = credential_array(credential)
        session = ctypes.c_uint64()
        self._handle = self._lib.l1_relay_start(
            endpoint.encode(),
            endpoints,
            epochs.ctypes.data,
            limits.ctypes.data,
            len(owners),
            auth.ctypes.data,
            backlog_bytes,
            ctypes.byref(session),
        )
        self.session = session.value

    def check(self) -> None:
        self._lib.l1_relay_check(self._handle)

    def close(self) -> None:
        if self._handle:
            handle, self._handle = self._handle, 0
            self._lib.l1_relay_stop(handle)


class PlacementReplica:
    """A subscription thread updates the placement hints used by the scheduler.

    Readers must obtain a grant from the owner before copying.
    """

    @classmethod
    def for_members(
        cls, members: Sequence["PeerMemory"], credential: bytes
    ) -> "PlacementReplica":
        return cls(
            [ReplicaPeer.from_member(m) for m in members],
            credential=credential,
        )

    def __init__(
        self,
        peers: Sequence[tuple[str, int, int]],
        *,
        credential: bytes,
        feed: tuple[str, int] | None = None,
        peer_slots: Sequence[int | None] | None = None,
    ):
        self._lib = library()
        self._num_peers = len(peers)
        endpoints, epochs, peer_key_limits = _owner_arrays(peers)
        auth = credential_array(credential)
        args = (
            epochs.ctypes.data,
            peer_key_limits.ctypes.data,
            len(peers),
            auth.ctypes.data,
        )
        if feed is None:
            self._handle = self._lib.l1_replica_start(endpoints, *args)
        else:
            endpoint, session = feed
            if peer_slots is None:
                peer_slots = range(len(peers))
            self._num_peers = len(peer_slots)
            mapping = np.full(len(peers), -1, dtype=np.int64)
            for peer, slot in enumerate(peer_slots):
                if slot is not None:
                    if not 0 <= slot < len(peers) or mapping[slot] != -1:
                        raise ValueError("Invalid Peer L1 feed slot mapping.")
                    mapping[slot] = peer
            self._invalidated = np.empty(self._num_peers, dtype=np.int64)
            self._handle = self._lib.l1_feed_replica_start(
                endpoint.encode(), session, *args, mapping.ctypes.data, self._num_peers
            )

    def take_feed_frames(self) -> int:
        return self._lib.l1_replica_take_feed_frames(self._handle)

    def take_invalidations(self) -> list[int]:
        n = self._lib.l1_replica_take_invalidations(
            self._handle, self._invalidated.ctypes.data
        )
        return self._invalidated[:n].tolist() if n else []

    def generation(self, peer: int) -> int:
        return self._lib.l1_replica_generation(self._handle, peer)

    def pin_window(self, peer: int) -> int:
        return self._lib.l1_replica_pin_window(self._handle, peer)

    def capacity(self, peer: int) -> int:
        return self._lib.l1_replica_capacity(self._handle, peer)

    def query(self, peer_keys: list[bytes]) -> np.ndarray:
        """Return a boolean presence matrix indexed by peer key and peer."""
        peer_key_words = peer_key_array(peer_keys)
        peer_key_prefixes = np.ascontiguousarray(peer_key_words[:, 0])
        result = np.empty((len(peer_keys), self._num_peers), dtype=np.uint8)
        self._lib.l1_replica_query(
            self._handle,
            peer_key_prefixes.ctypes.data,
            len(peer_keys),
            result.ctypes.data,
        )
        return result

    def first_misses(
        self, peer_keys: list[bytes], starts: np.ndarray, peers: list[int]
    ) -> np.ndarray:
        """Return the first missing block start for each eligible peer, or -1 if every
        block is present.
        """
        if len(peer_keys) != len(starts):
            raise ValueError("Peer L1 requires one block start per peer key.")
        starts = np.ascontiguousarray(starts, dtype=np.int64)
        if not peer_keys or not peers:
            return np.full(len(peers), -1, dtype=np.int64)
        if self._num_peers > _PEER_MASK_BITS:
            missing = self.query(peer_keys)[:, peers] == 0
            return np.where(missing.any(axis=0), starts[missing.argmax(axis=0)], -1)
        peer_key_prefixes = np.ascontiguousarray(peer_key_array(peer_keys)[:, 0])
        result = np.full(self._num_peers, -1, dtype=np.int64)
        self._lib.l1_replica_first_misses(
            self._handle,
            peer_key_prefixes.ctypes.data,
            starts.ctypes.data,
            len(peer_keys),
            sum(1 << peer for peer in set(peers)),
            result.ctypes.data,
        )
        return result[peers]

    def try_query_any(self, peer_keys: list[bytes]) -> np.ndarray | None:
        """Check each peer key across all peers.

        Return None when the snapshot is incomplete or locked.
        """
        peer_key_words = peer_key_array(peer_keys)
        peer_key_prefixes = np.ascontiguousarray(peer_key_words[:, 0])
        result = np.empty(len(peer_keys), dtype=np.uint8)
        acquired = self._lib.l1_replica_query_any(
            self._handle,
            peer_key_prefixes.ctypes.data,
            len(peer_keys),
            result.ctypes.data,
        )
        return result if acquired else None

    def close(self) -> None:
        if self._handle:
            self._lib.l1_replica_stop(self._handle)
            self._handle = 0


class CleanupQueue:
    """A native sender delivers releases queued by the scheduler or by GPU callbacks.

    All callbacks must finish before the queue closes.
    """

    def __init__(self, timeout_ms: int = RPC_TIMEOUT_MS, *, credential: bytes):
        self.credential = credential
        self._credential = credential_array(credential)
        self._lib = library()
        self._handle = self._lib.l1_cleanup_start(timeout_ms)

    @property
    def callback_address(self) -> int:
        address = ctypes.cast(self._lib.l1_cleanup_enqueue, ctypes.c_void_p).value
        assert address is not None
        return address

    @property
    def pending(self) -> int:
        return self._lib.l1_cleanup_pending(self._handle)

    def create(
        self,
        endpoint: str,
        epoch: int,
        reader: int,
        sequence: int,
        *,
        consumed: bool = False,
        next_node: int = 0,
        lease_ms: int = 0,
    ) -> int:
        return self._lib.l1_cleanup_create(
            self._handle,
            endpoint.encode(),
            Operation.RELEASE if consumed else Operation.CANCEL,
            epoch,
            reader,
            sequence,
            lease_ms,
            next_node,
            self._credential.ctypes.data,
        )

    def enqueue(self, node: int) -> None:
        if not self._handle:
            raise RuntimeError("Peer L1 handle is closed.")
        self._lib.l1_cleanup_enqueue(node)

    def close(self, *, drain: bool = False) -> None:
        if self._handle:
            try:
                if drain:
                    remaining = self._lib.l1_cleanup_drain(self._handle)
                    if remaining:
                        logger.warning(
                            "Peer L1 cleanup drain timed out. outstanding_cleanups=%d",
                            remaining,
                        )
            finally:
                self._lib.l1_cleanup_stop(self._handle)
                self._handle = 0
