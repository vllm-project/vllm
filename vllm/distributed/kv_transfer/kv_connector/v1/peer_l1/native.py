# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native owner and placement bindings for schedulers; cleanup for both processes."""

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
RETIRE_ALIASES_ONLY = 0
RETIRE_WITHHOLD = 1
RETIRE_ADOPT_REFERENCE = 2

# Must match RetireResult in native/wire.h.
RETIRE_FREE = 0
RETIRE_PINNED = 1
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


# Bound synchronous control RPCs on the scheduler thread.
RPC_TIMEOUT_MS = 50
# Retain IPC pins long enough for a reader to finish its local copy.
IPC_LEASE_MS = 1000
# Bound native owner references when constructed without scheduler settings.
_DEFAULT_PIN_CAP = 4096
# Limit immediate pins between absorb steps for a standalone owner.
_DEFAULT_PIN_WINDOW = 512
# Retain a bounded history of placement deltas for subscribers.
_DEFAULT_LOG_CAPACITY = 1 << 20
# One native key holds a SHA-256 credential.
CREDENTIAL_BYTES = 32
# The HELLO and MEMBERS buffer includes an eight-byte length word.
_MAX_DESCRIPTION_BYTES = 512 << 10
# The native owner uses UINT64_MAX for an unbounded budget.
_NO_LIMIT = (1 << 64) - 1
# Converting short batches once costs less than building four NumPy masks.
_BULK_ABSORB_WORDS = 512
# The native fast path encodes eligible peers in one uint64.
_PEER_MASK_BITS = 64
# Empty absorbs need a valid zero-length range for the native owner.
_EMPTY_ROWS = np.frombuffer(b"", dtype=np.int64)


@lru_cache(maxsize=1)
def library():
    """Build/load native control code; may wait on the build lock or compiler."""
    from torch.utils.cpp_extension import get_cxx_compiler, is_ninja_available, load

    compiler = shlex.split(get_cxx_compiler())
    if not compiler or shutil.which(compiler[0]) is None:
        raise RuntimeError("Install a C++17 compiler or set CXX for PeerL1Connector")
    if not is_ninja_available():
        raise RuntimeError("Install ninja to build the PeerL1Connector native library")
    source_dir = Path(__file__).with_suffix("")
    digest = hashlib.sha256()
    for path in sorted(source_dir.rglob("*")):
        if path.suffix in (".h", ".cpp"):
            digest.update(str(path.relative_to(source_dir)).encode() + b"\0")
            digest.update(path.read_bytes() + b"\0")
    name = f"vllm_peer_l1_{digest.hexdigest()[:12]}"
    build_directory = Path(envs.VLLM_CACHE_ROOT) / "peer_l1" / name
    build_directory.mkdir(parents=True, exist_ok=True)
    load(
        name=name,
        sources=[str(source_dir / "owner.cpp")],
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
        "owner_describe": [ptr, ptr, size, ptr, size],
        "owner_publish": [ptr, ptr, ptr, size],
        "owner_retire": [ptr, ctypes.c_int64, integer],
        "owner_retire_popped": [ptr, ptr, size],
        "owner_absorb": [ptr, ptr, size, ptr, u64, ptr, size, u64],
        "owner_deferred_rows": [ptr, ptr, size],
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
        "replica_stop": [ptr],
        "replica_generation": [ptr, size],
        "replica_window": [ptr, size],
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


def key_array(keys: list[bytes]) -> np.ndarray:
    return np.frombuffer(b"".join(keys), dtype=np.uint64).reshape(-1, 4)


def credential_array(credential: bytes) -> np.ndarray:
    if credential and len(credential) != CREDENTIAL_BYTES:
        raise ValueError("Peer credential must contain 32 bytes")
    return np.frombuffer(credential or bytes(CREDENTIAL_BYTES), dtype=np.uint64)


def description(
    endpoint: str,
    epoch: int,
    *,
    members: bool = False,
    credential: bytes = b"",
    timeout_ms: int = RPC_TIMEOUT_MS,
) -> bytes:
    """Fetch HELLO or MEMBERS synchronously, bounded by `timeout_ms`."""
    out = np.empty(_MAX_DESCRIPTION_BYTES // 8, dtype=np.int64)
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
    if n <= 0 or not 0 <= out[0] <= (n - 1) * 8:
        raise ConnectionError("Peer description unavailable or unauthorized")
    return out[1:n].tobytes()[: int(out[0])]


def _blob_words(data: bytes) -> np.ndarray:
    if len(data) > _MAX_DESCRIPTION_BYTES - 8:
        raise ValueError("Peer description exceeds 512 KiB")
    return np.frombuffer(
        struct.pack("<Q", len(data)) + data + bytes(-len(data) % 8), dtype=np.int64
    )


class NativeOwner:
    """Bind scheduler-owned cache rows to a native RPC and subscription service.

    Calls run on the scheduler thread under the native owner's mutex. RPCs
    can grant pins between calls; pool references are reconciled at absorb.
    """

    def __init__(
        self,
        endpoint: str,
        epoch: int,
        rows: int,
        *,
        pin_cap: int = _DEFAULT_PIN_CAP,
        window: int = _DEFAULT_PIN_WINDOW,
        lease_ms: int = IPC_LEASE_MS,
        log_capacity: int = _DEFAULT_LOG_CAPACITY,
        initial_window: int | None = None,
        protected_cap: int | None = None,
        credential: bytes = b"",
        clock: Callable[[], float] | None = None,
    ):
        if min(rows, pin_cap, window, lease_ms, log_capacity) <= 0:
            raise ValueError("Peer L1 owner limits must be positive")
        if initial_window is not None and not 0 <= initial_window <= window:
            raise ValueError("Initial window must be between zero and pin_window")
        if protected_cap is not None and protected_cap < 0:
            raise ValueError("Protected capacity must be nonnegative")
        self.endpoint = endpoint
        self.epoch = epoch
        self._lib = library()
        # Per-row publication flags followed by the deferred-grants-queued byte.
        self._published = bytearray(rows + 1)
        self._published_buffer = (ctypes.c_uint8 * (rows + 1)).from_buffer(
            self._published
        )
        self.published_rows = memoryview(self._published)[:rows].toreadonly()
        auth = credential_array(credential)
        self._clock = (
            ctypes.CFUNCTYPE(ctypes.c_int64)(lambda: int(clock() * 1_000_000_000))
            if clock is not None
            else None
        )
        self._handle = self._lib.l1_owner_start(
            endpoint.encode(),
            epoch,
            rows,
            pin_cap,
            window,
            lease_ms,
            log_capacity,
            window if initial_window is None else initial_window,
            ctypes.addressof(self._published_buffer),
            auth.ctypes.data,
            self._clock,
            _NO_LIMIT if protected_cap is None else protected_cap,
        )
        self._absorbed = np.empty(rows * 2, dtype=np.int64)
        self.stat_schema = [
            line.split(":")
            for line in self._lib.l1_owner_stat_schema().decode().splitlines()
        ]
        self._stats = np.zeros(len(self.stat_schema), dtype=np.uint64)
        self._deferred_snapshot = 0

    @property
    def wake_fd(self) -> int:
        return self._lib.l1_owner_wake_fd(self._handle)

    def describe(self, hello: bytes, members: bytes) -> None:
        h, m = _blob_words(hello), _blob_words(members)
        self._lib.l1_owner_describe(
            self._handle, h.ctypes.data, len(h), m.ctypes.data, len(m)
        )

    @property
    def refs(self) -> int:
        return self._lib.l1_owner_refs(self._handle)

    def publish(self, keys: list[bytes], rows: list[int]) -> None:
        """Expose full-block aliases after the caller proves GPU writes finished."""
        if len(keys) != len(rows):
            raise ValueError("Each peer key needs one row")
        identities = key_array(keys)
        row_ids = np.asarray(rows, dtype=np.int64)
        self._lib.l1_owner_publish(
            self._handle, identities.ctypes.data, row_ids.ctypes.data, len(rows)
        )

    def retire(self, row: int, mode: int) -> int:
        return self._lib.l1_owner_retire(self._handle, row, mode)

    def retire_popped(self, rows: list[int]) -> set[int]:
        """Retire free rows in pool order and return the ones still pinned."""
        row_ids = np.asarray(rows, dtype=np.int64)
        n = self._lib.l1_owner_retire_popped(
            self._handle, row_ids.ctypes.data, len(row_ids)
        )
        return set(row_ids[:n].tolist())

    def absorb(
        self,
        free_blocks: int | None = None,
        *,
        in_use_rows: list[int] | None = None,
    ) -> AbsorbActions:
        """Return rows to touch, free, return from withholding, and free after serving.

        Without a pool policy, newly free served rows are deprioritized:
        after uncached rows, before other cached rows.
        The scheduler must apply all actions without allocation interleaving.
        `in_use_rows` must describe the preceding deferred-row snapshot.
        """
        if free_blocks is not None and free_blocks < 0:
            raise ValueError("Free block count must be nonnegative")
        if in_use_rows is None:
            self.deferred_rows()
        in_use = np.asarray(in_use_rows, dtype=np.int64) if in_use_rows else _EMPTY_ROWS
        n = self._lib.l1_owner_absorb(
            self._handle,
            self._absorbed.ctypes.data,
            self._absorbed.size,
            self._stats.ctypes.data,
            _NO_LIMIT if free_blocks is None else free_blocks,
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
            for action, row in zip(words, words):
                result[action - ABSORB_TOUCH].append(row)
            return result
        actions = self._absorbed[:n:2]
        rows = self._absorbed[1:n:2]
        return AbsorbActions(
            rows[actions == ABSORB_TOUCH].tolist(),
            rows[actions == ABSORB_FREE].tolist(),
            rows[actions == ABSORB_RETURN_WITHHELD].tolist(),
            rows[actions == ABSORB_FREE_SERVED].tolist(),
        )

    @property
    def has_deferred_rows(self) -> bool:
        return bool(self._published[-1])

    def deferred_rows(self) -> list[int]:
        """Snapshot queued candidates before reading their pool refcounts.

        The scheduler must not allocate until `absorb` and its returned pool
        actions are applied; newer queued entries wait for the next snapshot.
        """
        if not self._handle:
            raise RuntimeError("peer L1 handle is closed")
        if not self.has_deferred_rows:
            self._deferred_snapshot = 0
            return []
        n = self._lib.l1_owner_deferred_rows(
            self._handle, self._absorbed.ctypes.data, self._absorbed.size
        )
        self._deferred_snapshot = int(self._absorbed[0])
        return self._absorbed[1:n].tolist()

    def absorb_stats(self) -> dict[str, int]:
        """Return the counter deltas and gauges from the last atomic absorb."""
        return dict(
            zip(
                (entry[0] for entry in self.stat_schema),
                self._stats.tolist(),
                strict=True,
            )
        )

    def complete_absorb(self, free_blocks: int) -> None:
        """Refresh capacity after pool actions, before the scheduler allocates again.

        `free_blocks` is the physical free count after applying those actions.
        """
        if free_blocks < 0:
            raise ValueError("Free block count must be nonnegative")
        self._lib.l1_owner_complete_absorb(
            self._handle, free_blocks, self._stats.ctypes.data
        )

    def set_gate(self, open: bool) -> None:
        self._lib.l1_owner_gate(self._handle, open)

    def admission_reserve(self, max_reserve: int | None = None) -> int:
        """Read or trim unused credits under the same lock as incoming acquires."""
        if max_reserve is None or max_reserve < 0:
            return self._lib.l1_owner_reserve(self._handle)
        return self._lib.l1_owner_trim_reserve(self._handle, max_reserve)

    def pending(self) -> bool:
        return bool(self._lib.l1_owner_pending(self._handle))

    def freeze(self) -> bool:
        """Refuse new grants; return whether native ownership permits a reset."""
        return bool(self._lib.l1_owner_freeze(self._handle))

    def thaw(self, *, clear: bool = False) -> None:
        """Resume grants; clear aliases only after a successful caller-side reset."""
        self._lib.l1_owner_thaw(self._handle, clear)

    def close(self) -> None:
        """Join native services before releasing the Python-owned publication buffer."""
        if self._handle:
            self._lib.l1_owner_stop(self._handle)
            self._handle = 0


class ReplicaPeer(NamedTuple):
    endpoint: str
    epoch: int
    key_capacity: int


class PlacementReplica:
    """Read advisory peer placement in the scheduler process.

    A native subscription thread updates hints under snapshot and shard locks.
    Hints may be stale or collide; only an owner grant authorizes a read.
    """

    @classmethod
    def for_members(
        cls, members: Sequence["PeerMemory"], credential: bytes
    ) -> "PlacementReplica":
        return cls(
            [
                ReplicaPeer(m.endpoint, m.epoch, m.num_blocks * max(1, len(m.geometry)))
                for m in members
            ],
            credential=credential,
        )

    def __init__(
        self, peers: Sequence[tuple[str, int, int]], *, credential: bytes = b""
    ):
        self._lib = library()
        self._num_peers = len(peers)
        endpoints = (ctypes.c_char_p * len(peers))(
            *(endpoint.encode() for endpoint, _, _ in peers)
        )
        epochs = np.asarray([epoch for _, epoch, _ in peers], dtype=np.uint64)
        key_caps = np.asarray([cap for _, _, cap in peers], dtype=np.uint64)
        auth = credential_array(credential)
        self._handle = self._lib.l1_replica_start(
            endpoints,
            epochs.ctypes.data,
            key_caps.ctypes.data,
            len(peers),
            auth.ctypes.data,
        )

    def generation(self, peer: int) -> int:
        return self._lib.l1_replica_generation(self._handle, peer)

    def window(self, peer: int) -> int:
        return self._lib.l1_replica_window(self._handle, peer)

    def capacity(self, peer: int) -> int:
        """Return advertised remaining protected rows, or zero when gated."""
        return self._lib.l1_replica_capacity(self._handle, peer)

    def query(self, keys: list[bytes]) -> np.ndarray:
        """Return a `[key][peer]` presence matrix, taking native shared locks.

        This scheduler-thread call may wait for a placement update to finish.
        """
        identities = key_array(keys)
        short = np.ascontiguousarray(identities[:, 0])
        result = np.empty((len(keys), self._num_peers), dtype=np.uint8)
        self._lib.l1_replica_query(
            self._handle, short.ctypes.data, len(keys), result.ctypes.data
        )
        return result

    def first_misses(
        self, keys: list[bytes], starts: np.ndarray, peers: list[int]
    ) -> np.ndarray:
        """First missing block start per eligible peer, or -1 for a clear chunk."""
        if len(keys) != len(starts):
            raise ValueError("Expected one block start per Peer L1 key")
        starts = np.ascontiguousarray(starts, dtype=np.int64)
        if not keys or not peers:
            return np.full(len(peers), -1, dtype=np.int64)
        if self._num_peers > _PEER_MASK_BITS:
            missing = self.query(keys)[:, peers] == 0
            return np.where(missing.any(axis=0), starts[missing.argmax(axis=0)], -1)
        short = np.ascontiguousarray(key_array(keys)[:, 0])
        result = np.full(self._num_peers, -1, dtype=np.int64)
        self._lib.l1_replica_first_misses(
            self._handle,
            short.ctypes.data,
            starts.ctypes.data,
            len(keys),
            sum(1 << peer for peer in set(peers)),
            result.ctypes.data,
        )
        return result[peers]

    def try_query_any(self, keys: list[bytes]) -> np.ndarray | None:
        """Return per-key presence on any peer without waiting for update locks.

        `None` means a snapshot is missing or a lock is contended, not absence.
        """
        identities = key_array(keys)
        short = np.ascontiguousarray(identities[:, 0])
        result = np.empty(len(keys), dtype=np.uint8)
        acquired = self._lib.l1_replica_query_any(
            self._handle, short.ctypes.data, len(keys), result.ctypes.data
        )
        return result if acquired else None

    def close(self) -> None:
        if self._handle:
            self._lib.l1_replica_stop(self._handle)
            self._handle = 0


class CleanupQueue:
    """Send grant releases on a native thread in the worker or scheduler process.

    GPU callbacks enqueue preallocated nodes without Python or socket I/O.
    Keep the queue alive until all callbacks using it have completed.
    """

    def __init__(self, timeout_ms: int = RPC_TIMEOUT_MS, *, credential: bytes = b""):
        self.credential = credential
        self._credential = credential_array(credential)
        self._lib = library()
        self._handle = self._lib.l1_cleanup_start(timeout_ms)

    @property
    def callback_address(self) -> int:
        """Return the native `void(void*)` callback accepting a created node list."""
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
        seq: int,
        *,
        consumed: bool = False,
        next_node: int = 0,
        lease_ms: int = 0,
    ) -> int:
        """Allocate a release node on the caller thread without sending it.

        `next_node` links a batch for one GPU callback. The caller must enqueue
        the node exactly once, directly or through that callback.
        """
        return self._lib.l1_cleanup_create(
            self._handle,
            endpoint.encode(),
            Operation.RELEASE if consumed else Operation.CANCEL,
            epoch,
            reader,
            seq,
            lease_ms,
            next_node,
            self._credential.ctypes.data,
        )

    def enqueue(self, node: int) -> None:
        """Transfer a node to the native sender without waiting for a remote reply."""
        if not self._handle:
            raise RuntimeError("peer L1 handle is closed")
        self._lib.l1_cleanup_enqueue(node)

    def close(self, *, drain: bool = False) -> None:
        """Close after all producers stop, optionally delivering queued work."""
        if self._handle:
            try:
                if drain:
                    remaining = self._lib.l1_cleanup_drain(self._handle)
                    if remaining:
                        logger.warning(
                            "Peer L1 cleanup drain timed out with %d "
                            "outstanding cleanup(s)",
                            remaining,
                        )
            finally:
                self._lib.l1_cleanup_stop(self._handle)
                self._handle = 0
