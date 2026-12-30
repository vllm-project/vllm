# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import importlib
import importlib.util
import inspect
import json
import math
import os
import socket
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.config import (
    parse_transfer_timeout_s,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
    BatchTransferResult,
    MemoryRegion,
    RangeRequest,
    TransferBackend,
    TransferEvent,
    TransferOp,
    TransferState,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.tent_config import (
    build_tent_config,
)
from vllm.logger import init_logger

logger = init_logger(__name__)

# Wait bound for one transfer in seconds. On expiry, TENT cancels queued work
# and drains in-flight RDMA descriptors before returning terminal states (or
# raising InternalError if descriptors remain pending).
DEFAULT_TRANSFER_TIMEOUT_S = 60.0

# Both errors below report a missing or outdated TENT build, so they share the fix.
_TENT_BUILD_HINT = (
    "Install a Mooncake wheel that provides 'mooncake.tent', or build "
    "Mooncake from source with -DUSE_TENT=ON at commit 98cf1a1 or later "
    "for the top-level 'tent' module."
)
_TENT_MODULE_NAMES = ("mooncake.tent", "tent")

SHUTDOWN_TIMEOUT_S = 5.0
DEFAULT_MAX_CACHED_SEGMENTS = 1024


class StalePeerError(RuntimeError):
    """Raised when a transfer is invalidated before any DMA is submitted."""


@dataclass(slots=True)
class _SegmentEntry:
    peer: str
    segment: Any
    generation: int
    inflight: int = 0
    retired: bool = False
    invalidated: bool = False
    pinned_until_shutdown: bool = False
    closed: bool = False
    close_failed: bool = False


@dataclass(slots=True)
class _PeerOpenLock:
    lock: threading.Lock = field(default_factory=threading.Lock)
    waiters: int = 0


class TentTransferBackend(TransferBackend):
    """Moves KV blocks through TENT's synchronous array transfer binding.

    Each transfer passes its ranges in one `transfer_sync_arrays` call with a
    bounded `timeout_ms`, so the backend keeps no batch state of its own. Open
    peer segments are cached in a bounded LRU map with per-segment in-flight
    reference counts so stale or evicted handles are closed only once every
    active transfer using them finishes.
    """

    def __init__(
        self,
        *,
        hostname: str,
        protocol: str,
        device_name: str,
        transfer_timeout_s: float = DEFAULT_TRANSFER_TIMEOUT_S,
        max_cached_segments: int = DEFAULT_MAX_CACHED_SEGMENTS,
        overrides: Mapping[str, Any] | None = None,
        protocol_explicit: bool = False,
    ) -> None:
        self._timeout_s = parse_transfer_timeout_s(transfer_timeout_s)
        self._timeout_ms = (
            math.ceil(self._timeout_s * 1000) if self._timeout_s > 0 else 0
        )
        if type(max_cached_segments) is not int or max_cached_segments <= 0:
            raise RuntimeError(
                "max_cached_segments must be a positive integer, got "
                f"{max_cached_segments!r}."
            )
        self._max_cached_segments = max_cached_segments
        self._tent = _import_tent_module()
        config, self.caller_sources, self.rdma_whitelist = build_tent_config(
            hostname=hostname,
            protocol=protocol,
            device_name=device_name,
            overrides=overrides,
            protocol_explicit=protocol_explicit,
        )
        advertised_hostname = str(config["rpc_server_hostname"])
        socket.getaddrinfo(advertised_hostname, None)
        config_path = _write_config_file(config)
        try:
            self._engine = self._tent.TransferEngine(config_path)
        finally:
            os.unlink(config_path)
        if not self._engine.available():
            raise RuntimeError("The TENT transfer engine is not available.")
        self._rpc_port = int(self._engine.get_rpc_server_port())
        expected_name = _format_peer_address(advertised_hostname, self._rpc_port)
        advertised_name = self._engine.get_segment_name()
        if advertised_name != expected_name:
            raise RuntimeError(
                f"TENT advertises segment {advertised_name!r} instead of "
                f"{expected_name!r}, so peers cannot reach this worker."
            )
        self._opcodes = {
            TransferOp.WRITE: self._tent.OpCode.WRITE,
            TransferOp.READ: self._tent.OpCode.READ,
        }
        self._state_names = {
            int(member): member.name
            for member in self._tent.TransferStatusEnum.__members__.values()
        }
        self._completed = int(self._tent.TransferStatusEnum.COMPLETED)
        sync_arrays = getattr(self._engine, "transfer_sync_arrays", None)
        if not callable(sync_arrays) or not _supports_timeout_ms(sync_arrays):
            raise RuntimeError(
                "This Mooncake build does not expose transfer_sync_arrays with "
                "timeout_ms support, which the TENT backend needs. "
                f"{_TENT_BUILD_HINT}"
            )
        self._sync_arrays = sync_arrays
        self._segment_lock = threading.Lock()
        self._segment_cv = threading.Condition(self._segment_lock)
        self._segments: OrderedDict[str, _SegmentEntry] = OrderedDict()
        # Peers whose retired handle is draining or closing; new opens for the
        # same peer wait until close_segment finishes so TENT's SegmentManager
        # cannot hand back the same SegmentID before closeRemote removes it.
        self._closing_peers: dict[str, _SegmentEntry] = {}
        self._open_locks: dict[str, _PeerOpenLock] = {}
        self._peer_generations: dict[str, int] = {}
        self._closing_segments = False
        self._drain = threading.Condition()
        self._closing = False
        self._inflight = 0

    @property
    def config_report_reader(self) -> Callable[[], object] | None:
        getter = getattr(self._engine, "get_config_report", None)
        if not callable(getter):
            logger.warning(
                "Mooncake TENT has no callable get_config_report(). Skipping "
                "native checks and the startup report. Upgrade to a Mooncake "
                "build that supports get_config_report()."
            )
            return None
        return getter

    @property
    def rpc_port(self) -> int:
        return self._rpc_port

    def register_regions(self, regions: Sequence[MemoryRegion]) -> None:
        if not regions:
            return
        try:
            self._engine.register_local_memory_batch(
                [region.base_addr for region in regions],
                [region.length for region in regions],
            )
        except Exception as error:
            raise RuntimeError(
                f"TENT failed to register KV cache memory: {error}"
            ) from error

    def unregister_regions(self, regions: Sequence[MemoryRegion]) -> None:
        if not regions:
            return
        try:
            self._engine.unregister_local_memory_batch(
                [region.base_addr for region in regions],
                [region.length for region in regions],
            )
        except Exception as error:
            raise RuntimeError(
                f"TENT failed to unregister KV cache memory: {error}"
            ) from error

    def transfer(
        self, peer: str, op: TransferOp, ranges: Sequence[RangeRequest]
    ) -> list[TransferEvent]:
        if not ranges:
            return []
        local_addrs = np.fromiter(
            (item.local_addr for item in ranges), dtype=np.uint64, count=len(ranges)
        )
        remote_addrs = np.fromiter(
            (item.remote_addr for item in ranges), dtype=np.uint64, count=len(ranges)
        )
        lengths = np.fromiter(
            (item.length for item in ranges), dtype=np.uint64, count=len(ranges)
        )
        states = self._submit(peer, op, local_addrs, remote_addrs, lengths)
        if int(states.size) != len(ranges):
            return [
                TransferEvent(
                    TransferState.FAILED,
                    f"TENT reported {int(states.size)} terminal states for "
                    f"{len(ranges)} ranges",
                )
                for _ in ranges
            ]
        events: list[TransferEvent] = []
        for index in range(len(ranges)):
            code = int(states[index])
            if code == self._completed:
                events.append(TransferEvent(TransferState.COMPLETED))
            else:
                events.append(
                    TransferEvent(
                        TransferState.FAILED,
                        f"TENT range {index} ended in {self._state_name(code)}",
                    )
                )
        return events

    def transfer_sync_arrays(
        self,
        peer: str,
        op: TransferOp,
        local_addrs: NDArray[np.uint64],
        remote_addrs: NDArray[np.uint64],
        lengths: NDArray[np.uint64],
        *,
        is_valid: Callable[[], bool] | None = None,
    ) -> BatchTransferResult:
        for column in (local_addrs, remote_addrs, lengths):
            if (
                column.ndim != 1
                or column.dtype != np.uint64
                or not column.flags.c_contiguous
            ):
                raise ValueError(
                    "Transfer columns must be contiguous 1D native uint64."
                )
        num_ranges = len(local_addrs)
        if len(remote_addrs) != num_ranges or len(lengths) != num_ranges:
            raise ValueError(
                "TENT needs one local address, one remote address and one length "
                f"per range, got {num_ranges}, {len(remote_addrs)} and "
                f"{len(lengths)}."
            )
        if num_ranges == 0:
            return BatchTransferResult(num_ranges=0, state=TransferState.COMPLETED)
        states = self._submit(
            peer, op, local_addrs, remote_addrs, lengths, is_valid=is_valid
        )
        if int(states.size) != num_ranges:
            return BatchTransferResult(
                num_ranges=num_ranges,
                state=TransferState.FAILED,
                error=(
                    f"TENT reported {int(states.size)} terminal states for "
                    f"{num_ranges} ranges"
                ),
            )
        failed = np.flatnonzero(states != self._completed)
        if failed.size == 0:
            return BatchTransferResult(
                num_ranges=num_ranges, state=TransferState.COMPLETED
            )
        first = int(failed[0])
        return BatchTransferResult(
            num_ranges=num_ranges,
            state=TransferState.FAILED,
            error=(
                f"TENT range {first} ended in "
                f"{self._state_name(int(states[first]))}, "
                f"{int(failed.size)} of {num_ranges} ranges failed"
            ),
        )

    def invalidate_peer(self, peer: str) -> None:
        to_close: _SegmentEntry | None = None
        with self._segment_lock:
            self._peer_generations[peer] = self._peer_generations.get(peer, 0) + 1
            closing_entry = self._closing_peers.get(peer)
            if closing_entry is not None:
                closing_entry.invalidated = True
            entry = self._segments.get(peer)
            if entry is None:
                return
            entry.invalidated = True
            if entry.pinned_until_shutdown:
                # A pinned handle may still have pending descriptors inside
                # TENT and cannot be closed or reopened until shutdown; mark
                # it invalidated so new transfers fail loudly instead of
                # reusing stale peer metadata.
                return
            del self._segments[peer]
            entry.retired = True
            self._closing_peers[peer] = entry
            if entry.inflight == 0 and not entry.closed:
                entry.closed = True
                to_close = entry
        if to_close is not None:
            self._finish_closing(to_close)

    def shutdown(self) -> None:
        deadline = time.monotonic() + SHUTDOWN_TIMEOUT_S
        with self._drain:
            self._closing = True
        with self._segment_lock:
            self._closing_segments = True
            self._segment_cv.notify_all()
        with self._drain:
            while self._inflight:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning(
                        "TENT still has %d transfers running at shutdown; "
                        "deferring segment teardown to avoid closing active handles.",
                        self._inflight,
                    )
                    return
                self._drain.wait(remaining)
        to_close: list[_SegmentEntry] = []
        with self._segment_lock:
            entries: list[_SegmentEntry] = []
            seen: set[int] = set()
            for entry in (*self._segments.values(), *self._closing_peers.values()):
                if id(entry) not in seen:
                    seen.add(id(entry))
                    entries.append(entry)
            self._segments.clear()
            for entry in entries:
                entry.retired = True
                entry.invalidated = True
                if not entry.closed and entry.inflight == 0:
                    entry.closed = True
                    self._closing_peers[entry.peer] = entry
                    to_close.append(entry)
            self._segment_cv.notify_all()
        for entry in to_close:
            self._finish_closing(entry)

    def _submit(
        self,
        peer: str,
        op: TransferOp,
        local_addrs: NDArray[np.uint64],
        remote_addrs: NDArray[np.uint64],
        lengths: NDArray[np.uint64],
        *,
        is_valid: Callable[[], bool] | None = None,
    ) -> NDArray[np.uint8]:
        with self._drain:
            if self._closing:
                raise RuntimeError("The TENT transfer backend is shutting down.")
            self._inflight += 1
        entry: _SegmentEntry | None = None
        invalidate = False
        pin_until_shutdown = False
        submitted = False
        try:
            entry = self._acquire_segment(peer, is_valid=is_valid)
            self._begin_submission(entry, is_valid=is_valid)
            submitted = True
            states = self._sync_arrays(
                local_addrs,
                remote_addrs,
                lengths,
                entry.segment,
                self._opcodes[op],
                self._timeout_ms,
            )
            result = np.asarray(states, dtype=np.uint8)
            if int(result.size) != len(local_addrs) or bool(
                np.any(result != self._completed)
            ):
                # TENT drains descriptors before returning terminal states, so
                # retiring the cached handle forces the next transfer to reopen
                # fresh peer metadata after a restart or re-registration.
                invalidate = True
            return result
        except BaseException as error:
            if entry is not None and submitted and _leaves_pending_descriptors(error):
                # An undrained error from transfer_sync_arrays may leave
                # descriptors pending inside TENT; keep the handle open until
                # shutdown.
                pin_until_shutdown = True
            raise
        finally:
            if entry is not None:
                self._release_segment(
                    entry,
                    invalidate=invalidate,
                    pin_until_shutdown=pin_until_shutdown,
                )
            with self._drain:
                self._inflight -= 1
                if self._inflight == 0:
                    self._drain.notify_all()

    def _begin_submission(
        self,
        entry: _SegmentEntry,
        *,
        is_valid: Callable[[], bool] | None,
    ) -> None:
        """Atomically lease a live entry for the upcoming TENT submission.

        `invalidate_peer` uses the same lock.  Whichever operation acquires
        the lock first is the linearization point: an invalidation that wins
        makes this call fail before DMA, while an already-started submission
        keeps its lease until the engine returns.
        """
        with self._segment_lock:
            if self._closing_segments:
                raise StalePeerError(
                    f"TENT transfer for {entry.peer!r} was invalidated by shutdown."
                )
            if entry.pinned_until_shutdown:
                raise RuntimeError(
                    f"TENT segment for {entry.peer!r} has pending descriptors "
                    "from a prior undrained error and cannot be reopened "
                    "until shutdown."
                )
            if (
                entry.invalidated
                or entry.retired
                or self._segments.get(entry.peer) is not entry
                or self._peer_generations.get(entry.peer, 0) != entry.generation
            ):
                raise StalePeerError(
                    f"TENT transfer for {entry.peer!r} was invalidated before "
                    "submission."
                )
            if is_valid is not None and not is_valid():
                raise StalePeerError(
                    f"TENT transfer for {entry.peer!r} was invalidated before "
                    "submission."
                )

    def _acquire_segment(
        self,
        peer: str,
        *,
        is_valid: Callable[[], bool] | None = None,
    ) -> _SegmentEntry:
        with self._segment_lock:
            if self._closing_segments:
                raise RuntimeError("The TENT transfer backend is shutting down.")
            if is_valid is not None and not is_valid():
                raise StalePeerError(
                    f"TENT transfer for {peer!r} was invalidated before submission."
                )
            entry = self._segments.get(peer)
            if entry is not None:
                if entry.invalidated or entry.pinned_until_shutdown:
                    raise RuntimeError(
                        f"TENT segment for {peer!r} has pending descriptors "
                        "from a prior undrained error and cannot be reopened "
                        "until shutdown."
                    )
                if entry.generation != self._peer_generations.get(peer, 0):
                    raise StalePeerError(
                        f"TENT transfer for {peer!r} was invalidated before submission."
                    )
                self._segments.move_to_end(peer)
                entry.inflight += 1
                return entry
            open_entry = self._open_locks.get(peer)
            if open_entry is None:
                open_entry = _PeerOpenLock()
                self._open_locks[peer] = open_entry
            open_entry.waiters += 1

        entry: _SegmentEntry | None = None
        evicted_to_close: list[_SegmentEntry] = []
        try:
            with open_entry.lock:
                with self._segment_lock:
                    while peer in self._closing_peers and not self._closing_segments:
                        closing_entry = self._closing_peers[peer]
                        if closing_entry.close_failed:
                            raise RuntimeError(
                                f"TENT could not close the segment for {peer!r}; "
                                "reopening is blocked until close succeeds."
                            )
                        if closing_entry.pinned_until_shutdown:
                            raise RuntimeError(
                                f"TENT segment for {peer!r} has pending descriptors "
                                "from a prior undrained error and cannot be "
                                "reopened until shutdown."
                            )
                        self._segment_cv.wait()
                    if self._closing_segments:
                        raise RuntimeError(
                            "The TENT transfer backend is shutting down."
                        )
                    if is_valid is not None and not is_valid():
                        raise StalePeerError(
                            f"TENT transfer for {peer!r} was invalidated "
                            "before submission."
                        )
                    existing = self._segments.get(peer)
                    if existing is not None:
                        if existing.invalidated or existing.pinned_until_shutdown:
                            raise RuntimeError(
                                f"TENT segment for {peer!r} has pending "
                                "descriptors from a prior undrained error and "
                                "cannot be reopened until shutdown."
                            )
                        if existing.generation != self._peer_generations.get(peer, 0):
                            raise StalePeerError(
                                f"TENT transfer for {peer!r} was invalidated before "
                                "submission."
                            )
                        self._segments.move_to_end(peer)
                        existing.inflight += 1
                        return existing
                    open_generation = self._peer_generations.get(peer, 0)
                    evicted_to_close = self._evict_overflow_locked(keep_peer=peer)
                segment = self._engine.open_segment(peer)
                opened_entry = _SegmentEntry(
                    peer=peer,
                    segment=segment,
                    generation=open_generation,
                    inflight=1,
                )
                abort_error: StalePeerError | None = None
                with self._segment_lock:
                    if self._closing_segments:
                        abort_error = StalePeerError(
                            f"TENT transfer for {peer!r} was invalidated by shutdown."
                        )
                    elif (
                        is_valid is not None
                        and not is_valid()
                        or self._peer_generations.get(peer, 0) != open_generation
                    ):
                        abort_error = StalePeerError(
                            f"TENT transfer for {peer!r} was invalidated "
                            "before submission."
                        )
                    else:
                        self._segments[peer] = opened_entry
                        self._segments.move_to_end(peer)
                if abort_error is not None:
                    with self._segment_lock:
                        opened_entry.retired = True
                        opened_entry.invalidated = True
                        opened_entry.inflight = 0
                        opened_entry.closed = True
                        self._closing_peers[peer] = opened_entry
                    self._finish_closing(opened_entry)
                    opened_entry = None
                else:
                    entry = opened_entry
                for evicted in evicted_to_close:
                    self._finish_closing(evicted)
                evicted_to_close = []
                if abort_error is not None:
                    raise abort_error
                assert entry is not None
                with self._segment_lock:
                    if self._closing_segments:
                        post_open_error: StalePeerError | None = StalePeerError(
                            f"TENT transfer for {peer!r} was invalidated by shutdown."
                        )
                    elif (
                        self._peer_generations.get(peer, 0) != open_generation
                        or is_valid is not None
                        and not is_valid()
                    ):
                        post_open_error = StalePeerError(
                            f"TENT transfer for {peer!r} was invalidated before "
                            "submission."
                        )
                    else:
                        post_open_error = None
                if post_open_error is not None:
                    self._retire_unsubmitted_entry(entry)
                    entry = None
                    raise post_open_error
        finally:
            with self._segment_lock:
                open_entry.waiters -= 1
                if open_entry.waiters == 0 and self._open_locks.get(peer) is open_entry:
                    del self._open_locks[peer]
            for evicted in evicted_to_close:
                self._finish_closing(evicted)
        assert entry is not None
        return entry

    def _evict_overflow_locked(self, *, keep_peer: str) -> list[_SegmentEntry]:
        to_close: list[_SegmentEntry] = []
        pinned_quarantine = self._pinned_quarantine_count_locked()
        if pinned_quarantine >= self._max_cached_segments:
            raise RuntimeError(
                "TENT max_cached_segments limit reached by pinned segment "
                "quarantine entries."
            )
        while len(self._segments) + pinned_quarantine >= self._max_cached_segments:
            candidate = next(
                (
                    (peer, entry)
                    for peer, entry in self._segments.items()
                    if peer != keep_peer and not entry.pinned_until_shutdown
                ),
                None,
            )
            if candidate is None:
                raise RuntimeError(
                    "TENT max_cached_segments limit reached by pinned or "
                    "otherwise non-evictable segments."
                )
            peer, evicted = candidate
            del self._segments[peer]
            evicted.retired = True
            self._closing_peers[peer] = evicted
            if evicted.inflight == 0 and not evicted.closed:
                evicted.closed = True
                to_close.append(evicted)
        return to_close

    def _pinned_quarantine_count_locked(self) -> int:
        return sum(
            entry.pinned_until_shutdown for entry in self._closing_peers.values()
        )

    def _retire_unsubmitted_entry(self, entry: _SegmentEntry) -> None:
        with self._segment_lock:
            stale = self._closing_segments or (
                self._peer_generations.get(entry.peer, 0) != entry.generation
            )
        self._release_segment(
            entry,
            invalidate=stale,
            pin_until_shutdown=False,
        )

    def _release_segment(
        self,
        entry: _SegmentEntry,
        *,
        invalidate: bool,
        pin_until_shutdown: bool,
    ) -> None:
        to_close: _SegmentEntry | None = None
        with self._segment_lock:
            entry.inflight -= 1
            if entry.inflight < 0:
                raise RuntimeError(f"TENT segment lease underflow for {entry.peer!r}.")
            if pin_until_shutdown:
                entry.pinned_until_shutdown = True
                entry.invalidated = True
            if invalidate:
                entry.invalidated = True
                if not entry.pinned_until_shutdown:
                    if self._segments.get(entry.peer) is entry:
                        del self._segments[entry.peer]
                    entry.retired = True
                    self._closing_peers[entry.peer] = entry
            if entry.retired:
                if entry.pinned_until_shutdown:
                    # A retired handle with pending descriptors remains behind
                    # the closing barrier. Reopening it would reuse stale TENT
                    # metadata and can exceed the cache bound.
                    entry.invalidated = True
                    self._segment_cv.notify_all()
                elif entry.inflight == 0 and not entry.closed:
                    entry.closed = True
                    to_close = entry
            elif entry.pinned_until_shutdown:
                self._segment_cv.notify_all()
        if to_close is not None:
            self._finish_closing(to_close)

    def _finish_closing(self, entry: _SegmentEntry) -> None:
        if entry.inflight != 0:
            return
        success = self._close_segment(entry)
        with self._segment_lock:
            if success:
                entry.closed = True
                entry.close_failed = False
                if self._closing_peers.get(entry.peer) is entry:
                    del self._closing_peers[entry.peer]
            else:
                entry.closed = False
                entry.close_failed = True
                entry.invalidated = True
                entry.retired = True
                self._closing_peers[entry.peer] = entry
                logger.warning(
                    "TENT could not close the segment to %s; reopening is "
                    "blocked until a later close retry succeeds.",
                    entry.peer,
                )
            self._segment_cv.notify_all()

    def _close_segment(self, entry: _SegmentEntry) -> bool:
        return self._close_raw_segment(entry.peer, entry.segment)

    def _close_raw_segment(self, peer: str, segment: Any) -> bool:
        try:
            self._engine.close_segment(segment)
        except Exception as error:
            logger.warning("TENT failed to close the segment to %s: %s", peer, error)
            return False
        return True

    def _state_name(self, code: int) -> str:
        return self._state_names.get(code, str(code))


def _leaves_pending_descriptors(error: BaseException) -> bool:
    """Return True when an error from `transfer_sync_arrays` may leave
    descriptors pending inside TENT so the segment must stay open."""
    if isinstance(error, (ValueError, TypeError, StalePeerError)):
        return False
    msg = str(error)
    return "TooManyRequests" not in msg and "No free batch slot" not in msg


def _supports_timeout_ms(fn: Any) -> bool:
    try:
        return "timeout_ms" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        pass
    doc = getattr(fn, "__doc__", "") or ""
    signature_block = doc.split("\n\n", 1)[0]
    return "timeout_ms" in signature_block


def _format_peer_address(hostname: str, port: int) -> str:
    if ":" in hostname:
        return f"[{hostname}]:{port}"
    return f"{hostname}:{port}"


def _write_config_file(config: Mapping[str, Any]) -> str:
    with tempfile.NamedTemporaryFile(
        mode="w", prefix="vllm-tent-", suffix=".json", delete=False
    ) as config_file:
        json.dump(config, config_file)
    return config_file.name


def _find_module_spec(name: str) -> Any:
    if name in sys.modules:
        return None
    try:
        return importlib.util.find_spec(name)
    except ValueError:
        return None
    except ModuleNotFoundError as error:
        if error.name in (name, name.partition(".")[0]):
            return None
        raise


def _import_tent_module() -> Any:
    for name in _TENT_MODULE_NAMES:
        module = sys.modules.get(name)
        if module is not None:
            return module
    for name in _TENT_MODULE_NAMES:
        if _find_module_spec(name) is not None:
            return importlib.import_module(name)
    raise RuntimeError(
        "transfer_engine='tent' requires the 'mooncake.tent' or 'tent' "
        f"Python module. {_TENT_BUILD_HINT} Alternatively, select "
        "transfer_engine='te'."
    )
