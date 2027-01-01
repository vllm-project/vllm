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
from collections.abc import Callable, Mapping, Sequence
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


class TentTransferBackend(TransferBackend):
    """Moves KV blocks through TENT's synchronous array transfer binding.

    Each transfer passes its ranges in one `transfer_sync_arrays` call with a
    bounded `timeout_ms`, so the backend keeps no batch state of its own. The
    segment to one peer is opened once and shared by every transfer to that
    peer.
    """

    def __init__(
        self,
        *,
        hostname: str,
        protocol: str,
        device_name: str,
        transfer_timeout_s: float = DEFAULT_TRANSFER_TIMEOUT_S,
        overrides: Mapping[str, Any] | None = None,
        protocol_explicit: bool = False,
    ) -> None:
        self._timeout_s = parse_transfer_timeout_s(transfer_timeout_s)
        self._timeout_ms = (
            math.ceil(self._timeout_s * 1000) if self._timeout_s > 0 else 0
        )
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
        self._segments: dict[str, Any] = {}
        self._open_locks: dict[str, threading.Lock] = {}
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
        states = self._submit(peer, op, local_addrs, remote_addrs, lengths)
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

    def shutdown(self) -> None:
        deadline = time.monotonic() + SHUTDOWN_TIMEOUT_S
        with self._drain:
            self._closing = True
            while self._inflight:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning(
                        "TENT still has %d transfers running at shutdown; "
                        "skipping segment teardown to avoid closing active handles.",
                        self._inflight,
                    )
                    return
                self._drain.wait(remaining)
        with self._segment_lock:
            segments = list(self._segments.items())
            self._segments.clear()
            self._open_locks.clear()
        for peer, segment in segments:
            try:
                self._engine.close_segment(segment)
            except Exception as error:
                logger.debug("TENT failed to close the segment to %s: %s", peer, error)

    def _submit(
        self,
        peer: str,
        op: TransferOp,
        local_addrs: NDArray[np.uint64],
        remote_addrs: NDArray[np.uint64],
        lengths: NDArray[np.uint64],
    ) -> NDArray[np.uint8]:
        with self._drain:
            if self._closing:
                raise RuntimeError("The TENT transfer backend is shutting down.")
            self._inflight += 1
        try:
            segment = self._segment(peer)
            states = self._sync_arrays(
                local_addrs,
                remote_addrs,
                lengths,
                segment,
                self._opcodes[op],
                self._timeout_ms,
            )
            return np.asarray(states, dtype=np.uint8)
        finally:
            with self._drain:
                self._inflight -= 1
                if self._inflight == 0:
                    self._drain.notify_all()

    def _segment(self, peer: str) -> Any:
        with self._segment_lock:
            segment = self._segments.get(peer)
            if segment is not None:
                return segment
            open_lock = self._open_locks.setdefault(peer, threading.Lock())
        with open_lock:
            with self._segment_lock:
                segment = self._segments.get(peer)
            if segment is None:
                segment = self._engine.open_segment(peer)
                with self._segment_lock:
                    self._segments[peer] = segment
                    self._open_locks.pop(peer, None)
            return segment

    def _state_name(self, code: int) -> str:
        return self._state_names.get(code, str(code))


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
