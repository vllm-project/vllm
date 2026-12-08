# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Mooncake weight mover: pull storages through the TransferEngine."""

import os
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from vllm.logger import init_logger
from vllm.preload.weight_seed.core import MOONCAKE_BACKEND, WeightMover
from vllm.preload.weight_seed.utils import (
    as_storage_records,
    cumem_segments,
    segment_of,
)
from vllm.utils.import_utils import PlaceholderModule
from vllm.utils.network_utils import get_ip

if TYPE_CHECKING:
    from vllm.preload.ipc_backends.base import StorageRecord

try:
    from mooncake.engine import TransferEngine
except ImportError:
    TransferEngine = PlaceholderModule("mooncake.engine").placeholder_attr(
        "TransferEngine"
    )

logger = init_logger(__name__)

MAX_BATCH_BYTES = 4 << 30  # 4 GiB per RDMA read batch


@dataclass
class SharedMooncakeHandle:
    """Thread-safe wrapper around one Mooncake `TransferEngine` and its MRs."""

    engine: Any
    session: str
    registered: dict[int, int] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def register_buffer(self, ptr: int, nbytes: int) -> str:
        """Register a host/device buffer on this engine; return its session."""
        with self.lock:
            if self.registered.get(ptr, -1) < nbytes:
                if self.engine.batch_register_memory([ptr], [nbytes]) != 0:
                    raise RuntimeError("Mooncake failed to register buffer")
                self.registered[ptr] = nbytes
            return self.session

    def unregister_buffer(self, ptr: int) -> None:
        """Unregister a buffer previously registered with `register_buffer`."""
        with self.lock:
            ret = self.engine.batch_unregister_memory([ptr])
            if ret != 0:
                raise RuntimeError(f"Mooncake buffer unregistration failed: {ret}")
            self.registered.pop(ptr, None)

    def read_buffer(
        self,
        session: str,
        dst_ptr: int,
        src_ptr: int,
        nbytes: int,
        *,
        rdma_gbps: float = 0.0,
    ) -> None:
        """Read one remote buffer into `dst_ptr` over this engine."""
        if nbytes <= 0:
            return
        registered_here = False
        with self.lock:
            if self.registered.get(dst_ptr, -1) < nbytes:
                if self.engine.batch_register_memory([dst_ptr], [nbytes]) != 0:
                    raise RuntimeError("Mooncake failed to register read buffer")
                self.registered[dst_ptr] = nbytes
                registered_here = True
        try:
            _transfer_batches(
                self.engine,
                session,
                [(dst_ptr, src_ptr, nbytes)],
                rdma_gbps=rdma_gbps,
            )
        finally:
            if registered_here:
                with self.lock:
                    ret = self.engine.batch_unregister_memory([dst_ptr])
                    if ret == 0:
                        self.registered.pop(dst_ptr, None)


_ENGINE_LOCK = threading.Lock()
_SHARED_HANDLES: dict[tuple[str, str], SharedMooncakeHandle] = {}

# An unknown transfer state or failed unregistration must not turn into a
# use-after-free when the failed load drops its mover and destination tensors.
_retained_copies: list[tuple[object, list[torch.Tensor]]] = []


def _mooncake_settings(protocol: str | None = None) -> tuple[str, str]:
    """Read Mooncake protocol and per-GPU NICs from `MOONCAKE_CONFIG_PATH`."""
    default_protocol = protocol or "rdma"
    if not os.environ.get("MOONCAKE_CONFIG_PATH"):
        return default_protocol, ""
    try:
        from vllm.distributed.mooncake_store import (
            MooncakeStoreConfig,
            _device_name_for_current_gpu,
        )

        config = MooncakeStoreConfig.load_from_config()
        return (
            protocol or config.protocol or "rdma",
            _device_name_for_current_gpu(config),
        )
    except Exception as e:
        logger.warning("Ignoring MOONCAKE_CONFIG_PATH for weight copies: %s", e)
        return default_protocol, ""


def _local_hostname() -> str:
    try:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.rdma_utils import (  # noqa: E501
            get_requester_local_hostname,
        )

        return get_requester_local_hostname(get_ip())
    except ImportError:
        return get_ip()


def _create_engine(protocol: str, devices: str) -> tuple[Any, str]:
    hostname = _local_hostname()
    engine = TransferEngine()
    if engine.initialize(hostname, "P2PHANDSHAKE", protocol, devices) != 0:
        raise RuntimeError("Mooncake TransferEngine initialization failed")
    host = hostname.rsplit(":", 1)[0] if hostname.count(":") == 1 else hostname
    return engine, f"{host}:{engine.get_rpc_port()}"


def get_shared_mooncake_handle(
    protocol: str | None = None,
    *,
    engine_getter: Callable[[], tuple[Any, str]] | None = None,
) -> SharedMooncakeHandle:
    """Return the process-shared Mooncake handle (or wrap a custom engine)."""
    if engine_getter is not None:
        engine, session = engine_getter()
        return SharedMooncakeHandle(engine=engine, session=session)
    resolved_protocol, devices = _mooncake_settings(protocol)
    key = (resolved_protocol, devices)
    with _ENGINE_LOCK:
        handle = _SHARED_HANDLES.get(key)
        if handle is None:
            engine, session = _create_engine(resolved_protocol, devices)
            handle = SharedMooncakeHandle(engine=engine, session=session)
            _SHARED_HANDLES[key] = handle
        return handle


def _split_batches(
    transfers: Sequence[tuple[int, int, int]],
    limit: int = MAX_BATCH_BYTES,
) -> list[list[tuple[int, int, int]]]:
    """Split `(dst, src, nbytes)` transfers into batches of at most `limit` bytes."""
    if limit <= 0:
        raise ValueError(f"Batch limit must be positive, got {limit}")
    batches: list[list[tuple[int, int, int]]] = [[]]
    pending = 0
    for dst, src, nbytes in transfers:
        for off in range(0, nbytes, limit):
            n = min(limit, nbytes - off)
            if pending + n > limit:
                batches.append([])
                pending = 0
            batches[-1].append((dst + off, src + off, n))
            pending += n
    return [b for b in batches if b]


def _transfer_batches(
    engine: Any,
    session: str,
    transfers: Sequence[tuple[int, int, int]],
    *,
    rdma_gbps: float = 0.0,
    max_batch_bytes: int = MAX_BATCH_BYTES,
) -> None:
    limit = max_batch_bytes
    if rdma_gbps > 0:
        limit = min(limit, max(16 << 20, int(rdma_gbps * 1e9 * 0.02)))
    started = time.monotonic()
    done = 0
    for batch in _split_batches(transfers, limit):
        if rdma_gbps > 0:
            ahead = started + done / (rdma_gbps * 1e9) - time.monotonic()
            if ahead > 0:
                time.sleep(ahead)
        dsts, srcs, sizes = (list(c) for c in zip(*batch))
        ret = engine.batch_transfer_sync_read(session, dsts, srcs, sizes)
        if ret != 0:
            raise RuntimeError(f"Mooncake weight-cache read failed: {ret}")
        done += sum(sizes)


def _register_segments(
    handle: SharedMooncakeHandle,
    spans: Sequence[tuple[int, int, bool]],
    *,
    error_msg: str,
    track: dict[int, int] | None = None,
) -> tuple[list[tuple[int, int]], dict[int, int], list[tuple[int, int]]]:
    """Coalesce `(ptr, nbytes, is_cuda)` spans to cuMem segments and register."""
    segments = cumem_segments()
    bases: dict[int, int] = {}
    for ptr, nbytes, is_cuda in spans:
        if not nbytes:
            continue
        if is_cuda and segments:
            seg = segment_of(segments, ptr, nbytes)
            base, size = segments[seg] if seg >= 0 else (ptr, nbytes)
        else:
            base, size = ptr, nbytes
        bases[base] = max(bases.get(base, 0), size)
    with handle.lock:
        new = [
            (base, size)
            for base, size in bases.items()
            if handle.registered.get(base, -1) < size
        ]
        if new:
            ptrs, sizes = (list(col) for col in zip(*new))
            if handle.engine.batch_register_memory(ptrs, sizes) != 0:
                raise RuntimeError(error_msg)
            handle.registered.update(new)
            if track is not None:
                track.update(new)
    return new, bases, segments


def _current_device_index() -> int | None:
    if not torch.accelerator.is_available():
        return None
    return torch.accelerator.current_device_index()


class MooncakeMover(WeightMover):
    """Pull storages through the Mooncake TransferEngine."""

    name = MOONCAKE_BACKEND

    def __init__(
        self,
        protocol: str | None = None,
        *,
        engine_getter: Callable[[], tuple[Any, str]] | None = None,
    ) -> None:
        self.protocol = protocol
        self._engine_getter = engine_getter
        self._handle: SharedMooncakeHandle | None = None
        # Regions registered by this mover instance (base_ptr -> nbytes),
        # unregistered on release().
        self._registered: dict[int, int] = {}

    @property
    def handle(self) -> SharedMooncakeHandle:
        if self._handle is None:
            self._handle = get_shared_mooncake_handle(
                self.protocol, engine_getter=self._engine_getter
            )
        return self._handle

    @property
    def engine(self) -> Any:
        return self.handle.engine

    @property
    def session(self) -> str:
        return self.handle.session

    def prepare_seed(
        self, storages: Sequence["StorageRecord | torch.UntypedStorage"]
    ) -> dict[str, Any]:
        handle = self.handle
        records = as_storage_records(storages)
        regions: list[list[int]] = []
        spans: list[tuple[int, int, bool]] = []
        for record in records:
            storage = record.storage
            alloc_nbytes = storage.nbytes()
            logical_nbytes = alloc_nbytes - record.byte_offset if alloc_nbytes else 0
            regions.append([storage.data_ptr() + record.byte_offset, logical_nbytes])
            if alloc_nbytes:
                spans.append(
                    (storage.data_ptr(), alloc_nbytes, storage.device.type == "cuda")
                )
        _register_segments(
            handle,
            spans,
            error_msg="Mooncake failed to register weight-cache storages",
            track=self._registered,
        )
        return {
            "backend": self.name,
            "session": handle.session,
            "regions": regions,
        }

    def register_buffers(
        self,
        seed: Mapping[str, Any],
        buffers: Sequence[torch.Tensor],
        indices: Sequence[int] | None = None,
        *,
        step: str = "RDMA",
    ) -> tuple[list[int], list[tuple[int, int, int]]] | None:
        """Register destination buffers (preferring whole cuMem segments)."""
        regions = seed.get("regions")
        if not isinstance(regions, list) or len(regions) != len(buffers):
            raise RuntimeError("Source daemon published no region per storage")
        target_indices = range(len(buffers)) if indices is None else indices
        transfers: list[tuple[int, int, int]] = []
        spans: list[tuple[int, int, bool]] = []
        for i in target_indices:
            buf = buffers[i]
            if buf.nbytes:
                ptr = buf.data_ptr()
                transfers.append((ptr, int(regions[i][0]), buf.nbytes))
                spans.append((ptr, buf.nbytes, buf.device.type == "cuda"))
        if not transfers:
            return None
        started = time.perf_counter()
        new, bases, segments = _register_segments(
            self.handle,
            spans,
            error_msg="Mooncake failed to register mirror storages",
        )
        seg_bases = {base for base, _ in segments}
        raw = [b for b in bases if b not in seg_bases]
        logger.debug(
            "%s register: %d transfers -> %d regions (%d cuMem segments %.1f GiB, "
            "%d raw %.1f GiB) in %.2f s",
            step,
            len(transfers),
            len(bases),
            len(bases) - len(raw),
            sum(bases[b] for b in bases if b not in raw) / 2**30,
            len(raw),
            sum(bases[b] for b in raw) / 2**30,
            time.perf_counter() - started,
        )
        return [base for base, _ in new], transfers

    def transfer(
        self,
        session: str,
        transfers: Sequence[tuple[int, int, int]],
        *,
        rdma_gbps: float = 0.0,
        max_batch_bytes: int = MAX_BATCH_BYTES,
    ) -> None:
        """Execute batched, optionally rate-capped RDMA reads."""
        if not transfers:
            return
        _transfer_batches(
            self.handle.engine,
            session,
            transfers,
            rdma_gbps=rdma_gbps,
            max_batch_bytes=max_batch_bytes,
        )

    def unregister_buffers(self, bases: Sequence[int]) -> None:
        """Unregister destination base addresses returned by `register_buffers`."""
        if not bases:
            return
        handle = self.handle
        with handle.lock:
            ret = handle.engine.batch_unregister_memory(list(bases))
            if ret != 0:
                raise RuntimeError(f"Mooncake mirror unregistration failed: {ret}")
            for base in bases:
                handle.registered.pop(base, None)

    def copy_into(
        self,
        storages: Sequence[Mapping[str, Any]],
        seed: Mapping[str, Any],
        buffers: Sequence[torch.Tensor],
        *,
        indices: Sequence[int] | None = None,
        rdma_gbps: float = 0.0,
        max_batch_bytes: int = MAX_BATCH_BYTES,
    ) -> None:
        session = seed.get("session")
        if not session:
            raise RuntimeError("Source daemon did not publish a Mooncake session")
        regions = seed.get("regions")
        if not isinstance(regions, list) or len(regions) != len(storages):
            raise RuntimeError("Source daemon published no region per storage")
        registration = self.register_buffers(seed, buffers, indices)
        if registration is None:
            return
        bases, transfers = registration
        handle = self.handle
        try:
            self.transfer(
                session,
                transfers,
                rdma_gbps=rdma_gbps,
                max_batch_bytes=max_batch_bytes,
            )
            self.unregister_buffers(bases)
        except Exception:
            # A failed call may leave tasks or registrations using the buffers.
            _retained_copies.append((handle.engine, list(buffers)))
            raise

    def copy_into_async(
        self,
        seed: Mapping[str, Any] | None,
        buffers: Sequence[torch.Tensor],
        indices: Sequence[int],
        *,
        rdma_gbps: float = 0.0,
        on_transfer_complete: Callable[[], Exception | None] | None = None,
        agree: Callable[[Exception | None], None] | None = None,
        device_index: int | None = None,
        thread_name: str = "peer-weights-copy",
    ) -> "PendingMooncakeCopy":
        """Start an asynchronous background RDMA copy for `overlap=True`."""
        return PendingMooncakeCopy(
            self,
            seed,
            buffers,
            indices,
            rdma_gbps=rdma_gbps,
            on_transfer_complete=on_transfer_complete,
            agree=agree,
            device_index=device_index,
            thread_name=thread_name,
        )

    def release(self) -> None:
        if self._handle is not None and self._registered:
            with self._handle.lock:
                ret = self._handle.engine.batch_unregister_memory(
                    list(self._registered)
                )
                if ret != 0:
                    raise RuntimeError(
                        "Mooncake failed to unregister weight-cache storages with "
                        f"status {ret}; registrations were retained"
                    )
                for ptr in self._registered:
                    self._handle.registered.pop(ptr, None)
                self._registered.clear()


class PendingMooncakeCopy:
    """Async background Mooncake RDMA copy for overlapping transfers with warmup."""

    def __init__(
        self,
        mover: MooncakeMover,
        seed: Mapping[str, Any] | None,
        buffers: Sequence[torch.Tensor],
        indices: Sequence[int],
        *,
        rdma_gbps: float = 0.0,
        on_transfer_complete: Callable[[], Exception | None] | None = None,
        agree: Callable[[Exception | None], None] | None = None,
        device_index: int | None = None,
        thread_name: str = "peer-weights-copy",
    ) -> None:
        self._mover = mover
        self._on_transfer_complete = on_transfer_complete
        self._agree = agree
        self.buffers = list(buffers)
        self.nbytes = sum(self.buffers[i].nbytes for i in indices)
        self.error: Exception | None = None
        self.post_error: Exception | None = None
        self.seconds = 0.0
        self.bases: list[int] = []
        if self.nbytes and not seed:
            raise RuntimeError("Deferred RDMA copy requires a Mooncake seed")
        self._registered = threading.Event()
        dev = _current_device_index() if device_index is None else device_index
        self.started = time.perf_counter()
        self.thread = threading.Thread(
            target=self._run,
            args=(seed, list(indices), rdma_gbps, dev),
            name=thread_name,
            daemon=True,
        )
        self.thread.start()

    def _run(
        self,
        seed: Mapping[str, Any] | None,
        indices: list[int],
        rdma_gbps: float,
        device: int | None,
    ) -> None:
        transfers: list[tuple[int, int, int]] = []
        try:
            if device is not None:
                torch.accelerator.set_device_index(device)
            if self.nbytes:
                assert seed is not None
                registration = self._mover.register_buffers(
                    seed, self.buffers, indices, step="warmup RDMA"
                )
                if registration is not None:
                    self.bases, transfers = registration
        except Exception as e:
            self.error = e
        finally:
            self._registered.set()
        try:
            if transfers and self.error is None:
                assert seed is not None
                session = seed.get("session")
                if not session:
                    raise RuntimeError(
                        "Source daemon did not publish a Mooncake session"
                    )
                self._mover.transfer(session, transfers, rdma_gbps=rdma_gbps)
        except Exception as e:
            self.error = e
        self.seconds = time.perf_counter() - self.started
        if self._on_transfer_complete is not None:
            try:
                self.post_error = self._on_transfer_complete()
            except Exception as e:
                self.post_error = e

    def wait_registered(self) -> None:
        """Wait until RDMA memory registration completes (before graph capture)."""
        self._registered.wait()

    def wait(self) -> None:
        """Wait for the copy (and collective agreement if set); raise on failure."""
        waited = time.perf_counter()
        self.thread.join()
        waited = time.perf_counter() - waited
        if self.bases:
            try:
                self._mover.unregister_buffers(self.bases)
            except Exception:
                _retained_copies.append((self._mover.engine, self.buffers))
                raise
        if self._agree is not None:
            self._agree(self.error)
            self._agree(self.post_error)
        else:
            if self.error is not None:
                raise self.error
            if self.post_error is not None:
                raise self.post_error
        logger.info(
            "Copied %.2f GiB during warmup in %.2f s; engine waited %.2f s",
            self.nbytes / 2**30,
            self.seconds,
            waited,
        )
