# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Thin Mooncake Store client for embedding objects.

Originally adapted from vLLM PR #47302 (0d1f71f5d36c). The v3 key namespace
uses a compact header for complete 2D embeddings, not that PR's tensor format.
"""

from __future__ import annotations

import ctypes
import threading
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import torch

from vllm.distributed.ec_transfer.ec_connector.mooncake_store_embedding.data import (
    TensorSpec,
)
from vllm.distributed.mooncake_store import MooncakeStoreConfig, setup_mooncake_store
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_ip

from .data import _MOONCAKE_TENSOR_HEADER as _MOONCAKE_TENSOR_HEADER

logger = init_logger(__name__)

# A failed transfer can still use registered memory after the binding returns.
# Poisoned clients retain their owners until process exit, including if normal
# worker teardown drops the connector. New operations are rejected.
_UNSAFE_CLIENTS: list[Any] = []


# Values from Mooncake v0.3.12 / v0.3.12.post1 types.h (ErrorCode).
# Python exposes integer returns, not this enum.
class _MooncakeErrorCode(IntEnum):
    BUFFER_OVERFLOW = -10
    NO_AVAILABLE_HANDLE = -200
    INVALID_PARAMS = -600
    INVALID_REPLICA = -702
    REPLICA_IS_NOT_READY = -703
    OBJECT_NOT_FOUND = -704
    OBJECT_ALREADY_EXISTS = -705
    LEASE_EXPIRED = -707
    RPC_FAIL = -900
    RPC_TIMEOUT = -901
    TENANT_QUOTA_EXCEEDED = -1700


# For RAM batch reads and single-replica writes, these rejections occur
# before submission or after completed I/O. Transfer timeouts can leave I/O
# in flight; all other failures retain registered buffers and poison the client.
_SAFE_IO_REJECTIONS = frozenset(
    {
        _MooncakeErrorCode.NO_AVAILABLE_HANDLE,
        _MooncakeErrorCode.REPLICA_IS_NOT_READY,
        _MooncakeErrorCode.OBJECT_NOT_FOUND,
        _MooncakeErrorCode.OBJECT_ALREADY_EXISTS,
        _MooncakeErrorCode.RPC_FAIL,
        _MooncakeErrorCode.RPC_TIMEOUT,
    }
)
# Batch GET validates capacity/replicas before I/O and checks leases afterwards.
# PUT rejects tenant quotas before allocating replicas or submitting transfers.
# An SSD owner RPC can time out after native work was submitted. Treat RPC
# failures conservatively for all reads, independently of local offload setup.
_SAFE_GET_REJECTIONS = (
    _SAFE_IO_REJECTIONS
    - {
        _MooncakeErrorCode.RPC_FAIL,
        _MooncakeErrorCode.RPC_TIMEOUT,
    }
) | {
    _MooncakeErrorCode.BUFFER_OVERFLOW,
    _MooncakeErrorCode.INVALID_PARAMS,
    _MooncakeErrorCode.INVALID_REPLICA,
    _MooncakeErrorCode.LEASE_EXPIRED,
}
_SAFE_PUT_REJECTIONS = _SAFE_IO_REJECTIONS | {_MooncakeErrorCode.TENANT_QUOTA_EXCEEDED}


_MOONCAKE_TENSOR_OBJECT_MAGIC = 0x4D4F4F4E
# Magic, dtype, token count, hidden dimension. Format versioning is in the key.


_MOONCAKE_DTYPE_TO_TORCH_DTYPE = {
    0: "torch.float32",
    11: "torch.float16",
    12: "torch.bfloat16",
}
_TORCH_DTYPE_TO_MOONCAKE_DTYPE = {
    value: key for key, value in _MOONCAKE_DTYPE_TO_TORCH_DTYPE.items()
}


def create_mooncake_embedding_store_client(
    read_buffer_bytes: int = 128 * 1024**2,
    *,
    preferred_segment: str | None = None,
) -> MooncakeEmbeddingStoreClient:
    try:
        from mooncake.store import (  # type: ignore
            MooncakeDistributedStore,
            ObjectDataType,
            ReplicateConfig,
        )
    except ImportError as e:
        raise ImportError(
            "Install mooncake with Store support to enable cross_encoder_cache."
        ) from e

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store import rdma_utils

    config = MooncakeStoreConfig.load_from_config()
    segment = rdma_utils.get_configured_preferred_segment(
        {"preferred_segment": preferred_segment}
    )
    replicate_config = ReplicateConfig()
    replicate_config.data_type = ObjectDataType.TENSOR
    if segment is not None:
        replicate_config.preferred_segment = segment
    client = MooncakeEmbeddingStoreClient(
        store=MooncakeDistributedStore(),
        replicate_config=replicate_config,
        read_buffer_bytes=read_buffer_bytes,
    )
    store = client.store
    local_ip = get_ip()
    local_hostname = rdma_utils.get_requester_local_hostname(local_ip)
    setup_mooncake_store(store, config, local_hostname)

    logger.info(
        "Initialized embedding Mooncake store mode=%s global_segment_size=%d "
        "local_buffer_size=%d enable_offload=%s "
        "preferred_segment=%s",
        config.mode,
        config.global_segment_size,
        config.local_buffer_size,
        config.enable_offload,
        segment,
    )
    return client


def create_mooncake_embedding_prefetch_client(read_buffer_bytes: int):
    """Scheduler data client: external receive memory, no Store contribution.

    Never inspect a CUDA device here. The device name must be explicit when
    Scheduler-side RDMA prefetch is enabled.
    """
    from mooncake.store import MooncakeDistributedStore

    config = MooncakeStoreConfig.load_from_config()
    if config.device_name_per_gpu is not None:
        raise ValueError("Scheduler prefetch requires explicit Mooncake device_name")
    store = MooncakeDistributedStore()
    result = store.setup(
        get_ip(),
        config.metadata_server,
        0,
        0,
        config.protocol,
        config.device_name,
        config.master_server_address,
        tenant_id=config.tenant_id,
    )
    if result != 0:
        store.close()
        raise EmbeddingStoreOperationError("Initialize Scheduler data client failed")
    return MooncakeEmbeddingStoreClient(store, read_buffer_bytes=read_buffer_bytes)


class EmbeddingStoreError(RuntimeError):
    """A Store failure that must propagate to the worker."""


class EmbeddingStoreOperationError(EmbeddingStoreError):
    """A rejected or completed operation that permits normal Encoder fallback."""


@dataclass
class EmbeddingStoreCopy:
    """Retain a target and its copy stream until the CPU source is reusable."""

    tensor: torch.Tensor
    ready: torch.Event | None = None
    stream: torch.Stream | None = None


def _batch_get_completed_safely(results: Any, capacities: list[int]) -> bool:
    return (
        isinstance(results, list)
        and len(results) == len(capacities)
        and all(
            type(result) is int
            and (0 <= result <= capacity or result in _SAFE_GET_REJECTIONS)
            for result, capacity in zip(results, capacities, strict=True)
        )
    )


class MooncakeEmbeddingStoreClient:
    """Wraps Mooncake object and buffer APIs used by embedding transfer."""

    def __init__(
        self,
        store: Any,
        replicate_config: Any | None = None,
        *,
        read_buffer_bytes: int = 128 * 1024**2,
    ):
        self._lifetime_lock = threading.Lock()
        self._put_registration_lock = threading.Lock()
        self._put_buffers: dict[int, torch.Tensor] = {}
        self._batch_put_headers: dict[int, ctypes.Array] = {}
        self._fallback_put_lock = threading.Lock()
        self._unsafe_owners: list[Any] = []
        self._poisoned = False
        self.store = store
        self.replicate_config = replicate_config
        self._read_buffer_bytes = read_buffer_bytes
        self._read_buffer: torch.Tensor | None = None
        self._put_header: ctypes.Array[ctypes.c_char] | None = None
        self._copy_streams: dict[torch.device, torch.Stream] = {}

    def _check_healthy(self) -> None:
        if self._poisoned:
            raise EmbeddingStoreError(
                "Mooncake I/O completion is unconfirmed; worker must exit"
            )

    def _poison(self, owners: list[Any]) -> None:
        with self._lifetime_lock:
            self._unsafe_owners.extend(owners)
            if not self._poisoned:
                self._poisoned = True
                _UNSAFE_CLIENTS.append(self)

    @contextmanager
    def _registered_io(
        self,
        buffers: list[tuple[Any, int, int]],
    ) -> Generator[Callable[[int], None]]:
        self._check_healthy()
        registered = []
        submitted = False
        confirmed = False

        def confirm(result: int) -> None:
            nonlocal confirmed
            if type(result) is not int or (
                result < 0 and result not in _SAFE_PUT_REJECTIONS
            ):
                raise EmbeddingStoreError(
                    "Mooncake I/O completion is unconfirmed; retaining buffers"
                )
            confirmed = True

        try:
            for _, addr, size in buffers:
                ret = self.store.register_buffer(addr, size)
                if ret != 0:
                    raise EmbeddingStoreOperationError(
                        f"Failed to register embedding buffer: {ret}"
                    )
                registered.append(addr)
            submitted = True
            yield confirm
        except BaseException as error:
            if submitted and not confirmed:
                self._poison([owner for owner, _, _ in buffers])
                raise EmbeddingStoreError(
                    "Mooncake I/O completion is unconfirmed; retaining buffers"
                ) from error
            raise
        finally:
            if not submitted or confirmed:
                try:
                    for addr in reversed(registered):
                        self._unregister_buffer(addr)
                except BaseException:
                    self._poison([owner for owner, _, _ in buffers])
                    raise

    def close(self) -> None:
        """Close the supported Mooncake binding after all I/O is drained."""
        self._check_healthy()
        if self._read_buffer is not None:
            try:
                self._unregister_buffer(self._read_buffer.data_ptr())
            except BaseException:
                self._poison([self._read_buffer])
                raise
            self._read_buffer = None
        if self._put_header is not None:
            try:
                self._unregister_buffer(ctypes.addressof(self._put_header))
            except BaseException:
                self._poison([self._put_header])
                raise
            self._put_header = None
        for tensor in self._put_buffers.values():
            try:
                self._unregister_buffer(tensor.data_ptr())
            except BaseException:
                self._poison(list(self._put_buffers.values()))
                raise
        self._put_buffers.clear()
        for header in self._batch_put_headers.values():
            try:
                self._unregister_buffer(ctypes.addressof(header))
            except BaseException:
                self._poison(list(self._batch_put_headers.values()))
                raise
        self._batch_put_headers.clear()
        ret = self.store.close()
        if ret != 0:
            raise EmbeddingStoreError(
                f"failed to close embedding Mooncake Store: {ret}"
            )

    def exists(self, pool_key: str) -> bool:
        return self.batch_exists([pool_key])[0]

    def batch_exists(self, keys: list[str]) -> list[bool]:
        self._check_healthy()
        if not keys:
            return []

        states = self.store.batch_is_exist(keys)
        if len(states) != len(keys):
            raise RuntimeError(
                "Mooncake Store returned an unexpected number of lookup results"
            )
        return [state == 1 for state in states]

    def load_tensors(
        self, expected: Mapping[str, TensorSpec], device: torch.device | str
    ) -> dict[str, torch.Tensor]:
        """Synchronously load runner inputs into independently owned tensors."""
        self._check_healthy()
        device = torch.device(device)
        loaded: dict[str, torch.Tensor] = {}
        chunk: dict[str, TensorSpec] = {}
        chunk_bytes = 0
        for key, spec in expected.items():
            size = _MOONCAKE_TENSOR_HEADER.size + spec.nbytes
            if size > self._read_buffer_bytes:
                logger.warning(
                    "Skipping Store GET for %s: object bytes=%d exceed read buffer=%d",
                    key,
                    size,
                    self._read_buffer_bytes,
                )
                continue
            if chunk_bytes + size > self._read_buffer_bytes:
                loaded.update(self._load_chunk(chunk, device))
                chunk = {}
                chunk_bytes = 0
            chunk[key] = spec
            chunk_bytes += size
        if chunk:
            loaded.update(self._load_chunk(chunk, device))
        return loaded

    def prepare_read_buffer(self, device: torch.device) -> torch.Tensor:
        """Allocate/register the receive slab before starting background readers."""
        self._check_healthy()
        if self._read_buffer is None:
            buffer = torch.empty(
                self._read_buffer_bytes,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=device.type == "cuda",
            )
            ret = self.store.register_buffer(buffer.data_ptr(), buffer.nbytes)
            if ret != 0:
                raise EmbeddingStoreOperationError(
                    f"Failed to register embedding read buffer: {ret}"
                )
            self._read_buffer = buffer
        return self._read_buffer

    def register_external_read_buffer(self, buffer: torch.Tensor) -> None:
        """Register caller-owned shared CPU storage, without a CUDA allocation."""
        self._check_healthy()
        if self._read_buffer is not None:
            raise RuntimeError("Read buffer is already initialized")
        if (
            buffer.device.type != "cpu"
            or buffer.dtype != torch.uint8
            or not buffer.is_contiguous()
        ):
            raise ValueError("Shared receive buffer must be contiguous CPU uint8")
        if buffer.nbytes != self._read_buffer_bytes:
            raise ValueError("Shared receive buffer size mismatch")
        result = self.store.register_buffer(buffer.data_ptr(), buffer.nbytes)
        if result != 0:
            raise EmbeddingStoreOperationError(
                f"Shared read buffer registration failed: {result}"
            )
        self._read_buffer = buffer

    def read_tensor_into_buffer(self, key: str, spec: TensorSpec, offset: int) -> bool:
        """Read and validate an owned CPU range without allocating a GPU target."""
        size = _MOONCAKE_TENSOR_HEADER.size + spec.nbytes
        if (
            self._read_buffer is None
            or not 0 <= offset <= self._read_buffer_bytes - size
        ):
            raise ValueError("Store receive range is outside the registered slab")
        return bool(
            self._read_chunk({key: spec}, self._read_buffer[offset : offset + size])
        )

    def copy_tensor_from_buffer(
        self,
        key: str,
        spec: TensorSpec,
        offset: int,
        device: torch.device,
    ) -> EmbeddingStoreCopy:
        """Submit H2D; the caller publishes the tensor after event completion."""
        self._check_healthy()
        assert self._read_buffer is not None
        compute = (
            torch.accelerator.current_stream(device) if device.type == "cuda" else None
        )
        stream = None
        if compute is not None:
            # Model thread only. Keep allocation/copy ordering on one stream;
            # each borrowed CPU range still has its own completion event.
            stream = self._copy_streams.get(device)
            if stream is None:
                stream = torch.Stream(device=device)
                self._copy_streams[device] = stream
        # Allocate on the writing stream: a recycled allocation may still have
        # older work queued on its allocation stream.
        with current_platform.stream(stream) if stream is not None else nullcontext():
            tensor = torch.empty(
                spec.shape,
                dtype=getattr(torch, spec.dtype.removeprefix("torch.")),
                device=device,
            )
        copy = EmbeddingStoreCopy(tensor, stream=stream)
        source = self._read_buffer[
            offset + _MOONCAKE_TENSOR_HEADER.size : offset
            + _MOONCAKE_TENSOR_HEADER.size
            + spec.nbytes
        ]
        if device.type != "cuda":
            tensor.view(torch.uint8).view(-1).copy_(source)
            return copy
        assert stream is not None and compute is not None
        copy.ready = torch.Event()
        try:
            with current_platform.stream(stream):
                tensor.record_stream(compute)
                tensor.view(torch.uint8).view(-1).copy_(source, non_blocking=True)
                copy.ready.record(stream)
        except BaseException as error:
            self._poison([self._read_buffer, copy])
            raise EmbeddingStoreError(
                "Embedding copy completion is unconfirmed; retaining buffers"
            ) from error
        return copy

    def copy_completed(self, copy: EmbeddingStoreCopy, *, wait: bool = False) -> bool:
        """Confirm completion before releasing the receive range or shutting down."""
        self._check_healthy()
        try:
            if copy.ready is None:
                return True
            if wait:
                copy.ready.synchronize()
                return True
            return copy.ready.query()
        except BaseException as error:
            self._poison([self._read_buffer, copy])
            raise EmbeddingStoreError(
                "Embedding copy completion is unconfirmed; retaining buffers"
            ) from error

    def _load_chunk(
        self, expected: dict[str, TensorSpec], device: torch.device
    ) -> dict[str, torch.Tensor]:
        buffer = self.prepare_read_buffer(device)
        return self._copy_chunk(self._read_chunk(expected, buffer), buffer, device)

    def _read_chunk(
        self, expected: dict[str, TensorSpec], buffer: torch.Tensor
    ) -> list[tuple[str, TensorSpec, int]]:
        self._check_healthy()
        base = buffer.data_ptr()
        sizes = [
            _MOONCAKE_TENSOR_HEADER.size + spec.nbytes for spec in expected.values()
        ]
        offsets: list[int] = []
        end = 0
        for size in sizes:
            offsets.append(end)
            end += size
        try:
            results = self.store.batch_get_into(
                list(expected), [base + offset for offset in offsets], sizes
            )
            if not _batch_get_completed_safely(results, sizes):
                raise EmbeddingStoreError("Unsafe batch GET results")
        except BaseException as error:
            self._poison([buffer])
            raise EmbeddingStoreError(
                "Mooncake I/O completion is unconfirmed; retaining read buffer"
            ) from error

        valid: list[tuple[str, TensorSpec, int]] = []
        for (key, spec), offset, size, result in zip(
            expected.items(), offsets, sizes, results, strict=True
        ):
            if result == _MooncakeErrorCode.OBJECT_NOT_FOUND:
                continue
            if result != size:
                logger.warning(
                    "Store GET skipped for %s: result=%d, expected bytes=%d",
                    key,
                    result,
                    size,
                )
                continue
            try:
                _validate_mooncake_tensor_metadata(
                    key,
                    ctypes.string_at(base + offset, _MOONCAKE_TENSOR_HEADER.size),
                    spec,
                )
            except EmbeddingStoreOperationError as error:
                logger.warning("Store GET skipped for %s: %s", key, error)
                continue
            valid.append((key, spec, offset + _MOONCAKE_TENSOR_HEADER.size))
        return valid

    def _copy_chunk(
        self,
        valid: list[tuple[str, TensorSpec, int]],
        buffer: torch.Tensor,
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        if not valid:
            return {}
        # Allocate every destination before submitting any asynchronous copy.
        targets = {
            key: torch.empty(
                spec.shape,
                dtype=getattr(torch, spec.dtype.removeprefix("torch.")),
                device=device,
            )
            for key, spec, _ in valid
        }
        ready = torch.Event() if device.type == "cuda" else None
        try:
            for key, spec, offset in valid:
                targets[key].view(torch.uint8).view(-1).copy_(
                    buffer[offset : offset + spec.nbytes],
                    non_blocking=ready is not None,
                )
            if ready is not None:
                ready.record(torch.accelerator.current_stream(device))
                ready.synchronize()
        except BaseException as error:
            if ready is not None:
                self._poison([buffer, *targets.values(), ready])
                raise EmbeddingStoreError(
                    "Embedding copy completion is unconfirmed; retaining buffers"
                ) from error
            raise
        return targets

    def put_tensor(self, pool_key: str, tensor: torch.Tensor) -> None:
        # Fallback keeps transient registration serialized, including overlapping
        # source views. Normal shared-pool PUTs use independent per-thread headers.
        with self._fallback_put_lock:
            self._put_tensor_serial(pool_key, tensor)

    def _put_tensor_serial(self, pool_key: str, tensor: torch.Tensor) -> None:
        self._check_healthy()
        if not tensor.is_contiguous():
            raise EmbeddingStoreOperationError("embedding tensor must be contiguous")
        metadata = _encode_mooncake_tensor_metadata(tensor)
        # Serialized fallback reuses this header only after PUT completion.
        if self._put_header is None:
            header = ctypes.create_string_buffer(len(metadata))
            ret = self.store.register_buffer(ctypes.addressof(header), len(metadata))
            if ret != 0:
                raise EmbeddingStoreOperationError(
                    f"Failed to register embedding header: {ret}"
                )
            self._put_header = header
        header_ptr = ctypes.addressof(self._put_header)
        ctypes.memmove(header_ptr, metadata, len(metadata))
        data_size = tensor.numel() * tensor.element_size()
        buffers = [
            (tensor, tensor.data_ptr(), data_size),
        ]
        with self._registered_io(buffers) as confirm:
            [result] = self.store.batch_put_from_multi_buffers(
                [pool_key],
                [[header_ptr, tensor.data_ptr()]],
                [[len(metadata), data_size]],
                self.replicate_config,
            )
            confirm(result)
            if result < 0:
                error = EmbeddingStoreOperationError(
                    f"failed to put embedding tensor for {pool_key}; "
                    f"native_code={result}"
                )
                error.native_code = result
                raise error

    def register_put_pool(self, pool: torch.Tensor) -> None:
        """Register the entire P2P slab once with this independent Store engine."""
        with self._put_registration_lock:
            self._check_healthy()
            pointer = pool.data_ptr()
            existing = self._put_buffers.get(pointer)
            if existing is not None:
                if existing is not pool:
                    raise ValueError("PUT pool address reused while registered")
                return
            result = self.store.register_buffer(pointer, pool.nbytes)
            if result != 0:
                raise EmbeddingStoreOperationError("Failed to register shared PUT pool")
            self._put_buffers[pointer] = pool

    def put_registered_tensors(
        self, items: list[tuple[str, torch.Tensor]]
    ) -> list[int]:
        """Publish staged views with a registered header table per PUT thread."""
        self._check_healthy()
        if not items:
            return []
        # A fixed small header table bounds each native batch independently of
        # the payload slab. Headers remain unchanged until the call completes.
        width, capacity = _MOONCAKE_TENSOR_HEADER.size, 128
        with self._put_registration_lock:
            self._check_healthy()
            thread_id = threading.get_ident()
            header = self._batch_put_headers.get(thread_id)
            if header is None:
                header = ctypes.create_string_buffer(width * capacity)
                result = self.store.register_buffer(
                    ctypes.addressof(header), len(header)
                )
                if result != 0:
                    raise EmbeddingStoreOperationError("Failed to register PUT headers")
                self._batch_put_headers[thread_id] = header
            pools = tuple(self._put_buffers.values())
        header_base = ctypes.addressof(header)
        completed = []
        for start in range(0, len(items), capacity):
            self._check_healthy()
            batch = items[start : start + capacity]
            pointers, sizes = [], []
            for index, (_, tensor) in enumerate(batch):
                if not tensor.is_contiguous() or not any(
                    pool.data_ptr() <= tensor.data_ptr()
                    and tensor.data_ptr() + tensor.nbytes
                    <= pool.data_ptr() + pool.nbytes
                    and tensor.device == pool.device
                    for pool in pools
                ):
                    raise ValueError("PUT view is outside the registered shared pool")
                metadata = _encode_mooncake_tensor_metadata(tensor)
                address = header_base + index * width
                ctypes.memmove(address, metadata, len(metadata))
                pointers.append([address, tensor.data_ptr()])
                sizes.append([width, tensor.nbytes])
            try:
                self._check_healthy()
                results = self.store.batch_put_from_multi_buffers(
                    [key for key, _ in batch], pointers, sizes, self.replicate_config
                )
                if (
                    not isinstance(results, list)
                    or len(results) != len(batch)
                    or any(
                        type(x) is not int or (x < 0 and x not in _SAFE_PUT_REJECTIONS)
                        for x in results
                    )
                ):
                    raise EmbeddingStoreError("PUT completion is unconfirmed")
            except BaseException as error:
                self._poison([header, *pools])
                raise EmbeddingStoreError(
                    "PUT completion is unconfirmed; retaining shared pool"
                ) from error
            completed.extend(results)
        return completed

    def _unregister_buffer(self, addr: int) -> None:
        try:
            ret = self.store.unregister_buffer(addr)
        except Exception as error:
            raise EmbeddingStoreError(
                f"could not confirm buffer unregistration addr={addr:#x}"
            ) from error
        if ret != 0:
            raise EmbeddingStoreError(
                f"failed to unregister embedding buffer addr={addr:#x}: {ret}"
            )


def _validate_mooncake_tensor_metadata(
    pool_key: str,
    metadata: bytes,
    expected: TensorSpec,
) -> None:
    magic, dtype, num_tokens, hidden_dim = _MOONCAKE_TENSOR_HEADER.unpack(metadata)
    if magic != _MOONCAKE_TENSOR_OBJECT_MAGIC:
        raise EmbeddingStoreOperationError(
            f"invalid Mooncake tensor metadata header for {pool_key}"
        )
    if _MOONCAKE_DTYPE_TO_TORCH_DTYPE.get(dtype) != expected.dtype:
        raise EmbeddingStoreOperationError(
            f"unexpected Mooncake tensor dtype for {pool_key}: {dtype}"
        )
    if (num_tokens, hidden_dim) != expected.shape:
        raise EmbeddingStoreOperationError(
            f"embedding tensor shape mismatch for {pool_key}: expected={expected.shape}"
        )


def _encode_mooncake_tensor_metadata(tensor: torch.Tensor) -> bytes:
    dtype = str(tensor.dtype)
    if dtype not in _TORCH_DTYPE_TO_MOONCAKE_DTYPE:
        raise EmbeddingStoreOperationError(
            f"unsupported embedding tensor dtype: {dtype}"
        )
    if tensor.ndim != 2:
        raise EmbeddingStoreOperationError(
            f"embedding tensor must be 2D: shape={tuple(tensor.shape)}"
        )
    return _MOONCAKE_TENSOR_HEADER.pack(
        _MOONCAKE_TENSOR_OBJECT_MAGIC,
        _TORCH_DTYPE_TO_MOONCAKE_DTYPE[dtype],
        *tensor.shape,
    )
