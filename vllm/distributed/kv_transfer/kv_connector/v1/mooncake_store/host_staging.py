# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pinned host staging for MooncakeStoreConnector transfers.

Mooncake copies between its (pageable) local segment and the KV cache with a
synchronous `cudaMemcpy`. The CUDA driver holds the context lock for the whole
call, including its own pageable bounce copy, so the engine's kernel and graph
launches stall for milliseconds behind every key.

With staging, Mooncake only sees pinned host addresses, for which it uses a
plain `memcpy` without any CUDA call. The connector moves the bytes between the
staging buffers and the KV cache itself with batched async copies on its own
non-blocking stream, ordered by events.
"""

import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.store_service import (
    MooncakeStoreService,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.host_memory import pin_tensor, unpin_tensor
from vllm.utils.math_utils import round_up
from vllm.v1.simple_kv_offload.cuda_mem_ops import (
    CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
    CU_MEMCPY_SRC_ACCESS_ORDER_STREAM,
    batch_memcpy,
)
from vllm.v1.simple_kv_offload.host_buffer import alloc_host_buffer

logger = init_logger(__name__)

# Alignment of each key's slot in a staging buffer.
STAGING_ALIGNMENT = 256

# Staging budget per transfer thread when `host_staging_bytes` is unset and the
# GPU needs staging: two 256 MiB buffers, each holding several KV keys.
DEFAULT_HOST_STAGING_BYTES = 512 * 1024 * 1024


def uses_host_page_tables(device_index: int) -> bool:
    """Whether the GPU reads pageable host memory through the host's page tables.

    This holds on a hardware-coherent host link such as NVLink-C2C (Grace).
    There the driver copies pageable memory without its CPU bounce copy, so the
    context lock is not held for long and staging is not needed.
    """
    from cuda.bindings import driver as drv

    attribute = (
        drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
    )
    err, device = drv.cuDeviceGet(device_index)
    if err == drv.CUresult.CUDA_SUCCESS:
        err, value = drv.cuDeviceGetAttribute(attribute, device)
    if err != drv.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuDeviceGetAttribute({attribute}) failed: {err}")
    return bool(value)


def resolve_host_staging_bytes(configured: int | None, device_index: int) -> int:
    """The staging budget per transfer thread; 0 disables staging.

    An explicit `host_staging_bytes` wins. Unset, staging is on with
    `DEFAULT_HOST_STAGING_BYTES` on CUDA GPUs that reach host memory over a
    non-coherent link (PCIe), and off elsewhere, including NVLink-C2C.
    """
    if configured is not None:
        return configured
    if not current_platform.is_cuda():
        return 0
    try:
        coherent = uses_host_page_tables(device_index)
    except (ImportError, RuntimeError) as e:
        logger.warning("Mooncake host staging left off: %s", e)
        return 0
    return 0 if coherent else DEFAULT_HOST_STAGING_BYTES


@dataclass(frozen=True)
class StagingBatch:
    """Keys `[start, end)` of a transfer that go through one staging buffer.

    `key_offsets[i]` is the buffer offset of key `start + i`, whose pieces are
    packed back to back from there. `None` marks a single key larger than a
    buffer, which is transferred directly without staging.
    """

    start: int
    end: int
    key_offsets: list[int] | None


def plan_staging_batches(
    sizes: list[list[int]], buffer_bytes: int
) -> list[StagingBatch]:
    """Pack keys, in order, into batches that each fit one staging buffer."""
    batches: list[StagingBatch] = []
    start, offsets, used = 0, [], 0
    for i, key_sizes in enumerate(sizes):
        key_bytes = round_up(sum(key_sizes), STAGING_ALIGNMENT)
        if offsets and used + key_bytes > buffer_bytes:
            batches.append(StagingBatch(start, i, offsets))
            start, offsets, used = i, [], 0
        if key_bytes > buffer_bytes:
            batches.append(StagingBatch(i, i + 1, None))
            start = i + 1
            continue
        offsets.append(used)
        used += key_bytes
    if offsets:
        batches.append(StagingBatch(start, len(sizes), offsets))
    return batches


def piece_copy_ranges(
    buffer_addr: int,
    key_offsets: list[int],
    addrs: list[list[int]],
    sizes: list[list[int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(device, staging, size)` arrays, one entry per piece."""
    device_addrs: list[int] = []
    staging_addrs: list[int] = []
    piece_sizes: list[int] = []
    for key_offset, key_addrs, key_sizes in zip(key_offsets, addrs, sizes, strict=True):
        staging_addr = buffer_addr + key_offset
        for addr, size in zip(key_addrs, key_sizes, strict=True):
            device_addrs.append(addr)
            staging_addrs.append(staging_addr)
            piece_sizes.append(size)
            staging_addr += size
    return (
        np.array(device_addrs, dtype=np.uint64),
        np.array(staging_addrs, dtype=np.uint64),
        np.array(piece_sizes, dtype=np.uint64),
    )


class MooncakeHostStaging:
    """Two pinned staging buffers and a copy stream owned by one transfer thread.

    `get` and `put` keep the contract of `MooncakeStoreService.get` / `put`:
    one result per key, and the transfer is complete when they return. While
    Mooncake fills or drains one buffer, the other buffer's copy is in flight.
    """

    def __init__(
        self,
        store_service: MooncakeStoreService,
        total_bytes: int,
        device: torch.device,
    ) -> None:
        self.store_service = store_service
        self.device = device
        self.buffer_bytes = total_bytes // 2 // STAGING_ALIGNMENT * STAGING_ALIGNMENT
        if self.buffer_bytes <= 0:
            raise ValueError(f"host_staging_bytes={total_bytes} is too small")
        self._buffers: list[torch.Tensor] = []
        self._registered: list[int] = []
        try:
            for _ in range(2):
                buffer = alloc_host_buffer(self.buffer_bytes)
                pin_tensor(buffer)
                self._buffers.append(buffer)
                addr = buffer.data_ptr()
                ret = store_service.store.register_buffer(addr, buffer.nbytes)
                if ret != 0:
                    raise RuntimeError(
                        f"Mooncake register_buffer failed for staging {addr:#x}: {ret}"
                    )
                self._registered.append(addr)
        except Exception:
            self.close()
            raise
        self._stream = torch.cuda.Stream(device=device)
        # Created up front: event creation takes the CUDA context lock.
        self._events = [torch.cuda.Event() for _ in self._buffers]
        for event in self._events:
            event.record(self._stream)
        self._bound_thread: int | None = None
        logger.info(
            "Mooncake host staging: 2 x %.1f MiB pinned buffers on %s",
            self.buffer_bytes / 2**20,
            device,
        )

    def close(self) -> None:
        for addr in self._registered:
            if self.store_service.store.unregister_buffer(addr) != 0:
                logger.warning("Mooncake unregister_buffer failed for %#x", addr)
        self._registered = []
        for buffer in self._buffers:
            unpin_tensor(buffer)
        self._buffers = []

    def _bind_thread(self) -> None:
        # Driver-API copies need the device context current on this thread.
        if self._bound_thread != threading.get_ident():
            current_platform.set_device(self.device)
            self._bound_thread = threading.get_ident()

    def _sync(self) -> None:
        for event in self._events:
            event.synchronize()

    def get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        ready_event: torch.cuda.Event | None = None,
    ) -> list[int]:
        """Load keys into device pieces after the work `ready_event` marks."""
        self._bind_thread()
        if ready_event is not None:
            self._stream.wait_event(ready_event)
        results: list[int] = []
        try:
            for i, batch in enumerate(plan_staging_batches(sizes, self.buffer_bytes)):
                s, e = batch.start, batch.end
                if batch.key_offsets is None:
                    if ready_event is not None:
                        ready_event.synchronize()
                    results += self.store_service.get(keys[s:e], addrs[s:e], sizes[s:e])
                    continue
                buffer, event = self._buffers[i % 2], self._events[i % 2]
                # The previous copy out of this buffer must be done.
                event.synchronize()
                base = buffer.data_ptr()
                res = self.store_service.get(
                    keys[s:e],
                    [[base + offset] for offset in batch.key_offsets],
                    [[sum(key_sizes)] for key_sizes in sizes[s:e]],
                )
                results += res
                ok = [j for j, r in enumerate(res) if r >= 0]
                if not ok:
                    continue
                device, staging, nbytes = piece_copy_ranges(
                    base,
                    [batch.key_offsets[j] for j in ok],
                    [addrs[s + j] for j in ok],
                    [sizes[s + j] for j in ok],
                )
                batch_memcpy(
                    device,
                    staging,
                    nbytes,
                    self._stream,
                    CU_MEMCPY_SRC_ACCESS_ORDER_ANY,
                )
                event.record(self._stream)
        finally:
            # Nothing may land in the KV cache after the load reports back.
            self._sync()
        return results

    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        replicate_config: Any,
    ) -> list[int]:
        """Store device pieces; the caller has already fenced their producers."""
        self._bind_thread()
        batches = plan_staging_batches(sizes, self.buffer_bytes)
        group_ids = getattr(replicate_config, "group_ids", None)
        split_group_ids = bool(group_ids) and len(batches) > 1
        results: list[int] = []

        def copy_out(i: int) -> None:
            batch = batches[i]
            if batch.key_offsets is None:
                return
            s, e = batch.start, batch.end
            device, staging, nbytes = piece_copy_ranges(
                self._buffers[i % 2].data_ptr(),
                batch.key_offsets,
                addrs[s:e],
                sizes[s:e],
            )
            batch_memcpy(
                staging, device, nbytes, self._stream, CU_MEMCPY_SRC_ACCESS_ORDER_STREAM
            )
            self._events[i % 2].record(self._stream)

        try:
            if batches:
                copy_out(0)
            for i, batch in enumerate(batches):
                # Fill the other buffer while this one is being stored.
                if i + 1 < len(batches):
                    copy_out(i + 1)
                s, e = batch.start, batch.end
                if split_group_ids:
                    replicate_config.group_ids = group_ids[s:e]
                if batch.key_offsets is None:
                    results += self.store_service.put(
                        keys[s:e], addrs[s:e], sizes[s:e], replicate_config
                    )
                    continue
                self._events[i % 2].synchronize()
                base = self._buffers[i % 2].data_ptr()
                results += self.store_service.put(
                    keys[s:e],
                    [[base + offset] for offset in batch.key_offsets],
                    [[sum(key_sizes)] for key_sizes in sizes[s:e]],
                    replicate_config,
                )
        finally:
            if split_group_ids:
                replicate_config.group_ids = group_ids
            self._sync()
        return results
