# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host `/dev/shm` weight-cache backend with zero resident GPU VRAM.

The daemon loads, shards, post-processes and warms up the model once on GPU,
packs all GPU weight storages into unlinked `/dev/shm` descriptors (releasing
its GPU allocations completely), and keeps CPU-offloaded tables (e.g. Engram)
in zero-copy `/dev/shm` descriptors. Connecting engines allocate their own
logical GPU storages inside the active allocator context (including
`CuMemAllocator` `weights` pools when `--enable-sleep-mode` is active) and
populate them via pinned H2D DMA copies from `/dev/shm`.
"""

from __future__ import annotations

import ctypes
import mmap
from contextlib import suppress
from dataclasses import dataclass

import torch

from vllm.platforms import current_platform
from vllm.preload.ipc_backends.base import (
    IPCBackendBase,
    StorageEntry,
    StorageRecord,
    storage_bytes,
)
from vllm.preload.ipc_backends.memfd_storage import (
    advise_huge_pages,
    create_shm_descriptor,
    materialize_pinned_cpu_storages,
)
from vllm.preload.ipc_backends.serial_utils import SharedFileDescriptor
from vllm.preload.ipc_backends.torch_ipc import export_tensor
from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime


class HostShmPackOwner:
    """Producer-side owner of one packed `/dev/shm` slab holding GPU weights."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.fd: SharedFileDescriptor = create_shm_descriptor(size, prefer_dev_shm=True)
        self.mapping: mmap.mmap | None = mmap.mmap(self.fd.fileno(), size)
        advise_huge_pages(self.mapping, size)

    def host_tensor(self) -> torch.Tensor:
        assert self.mapping is not None
        return torch.frombuffer(self.mapping, dtype=torch.uint8)

    def close(self) -> None:
        mapping, self.mapping = self.mapping, None
        if mapping is not None:
            with suppress(BufferError, OSError):
                mapping.close()
        self.fd.close()


@dataclass(slots=True)
class HostShmPackSlice:
    """Producer-side metadata linking one logical GPU storage to its pack."""

    pack: HostShmPackOwner
    nbytes: int

    def close(self) -> None:
        self.pack.close()


class _MappedHostPack:
    """Temporary read-only pinned mmap of one packed `/dev/shm` FD during rebuild."""

    def __init__(
        self, fd: SharedFileDescriptor, pack_size: int, device_index: int
    ) -> None:
        self.device_index = device_index
        self.pack_size = pack_size
        self.mapping: mmap.mmap | None = mmap.mmap(
            fd.fileno(), pack_size, flags=mmap.MAP_PRIVATE
        )
        advise_huge_pages(self.mapping, pack_size)
        self.runtime = get_device_runtime()
        self.ptr = ctypes.addressof(ctypes.c_char.from_buffer(self.mapping))
        self.registered = False
        with suppress(Exception):
            self.registered = bool(self.runtime.register_host(self.ptr, pack_size))
        self.host_view: torch.Tensor | None = torch.frombuffer(
            self.mapping, dtype=torch.uint8
        )

    def close(self) -> None:
        mapping, self.mapping = self.mapping, None
        if mapping is None:
            return
        self.host_view = None
        if self.registered:
            with suppress(Exception):
                torch.accelerator.synchronize(self.device_index)
            with suppress(Exception):
                self.runtime.unregister_host(self.ptr)
            self.registered = False
        with suppress(BufferError, OSError):
            mapping.close()


@dataclass(slots=True)
class EmptyAcceleratorStorageEntry:
    """Zero-byte accelerator storage that requires no producer GPU handle."""

    def rebuild(self, device_index: int, cache: dict | None = None) -> StorageRecord:
        device = torch.device(current_platform.device_type, device_index)
        with torch.accelerator.device_index(device_index):
            empty = torch.empty(0, dtype=torch.uint8, device=device)
        return StorageRecord(owner=empty, storage=empty.untyped_storage())


@dataclass(slots=True)
class HostShmGpuStorageEntry:
    """A logical GPU storage packed inside a `/dev/shm` descriptor."""

    fd: SharedFileDescriptor
    pack_size: int
    byte_offset: int
    nbytes: int

    def open_pack(
        self, device_index: int, cache: dict | None
    ) -> tuple[_MappedHostPack, bool]:
        pack_key = ("host_shm_pack", self.fd)
        if cache is not None:
            pack = cache.get(pack_key)
            if pack is None:
                pack = _MappedHostPack(self.fd, self.pack_size, device_index)
                cache[pack_key] = pack
                cleanups = cache.get("__cleanups__")
                if isinstance(cleanups, list):
                    cleanups.append(pack.close)
                    return pack, False
                return pack, True
            return pack, False
        return _MappedHostPack(self.fd, self.pack_size, device_index), True

    def rebuild(self, device_index: int, cache: dict | None = None) -> StorageRecord:
        slice_key = ("host_shm_slice", self.fd, self.byte_offset, self.nbytes)
        if cache is not None and (cached := cache.get(slice_key)) is not None:
            return cached
        device = torch.device(current_platform.device_type, device_index)
        pack, must_close = self.open_pack(device_index, cache)
        try:
            assert pack.host_view is not None
            src = pack.host_view[self.byte_offset : self.byte_offset + self.nbytes]
            with torch.accelerator.device_index(device_index):
                gpu_buf = torch.empty(self.nbytes, dtype=torch.uint8, device=device)
                gpu_buf.copy_(src, non_blocking=pack.registered)
        finally:
            if must_close:
                pack.close()
        record = StorageRecord(owner=gpu_buf, storage=gpu_buf.untyped_storage())
        if cache is not None:
            cache[slice_key] = record
        return record


class HostShmIPCBackend(IPCBackendBase):
    """Offload canonical GPU weight storages to `/dev/shm` with 0 resident VRAM."""

    _ALIGNMENT = 512

    def __init__(self, max_allocation_bytes: int = 1 << 30) -> None:
        if max_allocation_bytes < 0:
            raise ValueError("max_allocation_bytes must be non-negative")
        self.max_allocation_bytes = max_allocation_bytes

    @classmethod
    def _plan_packs(
        cls, sizes: list[int], max_allocation_bytes: int
    ) -> list[list[int]]:
        packs: list[list[int]] = []
        offsets: list[int] = []
        end = 0
        for size in sizes:
            if not max_allocation_bytes or size > max_allocation_bytes:
                if offsets:
                    packs.append(offsets)
                    offsets = []
                packs.append([0])
                end = 0
                continue
            offset = (end + cls._ALIGNMENT - 1) // cls._ALIGNMENT * cls._ALIGNMENT
            if offsets and offset + size > max_allocation_bytes:
                packs.append(offsets)
                offsets = []
                offset = 0
            offsets.append(offset)
            end = offset + size
        if offsets:
            packs.append(offsets)
        return packs

    def materialize(self, storages: list[torch.UntypedStorage]) -> list[StorageRecord]:
        records = materialize_pinned_cpu_storages(storages)
        groups: dict[int, list[int]] = {}
        for index, record in enumerate(records):
            storage = record.storage
            if storage.device.type == "cpu":
                continue
            if not storage.nbytes():
                empty_cpu = torch.UntypedStorage(0)
                records[index] = StorageRecord(
                    owner=EmptyAcceleratorStorageEntry(),
                    storage=empty_cpu,
                )
                storages[index] = empty_cpu
                continue
            assert storage.device.index is not None
            groups.setdefault(storage.device.index, []).append(index)

        owners: list[HostShmPackOwner] = []
        runtime = get_device_runtime()
        try:
            for device_index, indices in groups.items():
                sizes = [records[index].storage.nbytes() for index in indices]
                position = 0
                for offsets in self._plan_packs(sizes, self.max_allocation_bytes):
                    pack_indices = indices[position : position + len(offsets)]
                    position += len(offsets)
                    sources = [
                        storage_bytes(records[index].storage) for index in pack_indices
                    ]
                    pack_nbytes = offsets[-1] + sources[-1].numel()
                    owner = HostShmPackOwner(pack_nbytes)
                    owners.append(owner)
                    assert owner.mapping is not None
                    host_buffer = owner.host_tensor()
                    ptr = ctypes.addressof(ctypes.c_char.from_buffer(owner.mapping))
                    registered = False
                    try:
                        with suppress(Exception):
                            registered = bool(runtime.register_host(ptr, pack_nbytes))
                        with torch.accelerator.device_index(device_index):
                            for source, offset in zip(sources, offsets, strict=True):
                                host_buffer[offset : offset + source.numel()].copy_(
                                    source, non_blocking=registered
                                )
                            if registered:
                                torch.accelerator.synchronize(device_index)
                    finally:
                        if registered:
                            with suppress(Exception):
                                runtime.unregister_host(ptr)
                    host_storage = host_buffer.untyped_storage()
                    for index, offset, source in zip(
                        pack_indices, offsets, sources, strict=True
                    ):
                        records[index] = StorageRecord(
                            owner=HostShmPackSlice(pack=owner, nbytes=source.numel()),
                            storage=host_storage,
                            byte_offset=offset,
                        )
                        storages[index] = host_storage
                    del sources, host_buffer, host_storage
                    with torch.accelerator.device_index(device_index):
                        torch.accelerator.empty_cache()
        except BaseException:
            for owner in owners:
                with suppress(BaseException):
                    owner.close()
            raise
        return records

    def export_storage(self, record: StorageRecord) -> StorageEntry:
        if isinstance(record.owner, HostShmPackSlice):
            return HostShmGpuStorageEntry(
                fd=record.owner.pack.fd,
                pack_size=record.owner.pack.size,
                byte_offset=record.byte_offset,
                nbytes=record.owner.nbytes,
            )
        if isinstance(record.owner, EmptyAcceleratorStorageEntry):
            return record.owner
        return export_tensor(record)
