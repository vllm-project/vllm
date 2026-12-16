# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared-memory / memfd storage entries for CPU weights (pinned and large pageable)."""

from __future__ import annotations

import ctypes
import fcntl
import mmap
import os
import shutil
import tempfile
import weakref
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from typing import Any

import torch

from vllm.preload.ipc_backends.base import StorageRecord, storage_bytes
from vllm.preload.ipc_backends.serial_utils import SharedFileDescriptor
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime
from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime

_SHM_DIR = "/dev/shm"
# Move pageable CPU storages at or above 1 MiB to shared-memory FDs as well so
# large CPU tables never hit the Unix-socket by-value MAX_MSG_SIZE limit.
LARGE_CPU_SHM_THRESHOLD_BYTES = 1 << 20
# Keep small pinned tables (e.g. PLE tables) on anonymous `memfd:vllm_weight_cache`
# while placing large (>= 64 MiB) offloaded tables (e.g. multi-GiB CPU Engram)
# and `host_shm` packs in `/dev/shm` when sufficient tmpfs space is available.
_DEV_SHM_PINNED_MIN_BYTES = 64 << 20
_DEV_SHM_HEADROOM_BYTES = 64 << 20
_THP_MIN_BYTES = 2 << 20
_MADV_COLLAPSE = 25


def create_shm_descriptor(
    size: int, *, prefer_dev_shm: bool = False
) -> SharedFileDescriptor:
    """Create an owner-only unlinked `/dev/shm` file descriptor or `memfd`."""
    if prefer_dev_shm and os.path.isdir(_SHM_DIR):
        path: str | None = None
        try:
            if shutil.disk_usage(_SHM_DIR).free >= size + _DEV_SHM_HEADROOM_BYTES:
                with tempfile.NamedTemporaryFile(
                    prefix="vllm_weight_cache_", dir=_SHM_DIR, delete=False
                ) as tmp:
                    path = tmp.name
                    os.chmod(path, 0o600)
                    fd = os.open(path, os.O_RDWR | getattr(os, "O_CLOEXEC", 0))
                os.unlink(path)
                path = None
                os.ftruncate(fd, size)
                return SharedFileDescriptor(fd)
        except OSError:
            if path is not None:
                with suppress(OSError):
                    os.unlink(path)
    fd = os.memfd_create("vllm_weight_cache", os.MFD_CLOEXEC)
    os.ftruncate(fd, size)
    return SharedFileDescriptor(fd)


def advise_huge_pages(mapping: mmap.mmap, size: int) -> None:
    """Best-effort 2 MiB THP hint + MADV_COLLAPSE for large shared mappings."""
    if size < _THP_MIN_BYTES:
        return
    madv_hugepage = getattr(mmap, "MADV_HUGEPAGE", None)
    if madv_hugepage is not None:
        with suppress(OSError):
            mapping.madvise(madv_hugepage)
    with suppress(OSError, AttributeError):
        addr = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        libc = ctypes.CDLL(None, use_errno=True)
        libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        libc.madvise(addr, size, _MADV_COLLAPSE)


def _unregister(runtime: DeviceRuntime, mapping: mmap.mmap) -> None:
    # The finalizer holds the mmap until the last tensor view releases its storage.
    runtime.unregister_host(ctypes.addressof(ctypes.c_char.from_buffer(mapping)))


def _close_mapping(mapping: mmap.mmap) -> None:
    with suppress(BufferError, OSError):
        mapping.close()


@dataclass(slots=True)
class MemfdStorageEntry:
    fd: SharedFileDescriptor
    nbytes: int
    pin_memory: bool = True

    @classmethod
    def from_storage(
        cls,
        source: torch.UntypedStorage,
        *,
        pin_memory: bool = True,
        prefer_dev_shm: bool | None = None,
    ) -> StorageRecord:
        size = source.nbytes()
        if prefer_dev_shm is None:
            prefer_dev_shm = (not pin_memory) or (size >= _DEV_SHM_PINNED_MIN_BYTES)
        fd = create_shm_descriptor(size, prefer_dev_shm=prefer_dev_shm)
        mapping = mmap.mmap(fd.fileno(), size)
        advise_huge_pages(mapping, size)
        tensor = torch.frombuffer(mapping, dtype=torch.uint8)
        tensor.copy_(storage_bytes(source))
        return StorageRecord(
            owner=cls(fd, size, pin_memory=pin_memory),
            storage=tensor.untyped_storage(),
        )

    def rebuild(self, device_index: int, cache: dict | None = None) -> StorageRecord:
        key = (self.fd, self.pin_memory)
        if cache is not None and (cached := cache.get(key)) is not None:
            return cached
        if self.pin_memory:
            mapping = mmap.mmap(self.fd.fileno(), self.nbytes, flags=mmap.MAP_SHARED)
            advise_huge_pages(mapping, self.nbytes)
            buffer = (ctypes.c_ubyte * self.nbytes).from_buffer(mapping)
            runtime = get_device_runtime()
            if not runtime.register_host(ctypes.addressof(buffer), self.nbytes):
                del buffer
                mapping.close()
                raise ValueError("Could not register pinned CPU weights")
            finalizer = weakref.finalize(buffer, _unregister, runtime, mapping)
            finalizer.atexit = False  # type: ignore[misc]
            tensor = torch.frombuffer(buffer, dtype=torch.uint8)
        else:
            # Copy-on-write private mapping keeps reads zero-copy while isolating
            # any local mutation on unpinned host buffers.
            mapping = mmap.mmap(self.fd.fileno(), self.nbytes, flags=mmap.MAP_PRIVATE)
            advise_huge_pages(mapping, self.nbytes)
            buffer = (ctypes.c_ubyte * self.nbytes).from_buffer(mapping)
            finalizer = weakref.finalize(buffer, _close_mapping, mapping)
            finalizer.atexit = False  # type: ignore[misc]
            tensor = torch.frombuffer(buffer, dtype=torch.uint8)
        record = StorageRecord(owner=tensor, storage=tensor.untyped_storage())
        if cache is not None:
            cache[key] = record
        return record


def collect_shared_host_entries(
    tensors: Mapping[str, torch.Tensor],
    manifest: Mapping[str, Any],
    storages: Sequence[torch.UntypedStorage],
) -> dict[int, MemfdStorageEntry]:
    """Adopt backing FDs for shared host tensors carrying `shared_host_file`
    or `_vllm_uva_host_storage`."""
    entries: dict[int, MemfdStorageEntry] = {}
    try:
        for name, tensor in tensors.items():
            index = manifest["tensors"][name]["storage"]
            if index in entries:
                continue
            if (backing := getattr(tensor, "shared_host_file", None)) is not None:
                shared_fd = SharedFileDescriptor(
                    fcntl.fcntl(backing.fileno(), fcntl.F_DUPFD_CLOEXEC, 0)
                )
                entries[index] = MemfdStorageEntry(
                    shared_fd, storages[index].nbytes(), pin_memory=True
                )
            elif getattr(tensor, "_vllm_uva_host_storage", False):
                record = MemfdStorageEntry.from_storage(
                    storages[index], pin_memory=True
                )
                assert isinstance(record.owner, MemfdStorageEntry)
                entries[index] = record.owner
    except BaseException:
        for entry in entries.values():
            entry.fd.close()
        raise
    return entries


def materialize_pinned_cpu_storages(
    storages: list[torch.UntypedStorage],
) -> list[StorageRecord]:
    """Move pinned CPU storages and large (>= 1 MiB) pageable CPU storages into
    `/dev/shm` / memfd descriptors, wrapping remaining small storages as-is."""
    records = []
    for index in range(len(storages)):
        storage = storages[index]
        is_pinned = storage.device.type == "cpu" and storage.is_pinned()
        is_large_cpu = (
            storage.device.type == "cpu"
            and storage.nbytes() >= LARGE_CPU_SHM_THRESHOLD_BYTES
        )
        if (
            storage.device.type == "cpu"
            and storage.nbytes()
            and (is_pinned or is_large_cpu)
        ):
            record = MemfdStorageEntry.from_storage(storage, pin_memory=is_pinned)
            # Release the old allocation before copying the next table.
            storages[index] = record.storage
            del storage
            if is_pinned:
                torch.accelerator.empty_host_cache()
        else:
            record = StorageRecord(owner=storage, storage=storage)
        records.append(record)
    return records
