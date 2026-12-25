# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Memfd-backed storage entries for shared pinned CPU weights."""

from __future__ import annotations

import ctypes
import fcntl
import mmap
import os
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from vllm.preload.ipc_backends.base import StorageRecord, storage_bytes
from vllm.preload.ipc_backends.serial_utils import SharedFileDescriptor
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime
from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime


def _unregister(runtime: DeviceRuntime, mapping: mmap.mmap) -> None:
    # The finalizer holds the mmap until the last tensor view releases its storage.
    runtime.unregister_host(ctypes.addressof(ctypes.c_char.from_buffer(mapping)))


@dataclass(slots=True)
class MemfdStorageEntry:
    fd: SharedFileDescriptor
    nbytes: int

    @classmethod
    def allocate(cls, size: int, device_index: int) -> StorageRecord:
        fd = SharedFileDescriptor(os.memfd_create("vllm_weight_cache", os.MFD_CLOEXEC))
        try:
            os.ftruncate(fd.fileno(), size)
            entry = cls(fd, size)
            rebuilt = entry.rebuild(device_index)
        except BaseException:
            fd.close()
            raise
        return StorageRecord(owner=entry, storage=rebuilt.storage)

    @classmethod
    def from_storage(cls, source: torch.UntypedStorage) -> StorageRecord:
        size = source.nbytes()
        fd = SharedFileDescriptor(os.memfd_create("vllm_weight_cache", os.MFD_CLOEXEC))
        os.ftruncate(fd.fileno(), size)
        mapping = mmap.mmap(fd.fileno(), size)
        tensor = torch.frombuffer(mapping, dtype=torch.uint8)
        tensor.copy_(storage_bytes(source))
        return StorageRecord(owner=cls(fd, size), storage=tensor.untyped_storage())

    def rebuild(self, device_index: int, cache: dict | None = None) -> StorageRecord:
        mapping = mmap.mmap(self.fd.fileno(), self.nbytes)
        buffer = (ctypes.c_ubyte * self.nbytes).from_buffer(mapping)
        runtime = get_device_runtime()
        if not runtime.register_host(ctypes.addressof(buffer), self.nbytes):
            del buffer
            mapping.close()
            raise ValueError("Could not register pinned CPU weights")
        finalizer = weakref.finalize(buffer, _unregister, runtime, mapping)
        finalizer.atexit = False  # type: ignore[misc]
        tensor = torch.frombuffer(buffer, dtype=torch.uint8)
        return StorageRecord(owner=tensor, storage=tensor.untyped_storage())


def collect_shared_host_entries(
    tensors: Mapping[str, torch.Tensor],
    manifest: Mapping[str, Any],
    storages: Sequence[torch.UntypedStorage],
) -> dict[int, MemfdStorageEntry]:
    """Adopt backing FDs for shared host tensors carrying `shared_host_file`."""
    entries: dict[int, MemfdStorageEntry] = {}
    try:
        for name, tensor in tensors.items():
            if (backing := getattr(tensor, "shared_host_file", None)) is None:
                continue
            index = manifest["tensors"][name]["storage"]
            if index in entries:
                continue
            shared_fd = SharedFileDescriptor(
                fcntl.fcntl(backing.fileno(), fcntl.F_DUPFD_CLOEXEC, 0)
            )
            entries[index] = MemfdStorageEntry(shared_fd, storages[index].nbytes())
    except BaseException:
        for entry in entries.values():
            entry.fd.close()
        raise
    return entries


def materialize_pinned_cpu_storages(
    storages: list[torch.UntypedStorage],
) -> list[StorageRecord]:
    """Move nonempty pinned CPU storages into memfds and wrap the other storages."""
    records = []
    for index in range(len(storages)):
        storage = storages[index]
        if storage.device.type == "cpu" and storage.nbytes() and storage.is_pinned():
            record = MemfdStorageEntry.from_storage(storage)
            # Release the old pinned allocation before copying the next table.
            storages[index] = record.storage
            del storage
            torch.accelerator.empty_host_cache()
        else:
            record = StorageRecord(owner=storage, storage=storage)
        records.append(record)
    return records
