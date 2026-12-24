# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""hipFile offloading worker — direct GPU<->NVMe via hipFile sync API."""

from collections.abc import Mapping
from typing import Any

import torch

from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import CanonicalKVCaches, KVCacheAccess
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.hipfile.hipfile_bindings import (
    disable_compat_mode,
    hipFileDriverClose,
    hipFileDriverOpen,
    hipFileHandle_t,
    hipFileHandleDeregister,
    hipFileHandleRegister,
    hipFileRead,
    hipFileWrite,
)
from vllm.v1.kv_offload.fs.worker import (
    DirectIOFSWorker,
    FileOp,
    get_max_io_threads,
)

# The direct path needs the device pointer, size, and file offset of every
# transfer to be multiples of this.
_ALIGNMENT = 4096


class HipFileOffloadingWorker(DirectIOFSWorker):
    """GPU<->NVMe transfers via AMD hipFile synchronous API.

    Each file's I/O is submitted to a thread pool so multiple operations
    overlap on the NVMe device (higher queue depth = higher throughput).

    Compat mode is disabled, so hipFile cannot silently fall back to POSIX
    I/O through bounce buffers.
    """

    extra_config_keys = frozenset({"hipfile_max_io_threads"})
    api_name = "hipFile"
    probe_hint = (
        "Run `ais-check` as root to check that hipFile is supported for this "
        "filesystem and GPU."
    )

    @classmethod
    def validate_extra_config(cls, extra_config: Mapping[str, Any]) -> None:
        get_max_io_threads(extra_config, "hipfile_max_io_threads")

    def __init__(
        self,
        file_mapper: FileMapper,
        blocks_per_file: int,
        min_file_size: int,
        device: torch.device,
        kv_caches: CanonicalKVCaches,
        root_dir: str,
        extra_config: dict[str, Any],
    ):
        if not current_platform.is_rocm():
            raise RuntimeError("hipFile offloading requires an AMD ROCm GPU.")
        page_sizes = [t.page_size_bytes for t in kv_caches.tensors] + [
            ref.page_size_bytes for refs in kv_caches.group_data_refs for ref in refs
        ]
        if any(size % _ALIGNMENT for size in page_sizes):
            raise ValueError(
                f"hipFile offloading requires every KV page size to be a multiple "
                f"of {_ALIGNMENT} bytes, got {sorted(set(page_sizes))}."
            )
        super().__init__(
            file_mapper=file_mapper,
            blocks_per_file=blocks_per_file,
            min_file_size=min_file_size,
            device=device,
            kv_caches=kv_caches,
            root_dir=root_dir,
            max_io_threads=get_max_io_threads(extra_config, "hipfile_max_io_threads"),
        )

    @classmethod
    def kv_cache_access(cls, extra_config: Mapping[str, Any]) -> KVCacheAccess:
        # hipFile transfers a single device allocation, not the driver-mapped
        # memory of the extensible KV cache.
        return KVCacheAccess.REGISTERS

    def open_driver(self) -> None:
        disable_compat_mode()
        hipFileDriverOpen()

    def close_driver(self) -> None:
        hipFileDriverClose()

    def register_handle(self, fd: int) -> hipFileHandle_t:
        return hipFileHandleRegister(fd)

    def deregister_handle(self, handle: hipFileHandle_t) -> None:
        hipFileHandleDeregister(handle)

    def write_op(self, handle: hipFileHandle_t, op: FileOp) -> int:
        return hipFileWrite(handle, op.device_ptr, op.size_bytes, op.file_offset)

    def read_op(self, handle: hipFileHandle_t, op: FileOp) -> int:
        return hipFileRead(handle, op.device_ptr, op.size_bytes, op.file_offset)
