# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDS offloading worker — direct GPU<->NVMe via cuFile sync API."""

from collections.abc import Mapping
from typing import Any

import torch

from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import CanonicalKVCaches
from vllm.v1.kv_offload.file_mapper import FileMapper
from vllm.v1.kv_offload.fs.gds.cufile_bindings import (
    CUfileBoolConfigParameter,
    CUfileHandle_t,
    cuFileDriverClose,
    cuFileDriverOpen,
    cuFileHandleDeregister,
    cuFileHandleRegister,
    cuFileRead,
    cuFileSetParameterBool,
    cuFileWrite,
)
from vllm.v1.kv_offload.fs.worker import (
    DirectIOFSWorker,
    FileOp,
    get_max_io_threads,
)


class GDSOffloadingWorker(DirectIOFSWorker):
    """GPU<->NVMe transfers via NVIDIA cuFile synchronous API.

    Each file's I/O is submitted to a thread pool so multiple operations
    overlap on the NVMe device (higher queue depth = higher throughput).

    Compat mode is disabled, so cuFile cannot silently fall back to POSIX
    I/O through bounce buffers.
    """

    extra_config_keys = frozenset({"gds_max_io_threads"})
    api_name = "cuFile"
    probe_hint = (
        "Run `gdscheck -p` to check that GDS is supported for this filesystem and GPU."
        " If the cause is cuFileDriverOpen err=5001"
        " (CU_FILE_DRIVER_NOT_INITIALIZED), the nvidia-fs kernel driver is missing:"
        " /dev/nvidia-fs must exist and be passed into the container. Compat mode is"
        " off, so there is no POSIX fallback; to offload KV without GDS use"
        " --kv-offloading-backend native (host memory) or an LMCache L2 fs adapter"
        " (disk)."
    )

    @classmethod
    def validate_extra_config(cls, extra_config: Mapping[str, Any]) -> None:
        get_max_io_threads(extra_config, "gds_max_io_threads")

    def __init__(
        self,
        file_mapper: FileMapper,
        blocks_per_file: int,
        device: torch.device,
        kv_caches: CanonicalKVCaches,
        root_dir: str,
        extra_config: dict[str, Any],
    ):
        if not current_platform.is_cuda():
            raise RuntimeError("GDS offloading requires an NVIDIA CUDA GPU.")
        super().__init__(
            file_mapper=file_mapper,
            blocks_per_file=blocks_per_file,
            device=device,
            kv_caches=kv_caches,
            root_dir=root_dir,
            max_io_threads=get_max_io_threads(extra_config, "gds_max_io_threads"),
        )

    def open_driver(self) -> None:
        # Staged parameters only apply at driver load, so this must come
        # before cuFileDriverOpen.
        cuFileSetParameterBool(
            CUfileBoolConfigParameter.CUFILE_PARAM_PROPERTIES_ALLOW_COMPAT_MODE,
            False,
        )
        cuFileDriverOpen()

    def close_driver(self) -> None:
        cuFileDriverClose()

    def register_handle(self, fd: int) -> CUfileHandle_t:
        return cuFileHandleRegister(fd)

    def deregister_handle(self, handle: CUfileHandle_t) -> None:
        cuFileHandleDeregister(handle)

    def write_op(self, handle: CUfileHandle_t, op: FileOp) -> int:
        return cuFileWrite(handle, op.device_ptr, op.size_bytes, op.file_offset)

    def read_op(self, handle: CUfileHandle_t, op: FileOp) -> int:
        return cuFileRead(handle, op.device_ptr, op.size_bytes, op.file_offset)
