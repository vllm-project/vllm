# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDS offloading worker — direct GPU<->NVMe via cuFile sync API."""

import contextlib
import ctypes
import ctypes.util
from concurrent.futures import Future
from typing import Any

import torch

from vllm.platforms import current_platform
from vllm.v1.kv_offload.base import CanonicalKVCaches, IOCompletion
from vllm.v1.kv_offload.compute_wait import wait_for_event_on_compute_stream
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
from vllm.v1.kv_offload.fs.worker import DirectIOFSWorker, FileOp

_CudaHostFn = ctypes.CFUNCTYPE(None, ctypes.c_void_p)
_cudart: ctypes.CDLL | None = None


def _get_cudart() -> ctypes.CDLL:
    global _cudart
    if _cudart is not None:
        return _cudart

    lib_path = ctypes.util.find_library("cudart")
    candidates = [lib_path] if lib_path else []
    candidates.extend(("libcudart.so", "libcudart.so.13", "libcudart.so.12"))
    last_error: OSError | None = None
    for candidate in candidates:
        if not candidate:
            continue
        try:
            _cudart = ctypes.CDLL(candidate)
            break
        except OSError as exc:
            last_error = exc
    else:
        raise OSError("Cannot find libcudart.so") from last_error

    _cudart.cudaLaunchHostFunc.argtypes = [
        ctypes.c_void_p,
        _CudaHostFn,
        ctypes.c_void_p,
    ]
    _cudart.cudaLaunchHostFunc.restype = ctypes.c_int
    return _cudart


def _launch_host_func(stream: torch.cuda.Stream, host_fn: Any) -> None:
    err = _get_cudart().cudaLaunchHostFunc(
        ctypes.c_void_p(stream.cuda_stream), host_fn, None
    )
    if err != 0:
        raise RuntimeError(f"cudaLaunchHostFunc failed: {err}")


class _GDSIoCompletion:
    """Future completion whose CUDA event is recorded after a host wait."""

    __slots__ = ("_future", "_host_fn", "event")

    def __init__(
        self,
        future: Future,
        stream: torch.cuda.Stream,
        device: torch.device,
    ):
        self._future = future
        self.event = torch.Event()

        def _wait(_userdata: int) -> None:
            # Host functions must not call CUDA APIs.
            with contextlib.suppress(BaseException):
                future.result()

        self._host_fn = _CudaHostFn(_wait)
        with torch.accelerator.device_index(device.index):
            _launch_host_func(stream, self._host_fn)
            self.event.record(stream)

    def done(self) -> bool:
        return self._future.done()

    def result(self, timeout: float | None = None) -> object:
        return self._future.result(timeout)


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
    )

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
            max_io_threads=int(extra_config.get("gds_max_io_threads", 32)),
        )
        self._device = device
        self._io_done_stream = torch.cuda.Stream(device=device)
        self._live_completions: list[_GDSIoCompletion] = []

    def submit_io(
        self,
        file_ops: list[tuple[str, list[FileOp]]],
        is_store: bool,
        ready_event: torch.Event,
    ) -> list[IOCompletion]:
        self._live_completions = [
            completion
            for completion in self._live_completions
            if not completion.event.query()
        ]
        completions: list[IOCompletion] = []
        for future in super().submit_io(file_ops, is_store, ready_event):
            assert isinstance(future, Future)
            completion = _GDSIoCompletion(future, self._io_done_stream, self._device)
            self._live_completions.append(completion)
            completions.append(completion)
        return completions

    def make_compute_wait(self, job_ids: set[int]) -> None:
        for job_id in job_ids:
            transfer = self._transfers.get(job_id)
            if transfer is None:
                continue
            for completion in transfer.completions:
                assert isinstance(completion, _GDSIoCompletion)
                wait_for_event_on_compute_stream(completion.event)

    def open_driver(self) -> None:
        # Staged parameters only apply at driver load, so this must come
        # before cuFileDriverOpen.
        cuFileSetParameterBool(
            CUfileBoolConfigParameter.CUFILE_PARAM_PROPERTIES_ALLOW_COMPAT_MODE,
            False,
        )
        cuFileDriverOpen()

    def close_driver(self) -> None:
        stream = getattr(self, "_io_done_stream", None)
        try:
            if stream is not None:
                stream.synchronize()
        finally:
            cuFileDriverClose()

    def register_handle(self, fd: int) -> CUfileHandle_t:
        return cuFileHandleRegister(fd)

    def deregister_handle(self, handle: CUfileHandle_t) -> None:
        cuFileHandleDeregister(handle)

    def write_op(self, handle: CUfileHandle_t, op: FileOp) -> int:
        return cuFileWrite(handle, op.device_ptr, op.size_bytes, op.file_offset)

    def read_op(self, handle: CUfileHandle_t, op: FileOp) -> int:
        return cuFileRead(handle, op.device_ptr, op.size_bytes, op.file_offset)
