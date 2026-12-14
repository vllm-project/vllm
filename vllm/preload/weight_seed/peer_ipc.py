# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `peer_ipc` weight mover: copy storages between GPUs on one host."""

import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

import torch

from vllm.platforms import current_platform
from vllm.preload.ipc_backends.base import rebuild_entries, record_bytes
from vllm.preload.ipc_backends.torch_ipc import TorchIPCBackend
from vllm.preload.weight_seed.core import PEER_IPC_BACKEND, WeightMover

if TYPE_CHECKING:
    from vllm.preload.ipc_backends.base import IPCBackendBase, StorageRecord


class PeerIpcMover(WeightMover):
    """Copy storages through node-local weight-sharing handles."""

    name = PEER_IPC_BACKEND

    def __init__(
        self,
        device_index: int | None = None,
        ipc_backend: "IPCBackendBase | None" = None,
    ):
        # The D2D serving thread never set a device, and an IPC handle must
        # name the daemon's device; None means the device is already current
        # (e.g. the loader's own thread).
        self._device_index = device_index
        self._ipc_backend = ipc_backend or TorchIPCBackend()

    def prepare_seed(self, storages: list["StorageRecord"]) -> dict:
        if self._device_index is not None:
            torch.accelerator.set_device_index(self._device_index)
        index = torch.accelerator.current_device_index()
        gpu_uuid = None
        if torch.accelerator.device_count() > 0 and current_platform.is_cuda_alike():
            gpu_uuid = current_platform.get_device_uuid(index)
        entries = [self._ipc_backend.export_storage(record) for record in storages]
        return {
            "backend": self.name,
            "storages": entries,
            "source_device_index": index,
            "source_gpu_uuid": gpu_uuid,
        }

    @staticmethod
    def _resolve_source(
        storages: list[Mapping], seed: Mapping
    ) -> tuple[int, list[Any]]:
        source_index = seed["source_device_index"]
        source_gpu_uuid = seed.get("source_gpu_uuid")
        if source_gpu_uuid is not None:
            source_index = next(
                (
                    index
                    for index in range(torch.accelerator.device_count())
                    if current_platform.get_device_uuid(index) == source_gpu_uuid
                ),
                None,
            )
            if source_index is None:
                raise RuntimeError(
                    f"Source GPU {source_gpu_uuid} is not visible to this "
                    "mirror; cannot open its local weight handle."
                )
        entries = seed["storages"]
        if len(entries) != len(storages):
            raise RuntimeError("Source daemon omitted manifest storages")
        return source_index, entries

    def start_copy_into(
        self,
        storages: list[Mapping],
        seed: Mapping,
        buffers: list[torch.Tensor],
        indices: Sequence[int],
    ) -> Callable[[bool], float | None]:
        source_index, entries = self._resolve_source(storages, seed)
        sources = rebuild_entries([entries[i] for i in indices], source_index)
        dests = [buffers[i] for i in indices]
        gpu_device = next((buf.device for buf in dests if buf.is_cuda), None)
        stream = (
            torch.cuda.Stream(device=gpu_device) if gpu_device is not None else None
        )
        start_ev = torch.cuda.Event(enable_timing=True) if stream is not None else None
        end_ev = torch.cuda.Event(enable_timing=True) if stream is not None else None
        t0 = time.perf_counter()
        try:
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                if start_ev is not None:
                    start_ev.record(stream)
                for source, buf in zip(sources, dests, strict=True):
                    source_bytes = record_bytes(source, buf.nbytes)
                    buf.copy_(source_bytes, non_blocking=True)
                    if stream is not None and buf.is_cuda:
                        buf.record_stream(stream)
                if end_ev is not None:
                    end_ev.record(stream)
        except BaseException:
            if stream is not None:
                stream.synchronize()
            sources.clear()
            dests.clear()
            raise
        cpu_elapsed = time.perf_counter() - t0

        def _finish(raise_errors: bool) -> float | None:
            try:
                if stream is not None:
                    stream.synchronize()
                    assert start_ev is not None and end_ev is not None
                    return start_ev.elapsed_time(end_ev) / 1e3
                return cpu_elapsed
            finally:
                sources.clear()
                dests.clear()

        return _finish

    def copy_into(
        self,
        storages: list[Mapping],
        seed: Mapping,
        buffers: list[torch.Tensor],
        indices: Sequence[int] | None = None,
    ) -> None:
        selected = range(len(storages)) if indices is None else indices
        self.start_copy_into(storages, seed, buffers, selected)(True)
