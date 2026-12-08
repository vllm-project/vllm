# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The `vmm_fabric` weight mover: copy cuMem allocations by CUDA FABRIC handle.

Only the exporting process can export a FABRIC handle: an imported handle
cannot be re-exported, and a FABRIC handle stops importing once its exporter
exits. An importer's mapping holds its own reference, so a copy in progress
finishes even if the exporter dies.
"""

from collections.abc import Mapping, Sequence
from contextlib import suppress
from types import TracebackType
from typing import TYPE_CHECKING, Any

import torch

from vllm.preload.weight_seed.core import VMM_FABRIC_BACKEND, WeightMover
from vllm.preload.weight_seed.utils import (
    as_storage_records,
    cumem_segments,
    segment_of,
)
from vllm.utils.vmm_driver import (
    FABRIC_HANDLE_BYTES,
    CudaVmmDriver,
    get_vmm_driver,
)

if TYPE_CHECKING:
    from vllm.preload.ipc_backends.base import StorageRecord


def _cuda_driver() -> CudaVmmDriver:
    driver = get_vmm_driver()
    if not isinstance(driver, CudaVmmDriver):
        raise RuntimeError("CUDA FABRIC handles require the CUDA VMM driver")
    return driver


def export_fabric(segment_ptr: int) -> bytes:
    """Return the 64-byte FABRIC handle of the cuMem allocation at `segment_ptr`."""
    return _cuda_driver().export_fabric(segment_ptr)


class ImportedSegment:
    """A peer's FABRIC-exported cuMem allocation mapped for one local device."""

    def __init__(self, fabric: bytes, size: int, device_index: int) -> None:
        if len(fabric) != FABRIC_HANDLE_BYTES:
            raise ValueError(f"A FABRIC handle is {FABRIC_HANDLE_BYTES} bytes")
        self._driver = _cuda_driver()
        self.size = size
        self.device_index = device_index
        self.handle = 0
        self.ptr = 0
        self.mapped = False
        try:
            self.handle = self._driver.import_fabric(fabric)
            self.ptr = self._driver.reserve(size)
            self._driver.map(self.ptr, size, self.handle)
            self.mapped = True
            self._driver.set_access(self.ptr, size, device_index)
        except BaseException:
            self.close()
            raise

    @property
    def __cuda_array_interface__(self) -> dict[str, object]:
        return {
            "shape": (self.size,),
            "typestr": "|u1",
            "data": (self.ptr, False),
            "version": 3,
        }

    def tensor(self) -> torch.Tensor:
        return torch.as_tensor(self, device=torch.device("cuda", self.device_index))

    def close(self) -> None:
        with suppress(Exception):
            if self.mapped:
                torch.accelerator.synchronize(self.device_index)
                self._driver.unmap(self.ptr, self.size)
                self.mapped = False
            if self.ptr:
                self._driver.free_reserved(self.ptr, self.size)
                self.ptr = 0
            if self.handle:
                self._driver.release(self.handle)
                self.handle = 0

    def __enter__(self) -> "ImportedSegment":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class VmmFabricMover(WeightMover):
    """Copy cuMem-backed GPU storages over NVLink / MNNVL using FABRIC handles."""

    name = VMM_FABRIC_BACKEND

    def __init__(self, device_index: int | None = None) -> None:
        self._device_index = device_index

    def prepare_seed(
        self, storages: Sequence["StorageRecord | torch.UntypedStorage"]
    ) -> dict[str, Any]:
        if self._device_index is not None:
            torch.accelerator.set_device_index(self._device_index)
        records = as_storage_records(storages)
        segments = cumem_segments()
        located: list[tuple[int, int]] = []
        for record in records:
            storage = record.storage
            nbytes = storage.nbytes() - record.byte_offset if storage.nbytes() else 0
            if storage.device.type == "cuda" and nbytes > 0:
                ptr = storage.data_ptr() + record.byte_offset
                seg = segment_of(segments, ptr, nbytes)
                if seg < 0:
                    raise ValueError("Some GPU storages are outside the cuMem pool")
                located.append((seg, ptr - segments[seg][0]))
            else:
                located.append((-1, 0))
        used = sorted({seg for seg, _ in located if seg >= 0})
        position = {seg: idx for idx, seg in enumerate(used)}
        exported = [
            {"fabric": export_fabric(segments[seg][0]).hex(), "size": segments[seg][1]}
            for seg in used
        ]
        entries = [
            [position[seg], offset] if seg >= 0 else [-1, 0] for seg, offset in located
        ]
        return {
            "backend": self.name,
            "segments": exported,
            "storages": entries,
        }

    def copy_into(
        self,
        storages: Sequence[Mapping[str, Any]],
        seed: Mapping[str, Any],
        buffers: Sequence[torch.Tensor],
        *,
        indices: Sequence[int] | None = None,
        rdma_gbps: float = 0.0,
    ) -> None:
        del rdma_gbps
        segments = seed.get("segments")
        entries = seed.get("storages")
        if not isinstance(segments, list) or not isinstance(entries, list):
            raise RuntimeError("Source published a malformed FABRIC seed")
        if len(entries) != len(storages) or len(buffers) != len(storages):
            raise RuntimeError("Source omitted FABRIC entries for manifest storages")
        device_index = (
            torch.accelerator.current_device_index()
            if self._device_index is None
            else self._device_index
        )
        target_indices = range(len(storages)) if indices is None else indices
        imported: dict[int, ImportedSegment] = {}
        try:
            for i in target_indices:
                buf = buffers[i]
                if not buf.numel():
                    continue
                seg, offset = entries[i]
                if seg < 0:
                    if buf.device.type == "cuda":
                        raise RuntimeError(f"FABRIC seed omitted GPU storage {i}")
                    continue
                if not (0 <= seg < len(segments)):
                    raise RuntimeError(f"FABRIC segment index {seg} out of range")
                if seg not in imported:
                    spec = segments[seg]
                    imported[seg] = ImportedSegment(
                        bytes.fromhex(spec["fabric"]), int(spec["size"]), device_index
                    )
                src = imported[seg].tensor()
                if offset < 0 or offset + buf.numel() > src.numel():
                    raise RuntimeError("FABRIC entry overruns its segment")
                buf.copy_(src[offset : offset + buf.numel()], non_blocking=True)
            if imported:
                torch.accelerator.synchronize(device_index)
        finally:
            for segment in imported.values():
                segment.close()
