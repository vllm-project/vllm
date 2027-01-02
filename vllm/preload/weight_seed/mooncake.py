# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Mooncake weight mover: pull storages through the TransferEngine."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from vllm.preload.weight_seed.core import MOONCAKE_BACKEND, WeightMover
from vllm.utils.import_utils import PlaceholderModule
from vllm.utils.network_utils import get_ip

if TYPE_CHECKING:
    from vllm.preload.ipc_backends.base import StorageRecord

try:
    from mooncake.engine import TransferEngine
except ImportError:
    TransferEngine = PlaceholderModule("mooncake.engine").placeholder_attr(
        "TransferEngine"
    )


# An unknown transfer state or failed unregistration must not turn into a
# use-after-free when the failed load drops its mover and destination tensors.
_retained_copies: list[tuple[object, list[torch.Tensor]]] = []


class MooncakeMover(WeightMover):
    """Pull storages through the Mooncake TransferEngine."""

    name = MOONCAKE_BACKEND
    supports_async = True

    def __init__(self, protocol: str = "rdma"):
        self.protocol = protocol
        self._engine = None
        self._source_session: str | None = None
        # Mooncake refuses to register memory twice, so each allocation is
        # registered once and serves every later mirror.
        self._registered: dict[int, int] = {}

    def _initialize_engine(self):
        engine = TransferEngine()
        if engine.initialize(get_ip(), "P2PHANDSHAKE", self.protocol, "") != 0:
            raise RuntimeError("Mooncake TransferEngine initialization failed")
        return engine, f"{get_ip()}:{engine.get_rpc_port()}"

    def _get_engine(self):
        if self._engine is None:
            self._engine, self._source_session = self._initialize_engine()
        return self._engine

    def prepare_seed(self, storages: list["StorageRecord"]) -> dict:
        engine = self._get_engine()
        regions = [
            [
                record.storage.data_ptr() + record.byte_offset,
                record.storage.nbytes() - record.byte_offset,
            ]
            for record in storages
        ]
        allocations = {
            record.storage.data_ptr(): record.storage.nbytes() for record in storages
        }
        new = [
            (pointer, nbytes)
            for pointer, nbytes in allocations.items()
            if nbytes and pointer not in self._registered
        ]
        if new:
            pointers, lengths = (list(column) for column in zip(*new))
            if engine.batch_register_memory(pointers, lengths) != 0:
                raise RuntimeError("Mooncake failed to register weight-cache storages")
            self._registered.update(new)
        return {
            "backend": self.name,
            "session": self._source_session,
            "regions": regions,
        }

    def slice_seed(self, seed: Mapping, indices: Sequence[int]) -> dict:
        return {**seed, "regions": [seed["regions"][i] for i in indices]}

    def copy_into(
        self,
        storages: list[Mapping],
        seed: Mapping,
        buffers: list[torch.Tensor],
    ) -> None:
        session = seed.get("session")
        if not session:
            raise RuntimeError("Source daemon did not publish a Mooncake session")
        regions = seed.get("regions")
        if not isinstance(regions, list) or len(regions) != len(storages):
            raise RuntimeError("Source daemon published no region per storage")
        transfers: list[tuple[int, int, int]] = []
        for buffer, (remote_pointer, remote_nbytes) in zip(
            buffers, regions, strict=True
        ):
            if buffer.nbytes > remote_nbytes:
                raise RuntimeError("Source Mooncake region is smaller than target")
            if buffer.nbytes:
                transfers.append((buffer.data_ptr(), remote_pointer, buffer.nbytes))
        if not transfers:
            return
        local_pointers, remote_pointers, lengths = (
            list(column) for column in zip(*transfers)
        )
        engine, _ = self._initialize_engine()
        unregistered = False
        try:
            if engine.batch_register_memory(local_pointers, lengths) != 0:
                raise RuntimeError("Mooncake failed to register mirror storages")
            ret = engine.batch_transfer_sync_read(
                session, local_pointers, remote_pointers, lengths
            )
            if ret != 0:
                # Best-effort unregister on synchronous read failure so live
                # in-place storages do not keep dangling NIC MRs across
                # fallback disk reload or a later sleep(level=2) unmap.
                try:
                    unregistered = engine.batch_unregister_memory(local_pointers) == 0
                except Exception:
                    unregistered = False
                raise RuntimeError(f"Mooncake weight-cache read failed: {ret}")
            ret = engine.batch_unregister_memory(local_pointers)
            if ret != 0:
                raise RuntimeError(f"Mooncake mirror unregistration failed: {ret}")
            unregistered = True
        except BaseException:
            if not unregistered:
                # A failed call may leave tasks or registrations using the buffers.
                _retained_copies.append((engine, buffers))
            raise

    def release(self) -> None:
        if self._engine is not None and self._registered:
            ret = self._engine.batch_unregister_memory(list(self._registered))
            if ret != 0:
                raise RuntimeError(
                    "Mooncake failed to unregister weight-cache storages with "
                    f"status {ret}; registrations were retained"
                )
            self._registered.clear()
