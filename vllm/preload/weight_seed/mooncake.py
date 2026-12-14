# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Mooncake weight mover: pull storages through the TransferEngine."""

import threading
import time
from collections.abc import Callable, Mapping, Sequence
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

    @staticmethod
    def _prepare_transfers(
        storages: list[Mapping],
        seed: Mapping,
        buffers: list[torch.Tensor],
        indices: Sequence[int] | None,
    ) -> tuple[str, list[tuple[int, int, int]], list[torch.Tensor]]:
        session = seed.get("session")
        if not session:
            raise RuntimeError("Source daemon did not publish a Mooncake session")
        regions = seed.get("regions")
        if not isinstance(regions, list) or len(regions) != len(storages):
            raise RuntimeError("Source daemon published no region per storage")
        selected = range(len(storages)) if indices is None else indices
        transfers = [
            (buffers[i].data_ptr(), regions[i][0], buffers[i].nbytes)
            for i in selected
            if buffers[i].nbytes
        ]
        return session, transfers, [buffers[i] for i in selected]

    def copy_into(
        self,
        storages: list[Mapping],
        seed: Mapping,
        buffers: list[torch.Tensor],
        indices: Sequence[int] | None = None,
    ) -> None:
        session, transfers, subset = self._prepare_transfers(
            storages, seed, buffers, indices
        )
        if not transfers:
            return
        local_pointers, remote_pointers, lengths = (
            list(column) for column in zip(*transfers)
        )
        engine = self._get_engine()
        if engine.batch_register_memory(local_pointers, lengths) != 0:
            raise RuntimeError("Mooncake failed to register mirror storages")

        try:
            ret = engine.batch_transfer_sync_read(
                session, local_pointers, remote_pointers, lengths
            )
            if ret != 0:
                raise RuntimeError(f"Mooncake weight-cache read failed: {ret}")
            ret = engine.batch_unregister_memory(local_pointers)
            if ret != 0:
                raise RuntimeError(f"Mooncake mirror unregistration failed: {ret}")
        except Exception:
            # A failed call may leave tasks or registrations using the buffers.
            _retained_copies.append((engine, subset))
            raise

    def start_copy_into(
        self,
        storages: list[Mapping],
        seed: Mapping,
        buffers: list[torch.Tensor],
        indices: Sequence[int],
    ) -> Callable[[bool], float | None]:
        session, transfers, subset = self._prepare_transfers(
            storages, seed, buffers, indices
        )
        if not transfers:
            return lambda _raise_errors: 0.0
        local_pointers, remote_pointers, lengths = (
            list(column) for column in zip(*transfers)
        )
        engine = self._get_engine()
        if engine.batch_register_memory(local_pointers, lengths) != 0:
            raise RuntimeError("Mooncake failed to register mirror storages")

        error: BaseException | None = None
        elapsed = 0.0

        def _worker() -> None:
            nonlocal error, elapsed
            t0 = time.perf_counter()
            try:
                ret = engine.batch_transfer_sync_read(
                    session, local_pointers, remote_pointers, lengths
                )
                if ret != 0:
                    error = RuntimeError(f"Mooncake weight-cache read failed: {ret}")
            except BaseException as exc:
                error = exc
            finally:
                elapsed = time.perf_counter() - t0

        thread = threading.Thread(
            target=_worker, name="vllm-mooncake-async-read", daemon=True
        )
        thread.start()

        def _finish(raise_errors: bool) -> float | None:
            thread.join()
            err = error
            if err is None:
                try:
                    ret = engine.batch_unregister_memory(local_pointers)
                    if ret != 0:
                        err = RuntimeError(
                            f"Mooncake mirror unregistration failed: {ret}"
                        )
                except BaseException as exc:
                    err = exc
            if err is not None:
                _retained_copies.append((engine, subset))
                if raise_errors:
                    raise err
            return elapsed

        return _finish

    def release(self) -> None:
        if self._engine is not None and self._registered:
            ret = self._engine.batch_unregister_memory(list(self._registered))
            if ret != 0:
                raise RuntimeError(
                    "Mooncake failed to unregister weight-cache storages with "
                    f"status {ret}; registrations were retained"
                )
            self._registered.clear()
