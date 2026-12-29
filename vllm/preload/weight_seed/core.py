# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight movers: copy storage bytes so views keep their sharing and footprint."""

import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Any, Literal

import torch

from vllm.logger import init_logger
from vllm.preload.weight_seed.utils import (
    allocate_storage,
    manifest_nbytes,
    rebuild_tensors,
    resolve_inplace_buffers,
)

if TYPE_CHECKING:
    from vllm.preload.ipc_backends.base import IPCBackendBase, StorageRecord


SYNC_STORAGE_MAX_BYTES = 64 << 10

SeedBackend = Literal["peer_ipc", "mooncake"]

PEER_IPC_BACKEND: SeedBackend = "peer_ipc"
MOONCAKE_BACKEND: SeedBackend = "mooncake"

logger = init_logger(__name__)


def parse_seed_backend(value: Any) -> SeedBackend:
    """Narrow a wire or config value to a known seed backend, or raise."""
    if value in (PEER_IPC_BACKEND, MOONCAKE_BACKEND):
        return value
    raise ValueError(f"Unknown weight-cache seed backend {value!r}")


def acknowledge_lease(transport: Any) -> None:
    """Tell the source that this operation no longer needs its weights."""
    if transport is None:
        return
    response = transport.request({"kind": "weights", "acknowledge": True})
    if response is None:
        raise RuntimeError("Could not acknowledge weight-cache copy")
    if response.get("status") != "ok":
        raise RuntimeError(
            f"Source daemon rejected weight-cache acknowledgement: "
            f"{response.get('message', response)}"
        )


def partition_storages(
    manifest: Mapping[str, Any], device: torch.device
) -> tuple[list[int], list[int]]:
    """Split manifest storage indices into `(sync_indices, async_indices)`."""
    storages = manifest["storages"]
    sync = {
        i
        for i, s in enumerate(storages)
        if s["device"] != device.type or s["nbytes"] <= SYNC_STORAGE_MAX_BYTES
    }
    sync.update(
        view["storage"]
        for view in manifest["tensors"].values()
        if not view.get("deferrable", False)
    )
    return (
        [i for i in range(len(storages)) if i in sync],
        [i for i in range(len(storages)) if i not in sync],
    )


class WeightMover(ABC):
    """One mover that copies weight storages from a source daemon."""

    name: SeedBackend
    supports_async: bool = False

    @abstractmethod
    def prepare_seed(self, storages: list["StorageRecord"]) -> dict[str, Any]:
        """Publish how a mirror can read each storage, in manifest order."""

    @abstractmethod
    def copy_into(
        self,
        storages: list[Mapping[str, Any]],
        seed: Mapping[str, Any],
        buffers: list[torch.Tensor],
    ) -> None:
        """Copy each source storage's logical bytes into its local byte buffer."""

    def slice_seed(
        self, seed: Mapping[str, Any], indices: Sequence[int]
    ) -> dict[str, Any]:
        """Return a seed restricted to the selected storage `indices`."""
        raise NotImplementedError

    def fill_async(
        self,
        manifest: Mapping[str, Any],
        seed: Mapping[str, Any],
        device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], Callable[[], None]]:
        """Copy storages, overlapping large GPU weight transfers when supported."""
        sync_idx, async_idx = (
            partition_storages(manifest, device) if self.supports_async else ([], [])
        )
        if not async_idx:
            return self.fill(manifest, seed, device), lambda: None

        started = time.perf_counter()
        storages = manifest["storages"]
        buffers = [allocate_storage(storage, device) for storage in storages]
        if sync_idx:
            self.copy_into(
                [storages[i] for i in sync_idx],
                self.slice_seed(seed, sync_idx),
                [buffers[i] for i in sync_idx],
            )
        tensors = rebuild_tensors(manifest, buffers)
        for i in async_idx:
            buffers[i].zero_()
        torch.accelerator.synchronize()
        async_seed = self.slice_seed(seed, async_idx)
        async_storages = [storages[i] for i in async_idx]
        async_buffers = [buffers[i] for i in async_idx]

        def _copy_async() -> float:
            self.copy_into(async_storages, async_seed, async_buffers)
            return time.perf_counter() - started

        executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix=f"vllm-{self.name}-async-load",
        )
        future = executor.submit(_copy_async)

        def _wait() -> None:
            try:
                elapsed = future.result()
            finally:
                executor.shutdown(wait=True)
            torch.accelerator.synchronize()
            total_gib = manifest_nbytes(manifest) / 1024**3
            logger.info(
                "Mirrored %.2f GiB in %d storage(s) over %s in %.2fs (%.1f GiB/s)",
                total_gib,
                len(buffers),
                self.name,
                elapsed,
                total_gib / max(elapsed, 1e-9),
            )

        return tensors, _wait

    def fill(
        self,
        manifest: Mapping[str, Any],
        seed: Mapping[str, Any],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Copy the source's storages and rebuild its tensors on them."""
        started = time.perf_counter()
        storages = manifest["storages"]
        buffers = [allocate_storage(storage, device) for storage in storages]
        self.copy_into(storages, seed, buffers)
        tensors = rebuild_tensors(manifest, buffers)
        total_gib = manifest_nbytes(manifest) / 1024**3
        elapsed = time.perf_counter() - started
        logger.info(
            "Mirrored %.2f GiB in %d storage(s) over %s in %.2fs (%.1f GiB/s)",
            total_gib,
            len(buffers),
            self.name,
            elapsed,
            total_gib / max(elapsed, 1e-9),
        )
        return tensors

    def fill_into(
        self,
        model: torch.nn.Module,
        manifest: Mapping[str, Any],
        seed: Mapping[str, Any],
        device: torch.device,
        *,
        aliases: Mapping[str, str] | None = None,
    ) -> int:
        """Copy the source's storages in place into `model`'s existing buffers."""
        started = time.perf_counter()
        buffers, non_empty = resolve_inplace_buffers(model, manifest, device, aliases)
        if non_empty:
            for sync_dev in {
                b.device for b in buffers if b.nbytes and b.device.type != "cpu"
            }:
                torch.accelerator.synchronize(sync_dev)
            self.copy_into(manifest["storages"], seed, buffers)
        total_gib = manifest_nbytes(manifest) / 1024**3
        elapsed = time.perf_counter() - started
        logger.info(
            "Reloaded %.2f GiB in place (%d storage(s)) over %s in %.2fs (%.1f GiB/s)",
            total_gib,
            non_empty,
            self.name,
            elapsed,
            total_gib / max(elapsed, 1e-9),
        )
        return non_empty

    def release(self) -> None:
        """Drop source-side state for the weights the daemon is releasing."""
        return None


def get_mover(
    name: SeedBackend,
    *,
    device_index: int | None = None,
    ipc_backend: "IPCBackendBase | None" = None,
) -> WeightMover:
    """The mover for a backend; `device_index` pins the peer_ipc device."""
    if name == PEER_IPC_BACKEND:
        from vllm.preload.weight_seed.peer_ipc import PeerIpcMover

        return PeerIpcMover(device_index, ipc_backend)
    if name == MOONCAKE_BACKEND:
        from vllm.preload.weight_seed.mooncake import MooncakeMover

        return MooncakeMover()
    raise ValueError(f"Unknown weight-cache seed backend {name!r}")
