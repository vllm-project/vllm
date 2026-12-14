# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight movers: copy storage bytes so views keep their sharing and footprint."""

import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import torch

from vllm.logger import init_logger
from vllm.preload.weight_seed.utils import (
    allocate_storage,
    manifest_nbytes,
    rebuild_tensors,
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
    sync_sub = ("scale", "kv_b_proj", "indexer.", "pos_embed", "position_embedding")
    sync = {
        i
        for i, s in enumerate(storages)
        if s["device"] != device.type or s["nbytes"] <= SYNC_STORAGE_MAX_BYTES
    }
    for name, view in manifest["tensors"].items():
        if (
            not view["is_param"]
            or any(k in name for k in sync_sub)
            or any(p in ("gate", "router") for p in name.split("."))
        ):
            sync.add(view["storage"])
    return (
        [i for i in range(len(storages)) if i in sync],
        [i for i in range(len(storages)) if i not in sync],
    )


class WeightMover(ABC):
    """One mover that copies weight storages from a source daemon."""

    name: SeedBackend

    @abstractmethod
    def prepare_seed(self, storages: list["StorageRecord"]) -> dict[str, Any]:
        """Publish how a mirror can read each storage, in manifest order."""

    @abstractmethod
    def copy_into(
        self,
        storages: list[Mapping[str, Any]],
        seed: Mapping[str, Any],
        buffers: list[torch.Tensor],
        indices: Sequence[int] | None = None,
    ) -> None:
        """Copy source storage bytes into `buffers` (all, or only `indices`)."""

    def _log_mirrored(
        self, total_gib: float, num_storages: int, elapsed: float
    ) -> None:
        logger.info(
            "Mirrored %.2f GiB in %d storage(s) over %s in %.2fs (%.1f GiB/s)",
            total_gib,
            num_storages,
            self.name,
            elapsed,
            total_gib / max(elapsed, 1e-9),
        )

    def start_copy_into(
        self,
        storages: list[Mapping[str, Any]],
        seed: Mapping[str, Any],
        buffers: list[torch.Tensor],
        indices: Sequence[int],
    ) -> Callable[[], float]:
        """Start copying `indices` asynchronously and return `wait() -> elapsed_s`."""
        error: BaseException | None = None
        elapsed = 0.0

        def _worker() -> None:
            nonlocal error, elapsed
            t0 = time.perf_counter()
            try:
                self.copy_into(storages, seed, buffers, indices=indices)
            except BaseException as exc:
                error = exc
            finally:
                elapsed = time.perf_counter() - t0

        thread = threading.Thread(
            target=_worker, name=f"vllm-{self.name}-async-load", daemon=True
        )
        thread.start()

        def _wait() -> float:
            thread.join()
            if error is not None:
                raise error
            return elapsed

        return _wait

    def start_fill(
        self,
        manifest: Mapping[str, Any],
        seed: Mapping[str, Any],
        device: torch.device,
    ) -> tuple[dict[str, torch.Tensor], Callable[[], None] | None]:
        """Copy storages, overlapping large GPU weight transfers."""
        started = time.perf_counter()
        storages = manifest["storages"]
        buffers = [allocate_storage(storage, device) for storage in storages]
        sync_idx, async_idx = partition_storages(manifest, device)
        if sync_idx:
            self.copy_into(storages, seed, buffers, indices=sync_idx)
        tensors = rebuild_tensors(manifest, buffers)
        sync_elapsed = time.perf_counter() - started
        total_gib = manifest_nbytes(manifest) / 1024**3
        if not async_idx:
            self._log_mirrored(total_gib, len(buffers), sync_elapsed)
            return tensors, None
        for i in async_idx:
            buffers[i].zero_()
        torch.accelerator.synchronize()
        wait_copy = self.start_copy_into(storages, seed, buffers, async_idx)

        def _wait() -> None:
            async_elapsed = wait_copy()
            torch.accelerator.synchronize()
            self._log_mirrored(total_gib, len(buffers), sync_elapsed + async_elapsed)

        return tensors, _wait

    def fill(
        self,
        manifest: Mapping[str, Any],
        seed: Mapping[str, Any],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Copy the source's storages and rebuild its tensors on them."""
        tensors, wait = self.start_fill(manifest, seed, device)
        if wait is not None:
            wait()
        return tensors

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
