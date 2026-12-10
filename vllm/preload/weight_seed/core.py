# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight movers: copy storage bytes so views keep their sharing and footprint."""

import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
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

SeedBackend = Literal["peer_ipc", "mooncake"]

PEER_IPC_BACKEND: SeedBackend = "peer_ipc"
MOONCAKE_BACKEND: SeedBackend = "mooncake"

logger = init_logger(__name__)


def parse_seed_backend(value: Any) -> SeedBackend:
    """Narrow a wire or config value to a known seed backend, or raise."""
    if value in (PEER_IPC_BACKEND, MOONCAKE_BACKEND):
        return value
    raise ValueError(f"Unknown weight-cache seed backend {value!r}")


def acknowledge_lease(
    transport: Any, *, timeout_s: float | None = None, ignore_errors: bool = False
) -> None:
    """Tell the source that this operation no longer needs its weights."""
    if transport is None:
        return
    kwargs = {"timeout_s": timeout_s} if timeout_s is not None else {}
    try:
        response = transport.request({"kind": "weights", "acknowledge": True}, **kwargs)
        if response is None:
            raise RuntimeError("Could not acknowledge weight-cache copy")
        if response.get("status") != "ok":
            raise RuntimeError(
                f"Source daemon rejected weight-cache acknowledgement: "
                f"{response.get('message', response)}"
            )
    except Exception:
        if not ignore_errors:
            raise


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
    ) -> None:
        """Copy each source storage's logical bytes into its local byte buffer."""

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
