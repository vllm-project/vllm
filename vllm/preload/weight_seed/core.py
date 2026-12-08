# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight movers: copy storage bytes so views keep their sharing and footprint."""

import time
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import torch

from vllm.logger import init_logger
from vllm.preload.weight_seed.utils import (
    allocate_storages,
    manifest_nbytes,
    rebuild_tensors,
)

if TYPE_CHECKING:
    from vllm.preload.ipc_backends.base import IPCBackendBase, StorageRecord

SeedBackend = Literal["peer_ipc", "mooncake", "vmm_fabric"]

PEER_IPC_BACKEND: SeedBackend = "peer_ipc"
MOONCAKE_BACKEND: SeedBackend = "mooncake"
VMM_FABRIC_BACKEND: SeedBackend = "vmm_fabric"

logger = init_logger(__name__)


def parse_seed_backend(value: Any) -> SeedBackend:
    """Narrow a wire or config value to a known seed backend, or raise."""
    if value in (PEER_IPC_BACKEND, MOONCAKE_BACKEND, VMM_FABRIC_BACKEND):
        return value
    raise ValueError(f"Unknown weight-cache seed backend {value!r}")


def acknowledge_lease(
    transport: Any,
    *,
    lease_id: str | None = None,
    role: str | None = None,
    timeout_s: float | None = None,
    source: str | tuple[str, int] | None = None,
) -> dict[str, Any] | None:
    """Tell the source that this operation no longer needs its weights.

    Returns the acknowledgement payload (if a dict) or `None` when `transport`
    is `None`.
    """
    if transport is None:
        return None
    request: dict[str, Any] = {"kind": "weights", "acknowledge": True}
    if lease_id is not None:
        request["lease_id"] = lease_id
    if role is not None:
        request["role"] = role
    kwargs: dict[str, Any] = {}
    if timeout_s is not None:
        kwargs["timeout_s"] = timeout_s
    if source is not None:
        kwargs["source"] = source
    response = transport.request(request, **kwargs)
    if response is None:
        raise RuntimeError("Could not acknowledge weight-cache copy")
    if response.get("status") != "ok":
        raise RuntimeError(
            f"Source daemon rejected weight-cache acknowledgement: "
            f"{response.get('message', response)}"
        )
    payload = response.get("payload")
    return payload if isinstance(payload, dict) else None


class WeightMover(ABC):
    """One mover that copies weight storages from a source daemon or engine."""

    name: SeedBackend

    @abstractmethod
    def prepare_seed(
        self, storages: Sequence["StorageRecord | torch.UntypedStorage"]
    ) -> dict[str, Any]:
        """Publish how a mirror can read each storage, in manifest order."""

    @abstractmethod
    def copy_into(
        self,
        storages: Sequence[Mapping[str, Any]],
        seed: Mapping[str, Any],
        buffers: Sequence[torch.Tensor],
        *,
        indices: Sequence[int] | None = None,
        rdma_gbps: float = 0.0,
    ) -> None:
        """Copy each source storage's logical bytes into its local byte buffer."""

    def fill(
        self,
        manifest: Mapping[str, Any],
        seed: Mapping[str, Any],
        device: torch.device,
        *,
        slab: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Copy the source's storages and rebuild its tensors on them."""
        started = time.perf_counter()
        storages = manifest["storages"]
        buffers = allocate_storages(storages, device, slab=slab)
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
    protocol: str | None = None,
) -> WeightMover:
    """The mover for a backend; `device_index` pins the device for local/fabric."""
    if name == PEER_IPC_BACKEND:
        from vllm.preload.weight_seed.peer_ipc import PeerIpcMover

        return PeerIpcMover(device_index, ipc_backend)
    if name == MOONCAKE_BACKEND:
        from vllm.preload.weight_seed.mooncake import MooncakeMover

        return MooncakeMover(protocol=protocol)
    if name == VMM_FABRIC_BACKEND:
        from vllm.preload.weight_seed.vmm_fabric import VmmFabricMover

        return VmmFabricMover(device_index=device_index)
    raise ValueError(f"Unknown weight-cache seed backend {name!r}")
