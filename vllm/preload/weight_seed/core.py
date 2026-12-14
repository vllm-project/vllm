# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight movers: copy storage bytes so views keep their sharing and footprint."""

import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, Protocol

import torch

from vllm.logger import init_logger
from vllm.preload.weight_seed.utils import (
    allocate_storage,
    manifest_nbytes,
    rebuild_tensors,
)

if TYPE_CHECKING:
    from vllm.preload.ipc_backends.base import IPCBackendBase, StorageRecord


class AsyncWeightLoadHandle(Protocol):
    def wait(self) -> None: ...
    def abort(self) -> None: ...


class _AsyncLoadHandle:
    """Backend-agnostic handle coordinating transfer completion and lease ack."""

    def __init__(
        self,
        finish: Callable[[bool], float | None],
        on_done: Callable[[], None] | None,
        on_success: Callable[[float], None] | None = None,
    ) -> None:
        self._finish_fn: Callable[[bool], float | None] | None = finish
        self._on_done = on_done
        self._on_success = on_success

    def _finish(self, *, raise_errors: bool) -> None:
        finish_fn = self._finish_fn
        if finish_fn is None:
            return
        self._finish_fn = None
        on_done, self._on_done = self._on_done, None
        on_success, self._on_success = self._on_success, None
        exc: BaseException | None = None
        async_elapsed: float | None = None
        try:
            async_elapsed = finish_fn(raise_errors)
        except BaseException as e:
            exc = e
            if raise_errors:
                raise
        finally:
            if on_done is not None:
                try:
                    on_done()
                except Exception:
                    if raise_errors and exc is None:
                        raise
                    logger.warning(
                        "Failed to acknowledge weight-cache lease", exc_info=True
                    )
        if raise_errors:
            torch.accelerator.synchronize()
            if on_success is not None:
                on_success(async_elapsed or 0.0)

    def wait(self) -> None:
        self._finish(raise_errors=True)

    def abort(self) -> None:
        self._finish(raise_errors=False)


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
    ) -> Callable[[bool], float | None]:
        """Start copying `indices` asynchronously and return `finish(raise_errors)`."""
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

        def _finish(raise_errors: bool) -> float | None:
            thread.join()
            if raise_errors and error is not None:
                raise error
            return elapsed

        return _finish

    def start_fill(
        self,
        manifest: Mapping[str, Any],
        seed: Mapping[str, Any],
        device: torch.device,
        *,
        on_done: Callable[[], None] | None = None,
    ) -> tuple[dict[str, torch.Tensor], AsyncWeightLoadHandle | None]:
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
            if on_done is not None:
                on_done()
            return tensors, None
        for i in async_idx:
            buffers[i].zero_()
        torch.accelerator.synchronize()
        finish = self.start_copy_into(storages, seed, buffers, async_idx)
        return tensors, _AsyncLoadHandle(
            finish,
            on_done,
            lambda async_s: self._log_mirrored(
                total_gib, len(buffers), sync_elapsed + async_s
            ),
        )

    def fill(
        self,
        manifest: Mapping[str, Any],
        seed: Mapping[str, Any],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Copy the source's storages and rebuild its tensors on them."""
        tensors, handle = self.start_fill(manifest, seed, device)
        if handle is not None:
            handle.wait()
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
