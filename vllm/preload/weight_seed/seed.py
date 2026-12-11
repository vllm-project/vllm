# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The weights seedable: serves and fetches one rank's weight shard."""

import contextlib
import threading
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.preload.protocol import WeightCacheKey, WeightCacheState
from vllm.preload.transport import Seedable, SeedTransport
from vllm.preload.weight_seed.core import (
    MOONCAKE_BACKEND,
    PEER_IPC_BACKEND,
    SeedBackend,
    WeightMover,
    acknowledge_lease,
    get_mover,
    parse_seed_backend,
)
from vllm.preload.weight_seed.utils import WeightsSeedPayload, validate_weights_payload

if TYPE_CHECKING:
    from vllm.preload.ipc_backends.base import IPCBackendBase

logger = init_logger(__name__)

WEIGHT_COPY_LEASE_TIMEOUT_S = 300.0


class WeightShardSeed(Seedable):
    """One rank's weight shard: served to and fetched from peers."""

    kind = "weights"

    def __init__(
        self,
        *,
        cache_key: WeightCacheKey,
        model_name: str,
        global_rank: int = 0,
        role: str = "target",
        device_index: int | None = None,
        ipc_backend: "IPCBackendBase | None" = None,
    ) -> None:
        self.cache_key = cache_key
        self.model_name = model_name
        self.global_rank = global_rank
        self.role = role
        self.device_index = device_index
        self.ipc_backend = ipc_backend
        self.state: WeightCacheState | None = None
        self.transport: SeedTransport | None = None
        self._movers: dict[SeedBackend, WeightMover] = {}
        self._active_copies = 0
        self._lease_lock = threading.Lock()
        self._release_pending = False

    @property
    def active_copies(self) -> int:
        with self._lease_lock:
            return self._active_copies

    def _mover(self, backend: SeedBackend) -> WeightMover:
        mover = self._movers.get(backend)
        if mover is None:
            mover = get_mover(
                backend,
                device_index=self.device_index,
                ipc_backend=self.ipc_backend,
            )
            self._movers[backend] = mover
        return mover

    def release(self) -> None:
        """Stop serving new copies and release all mover registrations."""
        with self._lease_lock:
            self._release_pending = True
            movers = list(self._movers.values())
            self._movers.clear()
        for mover in movers:
            try:
                mover.release()
            except Exception as e:
                logger.warning("Failed to release %s mover: %s", mover.name, e)

    def start_release(self) -> None:
        with self._lease_lock:
            self._release_pending = True
            if self._active_copies:
                logger.info(
                    "Weight cache %s daemon rank %d waiting for %d "
                    "weight-cache copy acknowledgement(s)",
                    self.role,
                    self.global_rank,
                    self._active_copies,
                )

    def finish_release(self) -> None:
        with self._lease_lock:
            if self._active_copies:
                raise TimeoutError(
                    f"Timed out waiting for {self._active_copies} "
                    "weight-cache copy acknowledgement(s); cached "
                    "weights and NIC registrations were retained"
                )
            # A failed release stays pending: some regions may have been
            # unregistered, so publishing the old bookkeeping is unsafe.
            for mover in self._movers.values():
                mover.release()

    def _acknowledge(self) -> dict[str, bool]:
        with self._lease_lock:
            if not self._active_copies:
                raise ValueError("Unexpected weight-cache acknowledgement")
            self._active_copies -= 1
        return {"acknowledged": True}

    def validate_remote(self, request: dict[str, Any]) -> None:
        """Refuse node-local movers on the remote control plane."""
        if request.get("acknowledge"):
            return
        backend = parse_seed_backend(request.get("seed_backend", PEER_IPC_BACKEND))
        if backend == PEER_IPC_BACKEND:
            raise ValueError(
                f"Seed backend {backend!r} requires node-local weight sharing; "
                "mirror it over this daemon's Unix socket"
            )

    def resolve(self, request: dict[str, Any]) -> WeightsSeedPayload | dict[str, bool]:
        """Describe this rank's shard so a peer can mirror it."""
        if request.get("acknowledge"):
            return self._acknowledge()
        backend = parse_seed_backend(request.get("seed_backend", PEER_IPC_BACKEND))
        with self._lease_lock:
            if self._release_pending:
                raise ValueError("Weights are being released")
            mover = self._mover(backend)
            state = self.state
            assert state is not None
            seed = mover.prepare_seed(state.storages)
            self._active_copies += 1
            return {
                "cache_config": asdict(self.cache_key),
                # Matched instead of the checkpoint fingerprint by a mirror
                # without the safetensors to hash (see seed_mismatches).
                "model": self.model_name,
                "manifest": state.manifest,
                "aliases": state.aliases,
                "attrs": state.attrs,
                "seed": seed,
            }

    def request_params(self, ctx: Any) -> dict[str, Any]:
        """Ask the source for the shard, over the fitting mover."""
        source = self.transport.source if self.transport is not None else None
        backend = PEER_IPC_BACKEND if isinstance(source, str) else MOONCAKE_BACKEND
        return {"seed_backend": backend}

    def validate_payload(self, payload: Any) -> WeightsSeedPayload:
        """Structural checks plus the shard fingerprint against this rank."""
        try:
            return validate_weights_payload(payload, self.cache_key, self.model_name)
        except Exception:
            if self.transport is not None:
                with contextlib.suppress(Exception):
                    acknowledge_lease(self.transport)
            raise
