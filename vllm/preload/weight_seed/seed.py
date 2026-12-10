# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The weights seedable: a daemon both serves and fetches its shard."""

import contextlib
import threading
from collections.abc import Mapping
from dataclasses import asdict, dataclass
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
    from vllm.preload.daemon import WeightCacheDaemon
    from vllm.preload.ipc_backends.base import IPCBackendBase

logger = init_logger(__name__)

WEIGHT_COPY_LEASE_TIMEOUT_S = 300.0


@dataclass
class WeightShard:
    cache_key: WeightCacheKey
    model: str
    state: WeightCacheState | None = None
    global_rank: int | None = None
    role: str = "target"
    device_index: int | None = None
    backend: "IPCBackendBase | None" = None
    d2d: SeedTransport | None = None


class WeightShardSeed(Seedable):
    """This daemon's weight shard: served to and fetched from peer daemons."""

    kind = "weights"

    def __init__(self, daemon: "WeightCacheDaemon | WeightShard"):
        # The daemon this rank serves and fetches for: the manifest, mover
        # seeds and fingerprint are all read from it.
        self._daemon = daemon
        self._movers: dict[SeedBackend, WeightMover] = {}
        self._active_copies = 0
        self._lease_lock = threading.Lock()
        self._release_pending = False

    def _model(self) -> str:
        d = self._daemon
        return d.model if isinstance(d, WeightShard) else d.model_config.model

    @property
    def active_copies(self) -> int:
        with self._lease_lock:
            return self._active_copies

    def _mover(self, backend: SeedBackend) -> WeightMover:
        mover = self._movers.get(backend)
        if mover is None:
            mover = get_mover(
                backend,
                device_index=self._daemon.device_index,
                ipc_backend=self._daemon.backend,
            )
            self._movers[backend] = mover
        return mover

    def prepare(self, backend: SeedBackend) -> dict[str, Any]:
        assert self._daemon.state is not None
        with self._lease_lock:
            return self._mover(backend).prepare_seed(self._daemon.state.storages)

    def close(self) -> None:
        with self._lease_lock:
            self._release_pending, movers = True, list(self._movers.values())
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
                    self._daemon.role,
                    self._daemon.global_rank,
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

    def resolve(self, request: dict[str, Any]) -> Any:
        """Describe this rank so a peer daemon can mirror it."""
        if request.get("acknowledge"):
            return self._acknowledge()
        daemon = self._daemon
        if ("role" in request and str(request["role"]) != daemon.role) or (
            "rank" in request and daemon.global_rank not in (None, int(request["rank"]))
        ):
            return None
        backend = parse_seed_backend(request.get("seed_backend", PEER_IPC_BACKEND))
        with self._lease_lock:
            if self._release_pending:
                raise ValueError("Weights are being released")
            mover = self._mover(backend)
            state = daemon.state
            assert state is not None
            seed = mover.prepare_seed(state.storages)
            self._active_copies += 1
            return {
                "cache_config": asdict(daemon.cache_key),
                # Matched instead of the checkpoint fingerprint by a mirror
                # without the safetensors to hash (see seed_mismatches).
                "model": self._model(),
                "manifest": state.manifest,
                "aliases": state.aliases,
                "attrs": state.attrs,
                "seed": seed,
            }

    def request_params(self, ctx: Any) -> dict[str, Any]:
        """Ask this daemon's source for the shard, over the fitting mover."""
        if isinstance(ctx, Mapping):
            return {"seed_backend": MOONCAKE_BACKEND, **ctx}
        source = self._daemon.d2d.source if self._daemon.d2d is not None else None
        backend = PEER_IPC_BACKEND if isinstance(source, str) else MOONCAKE_BACKEND
        return {"seed_backend": backend}

    def validate_payload(self, payload: Any) -> WeightsSeedPayload:
        """Structural checks plus the shard fingerprint against this daemon."""
        daemon = self._daemon
        try:
            return validate_weights_payload(payload, daemon.cache_key, self._model())
        except Exception:
            with contextlib.suppress(Exception):
                acknowledge_lease(daemon.d2d)
            raise
