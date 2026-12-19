# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The weights seedable: serves and fetches one rank's weight shard."""

import contextlib
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.preload.protocol import WeightCacheKey, WeightCacheState
from vllm.preload.transport import Seedable, SeedTransport
from vllm.preload.weight_seed.core import (
    FABRIC_IPC_BACKEND,
    MOONCAKE_BACKEND,
    PEER_IPC_BACKEND,
    SeedBackend,
    WeightMover,
    acknowledge_lease,
    get_mover,
    parse_seed_backend,
)
from vllm.preload.weight_seed.fabric_ipc import local_fabric_key, parse_fabric_key
from vllm.preload.weight_seed.utils import WeightsSeedPayload, validate_weights_payload

if TYPE_CHECKING:
    from vllm.preload.ipc_backends.base import IPCBackendBase, StorageRecord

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
        self._lease_cond = threading.Condition()
        self._release_pending = False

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

    def release(
        self,
        drain: Callable[[], None] | None = None,
        *,
        timeout_s: float = WEIGHT_COPY_LEASE_TIMEOUT_S,
        raise_on_timeout: bool = True,
    ) -> None:
        """Stop serving new copies, wait for active leases, and release movers."""
        with self._lease_cond:
            self._release_pending = True
            if self._active_copies:
                logger.info(
                    "Weight share %s rank %d waiting for %d "
                    "weight-cache copy acknowledgement(s)",
                    self.role,
                    self.global_rank,
                    self._active_copies,
                )
            deadline = time.monotonic() + timeout_s
            while self._active_copies:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if drain is None:
                    self._lease_cond.wait(timeout=remaining)
                else:
                    self._lease_cond.release()
                    try:
                        drain()
                    finally:
                        self._lease_cond.acquire()
            if self._active_copies:
                msg = (
                    f"Timed out waiting for {self._active_copies} "
                    "weight-cache copy acknowledgement(s); cached "
                    "weights and NIC registrations were retained"
                )
                if raise_on_timeout:
                    raise TimeoutError(msg)
                logger.warning(msg)
                return
            # A failed release stays pending: some regions may have been
            # unregistered, so publishing the old bookkeeping is unsafe.
            for mover in self._movers.values():
                try:
                    mover.release()
                except Exception as e:
                    if raise_on_timeout:
                        raise
                    logger.warning("Failed to release %s mover: %s", mover.name, e)
            self._movers.clear()

    def _acknowledge(self) -> dict[str, bool]:
        with self._lease_cond:
            if not self._active_copies:
                raise ValueError("Unexpected weight-cache acknowledgement")
            self._active_copies -= 1
            self._lease_cond.notify_all()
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
        fallback = request.get("fallback_backend")
        if fallback is not None and parse_seed_backend(fallback) == PEER_IPC_BACKEND:
            raise ValueError(
                f"Fallback seed backend {fallback!r} requires node-local weight sharing"
            )

    def _prepare_seed(
        self,
        requested: SeedBackend,
        fallback: SeedBackend | None,
        peer_key: tuple[str, int] | None,
        storages: list["StorageRecord"],
    ) -> dict[str, Any]:
        if requested == FABRIC_IPC_BACKEND:
            try:
                if peer_key is not None:
                    source_key = local_fabric_key(self.device_index)
                    if source_key is None or peer_key != source_key:
                        raise ValueError(
                            f"NVLink Fabric clique mismatch "
                            f"(source={source_key}, peer={peer_key})"
                        )
                return self._mover(FABRIC_IPC_BACKEND).prepare_seed(storages)
            except ValueError as e:
                if fallback is None:
                    raise
                logger.info("Falling back from %s to %s (%s)", requested, fallback, e)
                requested = fallback
        return self._mover(requested).prepare_seed(storages)

    def resolve(self, request: dict[str, Any]) -> WeightsSeedPayload | dict[str, bool]:
        """Describe this rank's shard so a peer can mirror it."""
        if request.get("acknowledge"):
            return self._acknowledge()
        requested = parse_seed_backend(request.get("seed_backend", PEER_IPC_BACKEND))
        raw_fallback = request.get("fallback_backend")
        fallback = None if raw_fallback is None else parse_seed_backend(raw_fallback)
        raw_peer_key = request.get("fabric_key")
        peer_key = None if raw_peer_key is None else parse_fabric_key(raw_peer_key)
        if raw_peer_key is not None and peer_key is None:
            raise ValueError(f"Malformed fabric_key {raw_peer_key!r}")
        with self._lease_cond:
            if self._release_pending:
                raise ValueError("Weights are being released")
            state = self.state
            if state is None:
                raise ValueError("Weights are not ready")
            seed = self._prepare_seed(requested, fallback, peer_key, state.storages)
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

    def request_params(self, ctx: Any = None) -> dict[str, Any]:
        """Ask the source for the shard, over the fitting mover."""
        if ctx is not None:
            return {"seed_backend": parse_seed_backend(ctx)}
        source = self.transport.source if self.transport is not None else None
        if isinstance(source, str):
            return {"seed_backend": PEER_IPC_BACKEND}
        fabric_key = local_fabric_key(self.device_index)
        if fabric_key is not None:
            return {
                "seed_backend": FABRIC_IPC_BACKEND,
                "fabric_key": [fabric_key[0], fabric_key[1]],
                "fallback_backend": MOONCAKE_BACKEND,
            }
        return {"seed_backend": MOONCAKE_BACKEND}

    def validate_payload(self, payload: Any) -> WeightsSeedPayload:
        """Structural checks plus the shard fingerprint against this rank."""
        try:
            return validate_weights_payload(payload, self.cache_key, self.model_name)
        except Exception:
            with contextlib.suppress(Exception):
                acknowledge_lease(self.transport)
            raise
