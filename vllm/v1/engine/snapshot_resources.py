# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from functools import partial
from typing import TYPE_CHECKING

from vllm.snapshot.resources import (
    SnapshotEngineOps,
    SnapshotResourcePlan,
    build_checkpoint_resources,
    build_session_resources,
)
from vllm.utils import random_uuid
from vllm.v1.engine import CheckpointState

if TYPE_CHECKING:
    from vllm.v1.engine.core import EngineCore


def unsupported_kv_connector_reason(engine: "EngineCore") -> str | None:
    """Return why the configured KV connector cannot be checkpointed, or None."""
    kv_connector = engine.scheduler.get_kv_connector()
    if kv_connector is not None and not kv_connector.supports_checkpoint(
        engine.vllm_config
    ):
        return (
            f"{type(kv_connector).__name__} does not support process "
            "checkpoints with this configuration"
        )
    return None


class EngineSnapshotResources:
    """Bind snapshot resource plans to one engine's state and operations.

    The shared layer owns operation ordering and failure state. This adapter
    owns the engine checks and the callbacks into the executor and workers.
    """

    def __init__(self, engine: "EngineCore") -> None:
        self.engine = engine
        self.ops: SnapshotEngineOps | None = None

    @property
    def is_idle(self) -> bool:
        return self.ops is None or self.ops.is_idle

    @property
    def phase(self) -> str:
        return "new" if self.ops is None else self.ops.phase

    def require_idle(self) -> None:
        if not self.is_idle:
            raise RuntimeError(
                f"Snapshot resources are unavailable in phase {self.phase}"
            )

    def prepare_checkpoint(self) -> None:
        self.require_idle()
        self._start(
            build_checkpoint_resources(
                release_kv_cache=self.engine._release_kv_cache_memory,
                wake_up_kv_cache=partial(self.engine._wake_up_memory, ["kv_cache"]),
                prepare_communicators=self._prepare_communicators,
                restore_communicators=self._restore_communicators,
                synchronize=partial(self.engine.collective_rpc, "synchronize_device"),
            )
        )

    def prepare_session(self) -> None:
        engine = self.engine
        if engine._checkpoint_state != CheckpointState.RUNNING:
            raise RuntimeError(
                f"Cannot prepare snapshot resources while checkpoint state is "
                f"{engine._checkpoint_state}"
            )
        if not engine.vllm_config.model_config.enable_sleep_mode:
            raise RuntimeError("Snapshot resources require --enable-sleep-mode")
        self.require_idle()
        if (refusal := unsupported_kv_connector_reason(engine)) is not None:
            raise RuntimeError(refusal)
        if any(engine.collective_rpc("has_incomplete_weight_update")):
            raise RuntimeError("Snapshot preparation requires completed weight updates")
        if (
            not engine.is_scheduler_paused()
            or engine.scheduler.has_requests()
            or engine.batch_queue
            or engine.model_executor.is_sleeping
        ):
            raise RuntimeError("Snapshot preparation requires a completed idle pause")
        self._start(
            build_session_resources(
                sleep=partial(engine.model_executor.sleep, 2),
                wake_up_memory=engine._wake_up_memory,
                reload_weights=partial(engine.collective_rpc, "reload_weights"),
                prepare_communicators=self._prepare_communicators,
                restore_communicators=self._restore_communicators,
                synchronize=partial(engine.collective_rpc, "synchronize_device"),
            )
        )

    def restore(self) -> None:
        if self.ops is None:
            raise RuntimeError("Snapshot resources have not been prepared")
        self.ops.restore()

    def _prepare_communicators(self) -> None:
        # The scheduler-side connector stops first and restarts last.
        if (kv_connector := self.engine.scheduler.get_kv_connector()) is not None:
            kv_connector.checkpoint_prepare()
        self.engine.collective_rpc("checkpoint_prepare")

    def _restore_communicators(self) -> None:
        args: tuple[str, ...] = ()
        if (
            kv_transfer_config := self.engine.vllm_config.kv_transfer_config
        ) is not None:
            if self.engine._startup_kv_engine_id is None:
                self.engine._startup_kv_engine_id = kv_transfer_config.engine_id
            # New KV engine to avoid caching on peers
            engine_id = f"{self.engine._startup_kv_engine_id}_{random_uuid()}"
            kv_transfer_config.engine_id = engine_id
            args = (engine_id,)
        self.engine.collective_rpc("checkpoint_restore", args=args)
        if (kv_connector := self.engine.scheduler.get_kv_connector()) is not None:
            kv_connector.checkpoint_restore()

    def _start(self, resources: SnapshotResourcePlan) -> None:
        self.ops = SnapshotEngineOps(resources)
        self.ops.prepare()
