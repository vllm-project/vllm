# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

from vllm.utils import random_uuid

if TYPE_CHECKING:
    from vllm.v1.engine.core import EngineCore


class EngineSnapshotResources:
    """Release and restore engine memory and communicators across a checkpoint.

    Memory is released before communicators and restored after them.
    """

    def __init__(self, engine: "EngineCore") -> None:
        self.engine = engine

    def prepare(self, release_weights: bool = False) -> None:
        self._prepare_memory(release_weights)
        self._prepare_communicators()
        self.engine.collective_rpc("synchronize_device")

    def restore(
        self,
        release_weights: bool = False,
        startup_kv_engine_id: str | None = None,
    ) -> None:
        self._restore_communicators(startup_kv_engine_id)
        if release_weights:
            self.engine.model_executor.wake_up(["weights"])
            self.engine.collective_rpc("reload_weights")
        self.engine.wake_up(["kv_cache"])

    def _prepare_memory(self, release_weights: bool) -> None:
        if not release_weights:
            self.engine.release_kv_cache_memory()
            return
        engine = self.engine
        if not (
            engine.is_scheduler_paused()
            and not engine.scheduler.has_requests()
            and not engine.batch_queue
        ):
            raise RuntimeError(
                "Preparing checkpoint memory requires a completed pause first"
            )
        if engine.model_executor.is_sleeping:
            raise RuntimeError(
                "Preparing checkpoint memory requires all executor memory "
                "to be resident"
            )
        engine._reset_caches()
        engine.model_executor.sleep(2)

    def _prepare_communicators(self) -> None:
        # The scheduler-side connector stops first and restarts last.
        if (kv_connector := self.engine.scheduler.get_kv_connector()) is not None:
            kv_connector.checkpoint_prepare()
        self.engine.collective_rpc("checkpoint_prepare")

    def _restore_communicators(self, startup_kv_engine_id: str | None) -> None:
        args: tuple[str, ...] = ()
        if (
            kv_transfer_config := self.engine.vllm_config.kv_transfer_config
        ) is not None:
            # New KV engine to avoid caching on peers
            engine_id = f"{startup_kv_engine_id}_{random_uuid()}"
            kv_transfer_config.engine_id = engine_id
            args = (engine_id,)
        self.engine.collective_rpc("checkpoint_restore", args=args)
        if (kv_connector := self.engine.scheduler.get_kv_connector()) is not None:
            kv_connector.checkpoint_restore()
