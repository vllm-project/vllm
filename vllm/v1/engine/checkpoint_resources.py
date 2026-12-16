# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

from vllm.utils import random_uuid

if TYPE_CHECKING:
    from vllm.v1.engine.core import EngineCore


def release_weights_refusal(engine: "EngineCore") -> str | None:
    """Why `prepare` cannot release the weights, or None."""
    executor = engine.model_executor
    if not executor.supports_checkpoint_release_weights:
        return (
            f"{type(executor).__name__} does not support releasing weights "
            "for a process checkpoint"
        )
    config = engine.vllm_config
    # Sleep would suspend the communicators that preparing releases.
    if (
        config.model_config.enable_nccl_comm_suspend
        and config.parallel_config.world_size_across_dp > 1
    ):
        return (
            "Releasing weights for a process checkpoint does not support "
            "--enable-nccl-comm-suspend"
        )
    return None


def prepare(engine: "EngineCore", release_weights: bool) -> None:
    """Release engine memory and communicators for a process checkpoint."""
    if release_weights:
        engine._reset_caches()
        # Level 1 would keep the weights in pinned host memory, in the
        # checkpoint and after the restore. Level 2 still does so for the
        # runtime pool and for weight allocations shared with other tensors.
        engine.model_executor.sleep(2)
    else:
        engine.release_kv_cache_memory()
    # The scheduler-side connector stops first and restarts last.
    if (kv_connector := engine.scheduler.get_kv_connector()) is not None:
        kv_connector.checkpoint_prepare()
    engine.collective_rpc("checkpoint_prepare")
    engine.collective_rpc("synchronize_device")


def restore(
    engine: "EngineCore",
    release_weights: bool,
    kv_engine_id: str | None,
) -> None:
    """Restore communicators and memory released by `prepare`."""
    args: tuple[str, ...] = ()
    if (kv_transfer_config := engine.vllm_config.kv_transfer_config) is not None:
        # New KV engine to avoid caching on peers
        engine_id = f"{kv_engine_id}_{random_uuid()}"
        kv_transfer_config.engine_id = engine_id
        args = (engine_id,)
    engine.collective_rpc("checkpoint_restore", args=args)
    if (kv_connector := engine.scheduler.get_kv_connector()) is not None:
        kv_connector.checkpoint_restore()
    if release_weights:
        engine.model_executor.wake_up(["weights"])
        engine.collective_rpc("reload_weights")
    engine.wake_up(["kv_cache"])
