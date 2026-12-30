# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING, TypeGuard

from torch.distributed import FileStore, PrefixStore
from torch.distributed.constants import default_pg_timeout

from vllm.distributed.utils import (
    init_gloo_process_group,
    stateless_destroy_torch_distributed_process_group,
)
from vllm.utils import random_uuid

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

    from vllm.config import ParallelConfig
    from vllm.v1.engine.core import DPEngineCoreProc, EngineCore


def _local_dp(engine: "EngineCore") -> TypeGuard["DPEngineCoreProc"]:
    from vllm.v1.engine.core import DPEngineCoreProc

    if not isinstance(engine, DPEngineCoreProc):
        return False
    config = engine.vllm_config.parallel_config
    return (
        config.data_parallel_size_local == engine.dp_size
        and not config.local_engines_only
        and not config.enable_elastic_ep
        and not config.enable_fault_tolerance
        and (engine.addresses.coordinator_output or "").startswith("ipc://")
    )


def restore_local_dp_group(
    config: "ParallelConfig", coordinator_address: str
) -> tuple["ProcessGroup", FileStore]:
    # The startup store has exited. Local ranks share the coordinator's
    # IPC directory even if the original TCP port is now in use.
    path = coordinator_address.removeprefix("ipc://") + ".gloo"
    store = FileStore(path, config.data_parallel_size)
    group = init_gloo_process_group(
        PrefixStore("dp", store),
        config.data_parallel_rank,
        config.data_parallel_size,
        config.cpu_distributed_timeout or default_pg_timeout,
    )
    return group, store


def prepare(engine: "EngineCore", release_weights: bool) -> None:
    """Release engine memory and communicators for a process checkpoint."""
    if release_weights:
        engine._reset_caches()
        engine.model_executor.sleep(2)
    else:
        engine.release_kv_cache_memory()
    # The scheduler-side connector stops first and restarts last.
    if (kv_connector := engine.scheduler.get_kv_connector()) is not None:
        kv_connector.checkpoint_prepare()
    engine.collective_rpc("checkpoint_prepare")
    engine.collective_rpc("synchronize_device")

    if _local_dp(engine):
        # Pause consensus has stopped DP collectives. Both objects own sockets.
        stateless_destroy_torch_distributed_process_group(engine.dp_group)
        del engine.dp_group, engine.dp_store


def restore(
    engine: "EngineCore",
    release_weights: bool,
    kv_engine_id: str | None,
) -> None:
    """Restore communicators and memory released by `prepare`."""
    if _local_dp(engine):
        address = engine.addresses.coordinator_output
        assert address is not None
        engine.dp_group, engine.dp_store = restore_local_dp_group(
            engine.vllm_config.parallel_config, address
        )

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
