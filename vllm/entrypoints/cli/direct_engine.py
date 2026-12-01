# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import argparse
import os
import struct

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.numa_utils import resolve_subprocess_binding
from vllm.utils.system_utils import get_mp_context
from vllm.v1.engine.utils import (
    configure_uniproc_startup_threads,
    get_engine_process_shutdown_timeout,
)
from vllm.v1.executor import Executor

logger = init_logger(__name__)
_POLICY_FD_ENV = "_VLLM_INTERNAL_DIRECT_ENGINE_FD"


def _supports_direct_launch(args: argparse.Namespace, config: VllmConfig) -> bool:
    parallel = config.parallel_config
    return (
        parallel.nnodes == 1
        and parallel.node_rank == 0
        and parallel.data_parallel_size == parallel.data_parallel_size_local == 1
        and parallel.data_parallel_rank == 0
        and parallel.distributed_executor_backend in ("mp", "uni")
        and not (
            args.data_parallel_rank is not None
            or args.data_parallel_start_rank is not None
            or args.data_parallel_external_lb
            or args.data_parallel_hybrid_lb
            or args.data_parallel_multi_port_external_lb
            or args.headless_client_handshake_address
        )
        and not parallel.numa_bind
    )


def try_run_direct_engine(
    args: argparse.Namespace,
    config: VllmConfig,
    executor_class: type[Executor],
    handshake_address: str,
    collect_stats: bool,
) -> bool:
    fd = os.environ.pop(_POLICY_FD_ENV, None)
    if fd is None:
        return False

    with os.fdopen(int(fd), "wb", buffering=0) as policy:
        if not _supports_direct_launch(args, config):
            return False

        # Forced spawn can make auto NUMA binding eligible, so resolve it first.
        get_mp_context()
        if resolve_subprocess_binding(config, 0, 0, "EngineCore"):
            return False
        cleanup_grace = get_engine_process_shutdown_timeout(config.shutdown_timeout, 0)
        policy.write(struct.pack("!d", cleanup_grace))

    from vllm.v1.engine.core import EngineCoreProc

    with configure_uniproc_startup_threads(executor_class, 1):
        logger.info("Running EngineCore directly under the Rust supervisor")
        EngineCoreProc.run_engine_core(
            vllm_config=config,
            local_client=False,
            handshake_address=handshake_address,
            executor_class=executor_class,
            collect_stats=collect_stats,
        )
    return True
