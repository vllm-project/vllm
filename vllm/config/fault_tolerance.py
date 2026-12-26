# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING, Literal

from torch.distributed.constants import default_pg_timeout

import vllm.envs as envs
from vllm.config.utils import CompileFactors, config
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config.parallel import ParallelConfig


logger = init_logger(__name__)

# Default kernel timeouts of the FT all2all backends. nixl_ep, deepep_v2 and
# flashinfer_nvlink_one_sided accept --all2all-timeout-seconds;
# deepep_low_latency has a fixed timeout (NUM_TIMEOUT_CYCLES, 200e9 cycles at
# ~1.6 GHz).
_FT_KERNEL_TIMEOUT_SEC = {
    "deepep_low_latency": 130,
    "deepep_v2": 100,
    "nixl_ep": 30,
    "flashinfer_nvlink_one_sided": 300,
}
_FT_FIXED_KERNEL_TIMEOUT_BACKENDS = frozenset({"deepep_low_latency"})


@config
class FaultToleranceConfig:
    """Configuration for fault tolerance."""

    engine_recovery_timeout_sec: int = 120
    """Timeout (in seconds) to wait for error handling instructions
    before raising an exception. If the EngineCore encounters an
    error, it waits up to this many seconds for vLLM to receive
    instructions on how to handle the error and then recover from the fault.
    If vLLM does not recover during this time, the original error is raised.
    An engine in the `dead` status (for example, its executor failed or a
    `scale_down` failed) cannot recover: it fails its requests at once but
    raises the original error only at this timeout.
    """

    request_failure_policy: Literal["recompute", "fail"] = "fail"
    """Policy for handling unfinished requests when the engine encounters a fault.
    'recompute': preempt requests back to the waiting queue to recompute their
    KV cache and continue generation after recovery, without abort notifications.
    If the engine becomes `dead`, they fail at once with a retryable error.
    'fail': abort unfinished requests immediately (default).
    Passing `params={"abort": true}` to the `retry` instruction discards
    queued requests even when the policy is 'recompute'.
    """

    def compile_factors(self) -> CompileFactors:
        """This config does not affect the compiled graph.

        If a field starts affecting it, return
        `get_compile_factors(self, ignored_factors)` with every other field in
        `ignored_factors`.
        """
        return {}


def ft_tp_barrier_required(parallel_config: "ParallelConfig") -> bool:
    """Whether the per-step FT barrier over the TP cpu group is armed.

    The barrier makes TP peers fail on the host within the gloo timeout
    instead of leaving an orphaned TP collective on the device stream.
    """
    return (
        parallel_config.enable_fault_tolerance
        and parallel_config.tensor_parallel_size > 1
    )


def warn_ft_config_conflicts(parallel_config: "ParallelConfig") -> None:
    """Warn when a timeout that surfaces a peer fault is too long for FT."""
    if not parallel_config.enable_fault_tolerance:
        return

    in_step: dict[str, int] = {}
    backend = parallel_config.all2all_backend
    if backend in _FT_KERNEL_TIMEOUT_SEC:
        name = f"{backend} kernel timeout"
        timeout = _FT_KERNEL_TIMEOUT_SEC[backend]
        if (
            backend not in _FT_FIXED_KERNEL_TIMEOUT_BACKENDS
            and parallel_config.all2all_timeout_seconds is not None
        ):
            timeout = parallel_config.all2all_timeout_seconds
        in_step[name] = timeout
    if parallel_config.world_size > 1 or parallel_config.data_parallel_size > 1:
        cpu = parallel_config.cpu_distributed_timeout_seconds
        if cpu is None:
            cpu = int(default_pg_timeout.total_seconds())
        in_step["cpu_distributed_timeout_seconds"] = cpu

    recovery = parallel_config.fault_tolerance_config.engine_recovery_timeout_sec
    # A timeout that surfaces a peer fault must be strictly shorter than the
    # recovery window. With the mp executor, execute_model's RPC timeout wraps a
    # model step, so the kernel and CPU group timeouts must also be strictly
    # shorter than the RPC timeout, and the RPC timeout strictly shorter than
    # the recovery window: kernel/CPU group < RPC < engine_recovery_timeout_sec.
    checks = [("engine_recovery_timeout_sec", recovery, in_step)]
    if parallel_config.distributed_executor_backend == "mp":
        rpc = envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS
        reporting = {**in_step, "VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS": rpc}
        checks = [
            ("engine_recovery_timeout_sec", recovery, reporting),
            ("VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS", rpc, in_step),
        ]
    for limit_name, limit, timeouts in checks:
        late = ", ".join(f"{n}={s}s" for n, s in timeouts.items() if s >= limit)
        if late:
            logger.warning(
                "Fault tolerance: %s not shorter than %s=%ds, so the fault "
                "surfaces too late. Lower them or raise %s.",
                late,
                limit_name,
                limit,
                limit_name,
            )

    communicator = parallel_config.eplb_config.communicator
    # pynccl is a raw NCCL communicator, so the torch NCCL watchdog does not
    # monitor it. Elastic EP promotes torch_nccl to pynccl.
    if (
        parallel_config.enable_eplb
        and communicator == "torch_nccl"
        and not parallel_config.enable_elastic_ep
    ):
        logger.warning(
            "Fault tolerance: EPLB communicator '%s' uses a torch NCCL process "
            "group, and the NCCL watchdog aborts the process when a collective "
            "fails. Use the 'nixl' or 'torch_gloo' communicator.",
            communicator,
        )
