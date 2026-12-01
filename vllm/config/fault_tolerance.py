# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING, Literal

from vllm.config.utils import CompileFactors, config

if TYPE_CHECKING:
    from vllm.config.parallel import ParallelConfig


@config
class FaultToleranceConfig:
    """Configuration for fault tolerance."""

    engine_recovery_timeout_sec: int = 120
    """Timeout (in seconds) to wait for error handling instructions
    before raising an exception. If the EngineCore encounters an
    error, it waits up to this many seconds for vLLM to receive
    instructions on how to handle the error and then recover from the fault.
    If vLLM does not recover during this time, the original error is raised.
    """

    request_failure_policy: Literal["recompute", "fail"] = "fail"
    """Policy for handling unfinished requests when the engine encounters a fault.
    'recompute': preempt requests back to the waiting queue to recompute their
    KV cache and continue generation after recovery, without abort notifications.
    'fail': abort unfinished requests immediately (default).
    Passing `params={"abort": true}` to the `retry` instruction discards
    queued requests even when the policy is 'recompute'.
    """

    expert_reload_source: Literal["disk", "host_shadow"] = "disk"
    """Where surviving ranks reload reassigned experts during scale_down.
    'disk': reload affected MoE layers from checkpoint storage (default).
    'host_shadow': mirror finalized runtime `model.expert_weights` into pinned
    host RAM at startup (0 GiB steady-state GPU HBM) and restore reassigned
    slots via H2D DMA and surviving-peer P2P, falling back to 'disk' for any
    uncovered expert. Currently applies when `tensor_parallel_size == 1`.
    """

    host_shadow_pin_memory: bool = True
    """Pin host-RAM expert shadow tensors for non-blocking H2D DMA."""

    host_shadow_max_gb_per_worker: float | None = None
    """Optional host-RAM cap (GiB) per worker for `host_shadow`; None = uncapped."""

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
