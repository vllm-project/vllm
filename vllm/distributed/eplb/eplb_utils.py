# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utility functions for EPLB (Expert Parallel Load Balancing)."""

import contextlib
import os
import threading

import torch

from vllm.config import ParallelConfig
from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)


@contextlib.contextmanager
def device_stream(stream: torch.Stream | None):
    """Platform-agnostic context manager that activates *stream* as the
    current accelerator stream for the duration of the `with` block.
    A no-op when *stream* is `None`."""
    if stream is None:
        yield
        return
    prev = torch.accelerator.current_stream()
    torch.accelerator.set_stream(stream)
    try:
        yield
    finally:
        torch.accelerator.set_stream(prev)


class CpuGpuEvent:
    """Combines a CUDA event with a CPU threading event to enforce record->wait
    ordering across two threads.

    This class is designed for exactly two threads: one producer that calls
    record() and one consumer that calls wait(). Using it with more than two
    threads is not supported and will produce undefined behavior.

    CUDA events alone are insufficient for cross-thread synchronization because
    waiting on an unrecorded CUDA event is a no-op. The wait will return
    immediately instead of blocking. This class adds a threading.Event so
    that the waiting thread blocks on the CPU side until record() is called, at
    which point the CUDA event is guaranteed to be in-flight and event.wait() will
    correctly synchronize the GPU stream.
    """

    def __init__(self):
        self._event = torch.Event()
        self._recorded = threading.Event()

    def wait_for_record(self, timeout: float | None = None) -> bool:
        """Wait for the producer to publish the event on the CPU."""
        return self._recorded.wait(timeout)

    def wait(
        self, stream: torch.Stream | None = None, timeout: float | None = None
    ) -> bool:
        """Blocks the calling thread until record finishes. Used to guarantee that the
        record kernel is called before wait.

        Should only be called by the Async Eplb thread.

        Returns False if the CPU wait times out before record().
        """
        if not self.wait_for_record(timeout):
            return False
        self.wait_on_device(stream)
        return True

    def wait_on_device(self, stream: torch.Stream | None = None) -> None:
        """Consume the device event after wait_for_record() succeeds."""
        try:
            self._event.wait(stream)
        finally:
            # Clear even if the CUDA wait raises, so a faulted cycle does
            # not leave the event armed for the next iteration.
            self._recorded.clear()

    def ensure_unrecorded(self) -> None:
        """Check that the producer can publish a new signal."""
        if self._recorded.is_set():
            raise RuntimeError(
                "CpuGpuEvent.record() called before the previous event was "
                "consumed by wait()"
            )

    def record(self, stream: torch.Stream | None = None):
        """Unblocks the waiting thread after calling event.record().

        Should only be called by the main thread.
        """
        self.ensure_unrecorded()
        self._event = torch.Event()
        self._event.record(stream)
        self._recorded.set()


def override_envs_for_eplb(
    parallel_config: ParallelConfig,
    moe_backend: str | None = None,
) -> None:
    """Override environment variables for EPLB when specific conditions are met.

    Args:
        parallel_config: The parallel configuration object.
        moe_backend: The configured MoE backend (e.g. `deep_gemm_mega_moe`).

    """
    is_data_parallel = parallel_config.data_parallel_size > 1
    is_eplb_enabled = parallel_config.enable_eplb
    is_mega_moe = moe_backend == "deep_gemm_mega_moe"
    is_nccl_based_eplb_communicator = parallel_config.eplb_config.communicator in (
        "torch_nccl",
        "pynccl",
    )

    # Override NCCL_MAX_CTAS to avoid hangs when EPLB's NCCL weight exchange
    # contends with MoE backend's cooperative-launch on GPU SMs.
    #
    # DeepGEMM Mega MoE uses cooperative launch, which tries to reserve a
    # large fraction of the GPU's SMs. If those SMs are occupied by NCCL,
    # the cooperative launch blocks until enough SMs are freed, causing a
    # deadlock. Limiting NCCL occupancy via NCCL_MAX_CTAS leaves space for
    # the cooperative kernel to launch and complete.
    if (
        is_data_parallel
        and is_eplb_enabled
        and is_nccl_based_eplb_communicator
        and is_mega_moe
    ):
        current_value_str = os.getenv("NCCL_MAX_CTAS")

        if current_value_str and current_value_str.isdigit():
            return

        override_value = 8
        os.environ["NCCL_MAX_CTAS"] = str(override_value)
        logger.info_once(
            f"EPLB: Setting NCCL_MAX_CTAS={override_value} "
            f"for expert parallel with NCCL-based EPLB communicator and "
            f"cooperative MoE backend (deep_gemm_mega_moe)",
            scope="global",
        )


def rank_load_imbalance(
    logical_loads: torch.Tensor,
    physical_to_logical_map: torch.Tensor,
    ep_size: int,
) -> float:
    """Per-layer rank load imbalance of a placement: the sum over layers of the
    busiest rank's load divided by the sum over layers of the mean rank load.

    Each MoE layer waits for its busiest rank, so the sum of per-layer maxima
    tracks MoE time. Summing the load over layers before taking the max would
    let hot spots on different ranks in different layers cancel out.

    Args:
        logical_loads: Load per logical expert, [num_layers, num_logical].
        physical_to_logical_map: [num_layers, num_physical], all entries valid.
        ep_size: Number of EP ranks; the physical slots split evenly over them.

    """
    loads = logical_loads.float()
    mapping = physical_to_logical_map.to(device=loads.device, dtype=torch.long)
    replica_counts = torch.zeros_like(loads)
    replica_counts.scatter_add_(
        dim=1, index=mapping, src=torch.ones_like(mapping, dtype=loads.dtype)
    )
    loads_per_replica = torch.gather(
        loads / replica_counts.clamp_min(1), dim=1, index=mapping
    )
    loads_per_rank = loads_per_replica.reshape(loads.shape[0], ep_size, -1).sum(-1)
    mean_load = loads_per_rank.mean(dim=1).sum()
    if mean_load == 0:
        return 1.0

    return (loads_per_rank.max(dim=1).values.sum() / mean_load).item()


def rearrangement_gain_too_small(
    logical_loads: torch.Tensor,
    old_physical_to_logical_map: torch.Tensor,
    new_physical_to_logical_map: torch.Tensor,
    ep_size: int,
    log: bool,
) -> bool:
    """Whether to keep the current placement because the new one lowers the
    rank load imbalance by less than 5%; ROCm only."""
    if (
        not current_platform.is_rocm()
        or old_physical_to_logical_map.shape != new_physical_to_logical_map.shape
        or not bool((old_physical_to_logical_map >= 0).all())
    ):
        return False
    current = rank_load_imbalance(logical_loads, old_physical_to_logical_map, ep_size)
    proposed = rank_load_imbalance(logical_loads, new_physical_to_logical_map, ep_size)
    too_small = (current - proposed) / current < 0.05
    if too_small and log:
        logger.info(
            "[EPLB] Skip rearrange: imbalance %.4f -> %.4f (no material gain)",
            current,
            proposed,
        )
    return too_small
