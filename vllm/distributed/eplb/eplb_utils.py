# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Utility functions for EPLB (Expert Parallel Load Balancing)."""

import contextlib
import os
import threading

import torch

from vllm.config import ParallelConfig
from vllm.logger import init_logger

logger = init_logger(__name__)

# Compute capability of the GPUs on which `flashinfer_moe_ep_cutedsl` runs the SM107
# MegaMoE (a persistent launch over the whole grid). Its stock path refuses EPLB
# there, so with EPLB on that backend on this capability, the experts are the
# SM107 MegaMoE.
_SM107_MEGA_MOE_CAPABILITY = (10, 7)


def _uses_persistent_mega_moe(moe_backend: str | None) -> bool:
    """Whether `moe_backend` runs a MegaMoE that occupies (nearly) every SM per
    launch: DeepGEMM MegaMoE (cooperative launch), or the SM107 MegaMoE of
    `flashinfer_moe_ep_cutedsl` (alias `kimi_k3_mega_moe`) on an SM107 GPU."""
    from vllm.config.kernel import (
        FLASHINFER_MOE_EP_CUTEDSL,
        MOE_BACKEND_ALIASES,
        NATIVE_MEGA_MOE_BACKENDS,
    )

    if moe_backend is None:
        return False
    if moe_backend in NATIVE_MEGA_MOE_BACKENDS:
        return True
    if MOE_BACKEND_ALIASES.get(moe_backend, moe_backend) != FLASHINFER_MOE_EP_CUTEDSL:
        return False
    from vllm.platforms import current_platform

    return current_platform.is_cuda() and current_platform.is_device_capability(
        _SM107_MEGA_MOE_CAPABILITY
    )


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

    def wait(
        self, stream: torch.Stream | None = None, timeout: float | None = None
    ) -> bool:
        """Blocks the calling thread until record finishes. Used to guarantee that the
        record kernel is called before wait.

        Should only be called by the Async Eplb thread.

        Returns False if the CPU wait times out before record().
        """
        if not self._recorded.wait(timeout):
            return False
        try:
            self._event.wait(stream)
        finally:
            # Clear even if the CUDA wait raises, so a faulted cycle does
            # not leave the event armed for the next iteration.
            self._recorded.clear()
        return True

    def record(self, stream: torch.Stream | None = None):
        """Unblocks the waiting thread after calling event.record().

        Should only be called by the main thread.
        """
        if self._recorded.is_set():
            raise RuntimeError(
                "CpuGpuEvent.record() called before the previous event was "
                "consumed by wait()"
            )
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
        moe_backend: The configured MoE backend (e.g. `deep_gemm_mega_moe`, or
            `flashinfer_moe_ep_cutedsl` on SM107, the SM107 MegaMoE).

    """
    is_data_parallel = parallel_config.data_parallel_size > 1
    is_eplb_enabled = parallel_config.enable_eplb
    is_mega_moe = _uses_persistent_mega_moe(moe_backend)
    is_nccl_based_eplb_communicator = parallel_config.eplb_config.communicator in (
        "torch_nccl",
        "pynccl",
    )

    # Override NCCL_MAX_CTAS to avoid hangs when EPLB's NCCL weight exchange
    # contends with MoE backend's cooperative-launch on GPU SMs.
    #
    # DeepGEMM Mega MoE uses cooperative launch, which tries to reserve a
    # large fraction of the GPU's SMs; the SM107 MegaMoE's persistent grid
    # likewise spans every SM. If those SMs are occupied by NCCL, the launch
    # blocks until enough SMs are freed, causing a deadlock. Limiting NCCL
    # occupancy via NCCL_MAX_CTAS leaves space for the MegaMoE kernel to launch
    # and complete.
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
            f"cooperative MoE backend ({moe_backend})",
            scope="global",
        )
