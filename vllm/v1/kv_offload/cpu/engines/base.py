# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Contract for a copy mechanism used by the CPU offload worker.

A mechanism (torch, plus the NIXL mechanism in `engines/nixl/`) implements
`CopyEngine` and returns `CopyStream` objects. Neither type exposes
stream/event primitives, so a thread- or RDMA-based mechanism fits the same
contract. Platform details -- memory registration, capabilities, and the
configuration of a mechanism -- are supplied by the runtime in `platforms/`.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from vllm.v1.kv_offload.base import ComputeFence


class CopyShutdownError(Exception):
    """A copy mechanism could not quiesce; its memory must stay alive."""


@dataclass(slots=True)
class CopyBatch:
    """Descriptor storage for one transfer, owned by its copy engine.

    Addresses are always `uint64`, whatever pointer dtype the platform's copy
    op takes, so the planner never needs to know the platform. `payload` is
    engine-private storage; where an engine needs backing storage (the torch
    engine's pinned tensors, say), the three arrays are views into it and it
    must stay alive until the transfer completes. Engines that address memory
    directly (NIXL) leave it None.
    """

    src_ptrs: np.ndarray
    dst_ptrs: np.ndarray
    sizes: np.ndarray
    payload: Any = None

    @property
    def capacity(self) -> int:
        return len(self.src_ptrs)


class CopyStream(ABC):
    """One ordered async transfer on a mechanism's execution context.

    Streams are created by a `CopyEngine`, pooled by the worker, and submitted
    in order. A mechanism that runs transfers on a single FIFO worker may
    implement `wait_for` as a no-op.

    Error contract: a transfer failure is reported as `RuntimeError`. The
    worker records a failed job and continues. Any other exception -- for
    example `TimeoutError` for a request that may still land -- is fatal: on
    shutdown the worker keeps host memory mapped and re-raises it. A mechanism
    that gives up on a transfer in flight therefore must not assume the buffer
    is released afterwards.
    """

    @abstractmethod
    def wait_for_compute(self, fence: ComputeFence | None = None) -> None:
        """Order this transfer after compute-stream work.

        When `fence` is `None`, wait for work currently queued on the compute
        stream. When `fence` is provided (from `CopyEngine.record_compute_fence`
        on the same engine), wait for at least the work captured by `fence`.
        """

    @abstractmethod
    def make_compute_wait(self) -> None:
        """Make the device's compute stream wait for this transfer.

        Legal only outside CUDA graph capture, like `wait_for_compute`.
        """

    @abstractmethod
    def wait_for(self, previous: "CopyStream") -> None:
        """Order this transfer after `previous` completes."""

    @abstractmethod
    def submit(self, batch: CopyBatch, num_ops: int) -> None:
        """Run the first `num_ops` copies of `batch`.

        Raises:
            RuntimeError: The device reported a failure.

        """

    @abstractmethod
    def abort(self) -> None:
        """Finish a stream whose `submit` raised.

        Clears any pending device error and makes `done`/`synchronize` usable.

        Raises:
            RuntimeError: The mechanism reports a failure while finishing.

        """

    @abstractmethod
    def done(self) -> bool:
        """Whether the transfer has completed.

        Raises:
            RuntimeError: The transfer failed.

        """

    @abstractmethod
    def synchronize(self) -> None:
        """Block until the transfer completes.

        Raises:
            RuntimeError: The transfer failed.

        """

    @abstractmethod
    def elapsed_seconds(self) -> float | None:
        """Duration of a completed transfer, or None if it is not timed.

        Raises:
            RuntimeError: The transfer failed.

        """


class CopyEngine(ABC):
    """One copy mechanism for a single transfer role (store, load, or expedited
    load).

    Attributes:
        device_to_cpu: True for a device->CPU engine, False for CPU->device.

    """

    device_to_cpu: bool

    @abstractmethod
    def record_compute_fence(self) -> ComputeFence | None:
        """Capture work currently queued on the compute stream for any stream
        created by this engine.

        Returns None when this engine's loads must stay ordered at submission
        time.
        """

    @abstractmethod
    def new_stream(self) -> CopyStream:
        """Return a transfer stream for this engine's direction."""

    @abstractmethod
    def new_batch(self, num_ops: int) -> CopyBatch:
        """Allocate descriptor storage for at least `num_ops` copies."""

    def close(self) -> None:  # noqa: B027 (optional by design)
        """Release this engine's transport resources."""
