# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch copy mechanism for the CPU offload worker.

The engine is one class configured by the platform's `TorchEngineConfig`, so
CUDA/ROCm/XPU do not need engine subclasses. Platform-specific copy functions,
including CUDA's Triton fast path, live in `platforms/`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.torch_utils import PIN_MEMORY
from vllm.v1.kv_offload.cpu.engines.base import (
    CopyBatch,
    CopyEngine,
    CopyStream,
)

logger = init_logger(__name__)


@dataclass(frozen=True, slots=True)
class TorchEngineConfig:
    """Platform parameters for the torch copy mechanism."""

    device_module: Any
    copy_fn: Callable[..., None]
    ptr_dtype: torch.dtype = torch.int64
    clear_error: Callable[[], None] | None = None
    # Enqueues a write of the device clock (ns) into a one-element int64
    # device tensor on the current stream. When set, transfers are timed with
    # it instead of event timing.
    timestamp_fn: Callable[[torch.Tensor], None] | None = None


class TorchCopyStream(CopyStream):
    """A torch stream plus the start/end events of one transfer."""

    def __init__(self, engine: "TorchCopyEngine"):
        self._engine = engine
        self._stream = engine.config.device_module.Stream()
        self._start = torch.Event(enable_timing=True)
        self._end = torch.Event(enable_timing=True)
        # [start, end] device clock (ns) of the last transfer, if it was stamped
        self._stamps: torch.Tensor | None = None
        self._stamped = False
        if engine.timestamp_fn is not None:
            self._stamps = torch.empty(
                2, dtype=torch.int64, device=torch.accelerator.current_accelerator()
            )

    def wait_for_compute(self) -> None:
        self._stream.wait_stream(torch.accelerator.current_stream())

    def wait_for(self, previous: CopyStream) -> None:
        assert isinstance(previous, TorchCopyStream)
        self._stream.wait_event(previous._end)

    def submit(self, batch: CopyBatch, num_ops: int) -> None:
        config = self._engine.config
        self._stamped = False
        with config.device_module.stream(self._stream):
            self._start.record(self._stream)
            started = self._stamp(0)
            if num_ops:
                src, dst, sizes = batch.payload
                # CPU->device may prefetch source bytes out of stream order:
                # the source is host memory no GPU stream writes. Device->CPU
                # reads the live KV cache, which the compute stream keeps
                # writing, so it must stay stream-ordered.
                config.copy_fn(
                    src[:num_ops],
                    dst[:num_ops],
                    sizes[:num_ops],
                    is_src_access_order_any=not self._engine.device_to_cpu,
                )
            # Before the end event, so a completed transfer covers the stamp.
            self._stamped = started and self._stamp(1)
            self._end.record(self._stream)

    def _stamp(self, index: int) -> bool:
        """Stamp the device clock into `_stamps[index]`; False if it can't."""
        timestamp_fn = self._engine.timestamp_fn
        if self._stamps is None or timestamp_fn is None:
            return False
        try:
            timestamp_fn(self._stamps[index : index + 1])
        except Exception:
            logger.warning(
                "KV offload: device clock transfer timing is unavailable; "
                "falling back to event timing.",
                exc_info=True,
            )
            self._engine.timestamp_fn = None
            return False
        return True

    def abort(self) -> None:
        if self._engine.config.clear_error is not None:
            self._engine.config.clear_error()
        self._end.record(self._stream)

    def done(self) -> bool:
        return self._end.query()

    def synchronize(self) -> None:
        self._end.synchronize()

    def elapsed_seconds(self) -> float:
        if self._stamped:
            assert self._stamps is not None
            # The stream is idle now, so this sync waits only for the 16-byte
            # copy (under CC, a D2H copy waits for all earlier work on its
            # stream).
            with (
                self._engine.config.device_module.stream(self._stream),
                gpu_sync_allowed(),
            ):
                start_ns, end_ns = self._stamps.tolist()
            return (end_ns - start_ns) * 1e-9
        # elapsed_time is in milliseconds.
        return self._start.elapsed_time(self._end) * 1e-3


class TorchCopyEngine(CopyEngine):
    """Torch implementation of `CopyEngine`."""

    def __init__(self, config: TorchEngineConfig, *, device_to_cpu: bool):
        self.config = config
        self.device_to_cpu = device_to_cpu
        self.ptr_dtype = config.ptr_dtype
        # Cleared if stamping fails, so later transfers use event timing.
        self.timestamp_fn = config.timestamp_fn

    def new_stream(self) -> CopyStream:
        return TorchCopyStream(self)

    def new_batch(self, num_ops: int) -> CopyBatch:
        # All three descriptor tensors use the platform pointer dtype: the
        # XPU DMA op requires uint64 sizes as well as uint64 addresses.
        src = torch.empty(num_ops, dtype=self.ptr_dtype, pin_memory=PIN_MEMORY)
        dst = torch.empty(num_ops, dtype=self.ptr_dtype, pin_memory=PIN_MEMORY)
        sizes = torch.empty(num_ops, dtype=self.ptr_dtype, pin_memory=PIN_MEMORY)
        return CopyBatch(
            # uint64 and the tensors' int64 are bit-equivalent for addresses.
            src_ptrs=src.numpy().view(np.uint64),
            dst_ptrs=dst.numpy().view(np.uint64),
            sizes=sizes.numpy(),
            payload=(src, dst, sizes),
        )
