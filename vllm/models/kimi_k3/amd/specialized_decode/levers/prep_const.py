# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""``K31_PREP_CONST=1``: no host-to-device copies of unchanged C1 prep inputs.

On the SIDEPREP C1 pure-decode step, prepare_inputs copies three tiny host
arrays: idx_mapping [0], cu_num_logits [0, 8] and query_start_loc [0, 8].
Each async_tensor_h2d is a blit kernel plus the pinned allocator's event
record on the prep stream. The prep stream only starts after the C1 release,
when the 256-CTA DSpark stack already holds every CU, so the first blit waited
about 150 us and the chain (three blits, three event records, seven prep
kernels) ended after the Markov kernel; main then waited for it before the
next combine.

Here the two fresh tensors are cached device tensors with the same values
(no consumer writes them in place), and the persistent query_start_loc write
is skipped while that buffer is known to hold the same values. Any other
write through async_tensor_h2d, and every dummy batch, forgets that
knowledge. Values are identical, so the step is unchanged. Default off.
"""

import os
from typing import Any

import numpy as np
import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


def enabled() -> bool:
    return os.getenv("K31_PREP_CONST", "0") == "1"


def _c1_prep_step() -> bool:
    """prepare_inputs of a one-request FULL step on the SIDEPREP stream."""
    from . import sideprep

    r: Any = sideprep._RUNNER
    p = sideprep._prep_of(r) if r is not None else None
    return (
        p is not None
        and p.active
        and not p.serial
        and p.stream is not None
        and r.max_num_reqs == 1
        and r.pcp_manager is None
        and r.adaptive_verification is None
        and r.batch_sharder is None
        and not torch.cuda.is_current_stream_capturing()
        and torch.cuda.current_stream() == p.stream
    )


class ConstH2D:
    """Replaces model_runner.async_tensor_h2d (same signature)."""

    def __init__(self, stock):
        self.stock = stock
        self.cache: dict = {}
        self.known: dict = {}
        self.hits = 0

    def __call__(self, data, device=None, dtype=None, out=None):
        if (
            isinstance(data, np.ndarray)
            and data.ndim == 1
            and data.size <= 2
            and _c1_prep_step()
        ):
            values = data.tobytes()
            if out is None:
                key = (str(device), dtype, data.dtype.str, data.shape, values)
                t = self.cache.get(key)
                if t is None:
                    # The first copy is ordered on this prep stream; every
                    # later reader follows it. Never written in place.
                    t = self.stock(data, device=device, dtype=dtype, out=out)
                    if len(self.cache) < 16:
                        self.cache[key] = t
                    return t
                self._hit()
                return t
            key = (out.dtype, tuple(out.shape), dtype, data.dtype.str, values)
            if self.known.get(out.data_ptr()) == key:
                self._hit()
                return out
            r = self.stock(data, device=device, dtype=dtype, out=out)
            self.known[out.data_ptr()] = key
            return r
        if out is not None:
            self.known.pop(out.data_ptr(), None)
        return self.stock(data, device=device, dtype=dtype, out=out)

    def forget(self):
        self.known.clear()

    def _hit(self):
        self.hits += 1
        if self.hits == 1:
            logger.info("K31_PREP_CONST reused constant C1 prep inputs")


_const_h2d: ConstH2D | None = None


def install() -> None:
    global _const_h2d
    if not enabled():
        return
    import vllm.v1.worker.gpu.model_runner as mr
    from vllm.v1.worker.gpu.input_batch import InputBatch

    if isinstance(mr.async_tensor_h2d, ConstH2D):
        return
    _const_h2d = ConstH2D(mr.async_tensor_h2d)
    mr.async_tensor_h2d = _const_h2d

    stock = InputBatch.__dict__["make_dummy"].__func__

    def make_dummy(cls, *args, **kwargs):
        # Dummy batches write the shared input buffers directly.
        if _const_h2d is not None:
            _const_h2d.forget()
        return stock(cls, *args, **kwargs)

    InputBatch.make_dummy = classmethod(make_dummy)  # type: ignore[method-assign,assignment]
    logger.info("K31_PREP_CONST installed")
