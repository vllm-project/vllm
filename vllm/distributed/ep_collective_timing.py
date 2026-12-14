# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU time a rank spends inside expert-parallel dispatch and combine.

With data parallel + expert parallel every MoE layer synchronizes all ranks, so
a rank with less attention or expert work waits inside the collective for the
slowest rank. Two one-thread kernels bracket a collective: the first stores the
GPU global timer, the second adds the elapsed time to a device counter. Both
are captured in CUDA graphs and never synchronize the host.

Ranks leave a collective together, so in one iteration the rank with the least
time inside the collectives arrived last at most of them, and another rank's
excess over it estimates how long that rank waited for slower ranks.

Covers the collectives that go through `GroupCoordinator` (the
allgather_reducescatter and naive all2all backends).
"""

import weakref

import torch

from vllm.forward_context import get_forward_context
from vllm.triton_utils import tl, triton

# Each timed layer costs four tiny kernel launches. The imbalance a rank waits
# for repeats in every layer of an iteration, so timing every 8th MoE layer and
# scaling by the layer count estimates the sum over all layers within a few
# percent at an eighth of the launches. Layer 0 is not sampled: it also waits
# for the host-side skew of the step start, which scaling would multiply.
LAYER_STRIDE = 8
FIRST_TIMED_LAYER = 1


# Device state: [0] ns accumulated this iteration, [1] open collective's start.
@triton.jit
def _begin_kernel(state):
    tl.store(state + 1, tl.extra.cuda.globaltimer())


@triton.jit
def _end_kernel(state):
    elapsed = tl.extra.cuda.globaltimer() - tl.load(state + 1)
    tl.store(state, tl.load(state) + elapsed)


class EPCollectiveTimer:
    """Per-iteration EP collective time of one worker, read without waiting."""

    def __init__(self, device: torch.device) -> None:
        self._state = torch.zeros(2, dtype=torch.int64, device=device)
        self._forward = lambda: None  # weak reference to the current forward
        self._layer = 0
        self._timed = False
        # MoE layers per forward pass, counted on the host when a forward pass
        # runs eagerly or is captured; graph replays repeat what was captured.
        self.num_layers = 0

    def begin(self, opens_layer: bool) -> None:
        """Before a collective; dispatch opens a layer, combine closes it."""
        if opens_layer:
            forward = get_forward_context()
            if self._forward() is forward:
                self._layer += 1
            else:
                self._forward, self._layer = weakref.ref(forward), 0
            self.num_layers = max(self.num_layers, self._layer + 1)
            self._timed = self._layer % LAYER_STRIDE == FIRST_TIMED_LAYER
        if self._timed:
            _begin_kernel[(1,)](self._state)

    def end(self) -> None:
        if self._timed:
            _end_kernel[(1,)](self._state)

    @property
    def scale(self) -> float | None:
        """Factor from the sampled layers to all layers; None if none sampled."""
        sampled = len(range(FIRST_TIMED_LAYER, self.num_layers, LAYER_STRIDE))
        return self.num_layers / sampled if sampled else None

    def reset(self) -> None:
        """Start a new iteration, on the stream the iteration runs on."""
        self._state[0].zero_()

    def snapshot(self) -> torch.Tensor:
        """Copy the iteration's sampled total in ns to the host, ordered after
        its work. Valid once an event recorded after this call has completed.
        """
        host = torch.empty(1, dtype=torch.int64, pin_memory=True)
        host.copy_(self._state[:1], non_blocking=True)
        return host
