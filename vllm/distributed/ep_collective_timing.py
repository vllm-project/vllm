# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU time a rank spends inside expert-parallel dispatch and combine.

With data parallel + expert parallel every MoE layer synchronizes all ranks, so
a rank with less attention or expert work waits inside the collective for the
slowest rank. Two one-thread kernels bracket a collective: the first stores the
GPU global timer, the second adds the elapsed time to a device counter. Both
are captured in CUDA graphs and never synchronize the host.

Dispatch and combine are summed separately. Attention runs on each rank without
synchronizing, so attention imbalance shows up as wait in the next dispatch,
while wait in combine comes from imbalanced expert load.

Ranks leave a collective together, so in one iteration the rank with the least
time inside a collective type arrived last at most of them, and another rank's
excess over it estimates how long that rank waited for slower ranks.

`timed_ep_collective` brackets the dispatch and combine of every all2all
backend: the modular MoE kernel's prepare and finalize, and the naive dispatch
of MoE layers that do not use a modular kernel.

Under dual batch overlap every microbatch is timed on its own row. A
microbatch pauses its open collective while it yields to the other one, and a
receive hook that another microbatch runs counts for the microbatch that
started the collective, so a row holds only its own collective's GPU time. An
iteration reports the sum over its microbatches.
"""

import weakref
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext

import torch

from vllm.distributed import parallel_state
from vllm.forward_context import get_forward_context
from vllm.triton_utils import tl, triton
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

# Each timed layer costs four tiny kernel launches. The imbalance a rank waits
# for repeats in every layer of an iteration, so timing every 8th MoE layer and
# scaling by the layer count estimates the sum over all layers within a few
# percent at an eighth of the launches. Layer 0 is not sampled: it also waits
# for the host-side skew of the step start, which scaling would multiply.
LAYER_STRIDE = 8
FIRST_TIMED_LAYER = 1


# Device state, a row per microbatch: ns accumulated this iteration in
# dispatch [0] and combine [1], [2] the layers timed this iteration and [3] the
# open collective's start (literals in the kernels, which cannot read Python
# globals). One start per row is enough: a microbatch's collectives run one at
# a time, and it pauses its open one before another microbatch runs.
DISPATCH, COMBINE, START = 0, 1, 3


@triton.jit
def _begin_kernel(row, opens_layer: tl.constexpr):
    tl.store(row + 3, tl.extra.cuda.globaltimer())
    if opens_layer:
        tl.store(row + 2, tl.load(row + 2) + 1)


@triton.jit
def _end_kernel(row, total: tl.constexpr):
    elapsed = tl.extra.cuda.globaltimer() - tl.load(row + 3)
    tl.store(row + total, tl.load(row + total) + elapsed)


class _Microbatch:
    """Host state of one microbatch's row."""

    def __init__(self, row: torch.Tensor) -> None:
        self.row = row
        self.forward = lambda: None  # weak reference to the current forward
        self.layer = 0
        self.timed = False
        self.open: int | None = None  # DISPATCH or COMBINE while timed


class EPCollectiveTimer:
    """Per-iteration EP collective time of one worker, read without waiting."""

    def __init__(self, device: torch.device, num_microbatches: int = 1) -> None:
        self._state = torch.zeros(
            (num_microbatches, START + 1), dtype=torch.int64, device=device
        )
        self._microbatches = [_Microbatch(row) for row in self._state]
        # MoE layers per forward pass, counted on the host when a forward pass
        # runs eagerly or is captured; graph replays repeat what was captured.
        self.num_layers = 0

    def begin(self, opens_layer: bool) -> None:
        """Before a collective; dispatch opens a layer, combine closes it."""
        mb = self._microbatches[dbo_current_ubatch_id()]
        if opens_layer:
            forward = get_forward_context()
            if mb.forward() is forward:
                mb.layer += 1
            else:
                mb.forward, mb.layer = weakref.ref(forward), 0
            self.num_layers = max(self.num_layers, mb.layer + 1)
            mb.timed = mb.layer % LAYER_STRIDE == FIRST_TIMED_LAYER
        if mb.timed:
            mb.open = DISPATCH if opens_layer else COMBINE
            _begin_kernel[(1,)](mb.row, opens_layer)

    def end(self) -> None:
        mb = self._microbatches[dbo_current_ubatch_id()]
        if mb.open is not None:
            _end_kernel[(1,)](mb.row, mb.open)
            mb.open = None

    def pause(self, microbatch: int) -> None:
        """Stop the clock of `microbatch`'s open collective, if timed."""
        mb = self._microbatches[microbatch]
        if mb.open is not None:
            _end_kernel[(1,)](mb.row, mb.open)

    def resume(self, microbatch: int) -> None:
        """Restart it on the current stream."""
        mb = self._microbatches[microbatch]
        if mb.open is not None:
            _begin_kernel[(1,)](mb.row, False)

    def reset(self) -> None:
        """Start a new iteration, on the stream the iteration runs on."""
        self._state.zero_()

    def snapshot(self) -> torch.Tensor:
        """Copy the iteration's rows to the host, ordered after its work: per
        microbatch the sampled dispatch and combine totals in ns and the number
        of timed layers. Valid once an event recorded after this call has
        completed.
        """
        host = torch.empty_like(self._state, device="cpu", pin_memory=True)
        host.copy_(self._state, non_blocking=True)
        return host


_UNTIMED = nullcontext()


@contextmanager
def _timed(timer: EPCollectiveTimer, opens_layer: bool) -> Generator[None]:
    timer.begin(opens_layer)
    yield
    timer.end()


def timed_ep_collective(
    opens_layer: bool, crosses_ranks: bool = True
) -> AbstractContextManager[None]:
    """Times the enclosed dispatch (`opens_layer`) or combine on a worker that
    times iterations. `crosses_ranks` is False when it stays on this rank.
    """
    ep_group = parallel_state._EP
    timer = ep_group.collective_timer if ep_group is not None else None
    if timer is None or not crosses_ranks:
        return _UNTIMED
    return _timed(timer, opens_layer)
