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

Dispatch and combine are also summed per layer type, such as linear and full
attention in hybrid models, since the attention before an MoE layer decides
how unevenly the ranks reach its dispatch.

Under dual batch overlap every microbatch is timed on its own row. A
microbatch pauses its open collective while it yields to the other one, and a
receive hook that another microbatch runs counts for the microbatch that
started the collective, so a row holds only its own collective's GPU time. An
iteration reports the sum over its microbatches.
"""

import weakref
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import AbstractContextManager, contextmanager, nullcontext

import torch

from vllm.distributed import parallel_state
from vllm.forward_context import ForwardContext, get_forward_context
from vllm.triton_utils import tl, triton
from vllm.v1.metrics.stats import ALL_LAYERS
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

# Each timed layer costs four tiny kernel launches. The imbalance a rank waits
# for repeats in every layer of a type in an iteration, so timing every 8th MoE
# layer of each type and scaling by the type's layer count estimates its sum
# within a few percent at an eighth of the launches. The first MoE layer is not
# sampled: it also waits for the host-side skew of the step start, which
# scaling would multiply.
LAYER_STRIDE = 8


# Device state, a row per microbatch and layer type: ns accumulated this
# iteration in dispatch [0] and combine [1], [2] the layers timed this
# iteration and [3] the open collective's start (literals in the kernels, which
# cannot read Python globals). One start per row is enough: a microbatch's
# collectives run one at a time, and it pauses its open one before another
# microbatch runs.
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
    """Host state of one microbatch's rows."""

    def __init__(self, rows: torch.Tensor) -> None:
        self.rows = rows
        self.row = rows[0]  # the timed layer's type
        # Weak reference to the current forward.
        self.forward: Callable[[], ForwardContext | None] = lambda: None
        self.layer = 0
        self.timed = False
        self.open: int | None = None  # DISPATCH or COMBINE while timed


class EPCollectiveTimer:
    """Per-iteration EP collective time of one worker, read without waiting."""

    def __init__(
        self,
        device: torch.device,
        num_microbatches: int = 1,
        layer_types: tuple[str, ...] = (ALL_LAYERS,),
    ) -> None:
        # Names of the layer types, see ep_layer_types.
        self.layer_types = layer_types
        self._state = torch.zeros(
            (num_microbatches, len(layer_types), START + 1),
            dtype=torch.int64,
            device=device,
        )
        self._microbatches = [_Microbatch(rows) for rows in self._state]
        # Per MoE layer in forward order, its type's row if timed, else None.
        self._timed_rows: list[int | None] = []
        # MoE layers per forward pass of each type, which scale the timed ones.
        self.num_layers = [0] * len(layer_types)

    def set_layers(
        self,
        moe_layer_names: list[str],
        model_layer_types: list[str] | None,
        timed_layers: list[int] | None,
    ) -> None:
        """Choose the timed MoE layers, given their names in forward order, the
        model's `layer_types` and the model layer indices to time (None times
        every LAYER_STRIDE-th MoE layer of each type after the first).

        Layers are counted per forward pass on the host when it runs eagerly or
        is captured, so this must precede CUDA graph capture.
        """
        indices = [
            next((int(part) for part in name.split(".") if part.isdigit()), 0)
            for name in moe_layer_names
        ]
        types = [
            self.layer_types.index(model_layer_types[i]) if model_layer_types else 0
            for i in indices
        ]
        seen: Counter[int] = Counter()
        self._timed_rows = []
        for layer, (index, t) in enumerate(zip(indices, types)):
            if timed_layers is not None:
                timed = index in timed_layers
            elif layer == 0:
                timed = False
            else:
                timed = seen[t] % LAYER_STRIDE == 0
                seen[t] += 1
            self._timed_rows.append(t if timed else None)
        self.num_layers = [types.count(t) for t in range(len(self.layer_types))]

    def begin(self, opens_layer: bool) -> None:
        """Before a collective; dispatch opens a layer, combine closes it."""
        mb = self._microbatches[dbo_current_ubatch_id()]
        if opens_layer:
            forward = get_forward_context()
            if mb.forward() is forward:
                mb.layer += 1
            else:
                mb.forward, mb.layer = weakref.ref(forward), 0
            row = (
                self._timed_rows[mb.layer] if mb.layer < len(self._timed_rows) else None
            )
            mb.timed = row is not None
            if row is not None:
                mb.row = mb.rows[row]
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
        microbatch and layer type the sampled dispatch and combine totals in ns
        and the number of timed layers. Valid once an event recorded after this call has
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


@contextmanager
def untimed_ep_collectives() -> Generator[None]:
    """Leaves the enclosed EP collectives untimed. A drafter's forward pass
    would count its MoE layers as the model's first ones."""
    ep_group = parallel_state._EP
    if ep_group is None or (timer := ep_group.collective_timer) is None:
        yield
        return
    ep_group.collective_timer = None
    try:
        yield
    finally:
        ep_group.collective_timer = timer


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
