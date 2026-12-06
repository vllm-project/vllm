# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One step's contribution to the chunks it falls in, in one kernel.

A decode step adds its row to each request's running sum over the chunk it is
in, and the step that closes a chunk divides that sum. Written with the
library's operators that is a cast and an add, with a zeroing before it on the
step that starts a chunk and a multiply and a cast after it on the step that
closes one: two kernels on most steps, four on some.

The cost of a kernel in a captured step is not only what it runs: the launch of
a graph costs the host about a microsecond and a half per node, so a kernel
removed is removed twice. Hence one pass that reads the sums, adds the step's
rows and writes the mean, taking the phase as a number rather than as a branch:
`keep` is zero on the step that starts a chunk and one on every other, and the
mean is written whether or not this step's reader wants it -- a write of a
megabyte, against three kernels.

`keep` is an argument and not a device tensor, which costs nothing to set: a
graph is captured per phase and freezes the argument its phase wants. Writing
it to a tensor instead would cost a fill of its own in every step, and the fill
would be a node of the graph like any other, frozen the same way.

What this does not yet buy is a graph shared between the phases. For that the
value has to reach the kernel from memory the host writes outside the capture
-- as part of the step's metadata, which the builder already copies to the
device once per step -- and `keep` becomes a pointer. Until that is done,
collapsing the graphs would quietly run every step with the phase that was
captured.

Public functions

`advance(sums, sources, starting, out, stride, slots)` is that kernel.
Interface:
`sums` is `[requests, sources, hidden]` in float32 and is updated in place for
the step's rows; `sources` is `[rows, sources, hidden]`; `starting` says this
step begins a chunk, so that what is held is dropped rather than added to;
`out` is `[rows, sources, hidden]` and receives the sums divided by the stride,
in `sources`' dtype; `slots` is `[rows]` and says which request each row
belongs to, because a step carries the live requests and the live requests are
a subset of the slots rather than a prefix of them. Principle: one pass over the sums per step, and
arithmetic that does not branch on the phase.

Usage

    advance(
        self.sums, sources, starts(phase, stride), self.pooled, stride, slots
    )
    pooled = self.pooled[:rows] if closes(phase, stride) else None
"""

import torch
import triton
import triton.language as tl

__all__ = ["advance"]


@triton.jit
def _advance_kernel(
    sums_ptr,
    source_ptr,
    out_ptr,
    slots_ptr,
    keep,
    scale,
    hidden: tl.constexpr,
    sources: tl.constexpr,
    sums_row: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // sources
    source = pid % sources
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    # The sums belong to the request that owns this row, not to the row: the
    # engine holds a request in one slot for its lifetime and a step carries
    # whichever requests are live, so the live ones are a subset of the slots
    # and not a prefix of them. Reading by row is how one request ends up
    # accumulating into another's chunk.
    slot = tl.load(slots_ptr + row).to(tl.int64)
    at = slot * sums_row + source * hidden + offs
    held = tl.load(sums_ptr + at, mask=mask, other=0.0)
    coming = tl.load(
        source_ptr + pid * hidden + offs, mask=mask, other=0.0
    ).to(tl.float32)
    total = held * keep + coming
    tl.store(sums_ptr + at, total, mask=mask)
    tl.store(
        out_ptr + pid * hidden + offs,
        (total * scale).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def advance(
    sums: torch.Tensor,
    sources: torch.Tensor,
    starting: bool,
    out: torch.Tensor,
    stride: int,
    slots: torch.Tensor,
) -> None:
    """Add this step's rows to their chunks, and write the chunks' means.

    `slots` says which request each row belongs to, one entry a row.
    """
    rows, count, hidden = sources.shape
    if slots.numel() < rows:
        raise ValueError(
            f"a step of {rows} rows with {slots.numel()} slots: every row "
            "belongs to a request and the slots say which"
        )
    if sums.shape[1:] != (count, hidden):
        raise ValueError(
            f"sums of {tuple(sums.shape[1:])} do not hold {count} sources of "
            f"{hidden}"
        )
    if rows > sums.shape[0]:
        raise ValueError(
            f"a step of {rows} rows against room for {sums.shape[0]}: the "
            "accumulator is sized for the largest step the engine can send, "
            "so a larger one means that bound is wrong"
        )
    _advance_kernel[(rows * count,)](
        sums,
        sources.contiguous(),
        out,
        slots,
        0.0 if starting else 1.0,
        1.0 / stride,
        hidden=hidden,
        sources=count,
        sums_row=count * hidden,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=8,
    )
