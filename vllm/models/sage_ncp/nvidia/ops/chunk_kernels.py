# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-pass Triton kernel for per-request concept chunk accumulation.

Purpose and Design
------------------
During decode, each request accumulates ``stride`` consecutive encoder outputs
into a per-slot ``float32`` running sum and divides by ``stride`` when the chunk
closes. ``advance`` updates ``sums[slots]`` in place and writes ``total / stride``
to ``out`` in one kernel pass. When ``starting=True`` (compile-time specialization
for phase 0), ``sums[slots]`` is overwritten directly without reading stale slot
contents so uninitialized or NaN values cannot contaminate a fresh chunk.

Public Functions
----------------
- ``advance(sums, sources, starting, out, stride, slots) -> None``:
  Updates ``sums`` ``[max_requests, num_sources, hidden]`` (``float32``) at
  ``slots`` ``[rows]`` with ``sources`` ``[rows, num_sources, hidden]`` and
  writes ``(total / stride).to(out.dtype)`` into ``out``.

Usage
-----
::

    advance(self.sums, sources, starts(phase, stride), self.pooled, stride, slots)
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
    scale,
    STARTING: tl.constexpr,
    hidden: tl.constexpr,
    sources: tl.constexpr,
    sums_row: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // sources
    source = pid % sources
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    slot = tl.load(slots_ptr + row).to(tl.int64)
    if slot >= 0:
        at = slot * sums_row + source * hidden + offs
        coming = tl.load(
            source_ptr + pid * hidden + offs, mask=mask, other=0.0
        ).to(tl.float32)
        if STARTING:
            total = coming
        else:
            held = tl.load(sums_ptr + at, mask=mask, other=0.0)
            total = held + coming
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
    """Accumulate ``sources`` into ``sums[slots]`` and write means to ``out``."""
    rows, count, hidden = sources.shape
    if slots.numel() < rows:
        raise ValueError(
            f"step has {rows} rows but only {slots.numel()} request slots"
        )
    if sums.shape[1:] != (count, hidden):
        raise ValueError(
            f"sums shape {tuple(sums.shape[1:])} does not match ({count}, {hidden})"
        )
    if rows == 0:
        return
    if rows > sums.shape[0]:
        raise ValueError(
            f"step rows {rows} exceed accumulator capacity {sums.shape[0]}"
        )
    _advance_kernel[(rows * count,)](
        sums,
        sources.contiguous(),
        out,
        slots,
        1.0 / stride,
        STARTING=bool(starting),
        hidden=hidden,
        sources=count,
        sums_row=count * hidden,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=8,
    )
