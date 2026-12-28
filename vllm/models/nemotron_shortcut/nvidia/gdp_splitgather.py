# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP split gather: the checkpoint split's token gathers and its output
scatter in one launch each.

When the split is not one checkpointed last row, `_split_prefill` would
gather each phase's tokens of q, k, v, g and beta with `index_select` (five
per phase) and scatter each phase's output back with `index_copy_`: twelve
small launches per GDP layer. Here one kernel copies the rows of all the
tensors for both phases into phase-ordered buffers, and one kernel copies the
phase-ordered output back. Phase 2 starts at a 64-row multiple, so with the
rows of the GDP operands every phase-2 view keeps a fresh allocation's
512-byte alignment (what `index_select` gives). Pure row copies as 8-byte
words: bit-identical.
"""

import functools

import torch

from vllm.triton_utils import HAS_TRITON
from vllm.utils.math_utils import next_power_of_2, round_up

# The kernels are defined where vLLM has Triton, so that the module imports
# without it. The GDP prefill does not run without Triton (its conv and l2norm
# kernels are Triton kernels). With Triton present, an import or definition
# error here raises.
if HAS_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _copy_row(src, dst, s_row, d_row, W: tl.constexpr, B: tl.constexpr):
        for c in tl.static_range(0, W, B):
            o = c + tl.arange(0, B)
            m = o < W
            x = tl.load(src + s_row * W + o, mask=m)
            tl.store(dst + d_row * W + o, x, mask=m)

    @triton.jit(do_not_specialize=["n1", "n1_pad"])
    def _split_rows_kernel(
        tok,
        n1,
        n1_pad,
        s0,
        d0,
        s1,
        d1,
        s2,
        d2,
        s3,
        d3,
        s4,
        d4,
        W0: tl.constexpr,
        B0: tl.constexpr,
        W1: tl.constexpr,
        B1: tl.constexpr,
        W2: tl.constexpr,
        B2: tl.constexpr,
        W3: tl.constexpr,
        B3: tl.constexpr,
        W4: tl.constexpr,
        B4: tl.constexpr,
        SCATTER: tl.constexpr,
        PDL: tl.constexpr = False,
    ):
        if PDL:
            # GDP prefill PDL (gdp_pdl.py): wait for the producer first.
            tl.extra.cuda.gdc_wait()
            tl.extra.cuda.gdc_launch_dependents()
        # Program (j, t): row j of the phase order, tensor t. tok[j] is the
        # token's row in the call's order; phase-ordered row p is j for phase 1
        # (j < n1) and n1_pad + (j - n1) for phase 2.
        j = tl.program_id(0)
        t = tl.program_id(1)
        r = tl.load(tok + j).to(tl.int64)
        p = tl.where(j < n1, j, j - n1 + n1_pad).to(tl.int64)
        if SCATTER:
            s_row = p
            d_row = r
        else:
            s_row = r
            d_row = p
        if t == 0:
            _copy_row(s0, d0, s_row, d_row, W0, B0)
        elif t == 1:
            _copy_row(s1, d1, s_row, d_row, W1, B1)
        elif t == 2:
            _copy_row(s2, d2, s_row, d_row, W2, B2)
        elif t == 3:
            _copy_row(s3, d3, s_row, d_row, W3, B3)
        else:
            _copy_row(s4, d4, s_row, d_row, W4, B4)


# Phase 2's first row in the phase-ordered buffers: a multiple of this.
ALIGN_ROWS = 64


def _words(t: torch.Tensor) -> torch.Tensor | None:
    """The rows of `t` as int64 words ([rows, W]), or None when they are not
    whole, 16-byte aligned words of a contiguous tensor."""
    if not t.is_contiguous() or t.dim() == 0 or t.data_ptr() % 16:
        return None
    row = t.numel() // max(t.size(0), 1) * t.element_size()
    if row == 0 or row % 8:
        return None
    return t.view(torch.uint8).view(t.size(0), row).view(torch.int64)


@functools.lru_cache(maxsize=64)
def _launch_meta(widths: tuple[int, ...], pdl: bool) -> dict:
    meta = {}
    for i in range(5):
        w = widths[min(i, len(widths) - 1)]
        meta[f"W{i}"] = w
        meta[f"B{i}"] = min(1024, next_power_of_2(w))
    if pdl:
        meta.update(PDL=True, launch_pdl=True)
    return meta


def _launch(tok, n1, n1_pad, srcs, dsts, scatter, pdl=False):
    args = []
    for i in range(5):
        k = min(i, len(srcs) - 1)
        args += [srcs[k], dsts[k]]
    meta = _launch_meta(tuple(t.size(1) for t in srcs), pdl)
    _split_rows_kernel[(tok.numel(), len(srcs))](
        tok, n1, n1_pad, *args, **meta, SCATTER=scatter, num_warps=4
    )


def padded_n1(n1: int) -> int:
    return round_up(n1, ALIGN_ROWS)


def gather(
    tokens: torch.Tensor,
    n1: int,
    tensors: tuple[torch.Tensor, ...],
    pdl: bool = False,
) -> tuple[torch.Tensor, ...] | None:
    """Copies of `tensors` (same leading dim, contiguous) with rows
    `tokens[:n1]` at [0, n1) and `tokens[n1:]` at [padded_n1(n1), ...),
    in one launch (`pdl`: a PDL launch, gdp_pdl.py); None (nothing launched)
    when an input does not qualify."""
    if not 1 <= len(tensors) <= 5 or tokens.numel() == 0:
        return None
    srcs = [_words(t) for t in tensors]
    if any(w is None for w in srcs):
        return None
    n1p = padded_n1(n1)
    rows = n1p + tokens.numel() - n1
    outs = tuple(t.new_empty((rows, *t.shape[1:])) for t in tensors)
    _launch(tokens, n1, n1p, srcs, [_words(o) for o in outs], False, pdl)
    return outs


def scatter(
    tokens: torch.Tensor,
    n1: int,
    src: torch.Tensor,
    dst: torch.Tensor,
    pdl: bool = False,
) -> bool:
    """dst[tokens[j]] = src[j] (phase 1) and src[padded_n1(n1) + j - n1]
    (phase 2), in one launch; False (nothing launched) when the tensors do not
    qualify."""
    if tokens.numel() == 0:
        return False
    s, d = _words(src), _words(dst)
    if s is None or d is None or s.size(1) != d.size(1):
        return False
    _launch(tokens, n1, padded_n1(n1), [s], [d], True, pdl)
    return True
