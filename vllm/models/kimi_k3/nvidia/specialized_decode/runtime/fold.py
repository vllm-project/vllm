# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Latent MoE folded over the TP group (hybrid step, VLLM_K31_HYB_FOLD, default on).

The routed latent down/up projections are replicated on every TP rank. Folded, TP
rank k owns latent columns [k * P, (k + 1) * P) (P = latent / tp): it computes that
slice of the down projection for every group row, MegaMoE gathers a token's P-column
slices from the group's ranks when it dispatches and returns each rank its slice of
the combined output, and rank k projects its slice back up as a K-slice partial of
the hidden output that the TP all-reduce sums.

The latent RMSNorm needs each row's sum of squares over all latent columns. This
module computes a slice's partial sums and the normalized slice; the arithmetic
follows the stock RMSNorm kernel (FP32 squares and sums, rsqrtf, x * r * w in FP32,
one BF16 rounding), with the row sum taken over the tp partials.
"""

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _sumsq_kernel(y_ptr, out_ptr, stride, P: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    x = tl.load(y_ptr + row * stride + cols, mask=cols < P, other=0.0).to(tl.float32)
    tl.store(out_ptr + row, tl.sum(x * x, axis=0))


@triton.jit
def _norm_kernel(
    y_ptr,
    sumsq_ptr,
    w_ptr,
    out_ptr,
    stride,
    hidden,
    eps,
    P: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < P
    x = tl.load(y_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    r = libdevice.rsqrt(libdevice.div_rn(tl.load(sumsq_ptr + row), hidden) + eps)
    tl.store(out_ptr + row * P + cols, (x * r * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _norm_tags_kernel(
    y_ptr,
    words_ptr,
    epoch_ptr,
    w_ptr,
    out_ptr,
    stride,
    hidden,
    eps,
    P: tl.constexpr,
    BLOCK: tl.constexpr,
    TP: tl.constexpr,
):
    # Each tp rank's partial sum of squares of this row arrives as one 8-byte word
    # (epoch low 32 bits << 32 | FP32 bits), stored with a single 8-byte store, so
    # the tag and the value are read together (single-copy atomic aligned access).
    row = tl.program_id(0)
    tag = tl.load(epoch_ptr) & 0xFFFFFFFF
    s = 0.0
    for k in tl.static_range(TP):
        word = tl.load(words_ptr + row * TP + k, volatile=True)
        while ((word >> 32) & 0xFFFFFFFF) != tag:
            word = tl.load(words_ptr + row * TP + k, volatile=True)
        v = (word & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
        s = v if k == 0 else s + v
    cols = tl.arange(0, BLOCK)
    mask = cols < P
    x = tl.load(y_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    r = libdevice.rsqrt(libdevice.div_rn(s, hidden) + eps)
    tl.store(out_ptr + row * P + cols, (x * r * w).to(tl.bfloat16), mask=mask)


@triton.jit
def _poll8(ptr, tag):
    # Each aligned int64 carries both the epoch and the sum. Issue all eight
    # independent loads without a per-rank branch. Discard the entire sample
    # on any tag mismatch. Add in TP rank order, exactly as the serial path.
    valid = tag == tag
    s = 0.0
    for k in tl.static_range(8):
        word = tl.load(ptr + k, volatile=True)
        valid = valid & (((word >> 32) & 0xFFFFFFFF) == tag)
        v = (word & 0xFFFFFFFF).to(tl.uint32).to(tl.float32, bitcast=True)
        s = v if k == 0 else s + v
    return valid, s


@triton.jit
def _norm_poll8_kernel(
    y_ptr,
    words_ptr,
    epoch_ptr,
    w_ptr,
    out_ptr,
    stride,
    hidden,
    eps,
    P: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    tag = tl.load(epoch_ptr) & 0xFFFFFFFF
    base = words_ptr + row * 8
    valid, s = _poll8(base, tag)
    while valid == 0:
        valid, s = _poll8(base, tag)
    cols = tl.arange(0, BLOCK)
    mask = cols < P
    x = tl.load(y_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    r = libdevice.rsqrt(libdevice.div_rn(s, hidden) + eps)
    tl.store(out_ptr + row * P + cols, (x * r * w).to(tl.bfloat16), mask=mask)


def partial_sumsq(y):
    """Each row's FP32 sum of squares over its P columns: y [G, P] BF16 -> [G]."""
    import torch

    out = torch.empty(y.shape[0], device=y.device, dtype=torch.float32)
    p = y.shape[1]
    _sumsq_kernel[(y.shape[0],)](
        y, out, y.stride(0), P=p, BLOCK=triton.next_power_of_2(p)
    )
    return out


def norm_slice(y, sumsq, weight, eps, hidden):
    """RMSNorm of a latent column slice: y [G, P] BF16, sumsq [G] FP32 (over all
    `hidden` latent columns), weight [P] -> BF16 [G, P]."""
    import torch

    g, p = y.shape
    out = torch.empty(g, p, device=y.device, dtype=torch.bfloat16)
    _norm_kernel[(g,)](
        y,
        sumsq,
        weight,
        out,
        y.stride(0),
        float(hidden),
        eps,
        P=p,
        BLOCK=triton.next_power_of_2(p),
    )
    return out


def norm_slice_tags(y, words, epoch, weight, eps, hidden, tp, *, poll8=False, logical_batch=None):
    """`norm_slice` with the row sums of squares read from MegaMoE's tagged words
    (`words` int64 [rows * tp], row j rank k at j * tp + k; `epoch` int64 [1]): it
    waits for this launch's tag and adds the tp partials in rank order (FP32)."""
    import torch

    g, p = y.shape
    out = torch.empty(g, p, device=y.device, dtype=torch.bfloat16)
    # Only the folded hybrid TP8 graph can opt into the grouped read.
    # Each load contains its own payload. The up-projection's TP all-reduce
    # follows consumption on every peer before the mailbox can be reused.
    if (
        poll8
        and (p, tp, hidden) == (448, 8, 3584)
        and (
            (logical_batch is None and g == 48)
            or (logical_batch, g)
            in (
                (1, 8),
                (2, 16),
                (3, 24),
                (4, 24),
                (5, 32),
                (6, 40),
                (7, 48),
                (8, 48),
                (9, 56),
                (10, 64),
                (11, 72),
                (12, 72),
                (13, 80),
                (14, 88),
                (15, 96),
                (16, 96),
            )
            or (
                logical_batch in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)
                and g == logical_batch * 8
            )
        )
        and y.is_cuda
        and y.device == weight.device == words.device == epoch.device
        and y.dtype == weight.dtype == torch.bfloat16
        and y.is_contiguous()
        and weight.is_contiguous()
        and weight.numel() == p
        and words.dtype == epoch.dtype == torch.int64
        and words.is_contiguous()
        and words.numel() >= g * tp
        and epoch.numel() == 1
        and words.data_ptr() % 8 == epoch.data_ptr() % 8 == 0
    ):
        from vllm.v1.worker.gpu import k31_ab

        if logical_batch is None:
            k31_ab.note("ax17_ntag_t48")
        _norm_poll8_kernel[(g,)](
            y,
            words,
            epoch,
            weight,
            out,
            y.stride(0),
            float(hidden),
            eps,
            P=p,
            BLOCK=512,
            num_warps=1,
        )
        return out
    _norm_tags_kernel[(g,)](
        y,
        words,
        epoch,
        weight,
        out,
        y.stride(0),
        float(hidden),
        eps,
        P=p,
        BLOCK=triton.next_power_of_2(p),
        TP=tp,
    )
    return out
