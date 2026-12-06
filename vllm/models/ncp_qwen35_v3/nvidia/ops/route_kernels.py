# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The two ends of a MUDD route, each in one kernel.

Here rather than beside the routes in `common` because these are Triton, and
`common` holds what every device shares: the model, its towers and its state.
The kernels a device has live under the device that has them, as the latent
page's do next door.

A route is a router that decides how much of each source goes into each
stream, a mix that carries that out, and a tail that normalizes the result and
adds the residual. The mix is a matmul the library serves well. The other two
are a handful of kernels each, none of which has enough arithmetic to be worth
a launch at the widths a decode step has, and this module is both of them
written as one Triton kernel apiece: `router_weights` and `norm_scale_add`.

A route ends by normalizing its mixed streams, scaling them by a weight it
keeps per stream, and adding the residual it was given. Three elementwise
passes over `[streams, rows, hidden]`, and three kernels, for arithmetic that
needs to read the input once.

The reason to care is what a profile says about the norms: 255 of them in a
decode step, five microseconds each, filling a quarter of a block per streaming
multiprocessor. At that size a norm costs what it costs because it is a kernel,
not because of its arithmetic, and the two elementwise kernels behind it are the
same. Sixty-four of those norms end a route.

`F.rms_norm` cannot absorb the scale, because its weight must have the shape of
the axis it normalizes and this weight has one row per stream. So the three are
written here as one program per row and stream, with the residual's strides as
arguments: the self route adds one row to all four of its streams, the cross
route adds a row per stream, and a stride of zero is what tells them apart --
including when the residual is an expanded view, which the last layer of a
tower hands over.

Against the same arithmetic as three library calls, at a hidden size of 4096
and four streams, in microseconds:

    rows        1     8    32   128   1024   4096
    library  5.71  7.23  7.86 12.87  88.08 329.43
    fused    1.83  2.00  2.19  3.44  25.35  93.59

The two differ by up to 0.7% of the largest element, which is the library
form's rounding: it returns to bfloat16 between the norm, the scale and the
add, where this keeps the row in float32 until it is stored. The fused value is
the closer of the two to the arithmetic both are approximating.

Public functions

`norm_scale_add(x, weight, residual, eps)` is a route's tail. Interface: `x` is
`[streams, rows, hidden]`, `weight` is `[streams, hidden]`, `residual` is either
`[rows, hidden]` or `[streams, rows, hidden]` -- an expanded view of the first
in the second's place costs nothing, because the residual is read through its
strides; returns `[streams, rows, hidden]`. Principle: one pass over the input,
and float32 from the load to the store.

`router_weights(x, norm_weight, w1, w2, static, eps)` is a whole router.
Interface: `x` is `[rows, hidden]`, the two projections are a `Linear` weight
each, `static` is `[streams, sources]` and gives the shape of the answer;
returns `[rows, streams, sources]` summing to one over the sources. Principle:
everything after the norm is twenty numbers wide, so one program holds all of
it, and the sum of squares shares the pass the first projection makes.

`FUSED_ROUTER_ROWS` is the row count above which the caller uses the library's
kernels instead, because one program per row re-reads the router's first weight
for every row where a matmul reads it once.

`norm_and_mix(sources, weights, norm_weight, eps)` is a route's middle. It
normalizes the stack of sources and mixes them into the streams in three passes
over them, where the library's norm and batched matmul take four; the detail is
in its own docstring, including what it measures against the floor those three
passes imply. It wins at every width from one row to four thousand, so there is
no choice of form here.

Usage

    weights = (
        router_weights(current, norm_weight, w1, w2, static, eps)
        if current.shape[0] < FUSED_ROUTER_ROWS
        else library_router(current, norm_weight, w1, w2, static, eps)
    )
    streams = norm_scale_add(
        norm_and_mix(sources, weights, source_norm, eps), post_norm, current, eps
    )
"""

import torch
import triton
import triton.language as tl

__all__ = [
    "FUSED_ROUTER_ROWS",
    "norm_and_mix",
    "norm_scale_add",
    "router_weights",
]


@triton.jit
def _norm_scale_add_kernel(
    out_ptr,
    x_ptr,
    weight_ptr,
    res_ptr,
    out_row,
    out_stream,
    x_row,
    x_stream,
    res_row,
    res_stream,
    eps,
    hidden: tl.constexpr,
    streams: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // streams
    stream = pid % streams
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    x = tl.load(
        x_ptr + row * x_row + stream * x_stream + offs, mask=mask, other=0.0
    ).to(tl.float32)
    inv = 1.0 / tl.sqrt(tl.sum(x * x) / hidden + eps)
    weight = tl.load(
        weight_ptr + stream * hidden + offs, mask=mask, other=0.0
    ).to(tl.float32)
    res = tl.load(
        res_ptr + row * res_row + stream * res_stream + offs,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    value = x * inv * weight + res
    tl.store(
        out_ptr + row * out_row + stream * out_stream + offs,
        value.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def norm_scale_add(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    eps: float,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """`residual + rms_norm(x) * weight`, with one weight row per stream.

    `x` is `[streams, rows, hidden]`, `weight` is `[streams, hidden]`, and
    `residual` is either `[rows, hidden]` or `[streams, rows, hidden]`; an
    expanded view of the first shape in the second's place is read through its
    strides and costs nothing.

    The streams are the outermost axis so that one of them is a contiguous
    block of rows: every consumer of a stream hands it to a matmul, and a
    matmul over a strided view of one stream in four either copies it or runs
    at the pace of the stride. Normalizing three of them together is 2.8 times
    faster this way round.

    `out` is where to write, through its strides, so it can be a slice of
    something wider: a tower hands this one source of its bank, and the
    layer's output is then already where the next route reads it from, with no
    stack to gather it. The bank is laid out with the sources outermost so that
    one source is a contiguous block of rows, which is what the router wants;
    laid out the other way round, with the sources innermost, the router's own
    copy ate everything the stack had saved.
    """
    streams, rows, hidden = x.shape
    if weight.shape != (streams, hidden):
        raise ValueError(
            f"a weight of {tuple(weight.shape)} does not fit "
            f"{streams} streams of {hidden}"
        )
    if residual.dim() == 2:
        res_row, res_stream = residual.stride(0), 0
    else:
        res_row, res_stream = residual.stride(1), residual.stride(0)
    if out is None:
        out = torch.empty_like(x)
    elif not torch.compiler.is_compiling() and out.shape != x.shape:
        # Not while a compiler is tracing. Comparing two shapes asks Python to
        # decide a boolean over the rows, which are a symbol there, and the
        # shape environment settles such a question by pinning the symbol to
        # the number it happens to hold -- the whole tower was then compiled
        # for one batch size, and said so: "you marked it dynamic but your
        # code specialized it to be a constant (140)", with this line named.
        raise ValueError(
            f"an output of {tuple(out.shape)} does not hold {tuple(x.shape)}"
        )
    if out.stride(-1) != 1:
        raise ValueError("the hidden axis of the output must be contiguous")
    _norm_scale_add_kernel[(rows * streams,)](
        out,
        x,
        weight.contiguous(),
        residual,
        out.stride(1),
        out.stride(0),
        x.stride(1),
        x.stride(0),
        res_row,
        res_stream,
        eps,
        hidden=hidden,
        streams=streams,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=8,
    )
    return out


# Above this many rows the library's five kernels beat one program per row,
# because a program re-reads the router's first weight and a matmul reads it
# once. At four streams of five sources: 17.6 microseconds against 20.8 at 384
# rows, 21.7 against 20.7 at 512, 31.3 against 23.0 at 768.
FUSED_ROUTER_ROWS = 384


@triton.jit
def _router_kernel(
    out_ptr,
    x_ptr,
    norm_ptr,
    w1_ptr,
    w2_ptr,
    static_ptr,
    eps,
    hidden: tl.constexpr,
    width: tl.constexpr,
    streams: tl.constexpr,
    sources: tl.constexpr,
    WIDTH: tl.constexpr,
    STREAMS: tl.constexpr,
    SOURCES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    wide = tl.arange(0, WIDTH)
    wide_mask = wide < width
    acc = tl.zeros([WIDTH], dtype=tl.float32)
    squares = tl.zeros([1], dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < hidden
        x = tl.load(x_ptr + row * hidden + offs, mask=mask, other=0.0)
        x = x.to(tl.float32)
        squares += tl.sum(x * x)
        scaled = x * tl.load(norm_ptr + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        rows_of_w1 = tl.load(
            w1_ptr + wide[:, None] * hidden + offs[None, :],
            mask=wide_mask[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(rows_of_w1 * scaled[None, :], axis=1)
    # The norm's scale is one number for the whole row, so it waits until after
    # the projection rather than making a pass of its own over the row.
    inner = acc * (1.0 / tl.sqrt(tl.sum(squares) / hidden + eps))
    gelu = inner * 0.5 * (1.0 + tl.math.erf(inner * 0.70710678118654752))

    stream = tl.arange(0, STREAMS)
    source = tl.arange(0, SOURCES)
    flat = stream[:, None] * sources + source[None, :]
    live = (stream[:, None] < streams) & (source[None, :] < sources)
    w2 = tl.load(
        w2_ptr + flat[:, :, None] * width + wide[None, None, :],
        mask=live[:, :, None] & wide_mask[None, None, :],
        other=0.0,
    ).to(tl.float32)
    static = tl.load(static_ptr + flat, mask=live, other=0.0).to(tl.float32)
    logits = tl.sum(w2 * gelu[None, None, :], axis=2) + static
    logits = tl.where(live, logits, float("-inf"))
    exponent = tl.exp(logits - tl.max(logits, axis=1)[:, None])
    weights = exponent / tl.sum(exponent, axis=1)[:, None]
    tl.store(
        out_ptr + row * streams * sources + flat,
        weights.to(out_ptr.dtype.element_ty),
        mask=live,
    )


def router_weights(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    static: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """A whole router in one program per row.

    A norm, a projection down to `streams * sources` -- twenty numbers at most
    -- a gelu, a projection of those onto themselves, a bias and a softmax per
    stream. As library calls the two projections fill 0.01 blocks per streaming
    multiprocessor and the reduction behind the first is 1.8 microseconds of
    launch; everything after the norm is twenty wide, so all of it fits in one
    program's registers, and the sum of squares shares the single pass the
    first projection makes over the row.

    At four streams of five sources and 4096 hidden, in microseconds, against
    the same arithmetic as five library calls:

        rows         1     8    32   128
        written  14.15 17.91 18.13 17.42
        fused    10.62  8.10  8.07  8.62

    Above `FUSED_ROUTER_ROWS` rows the caller keeps the library's kernels.
    """
    rows, hidden = x.shape
    streams, sources = static.shape
    width = w1.shape[0]
    if width != streams * sources:
        raise ValueError(
            f"a router of {width} outputs does not fit {streams} streams of "
            f"{sources} sources"
        )
    out = torch.empty((rows, streams, sources), dtype=x.dtype, device=x.device)
    _router_kernel[(rows,)](
        out,
        x.contiguous(),
        norm_weight,
        w1,
        w2,
        static,
        eps,
        hidden=hidden,
        width=width,
        streams=streams,
        sources=sources,
        WIDTH=triton.next_power_of_2(width),
        STREAMS=triton.next_power_of_2(streams),
        SOURCES=triton.next_power_of_2(sources),
        BLOCK=1024,
        num_warps=8,
    )
    return out

@triton.jit
def _scales_kernel(
    out_ptr,
    x_ptr,
    row_stride,
    source_stride,
    eps,
    hidden: tl.constexpr,
    sources: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid // sources
    source = pid % sources
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    x = tl.load(
        x_ptr + row * row_stride + source * source_stride + offs,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    tl.store(out_ptr + pid, 1.0 / tl.sqrt(tl.sum(x * x) / hidden + eps))


@triton.jit
def _mix_kernel(
    out_ptr,
    x_ptr,
    scale_ptr,
    weight_ptr,
    norm_ptr,
    row_stride,
    source_stride,
    out_row,
    out_stream,
    hidden: tl.constexpr,
    sources: tl.constexpr,
    streams: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < hidden
    gamma = tl.load(norm_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    stream = tl.arange(0, streams)
    total = tl.zeros([streams, BLOCK], dtype=tl.float32)
    for source in range(sources):
        value = tl.load(
            x_ptr + row * row_stride + source * source_stride + offs,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        scale = tl.load(scale_ptr + row * sources + source)
        share = tl.load(
            weight_ptr + (row * streams + stream) * sources + source
        ).to(tl.float32)
        total += share[:, None] * (value * scale * gamma)[None, :]
    tl.store(
        out_ptr
        + row * out_row
        + stream[:, None] * out_stream
        + offs[None, :],
        total.to(out_ptr.dtype.element_ty),
        mask=mask[None, :],
    )


def norm_and_mix(
    sources: torch.Tensor,
    weights: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """A route's middle: the sources normalized, then mixed into the streams.

    Interface: `sources` is `[rows, count, hidden]`, `weights` is
    `[rows, streams, count]` and sums to one over its last axis, `norm_weight`
    is `[hidden]`; returns `[streams, rows, hidden]`. Principle: three passes,
    which is what the arithmetic needs -- one to find each source's scale, then
    one read of the sources and one write of the streams, with the scale and
    the norm's weight folded into the sum. The library's form is four, and its
    mix is a batch of `rows` matmuls of four by five by four thousand, a shape
    it has no kernel for.

    Against that form, in microseconds at five sources and 4096 hidden, with
    the bandwidth floor of the three passes beside it:

        rows        1     8    32   128   1024   4096
        library  6.97  9.54 11.20 25.39 195.10 748.24
        fused    3.89  4.14  4.47  6.42  42.62 172.77
        floor    0.03  0.27  1.10  4.38  35.06 140.23

    At two sources the library reaches for a float32 kernel and the gap is
    wider: 319.89 against 19.29 at 1024 rows, where the floor is 20.03.
    """
    rows, count, hidden = sources.shape
    streams = weights.shape[1]
    if weights.shape[2] != count:
        raise ValueError(
            f"{weights.shape[2]} weights per stream do not mix {count} sources"
        )
    # Read through its strides rather than made contiguous: a caller's sources
    # are often a slice along the source axis of a wider bank, and copying them
    # together would cost the pass this kernel exists to save.
    if sources.stride(2) != 1:
        raise ValueError("the hidden axis of the sources must be contiguous")
    row_stride, source_stride = sources.stride(0), sources.stride(1)
    scales = torch.empty(
        (rows, count), dtype=torch.float32, device=sources.device
    )
    _scales_kernel[(rows * count,)](
        scales,
        sources,
        row_stride,
        source_stride,
        eps,
        hidden=hidden,
        sources=count,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=8,
    )
    out = torch.empty(
        (streams, rows, hidden), dtype=sources.dtype, device=sources.device
    )
    block = min(1024, triton.next_power_of_2(hidden))
    _mix_kernel[(rows, triton.cdiv(hidden, block))](
        out,
        sources,
        scales,
        weights.contiguous(),
        norm_weight,
        row_stride,
        source_stride,
        out.stride(1),
        out.stride(0),
        hidden=hidden,
        sources=count,
        streams=streams,
        BLOCK=block,
        num_warps=8,
    )
    return out
