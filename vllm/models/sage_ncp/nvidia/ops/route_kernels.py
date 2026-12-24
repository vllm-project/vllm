# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton kernels for MUDD routing, stream mixing, and residual norms.

Purpose and Design
------------------
MUDD layers execute per-token routers, normalize and mix source banks into
active streams, normalize and scale those streams onto a residual, and apply
residual RMS norms around attention, MLP, and encoder-concept fusion. Running
these steps as separate library kernels materializes intermediate
``[streams, rows, hidden]`` buffers in HBM, copies retained layer outputs via
``torch.stack``, and under-occupies SMs on small-batch decode routers. This
module fuses those operations in register-level float32 Triton kernels with
multi-SM split-K decode routing, packed per-layer multi-route execution, and
zero-copy multi-pointer intra-tower stream mixing.

Public Constants and Functions
------------------------------
- ``FUSED_ROUTER_ROWS``: Row threshold below which ``router_weights`` runs the
  fused Triton router rather than cuBLAS ``W1`` + ``router_tail``.
- ``PACKED_ROUTER_ROWS``: Row threshold below which ``packed_router_weights``
  uses multi-SM split-K Triton routing rather than cuBLAS ``W1`` + tail.
- ``STREAM_MIX_ROWS``: Row threshold at or below which stream mixing dispatches
  one CTA per ``(row, stream)`` to maximize SM occupancy on decode; above it
  (for 3- or 4-stream routes), one register-tight CTA per row mixes all active
  streams in a single pass over the sources.
- ``router_weights(x, norm_weight, w1, w2, static, eps) -> torch.Tensor``:
  Fused single-route router (split-K across SMs on small batches).
- ``router_tail(projected, w2, static, inv_rms=None) -> torch.Tensor``:
  Fused ``GELU + W2 + static + softmax`` kernel following a ``W1`` projection.
- ``packed_router_weights(x, w1_packed, w2_packed, static_packed, raw_scale, num_routes, total_out, spec, eps0, eps1, eps2) -> torch.Tensor``:
  Executes all ``1..3`` MUDD routers of an NCP layer from one ``x`` read.
- ``source_scales(sources, eps) -> torch.Tensor``:
  Computes ``rsqrt(mean(x^2) + eps)`` in float32 for ``sources [rows, count, hidden]``.
- ``mix_norm_scale_add(sources, weights, source_norm, post_norm, residual, source_eps, post_eps, scales=None, bias=None) -> torch.Tensor``:
  Fuses source normalization, weighted mixing, stream RMS normalization,
  per-stream scaling, residual addition, and optional broadcast stream ``bias``.
- ``self_mix_norm_scale_add(s0, s1, sc0, sc1, weights, source_norm, post_norm, post_eps, s2=None, s3=None, s4=None, sc2=None, sc3=None, sc4=None) -> torch.Tensor``:
  Mixes ``2..5`` retained intra-tower source tensors directly from their individual
  pointers and precomputed RMS scales without ``torch.stack`` copies or separate
  residual reloads (reusing the final source ``raw`` in registers as residual).
- ``norm_scale_add(x, weight, residual, eps, out=None) -> torch.Tensor``:
  Computes ``residual + rms_norm(x, eps) * weight`` for ``x [streams, rows, hidden]``.
- ``norm_scale_add_with_scale(x, weight, residual, norm_eps, scale_eps) -> tuple[torch.Tensor, torch.Tensor]``:
  Computes ``raw = residual + rms_norm(x, norm_eps) * weight`` and its float32
  MUDD source scale ``rsqrt(mean(raw^2) + scale_eps)`` in one kernel pass.
- ``norm_add_norm(x, norm1_weight, residual, norm2_weight, eps) -> tuple[torch.Tensor, torch.Tensor]``:
  Computes ``hidden = residual + rms_norm(x, norm1_weight, eps)`` and
  ``normed = rms_norm(hidden, norm2_weight, eps)`` in one kernel pass.
- ``concept_fusion(encoded, enc_weight, concept, rep_weight, alpha, eps) -> torch.Tensor``:
  Computes ``rms_norm(encoded, enc_weight, eps) + alpha * rms_norm(concept, rep_weight, eps)``
  in one kernel pass for decoder input construction.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

__all__ = [
    "FUSED_ROUTER_ROWS",
    "PACKED_ROUTER_ROWS",
    "STREAM_MIX_ROWS",
    "concept_fusion",
    "mix_norm_scale_add",
    "norm_add_norm",
    "norm_scale_add",
    "norm_scale_add_with_scale",
    "packed_router_weights",
    "router_tail",
    "router_weights",
    "self_mix_norm_scale_add",
    "source_scales",
]

FUSED_ROUTER_ROWS = 256
PACKED_ROUTER_ROWS = 128
STREAM_MIX_ROWS = 128


def _router_splits(rows: int, hidden: int) -> int:
    if hidden < 512 or rows > 64:
        return 1
    if rows <= 2:
        return 16
    if rows <= 8:
        return 8
    if rows <= 32:
        return 4
    return 2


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
    pid = tl.program_id(0).to(tl.int64)
    row = pid // streams
    stream = pid % streams
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    x = tl.load(
        x_ptr + row * x_row + stream * x_stream + offs, mask=mask, other=0.0
    ).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x) / hidden + eps)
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
    streams, rows, hidden = x.shape
    if weight.shape != (streams, hidden):
        raise ValueError(
            f"weight shape {tuple(weight.shape)} does not match ({streams}, {hidden})"
        )
    if residual.dim() == 2:
        res_row, res_stream = residual.stride(0), 0
    else:
        res_row, res_stream = residual.stride(1), residual.stride(0)
    if out is None:
        out = torch.empty_like(x)
    elif not torch.compiler.is_compiling() and out.shape != x.shape:
        raise ValueError(
            f"output shape {tuple(out.shape)} does not match {tuple(x.shape)}"
        )
    if out.stride(-1) != 1:
        raise ValueError("output hidden dimension must be contiguous")
    if rows == 0:
        return out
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


@triton.jit
def _norm_scale_add_with_scale_kernel(
    out_ptr,
    scale_ptr,
    x_ptr,
    weight_ptr,
    res_ptr,
    x_row,
    res_row,
    norm_eps,
    scale_eps,
    hidden: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    x = tl.load(x_ptr + row * x_row + offs, mask=mask, other=0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x) / hidden + norm_eps)
    weight = tl.load(weight_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * res_row + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    out_val = (x * inv * weight + res).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * hidden + offs, out_val, mask=mask)
    out_f = out_val.to(tl.float32)
    tl.store(scale_ptr + row, tl.rsqrt(tl.sum(out_f * out_f) / hidden + scale_eps))


def norm_scale_add_with_scale(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    norm_eps: float,
    scale_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, hidden = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()
    if residual.stride(-1) != 1:
        residual = residual.contiguous()
    out = torch.empty((rows, hidden), dtype=x.dtype, device=x.device)
    scale = torch.empty((rows,), dtype=torch.float32, device=x.device)
    _norm_scale_add_with_scale_kernel[(rows,)](
        out,
        scale,
        x,
        weight,
        residual,
        x.stride(0),
        residual.stride(0),
        norm_eps,
        scale_eps,
        hidden=hidden,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=8,
    )
    return out, scale


@triton.jit
def _norm_add_norm_kernel(
    hidden_out_ptr,
    normed_out_ptr,
    x_ptr,
    w1_ptr,
    res_ptr,
    w2_ptr,
    x_row,
    res_row,
    eps,
    hidden: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    x = tl.load(x_ptr + row * x_row + offs, mask=mask, other=0.0).to(tl.float32)
    inv1 = tl.rsqrt(tl.sum(x * x) / hidden + eps)
    w1 = tl.load(w1_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * res_row + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    summed = (x * inv1 * w1 + res).to(hidden_out_ptr.dtype.element_ty)
    tl.store(hidden_out_ptr + row * hidden + offs, summed, mask=mask)
    h = summed.to(tl.float32)
    inv2 = tl.rsqrt(tl.sum(h * h) / hidden + eps)
    w2 = tl.load(w2_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    normed = (h * inv2 * w2).to(normed_out_ptr.dtype.element_ty)
    tl.store(normed_out_ptr + row * hidden + offs, normed, mask=mask)


def norm_add_norm(
    x: torch.Tensor,
    norm1_weight: torch.Tensor,
    residual: torch.Tensor,
    norm2_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, hidden = x.shape
    if x.stride(-1) != 1 or residual.stride(-1) != 1:
        raise ValueError("hidden dimension must be contiguous")
    hidden_out = torch.empty((rows, hidden), dtype=x.dtype, device=x.device)
    normed_out = torch.empty((rows, hidden), dtype=x.dtype, device=x.device)
    _norm_add_norm_kernel[(rows,)](
        hidden_out,
        normed_out,
        x,
        norm1_weight,
        residual,
        norm2_weight,
        x.stride(0),
        residual.stride(0),
        eps,
        hidden=hidden,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=8,
    )
    return hidden_out, normed_out


@triton.jit
def _concept_fusion_kernel(
    out_ptr,
    enc_ptr,
    enc_w_ptr,
    con_ptr,
    con_w_ptr,
    alpha_ptr,
    enc_row,
    con_row,
    eps,
    hidden: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    enc = tl.load(enc_ptr + row * enc_row + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    inv_enc = tl.rsqrt(tl.sum(enc * enc) / hidden + eps)
    enc_w = tl.load(enc_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    enc_normed = (enc * inv_enc * enc_w).to(out_ptr.dtype.element_ty).to(tl.float32)

    con = tl.load(con_ptr + row * con_row + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    inv_con = tl.rsqrt(tl.sum(con * con) / hidden + eps)
    con_w = tl.load(con_w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    con_normed = (con * inv_con * con_w).to(out_ptr.dtype.element_ty).to(tl.float32)

    alpha = tl.load(alpha_ptr).to(tl.float32)
    fused = enc_normed + alpha * con_normed
    tl.store(
        out_ptr + row * hidden + offs,
        fused.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def concept_fusion(
    encoded: torch.Tensor,
    enc_weight: torch.Tensor,
    concept: torch.Tensor,
    rep_weight: torch.Tensor,
    alpha: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    rows, hidden = encoded.shape
    if encoded.stride(-1) != 1 or concept.stride(-1) != 1:
        raise ValueError("hidden dimension must be contiguous")
    out = torch.empty((rows, hidden), dtype=encoded.dtype, device=encoded.device)
    _concept_fusion_kernel[(rows,)](
        out,
        encoded,
        enc_weight,
        concept,
        rep_weight,
        alpha,
        encoded.stride(0),
        concept.stride(0),
        eps,
        hidden=hidden,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=8,
    )
    return out


@triton.jit
def _router_kernel(
    out_ptr,
    x_ptr,
    norm_ptr,
    w1_ptr,
    w2_ptr,
    static_ptr,
    x_row,
    eps,
    HAS_NORM: tl.constexpr,
    hidden: tl.constexpr,
    width: tl.constexpr,
    streams: tl.constexpr,
    sources: tl.constexpr,
    WIDTH: tl.constexpr,
    STREAMS: tl.constexpr,
    SOURCES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    wide = tl.arange(0, WIDTH)
    wide_mask = wide < width
    acc = tl.zeros([WIDTH], dtype=tl.float32)
    squares = tl.zeros([1], dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        mask = offs < hidden
        x = tl.load(x_ptr + row * x_row + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        squares += tl.sum(x * x)
        if HAS_NORM:
            scaled = x * tl.load(norm_ptr + offs, mask=mask, other=0.0).to(
                tl.float32
            )
        else:
            scaled = x
        rows_of_w1 = tl.load(
            w1_ptr + wide[:, None] * hidden + offs[None, :],
            mask=wide_mask[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(rows_of_w1 * scaled[None, :], axis=1)
    inner = acc * tl.rsqrt(tl.sum(squares) / hidden + eps)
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


@triton.jit
def _router_splitk_stage1(
    partial_ptr,
    x_ptr,
    norm_ptr,
    w1_ptr,
    x_row,
    HAS_NORM: tl.constexpr,
    hidden: tl.constexpr,
    width: tl.constexpr,
    SPLITS: tl.constexpr,
    SPAN: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    split = tl.program_id(1)
    wide = tl.arange(0, WIDTH)
    wide_mask = wide < width
    acc = tl.zeros([WIDTH], dtype=tl.float32)
    sq = tl.zeros([1], dtype=tl.float32)
    base_k = split * SPAN
    for offset in range(0, SPAN, BLOCK):
        offs = base_k + offset + tl.arange(0, BLOCK)
        mask = offs < hidden
        x = tl.load(x_ptr + row * x_row + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        sq += tl.sum(x * x)
        if HAS_NORM:
            scaled = x * tl.load(norm_ptr + offs, mask=mask, other=0.0).to(
                tl.float32
            )
        else:
            scaled = x
        rows_of_w1 = tl.load(
            w1_ptr + wide[:, None] * hidden + offs[None, :],
            mask=wide_mask[:, None] & mask[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(rows_of_w1 * scaled[None, :], axis=1)
    out = partial_ptr + (row * SPLITS + split) * PARTIAL_STRIDE
    tl.store(out + wide, acc, mask=wide_mask)
    tl.store(out + width + tl.arange(0, 1), sq)


@triton.jit
def _router_splitk_stage2(
    out_ptr,
    partial_ptr,
    w2_ptr,
    static_ptr,
    eps,
    hidden: tl.constexpr,
    width: tl.constexpr,
    streams: tl.constexpr,
    sources: tl.constexpr,
    SPLITS: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr,
    WIDTH: tl.constexpr,
    STREAMS: tl.constexpr,
    SOURCES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s = tl.arange(0, SPLITS)
    wide = tl.arange(0, WIDTH)
    wide_mask = wide < width
    base = partial_ptr + (row * SPLITS + s[:, None]) * PARTIAL_STRIDE
    acc = tl.sum(
        tl.load(base + wide[None, :], mask=wide_mask[None, :], other=0.0),
        axis=0,
    )
    squares = tl.sum(
        tl.load(partial_ptr + (row * SPLITS + s) * PARTIAL_STRIDE + width),
        axis=0,
    )
    inner = acc * tl.rsqrt(squares / hidden + eps)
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
    norm_weight: torch.Tensor | None,
    w1: torch.Tensor,
    w2: torch.Tensor,
    static: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    rows, hidden = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()
    streams, sources = static.shape
    width = w1.shape[0]
    if w2.shape != (streams * sources, width):
        raise ValueError(
            f"router w2 shape {tuple(w2.shape)} does not match "
            f"({streams * sources}, {width})"
        )
    out = torch.empty((rows, streams, sources), dtype=x.dtype, device=x.device)
    if rows == 0:
        return out
    has_norm = norm_weight is not None
    norm_arg = norm_weight if has_norm else x
    splits = _router_splits(rows, hidden)
    w_block = triton.next_power_of_2(width)
    s_block = triton.next_power_of_2(streams)
    c_block = triton.next_power_of_2(sources)
    if splits > 1:
        span = triton.next_power_of_2(triton.cdiv(hidden, splits))
        block = min(1024, span)
        warps = 4 if block <= 512 else 8
        partial_stride = width + 1
        partials = torch.empty(
            (rows * splits, partial_stride), dtype=torch.float32, device=x.device
        )
        _router_splitk_stage1[(rows, splits)](
            partials,
            x,
            norm_arg,
            w1,
            x.stride(0),
            HAS_NORM=has_norm,
            hidden=hidden,
            width=width,
            SPLITS=splits,
            SPAN=span,
            PARTIAL_STRIDE=partial_stride,
            WIDTH=w_block,
            BLOCK=block,
            num_warps=warps,
        )
        _router_splitk_stage2[(rows,)](
            out,
            partials,
            w2,
            static,
            eps,
            hidden=hidden,
            width=width,
            streams=streams,
            sources=sources,
            SPLITS=splits,
            PARTIAL_STRIDE=partial_stride,
            WIDTH=w_block,
            STREAMS=s_block,
            SOURCES=c_block,
            num_warps=4,
        )
        return out

    block = min(1024, triton.next_power_of_2(hidden))
    warps = 8 if (rows <= 128 and block >= 512) else 4
    _router_kernel[(rows,)](
        out,
        x,
        norm_arg,
        w1,
        w2,
        static,
        x.stride(0),
        eps,
        HAS_NORM=has_norm,
        hidden=hidden,
        width=width,
        streams=streams,
        sources=sources,
        WIDTH=w_block,
        STREAMS=s_block,
        SOURCES=c_block,
        BLOCK=block,
        num_warps=warps,
    )
    return out


@triton.jit
def _router_tail_kernel(
    out_ptr,
    proj_ptr,
    scale_ptr,
    w2_ptr,
    static_ptr,
    proj_row,
    HAS_SCALE: tl.constexpr,
    width: tl.constexpr,
    streams: tl.constexpr,
    sources: tl.constexpr,
    WIDTH: tl.constexpr,
    STREAMS: tl.constexpr,
    SOURCES: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    wide = tl.arange(0, WIDTH)
    wide_mask = wide < width
    inner = tl.load(
        proj_ptr + row * proj_row + wide, mask=wide_mask, other=0.0
    ).to(tl.float32)
    if HAS_SCALE:
        inner = inner * tl.load(scale_ptr + row).to(tl.float32)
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


def router_tail(
    projected: torch.Tensor,
    w2: torch.Tensor,
    static: torch.Tensor,
    inv_rms: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, width = projected.shape
    streams, sources = static.shape
    out = torch.empty(
        (rows, streams, sources), dtype=projected.dtype, device=projected.device
    )
    if rows == 0:
        return out
    has_scale = inv_rms is not None
    _router_tail_kernel[(rows,)](
        out,
        projected,
        inv_rms if has_scale else projected,
        w2,
        static,
        projected.stride(0),
        HAS_SCALE=has_scale,
        width=width,
        streams=streams,
        sources=sources,
        WIDTH=triton.next_power_of_2(width),
        STREAMS=triton.next_power_of_2(streams),
        SOURCES=triton.next_power_of_2(sources),
        num_warps=4,
    )
    return out


@triton.jit
def _mean_sq_kernel(
    out_ptr,
    x_ptr,
    x_row,
    hidden: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    x = tl.load(x_ptr + row * x_row + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + row, tl.sum(x * x) / hidden)


@triton.jit
def _packed_router_stage2(
    out_ptr,
    in_ptr,
    scale_ptr,
    w2_ptr,
    static_ptr,
    in_row_stride,
    eps0,
    eps1,
    eps2,
    FROM_PARTIALS: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    hidden: tl.constexpr,
    w_total: tl.constexpr,
    total_out: tl.constexpr,
    SPLITS: tl.constexpr,
    PARTIAL_STRIDE: tl.constexpr,
    W_OFF_0: tl.constexpr,
    WIDTH_0: tl.constexpr,
    STREAMS_0: tl.constexpr,
    SOURCES_0: tl.constexpr,
    W2_OFF_0: tl.constexpr,
    ST_OFF_0: tl.constexpr,
    OUT_OFF_0: tl.constexpr,
    W_OFF_1: tl.constexpr,
    WIDTH_1: tl.constexpr,
    STREAMS_1: tl.constexpr,
    SOURCES_1: tl.constexpr,
    W2_OFF_1: tl.constexpr,
    ST_OFF_1: tl.constexpr,
    OUT_OFF_1: tl.constexpr,
    W_OFF_2: tl.constexpr,
    WIDTH_2: tl.constexpr,
    STREAMS_2: tl.constexpr,
    SOURCES_2: tl.constexpr,
    W2_OFF_2: tl.constexpr,
    ST_OFF_2: tl.constexpr,
    OUT_OFF_2: tl.constexpr,
    WIDTH_MAX: tl.constexpr,
    STREAMS_MAX: tl.constexpr,
    SOURCES_MAX: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    route = tl.program_id(1)
    is0 = route == 0
    is1 = route == 1
    w_off = tl.where(is0, W_OFF_0, tl.where(is1, W_OFF_1, W_OFF_2))
    width = tl.where(is0, WIDTH_0, tl.where(is1, WIDTH_1, WIDTH_2))
    streams = tl.where(is0, STREAMS_0, tl.where(is1, STREAMS_1, STREAMS_2))
    sources = tl.where(is0, SOURCES_0, tl.where(is1, SOURCES_1, SOURCES_2))
    w2_off = tl.where(is0, W2_OFF_0, tl.where(is1, W2_OFF_1, W2_OFF_2))
    st_off = tl.where(is0, ST_OFF_0, tl.where(is1, ST_OFF_1, ST_OFF_2))
    out_off = tl.where(is0, OUT_OFF_0, tl.where(is1, OUT_OFF_1, OUT_OFF_2))
    eps = tl.where(is0, eps0, tl.where(is1, eps1, eps2))

    wide = tl.arange(0, WIDTH_MAX)
    wide_mask = wide < width
    if FROM_PARTIALS:
        s = tl.arange(0, SPLITS)
        base = in_ptr + (row * SPLITS + s[:, None]) * PARTIAL_STRIDE + w_off
        acc = tl.sum(
            tl.load(base + wide[None, :], mask=wide_mask[None, :], other=0.0),
            axis=0,
        )
        if HAS_SCALE:
            inv = tl.load(scale_ptr + row).to(tl.float32)
        else:
            squares = tl.sum(
                tl.load(in_ptr + (row * SPLITS + s) * PARTIAL_STRIDE + w_total),
                axis=0,
            )
            inv = tl.rsqrt(squares / hidden + eps)
    else:
        acc = tl.load(
            in_ptr + row * in_row_stride + w_off + wide,
            mask=wide_mask,
            other=0.0,
        ).to(tl.float32)
        if HAS_SCALE:
            inv = tl.load(scale_ptr + row).to(tl.float32)
        else:
            inv = tl.rsqrt(tl.load(scale_ptr + row).to(tl.float32) + eps)

    inner = acc * inv
    gelu = inner * 0.5 * (1.0 + tl.math.erf(inner * 0.70710678118654752))

    stream = tl.arange(0, STREAMS_MAX)
    source = tl.arange(0, SOURCES_MAX)
    flat = stream[:, None] * sources + source[None, :]
    live = (stream[:, None] < streams) & (source[None, :] < sources)
    w2 = tl.load(
        w2_ptr + w2_off + flat[:, :, None] * width + wide[None, None, :],
        mask=live[:, :, None] & wide_mask[None, None, :],
        other=0.0,
    ).to(tl.float32)
    static = tl.load(static_ptr + st_off + flat, mask=live, other=0.0).to(
        tl.float32
    )
    logits = tl.sum(w2 * gelu[None, None, :], axis=2) + static
    logits = tl.where(live, logits, float("-inf"))
    exponent = tl.exp(logits - tl.max(logits, axis=1)[:, None])
    weights = exponent / tl.sum(exponent, axis=1)[:, None]
    tl.store(
        out_ptr + row * total_out + out_off + flat,
        weights.to(out_ptr.dtype.element_ty),
        mask=live,
    )


def packed_router_weights(
    x: torch.Tensor,
    w1_packed: torch.Tensor,
    w2_packed: torch.Tensor,
    static_packed: torch.Tensor,
    raw_scale: torch.Tensor | None,
    num_routes: int,
    total_out: int,
    spec: list[int],
    eps0: float,
    eps1: float,
    eps2: float,
) -> torch.Tensor:
    rows, hidden = x.shape
    if x.stride(-1) != 1:
        x = x.contiguous()
    w_total = w1_packed.shape[0]
    out = torch.empty((rows, total_out), dtype=x.dtype, device=x.device)
    if rows == 0:
        return out

    has_scale = raw_scale is not None
    width_max = triton.next_power_of_2(max(spec[1], spec[8], spec[15], 1))
    streams_max = triton.next_power_of_2(max(spec[2], spec[9], spec[16], 1))
    sources_max = triton.next_power_of_2(max(spec[3], spec[10], spec[17], 1))

    if rows < PACKED_ROUTER_ROWS:
        splits = _router_splits(rows, hidden)
        span = triton.next_power_of_2(triton.cdiv(hidden, splits))
        block = min(1024, span)
        warps = 4 if block <= 512 else 8
        partial_stride = w_total + 1
        partials = torch.empty(
            (rows * splits, partial_stride), dtype=torch.float32, device=x.device
        )
        _router_splitk_stage1[(rows, splits)](
            partials,
            x,
            x,
            w1_packed,
            x.stride(0),
            HAS_NORM=False,
            hidden=hidden,
            width=w_total,
            SPLITS=splits,
            SPAN=span,
            PARTIAL_STRIDE=partial_stride,
            WIDTH=triton.next_power_of_2(w_total),
            BLOCK=block,
            num_warps=warps,
        )
        _packed_router_stage2[(rows, num_routes)](
            out,
            partials,
            raw_scale if has_scale else partials,
            w2_packed,
            static_packed,
            0,
            eps0,
            eps1,
            eps2,
            FROM_PARTIALS=True,
            HAS_SCALE=has_scale,
            hidden=hidden,
            w_total=w_total,
            total_out=total_out,
            SPLITS=splits,
            PARTIAL_STRIDE=partial_stride,
            W_OFF_0=spec[0],
            WIDTH_0=spec[1],
            STREAMS_0=spec[2],
            SOURCES_0=spec[3],
            W2_OFF_0=spec[4],
            ST_OFF_0=spec[5],
            OUT_OFF_0=spec[6],
            W_OFF_1=spec[7],
            WIDTH_1=spec[8],
            STREAMS_1=spec[9],
            SOURCES_1=spec[10],
            W2_OFF_1=spec[11],
            ST_OFF_1=spec[12],
            OUT_OFF_1=spec[13],
            W_OFF_2=spec[14],
            WIDTH_2=spec[15],
            STREAMS_2=spec[16],
            SOURCES_2=spec[17],
            W2_OFF_2=spec[18],
            ST_OFF_2=spec[19],
            OUT_OFF_2=spec[20],
            WIDTH_MAX=width_max,
            STREAMS_MAX=streams_max,
            SOURCES_MAX=sources_max,
            num_warps=4,
        )
        return out

    projected = F.linear(x, w1_packed)
    if has_scale:
        scale_arg = raw_scale
    else:
        scale_arg = torch.empty((rows,), dtype=torch.float32, device=x.device)
        _mean_sq_kernel[(rows,)](
            scale_arg,
            x,
            x.stride(0),
            hidden=hidden,
            BLOCK=triton.next_power_of_2(hidden),
            num_warps=8,
        )
    _packed_router_stage2[(rows, num_routes)](
        out,
        projected,
        scale_arg,
        w2_packed,
        static_packed,
        projected.stride(0),
        eps0,
        eps1,
        eps2,
        FROM_PARTIALS=False,
        HAS_SCALE=has_scale,
        hidden=hidden,
        w_total=w_total,
        total_out=total_out,
        SPLITS=1,
        PARTIAL_STRIDE=1,
        W_OFF_0=spec[0],
        WIDTH_0=spec[1],
        STREAMS_0=spec[2],
        SOURCES_0=spec[3],
        W2_OFF_0=spec[4],
        ST_OFF_0=spec[5],
        OUT_OFF_0=spec[6],
        W_OFF_1=spec[7],
        WIDTH_1=spec[8],
        STREAMS_1=spec[9],
        SOURCES_1=spec[10],
        W2_OFF_1=spec[11],
        ST_OFF_1=spec[12],
        OUT_OFF_1=spec[13],
        W_OFF_2=spec[14],
        WIDTH_2=spec[15],
        STREAMS_2=spec[16],
        SOURCES_2=spec[17],
        W2_OFF_2=spec[18],
        ST_OFF_2=spec[19],
        OUT_OFF_2=spec[20],
        WIDTH_MAX=width_max,
        STREAMS_MAX=streams_max,
        SOURCES_MAX=sources_max,
        num_warps=4,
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
    pid = tl.program_id(0).to(tl.int64)
    row = pid // sources
    source = pid % sources
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    x = tl.load(
        x_ptr + row * row_stride + source * source_stride + offs,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    tl.store(out_ptr + pid, tl.rsqrt(tl.sum(x * x) / hidden + eps))


def source_scales(sources: torch.Tensor, eps: float) -> torch.Tensor:
    rows, count, hidden = sources.shape
    if sources.stride(2) != 1:
        raise ValueError("source hidden dimension must be contiguous")
    scales = torch.empty(
        (rows, count), dtype=torch.float32, device=sources.device
    )
    if rows == 0:
        return scales
    _scales_kernel[(rows * count,)](
        scales,
        sources,
        sources.stride(0),
        sources.stride(1),
        eps,
        hidden=hidden,
        sources=count,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=8,
    )
    return scales


@triton.jit
def _mix_norm_scale_add_stream_kernel(
    out_ptr,
    x_ptr,
    scale_ptr,
    weight_ptr,
    src_norm_ptr,
    post_norm_ptr,
    res_ptr,
    bias_ptr,
    row_stride,
    source_stride,
    weight_row_stride,
    out_row,
    out_stream,
    res_row,
    res_stream,
    bias_row,
    source_eps,
    post_eps,
    HAS_SCALES: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    hidden: tl.constexpr,
    sources: tl.constexpr,
    streams: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // streams
    stream = pid % streams
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    w_base = weight_ptr + row * weight_row_stride + stream * sources
    for source in range(sources):
        val = tl.load(
            x_ptr + row * row_stride + source * source_stride + offs,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        if HAS_SCALES:
            scale = tl.load(scale_ptr + row * sources + source)
        else:
            scale = tl.rsqrt(tl.sum(val * val) / hidden + source_eps)
        share = tl.load(w_base + source).to(tl.float32)
        acc += share * (val * scale)
    gamma = tl.load(src_norm_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mixed = acc * gamma
    inv = tl.rsqrt(tl.sum(mixed * mixed) / hidden + post_eps)
    post = tl.load(
        post_norm_ptr + stream * hidden + offs, mask=mask, other=0.0
    ).to(tl.float32)
    res = tl.load(
        res_ptr + row * res_row + stream * res_stream + offs,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    value = mixed * inv * post + res
    if HAS_BIAS:
        bias = tl.load(
            bias_ptr + row * bias_row + offs, mask=mask, other=0.0
        ).to(tl.float32)
        value = value.to(out_ptr.dtype.element_ty).to(tl.float32) + bias
    tl.store(
        out_ptr + row * out_row + stream * out_stream + offs,
        value.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _mix_norm_scale_add_row_kernel(
    out_ptr,
    x_ptr,
    scale_ptr,
    weight_ptr,
    src_norm_ptr,
    post_norm_ptr,
    res_ptr,
    bias_ptr,
    row_stride,
    source_stride,
    weight_row_stride,
    out_row,
    out_stream,
    res_row,
    res_stream,
    bias_row,
    source_eps,
    post_eps,
    HAS_SCALES: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    RES_2D: tl.constexpr,
    STREAMS: tl.constexpr,
    hidden: tl.constexpr,
    sources: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    acc0 = tl.zeros([BLOCK], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK], dtype=tl.float32)
    if STREAMS >= 4:
        acc3 = tl.zeros([BLOCK], dtype=tl.float32)
    w_base = weight_ptr + row * weight_row_stride
    for source in tl.static_range(0, sources):
        val = tl.load(
            x_ptr + row * row_stride + source * source_stride + offs,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        if HAS_SCALES:
            scale = tl.load(scale_ptr + row * sources + source)
        else:
            scale = tl.rsqrt(tl.sum(val * val) / hidden + source_eps)
        scaled = val * scale
        acc0 += tl.load(w_base + 0 * sources + source).to(tl.float32) * scaled
        acc1 += tl.load(w_base + 1 * sources + source).to(tl.float32) * scaled
        acc2 += tl.load(w_base + 2 * sources + source).to(tl.float32) * scaled
        if STREAMS >= 4:
            acc3 += tl.load(w_base + 3 * sources + source).to(tl.float32) * scaled

    gamma = tl.load(src_norm_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(
            bias_ptr + row * bias_row + offs, mask=mask, other=0.0
        ).to(tl.float32)
    else:
        bias = 0.0

    if RES_2D:
        res_shared = tl.load(
            res_ptr + row * res_row + offs, mask=mask, other=0.0
        ).to(tl.float32)

    m0 = acc0 * gamma
    inv0 = tl.rsqrt(tl.sum(m0 * m0) / hidden + post_eps)
    m0 = m0 * (
        inv0
        * tl.load(post_norm_ptr + 0 * hidden + offs, mask=mask, other=0.0).to(
            tl.float32
        )
    )
    if RES_2D:
        m0 = m0 + res_shared
    else:
        m0 = m0 + tl.load(
            res_ptr + row * res_row + 0 * res_stream + offs, mask=mask, other=0.0
        ).to(tl.float32)
    if HAS_BIAS:
        m0 = m0.to(out_ptr.dtype.element_ty).to(tl.float32) + bias
    tl.store(
        out_ptr + row * out_row + 0 * out_stream + offs,
        m0.to(out_ptr.dtype.element_ty),
        mask=mask,
    )

    m1 = acc1 * gamma
    inv1 = tl.rsqrt(tl.sum(m1 * m1) / hidden + post_eps)
    m1 = m1 * (
        inv1
        * tl.load(post_norm_ptr + 1 * hidden + offs, mask=mask, other=0.0).to(
            tl.float32
        )
    )
    if RES_2D:
        m1 = m1 + res_shared
    else:
        m1 = m1 + tl.load(
            res_ptr + row * res_row + 1 * res_stream + offs, mask=mask, other=0.0
        ).to(tl.float32)
    if HAS_BIAS:
        m1 = m1.to(out_ptr.dtype.element_ty).to(tl.float32) + bias
    tl.store(
        out_ptr + row * out_row + 1 * out_stream + offs,
        m1.to(out_ptr.dtype.element_ty),
        mask=mask,
    )

    m2 = acc2 * gamma
    inv2 = tl.rsqrt(tl.sum(m2 * m2) / hidden + post_eps)
    m2 = m2 * (
        inv2
        * tl.load(post_norm_ptr + 2 * hidden + offs, mask=mask, other=0.0).to(
            tl.float32
        )
    )
    if RES_2D:
        m2 = m2 + res_shared
    else:
        m2 = m2 + tl.load(
            res_ptr + row * res_row + 2 * res_stream + offs, mask=mask, other=0.0
        ).to(tl.float32)
    if HAS_BIAS:
        m2 = m2.to(out_ptr.dtype.element_ty).to(tl.float32) + bias
    tl.store(
        out_ptr + row * out_row + 2 * out_stream + offs,
        m2.to(out_ptr.dtype.element_ty),
        mask=mask,
    )

    if STREAMS >= 4:
        m3 = acc3 * gamma
        inv3 = tl.rsqrt(tl.sum(m3 * m3) / hidden + post_eps)
        m3 = m3 * (
            inv3
            * tl.load(post_norm_ptr + 3 * hidden + offs, mask=mask, other=0.0).to(
                tl.float32
            )
        )
        if RES_2D:
            m3 = m3 + res_shared
        else:
            m3 = m3 + tl.load(
                res_ptr + row * res_row + 3 * res_stream + offs,
                mask=mask,
                other=0.0,
            ).to(tl.float32)
        if HAS_BIAS:
            m3 = m3.to(out_ptr.dtype.element_ty).to(tl.float32) + bias
        tl.store(
            out_ptr + row * out_row + 3 * out_stream + offs,
            m3.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


def mix_norm_scale_add(
    sources: torch.Tensor,
    weights: torch.Tensor,
    source_norm: torch.Tensor,
    post_norm: torch.Tensor,
    residual: torch.Tensor,
    source_eps: float,
    post_eps: float,
    scales: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, count, hidden = sources.shape
    streams = weights.shape[1]
    if weights.shape[2] != count:
        raise ValueError(
            f"{weights.shape[2]} weights per stream do not match {count} sources"
        )
    if post_norm.shape != (streams, hidden):
        raise ValueError(
            f"post_norm shape {tuple(post_norm.shape)} does not match ({streams}, {hidden})"
        )
    if sources.stride(2) != 1:
        raise ValueError("source hidden dimension must be contiguous")
    res_2d = residual.dim() == 2
    if res_2d:
        res_row, res_stream = residual.stride(0), 0
    else:
        res_row, res_stream = residual.stride(1), residual.stride(0)
    has_scales = scales is not None
    if not has_scales and rows <= STREAM_MIX_ROWS:
        scales = source_scales(sources, source_eps)
        has_scales = True
    elif has_scales and not scales.is_contiguous():
        scales = scales.contiguous()
    has_bias = bias is not None
    if has_bias and bias.stride(-1) != 1:
        bias = bias.contiguous()
    bias_row = bias.stride(0) if has_bias else 0
    out = torch.empty(
        (streams, rows, hidden), dtype=sources.dtype, device=sources.device
    )
    if rows == 0:
        return out
    block = triton.next_power_of_2(hidden)
    if weights.stride(-1) != 1 or weights.stride(1) != count:
        weights_arg = weights.contiguous()
    else:
        weights_arg = weights
    weight_row_stride = weights_arg.stride(0)
    post_c = post_norm if post_norm.is_contiguous() else post_norm.contiguous()
    scale_arg = scales if has_scales else sources
    bias_arg = bias if has_bias else sources
    if rows <= STREAM_MIX_ROWS or streams not in (3, 4):
        _mix_norm_scale_add_stream_kernel[(rows * streams,)](
            out,
            sources,
            scale_arg,
            weights_arg,
            source_norm,
            post_c,
            residual,
            bias_arg,
            sources.stride(0),
            sources.stride(1),
            weight_row_stride,
            out.stride(1),
            out.stride(0),
            res_row,
            res_stream,
            bias_row,
            source_eps,
            post_eps,
            HAS_SCALES=has_scales,
            HAS_BIAS=has_bias,
            hidden=hidden,
            sources=count,
            streams=streams,
            BLOCK=block,
            num_warps=8,
        )
    else:
        _mix_norm_scale_add_row_kernel[(rows,)](
            out,
            sources,
            scale_arg,
            weights_arg,
            source_norm,
            post_c,
            residual,
            bias_arg,
            sources.stride(0),
            sources.stride(1),
            weight_row_stride,
            out.stride(1),
            out.stride(0),
            res_row,
            res_stream,
            bias_row,
            source_eps,
            post_eps,
            HAS_SCALES=has_scales,
            HAS_BIAS=has_bias,
            RES_2D=res_2d,
            STREAMS=streams,
            hidden=hidden,
            sources=count,
            BLOCK=block,
            num_warps=16,
        )
    return out


@triton.jit
def _self_mix_stream_kernel(
    out_ptr,
    s0_ptr,
    s1_ptr,
    s2_ptr,
    s3_ptr,
    s4_ptr,
    sc0_ptr,
    sc1_ptr,
    sc2_ptr,
    sc3_ptr,
    sc4_ptr,
    weight_ptr,
    src_norm_ptr,
    post_norm_ptr,
    s0_row,
    s1_row,
    s2_row,
    s3_row,
    s4_row,
    weight_row_stride,
    out_row,
    out_stream,
    post_eps,
    SOURCES: tl.constexpr,
    streams: tl.constexpr,
    hidden: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid // streams
    stream = pid % streams
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    w_base = weight_ptr + row * weight_row_stride + stream * SOURCES

    v0 = tl.load(s0_ptr + row * s0_row + offs, mask=mask, other=0.0).to(tl.float32)
    acc = (tl.load(w_base + 0).to(tl.float32) * tl.load(sc0_ptr + row)) * v0

    v1 = tl.load(s1_ptr + row * s1_row + offs, mask=mask, other=0.0).to(tl.float32)
    acc += (tl.load(w_base + 1).to(tl.float32) * tl.load(sc1_ptr + row)) * v1
    res = v1

    if SOURCES >= 3:
        v2 = tl.load(s2_ptr + row * s2_row + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        acc += (tl.load(w_base + 2).to(tl.float32) * tl.load(sc2_ptr + row)) * v2
        res = v2

    if SOURCES >= 4:
        v3 = tl.load(s3_ptr + row * s3_row + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        acc += (tl.load(w_base + 3).to(tl.float32) * tl.load(sc3_ptr + row)) * v3
        res = v3

    if SOURCES >= 5:
        v4 = tl.load(s4_ptr + row * s4_row + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        acc += (tl.load(w_base + 4).to(tl.float32) * tl.load(sc4_ptr + row)) * v4
        res = v4

    gamma = tl.load(src_norm_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    mixed = acc * gamma
    inv = tl.rsqrt(tl.sum(mixed * mixed) / hidden + post_eps)
    post = tl.load(
        post_norm_ptr + stream * hidden + offs, mask=mask, other=0.0
    ).to(tl.float32)
    value = mixed * inv * post + res
    tl.store(
        out_ptr + row * out_row + stream * out_stream + offs,
        value.to(out_ptr.dtype.element_ty),
        mask=mask,
    )


@triton.jit
def _self_mix_row_kernel(
    out_ptr,
    s0_ptr,
    s1_ptr,
    s2_ptr,
    s3_ptr,
    s4_ptr,
    sc0_ptr,
    sc1_ptr,
    sc2_ptr,
    sc3_ptr,
    sc4_ptr,
    weight_ptr,
    src_norm_ptr,
    post_norm_ptr,
    s0_row,
    s1_row,
    s2_row,
    s3_row,
    s4_row,
    weight_row_stride,
    out_row,
    out_stream,
    post_eps,
    SOURCES: tl.constexpr,
    STREAMS: tl.constexpr,
    hidden: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    w_base = weight_ptr + row * weight_row_stride

    val = tl.load(s0_ptr + row * s0_row + offs, mask=mask, other=0.0).to(tl.float32)
    scaled = val * tl.load(sc0_ptr + row)
    acc0 = tl.load(w_base + 0 * SOURCES + 0).to(tl.float32) * scaled
    acc1 = tl.load(w_base + 1 * SOURCES + 0).to(tl.float32) * scaled
    acc2 = tl.load(w_base + 2 * SOURCES + 0).to(tl.float32) * scaled
    if STREAMS >= 4:
        acc3 = tl.load(w_base + 3 * SOURCES + 0).to(tl.float32) * scaled

    val = tl.load(s1_ptr + row * s1_row + offs, mask=mask, other=0.0).to(tl.float32)
    scaled = val * tl.load(sc1_ptr + row)
    acc0 += tl.load(w_base + 0 * SOURCES + 1).to(tl.float32) * scaled
    acc1 += tl.load(w_base + 1 * SOURCES + 1).to(tl.float32) * scaled
    acc2 += tl.load(w_base + 2 * SOURCES + 1).to(tl.float32) * scaled
    if STREAMS >= 4:
        acc3 += tl.load(w_base + 3 * SOURCES + 1).to(tl.float32) * scaled

    if SOURCES >= 3:
        val = tl.load(s2_ptr + row * s2_row + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        scaled = val * tl.load(sc2_ptr + row)
        acc0 += tl.load(w_base + 0 * SOURCES + 2).to(tl.float32) * scaled
        acc1 += tl.load(w_base + 1 * SOURCES + 2).to(tl.float32) * scaled
        acc2 += tl.load(w_base + 2 * SOURCES + 2).to(tl.float32) * scaled
        if STREAMS >= 4:
            acc3 += tl.load(w_base + 3 * SOURCES + 2).to(tl.float32) * scaled

    if SOURCES >= 4:
        val = tl.load(s3_ptr + row * s3_row + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        scaled = val * tl.load(sc3_ptr + row)
        acc0 += tl.load(w_base + 0 * SOURCES + 3).to(tl.float32) * scaled
        acc1 += tl.load(w_base + 1 * SOURCES + 3).to(tl.float32) * scaled
        acc2 += tl.load(w_base + 2 * SOURCES + 3).to(tl.float32) * scaled
        if STREAMS >= 4:
            acc3 += tl.load(w_base + 3 * SOURCES + 3).to(tl.float32) * scaled

    if SOURCES >= 5:
        val = tl.load(s4_ptr + row * s4_row + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        scaled = val * tl.load(sc4_ptr + row)
        acc0 += tl.load(w_base + 0 * SOURCES + 4).to(tl.float32) * scaled
        acc1 += tl.load(w_base + 1 * SOURCES + 4).to(tl.float32) * scaled
        acc2 += tl.load(w_base + 2 * SOURCES + 4).to(tl.float32) * scaled
        if STREAMS >= 4:
            acc3 += tl.load(w_base + 3 * SOURCES + 4).to(tl.float32) * scaled

    # Final source in SelfMuddRoute is always `raw` (`current` residual).
    gamma = tl.load(src_norm_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    m0 = acc0 * gamma
    inv0 = tl.rsqrt(tl.sum(m0 * m0) / hidden + post_eps)
    m0 = (
        m0
        * (
            inv0
            * tl.load(post_norm_ptr + 0 * hidden + offs, mask=mask, other=0.0).to(
                tl.float32
            )
        )
        + val
    )
    tl.store(
        out_ptr + row * out_row + 0 * out_stream + offs,
        m0.to(out_ptr.dtype.element_ty),
        mask=mask,
    )

    m1 = acc1 * gamma
    inv1 = tl.rsqrt(tl.sum(m1 * m1) / hidden + post_eps)
    m1 = (
        m1
        * (
            inv1
            * tl.load(post_norm_ptr + 1 * hidden + offs, mask=mask, other=0.0).to(
                tl.float32
            )
        )
        + val
    )
    tl.store(
        out_ptr + row * out_row + 1 * out_stream + offs,
        m1.to(out_ptr.dtype.element_ty),
        mask=mask,
    )

    m2 = acc2 * gamma
    inv2 = tl.rsqrt(tl.sum(m2 * m2) / hidden + post_eps)
    m2 = (
        m2
        * (
            inv2
            * tl.load(post_norm_ptr + 2 * hidden + offs, mask=mask, other=0.0).to(
                tl.float32
            )
        )
        + val
    )
    tl.store(
        out_ptr + row * out_row + 2 * out_stream + offs,
        m2.to(out_ptr.dtype.element_ty),
        mask=mask,
    )

    if STREAMS >= 4:
        m3 = acc3 * gamma
        inv3 = tl.rsqrt(tl.sum(m3 * m3) / hidden + post_eps)
        m3 = (
            m3
            * (
                inv3
                * tl.load(
                    post_norm_ptr + 3 * hidden + offs, mask=mask, other=0.0
                ).to(tl.float32)
            )
            + val
        )
        tl.store(
            out_ptr + row * out_row + 3 * out_stream + offs,
            m3.to(out_ptr.dtype.element_ty),
            mask=mask,
        )


def self_mix_norm_scale_add(
    s0: torch.Tensor,
    s1: torch.Tensor,
    sc0: torch.Tensor,
    sc1: torch.Tensor,
    weights: torch.Tensor,
    source_norm: torch.Tensor,
    post_norm: torch.Tensor,
    post_eps: float,
    s2: torch.Tensor | None = None,
    s3: torch.Tensor | None = None,
    s4: torch.Tensor | None = None,
    sc2: torch.Tensor | None = None,
    sc3: torch.Tensor | None = None,
    sc4: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, hidden = s0.shape
    streams, count = weights.shape[1], weights.shape[2]
    out = torch.empty((streams, rows, hidden), dtype=s0.dtype, device=s0.device)
    if rows == 0:
        return out
    if s0.stride(-1) != 1:
        s0 = s0.contiguous()
    if s1.stride(-1) != 1:
        s1 = s1.contiguous()
    if s2 is not None and s2.stride(-1) != 1:
        s2 = s2.contiguous()
    if s3 is not None and s3.stride(-1) != 1:
        s3 = s3.contiguous()
    if s4 is not None and s4.stride(-1) != 1:
        s4 = s4.contiguous()
    if weights.stride(-1) != 1 or weights.stride(1) != count:
        weights_arg = weights.contiguous()
    else:
        weights_arg = weights
    post_c = post_norm if post_norm.is_contiguous() else post_norm.contiguous()
    s2_arg = s2 if s2 is not None else s1
    s3_arg = s3 if s3 is not None else s1
    s4_arg = s4 if s4 is not None else s1
    sc2_arg = sc2 if sc2 is not None else sc1
    sc3_arg = sc3 if sc3 is not None else sc1
    sc4_arg = sc4 if sc4 is not None else sc1
    block = triton.next_power_of_2(hidden)

    if rows <= STREAM_MIX_ROWS or streams not in (3, 4):
        _self_mix_stream_kernel[(rows * streams,)](
            out,
            s0,
            s1,
            s2_arg,
            s3_arg,
            s4_arg,
            sc0,
            sc1,
            sc2_arg,
            sc3_arg,
            sc4_arg,
            weights_arg,
            source_norm,
            post_c,
            s0.stride(0),
            s1.stride(0),
            s2_arg.stride(0),
            s3_arg.stride(0),
            s4_arg.stride(0),
            weights_arg.stride(0),
            out.stride(1),
            out.stride(0),
            post_eps,
            SOURCES=count,
            streams=streams,
            hidden=hidden,
            BLOCK=block,
            num_warps=8,
        )
    else:
        _self_mix_row_kernel[(rows,)](
            out,
            s0,
            s1,
            s2_arg,
            s3_arg,
            s4_arg,
            sc0,
            sc1,
            sc2_arg,
            sc3_arg,
            sc4_arg,
            weights_arg,
            source_norm,
            post_c,
            s0.stride(0),
            s1.stride(0),
            s2_arg.stride(0),
            s3_arg.stride(0),
            s4_arg.stride(0),
            weights_arg.stride(0),
            out.stride(1),
            out.stride(0),
            post_eps,
            SOURCES=count,
            STREAMS=streams,
            hidden=hidden,
            BLOCK=block,
            num_warps=16,
        )
    return out
