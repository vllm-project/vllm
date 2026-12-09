# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton kernels for MUDD routing, stream mixing, and residual norms.

Purpose and Design
------------------
MUDD layers execute a per-token router, normalize and mix source banks into
four streams, normalize and scale those streams onto a residual, and apply
residual RMS norms around attention, MLP, and encoder-concept fusion. Running
these steps as separate library kernels materializes intermediate
``[streams, rows, hidden]`` buffers in HBM and launches tiny split-K GEMMs for
20-wide router projections. This module fuses those operations in register-level
float32 Triton kernels with zero register spilling.

Public Constants and Functions
------------------------------
- ``FUSED_ROUTER_ROWS``: Row threshold below which ``router_weights`` runs the
  entire router (RMSNorm + W1 + GELU + W2 + bias + softmax) in one CTA per row.
- ``STREAM_MIX_ROWS``: Row threshold at or below which ``mix_norm_scale_add``
  dispatches one CTA per ``(row, stream)`` to maximize SM occupancy on decode;
  above it (for 4-stream routes), one register-tight CTA per row mixes all four
  streams in a single pass over the sources.
- ``router_weights(x, norm_weight, w1, w2, static, eps) -> torch.Tensor``:
  Full single-kernel router for ``rows < FUSED_ROUTER_ROWS``.
- ``router_tail(projected, w2, static) -> torch.Tensor``:
  Fused ``GELU + W2 + static + softmax`` kernel for ``rows >= FUSED_ROUTER_ROWS``
  following a cuBLAS ``W1`` projection.
- ``source_scales(sources, eps) -> torch.Tensor``:
  Computes ``rsqrt(mean(x^2) + eps)`` in float32 for ``sources [rows, count, hidden]``,
  returning ``[rows, count]`` so cross-bank scales can be reused across all
  layers of a tower.
- ``mix_norm_scale_add(sources, weights, source_norm, post_norm, residual, source_eps, post_eps, scales=None, bias=None) -> torch.Tensor``:
  Fuses source normalization (inline when ``scales is None`` or from precomputed
  ``scales``), weighted mixing, stream RMS normalization, per-stream scaling,
  residual addition, and optional broadcast stream ``bias`` (concept injection)
  in one kernel without materializing intermediate tensors.
- ``norm_scale_add(x, weight, residual, eps, out=None) -> torch.Tensor``:
  Computes ``residual + rms_norm(x, eps) * weight`` for ``x [streams, rows, hidden]``.
- ``norm_add_norm(x, norm1_weight, residual, norm2_weight, eps) -> tuple[torch.Tensor, torch.Tensor]``:
  Computes ``hidden = residual + rms_norm(x, norm1_weight, eps)`` and
  ``normed = rms_norm(hidden, norm2_weight, eps)`` in one kernel pass.
- ``concept_fusion(encoded, enc_weight, concept, rep_weight, alpha, eps) -> torch.Tensor``:
  Computes ``rms_norm(encoded, enc_weight, eps) + alpha * rms_norm(concept, rep_weight, eps)``
  in one kernel pass for decoder input construction.

Usage
-----
::

    scales = source_scales(cross_bank, eps)
    weights = router_weights(current, router_norm, w1, w2, static, eps)
    streams = mix_norm_scale_add(
        cross_bank, weights, src_norm, gated_post, streams, eps, eps, scales, bias
    )
"""

import torch
import triton
import triton.language as tl

__all__ = [
    "FUSED_ROUTER_ROWS",
    "STREAM_MIX_ROWS",
    "concept_fusion",
    "mix_norm_scale_add",
    "norm_add_norm",
    "norm_scale_add",
    "router_tail",
    "router_weights",
    "source_scales",
]

FUSED_ROUTER_ROWS = 384
STREAM_MIX_ROWS = 128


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
    row = tl.program_id(0)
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
    row = tl.program_id(0)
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
        x = tl.load(x_ptr + row * x_row + offs, mask=mask, other=0.0).to(
            tl.float32
        )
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


def router_weights(
    x: torch.Tensor,
    norm_weight: torch.Tensor,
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
    if width != streams * sources:
        raise ValueError(
            f"router width {width} does not match {streams} streams x {sources} sources"
        )
    out = torch.empty((rows, streams, sources), dtype=x.dtype, device=x.device)
    block, warps = (1024, 8) if rows <= 128 else (256, 4)
    _router_kernel[(rows,)](
        out,
        x,
        norm_weight,
        w1,
        w2,
        static,
        x.stride(0),
        eps,
        hidden=hidden,
        width=width,
        streams=streams,
        sources=sources,
        WIDTH=triton.next_power_of_2(width),
        STREAMS=triton.next_power_of_2(streams),
        SOURCES=triton.next_power_of_2(sources),
        BLOCK=block,
        num_warps=warps,
    )
    return out


@triton.jit
def _router_tail_kernel(
    out_ptr,
    proj_ptr,
    w2_ptr,
    static_ptr,
    proj_row,
    width: tl.constexpr,
    streams: tl.constexpr,
    sources: tl.constexpr,
    WIDTH: tl.constexpr,
    STREAMS: tl.constexpr,
    SOURCES: tl.constexpr,
):
    row = tl.program_id(0)
    wide = tl.arange(0, WIDTH)
    wide_mask = wide < width
    inner = tl.load(
        proj_ptr + row * proj_row + wide, mask=wide_mask, other=0.0
    ).to(tl.float32)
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
) -> torch.Tensor:
    rows, width = projected.shape
    streams, sources = static.shape
    out = torch.empty(
        (rows, streams, sources), dtype=projected.dtype, device=projected.device
    )
    _router_tail_kernel[(rows,)](
        out,
        projected,
        w2,
        static,
        projected.stride(0),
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
    tl.store(out_ptr + pid, tl.rsqrt(tl.sum(x * x) / hidden + eps))


def source_scales(sources: torch.Tensor, eps: float) -> torch.Tensor:
    rows, count, hidden = sources.shape
    if sources.stride(2) != 1:
        raise ValueError("source hidden dimension must be contiguous")
    scales = torch.empty(
        (rows, count), dtype=torch.float32, device=sources.device
    )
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
    pid = tl.program_id(0)
    row = pid // streams
    stream = pid % streams
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    acc = tl.zeros([BLOCK], dtype=tl.float32)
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
        share = tl.load(
            weight_ptr + (row * streams + stream) * sources + source
        ).to(tl.float32)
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
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < hidden
    acc0 = tl.zeros([BLOCK], dtype=tl.float32)
    acc1 = tl.zeros([BLOCK], dtype=tl.float32)
    acc2 = tl.zeros([BLOCK], dtype=tl.float32)
    acc3 = tl.zeros([BLOCK], dtype=tl.float32)
    w_base = weight_ptr + row * 4 * sources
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
        acc3 += tl.load(w_base + 3 * sources + source).to(tl.float32) * scaled

    gamma = tl.load(src_norm_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        bias = tl.load(
            bias_ptr + row * bias_row + offs, mask=mask, other=0.0
        ).to(tl.float32)
    else:
        bias = 0.0

    m0 = acc0 * gamma
    inv0 = tl.rsqrt(tl.sum(m0 * m0) / hidden + post_eps)
    m0 = m0 * (
        inv0
        * tl.load(post_norm_ptr + 0 * hidden + offs, mask=mask, other=0.0).to(
            tl.float32
        )
    )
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

    m3 = acc3 * gamma
    inv3 = tl.rsqrt(tl.sum(m3 * m3) / hidden + post_eps)
    m3 = m3 * (
        inv3
        * tl.load(post_norm_ptr + 3 * hidden + offs, mask=mask, other=0.0).to(
            tl.float32
        )
    )
    m3 = m3 + tl.load(
        res_ptr + row * res_row + 3 * res_stream + offs, mask=mask, other=0.0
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
    if residual.dim() == 2:
        res_row, res_stream = residual.stride(0), 0
    else:
        res_row, res_stream = residual.stride(1), residual.stride(0)
    has_scales = scales is not None
    if not has_scales and rows <= STREAM_MIX_ROWS:
        scales = source_scales(sources, source_eps)
        has_scales = True
    has_bias = bias is not None
    if has_bias and bias.stride(-1) != 1:
        bias = bias.contiguous()
    bias_row = bias.stride(0) if has_bias else 0
    out = torch.empty(
        (streams, rows, hidden), dtype=sources.dtype, device=sources.device
    )
    block = triton.next_power_of_2(hidden)
    weights_c = weights.contiguous()
    post_c = post_norm.contiguous()
    scale_arg = scales if has_scales else sources
    bias_arg = bias if has_bias else sources
    if rows <= STREAM_MIX_ROWS or streams != 4:
        _mix_norm_scale_add_stream_kernel[(rows * streams,)](
            out,
            sources,
            scale_arg,
            weights_c,
            source_norm,
            post_c,
            residual,
            bias_arg,
            sources.stride(0),
            sources.stride(1),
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
            weights_c,
            source_norm,
            post_c,
            residual,
            bias_arg,
            sources.stride(0),
            sources.stride(1),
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
            BLOCK=block,
            num_warps=16,
        )
    return out
