# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling2 row-wise kernels: RMSNorm and the q/r L2 clipping (fused into the
attention prologue in `ops/sconv.py`).

All math is fp32; each output is rounded once to its storage dtype.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _rms_norm_kernel(
    X,
    W,
    Y,
    stride_x,
    N: tl.constexpr,
    eps,
    BLOCK: tl.constexpr,
    Residual=None,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride_x + cols, mask, other=0).to(tl.float32)
    if Residual is not None:
        dest = Residual + row * N + cols
        x = x + tl.load(dest, mask, other=0).to(tl.float32)
        tl.store(dest, x.to(Residual.dtype.element_ty), mask)
    rstd = tl.rsqrt(tl.div_rn(tl.sum(x * x), N) + eps)
    y = x * rstd
    y = y * tl.load(W + cols, mask, other=0).to(tl.float32)
    tl.store(Y + row * N + cols, y.to(Y.dtype.element_ty), mask)


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """RMSNorm over the last dim of a row-major (possibly row-strided) tensor."""
    out = torch.empty(x.shape, dtype=out_dtype or x.dtype, device=x.device)
    _launch_rms_norm(x, weight, eps, out)
    return out


def _launch_rms_norm(x, weight, eps, out, residual=None):
    n = x.shape[-1]
    assert x.stride(-1) == 1
    x2d = x if x.dim() == 2 else x.reshape(-1, n)
    if x2d.shape[0]:
        block = triton.next_power_of_2(n)
        _rms_norm_kernel[(x2d.shape[0],)](
            x2d,
            weight,
            out,
            x2d.stride(0),
            n,
            eps,
            BLOCK=block,
            Residual=residual,
            num_warps=min(max(block // 512, 1), 16),
        )


def fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> None:
    """In place: `residual += x; x = rms_norm(residual)`, normalizing the
    unrounded fp32 sum (as flashinfer's `fused_add_rmsnorm`)."""
    if (
        x.is_contiguous()
        and residual.is_contiguous()
        and x.shape == residual.shape
        and x.dtype == residual.dtype == torch.bfloat16
    ):
        _launch_rms_norm(x, weight, eps, x, residual)
        return
    total = x.float() + residual
    residual.copy_(total)
    x.copy_(rms_norm(total, weight, eps, x.dtype))


@triton.jit
def _l2_clip(X, Scale, heads, cols, mask, threshold, eps, tau, HAS_TAU):
    x = tl.load(X + heads * cols.shape[1] + cols, mask, other=0).to(tl.float32)
    x = x * tl.load(Scale + heads * cols.shape[1] + cols, mask, other=0).to(tl.float32)
    sum_sq = tl.sum(x * x, axis=1)
    norm = tl.where(sum_sq > 0, sum_sq * tl.rsqrt(sum_sq), 0.0)
    y = x * tl.minimum(tl.div_rn(threshold, norm + eps), 1.0)[:, None]
    if HAS_TAU:
        y = y.to(X.dtype.element_ty).to(tl.float32) * tau
    return y.to(X.dtype.element_ty)


@triton.jit
def qr_clip_rel_tokens(
    t0,
    num_t: tl.constexpr,
    chunk,
    T,
    Q,
    R,
    QScale,
    RScale,
    Tau,
    RelProj,
    QOut,
    RelOut,
    SeqIdx,
    CuSeqlensQ,
    SeqLens,
    stride_q,
    stride_r,
    q_threshold,
    r_threshold,
    eps,
    H: tl.constexpr,
    D: tl.constexpr,
    D_REL: tl.constexpr,
    E: tl.constexpr,
    W: tl.constexpr,
    HAS_TAU: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """For tokens `[t0, t0 + num_t)`: per-head L2 clipping of `q * q_scale`
    (`chunk < 0`) or of `r * r_scale` and the `BLOCK_E` columns `chunk`
    of the relative logits `r @ rel_proj` (fp32 accumulate; `rel_proj`
    read from the `shift_rel_proj` table `RelProj`). Clipped values are
    rounded, then scaled by the fp32 per-token `tau`.

    The logits are written sheared for `rel_attention`'s 128-token query
    tiles: `E + 256` columns per head, column `c` holding
    key `c + (n_block_max - 10) * 128`, where `n_block_max` bounds the key
    blocks of the token's tile, plus the table's padding (keys right of the
    diagonal, and for window layers those past the extent, are -inf)."""
    E_PAD: tl.constexpr = E + 256
    heads = tl.arange(0, BLOCK_H)[:, None]
    h_mask = heads < H
    q_cols = tl.arange(0, D)[None, :]
    r_cols = tl.arange(0, D_REL)[None, :]
    e_idx = tl.arange(0, BLOCK_E)[None, :]
    for i in tl.static_range(num_t):
        t = (t0 + i).to(tl.int64)
        if t < T and chunk < 0:
            tau = tl.load(Tau + t) if HAS_TAU else 1.0
            q = _l2_clip(
                Q + t * stride_q,
                QScale,
                heads,
                q_cols,
                h_mask,
                q_threshold,
                eps,
                tau,
                HAS_TAU,
            )
            tl.store(QOut + t * H * D + heads * D + q_cols, q, h_mask)
        elif t < T:
            seq = tl.load(SeqIdx + t)
            q_start = tl.load(CuSeqlensQ + seq)
            q_len = tl.load(CuSeqlensQ + seq + 1) - q_start
            q_idx = t - q_start
            pos = tl.load(SeqLens + seq) - q_len + q_idx
            tile_end = tl.minimum((q_idx // 128 + 1) * 128, q_len)
            # Column of the diagonal key (distance 0), in [E + 1, E + 255] for a
            # real token. CUDA-graph padding rows (seq_idx 0, q_idx past the
            # request) would land outside and read before the shifted table.
            diag = pos + E_PAD - tl.cdiv(pos - q_idx + tile_end, 128) * 128
            diag = tl.minimum(tl.maximum(diag, E + 1), E_PAD - 1)
            tau = tl.load(Tau + t) if HAS_TAU else 1.0
            r = _l2_clip(
                R + t * stride_r,
                RScale,
                heads,
                r_cols,
                h_mask,
                r_threshold,
                eps,
                tau,
                HAS_TAU,
            )
            # Distance diag - c of column c is column (c - diag8 + E + 256) of
            # shifted table diag - diag8: 16-byte aligned loads.
            diag8 = diag // 8 * 8
            table = RelProj + (diag - diag8) * (D_REL + 1) * W + E + 256 - diag8
            col = chunk * BLOCK_E + e_idx
            proj = tl.load(table + tl.trans(r_cols) * W + col)
            pad = tl.load(table + D_REL * W + col)
            rel = tl.dot(r, proj) + pad.to(tl.float32)
            tl.store(
                RelOut + t * H * E_PAD + heads * E_PAD + col,
                rel.to(RelOut.dtype.element_ty),
                h_mask,
            )
