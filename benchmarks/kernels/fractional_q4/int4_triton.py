# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton W4A8 on the original packed fractional_q4 checkpoint layout."""

import torch

from vllm.triton_utils import tl, triton

GROUP = 256
_CHUNK = {4096: 8, 6656: 13, 19968: 13}


def supports(k: int) -> bool:
    return k in _CHUNK


@triton.jit
def _act_quant(X, QX, XS, SX, K: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 256)
    peak = 0.0
    for g in range(K // 256):
        x = tl.load(X + row * K + g * 256 + col).to(tl.float32)
        peak = tl.maximum(peak, tl.max(tl.abs(x), 0))
    scale = tl.maximum(peak / 127.0, 5.960464477539063e-08)
    scale = scale.to(tl.float16).to(tl.float32)
    inverse = 1.0 / scale
    for g in range(K // 256):
        x = tl.load(X + row * K + g * 256 + col).to(tl.float32)
        # One residual step gives the correctly rounded quotient x / scale.
        q = x * inverse
        q = tl.math.fma(tl.math.fma(-q, scale, x), inverse, q)
        # Round half to even: adding 1.5 * 2**23 drops the fraction bits.
        q = (q + 12582912.0) - 12582912.0
        q = tl.clamp(q, -127.0, 127.0).to(tl.int32)
        tl.store(QX + row * K + g * 256 + col, q.to(tl.int8))
        tl.store(SX + row * (K // 256) + g, tl.sum(q, 0))
    tl.store(XS + row, scale)


@triton.jit(do_not_specialize=["M"])
def _w4a8(
    QX,
    XS,
    SX,
    QW,
    WS,
    OFF,
    Y,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    CHUNK: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    XCD_SWIZZLE: tl.constexpr,
):
    G: tl.constexpr = K // 256
    if XCD_SWIZZLE:
        pid = tl.program_id(0)
        m_blocks = tl.cdiv(M, BM)
        m_tile = (pid // 8) % m_blocks
        n_tile = (pid // 8 // m_blocks) * 8 + pid % 8
    else:
        n_tile, m_tile = tl.program_id(0), tl.program_id(1)
    n = (n_tile * BN + tl.arange(0, BN)).to(tl.int64)
    m = (m_tile * BM + tl.arange(0, BM)).to(tl.int64)
    live_m, live_n = m < M, n < N
    total = tl.zeros((BM, BN), tl.float32)
    for c in range(G // CHUNK):
        part = tl.zeros((BM, BN), tl.float32)
        for i in tl.range(CHUNK, loop_unroll_factor=1):
            g = c * CHUNK + i
            dot = tl.zeros((BM, BN), tl.int32)
            for s in tl.static_range(256 // BK):
                k = g * 256 + s * BK
                a = tl.load(
                    QX + m[:, None] * K + k + tl.arange(0, BK)[None, :],
                    live_m[:, None],
                    0,
                )
                w = tl.load(
                    QW + n[:, None] * (K // 2) + k // 2 + tl.arange(0, BK // 2),
                    live_n[:, None],
                    0,
                )
                b = tl.interleave(w & 15, w >> 4).to(tl.int8)
                dot = tl.dot(a, tl.trans(b), acc=dot, out_dtype=tl.int32)
            ws = tl.load(WS + n * G + g, live_n, 0.0).to(tl.float32)
            off = tl.load(OFF + n * G + g, live_n, 0.0).to(tl.float32)
            sx = tl.load(SX + m * G + g, live_m, 0).to(tl.float32)
            t = tl.math.fma(
                tl.broadcast_to(off[None, :], (BM, BN)),
                tl.broadcast_to(sx[:, None], (BM, BN)),
                dot.to(tl.float32),
            )
            part = tl.math.fma(tl.broadcast_to(ws[None, :], (BM, BN)), t, part)
        total = tl.where(c == 0, part, total + part)
    xs = tl.load(XS + m, live_m, 0.0)
    y = (total * xs[:, None]).to(tl.bfloat16)
    tl.store(Y + m[:, None] * N + n[None, :], y, live_m[:, None] & live_n[None, :])


def act_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.shape
    qx = x.new_empty((m, k), dtype=torch.int8)
    xs = x.new_empty((m,), dtype=torch.float32)
    sx = x.new_empty((m, k // GROUP), dtype=torch.int32)
    _act_quant[(m,)](x, qx, xs, sx, k)
    return qx, xs, sx


def w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    large_config: tuple[int, int, int, int, bool] | None = None,
) -> torch.Tensor:
    m, k = qx.shape
    n = qw.shape[0]
    y = qx.new_empty((m, n), dtype=torch.bfloat16)
    if large_config is None and m < 128:
        bm = min(64, max(16, triton.next_power_of_2(m)))
        bn = 64 if m > 32 else 32
        grid = (triton.cdiv(n, bn), triton.cdiv(m, bm))
        _w4a8[grid](
            qx,
            xs,
            sx,
            qw,
            ws,
            off,
            y,
            m,
            k,
            n,
            _CHUNK[k],
            bm,
            bn,
            64,
            False,
            num_warps=4,
        )
        return y
    if large_config is None:
        bn = 256 if (m // 128) * (n // 256) >= 128 else 128
        large_config = (128, bn, 128, 8 if bn == 256 else 4, m >= 512)
    bm, bn, bk, warps, swizzle = large_config
    n_blocks, m_blocks = triton.cdiv(n, bn), triton.cdiv(m, bm)
    grid = (
        (triton.cdiv(n_blocks, 8) * 8 * m_blocks,) if swizzle else (n_blocks, m_blocks)
    )
    _w4a8[grid](
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        y,
        m,
        k,
        n,
        _CHUNK[k],
        bm,
        bn,
        bk,
        swizzle,
        num_warps=warps,
        num_stages=2,
        waves_per_eu=2,
    )
    return y
