# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Small-batch MLA head projections in one Triton launch each.

`absorb_q_cat`: out[t, h] = [q_nope[t, h] @ W_UK_T[h] | q_pe[t, h]]
    (the W_UK absorption plus the MQA query concat).
`v_up_gate`:   out[t, h] = (x[t, h] @ W_UV[h]) * sigmoid(gate[t, h])
    (the W_UV up-projection, optionally with an elementwise sigmoid gate; the
    product is rounded to the activation dtype before the gate, as in the
    unfused bmm + gate chain).
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _absorb_q_cat_kernel(
    q_ptr,
    w_ptr,
    pe_ptr,
    out_ptr,
    M,
    P: tl.constexpr,
    L: tl.constexpr,
    R: tl.constexpr,
    q_s_m,
    q_s_h,
    w_s_h,
    w_s_p,
    w_s_l,
    pe_s_m,
    pe_s_h,
    out_s_m,
    out_s_h,
    BLOCK_M: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    h = tl.program_id(0).to(tl.int64)
    lt = tl.program_id(1)
    offs_m = tl.program_id(2) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_l = lt * BLOCK_L + tl.arange(0, BLOCK_L)
    m_mask = offs_m < M
    acc = tl.zeros((BLOCK_M, BLOCK_L), dtype=tl.float32)
    for p0 in tl.static_range(0, P, BLOCK_P):
        offs_p = p0 + tl.arange(0, BLOCK_P)
        p_mask = offs_p < P
        a = tl.load(
            q_ptr + h * q_s_h + offs_m[:, None] * q_s_m + offs_p[None, :],
            mask=m_mask[:, None] & p_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            w_ptr + h * w_s_h + offs_p[:, None] * w_s_p + offs_l[None, :] * w_s_l,
            mask=p_mask[:, None],
            other=0.0,
        )
        acc += tl.dot(a, b)
    out_row = out_ptr + offs_m[:, None] * out_s_m + h * out_s_h
    tl.store(
        out_row + offs_l[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=m_mask[:, None],
    )
    if lt == 0 and R > 0:
        offs_r = tl.arange(0, BLOCK_R)
        r_mask = m_mask[:, None] & (offs_r[None, :] < R)
        pe = tl.load(
            pe_ptr + offs_m[:, None] * pe_s_m + h * pe_s_h + offs_r[None, :],
            mask=r_mask,
            other=0.0,
        )
        tl.store(out_row + L + offs_r[None, :], pe, mask=r_mask)


def absorb_q_cat(
    q_nope: torch.Tensor,
    w_uk_t: torch.Tensor,
    q_pe: torch.Tensor,
    out: torch.Tensor | None = None,
    block_l: int = 32,
) -> torch.Tensor:
    """q_nope (T, H, P), w_uk_t (H, P, L), q_pe (T, H, R) -> (T, H, L + R).

    Inner dims of q_nope and q_pe must be contiguous; w_uk_t may be strided.
    """
    T, H, P = q_nope.shape
    L = w_uk_t.shape[-1]
    R = q_pe.shape[-1]
    assert w_uk_t.shape == (H, P, L) and q_pe.shape[:2] == (T, H)
    assert q_nope.stride(-1) == 1 and q_pe.stride(-1) == 1
    assert L % block_l == 0
    if out is None:
        out = q_nope.new_empty((T, H, L + R))
    assert out.shape == (T, H, L + R) and out.stride(-1) == 1
    if T == 0:
        return out
    block_m = 16 if T <= 16 else 32
    grid = (H, L // block_l, triton.cdiv(T, block_m))
    _absorb_q_cat_kernel[grid](
        q_nope,
        w_uk_t,
        q_pe,
        out,
        T,
        P,
        L,
        R,
        q_nope.stride(0),
        q_nope.stride(1),
        w_uk_t.stride(0),
        w_uk_t.stride(1),
        w_uk_t.stride(2),
        q_pe.stride(0),
        q_pe.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_L=block_l,
        BLOCK_P=64,
        BLOCK_R=max(16, triton.next_power_of_2(R)),
        num_warps=2,
    )
    return out


@triton.jit
def _v_up_gate_kernel(
    x_ptr,
    w_ptr,
    gate_ptr,
    out_ptr,
    M,
    L: tl.constexpr,
    V: tl.constexpr,
    x_s_m,
    x_s_h,
    w_s_h,
    w_s_l,
    w_s_v,
    g_s_m,
    out_s_m,
    HAS_GATE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_V: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    h = tl.program_id(0).to(tl.int64)
    offs_v = tl.program_id(1) * BLOCK_V + tl.arange(0, BLOCK_V)
    offs_m = tl.program_id(2) * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    acc = tl.zeros((BLOCK_M, BLOCK_V), dtype=tl.float32)
    for l0 in tl.static_range(0, L, BLOCK_L):
        offs_l = l0 + tl.arange(0, BLOCK_L)
        a = tl.load(
            x_ptr + h * x_s_h + offs_m[:, None] * x_s_m + offs_l[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        b = tl.load(
            w_ptr + h * w_s_h + offs_l[:, None] * w_s_l + offs_v[None, :] * w_s_v
        )
        acc += tl.dot(a, b)
    y = acc.to(out_ptr.dtype.element_ty)
    col = h * V + offs_v
    if HAS_GATE:
        g = tl.load(
            gate_ptr + offs_m[:, None] * g_s_m + col[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        y = (y.to(tl.float32) * tl.sigmoid(g.to(tl.float32))).to(
            out_ptr.dtype.element_ty
        )
    tl.store(
        out_ptr + offs_m[:, None] * out_s_m + col[None, :], y, mask=m_mask[:, None]
    )


def v_up_gate(
    x: torch.Tensor,
    w_uv: torch.Tensor,
    out: torch.Tensor,
    gate: torch.Tensor | None = None,
    block_v: int = 16,
) -> torch.Tensor:
    """Per head, out = x @ w_uv, times sigmoid(gate): (T, H, L) -> (T, H * V)."""
    T, H, L = x.shape
    V = w_uv.shape[-1]
    assert w_uv.shape == (H, L, V) and x.stride(-1) == 1
    out2 = out.view(T, H * V)
    assert out2.stride(-1) == 1
    if gate is not None:
        assert gate.shape == (T, H * V) and gate.stride(-1) == 1
    assert V % block_v == 0
    if T == 0:
        return out
    block_m = 16 if T <= 16 else 32
    grid = (H, V // block_v, triton.cdiv(T, block_m))
    _v_up_gate_kernel[grid](
        x,
        w_uv,
        gate if gate is not None else out2,
        out2,
        T,
        L,
        V,
        x.stride(0),
        x.stride(1),
        w_uv.stride(0),
        w_uv.stride(1),
        w_uv.stride(2),
        gate.stride(0) if gate is not None else 0,
        out2.stride(0),
        HAS_GATE=gate is not None,
        BLOCK_M=block_m,
        BLOCK_V=block_v,
        BLOCK_L=256,
        num_warps=2,
    )
    return out
