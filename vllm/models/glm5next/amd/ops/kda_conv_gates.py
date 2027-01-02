# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft-verify step of a KDA layer: short convolution and both gate
projections in one launch.

The three depend only on the fused input projection, so run as three kernels
they cost three launch floors in sequence. Here disjoint workgroups of one
launch do them side by side.
"""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _kda_conv_gates_kernel(
    qkv,  # [T, *], overwritten by the convolution
    fa,  # [T, *]
    ga,  # [T, *]
    f_w,  # [P, K]
    g_w,  # [P, K]
    f_o,  # [T, P]
    g_o,  # [T, P]
    conv_w,  # [3 * P, 4]
    conv_state,
    cu_seqlens,
    slots,
    num_accepted,
    T,
    n_conv,  # workgroups of the convolution, the first of the grid
    s_x,
    s_cs_seq,
    s_slots,
    s_cs_dim: tl.constexpr,
    s_cs_tok: tl.constexpr,
    P: tl.constexpr,
    K: tl.constexpr,
    BC: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid < n_conv:
        NB: tl.constexpr = 3 * P // BC
        i_n = pid // NB
        ch = (pid % NB) * BC + tl.arange(0, BC)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        n_tok = (tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos).to(tl.int32)
        slot = tl.load(slots + i_n * s_slots).to(tl.int64)
        if (n_tok > 0) & (slot > 0):
            acc = tl.load(num_accepted + i_n).to(tl.int64) - 1
            cs = conv_state + slot * s_cs_seq + ch * s_cs_dim
            c0 = tl.load(cs + acc * s_cs_tok)
            c1 = tl.load(cs + (acc + 1) * s_cs_tok)
            c2 = tl.load(cs + (acc + 2) * s_cs_tok)
            w0, w1 = tl.load(conv_w + ch * 4), tl.load(conv_w + ch * 4 + 1)
            w2, w3 = tl.load(conv_w + ch * 4 + 2), tl.load(conv_w + ch * 4 + 3)
            # The two history columns that stay in the window, then the inputs.
            tl.store(cs, c1)
            tl.store(cs + s_cs_tok, c2)
            for t in tl.range(n_tok):
                p_x = qkv + (bos + t) * s_x + ch
                c3 = tl.load(p_x)
                tl.store(cs + (2 + t) * s_cs_tok, c3)
                y = tl.zeros((BC,), dtype=tl.float32)
                y += c0 * w0
                y += c1 * w1
                y += c2 * w2
                y += c3 * w3
                y = y / (1 + tl.exp(-y))
                tl.store(p_x, y.to(qkv.dtype.element_ty))
                c0, c1, c2 = c1, c2, c3
    else:
        pid -= n_conv
        NC: tl.constexpr = P // BN
        i_m, i_c = pid // (2 * NC), pid % (2 * NC)
        rows = i_m * BM + tl.arange(0, BM)
        k = tl.arange(0, K)
        m = (rows < T)[:, None]
        src, w, dst = fa, f_w, f_o
        if i_c >= NC:
            src, w, dst = ga, g_w, g_o
        cols = (i_c % NC) * BN + tl.arange(0, BN)
        a = tl.load(src + rows[:, None].to(tl.int64) * s_x + k[None, :], mask=m, other=0.0)
        b = tl.load(w + cols[None, :] * K + k[:, None])
        y = tl.dot(a, b, out_dtype=tl.float32)
        tl.store(dst + rows[:, None] * P + cols[None, :], y.to(f_o.dtype.element_ty), mask=m)


def kda_conv_gates(
    qkv: torch.Tensor,  # [T, 3 * P], overwritten
    f_a: torch.Tensor,
    g_a: torch.Tensor,
    f_weight: torch.Tensor,
    g_weight: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_state: torch.Tensor,  # [slots, 3 * P, state_len]
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,  # [N, 1 + num_spec]; column 0 is the conv slot
    num_accepted: torch.Tensor,
    BC: int = 256,
    BM: int = 16,
    BN: int = 64,
    num_warps: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `f_a @ f_weight.T` and `g_a @ g_weight.T`; run the draft-verify
    convolution of `causal_conv1d_update` on `qkv` and its state in place."""
    T, K = f_a.shape
    P = f_weight.shape[0]
    assert qkv.stride() == f_a.stride() == g_a.stride() and qkv.stride(1) == 1
    assert qkv.shape == (T, 3 * P) and conv_weight.shape == (3 * P, 4)
    assert conv_state.shape[1] == 3 * P
    assert conv_state.shape[2] >= 2 + state_indices.shape[1]
    assert all(x.is_contiguous() for x in (f_weight, g_weight, conv_weight))
    f_o, g_o = f_a.new_empty(T, P), g_a.new_empty(T, P)
    n_conv = state_indices.shape[0] * (3 * P // BC)
    grid = (n_conv + triton.cdiv(T, BM) * 2 * (P // BN),)
    _kda_conv_gates_kernel[grid](
        qkv, f_a, g_a, f_weight, g_weight, f_o, g_o, conv_weight, conv_state,
        cu_seqlens, state_indices, num_accepted, T, n_conv, qkv.stride(0),
        conv_state.stride(0), state_indices.stride(0), conv_state.stride(1),
        conv_state.stride(2), P=P, K=K, BC=BC, BM=BM, BN=BN, num_warps=num_warps,
    )  # fmt: skip
    return f_o, g_o
