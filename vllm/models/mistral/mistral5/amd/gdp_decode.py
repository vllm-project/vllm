# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP decode with already computed FP32 log decay and update strength."""

import torch

from vllm.third_party.flash_linear_attention.ops.op import exp
from vllm.triton_utils import tl, triton


@triton.jit
def _gdp_decode_kernel(
    q,
    k,
    v,
    decay,
    beta,
    state,
    state_indices,
    query_start_loc,
    num_accepted_tokens,
    out,
    stride_q_row,
    stride_k_row,
    stride_v_row,
    stride_decay_row,
    stride_beta_row,
    stride_state_slot,
    stride_indices_row,
    stride_indices_col,
    num_windows,
    num_rows,
    scale,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    UPDATES: tl.constexpr,
    BV: tl.constexpr,
):
    i_v, i_hv, i_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_h = i_hv // (HV // H)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    bos = tl.load(query_start_loc + i_n).to(tl.int64)
    eos = tl.load(query_start_loc + i_n + 1).to(tl.int64)
    num_tokens = eos - bos
    p_out = out + i_hv * V + o_v
    zeros = tl.zeros([BV], dtype=out.dtype.element_ty)

    # The last window also clears the graph padding rows after the packed tokens.
    if i_n == num_windows - 1:
        for row in range(eos, num_rows):
            tl.store(p_out + row * HV * V, zeros)
    if num_tokens <= 0:
        return

    p_indices = state_indices + i_n * stride_indices_row
    first = tl.load(num_accepted_tokens + i_n).to(tl.int64) - 1
    src = tl.load(p_indices + first * stride_indices_col).to(tl.int64)
    if src <= 0:  # NULL_BLOCK_ID: the window has no state.
        for row in range(bos, eos):
            tl.store(p_out + row * HV * V, zeros)
        return

    p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(state + src * stride_state_slot + p_state).to(tl.float32)
    for t in range(num_tokens):
        row = bos + t
        b_h *= exp(tl.load(decay + row * stride_decay_row + i_hv))
        for u in tl.static_range(UPDATES):
            p_k = k + row * stride_k_row + (i_h * UPDATES + u) * K + o_k
            p_v = v + row * stride_v_row + (i_hv * UPDATES + u) * V + o_v
            b_k = tl.load(p_k).to(tl.float32)
            b_v = tl.load(p_v).to(tl.float32)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_v -= tl.sum(b_h * b_k[None, :], 1)
            p_beta = beta + row * stride_beta_row + i_hv * UPDATES + u
            b_v *= tl.load(p_beta)
            b_h += b_v[:, None] * b_k[None, :]
        b_q = tl.load(q + row * stride_q_row + i_h * K + o_k).to(tl.float32)
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_o = tl.sum(b_h * b_q[None, :], 1)
        tl.store(p_out + row * HV * V, b_o.to(out.dtype.element_ty))

        dst = tl.load(p_indices + t * stride_indices_col).to(tl.int64)
        if dst > 0:
            p_dst = state + dst * stride_state_slot + p_state
            tl.store(p_dst, b_h.to(state.dtype.element_ty))


def run_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    slots: torch.Tensor,
    starts: torch.Tensor,
    accepted: torch.Tensor,
) -> torch.Tensor:
    """Update four-slot windows of up to four tokens each.

    Live windows select a one-based history index in [1, 4] and have
    independent writable slots. Empty windows leave the state untouched.
    """
    tokens, heads, updates, value_dim = v.shape
    windows = slots.shape[0]
    rows = 8
    out = q.new_empty(tokens, heads, value_dim)
    _gdp_decode_kernel[(value_dim // rows, heads, windows)](
        q,
        k,
        v,
        g,
        beta,
        state,
        slots,
        starts,
        accepted,
        out,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        g.stride(0),
        beta.stride(0),
        state.stride(0),
        slots.stride(0),
        slots.stride(1),
        windows,
        tokens,
        q.shape[2] ** -0.5,
        H=q.shape[1],
        HV=heads,
        K=q.shape[2],
        V=value_dim,
        UPDATES=updates,
        BV=rows,
        num_warps=1,
    )
    return out
