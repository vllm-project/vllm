# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang

# ruff: noqa: E501

import torch

from vllm.triton_utils import tl, triton

from .index import prepare_chunk_indices
from .op import store_2d_vec4_16bit
from .utils import is_rdna, use_cdna3_launchers

# RDNA: BK=BV=32, num_stages=1 avoids Wave32 VGPR spills.
WU_CONFIGS = (
    [triton.Config({}, num_warps=4, num_stages=1)]
    if is_rdna
    else [
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4, 8]
        for num_stages in [2, 3, 4]
    ]
)


@triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})
@triton.autotune(
    configs=WU_CONFIGS,
    key=["H", "K", "V", "BT", "BK", "BV", "IS_VARLEN", "HEAD_FIRST", "VEC4_STORE"],
)
@triton.jit(do_not_specialize=["T"])
def recompute_w_u_fwd_kernel(
    k,
    v,
    beta,
    w,
    u,
    A,
    g,
    cu_seqlens,
    chunk_indices,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_FIRST: tl.constexpr = False,
    VEC4_STORE: tl.constexpr = False,
):
    if HEAD_FIRST:
        i_bh, i_t = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    else:
        i_t, i_bh = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T
    o_t = i_t * BT + tl.arange(0, BT)
    o_A = tl.arange(0, BT)
    m_t = o_t < T
    m_A = m_t[:, None] & (o_A[None, :] < BT)
    p_beta = beta + bos * H + i_h + o_t * H
    p_g = g + (bos * H + i_h) + o_t * H
    p_A = A + (bos * H + i_h) * BT + o_t[:, None] * (H * BT) + o_A[None, :]
    b_beta = tl.load(p_beta, mask=m_t, other=0.0)
    b_A = tl.load(p_A, mask=m_A, other=0.0)

    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = m_t[:, None] & (o_v[None, :] < V)
        p_v = v + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        p_u = u + (bos * H + i_h) * V + o_t[:, None] * (H * V) + o_v[None, :]
        b_v = tl.load(p_v, mask=m_v, other=0.0)
        b_vb = (b_v * b_beta[:, None]).to(b_v.dtype)
        b_u = tl.dot(b_A, b_vb, allow_tf32=False)
        if VEC4_STORE:
            store_2d_vec4_16bit(
                u + (bos * H + i_h) * V,
                b_u,
                o_t,
                i_v * (BV // 4) + tl.arange(0, BV // 4),
                H * V,
                T,
                V,
                BT,
                BV,
            )
        else:
            tl.store(p_u, b_u.to(p_u.dtype.element_ty), mask=m_v)

    # Loaded after the u loop to keep b_g out of its live range.
    b_g = tl.exp(tl.load(p_g, mask=m_t, other=0.0))

    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = m_t[:, None] & (o_k[None, :] < K)
        p_k = (
            k
            + (bos * Hg + i_h // (H // Hg)) * K
            + o_t[:, None] * (Hg * K)
            + o_k[None, :]
        )
        p_w = w + (bos * H + i_h) * K + o_t[:, None] * (H * K) + o_k[None, :]
        b_k = tl.load(p_k, mask=m_k, other=0.0)
        b_kb = (b_k * b_beta[:, None] * b_g[:, None]).to(b_k.dtype)
        b_w = tl.dot(b_A, b_kb)
        if VEC4_STORE:
            store_2d_vec4_16bit(
                w + (bos * H + i_h) * K,
                b_w,
                o_t,
                i_k * (BK // 4) + tl.arange(0, BK // 4),
                H * K,
                T,
                K,
                BT,
                BK,
            )
        else:
            tl.store(p_w, b_w.to(p_w.dtype.element_ty), mask=m_k)


def recompute_w_u_fwd(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g_cumsum: torch.Tensor,
    A: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    chunk_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, T, Hg, K, V = *k.shape, v.shape[-1]
    H = v.shape[-2]
    BT = A.shape[-1]

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    BK = 32 if is_rdna else 64
    BV = 32 if is_rdna else 64
    u = torch.empty_like(v)
    w = k.new_empty(B, T, H, K)
    args = dict(
        k=k,
        v=v,
        beta=beta,
        w=w,
        u=u,
        A=A,
        g=g_cumsum,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        BK=BK,
        BV=BV,
    )
    if use_cdna3_launchers:
        from .cdna3 import recompute_w_u_fwd_cdna3

        return recompute_w_u_fwd_cdna3(
            **args, num_chunks=NT, num_batch_heads=B * H, device=k.device.index
        )
    # Co-schedule all heads of a chunk; time-major order thrashes the RDNA
    # Infinity Cache on long prefills.
    head_first = is_rdna
    vec4_store = (
        is_rdna
        and K % 4 == 0
        and V % 4 == 0
        and k.element_size() == 2
        and v.element_size() == 2
    )
    grid = (B * H, NT) if head_first else (NT, B * H)
    recompute_w_u_fwd_kernel[grid](
        **args,
        HEAD_FIRST=head_first,
        VEC4_STORE=vec4_store,
    )
    return w, u
