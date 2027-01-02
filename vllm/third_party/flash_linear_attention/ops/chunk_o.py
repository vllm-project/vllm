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

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from .index import prepare_chunk_indices
from .op import exp, store_2d_vec4_16bit
from .utils import (
    FLA_CHUNK_SIZE,
    check_shared_mem,
    is_nvidia_hopper,
    is_rdna,
    use_cdna3_launchers,
)

BKV_LIST = [64, 128] if check_shared_mem() else [32, 64]
NUM_WARPS = [2, 4] if is_nvidia_hopper else [2, 4, 8]
O_CONFIGS = (
    [triton.Config({"BK": 64, "BV": 128}, num_warps=4, num_stages=2)]
    if is_rdna
    else [
        triton.Config({"BK": BK, "BV": BV}, num_warps=num_warps, num_stages=num_stages)
        for BK in BKV_LIST
        for BV in BKV_LIST
        for num_warps in NUM_WARPS
        for num_stages in [2, 3, 4]
    ]
)


def _prune_configs(configs, named_args, **kwargs):
    # The 2-warp BK=BV=128 tile spills to local memory. Benchmarking it on a
    # cold autotune cache lowered the KV cache budget by about 2.2 GiB (A100).
    if current_platform.is_cuda():
        return [
            c
            for c in configs
            if not (
                c.kwargs["BK"] == 128 and c.kwargs["BV"] == 128 and c.num_warps == 2
            )
        ]
    return configs


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
    }
)
@triton.autotune(
    configs=O_CONFIGS,
    key=["H", "K", "V", "BT", "HEAD_FIRST", "VEC4_STORE"],
    prune_configs_by={"early_config_prune": _prune_configs},
)
@triton.jit(do_not_specialize=["T"])
def chunk_fwd_kernel_o(
    q,
    k,
    v,
    h,
    g,
    o,
    cu_seqlens,
    chunk_indices,
    scale,
    T,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    HEAD_FIRST: tl.constexpr = False,
    VEC4_STORE: tl.constexpr = False,
):
    if HEAD_FIRST:
        i_v, i_bh, i_t = (
            tl.program_id(0),
            tl.program_id(1).to(tl.int64),
            tl.program_id(2).to(tl.int64),
        )
    else:
        i_v, i_t, i_bh = (
            tl.program_id(0),
            tl.program_id(1).to(tl.int64),
            tl.program_id(2).to(tl.int64),
        )
    i_b, i_h = i_bh // H, i_bh % H

    if IS_VARLEN:
        i_tg = i_t
        i_n, i_t = (
            tl.load(chunk_indices + i_t * 2).to(tl.int32),
            tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64),
        )
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
    else:
        NT = tl.cdiv(T, BT)
        i_tg = i_b * NT + i_t
        bos, eos = i_b * T, i_b * T + T

    # offset calculation
    q += (bos * Hg + i_h // (H // Hg)) * K
    k += (bos * Hg + i_h // (H // Hg)) * K
    v += (bos * H + i_h) * V
    o += (bos * H + i_h) * V
    h += (i_tg * H + i_h).to(tl.int64) * V * K

    b_o = tl.zeros([BT, BV], dtype=tl.float32)
    b_A = tl.zeros([BT, BT], dtype=tl.float32)

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < T
    o_v = i_v * BV + tl.arange(0, BV)
    for i_k in range(tl.cdiv(K, BK)):
        o_k = i_k * BK + tl.arange(0, BK)
        m_k = o_k < K
        p_q = q + o_t[:, None] * (Hg * K) + o_k[None, :]
        p_k = k + o_k[:, None] + o_t[None, :] * (Hg * K)
        p_h = h + o_v[:, None] * K + o_k[None, :]
        # [BT, BK]
        b_q = tl.load(p_q, mask=m_t[:, None] & m_k[None, :], other=0.0)
        # [BK, BT]
        b_k = tl.load(p_k, mask=m_k[:, None] & m_t[None, :], other=0.0)
        # [BV, BK]
        b_h = tl.load(p_h, mask=(o_v[:, None] < V) & m_k[None, :], other=0.0)

        # [BT, BK] @ [BK, BV] -> [BT, BV]
        b_o += tl.dot(b_q, tl.trans(b_h))
        # [BT, BK] @ [BK, BT] -> [BT, BT]
        b_A += tl.dot(b_q, b_k)

    if USE_G:
        g += bos * H + i_h
        p_g = g + o_t * H
        b_g = tl.load(p_g, mask=m_t, other=0.0)
        b_o = b_o * exp(b_g)[:, None]
        b_A = b_A * exp(b_g[:, None] - b_g[None, :])

    m_A = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t)
    b_A = tl.where(m_A, b_A, 0)

    p_v = v + o_t[:, None] * (H * V) + o_v[None, :]
    p_o = o + o_t[:, None] * (H * V) + o_v[None, :]
    b_v = tl.load(p_v, mask=m_t[:, None] & (o_v < V)[None, :], other=0.0)

    # to fix mma -> mma layout conversion
    # already solved by triton v3.2 or higher
    b_o = b_o * scale + tl.dot(b_A.to(b_v.dtype), b_v) * scale
    if VEC4_STORE:
        store_2d_vec4_16bit(
            o, b_o, o_t, i_v * (BV // 4) + tl.arange(0, BV // 4), H * V, T, V, BT, BV
        )
    else:
        tl.store(
            p_o, b_o.to(p_o.dtype.element_ty), mask=m_t[:, None] & (o_v < V)[None, :]
        )


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,  # cumsum of log decay
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = FLA_CHUNK_SIZE,
    core_attn_out: torch.Tensor | None = None,
) -> torch.Tensor:
    B, T, Hg, K, V = *q.shape, v.shape[-1]
    H = v.shape[-2]
    BT = chunk_size
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
    NT = triton.cdiv(T, BT) if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = k.shape[-1] ** -0.5

    if core_attn_out is not None:
        assert core_attn_out.numel() >= v.numel(), (
            f"core_attn_out too small: {core_attn_out.numel()} < {v.numel()}"
        )
        o = core_attn_out[: v.numel()].view(*v.shape)
    else:
        o = torch.empty_like(v)

    args = dict(
        q=q,
        k=k,
        v=v,
        h=h,
        g=g,
        o=o,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        scale=scale,
        T=T,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
    )
    if use_cdna3_launchers:
        from .cdna3 import chunk_fwd_o_cdna3

        return chunk_fwd_o_cdna3(
            **args, num_chunks=NT, num_batch_heads=B * H, device=q.device.index
        )

    # Co-schedule all heads of a chunk; time-major order thrashes the RDNA
    # Infinity Cache on long prefills.
    head_first = is_rdna
    vec4_store = (
        is_rdna and V % 4 == 0 and o.element_size() == 2 and o.data_ptr() % 8 == 0
    )

    def grid(meta):
        if head_first:
            return (triton.cdiv(V, meta["BV"]), B * H, NT)
        return (triton.cdiv(V, meta["BV"]), NT, B * H)

    chunk_fwd_kernel_o[grid](
        **args,
        HEAD_FIRST=head_first,
        VEC4_STORE=vec4_store,
    )
    return o
