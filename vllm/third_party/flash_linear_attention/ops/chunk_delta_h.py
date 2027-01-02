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

from vllm import envs
from vllm.model_executor.layers.mamba.ops import gdn_chunk
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from .index import prepare_chunk_indices, prepare_chunk_offsets
from .op import exp, exp2
from .utils import (
    FLA_CHUNK_SIZE,
    is_low_shared_mem,
    use_cdna3_launchers,
    use_cuda_graph,
)

NUM_WARPS = [2, 4, 8, 16]
# Triton's AMD backend fails to lower this kernel with num_stages=4.
# gfx1250 needs num_stages=1 on top of that: any deeper pipeline corrupts the
# recurrent state and accuracy drops to zero. Root cause not established.
if torch.version.hip:
    from vllm.platforms.rocm import on_gfx1250

    _CHUNK_DELTA_H_NUM_STAGES = [1] if on_gfx1250() else [2, 3]
else:
    _CHUNK_DELTA_H_NUM_STAGES = [2, 3, 4]


def _is_low_smem_config(cfg) -> bool:
    return cfg.kwargs.get("BV") == 16 and cfg.num_warps == 8 and cfg.num_stages == 2


def _build_configs():
    configs = [
        triton.Config({"BV": BV}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in [2, 4]
        for num_stages in _CHUNK_DELTA_H_NUM_STAGES
        for BV in [32, 64]
    ]
    if not torch.version.hip:
        # The autotuner is warmed up with T=64 and its key omits T, so the
        # winning config for that tiny shape gets locked in for all prefill
        # lengths. BV=16 with 8 warps gives much better occupancy on low-smem
        # devices for Qwen4 GDN prefill shapes.
        configs.append(triton.Config({"BV": 16}, num_warps=8, num_stages=2))
    return configs


def _tensor_device_index(named_args) -> int:
    for value in named_args.values():
        if isinstance(value, torch.Tensor) and value.is_cuda:
            return value.get_device()
    return 0


def _prune_configs(configs, named_args, **kwargs):
    args = {**named_args, **kwargs}
    # The low-smem preference is tuned for the 128-dim chunk layout used by
    # Qwen4 GDN prefill; other shapes keep the stock config search.
    low_smem = (
        not torch.version.hip
        and current_platform.is_cuda()
        and args.get("K") == 128
        and args.get("V") == 128
        and args.get("BT") == 64
        and is_low_shared_mem(tensor_idx=_tensor_device_index(args))
    )
    if low_smem:
        configs = [c for c in configs if _is_low_smem_config(c)]
    else:
        configs = [c for c in configs if not _is_low_smem_config(c)]
    # Batch invariance: on sm100, num_warps=4 and num_warps=2 use different
    # MMA instructions that round differently. Cold prefills and prefix-cache
    # hits get separate autotune keys, so each could pick a different one.
    if envs.VLLM_BATCH_INVARIANT:
        configs = [c for c in configs if c.num_warps == 4]
        if not configs and low_smem:
            # The low-smem config uses 8 warps; keep the batch-invariant
            # stock configs instead of overriding the rounding contract.
            configs = [
                c
                for c in _build_configs()
                if not _is_low_smem_config(c) and c.num_warps == 4
            ]
    # With K > 64 the 2-warp BV=64 tile spills the recurrent state to local
    # memory. Benchmarking it on a cold autotune cache reserves about 1.4 GiB
    # of device memory (A100), which memory profiling takes from the KV cache.
    if current_platform.is_cuda() and (args.get("K") or 0) > 64:
        configs = [
            c for c in configs if not (c.num_warps == 2 and c.kwargs["BV"] == 64)
        ]
    return configs


@triton.heuristics(
    {
        "USE_G": lambda args: args["g"] is not None,
        "USE_GK": lambda args: args["gk"] is not None,
        "USE_INITIAL_STATE": lambda args: args["h0"] is not None,
        "STORE_FINAL_STATE": lambda args: args["ht"] is not None,
        "SAVE_NEW_VALUE": lambda args: args["v_new"] is not None,
        "IS_VARLEN": lambda args: args["cu_seqlens"] is not None,
        "STORE_CHECKPOINT": lambda args: args["checkpoint_offsets"] is not None,
    }
)
@triton.autotune(
    configs=_build_configs(),
    key=["H", "K", "V", "BT", "DEVICE_INDEX"],
    prune_configs_by={"early_config_prune": _prune_configs},
    use_cuda_graph=use_cuda_graph,
)
@triton.jit(
    do_not_specialize=["T", "DEVICE_INDEX"],
    do_not_specialize_on_alignment=[
        "cu_seqlens",
        "chunk_offsets",
        "checkpoint_offsets",
    ],
)
def chunk_gated_delta_rule_fwd_kernel_h_blockdim64(
    k,
    v,
    w,
    v_new,
    g,
    gk,
    h,
    h0,
    ht,
    cu_seqlens,
    chunk_offsets,
    checkpoint_state,
    checkpoint_offsets,
    T,
    DEVICE_INDEX,
    H: tl.constexpr,
    Hg: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BV: tl.constexpr,
    USE_G: tl.constexpr,
    USE_GK: tl.constexpr,
    USE_INITIAL_STATE: tl.constexpr,
    STORE_FINAL_STATE: tl.constexpr,
    SAVE_NEW_VALUE: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STORE_CHECKPOINT: tl.constexpr,
    USE_EXP2: tl.constexpr,
):
    i_v, i_h, i_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_nh = i_n * H + i_h
    if IS_VARLEN:
        bos, eos = (
            tl.load(cu_seqlens + i_n).to(tl.int32),
            tl.load(cu_seqlens + i_n + 1).to(tl.int32),
        )
        T = eos - bos
        NT = tl.cdiv(T, BT)
        boh = tl.load(chunk_offsets + i_n).to(tl.int32)
    else:
        bos, eos = i_n * T, i_n * T + T
        NT = tl.cdiv(T, BT)
        boh = i_n * NT

    # [BV, BK]
    b_h1 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 64:
        b_h2 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 128:
        b_h3 = tl.zeros([BV, 64], dtype=tl.float32)
    if K > 192:
        b_h4 = tl.zeros([BV, 64], dtype=tl.float32)

    # calculate offset
    # Cast before multiplying: the products overflow int32 for long batches.
    h += (boh * H + i_h).to(tl.int64) * V * K
    v += (bos * H + i_h).to(tl.int64) * V
    k += (bos * Hg + i_h // (H // Hg)).to(tl.int64) * K
    w += (bos * H + i_h).to(tl.int64) * K
    if SAVE_NEW_VALUE:
        v_new += (bos * H + i_h).to(tl.int64) * V
    stride_v = H * V
    stride_h = H * V * K
    stride_k = Hg * K
    stride_w = H * K
    if USE_INITIAL_STATE:
        h0 = h0 + i_nh.to(tl.int64) * V * K
    if STORE_FINAL_STATE:
        ht = ht + i_nh.to(tl.int64) * V * K
    if STORE_CHECKPOINT:
        # The state after o_c tokens is the one entering chunk o_c / BT. Only
        # offsets on a chunk boundary strictly inside the sequence are stored.
        o_c = tl.load(checkpoint_offsets + i_n).to(tl.int32)
        i_c = tl.where((o_c > 0) & (o_c % BT == 0) & (o_c < T), o_c // BT, -1)
        checkpoint_state = checkpoint_state + i_nh.to(tl.int64) * V * K

    # load initial state
    o_v = i_v * BV + tl.arange(0, BV)
    m_v = o_v < V
    o_k1 = tl.arange(0, 64)
    m_k1 = o_k1 < K
    o_k2 = 64 + o_k1
    m_k2 = o_k2 < K
    o_k3 = 128 + o_k1
    m_k3 = o_k3 < K
    o_k4 = 192 + o_k1
    m_k4 = o_k4 < K
    if USE_INITIAL_STATE:
        p_h0_1 = h0 + o_v[:, None] * K + o_k1[None, :]
        m_h0_1 = m_v[:, None] & m_k1[None, :]
        b_h1 += tl.load(p_h0_1, mask=m_h0_1, other=0.0).to(tl.float32)
        if K > 64:
            p_h0_2 = h0 + o_v[:, None] * K + o_k2[None, :]
            m_h0_2 = m_v[:, None] & m_k2[None, :]
            b_h2 += tl.load(p_h0_2, mask=m_h0_2, other=0.0).to(tl.float32)
        if K > 128:
            p_h0_3 = h0 + o_v[:, None] * K + o_k3[None, :]
            m_h0_3 = m_v[:, None] & m_k3[None, :]
            b_h3 += tl.load(p_h0_3, mask=m_h0_3, other=0.0).to(tl.float32)
        if K > 192:
            p_h0_4 = h0 + o_v[:, None] * K + o_k4[None, :]
            m_h0_4 = m_v[:, None] & m_k4[None, :]
            b_h4 += tl.load(p_h0_4, mask=m_h0_4, other=0.0).to(tl.float32)

    # main recurrence
    for i_t in range(NT):
        o_t = (i_t * BT + tl.arange(0, BT)).to(tl.int64)
        m_t = o_t < T
        p_h1 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k1[None, :]
        m_h1 = m_v[:, None] & m_k1[None, :]
        tl.store(p_h1, b_h1.to(p_h1.dtype.element_ty), mask=m_h1)
        if K > 64:
            p_h2 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k2[None, :]
            m_h2 = m_v[:, None] & m_k2[None, :]
            tl.store(p_h2, b_h2.to(p_h2.dtype.element_ty), mask=m_h2)
        if K > 128:
            p_h3 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k3[None, :]
            m_h3 = m_v[:, None] & m_k3[None, :]
            tl.store(p_h3, b_h3.to(p_h3.dtype.element_ty), mask=m_h3)
        if K > 192:
            p_h4 = h + i_t.to(tl.int64) * stride_h + o_v[:, None] * K + o_k4[None, :]
            m_h4 = m_v[:, None] & m_k4[None, :]
            tl.store(p_h4, b_h4.to(p_h4.dtype.element_ty), mask=m_h4)
        if STORE_CHECKPOINT:
            if i_t == i_c:
                # From the fp32 accumulator, unlike h.
                p_c = checkpoint_state + o_v[:, None] * K + o_k1[None, :]
                tl.store(p_c, b_h1.to(p_c.dtype.element_ty), mask=m_h1)
                if K > 64:
                    p_c = checkpoint_state + o_v[:, None] * K + o_k2[None, :]
                    tl.store(p_c, b_h2.to(p_c.dtype.element_ty), mask=m_h2)
                if K > 128:
                    p_c = checkpoint_state + o_v[:, None] * K + o_k3[None, :]
                    tl.store(p_c, b_h3.to(p_c.dtype.element_ty), mask=m_h3)
                if K > 192:
                    p_c = checkpoint_state + o_v[:, None] * K + o_k4[None, :]
                    tl.store(p_c, b_h4.to(p_c.dtype.element_ty), mask=m_h4)

        p_w = w + o_t[:, None] * stride_w + o_k1[None, :]
        b_w = tl.load(p_w, mask=m_t[:, None] & m_k1[None, :], other=0.0)
        b_v = tl.dot(b_w, tl.trans(b_h1).to(b_w.dtype))
        if K > 64:
            p_w = w + o_t[:, None] * stride_w + o_k2[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k2[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h2).to(b_w.dtype))
        if K > 128:
            p_w = w + o_t[:, None] * stride_w + o_k3[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k3[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h3).to(b_w.dtype))
        if K > 192:
            p_w = w + o_t[:, None] * stride_w + o_k4[None, :]
            b_w = tl.load(p_w, mask=m_t[:, None] & m_k4[None, :], other=0.0)
            b_v += tl.dot(b_w, tl.trans(b_h4).to(b_w.dtype))
        p_v = v + o_t[:, None] * stride_v + o_v[None, :]
        b_v = tl.load(p_v, mask=m_t[:, None] & m_v[None, :], other=0.0) - b_v

        if SAVE_NEW_VALUE:
            p_v = v_new + o_t[:, None] * stride_v + o_v[None, :]
            tl.store(
                p_v, b_v.to(p_v.dtype.element_ty), mask=m_t[:, None] & m_v[None, :]
            )

        last_idx = min((i_t.to(tl.int64) + 1) * BT, T) - 1
        if USE_G:
            b_g_last = tl.load(g + bos * H + last_idx * H + i_h)
            p_g = g + bos * H + i_h + o_t * H
            b_g = tl.load(p_g, mask=m_t, other=0.0)
            if USE_EXP2:
                b_v = b_v * tl.where(m_t, exp2(b_g_last - b_g), 0)[:, None]
                b_g_last = exp2(b_g_last)
            else:
                b_v = b_v * tl.where(m_t, exp(b_g_last - b_g), 0)[:, None]
                b_g_last = exp(b_g_last)
            b_h1 *= b_g_last
            if K > 64:
                b_h2 *= b_g_last
            if K > 128:
                b_h3 *= b_g_last
            if K > 192:
                b_h4 *= b_g_last

        if USE_GK:
            o_k1 = tl.arange(0, 64)
            b_gk_last1 = tl.load(
                gk + (bos + last_idx) * H * K + i_h * K + o_k1,
                mask=(o_k1 < K),
                other=0.0,
            )
            if USE_EXP2:
                b_h1 *= exp2(b_gk_last1)[None, :]
            else:
                b_h1 *= exp(b_gk_last1)[None, :]
            if K > 64:
                b_gk_last2 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k2,
                    mask=(o_k2 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h2 *= exp2(b_gk_last2)[None, :]
                else:
                    b_h2 *= exp(b_gk_last2)[None, :]
            if K > 128:
                b_gk_last3 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k3,
                    mask=(o_k3 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h3 *= exp2(b_gk_last3)[None, :]
                else:
                    b_h3 *= exp(b_gk_last3)[None, :]
            if K > 192:
                b_gk_last4 = tl.load(
                    gk + (bos + last_idx) * H * K + i_h * K + o_k4,
                    mask=(o_k4 < K),
                    other=0.0,
                )
                if USE_EXP2:
                    b_h4 *= exp2(b_gk_last4)[None, :]
                else:
                    b_h4 *= exp(b_gk_last4)[None, :]
        b_v = b_v.to(k.dtype.element_ty)

        p_k = k + o_k1[:, None] + o_t[None, :] * stride_k
        b_k = tl.load(p_k, mask=m_k1[:, None] & m_t[None, :], other=0.0)
        b_h1 += tl.trans(tl.dot(b_k, b_v))
        if K > 64:
            p_k = k + o_k2[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k2[:, None] & m_t[None, :], other=0.0)
            b_h2 += tl.trans(tl.dot(b_k, b_v))
        if K > 128:
            p_k = k + o_k3[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k3[:, None] & m_t[None, :], other=0.0)
            b_h3 += tl.trans(tl.dot(b_k, b_v))
        if K > 192:
            p_k = k + o_k4[:, None] + o_t[None, :] * stride_k
            b_k = tl.load(p_k, mask=m_k4[:, None] & m_t[None, :], other=0.0)
            b_h4 += tl.trans(tl.dot(b_k, b_v))
    # epilogue
    if STORE_FINAL_STATE:
        p_ht = ht + o_v[:, None] * K + o_k1[None, :]
        m_ht = m_v[:, None] & m_k1[None, :]
        tl.store(p_ht, b_h1.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > 64:
            p_ht = ht + o_v[:, None] * K + o_k2[None, :]
            m_ht = m_v[:, None] & m_k2[None, :]
            tl.store(p_ht, b_h2.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > 128:
            p_ht = ht + o_v[:, None] * K + o_k3[None, :]
            m_ht = m_v[:, None] & m_k3[None, :]
            tl.store(p_ht, b_h3.to(p_ht.dtype.element_ty), mask=m_ht)
        if K > 192:
            p_ht = ht + o_v[:, None] * K + o_k4[None, :]
            m_ht = m_v[:, None] & m_k4[None, :]
            tl.store(p_ht, b_h4.to(p_ht.dtype.element_ty), mask=m_ht)


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = FLA_CHUNK_SIZE,
    save_new_value: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    use_exp2: bool = False,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run the chunk-state recurrence.

    Args:
        checkpoint_state: Contiguous `[N, H, V, K]` buffer; row `n` receives
            sequence `n`'s state after `checkpoint_offsets[n]` tokens.
        checkpoint_offsets: `[N]` token offset into each sequence; `0` for
            none. Only multiples of `chunk_size` below the sequence length are
            stored, and other rows are left untouched.

    Returns:
        The per-chunk states, the new values if `save_new_value`, and the final
        state if `output_final_state`.
    """
    # This kernel is slightly different from fla to support Q/K with different head numbers.
    # In fla, Q/K always have the same head number, so Hg is always equal to H.
    B, T, Hg, K, V = *k.shape, u.shape[-1]
    H = u.shape[-2]
    BT = chunk_size

    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    # N: the actual number of sequences in the batch with either equal or variable lengths
    if cu_seqlens is None:
        N, NT, chunk_offsets = B, triton.cdiv(T, BT), None
    else:
        N, NT = len(cu_seqlens) - 1, len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, BT)
    assert K <= 256, "current kernel does not support head dimension larger than 256."

    h = k.new_empty(B, NT, H, V, K)
    final_state = (
        k.new_empty(N, H, V, K, dtype=torch.float32) if output_final_state else None
    )

    v_new = torch.empty_like(u) if save_new_value else None

    if gdn_chunk.delta_h_supported(
        k,
        w,
        u,
        g,
        h,
        v_new,
        initial_state,
        final_state,
        cu_seqlens,
        chunk_offsets,
        chunk_indices,
        save_new_value=save_new_value,
        gk=gk,
        use_exp2=use_exp2,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets,
        chunk_size=BT,
    ):
        gdn_chunk.delta_h(
            k,
            w,
            u,
            g,
            h,
            v_new,
            initial_state,
            final_state,
            cu_seqlens,
            chunk_offsets,
            chunk_indices,
            checkpoint_state=checkpoint_state,
            checkpoint_offsets=checkpoint_offsets,
            chunk_size=BT,
        )
        return h, v_new, final_state

    def grid(meta):
        return (triton.cdiv(V, meta["BV"]), H, N)

    args = dict(
        k=k,
        v=u,
        w=w,
        v_new=v_new,
        g=g,
        gk=gk,
        h=h,
        h0=initial_state,
        ht=final_state,
        cu_seqlens=cu_seqlens,
        chunk_offsets=chunk_offsets,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets,
        T=T,
        DEVICE_INDEX=k.get_device() if k.is_cuda else 0,
        H=H,
        Hg=Hg,
        K=K,
        V=V,
        BT=BT,
        USE_EXP2=use_exp2,
    )
    if use_cdna3_launchers:
        from .cdna3 import chunk_gated_delta_rule_fwd_h_cdna3

        chunk_gated_delta_rule_fwd_h_cdna3(grid, args, num_seq_heads=N * H)
    else:
        chunk_gated_delta_rule_fwd_kernel_h_blockdim64[grid](**args)
    return h, v_new, final_state
