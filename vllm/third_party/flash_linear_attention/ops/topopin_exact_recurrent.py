# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# ruff: noqa: E501

import os

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

from .op import exp, log


@triton.jit
def fused_recurrent_gated_delta_rule_packed_decode_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    ssm_state_indices,
    scale,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    SPLIT_BATCH_HEAD_GRID: tl.constexpr,
):
    if SPLIT_BATCH_HEAD_GRID:
        i_v, i_hv, i_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    else:
        i_v, i_nh = tl.program_id(0), tl.program_id(1)
        i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
    p_o = o + (i_n * HV + i_hv) * V + o_v

    # Skip if state index is invalid (NULL_BLOCK_ID=0)
    if state_idx <= 0:
        zero = tl.zeros([BV], dtype=tl.float32).to(p_o.dtype.element_ty)
        tl.store(p_o, zero, mask=mask_v)
        return

    p_h0 = h0 + state_idx * stride_init_state_token
    p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    b_h = tl.load(p_h0, mask=mask_h, other=0).to(tl.float32)

    p_mixed = mixed_qkv + i_n * stride_mixed_qkv_tok
    q_off = i_h * K + o_k
    k_off = (H * K) + i_h * K + o_k
    v_off = (2 * H * K) + i_hv * V + o_v
    b_q = tl.load(p_mixed + q_off, mask=mask_k, other=0).to(tl.float32)
    b_k = tl.load(p_mixed + k_off, mask=mask_k, other=0).to(tl.float32)
    b_v = tl.load(p_mixed + v_off, mask=mask_v, other=0).to(tl.float32)

    if USE_QK_L2NORM_IN_KERNEL:
        b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
        b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
    b_q = b_q * scale

    a_val = tl.load(a + i_n * stride_a_tok + i_hv).to(tl.float32)
    b_val = tl.load(b + i_n * stride_b_tok + i_hv).to(tl.float32)
    A_log_val = tl.load(A_log + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)
    x = a_val + dt_bias_val
    softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
    g_val = -tl.exp(A_log_val) * softplus_x
    beta_val = tl.sigmoid(b_val)

    b_h *= exp(g_val)
    b_v -= tl.sum(b_h * b_k[None, :], 1)
    b_v *= beta_val
    b_h += b_v[:, None] * b_k[None, :]
    b_o = tl.sum(b_h * b_q[None, :], 1)
    tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

    p_ht = ht + state_idx * stride_final_state_token
    p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


def fused_recurrent_gated_delta_rule_packed_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    if mixed_qkv.ndim != 2:
        raise ValueError(
            f"`mixed_qkv` must be a 2D tensor (got ndim={mixed_qkv.ndim})."
        )
    if mixed_qkv.stride(-1) != 1:
        raise ValueError("`mixed_qkv` must be contiguous in the last dim.")
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError(
            f"`a` and `b` must be 2D tensors (got a.ndim={a.ndim}, b.ndim={b.ndim})."
        )
    if a.stride(-1) != 1 or b.stride(-1) != 1:
        raise ValueError("`a`/`b` must be contiguous in the last dim.")
    if A_log.ndim != 1 or dt_bias.ndim != 1:
        raise ValueError("`A_log`/`dt_bias` must be 1D tensors.")
    if A_log.stride(0) != 1 or dt_bias.stride(0) != 1:
        raise ValueError("`A_log`/`dt_bias` must be contiguous.")
    if ssm_state_indices.ndim != 1:
        raise ValueError(
            f"`ssm_state_indices` must be 1D for packed decode (got ndim={ssm_state_indices.ndim})."
        )
    if not out.is_contiguous():
        raise ValueError("`out` must be contiguous.")

    dev = mixed_qkv.device
    if (
        a.device != dev
        or b.device != dev
        or A_log.device != dev
        or dt_bias.device != dev
        or initial_state.device != dev
        or out.device != dev
        or ssm_state_indices.device != dev
    ):
        raise ValueError("All inputs must be on the same device.")

    B = mixed_qkv.shape[0]
    if a.shape[0] != B or b.shape[0] != B:
        raise ValueError(
            "Mismatched batch sizes: "
            f"mixed_qkv.shape[0]={B}, a.shape[0]={a.shape[0]}, b.shape[0]={b.shape[0]}."
        )
    if ssm_state_indices.shape[0] != B:
        raise ValueError(
            f"`ssm_state_indices` must have shape [B] (got {tuple(ssm_state_indices.shape)}; expected ({B},))."
        )

    if initial_state.ndim != 4:
        raise ValueError(
            f"`initial_state` must be a 4D tensor (got ndim={initial_state.ndim})."
        )
    if initial_state.stride(-1) != 1:
        raise ValueError("`initial_state` must be contiguous in the last dim.")
    HV, V, K = initial_state.shape[-3:]
    if a.shape[1] != HV or b.shape[1] != HV:
        raise ValueError(
            f"`a`/`b` must have shape [B, HV] with HV={HV} (got a.shape={tuple(a.shape)}, b.shape={tuple(b.shape)})."
        )
    if A_log.numel() != HV or dt_bias.numel() != HV:
        raise ValueError(
            f"`A_log` and `dt_bias` must have {HV} elements (got A_log.numel()={A_log.numel()}, dt_bias.numel()={dt_bias.numel()})."
        )
    if out.shape != (B, 1, HV, V):
        raise ValueError(
            f"`out` must have shape {(B, 1, HV, V)} (got out.shape={tuple(out.shape)})."
        )

    qkv_dim = mixed_qkv.shape[1]
    qk_dim = qkv_dim - HV * V
    if qk_dim <= 0 or qk_dim % 2 != 0:
        raise ValueError(
            f"Invalid packed `mixed_qkv` last dim={qkv_dim} for HV={HV}, V={V}."
        )
    q_dim = qk_dim // 2
    if q_dim % K != 0:
        raise ValueError(f"Invalid packed Q size {q_dim}: must be divisible by K={K}.")
    H = q_dim // K
    if H <= 0 or HV % H != 0:
        raise ValueError(
            f"Invalid head config inferred from mixed_qkv: H={H}, HV={HV}."
        )

    BK = triton.next_power_of_2(K)
    if triton.cdiv(K, BK) != 1:
        raise ValueError(
            f"Packed decode kernel only supports NK=1 (got K={K}, BK={BK})."
        )
    BV = min(triton.next_power_of_2(V), 32)
    if (
        K == V == 128
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(100, device_id=dev.index)
    ):
        from vllm import envs

        # Tuned on GB300; validated on GB200 and with 148 SMs.
        # MRv2 decode warmup/graph capture compiles the reachable BV variants.
        if B * HV <= 64 and not envs.VLLM_BATCH_INVARIANT:
            BV = 4
        elif initial_state.dtype == torch.float32:
            BV = 8
    elif (
        K == V == 128
        and initial_state.dtype == torch.float32
        and current_platform.is_cuda()
        and current_platform.is_device_capability(90, device_id=dev.index)
    ):
        # Tuned on H200: with an FP32 state BV=4 is fastest at every measured shape.
        # No BF16-state tile wins everywhere on SM90, so BF16 keeps 32.
        BV = 4
    num_stages = 3
    num_warps = 1

    stride_mixed_qkv_tok = mixed_qkv.stride(0)
    stride_a_tok = a.stride(0)
    stride_b_tok = b.stride(0)
    stride_init_state_token = initial_state.stride(0)
    stride_final_state_token = initial_state.stride(0)
    stride_indices_seq = ssm_state_indices.stride(0)

    NV = triton.cdiv(V, BV)
    # CUDA limits grid Y/Z dimensions to 65535.
    split_batch_head_grid = B * HV > 65535
    grid = (NV, HV, B) if split_batch_head_grid else (NV, B * HV)
    fused_recurrent_gated_delta_rule_packed_decode_kernel[grid](
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        o=out,
        h0=initial_state,
        ht=initial_state,
        ssm_state_indices=ssm_state_indices,
        scale=scale,
        stride_mixed_qkv_tok=stride_mixed_qkv_tok,
        stride_a_tok=stride_a_tok,
        stride_b_tok=stride_b_tok,
        stride_init_state_token=stride_init_state_token,
        stride_final_state_token=stride_final_state_token,
        stride_indices_seq=stride_indices_seq,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        SOFTPLUS_THRESHOLD=20.0,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        SPLIT_BATCH_HEAD_GRID=split_batch_head_grid,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out, initial_state


@triton.jit
def _gdn_varlen_prep_kernel(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    prep,
    scale,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
):
    # One warp per Q/K head matches packed decode's aligned reduction layout.
    # The last warp handles all gates for this token.
    t, h = tl.program_id(0).to(tl.int64), tl.program_id(1)
    p = prep + t * (2 * H * K + 2 * HV)
    if h == H:
        v = tl.arange(0, HV)
        x = tl.load(a + t * stride_a_tok + v).to(tl.float32)
        x += tl.load(dt_bias + v).to(tl.float32)
        softplus_x = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
        g = -tl.exp(tl.load(A_log + v).to(tl.float32)) * softplus_x
        beta = tl.sigmoid(tl.load(b + t * stride_b_tok + v).to(tl.float32))
        tl.store(p + 2 * H * K + v, exp(g))
        tl.store(p + 2 * H * K + HV + v, beta)
    else:
        off = h * K + tl.arange(0, K)
        inp = mixed_qkv + t * (2 * H * K + HV * V)
        q = tl.load(inp + off).to(tl.float32)
        k = tl.load(inp + H * K + off).to(tl.float32)
        q = q / tl.sqrt(tl.sum(q * q) + 1e-6)
        k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
        tl.store(p + off, q * scale)
        tl.store(p + H * K + off, k)


@triton.jit
def _packed_dot(state, vec, BV: tl.constexpr, BK: tl.constexpr):
    # Packed decode rounds the odd product before fusing the even one.
    # A plain sum of products can contract the other way in loop tails.
    even, odd = tl.split(tl.reshape(state, (BV, BK // 2, 2)))
    x, y = tl.split(tl.reshape(vec, (BK // 2, 2)))
    x = tl.broadcast_to(x[None, :], (BV, BK // 2))
    return tl.sum(tl.fma(even, x, odd * y[None, :]), 1)


@triton.heuristics(
    {
        "PREP": lambda args: args["prep"] is not None,
        "USE_TOKEN_INDX": lambda args: args["token_indx"] is not None,
        "USE_INITIAL_STATE_MASK": lambda args: args["has_initial_state"] is not None,
        "HAS_CHECKPOINT": lambda args: args["ckpt_offsets"] is not None,
    }
)
@triton.jit(
    do_not_specialize_on_alignment=[
        "a",
        "b",
        "A_log",
        "dt_bias",
        "cu_seqlens",
        "token_indx",
        "ssm_state_indices",
        "has_initial_state",
        "ckpt_offsets",
        "ckpt_state_indices",
    ]
)
def fused_recurrent_gated_delta_rule_packed_varlen_kernel(
    mixed_qkv,
    prep,
    a,
    b,
    A_log,
    dt_bias,
    o,
    h0,
    ht,
    ckpt_base,
    ckpt_stride: tl.constexpr,
    cu_seqlens,
    token_indx,
    ssm_state_indices,
    has_initial_state,
    ckpt_offsets,
    ckpt_state_indices,
    scale,
    stride_mixed_qkv_tok: tl.constexpr,
    stride_a_tok: tl.constexpr,
    stride_b_tok: tl.constexpr,
    stride_o_tok: tl.constexpr,
    stride_init_state_token: tl.constexpr,
    stride_final_state_token: tl.constexpr,
    stride_indices_seq: tl.constexpr,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    USE_QK_L2NORM_IN_KERNEL: tl.constexpr,
    PREP: tl.constexpr,
    USE_TOKEN_INDX: tl.constexpr,
    USE_INITIAL_STATE_MASK: tl.constexpr,
    HAS_CHECKPOINT: tl.constexpr,
    SPLIT_BATCH_HEAD_GRID: tl.constexpr,
):
    if SPLIT_BATCH_HEAD_GRID:
        i_v, i_hv, i_n = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    else:
        i_v, i_nh = tl.program_id(0), tl.program_id(1)
        i_n, i_hv = i_nh // HV, i_nh % HV
    i_h = i_hv // (HV // H)

    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)
    if eos <= bos:
        return

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    mask_k = o_k < K
    mask_v = o_v < V
    mask_h = mask_v[:, None] & mask_k[None, :]

    state_idx = tl.load(ssm_state_indices + i_n * stride_indices_seq).to(tl.int64)
    if state_idx <= 0:
        zero = tl.zeros([BV], dtype=tl.float32).to(o.dtype.element_ty)
        for i_t in range(bos, eos):
            tok_idx = tl.load(token_indx + i_t).to(tl.int64) if USE_TOKEN_INDX else i_t
            p_o = o + tok_idx * stride_o_tok + i_hv * V + o_v
            tl.store(p_o, zero, mask=mask_v)
        return

    p_h0 = h0 + state_idx * stride_init_state_token
    p_h0 = p_h0 + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    mask_h0 = mask_h
    if USE_INITIAL_STATE_MASK:
        mask_h0 = mask_h0 & (tl.load(has_initial_state + i_n) != 0)
    b_h = tl.load(p_h0, mask=mask_h0, other=0).to(tl.float32)

    q_off = i_h * K + o_k
    k_off = (H * K) + i_h * K + o_k
    v_off = (2 * H * K) + i_hv * V + o_v
    A_log_val = tl.load(A_log + i_hv).to(tl.float32)
    dt_bias_val = tl.load(dt_bias + i_hv).to(tl.float32)

    ckpt_off = tl.load(ckpt_offsets + i_n).to(tl.int64) if HAS_CHECKPOINT else 0
    ckpt_idx = tl.load(ckpt_state_indices + i_n).to(tl.int64) if HAS_CHECKPOINT else 0
    ckpt_t = bos + ckpt_off - 1

    for i_t in tl.range(
        bos,
        eos,
        num_stages=3 if PREP else None,
        loop_unroll_factor=4 if PREP else None,
    ):
        tok_idx = tl.load(token_indx + i_t).to(tl.int64) if USE_TOKEN_INDX else i_t
        p_mixed = mixed_qkv + tok_idx * stride_mixed_qkv_tok
        b_v = tl.load(p_mixed + v_off, mask=mask_v, other=0).to(tl.float32)
        if PREP:
            p = prep + tok_idx * (2 * H * K + 2 * HV)
            b_q = tl.load(p + q_off)
            b_k = tl.load(p + k_off)
            decay = tl.load(p + 2 * H * K + i_hv)
            beta_val = tl.load(p + 2 * H * K + HV + i_hv)
            b_h *= decay
            b_v -= _packed_dot(b_h, b_k, BV, BK)
        else:
            b_q = tl.load(p_mixed + q_off, mask=mask_k, other=0).to(tl.float32)
            b_k = tl.load(p_mixed + k_off, mask=mask_k, other=0).to(tl.float32)

            if USE_QK_L2NORM_IN_KERNEL:
                b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + 1e-6)
                b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + 1e-6)
            b_q = b_q * scale

            a_val = tl.load(a + tok_idx * stride_a_tok + i_hv).to(tl.float32)
            b_val = tl.load(b + tok_idx * stride_b_tok + i_hv).to(tl.float32)
            x = a_val + dt_bias_val
            softplus_x = tl.where(x <= SOFTPLUS_THRESHOLD, tl.log(1.0 + tl.exp(x)), x)
            g_val = -tl.exp(A_log_val) * softplus_x
            beta_val = tl.sigmoid(b_val)

            b_h *= exp(g_val)
            b_v -= tl.sum(b_h * b_k[None, :], 1)
        b_v *= beta_val
        b_h += b_v[:, None] * b_k[None, :]
        p_o = o + tok_idx * stride_o_tok + i_hv * V + o_v
        if PREP:
            b_o = _packed_dot(b_h, b_q, BV, BK)
            # Each lane holds the same reduction. Store from lane zero to
            # avoid a shared-memory layout conversion on every token.
            lane = tl.arange(0, 32)[None, :]
            tl.store(
                p_o[:, None] + lane,
                b_o[:, None].to(p_o.dtype.element_ty),
                mask=mask_v[:, None] & (lane == 0),
            )
        else:
            b_o = tl.sum(b_h * b_q[None, :], 1)
            tl.store(p_o, b_o.to(p_o.dtype.element_ty), mask=mask_v)

        if HAS_CHECKPOINT:
            if (ckpt_off > 0) and (i_t == ckpt_t) and (ckpt_idx > 0):
                p_ckpt = (
                    ckpt_base
                    + ckpt_idx * ckpt_stride
                    + i_hv * V * K
                    + o_v[:, None] * K
                    + o_k[None, :]
                )
                tl.store(p_ckpt, b_h.to(p_ckpt.dtype.element_ty), mask=mask_h)

    p_ht = ht + state_idx * stride_final_state_token
    p_ht = p_ht + i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    tl.store(p_ht, b_h.to(p_ht.dtype.element_ty), mask=mask_h)


def fused_recurrent_gated_delta_rule_packed_varlen(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens: torch.Tensor,
    ssm_state_indices: torch.Tensor,
    token_indx: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = False,
    ckpt_offsets: torch.Tensor | None = None,
    ckpt_state_indices: torch.Tensor | None = None,
    identity_token_order: bool = False,
    checkpoint_scratch: torch.Tensor | None = None,
    allow_prepared: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Varlen multi-token sibling of `fused_recurrent_gated_delta_rule_packed_decode`.

    Shares the exact per-token reduction layout (`BV`, `num_warps=1`, L2 norm
    and gating arithmetic) with `packed_decode`, while advancing `T` stream
    tokens per sequence in FP32 registers and writing `out` directly at
    `token_indx` (or `[0..total_stream_tokens)` when `token_indx` is None).
    Pass `identity_token_order` only when metadata guarantees a dense stream.
    """
    N = int(cu_seqlens.numel()) - 1
    if N <= 0:
        return out, initial_state
    if mixed_qkv.stride(-1) != 1:
        mixed_qkv = mixed_qkv.contiguous()
    if a.stride(-1) != 1:
        a = a.contiguous()
    if b.stride(-1) != 1:
        b = b.contiguous()
    if out.ndim == 4:
        assert out.shape[1] == 1
        out_view = out.squeeze(1)
    else:
        out_view = out
    assert out_view.ndim == 3 and out_view.stride(-1) == 1

    dev = mixed_qkv.device
    HV, V, K = initial_state.shape[-3:]
    qkv_dim = mixed_qkv.shape[1]
    H = (qkv_dim - HV * V) // (2 * K)
    BK = triton.next_power_of_2(K)
    assert triton.cdiv(K, BK) == 1

    from vllm import envs

    sm90 = (
        K == V == 128
        and initial_state.dtype == torch.float32
        and current_platform.is_cuda()
        and current_platform.is_device_capability(90, device_id=dev.index)
    )
    BV = min(triton.next_power_of_2(V), 32)
    if (
        K == V == 128
        and current_platform.is_cuda()
        and current_platform.is_device_capability_family(100, device_id=dev.index)
    ):
        if N * HV <= 64 and not envs.VLLM_BATCH_INVARIANT:
            BV = 4
        elif initial_state.dtype == torch.float32:
            BV = 8
    elif sm90:
        BV = 4
    num_stages = 3
    num_warps = 1
    bv_override = int(os.environ.get("VLLM_GDN_VARLEN_BV", "0"))
    if bv_override > 0:
        BV = bv_override
    warps_override = int(os.environ.get("VLLM_GDN_VARLEN_NUM_WARPS", "0"))
    if warps_override > 0:
        num_warps = warps_override

    checkpoint_base = initial_state
    if checkpoint_scratch is not None:
        if (ckpt_offsets is None or ckpt_state_indices is None
            or checkpoint_scratch.dtype != initial_state.dtype
            or checkpoint_scratch.device != initial_state.device
            or checkpoint_scratch.shape[1:] != initial_state.shape[1:]
            or checkpoint_scratch.shape[0] < N + 1
            or checkpoint_scratch.stride()[1:] != initial_state.stride()[1:]
            or not checkpoint_scratch.is_contiguous()
            or checkpoint_scratch.untyped_storage().data_ptr() == initial_state.untyped_storage().data_ptr()):
            raise ValueError("invalid dedicated checkpoint scratch")
        checkpoint_base = checkpoint_scratch
    prep = None
    total = mixed_qkv.shape[0]
    if (
        allow_prepared
        and 1024 <= total <= 16384
        and sm90
        and envs.VLLM_BATCH_INVARIANT
        and (H, HV, K, V) == (16, 32, 128, 128)
        and use_qk_l2norm_in_kernel
        and initial_state.stride(0) % 4 == 0
        and initial_state.data_ptr() % 16 == 0
        and mixed_qkv.dtype == a.dtype == b.dtype == out_view.dtype == torch.bfloat16
        and A_log.dtype == torch.float32
        and dt_bias.dtype in (torch.bfloat16, torch.float32)
        and mixed_qkv.stride(0) == qkv_dim == 2 * H * K + HV * V
        and mixed_qkv.data_ptr() % 16 == 0
        and A_log.shape == dt_bias.shape == (HV,)
        and A_log.stride(0) == dt_bias.stride(0) == 1
        and a.shape == b.shape == (total, HV)
        and bv_override <= 0
        and warps_override <= 0
    ):
        # Bound FP32 scratch to 260 MiB and reuse it across all V tiles.
        prep = torch.empty((total, 2 * H * K + 2 * HV), device=dev, dtype=torch.float32)
        _gdn_varlen_prep_kernel[(total, H + 1)](
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            prep,
            scale,
            a.stride(0),
            b.stride(0),
            H,
            HV,
            K,
            V,
            num_warps=1,
        )

        if identity_token_order:
            token_indx = None

    NV = triton.cdiv(V, BV)
    split_batch_head_grid = N * HV > 65535
    grid = (NV, HV, N) if split_batch_head_grid else (NV, N * HV)
    fused_recurrent_gated_delta_rule_packed_varlen_kernel[grid](
        prep=prep,
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        o=out_view,
        h0=initial_state,
        ht=initial_state,
        ckpt_base=checkpoint_base,
        ckpt_stride=checkpoint_base.stride(0),
        cu_seqlens=cu_seqlens,
        token_indx=token_indx,
        ssm_state_indices=ssm_state_indices,
        has_initial_state=has_initial_state,
        ckpt_offsets=ckpt_offsets,
        ckpt_state_indices=ckpt_state_indices,
        scale=scale,
        stride_mixed_qkv_tok=mixed_qkv.stride(0),
        stride_a_tok=a.stride(0),
        stride_b_tok=b.stride(0),
        stride_o_tok=out_view.stride(0),
        stride_init_state_token=initial_state.stride(0),
        stride_final_state_token=initial_state.stride(0),
        stride_indices_seq=ssm_state_indices.stride(0),
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        SOFTPLUS_THRESHOLD=20.0,
        USE_QK_L2NORM_IN_KERNEL=use_qk_l2norm_in_kernel,
        SPLIT_BATCH_HEAD_GRID=split_batch_head_grid,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out, initial_state
