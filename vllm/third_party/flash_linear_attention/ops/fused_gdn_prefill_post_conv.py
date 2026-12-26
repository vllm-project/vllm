# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused post-conv1d preparation for GDN prefill.

Replaces the chain:
    split → rearrange → contiguous * 3 → l2norm * 2 → gating
with a **single Triton kernel** that reads the conv'd mixed_qkv output
and writes directly to q/k/v/g/beta in the target contiguous layout.

"""

from __future__ import annotations

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _fused_post_conv_kernel(
    # ---- inputs ----
    mixed_qkv_ptr,  # [L, qkv_dim] conv'd output (contiguous)
    a_ptr,  # [L, HV]
    b_ptr,  # [L, HV]
    # ---- params ----
    A_log_ptr,  # [HV]
    dt_bias_ptr,  # [HV]
    # ---- outputs ----
    q_ptr,  # [L, H, K] contiguous
    k_ptr,  # [L, H, K] contiguous
    v_ptr,  # [L, HV, V] contiguous
    g_ptr,  # [L, HV] float32
    beta_ptr,  # [L, HV] float32
    # ---- strides ----
    stride_x_tok,  # qkv_dim
    stride_a_tok,  # HV
    stride_b_tok,  # HV
    stride_q_tok,  # H * K
    stride_k_tok,  # H * K
    stride_v_tok,  # HV * V
    # ---- dims ----
    L,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    APPLY_L2NORM: tl.constexpr,
    L2NORM_EPS: tl.constexpr,
    OUTPUT_G_EXP: tl.constexpr,
    BETA_SCALE: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
):
    """Single fused kernel for post-conv1d preparation.

    Grid: (ceil(L, BLOCK_T), H + HV)
      - program_id(1) in [0, H):    Q/K head processing + l2norm
      - program_id(1) in [H, H+HV): V head processing + gating
    """
    i_tb = tl.program_id(0)
    i_head = tl.program_id(1)

    HK: tl.constexpr = H * K

    # Move every pointer to the block's first token in int64, so that
    # token * stride does not overflow int32 for large batches.
    t_start = i_tb.to(tl.int64) * BLOCK_T
    mixed_qkv_ptr += t_start * stride_x_tok
    a_ptr += t_start * stride_a_tok
    b_ptr += t_start * stride_b_tok
    q_ptr += t_start * stride_q_tok
    k_ptr += t_start * stride_k_tok
    v_ptr += t_start * stride_v_tok
    g_ptr += t_start * HV
    beta_ptr += t_start * HV

    offs_t = tl.arange(0, BLOCK_T)  # [BLOCK_T], relative to t_start
    mask_t = t_start + offs_t < L

    if i_head < H:
        # ============ Q/K head processing ============
        i_h = i_head
        offs_k = tl.arange(0, BK)  # [BK]
        mask_k = offs_k < K
        mask_qk_2d = mask_t[:, None] & mask_k[None, :]  # [BLOCK_T, BK]

        # Load Q features: mixed_qkv[t, i_h*K + k]
        q_offsets = offs_t[:, None] * stride_x_tok + i_h * K + offs_k[None, :]
        q_f32 = tl.load(mixed_qkv_ptr + q_offsets, mask=mask_qk_2d, other=0).to(tl.float32)

        # Load K features: mixed_qkv[t, HK + i_h*K + k]
        k_offsets = offs_t[:, None] * stride_x_tok + HK + i_h * K + offs_k[None, :]
        k_f32 = tl.load(mixed_qkv_ptr + k_offsets, mask=mask_qk_2d, other=0).to(tl.float32)

        if APPLY_L2NORM:
            q_sq_sum = tl.sum(q_f32 * q_f32, axis=1)  # [BLOCK_T]
            q_inv = 1.0 / tl.sqrt(q_sq_sum + L2NORM_EPS)
            q_f32 = q_f32 * q_inv[:, None]

            k_sq_sum = tl.sum(k_f32 * k_f32, axis=1)
            k_inv = 1.0 / tl.sqrt(k_sq_sum + L2NORM_EPS)
            k_f32 = k_f32 * k_inv[:, None]

        # Store Q
        q_out = offs_t[:, None] * stride_q_tok + i_h * K + offs_k[None, :]
        tl.store(
            q_ptr + q_out,
            q_f32.to(q_ptr.dtype.element_ty),
            mask=mask_qk_2d,
        )

        # Store K
        k_out = offs_t[:, None] * stride_k_tok + i_h * K + offs_k[None, :]
        tl.store(
            k_ptr + k_out,
            k_f32.to(k_ptr.dtype.element_ty),
            mask=mask_qk_2d,
        )
    else:
        # ============ V head + gating processing ============
        i_hv = i_head - H
        offs_v = tl.arange(0, BV)  # [BV]
        mask_v = offs_v < V
        mask_v_2d = mask_t[:, None] & mask_v[None, :]  # [BLOCK_T, BV]

        V_OFFSET: tl.constexpr = 2 * H * K

        # Load V features: mixed_qkv[t, 2*H*K + i_hv*V + v]
        v_offsets = (
            offs_t[:, None] * stride_x_tok + V_OFFSET + i_hv * V + offs_v[None, :]
        )
        v_vals = tl.load(mixed_qkv_ptr + v_offsets, mask=mask_v_2d, other=0)

        # Store V
        v_out = offs_t[:, None] * stride_v_tok + i_hv * V + offs_v[None, :]
        tl.store(v_ptr + v_out, v_vals, mask=mask_v_2d)

        # Gating: one scalar per (token, v-head)
        A_log_val = tl.load(A_log_ptr + i_hv).to(tl.float32)
        dt_bias_val = tl.load(dt_bias_ptr + i_hv).to(tl.float32)

        a_offsets = offs_t * stride_a_tok + i_hv
        b_offsets = offs_t * stride_b_tok + i_hv
        a_vals = tl.load(a_ptr + a_offsets, mask=mask_t, other=0).to(tl.float32)
        b_vals = tl.load(b_ptr + b_offsets, mask=mask_t, other=0).to(tl.float32)

        # g = -exp(A_log) * softplus(a + dt_bias)
        x = a_vals + dt_bias_val
        sp = tl.where(x > 0, x + tl.log(1.0 + tl.exp(-x)), tl.log(1.0 + tl.exp(x)))
        sp = tl.where(x <= SOFTPLUS_THRESHOLD, sp, x)
        g_vals = -tl.exp(A_log_val) * sp

        if OUTPUT_G_EXP:
            g_vals = tl.exp(g_vals)

        beta_vals = tl.sigmoid(b_vals)
        if BETA_SCALE != 1.0:
            beta_vals *= BETA_SCALE

        gb_offsets = offs_t * HV + i_hv
        tl.store(g_ptr + gb_offsets, g_vals, mask=mask_t)
        tl.store(beta_ptr + gb_offsets, beta_vals, mask=mask_t)


@triton.jit
def _fused_split_qkv_post_conv_kernel(
    q_ptr,
    k_ptr,
    a_ptr,
    b_ptr,
    A_log_ptr,
    dt_bias_ptr,
    g_ptr,
    beta_ptr,
    stride_q_tok,
    stride_k_tok,
    stride_a_tok,
    stride_b_tok,
    L,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    L2NORM_EPS: tl.constexpr,
    OUTPUT_G_EXP: tl.constexpr,
    BETA_SCALE: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BK: tl.constexpr,
):
    """Normalize split Q/K in place and compute GDN gating outputs."""
    i_tb = tl.program_id(0)
    i_head = tl.program_id(1)

    offs_t = i_tb * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = offs_t < L

    if i_head < H:
        offs_k = tl.arange(0, BK)
        mask_k = offs_k < K
        mask_2d = mask_t[:, None] & mask_k[None, :]

        q_offsets = offs_t[:, None] * stride_q_tok + i_head * K + offs_k[None, :]
        k_offsets = offs_t[:, None] * stride_k_tok + i_head * K + offs_k[None, :]
        q_f32 = tl.load(q_ptr + q_offsets, mask=mask_2d, other=0).to(tl.float32)
        k_f32 = tl.load(k_ptr + k_offsets, mask=mask_2d, other=0).to(tl.float32)

        q_f32 *= tl.rsqrt(tl.sum(q_f32 * q_f32, axis=1) + L2NORM_EPS)[:, None]
        k_f32 *= tl.rsqrt(tl.sum(k_f32 * k_f32, axis=1) + L2NORM_EPS)[:, None]

        tl.store(q_ptr + q_offsets, q_f32.to(q_ptr.dtype.element_ty), mask=mask_2d)
        tl.store(k_ptr + k_offsets, k_f32.to(k_ptr.dtype.element_ty), mask=mask_2d)
    else:
        i_hv = i_head - H
        A_log_val = tl.load(A_log_ptr + i_hv).to(tl.float32)
        dt_bias_val = tl.load(dt_bias_ptr + i_hv).to(tl.float32)

        a_offsets = offs_t * stride_a_tok + i_hv
        b_offsets = offs_t * stride_b_tok + i_hv
        a_vals = tl.load(a_ptr + a_offsets, mask=mask_t, other=0).to(tl.float32)
        b_vals = tl.load(b_ptr + b_offsets, mask=mask_t, other=0).to(tl.float32)

        x = a_vals + dt_bias_val
        sp = tl.where(x > 0, x + tl.log(1.0 + tl.exp(-x)), tl.log(1.0 + tl.exp(x)))
        sp = tl.where(x <= SOFTPLUS_THRESHOLD, sp, x)
        g_vals = -tl.exp(A_log_val) * sp

        if OUTPUT_G_EXP:
            g_vals = tl.exp(g_vals)

        beta_vals = tl.sigmoid(b_vals)
        if BETA_SCALE != 1.0:
            beta_vals *= BETA_SCALE

        gb_offsets = offs_t * HV + i_hv
        tl.store(g_ptr + gb_offsets, g_vals, mask=mask_t)
        tl.store(beta_ptr + gb_offsets, beta_vals, mask=mask_t)


def fused_post_conv_prep(
    conv_output: torch.Tensor,  # [L, qkv_dim] conv'd mixed_qkv
    a: torch.Tensor,  # [L, HV]
    b: torch.Tensor,  # [L, HV]
    A_log: torch.Tensor,  # [HV]
    dt_bias: torch.Tensor,  # [HV]
    num_k_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    apply_l2norm: bool = True,
    output_g_exp: bool = False,
    beta_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused post-conv1d prep: split + l2norm + gating in one kernel.

    Args:
        conv_output: [L, qkv_dim] contiguous conv'd mixed_qkv
        a: [L, HV] gating input
        b: [L, HV] gating input
        A_log: [HV] log decay parameter
        dt_bias: [HV] dt bias parameter
        num_k_heads: number of K heads (H)
        head_k_dim: dimension per K head (K)
        head_v_dim: dimension per V head (V)
        apply_l2norm: whether to L2-normalize q and k
        output_g_exp: if True, output exp(g) instead of g (for FlashInfer)
        beta_scale: multiplier applied to sigmoid(b).

    Returns:
        q: [L, H, K] contiguous, optionally l2-normalized
        k: [L, H, K] contiguous, optionally l2-normalized
        v: [L, HV, V] contiguous
        g: [L, HV] float32
        beta: [L, HV] float32
    """
    L = conv_output.shape[0]
    qkv_dim = conv_output.shape[1]
    H = num_k_heads
    K = head_k_dim
    V = head_v_dim
    HV = A_log.shape[0]
    dtype = conv_output.dtype
    device = conv_output.device

    assert qkv_dim == 2 * H * K + HV * V, (
        f"qkv_dim={qkv_dim} != 2*H*K + HV*V = {2 * H * K + HV * V}"
    )

    # Allocate outputs in target contiguous layout
    q = torch.empty(L, H, K, dtype=dtype, device=device)
    k = torch.empty(L, H, K, dtype=dtype, device=device)
    v = torch.empty(L, HV, V, dtype=dtype, device=device)
    g = torch.empty(L, HV, dtype=torch.float32, device=device)
    beta = torch.empty(L, HV, dtype=torch.float32, device=device)

    if L == 0:
        return q, k, v, g, beta

    # ---- Kernel config ----
    BK = triton.next_power_of_2(K)
    BV = triton.next_power_of_2(V)
    BLOCK_T = 16  # tokens per block

    # Single kernel: blocks [0,H) do Q/K, blocks [H, H+HV) do V+gating
    grid = (triton.cdiv(L, BLOCK_T), H + HV)
    _fused_post_conv_kernel[grid](
        mixed_qkv_ptr=conv_output,
        a_ptr=a,
        b_ptr=b,
        A_log_ptr=A_log,
        dt_bias_ptr=dt_bias,
        q_ptr=q,
        k_ptr=k,
        v_ptr=v,
        g_ptr=g,
        beta_ptr=beta,
        stride_x_tok=conv_output.stride(0),
        stride_a_tok=a.stride(0),
        stride_b_tok=b.stride(0),
        stride_q_tok=q.stride(0),
        stride_k_tok=k.stride(0),
        stride_v_tok=v.stride(0),
        L=L,
        H=H,
        HV=HV,
        K=K,
        V=V,
        APPLY_L2NORM=apply_l2norm,
        L2NORM_EPS=1e-6,
        OUTPUT_G_EXP=output_g_exp,
        BETA_SCALE=beta_scale,
        SOFTPLUS_THRESHOLD=20.0,
        BLOCK_T=BLOCK_T,
        BK=BK,
        BV=BV,
        num_warps=4,
        num_stages=2,
    )

    return q, k, v, g, beta


@triton.jit
def _post_conv_gating_kernel(
    a_ptr,  # [L, HV]
    b_ptr,  # [L, HV]
    A_log_ptr,  # [HV]
    dt_bias_ptr,  # [HV]
    g_ptr,  # [L, HV] float32
    beta_ptr,  # [L, HV] float32
    stride_a_tok,
    stride_b_tok,
    L,
    HV: tl.constexpr,
    BETA_SCALE: tl.constexpr,
    SOFTPLUS_THRESHOLD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BHV: tl.constexpr,
):
    """g and beta of `_fused_post_conv_kernel`, with the same arithmetic."""
    t_start = tl.program_id(0).to(tl.int64) * BLOCK_T
    offs_t = t_start + tl.arange(0, BLOCK_T)
    offs_h = tl.arange(0, BHV)
    mask_h = offs_h < HV
    mask = (offs_t < L)[:, None] & mask_h[None, :]

    A_log_val = tl.load(A_log_ptr + offs_h, mask=mask_h, other=0).to(tl.float32)
    dt_bias_val = tl.load(dt_bias_ptr + offs_h, mask=mask_h, other=0).to(tl.float32)
    a_vals = tl.load(
        a_ptr + offs_t[:, None] * stride_a_tok + offs_h[None, :], mask=mask, other=0
    ).to(tl.float32)
    b_vals = tl.load(
        b_ptr + offs_t[:, None] * stride_b_tok + offs_h[None, :], mask=mask, other=0
    ).to(tl.float32)

    x = a_vals + dt_bias_val[None, :]
    sp = tl.where(x > 0, x + tl.log(1.0 + tl.exp(-x)), tl.log(1.0 + tl.exp(x)))
    sp = tl.where(x <= SOFTPLUS_THRESHOLD, sp, x)
    g_vals = -tl.exp(A_log_val)[None, :] * sp

    beta_vals = tl.sigmoid(b_vals)
    if BETA_SCALE != 1.0:
        beta_vals *= BETA_SCALE

    gb_offsets = offs_t[:, None] * HV + offs_h[None, :]
    tl.store(g_ptr + gb_offsets, g_vals, mask=mask)
    tl.store(beta_ptr + gb_offsets, beta_vals, mask=mask)


def fused_post_conv_gating(
    a: torch.Tensor,  # [L, HV]
    b: torch.Tensor,  # [L, HV]
    A_log: torch.Tensor,  # [HV]
    dt_bias: torch.Tensor,  # [HV]
    beta_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Only the g and beta outputs of `fused_post_conv_prep`.

    For prefill kernels that read q/k/v straight from the conv output and
    normalize q/k themselves.

    Returns:
        g: [L, HV] float32 log decay
        beta: [L, HV] float32
    """
    L, HV = a.shape
    g = torch.empty(L, HV, dtype=torch.float32, device=a.device)
    beta = torch.empty(L, HV, dtype=torch.float32, device=a.device)
    if L == 0:
        return g, beta
    assert a.stride(1) == 1 and b.stride(1) == 1
    BLOCK_T = 64
    _post_conv_gating_kernel[(triton.cdiv(L, BLOCK_T),)](
        a_ptr=a,
        b_ptr=b,
        A_log_ptr=A_log,
        dt_bias_ptr=dt_bias,
        g_ptr=g,
        beta_ptr=beta,
        stride_a_tok=a.stride(0),
        stride_b_tok=b.stride(0),
        L=L,
        HV=HV,
        BETA_SCALE=beta_scale,
        SOFTPLUS_THRESHOLD=20.0,
        BLOCK_T=BLOCK_T,
        BHV=triton.next_power_of_2(HV),
        num_warps=4,
    )
    return g, beta


def fused_split_qkv_post_conv_prep(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    num_k_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    output_g_exp: bool = False,
    beta_scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare pre-split Q/K/V tensors for the GDN chunk kernel.

    Q and K are normalized in place because the AITER split-conv op returns
    fresh output buffers. V is only reshaped, while gating outputs are produced
    in the same Triton launch as Q/K normalization.
    """
    L = q.shape[0]
    H = num_k_heads
    K = head_k_dim
    V = head_v_dim
    HV = A_log.shape[0]

    q = q.view(L, H, K)
    k = k.view(L, H, K)
    v = v.view(L, HV, V)
    g = torch.empty(L, HV, dtype=torch.float32, device=q.device)
    beta = torch.empty(L, HV, dtype=torch.float32, device=q.device)

    if L == 0:
        return q, k, v, g, beta

    BLOCK_T = 16
    grid = (triton.cdiv(L, BLOCK_T), H + HV)
    _fused_split_qkv_post_conv_kernel[grid](
        q_ptr=q,
        k_ptr=k,
        a_ptr=a,
        b_ptr=b,
        A_log_ptr=A_log,
        dt_bias_ptr=dt_bias,
        g_ptr=g,
        beta_ptr=beta,
        stride_q_tok=q.stride(0),
        stride_k_tok=k.stride(0),
        stride_a_tok=a.stride(0),
        stride_b_tok=b.stride(0),
        L=L,
        H=H,
        HV=HV,
        K=K,
        L2NORM_EPS=1e-6,
        OUTPUT_G_EXP=output_g_exp,
        BETA_SCALE=beta_scale,
        SOFTPLUS_THRESHOLD=20.0,
        BLOCK_T=BLOCK_T,
        BK=triton.next_power_of_2(K),
        num_warps=4,
        num_stages=2,
    )
    return q, k, v, g, beta
