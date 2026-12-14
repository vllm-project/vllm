# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton kernels for H-Net Mamba-2, cosine routing, SWA, and EMA."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _slot_conv1d_silu_kernel(
    slot_ids_ptr,
    in_ptr,
    in_stride,
    col_offset,
    conv_state_ptr,
    weight_ptr,
    bias_ptr,
    out_ptr,
    d_ch,
    HAS_BIAS: tl.constexpr,
    APPLY_SILU: tl.constexpr,
    W_CONV: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < d_ch

    out_ptrs = out_ptr + pid_b * d_ch + offs_d
    slot = tl.load(slot_ids_ptr + pid_b)
    if slot < 0:
        tl.store(out_ptrs, 0.0, mask=mask_d)
        return

    x_new = tl.load(
        in_ptr + pid_b * in_stride + col_offset + offs_d, mask=mask_d, other=0.0
    ).to(tl.float32)
    st_base = conv_state_ptr + slot * (d_ch * W_CONV) + offs_d * W_CONV

    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    for w in range(W_CONV - 1):
        val = tl.load(st_base + (w + 1), mask=mask_d, other=0.0)
        tl.store(st_base + w, val, mask=mask_d)
        wt = tl.load(weight_ptr + offs_d * W_CONV + w, mask=mask_d, other=0.0).to(
            tl.float32
        )
        acc += val.to(tl.float32) * wt

    tl.store(
        st_base + (W_CONV - 1), x_new.to(conv_state_ptr.dtype.element_ty), mask=mask_d
    )
    wt_last = tl.load(
        weight_ptr + offs_d * W_CONV + (W_CONV - 1), mask=mask_d, other=0.0
    ).to(tl.float32)
    acc += x_new * wt_last

    if APPLY_SILU:
        acc = acc * tl.sigmoid(acc)
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=mask_d)


def slot_conv1d_silu_step(
    slot_ids: torch.Tensor,
    in_proj: torch.Tensor,
    col_offset: int,
    conv_state_pool: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    apply_silu: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Update slot-indexed causal conv1d state from strided `in_proj` without copy."""
    b_bkt = int(in_proj.shape[0])
    d_ch = int(conv_weight.shape[0])
    w_conv = int(conv_weight.shape[-1])
    if out is None:
        out = torch.empty((b_bkt, d_ch), device=in_proj.device, dtype=in_proj.dtype)
    block_d = 128
    grid = (triton.cdiv(d_ch, block_d), b_bkt)
    _slot_conv1d_silu_kernel[grid](
        slot_ids,
        in_proj,
        in_proj.stride(0),
        int(col_offset),
        conv_state_pool,
        conv_weight,
        conv_bias if conv_bias is not None else in_proj,
        out,
        d_ch,
        HAS_BIAS=conv_bias is not None,
        APPLY_SILU=apply_silu,
        W_CONV=w_conv,
        BLOCK_D=block_d,
    )
    return out


@triton.jit
def _slot_mamba2_ssm_step_kernel(
    slot_ids_ptr,
    ssm_state_ptr,
    xbc_ptr,
    xbc_stride,
    zxbcdt_ptr,
    zxbcdt_stride,
    dt_offset,
    dt_bias_ptr,
    a_neg_ptr,
    d_skip_ptr,
    out_ptr,
    NH: tl.constexpr,
    NGROUPS: tl.constexpr,
    HDIM: tl.constexpr,
    DSTATE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_p = tl.program_id(0)
    pid_bh = tl.program_id(1)
    idx_b = pid_bh // NH
    idx_h = pid_bh % NH
    idx_g = idx_h // (NH // NGROUPS)

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    mask_p = offs_p < HDIM
    d_ssm = NH * HDIM
    out_ptrs = out_ptr + idx_b * d_ssm + idx_h * HDIM + offs_p

    slot = tl.load(slot_ids_ptr + idx_b)
    if slot < 0:
        tl.store(out_ptrs, 0.0, mask=mask_p)
        return

    dt_raw = tl.load(zxbcdt_ptr + idx_b * zxbcdt_stride + dt_offset + idx_h).to(
        tl.float32
    ) + tl.load(dt_bias_ptr + idx_h).to(tl.float32)
    dt_val = tl.where(dt_raw > 20.0, dt_raw, tl.log(1.0 + tl.exp(dt_raw)))
    a_val = tl.load(a_neg_ptr + idx_h).to(tl.float32)
    d_a = tl.exp(dt_val * a_val)
    d_val = tl.load(d_skip_ptr + idx_h).to(tl.float32)

    xbc_row = xbc_ptr + idx_b * xbc_stride
    x_val = tl.load(xbc_row + idx_h * HDIM + offs_p, mask=mask_p, other=0.0).to(
        tl.float32
    )

    offs_n = tl.arange(0, BLOCK_N)
    mask_n = offs_n < DSTATE
    mask_2d = mask_p[:, None] & mask_n[None, :]

    b_val = tl.load(
        xbc_row + d_ssm + idx_g * DSTATE + offs_n, mask=mask_n, other=0.0
    ).to(tl.float32)
    c_val = tl.load(
        xbc_row + d_ssm + NGROUPS * DSTATE + idx_g * DSTATE + offs_n,
        mask=mask_n,
        other=0.0,
    ).to(tl.float32)

    st_base = ssm_state_ptr + (slot * NH + idx_h) * (HDIM * DSTATE)
    st_ptrs = st_base + offs_p[:, None] * DSTATE + offs_n[None, :]
    st_old = tl.load(st_ptrs, mask=mask_2d, other=0.0).to(tl.float32)

    st_new = st_old * d_a + (dt_val * x_val)[:, None] * b_val[None, :]
    tl.store(st_ptrs, st_new.to(ssm_state_ptr.dtype.element_ty), mask=mask_2d)

    y_val = tl.sum(st_new * c_val[None, :], axis=1) + d_val * x_val
    tl.store(out_ptrs, y_val.to(out_ptr.dtype.element_ty), mask=mask_p)


@triton.jit
def _gated_group_rmsnorm_kernel(
    y_ptr,
    zxbcdt_ptr,
    zxbcdt_stride,
    z_offset,
    norm_w_ptr,
    out_ptr,
    eps,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
):
    pid_g = tl.program_id(0)
    pid_b = tl.program_id(1)
    offs = tl.arange(0, BLOCK_G)
    mask = offs < GROUP_SIZE
    d_ssm = tl.num_programs(0) * GROUP_SIZE
    col = pid_g * GROUP_SIZE + offs

    y_val = tl.load(y_ptr + pid_b * d_ssm + col, mask=mask, other=0.0).to(tl.float32)
    z_val = tl.load(
        zxbcdt_ptr + pid_b * zxbcdt_stride + z_offset + col, mask=mask, other=0.0
    ).to(tl.float32)
    gated = y_val * (z_val * tl.sigmoid(z_val))
    gated_m = tl.where(mask, gated, 0.0)
    var = tl.sum(gated_m * gated_m, axis=0) / GROUP_SIZE
    w = tl.load(norm_w_ptr + col, mask=mask, other=1.0).to(tl.float32)
    normed = gated * tl.rsqrt(var + eps) * w
    tl.store(
        out_ptr + pid_b * d_ssm + col, normed.to(out_ptr.dtype.element_ty), mask=mask
    )


def slot_mamba2_ssm_gated_norm_step(
    slot_ids: torch.Tensor,
    xbc: torch.Tensor,
    zxbcdt: torch.Tensor,
    z_offset: int,
    dt_offset: int,
    ssm_state_pool: torch.Tensor,
    dt_bias: torch.Tensor,
    a_neg: torch.Tensor,
    d_skip: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    num_heads: int,
    ngroups: int,
    headdim: int,
    d_state: int,
) -> torch.Tensor:
    """Strided in-place Mamba-2 selective state step + fused gated group RMSNorm."""
    b_bkt = int(xbc.shape[0])
    d_ssm = num_heads * headdim
    y = torch.empty((b_bkt, d_ssm), device=xbc.device, dtype=xbc.dtype)
    block_p = min(64, triton.next_power_of_2(headdim))
    block_n = triton.next_power_of_2(d_state)
    _slot_mamba2_ssm_step_kernel[(triton.cdiv(headdim, block_p), b_bkt * num_heads)](
        slot_ids,
        ssm_state_pool,
        xbc,
        xbc.stride(0),
        zxbcdt,
        zxbcdt.stride(0),
        int(dt_offset),
        dt_bias,
        a_neg,
        d_skip,
        y,
        NH=num_heads,
        NGROUPS=ngroups,
        HDIM=headdim,
        DSTATE=d_state,
        BLOCK_P=block_p,
        BLOCK_N=block_n,
    )
    if norm_weight is None:
        z = zxbcdt[:, z_offset : z_offset + d_ssm]
        return y * torch.nn.functional.silu(z)
    group_size = d_ssm // ngroups
    block_g = triton.next_power_of_2(group_size)
    out = torch.empty_like(y)
    _gated_group_rmsnorm_kernel[(ngroups, b_bkt)](
        y,
        zxbcdt,
        zxbcdt.stride(0),
        int(z_offset),
        norm_weight,
        out,
        float(norm_eps),
        GROUP_SIZE=group_size,
        BLOCK_G=block_g,
    )
    return out


@triton.jit
def _mamba2_seq_ssm_kernel(
    xbc_ptr,
    xbc_stride,
    zxbcdt_ptr,
    zxbcdt_stride,
    dt_offset,
    dt_bias_ptr,
    a_neg_ptr,
    d_skip_ptr,
    ssm_state_ptr,
    out_ptr,
    seq_len,
    slot_id,
    RESET_FIRST: tl.constexpr,
    NH: tl.constexpr,
    NGROUPS: tl.constexpr,
    HDIM: tl.constexpr,
    DSTATE: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_p = tl.program_id(0)
    idx_h = tl.program_id(1)
    idx_g = idx_h // (NH // NGROUPS)

    offs_p = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)
    offs_n = tl.arange(0, BLOCK_N)
    mask_p = offs_p < HDIM
    mask_n = offs_n < DSTATE
    mask_2d = mask_p[:, None] & mask_n[None, :]
    d_ssm = NH * HDIM

    st_base = ssm_state_ptr + (slot_id * NH + idx_h) * (HDIM * DSTATE)
    st_ptrs = st_base + offs_p[:, None] * DSTATE + offs_n[None, :]
    if RESET_FIRST:
        st = tl.zeros((BLOCK_P, BLOCK_N), dtype=tl.float32)
    else:
        st = tl.load(st_ptrs, mask=mask_2d, other=0.0).to(tl.float32)

    dt_b = tl.load(dt_bias_ptr + idx_h).to(tl.float32)
    a_val = tl.load(a_neg_ptr + idx_h).to(tl.float32)
    d_val = tl.load(d_skip_ptr + idx_h).to(tl.float32)

    for t in range(seq_len):
        dt_raw = (
            tl.load(zxbcdt_ptr + t * zxbcdt_stride + dt_offset + idx_h).to(tl.float32)
            + dt_b
        )
        dt_val = tl.where(dt_raw > 20.0, dt_raw, tl.log(1.0 + tl.exp(dt_raw)))
        d_a = tl.exp(dt_val * a_val)

        xbc_row = xbc_ptr + t * xbc_stride
        x_val = tl.load(xbc_row + idx_h * HDIM + offs_p, mask=mask_p, other=0.0).to(
            tl.float32
        )
        b_val = tl.load(
            xbc_row + d_ssm + idx_g * DSTATE + offs_n, mask=mask_n, other=0.0
        ).to(tl.float32)
        c_val = tl.load(
            xbc_row + d_ssm + NGROUPS * DSTATE + idx_g * DSTATE + offs_n,
            mask=mask_n,
            other=0.0,
        ).to(tl.float32)

        st = st * d_a + (dt_val * x_val)[:, None] * b_val[None, :]
        y_val = tl.sum(st * c_val[None, :], axis=1) + d_val * x_val
        tl.store(
            out_ptr + t * d_ssm + idx_h * HDIM + offs_p,
            y_val.to(out_ptr.dtype.element_ty),
            mask=mask_p,
        )

    tl.store(st_ptrs, st.to(ssm_state_ptr.dtype.element_ty), mask=mask_2d)


def mamba2_sequence_scan(
    zxbcdt_seq: torch.Tensor,
    slot_id: int,
    conv_state_pool: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    ssm_state_pool: torch.Tensor,
    dt_bias: torch.Tensor,
    a_neg: torch.Tensor,
    d_skip: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    num_heads: int,
    ngroups: int,
    headdim: int,
    d_state: int,
    d_mlp: int,
    reset_first_step: bool,
    apply_silu: bool = True,
) -> torch.Tensor:
    """Scan `[S, proj_dim]` through conv1d, Mamba-2 SSM, and gated RMSNorm."""
    seq_len = int(zxbcdt_seq.shape[0])
    d_ssm = num_heads * headdim
    d_conv_ch = d_ssm + 2 * ngroups * d_state
    w_conv = int(conv_weight.shape[-1])
    if seq_len == 0:
        return torch.empty(
            (0, d_mlp + d_ssm), device=zxbcdt_seq.device, dtype=zxbcdt_seq.dtype
        )

    if reset_first_step:
        conv_state_pool[slot_id].zero_()
    xbc_in = zxbcdt_seq[:, 2 * d_mlp + d_ssm : 2 * d_mlp + d_ssm + d_conv_ch]
    hist = conv_state_pool[slot_id].transpose(0, 1)  # [W_conv, D_ch]
    padded = torch.cat([hist[1:], xbc_in], dim=0)  # [W_conv - 1 + S, D_ch]
    tail = padded[-(w_conv - 1) :] if w_conv > 1 else padded[:0]
    if seq_len >= w_conv:
        conv_state_pool[slot_id].copy_(xbc_in[-w_conv:].transpose(0, 1))
    else:
        merged = torch.cat([hist[seq_len:], xbc_in], dim=0)
        conv_state_pool[slot_id].copy_(merged.transpose(0, 1))
    del tail

    conv_out = (
        torch.nn.functional.conv1d(
            padded.transpose(0, 1).unsqueeze(0),
            conv_weight.unsqueeze(1),
            bias=conv_bias,
            groups=d_conv_ch,
        )
        .squeeze(0)
        .transpose(0, 1)
        .contiguous()
    )
    if apply_silu:
        conv_out = torch.nn.functional.silu(conv_out)

    y_seq = torch.empty(
        (seq_len, d_ssm), device=zxbcdt_seq.device, dtype=zxbcdt_seq.dtype
    )
    block_p = min(64, triton.next_power_of_2(headdim))
    block_n = triton.next_power_of_2(d_state)
    dt_offset = 2 * d_mlp + d_ssm + d_conv_ch
    _mamba2_seq_ssm_kernel[(triton.cdiv(headdim, block_p), num_heads)](
        conv_out,
        conv_out.stride(0),
        zxbcdt_seq,
        zxbcdt_seq.stride(0),
        dt_offset,
        dt_bias,
        a_neg,
        d_skip,
        ssm_state_pool,
        y_seq,
        seq_len,
        int(slot_id),
        RESET_FIRST=bool(reset_first_step),
        NH=num_heads,
        NGROUPS=ngroups,
        HDIM=headdim,
        DSTATE=d_state,
        BLOCK_P=block_p,
        BLOCK_N=block_n,
    )

    z_offset = 2 * d_mlp
    if norm_weight is not None:
        group_size = d_ssm // ngroups
        y_norm = torch.empty_like(y_seq)
        _gated_group_rmsnorm_kernel[(ngroups, seq_len)](
            y_seq,
            zxbcdt_seq,
            zxbcdt_seq.stride(0),
            z_offset,
            norm_weight,
            y_norm,
            float(norm_eps),
            GROUP_SIZE=group_size,
            BLOCK_G=triton.next_power_of_2(group_size),
        )
        y_seq = y_norm
    else:
        y_seq = y_seq * torch.nn.functional.silu(
            zxbcdt_seq[:, z_offset : z_offset + d_ssm]
        )

    if d_mlp > 0:
        z0 = zxbcdt_seq[:, :d_mlp]
        x0 = zxbcdt_seq[:, d_mlp : 2 * d_mlp]
        return torch.cat([torch.nn.functional.silu(z0) * x0, y_seq], dim=-1)
    return y_seq


@triton.jit
def _fused_cosine_router_step_kernel(
    slot_ids_ptr,
    q_prev_proj_ptr,
    k_cur_proj_ptr,
    h_cur_ptr,
    last_h_pool_ptr,
    seen_pool_ptr,
    b_mask_ptr,
    p_out_ptr,
    d_model,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    slot = tl.load(slot_ids_ptr + pid_b)
    if slot < 0:
        tl.store(b_mask_ptr + pid_b, False)
        tl.store(p_out_ptr + pid_b, 0.0)
        return

    offs = tl.arange(0, BLOCK_D)
    mask = offs < d_model

    seen = tl.load(seen_pool_ptr + slot).to(tl.int32)
    q_val = tl.load(q_prev_proj_ptr + pid_b * d_model + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    k_val = tl.load(k_cur_proj_ptr + pid_b * d_model + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    h_val = tl.load(h_cur_ptr + pid_b * d_model + offs, mask=mask, other=0.0)

    q_norm = tl.sqrt(tl.maximum(tl.sum(q_val * q_val, axis=0), 1e-24))
    k_norm = tl.sqrt(tl.maximum(tl.sum(k_val * k_val, axis=0), 1e-24))
    cos_sim = tl.sum((q_val / q_norm) * (k_val / k_norm), axis=0)
    p = tl.minimum(tl.maximum((1.0 - cos_sim) * 0.5, 0.0), 1.0)
    p = tl.where(seen != 0, p, 1.0)

    tl.store(last_h_pool_ptr + slot * d_model + offs, h_val, mask=mask)
    tl.store(seen_pool_ptr + slot, True)
    tl.store(b_mask_ptr + pid_b, p > 0.5)
    tl.store(p_out_ptr + pid_b, p)


def fused_cosine_router_step(
    slot_ids: torch.Tensor,
    h_cur: torch.Tensor,
    q_prev_proj: torch.Tensor,
    k_cur_proj: torch.Tensor,
    last_h_pool: torch.Tensor,
    seen_pool: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-kernel H-Net cosine dissimilarity boundary detector + state update."""
    b_bkt, d_model = h_cur.shape
    b_mask = torch.empty((b_bkt,), device=h_cur.device, dtype=torch.bool)
    p_out = torch.empty((b_bkt,), device=h_cur.device, dtype=torch.float32)
    block_d = triton.next_power_of_2(d_model)
    assert block_d >= d_model
    _fused_cosine_router_step_kernel[(b_bkt,)](
        slot_ids,
        q_prev_proj,
        k_cur_proj,
        h_cur,
        last_h_pool,
        seen_pool,
        b_mask,
        p_out,
        d_model,
        BLOCK_D=block_d,
    )
    return b_mask, p_out


@triton.jit
def _ema_scan_slice_kernel(
    new_vals_ptr,
    b_mask_ptr,
    p_vec_ptr,
    ema_slot_ptr,
    out_ptr,
    seq_len,
    d_ema,
    d_val_stride,
    HAS_NEW_VALS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_d = tl.program_id(0)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < d_ema

    cur = tl.load(ema_slot_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    b_cursor = 0
    for t in range(seq_len):
        is_b = tl.load(b_mask_ptr + t).to(tl.int32)
        if HAS_NEW_VALS and (is_b != 0):
            p_raw = tl.load(p_vec_ptr + t).to(tl.float32)
            pt = tl.minimum(tl.maximum(p_raw, 1e-4), 1.0 - 1e-4)
            nv = tl.load(
                new_vals_ptr + b_cursor * d_val_stride + offs_d, mask=mask_d, other=0.0
            ).to(tl.float32)
            cur = (
                (pt * nv + (1.0 - pt) * cur)
                .to(ema_slot_ptr.dtype.element_ty)
                .to(tl.float32)
            )
            b_cursor += 1
        tl.store(
            out_ptr + t * d_ema + offs_d, cur.to(out_ptr.dtype.element_ty), mask=mask_d
        )

    tl.store(ema_slot_ptr + offs_d, cur.to(ema_slot_ptr.dtype.element_ty), mask=mask_d)


def ema_scan_slice(
    new_vals: torch.Tensor | None,
    b_mask: torch.Tensor,
    p_vec: torch.Tensor,
    ema_pool: torch.Tensor,
    slot_id: int,
) -> torch.Tensor:
    """Register-resident GPU EMA dechunk scan across `[S, D_ema]` for H-Net prefill."""
    seq_len = int(b_mask.shape[0])
    d_ema = int(ema_pool.shape[-1])
    out = torch.empty((seq_len, d_ema), device=ema_pool.device, dtype=ema_pool.dtype)
    if seq_len == 0:
        return out
    has_nv = new_vals is not None and new_vals.numel() > 0
    nv_tensor = new_vals.contiguous() if has_nv else ema_pool
    block_d = 128
    _ema_scan_slice_kernel[(triton.cdiv(d_ema, block_d),)](
        nv_tensor,
        b_mask.contiguous(),
        p_vec.contiguous(),
        ema_pool[slot_id],
        out,
        seq_len,
        d_ema,
        int(nv_tensor.shape[-1]),
        HAS_NEW_VALS=has_nv,
        BLOCK_D=block_d,
    )
    return out


@triton.jit
def _slot_paged_swa_step_kernel(
    slot_ids_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    kv_blocks_ptr,
    btable_ptr,
    btable_stride,
    seq_lens_ptr,
    out_ptr,
    scale,
    RING_CAP: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    NH: tl.constexpr,
    HDIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < HDIM

    bh_off = (pid_b * NH + pid_h) * HDIM + offs_d
    out_ptrs = out_ptr + bh_off
    slot = tl.load(slot_ids_ptr + pid_b).to(tl.int64)
    if slot < 0:
        tl.store(out_ptrs, 0.0, mask=mask_d)
        return

    cur_pos = tl.load(seq_lens_ptr + slot)
    ring_idx = cur_pos % RING_CAP
    cur_blk_col = (ring_idx // PAGE_SIZE).to(tl.int64)
    cur_blk_off = (ring_idx % PAGE_SIZE).to(tl.int64)

    q_vec = tl.load(q_ptr + bh_off, mask=mask_d, other=0.0).to(tl.float32)
    k_raw = tl.load(k_ptr + bh_off, mask=mask_d, other=0.0)
    v_raw = tl.load(v_ptr + bh_off, mask=mask_d, other=0.0)

    kv_stride = NH * HDIM
    w_stride = 2 * kv_stride
    blk_stride = PAGE_SIZE * w_stride
    head_off = pid_h * HDIM + offs_d

    cur_phys = tl.load(btable_ptr + slot * btable_stride + cur_blk_col).to(tl.int64)
    write_base = (
        kv_blocks_ptr + cur_phys * blk_stride + cur_blk_off * w_stride + head_off
    )
    tl.store(write_base, k_raw, mask=mask_d)
    tl.store(write_base + kv_stride, v_raw, mask=mask_d)

    m_i = tl.sum(q_vec * k_raw.to(tl.float32), axis=0) * scale
    l_i = 1.0
    acc = v_raw.to(tl.float32)

    hist_limit = tl.minimum(cur_pos, RING_CAP)
    n_hist_blks = (hist_limit + PAGE_SIZE - 1) // PAGE_SIZE
    offs_p = tl.arange(0, PAGE_SIZE)

    for b_col in range(0, n_hist_blks):
        phys_blk = tl.load(btable_ptr + slot * btable_stride + b_col).to(tl.int64)
        offs_w = b_col * PAGE_SIZE + offs_p
        valid_w = (offs_w < hist_limit) & (offs_w != ring_idx)
        mask_wd = valid_w[:, None] & mask_d[None, :]

        blk_k_base = (
            kv_blocks_ptr
            + phys_blk * blk_stride
            + offs_p[:, None] * w_stride
            + head_off[None, :]
        )
        blk_v_base = blk_k_base + kv_stride

        k_tile = tl.load(blk_k_base, mask=mask_wd, other=0.0).to(tl.float32)
        qk = tl.sum(k_tile * q_vec[None, :], axis=1) * scale
        qk = tl.where(valid_w, qk, float("-inf"))

        tile_max = tl.max(qk, axis=0)
        m_new = tl.maximum(m_i, tile_max)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid_w, tl.exp(qk - m_new), 0.0)

        v_tile = tl.load(blk_v_base, mask=mask_wd, other=0.0).to(tl.float32)
        acc = acc * alpha + tl.sum(p[:, None] * v_tile, axis=0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        m_i = m_new

    ctx = acc / l_i
    tl.store(out_ptrs, ctx.to(out_ptr.dtype.element_ty), mask=mask_d)


@triton.jit
def _inc_valid_slots_kernel(slots_ptr, lens_ptr, n_rows, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_b = offs < n_rows
    s = tl.load(slots_ptr + offs, mask=in_b, other=-1)
    valid = in_b & (s >= 0)
    s64 = tl.where(valid, s, 0).to(tl.int64)
    cur = tl.load(lens_ptr + s64, mask=valid, other=0)
    tl.store(lens_ptr + s64, cur + 1, mask=valid)


def slot_paged_swa_step(
    slot_ids: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_blocks: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float,
    block_size: int = 16,
) -> torch.Tensor:
    """Fused zero-allocation paged Sliding-Window Attention decode step."""
    b_bkt, num_heads, head_dim = q.shape
    ring_cap = int(block_table.shape[1]) * int(block_size)
    out = torch.empty_like(q)
    if b_bkt == 0:
        return out
    block_d = triton.next_power_of_2(head_dim)
    _slot_paged_swa_step_kernel[(b_bkt, num_heads)](
        slot_ids,
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        kv_blocks,
        block_table,
        block_table.stride(0),
        seq_lens,
        out,
        float(scale),
        RING_CAP=ring_cap,
        PAGE_SIZE=int(block_size),
        NH=num_heads,
        HDIM=head_dim,
        BLOCK_D=block_d,
    )
    _inc_valid_slots_kernel[(triton.cdiv(b_bkt, 64),)](
        slot_ids, seq_lens, b_bkt, BLOCK=64
    )
    return out


@triton.jit
def _fused_fp32_res_rmsnorm_kernel(
    x_ptr,
    res_in_ptr,
    res_out_ptr,
    w_ptr,
    out_ptr,
    x_stride,
    d_col,
    eps,
    HAS_RES: tl.constexpr,
    STORE_RES: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < d_col

    xf = tl.load(x_ptr + pid * x_stride + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_RES:
        rf = xf + tl.load(res_in_ptr + pid * d_col + offs, mask=mask, other=0.0).to(
            tl.float32
        )
    else:
        rf = xf
    if STORE_RES:
        tl.store(res_out_ptr + pid * d_col + offs, rf, mask=mask)

    rf_m = tl.where(mask, rf, 0.0)
    inv_rms = tl.rsqrt(tl.sum(rf_m * rf_m, axis=0) / d_col + eps)
    wf = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(
        out_ptr + pid * d_col + offs,
        (rf * inv_rms * wf).to(out_ptr.dtype.element_ty),
        mask=mask,
    )


def fused_fp32_res_rmsnorm(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    store_residual: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch FP32 residual add + BF16 RMSNorm (in-place residual)."""
    n_rows, d_col = int(x.shape[0]), int(x.shape[1])
    out = torch.empty((n_rows, d_col), device=x.device, dtype=x.dtype)
    has_res = residual is not None
    if residual is not None:
        res_out = residual
    elif store_residual:
        res_out = torch.empty((n_rows, d_col), device=x.device, dtype=torch.float32)
    else:
        res_out = out  # unused dummy pointer when STORE_RES=False
    if n_rows == 0:
        return out, res_out
    assert x.stride(-1) == 1
    _fused_fp32_res_rmsnorm_kernel[(n_rows,)](
        x,
        residual if residual is not None else out,
        res_out,
        weight,
        out,
        int(x.stride(0)),
        d_col,
        float(eps),
        HAS_RES=has_res,
        STORE_RES=bool(store_residual),
        BLOCK_D=triton.next_power_of_2(d_col),
    )
    return out, res_out


@triton.jit
def _fused_sample_hnet_byte_kernel(
    logits_ptr,
    temps_ptr,
    rng_ptr,
    out_ptr,
    stride_l,
    n_vocab,
    BLOCK_V: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK_V)
    valid_v = offs < n_vocab
    val = tl.load(logits_ptr + pid * stride_l + offs, mask=valid_v, other=-1.0e30).to(
        tl.float32
    )
    temp = tl.load(temps_ptr + pid).to(tl.float32)
    seed = tl.load(rng_ptr).to(tl.int32)
    if temp > 1.0e-5:
        u = tl.clamp(tl.rand(seed, pid * BLOCK_V + offs), 1.0e-6, 1.0 - 1.0e-6)
        gumbel = -tl.log(-tl.log(u))
        val = tl.where(valid_v, val / temp + gumbel, -1.0e30)
    tok = tl.argmax(val, axis=0).to(tl.int32)
    if (temp > 1.0e-5) & (pid == 0):
        tl.store(rng_ptr, seed + 1)
    tl.store(out_ptr + pid, tok)


def fused_sample_hnet_byte(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rng_step: torch.Tensor,
) -> torch.Tensor:
    """Single-launch 256-way greedy/Gumbel byte sampler for H-Net."""
    n_rows, n_vocab = int(logits.shape[0]), int(logits.shape[1])
    out = torch.empty((n_rows,), device=logits.device, dtype=torch.int32)
    if n_rows == 0:
        return out
    _fused_sample_hnet_byte_kernel[(n_rows,)](
        logits,
        temperatures,
        rng_step,
        out,
        int(logits.stride(0)),
        n_vocab,
        BLOCK_V=triton.next_power_of_2(n_vocab),
    )
    return out


@triton.jit
def _fused_ema_dechunk_step_kernel(
    slots_ptr,
    new_val_ptr,
    prob_pool_ptr,
    ema_pool_ptr,
    nv_stride,
    d_col,
    PROB_IS_POOL: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    slot = tl.load(slots_ptr + pid)
    if slot < 0:
        return
    s64 = slot.to(tl.int64)
    p_idx = s64 if PROB_IS_POOL else pid
    pt = tl.clamp(tl.load(prob_pool_ptr + p_idx).to(tl.float32), 1.0e-4, 1.0 - 1.0e-4)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < d_col
    nv = tl.load(new_val_ptr + pid * nv_stride + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    prev = tl.load(ema_pool_ptr + s64 * d_col + offs, mask=mask, other=0.0).to(
        tl.float32
    )
    upd = (pt * nv + (1.0 - pt) * prev).to(ema_pool_ptr.dtype.element_ty)
    tl.store(ema_pool_ptr + s64 * d_col + offs, upd, mask=mask)


def fused_ema_dechunk_step(
    slot_ids: torch.Tensor,
    new_val: torch.Tensor,
    prob_pool: torch.Tensor,
    ema_pool: torch.Tensor,
    prob_is_pool: bool = True,
) -> None:
    """Single-launch in-place slot-indexed EMA dechunk update skipping `slot_id < 0`."""
    n_rows, d_col = int(new_val.shape[0]), int(new_val.shape[1])
    if n_rows == 0:
        return
    assert new_val.stride(-1) == 1
    _fused_ema_dechunk_step_kernel[(n_rows,)](
        slot_ids,
        new_val,
        prob_pool,
        ema_pool,
        int(new_val.stride(0)),
        d_col,
        PROB_IS_POOL=bool(prob_is_pool),
        BLOCK_D=triton.next_power_of_2(d_col),
    )
