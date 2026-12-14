# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
    calc_rows_per_block,
)
from vllm.triton_utils import tl, triton


@triton.jit
def _rcp_approx_ftz(x):
    # reciprocal_approximate_ftz in csrc/quantization/fp4/nvfp4_utils.cuh.
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=r,r",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _cvt_e2m1x2(lo, hi):
    """Pack fp32 (lo, hi) pairs into E2M1 bytes (lo in the low nibble)."""
    return tl.inline_asm_elementwise(
        """
        {
        .reg .b8 b0, b1, b2, b3;
        cvt.rn.satfinite.e2m1x2.f32 b0, $5, $1;
        cvt.rn.satfinite.e2m1x2.f32 b1, $6, $2;
        cvt.rn.satfinite.e2m1x2.f32 b2, $7, $3;
        cvt.rn.satfinite.e2m1x2.f32 b3, $8, $4;
        mov.b32 $0, {b0, b1, b2, b3};
        }
        """,
        "=r,r,r,r,r,r,r,r,r",
        [lo, hi],
        dtype=tl.uint8,
        is_pure=True,
        pack=4,
    )


@triton.jit(do_not_specialize=["M"])
def _fused_gdn_gated_rms_norm_kernel(
    x_ptr,
    z_ptr,
    w_ptr,
    out_ptr,
    scale_ptr,
    q_ptr,
    sf_ptr,
    stride_x_tok,
    stride_z_tok,
    stride_out_tok,
    M,  # number of tokens
    eps,
    N: tl.constexpr,  # head_v_dim
    BLOCK_N: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    ACTIVATION: tl.constexpr,
    QUANT_FP8: tl.constexpr,
    QUANT_NVFP4: tl.constexpr = False,  # out = y; q, sf = NVFP4 of y
    W_PER_HEAD: tl.constexpr = False,  # weight (heads * N,) instead of (N,)
    ROUND_NORMED: tl.constexpr = False,  # bf16(w * bf16(norm)), as Mixer2
    K: tl.constexpr = 0,  # row width (heads * N) for the NVFP4 outputs
):
    """FLA-equivalent per-head gated RMS norm with token-strided z."""
    row_start = tl.program_id(0) * ROWS_PER_BLOCK
    head = tl.program_id(1)

    rows = row_start + tl.arange(0, ROWS_PER_BLOCK)
    cols = tl.arange(0, BLOCK_N)
    row_mask = rows[:, None] < M
    col_mask = cols[None, :] < N
    mask = row_mask & col_mask

    x_ptrs = (
        x_ptr + rows[:, None].to(tl.int64) * stride_x_tok + head * N + cols[None, :]
    )
    z_ptrs = (
        z_ptr + rows[:, None].to(tl.int64) * stride_z_tok + head * N + cols[None, :]
    )

    x = tl.load(x_ptrs, mask=mask, other=0.0).to(tl.float32)

    if not NORM_BEFORE_GATE:
        z = tl.load(z_ptrs, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == "swish" or ACTIVATION == "silu":
            x *= z * tl.sigmoid(z)
        elif ACTIVATION == "sigmoid":
            x *= tl.sigmoid(z)

    xbar = tl.where(mask, x, 0.0)
    var = tl.sum(xbar * xbar, axis=1) / N
    rstd = tl.rsqrt(var + eps)

    w_off = head * N if W_PER_HEAD else 0
    w = tl.load(w_ptr + w_off + cols, mask=cols < N, other=0.0).to(tl.float32)
    if ROUND_NORMED:
        y = (x * rstd[:, None]).to(x_ptr.dtype.element_ty).to(tl.float32)
        y = y * w[None, :]
    else:
        y = x * rstd[:, None] * w[None, :]

    if NORM_BEFORE_GATE:
        z = tl.load(z_ptrs, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == "swish" or ACTIVATION == "silu":
            y *= z * tl.sigmoid(z)
        elif ACTIVATION == "sigmoid":
            y *= tl.sigmoid(z)

    out_ptrs = (
        out_ptr + rows[:, None].to(tl.int64) * stride_out_tok + head * N + cols[None, :]
    )
    if QUANT_FP8:
        # Static FP8 from the bf16-rounded output, like scaled_fp8_quant.
        y = y.to(x_ptr.dtype.element_ty).to(tl.float32)
        y = y * tl.math.div_rn(1.0, tl.load(scale_ptr))
        y = tl.clamp(y, -448.0, 448.0)
    tl.store(out_ptrs, y.to(out_ptr.dtype.element_ty), mask=mask)
    if QUANT_NVFP4:
        # scaled_fp4_quant numerics on the stored 16-bit y, per 16 columns.
        NB: tl.constexpr = BLOCK_N // 16
        gs = tl.load(scale_ptr)
        y32 = y.to(out_ptr.dtype.element_ty).to(tl.float32)
        vmax = tl.max(tl.abs(tl.reshape(y32, (ROWS_PER_BLOCK, NB, 16))), axis=2)
        sf = gs * (vmax * _rcp_approx_ftz(tl.full(vmax.shape, 6.0, tl.float32)))
        sf_fp8 = tl.minimum(sf, 448.0).to(tl.float8e4nv)
        sf32 = sf_fp8.to(tl.float32)
        out_scale = tl.where(
            sf32 != 0.0, _rcp_approx_ftz(sf32 * _rcp_approx_ftz(gs)), 0.0
        )
        lo, hi = tl.split(tl.reshape(y32, (ROWS_PER_BLOCK, NB, 8, 2)))
        lo = lo * out_scale[:, :, None]
        hi = hi * out_scale[:, :, None]
        blk = tl.arange(0, NB)
        pair = tl.arange(0, 8)
        qcols = head * (N // 2) + blk[None, :, None] * 8 + pair[None, None, :]
        r3 = rows[:, None, None]
        tl.store(
            q_ptr + r3.to(tl.int64) * (K // 2) + qcols,
            _cvt_e2m1x2(lo, hi),
            mask=r3 < M,
        )
        # Swizzled 128x4 scale layout [m_tile, k_tile, 32, 4, 4].
        num_k_tiles: tl.constexpr = (K // 16 + 3) // 4
        g = head * NB + blk[None, :]
        r2 = rows[:, None].to(tl.int64)
        sf_off = (
            ((r2 >> 7) * num_k_tiles + (g >> 2)) * 512
            + (r2 & 31) * 16
            + ((r2 >> 5) & 3) * 4
            + (g & 3)
        )
        tl.store(sf_ptr + sf_off, sf_fp8, mask=rows[:, None] < M)


def fused_gdn_gated_rms_norm(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
    eps: float,
    num_v_heads: int,
    head_v_dim: int,
    norm_before_gate: bool,
    activation: str,
    scale: torch.Tensor | None = None,
) -> None:
    """Gated RMS norm `out = rms_norm(x) * act(z)` for Qwen3.5 GDN.

    Args:
        x: (num_tokens, num_v_heads * head_v_dim), contiguous. May alias out.
        z: (num_tokens, num_v_heads * head_v_dim) gate values, typically a
            strided view into the packed in_proj_qkvz output. Only the last
            dim must be contiguous.
        weight: (head_v_dim,) shared per-head norm weight.
        out: (num_tokens, num_v_heads * head_v_dim), contiguous.
        eps: RMS norm epsilon.
        num_v_heads: number of V heads per TP rank.
        head_v_dim: head_v_dim (per-row norm size).
        norm_before_gate: if True, out = norm(x) * act(z), else
            out = norm(x * act(z)).
        activation: "swish"/"silu" or "sigmoid".
        scale: optional static per-tensor FP8 scale; when given, out is
            float8_e4m3fn and must not alias x.

    """
    assert x.shape == z.shape == out.shape and x.dim() == 2
    assert x.stride(-1) == 1 and z.stride(-1) == 1 and out.stride(-1) == 1
    assert weight.shape == (head_v_dim,) and weight.stride(0) == 1
    assert x.shape[1] == num_v_heads * head_v_dim
    quant_fp8 = scale is not None
    if scale is not None:
        assert out.dtype == torch.float8_e4m3fn and scale.numel() == 1

    num_tokens = x.shape[0]
    if num_tokens == 0:
        return
    block_n = triton.next_power_of_2(head_v_dim)
    rows_per_block = calc_rows_per_block(num_tokens, x.device)
    grid = (triton.cdiv(num_tokens, rows_per_block), num_v_heads)
    _fused_gdn_gated_rms_norm_kernel[grid](
        x,
        z,
        weight,
        out,
        scale if quant_fp8 else weight,
        weight,  # q, sf: unread without QUANT_NVFP4
        weight,
        x.stride(0),
        z.stride(0),
        out.stride(0),
        num_tokens,
        eps,
        N=head_v_dim,
        BLOCK_N=block_n,
        ROWS_PER_BLOCK=rows_per_block,
        NORM_BEFORE_GATE=norm_before_gate,
        ACTIVATION=activation,
        QUANT_FP8=quant_fp8,
        num_warps=min(max(block_n // 256, 1), 8),
    )


def gated_rms_norm_nvfp4_dual(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    num_heads: int,
    head_dim: int,
    global_scale: torch.Tensor,
    norm_before_gate: bool = False,
    activation: str = "silu",
    weight_per_head: bool = False,
    round_normed: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gated RMS norm (per head of `head_dim` columns) that also writes the
    NVFP4 quantization of its 16-bit output (block 16, global scale
    `global_scale`, swizzled 128x4 scales; scale rows >= M are left unwritten).

    Returns `(q, block_scale, y)`. `weight_per_head` takes a (num_heads *
    head_dim,) weight (Mamba2 group norm); `round_normed` rounds the normed
    value to x's dtype before the weight, as Mixer2RMSNormGated does.
    """
    from vllm.utils.math_utils import round_up

    m, k = x.shape
    assert z.shape == x.shape and x.stride(-1) == 1 and z.stride(-1) == 1
    assert k == num_heads * head_dim and k % 64 == 0
    assert head_dim % 16 == 0 and head_dim == triton.next_power_of_2(head_dim)
    assert weight.numel() == (k if weight_per_head else head_dim)
    assert weight.is_contiguous()
    assert global_scale.numel() == 1 and global_scale.dtype == torch.float32
    q = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    block_scale = torch.empty(
        (round_up(m, 128), round_up(k // 16, 4) // 4),
        dtype=torch.int32,
        device=x.device,
    ).view(torch.float8_e4m3fn)
    y = torch.empty((m, k), dtype=x.dtype, device=x.device)
    if m == 0:
        return q, block_scale, y
    rows_per_block = calc_rows_per_block(m, x.device)
    grid = (triton.cdiv(m, rows_per_block), num_heads)
    _fused_gdn_gated_rms_norm_kernel[grid](
        x,
        z,
        weight,
        y,
        global_scale,
        q,
        block_scale,
        x.stride(0),
        z.stride(0),
        y.stride(0),
        m,
        eps,
        N=head_dim,
        BLOCK_N=head_dim,
        ROWS_PER_BLOCK=rows_per_block,
        NORM_BEFORE_GATE=norm_before_gate,
        ACTIVATION=activation,
        QUANT_FP8=False,
        QUANT_NVFP4=True,
        W_PER_HEAD=weight_per_head,
        ROUND_NORMED=round_normed,
        K=k,
        num_warps=min(max(head_dim // 256, 1), 8),
    )
    return q, block_scale, y
