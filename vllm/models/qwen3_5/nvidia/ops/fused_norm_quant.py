# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gemma (1 + w) add-RMSNorm fused with the consumer linear's input quant.

Replaces `gemma_fused_add_rmsnorm` followed by a standalone static FP8,
dynamic per-token FP8 (`scaled_fp8_quant`), dynamic per-token-group-128 FP8
(`per_token_group_quant_fp8`, block-FP8 checkpoints), dynamic per-token INT8
(`scaled_int8_quant`), or NVFP4 (`scaled_fp4_quant`) kernel. The quantized
values are computed from the bf16-rounded normed activation with the same
scale arithmetic as those kernels, so codes match the unfused chain.

`gemma_add_rms_norm` is the same kernel without the quant epilogue, used
as the pre-SM80 fallback where flashinfer's norm module cannot JIT-build.
"""

import torch

import vllm.envs as envs
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8StaticTensorSym,
    kInt8DynamicTokenSym,
    kNvfp4Dynamic,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up

FP8_DTYPE = torch.float8_e4m3fn
FP8_MAX = tl.constexpr(448.0)
# min_scaling_factor in csrc/quantization/utils.cuh: 1 / (448 * 512).
FP8_MIN_SCALE = tl.constexpr(1.0 / (448.0 * 512.0))
# per_token_group_quant_fp8's default eps (floor of the group absmax).
FP8_GROUP_EPS = tl.constexpr(1e-10)
FP8_GROUP_SIZE = 128

# Consumer input quant key -> the kernel's QUANT epilogue.
_QUANT = {
    kFp8StaticTensorSym: "fp8",
    kFp8DynamicTokenSym: "fp8_token",
    kFp8Dynamic128Sym: "fp8_group128",
    kInt8DynamicTokenSym: "int8_token",
    kNvfp4Dynamic: "nvfp4",
}


@triton.jit
def _rcp_approx_ftz(x):
    # Matches reciprocal_approximate_ftz in csrc/quantization/fp4/nvfp4_utils.cuh.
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


@triton.jit
def _gemma_add_rms_norm_quant_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    scale_ptr,
    q_ptr,
    sf_ptr,
    y_ptr,
    eps,
    x_unscale,
    num_rows,
    H: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    FP16_PARTIAL: tl.constexpr,
    # "none" (plain norm) | "fp8" | "fp8_token" | "fp8_group128"
    # | "int8_token" | "nvfp4"
    QUANT: tl.constexpr,
    WRITE_Y: tl.constexpr,
    launch_pdl: tl.constexpr,
    TRIGGER_EARLY: tl.constexpr,
):
    # Index the row as [G, 8, 2]: G groups of 16 (one NVFP4 block each) of 8
    # (lo, hi) pairs, so block reductions and fp4 packing need no reshapes.
    G: tl.constexpr = triton.next_power_of_2(H) // 16
    row = tl.program_id(0).to(tl.int64)
    g = tl.arange(0, G)
    pair = tl.arange(0, 8)
    cols = (
        g[:, None, None] * 16 + pair[None, :, None] * 2 + tl.arange(0, 2)[None, None, :]
    )
    mask = cols < H

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        if TRIGGER_EARLY:
            # Launch dependents before the loads: the consumer (e.g. the
            # weight-loading GEMM) overlaps with this kernel.
            tl.extra.cuda.gdc_launch_dependents()
    x = tl.load(x_ptr + row * H + cols, mask=mask, other=0.0)
    if HAS_RESIDUAL:
        r = tl.load(res_ptr + row * H + cols, mask=mask, other=0.0)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0)
    if QUANT == "fp8" or QUANT == "nvfp4":
        scale = tl.load(scale_ptr)
    if FP16_PARTIAL:
        # x is an all-reduced FP16 partial sum: unscale and round to the
        # residual dtype, as the unfused path does.
        x = (x.to(tl.float32) * x_unscale).to(res_ptr.dtype.element_ty)

    h = x.to(tl.float32)
    if HAS_RESIDUAL:
        h += r.to(tl.float32)
        # The norm uses the fp32 sum, like flashinfer's fused_add_rmsnorm.
        tl.store(res_ptr + row * H + cols, h, mask=mask)
    var = tl.sum(h * h) / H
    rstd = tl.rsqrt(var + eps)
    # Round to the activation dtype, like the unfused norm output.
    y = (h * rstd * (1.0 + w.to(tl.float32))).to(x.dtype)
    if QUANT == "none" or WRITE_Y:
        tl.store(y_ptr + row * H + cols, y, mask=mask)
    if QUANT == "nvfp4":
        # scaled_fp4_quant numerics; `scale` is the global scale
        # (448 * 6 / amax).
        y32 = y.to(tl.float32)
        vmax = tl.max(tl.max(tl.abs(y32), axis=2), axis=1)
        sf = scale * (vmax * _rcp_approx_ftz(tl.full((G,), 6.0, tl.float32)))
        sf_fp8 = tl.minimum(sf, FP8_MAX).to(tl.float8e4nv)
        sf32 = sf_fp8.to(tl.float32)
        out_scale = tl.where(
            sf32 != 0.0, _rcp_approx_ftz(sf32 * _rcp_approx_ftz(scale)), 0.0
        )
        lo, hi = tl.split(y32 * out_scale[:, None, None])
        pcols = g[:, None] * 8 + pair[None, :]
        tl.store(
            q_ptr + row * (H // 2) + pcols, _cvt_e2m1x2(lo, hi), mask=pcols < H // 2
        )

        # Swizzled 128x4 scale layout [m_tile, k_tile, 32, 4, 4].
        num_k_tiles: tl.constexpr = (H // 16 + 3) // 4
        sf_off = (
            ((row >> 7) * num_k_tiles + (g >> 2)) * 512
            + (row & 31) * 16
            + ((row >> 5) & 3) * 4
            + (g & 3)
        )
        tl.store(sf_ptr + sf_off, sf_fp8, mask=g < H // 16)
    elif QUANT == "fp8":
        inv_scale = tl.math.div_rn(1.0, scale)
        q = tl.clamp(y.to(tl.float32) * inv_scale, -FP8_MAX, FP8_MAX)
        tl.store(q_ptr + row * H + cols, q, mask=mask)
    elif QUANT == "fp8_token":
        # dynamic_per_token_scaled_fp8_quant numerics: IEEE divisions by
        # max(amax / 448, min scale). Masked columns are 0, so amax is exact.
        y32 = y.to(tl.float32)
        token_scale = tl.maximum(
            tl.math.div_rn(tl.max(tl.abs(y32)), FP8_MAX), FP8_MIN_SCALE
        )
        q = tl.clamp(tl.math.div_rn(y32, token_scale), -FP8_MAX, FP8_MAX)
        tl.store(q_ptr + row * H + cols, q, mask=mask)
        tl.store(sf_ptr + row, token_scale)
    elif QUANT == "fp8_group128":
        # per_token_group_quant_fp8 numerics (group 128): scale =
        # max(amax, eps) / 448, then x * (1 / scale), both IEEE. A group is
        # 8 consecutive 16-wide blocks of the [G, 8, 2] row view. Scales are
        # written column-major, (num_rows, H // 128) with strides (1, num_rows).
        NG: tl.constexpr = G // 8
        y32 = tl.reshape(y.to(tl.float32), (NG, 128))
        amax = tl.maximum(tl.max(tl.abs(y32), axis=1), FP8_GROUP_EPS)
        group_scale = tl.math.div_rn(amax, FP8_MAX)
        inv = tl.math.div_rn(1.0, group_scale)
        q = tl.clamp(y32 * inv[:, None], -FP8_MAX, FP8_MAX)
        gcols = tl.reshape(cols, (NG, 128))
        tl.store(q_ptr + row * H + gcols, q, mask=gcols < H)
        grp = tl.arange(0, NG)
        tl.store(sf_ptr + grp * num_rows + row, group_scale, mask=grp < H // 128)
    elif QUANT == "int8_token":
        # dynamic_scaled_int8_quant_kernel numerics: scale = amax / 127,
        # inv_scale = 0 if amax == 0 else 127 / amax, round-to-nearest-even.
        # Masked columns are 0, so amax is exact.
        y32 = y.to(tl.float32)
        amax = tl.max(tl.abs(y32))
        token_scale = tl.math.div_rn(amax, 127.0)
        inv_scale = tl.where(amax == 0.0, 0.0, tl.math.div_rn(127.0, amax))
        q = tl.clamp(tl.extra.cuda.libdevice.rint(y32 * inv_scale), -128.0, 127.0).to(
            tl.int8
        )
        tl.store(q_ptr + row * H + cols, q, mask=mask)
        tl.store(sf_ptr + row, token_scale)

    if launch_pdl and not TRIGGER_EARLY:
        tl.extra.cuda.gdc_launch_dependents()


def gemma_add_rms_norm_quant(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    scale: torch.Tensor | None,
    key: QuantKey,
    write_y: bool = False,
    x_unscale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Gemma RMSNorm of `x (+ residual)` quantized for the next linear.

    Args:
        x: (num_tokens, hidden) bf16/fp16 activation, contiguous. Read only.
        residual: same shape as x, or None. Updated in place to x + residual.
        weight: (hidden,) Gemma norm weight; the norm scales by (1 + weight).
        eps: RMS norm epsilon.
        scale: FP8: the static per-tensor input scale, or None for dynamic
            per-token FP8/INT8. NVFP4: the global scale
            (`input_global_scale_inv`).
        key: the consumer's input quant key: static per-tensor FP8,
            dynamic per-token FP8, dynamic per-token-group-128 FP8 (needs
            hidden % 128 == 0), dynamic per-token INT8, or NVFP4 with
            swizzled 128x4 block scales.
        write_y: also return the bf16 normed activation.
        x_unscale: x holds all-reduced FP16 partial sums (prescaled by
            `1 / x_unscale`) of a BF16 model; they are unscaled and rounded
            to the residual's dtype before the add, and y has that dtype.

    Returns:
        `(q, block_scale, y)`: quantized data (fp8, int8, or packed fp4 uint8),
        NVFP4 block scales (fp8, `(round_up(M, 128), round_up(H // 16, 4))`;
        rows >= M are left unwritten), `scale` for static FP8 or the
        `(M, 1)` fp32 token scales for dynamic FP8/INT8, the `(M, H // 128)`
        fp32 group scales (column-major, strides `(1, M)`) for group-128 FP8,
        and the normed activation (or None).

    """
    assert x.dim() == 2 and x.is_contiguous()
    assert x.dtype in (torch.bfloat16, torch.float16)
    assert residual is None or (residual.shape == x.shape and residual.is_contiguous())
    assert weight.shape == (x.shape[1],) and weight.is_contiguous()
    quant = _QUANT[key]
    assert (scale is None) == (quant in ("fp8_token", "fp8_group128", "int8_token"))
    if scale is not None:
        assert scale.numel() == 1 and scale.dtype == torch.float32
    fp16_partial = x_unscale is not None
    if fp16_partial:
        assert (
            x.dtype == torch.float16
            and residual is not None
            and residual.dtype == torch.bfloat16
        )
    M, H = x.shape
    if quant == "fp8_token":
        q = torch.empty((M, H), dtype=FP8_DTYPE, device=x.device)
        block_scale = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    elif quant == "fp8_group128":
        assert H % FP8_GROUP_SIZE == 0
        q = torch.empty((M, H), dtype=FP8_DTYPE, device=x.device)
        # Column-major, the layout the CUTLASS block-FP8 kernel reads.
        block_scale = torch.empty(
            (H // FP8_GROUP_SIZE, M), dtype=torch.float32, device=x.device
        ).t()
    elif quant == "int8_token":
        q = torch.empty((M, H), dtype=torch.int8, device=x.device)
        block_scale = torch.empty((M, 1), dtype=torch.float32, device=x.device)
    elif quant == "nvfp4":
        # Whole 4-column scale tiles: padded scale columns are not written.
        assert H % 64 == 0
        q = torch.empty((M, H // 2), dtype=torch.uint8, device=x.device)
        block_scale = torch.empty(
            (round_up(M, 128), round_up(H // 16, 4) // 4),
            dtype=torch.int32,
            device=x.device,
        ).view(FP8_DTYPE)
    else:
        q = torch.empty((M, H), dtype=FP8_DTYPE, device=x.device)
        block_scale = scale
    y_like = residual if fp16_partial else x
    y = torch.empty_like(y_like) if write_y else None
    if M == 0:
        return q, block_scale, y

    # Swept on GB300 at H=5120, M=1..8192: within 3% of the best of 2/4/8/16
    # warps at every swept M except NVFP4 M=129 (4%). Per-token FP8 (swept
    # on SM120) needs 8 warps above that for its row amax, not 4.
    max_m_16_warps = 128 if quant == "nvfp4" else 384
    large_m_warps = 8 if quant in ("fp8_token", "fp8_group128", "int8_token") else 4
    # Batch invariance: the warp count sets a row's reduction order.
    use_16_warps = max_m_16_warps >= M and not envs.VLLM_BATCH_INVARIANT
    _gemma_add_rms_norm_quant_kernel[(M,)](
        x,
        residual if residual is not None else x,
        weight,
        scale,
        q,
        block_scale,
        y if y is not None else x,
        eps,
        x_unscale if fp16_partial else 1.0,
        M,
        H=H,
        HAS_RESIDUAL=residual is not None,
        FP16_PARTIAL=fp16_partial,
        QUANT=quant,
        WRITE_Y=write_y,
        num_warps=16 if use_16_warps else large_m_warps,
        launch_pdl=current_platform.is_arch_support_pdl(),
        # Overlaps the consumer's weight load with this kernel. Swept on
        # GB300: ~2% win at M <= 128; the prelaunched consumer grid steals
        # SMs at M >= 192 (fp8 +4-7%).
        TRIGGER_EARLY=M <= 128,
    )
    return q, block_scale, y


def gemma_add_rms_norm(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    x_unscale: float | None = None,
) -> torch.Tensor:
    """Gemma RMSNorm of `x (+ residual)` without quantization.

    The pre-SM80 fallback for flashinfer's norm kernels, whose JIT build
    fails there, and the norm for FP16 partial sums (`x_unscale`, as in
    `gemma_add_rms_norm_quant`). `x` is read only; `residual` is updated in
    place. Returns the normed activation in the residual's dtype (x's
    without a residual).
    """
    assert x.dim() == 2 and x.is_contiguous()
    assert x.dtype in (torch.bfloat16, torch.float16)
    assert residual is None or (residual.shape == x.shape and residual.is_contiguous())
    assert weight.shape == (x.shape[1],) and weight.is_contiguous()
    fp16_partial = x_unscale is not None
    if fp16_partial:
        assert x.dtype == torch.float16 and residual is not None
    M, H = x.shape
    y = torch.empty_like(residual if fp16_partial else x)
    if M == 0:
        return y

    _gemma_add_rms_norm_quant_kernel[(M,)](
        x,
        residual if residual is not None else x,
        weight,
        x,  # scale, q, sf: unread when QUANT == "none"
        x,
        x,
        y,
        eps,
        x_unscale if fp16_partial else 1.0,
        M,
        H=H,
        HAS_RESIDUAL=residual is not None,
        FP16_PARTIAL=fp16_partial,
        QUANT="none",
        WRITE_Y=True,
        # Batch invariance: the warp count sets a row's reduction order.
        num_warps=16 if M <= 384 and not envs.VLLM_BATCH_INVARIANT else 4,
        launch_pdl=current_platform.is_arch_support_pdl(),
        TRIGGER_EARLY=M <= 128,
    )
    return y
