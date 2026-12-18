# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import functools

import torch

from vllm.utils.torch_utils import direct_register_custom_op

# MXFP8 constants
MXFP8_VALUE_DTYPE = torch.float8_e4m3fn
MXFP8_SCALE_DTYPE = torch.uint8
MXFP8_BLOCK_SIZE = 32


def swizzle_mxfp8_scale(sf: torch.Tensor, M: int, K: int) -> torch.Tensor:
    """Swizzle MXFP8 scales from row-major 2D to F8_128x4 layout."""
    scaling_vector_size = MXFP8_BLOCK_SIZE  # 32 for MXFP8
    factor = scaling_vector_size * 4  # 128

    num_m_tiles = (M + 127) // 128
    num_k_tiles = (K + factor - 1) // factor

    m_padded = num_m_tiles * 128
    k_scale_padded = num_k_tiles * 4

    scale_cols = K // scaling_vector_size
    sf_padded = torch.zeros(
        (m_padded, k_scale_padded), dtype=sf.dtype, device=sf.device
    )
    sf_padded[:M, :scale_cols] = sf

    sf_reshaped = sf_padded.view(num_m_tiles, 4, 32, num_k_tiles, 4)

    sf_swizzled = sf_reshaped.transpose(1, 3)

    return sf_swizzled.contiguous().view(-1)


def _mxfp8_e4m3_quantize_torch(
    x: torch.Tensor,
    is_sf_swizzled_layout: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Naive MXFP8 quantization.
    For each block of 32 elements along the last dimension, compute a
    shared e8m0 scale that fits the block-wise amax into the finite
    float8_e4m3fn range, and quantize each element to float8_e4m3fn.

    Returns (quantized_values [same shape, fp8], scales uint8).
    Scale shape depends on is_sf_swizzled_layout:
      False -> [..., K//32]  (row-major 2D)
      True  -> [flat swizzled 1D]
    """
    assert x.shape[-1] % MXFP8_BLOCK_SIZE == 0
    orig_shape = x.shape
    num_blocks = x.shape[-1] // MXFP8_BLOCK_SIZE

    x_fp32 = x.to(torch.float32)
    x_blocked = x_fp32.view(*orig_shape[:-1], num_blocks, MXFP8_BLOCK_SIZE)

    amax = x_blocked.abs().amax(dim=-1)
    amax = amax.clamp(min=torch.finfo(torch.float32).tiny)
    fp8_max = torch.finfo(MXFP8_VALUE_DTYPE).max
    scale_biased = torch.ceil(torch.log2(amax / fp8_max)) + 127.0
    scale_biased = scale_biased.clamp(0, 254)
    scales_uint8 = scale_biased.to(torch.uint8)

    descale = torch.exp2(scale_biased - 127.0)
    x_scaled = x_blocked / descale.unsqueeze(-1)

    x_fp8 = x_scaled.view(orig_shape).to(MXFP8_VALUE_DTYPE)

    if x.ndim == 2:
        M, K = x.shape
        scales_uint8 = scales_uint8.view(M, -1)
        if is_sf_swizzled_layout:
            scales_uint8 = swizzle_mxfp8_scale(scales_uint8, M=M, K=K)
    elif x.ndim == 3:
        B, M, K = x.shape
        scales_uint8 = scales_uint8.view(B, M, -1)
        if is_sf_swizzled_layout:
            swizzled = []
            for i in range(B):
                swizzled.append(swizzle_mxfp8_scale(scales_uint8[i], M=M, K=K))
            scales_uint8 = torch.cat(swizzled)

    return x_fp8, scales_uint8


def requant_block_fp8_to_ue8m0(
    weight: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Requantize block-FP8 weights to E4M3 with one UE8M0 scale per 1x32.

    The SM100 MegaMoE feeds its scales to the block-scaled MMA, so they have to
    be powers of two, one per row and 32 columns. A checkpoint with float32
    scales per block (e.g. 128x128) is rounded once more to get there.

    Args:
        weight: `(n, mn, k)` E4M3 values.
        scale: `(n, mn / block_m, k / block_k)` float32 dequantization
            scales (`real = weight * scale`).

    Returns:
        `(weight, sf)`: the requantized E4M3 weights and their UE8M0 scale
        bytes, `(n, mn, k / 32)` uint8.

    """
    n, mn, k = weight.shape
    _, blocks_m, blocks_k = scale.shape
    real = weight.to(torch.float32).view(n, blocks_m, -1, blocks_k, k // blocks_k)
    real.mul_(scale[:, :, None, :, None])
    return _mxfp8_e4m3_quantize_torch(real.view(n, mn, k))


def _mxfp8_quant_triton_kernel():
    """Lazily-built Triton kernel: per-32-block E8M0 scale + FP8-E4M3 quant.

    Fuses what `_mxfp8_e4m3_quantize_torch` does in several elementwise passes
    into one launch. Each program handles `[BLOCK_M, BLOCK_K]`, i.e.
    BLOCK_K / 32 MX blocks of BLOCK_M rows, so rows are read in long runs.
    With DEQUANT the E4M3 values are scaled back and stored in the output
    dtype instead, and no scales are written. With RELU2 the block is first
    replaced by ReLU² of it as the `relu_squared` op computes it (fp32, one
    rounding to the input dtype, NaN to 0), so the codes equal the quant of
    that op's output.
    """
    from vllm.triton_utils import tl, triton

    # M only bounds the masks: specializing it (M % 16, M == 1) would
    # recompile on the first odd row count during inference.
    @triton.jit(do_not_specialize=["M"])
    def _kernel(
        x_ptr,
        xq_ptr,
        s_ptr,
        M,
        K,
        sxm,
        sxk,
        sqm,
        sqk,
        ssm,
        ssk,
        BLOCK_M: tl.constexpr,
        BLOCK_K: tl.constexpr,
        FP8_MAX: tl.constexpr,
        TINY: tl.constexpr,
        DEQUANT: tl.constexpr,
        RELU2: tl.constexpr,
    ):
        offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_b = tl.program_id(1) * (BLOCK_K // 32) + tl.arange(0, BLOCK_K // 32)
        mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        x = tl.load(
            x_ptr + offs_m[:, None] * sxm + offs_k[None, :] * sxk,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        if RELU2:
            x = tl.where(x > 0, x, 0.0)
            x = (x * x).to(x_ptr.dtype.element_ty).to(tl.float32)
        x = tl.reshape(x, (BLOCK_M, BLOCK_K // 32, 32))
        # Mirror _mxfp8_e4m3_quantize_torch: the scale has to put the block amax
        # at the top of the e4m3 range rather than at 1.0, or small elements of
        # the block end up in the subnormals.
        amax = tl.maximum(tl.max(tl.abs(x), axis=2), TINY)  # [BLOCK_M, blocks]
        sb = tl.ceil(tl.log2(amax / FP8_MAX)) + 127.0
        sb = tl.minimum(tl.maximum(sb, 0.0), 254.0)
        # Scale by the reciprocal rather than dividing by ``exp2(sb - 127)``:
        # sb == 0 (an all-zero / denormal block) makes that divisor 2**-127,
        # which is subnormal in fp32 and flushes to zero on CDNA, turning the
        # block's zeros into 0/0 == NaN. The reciprocal is normal for every
        # reachable sb, and both forms are exact powers of two, so nothing
        # else changes.
        rescale = tl.exp2(127.0 - sb)
        xq = x * rescale[:, :, None]
        if DEQUANT:
            # 2**(sb - 127) from its bits: exp2 flushes the subnormal 2**-127
            # (sb == 0) to zero.
            sbi = sb.to(tl.int32)
            descale = tl.where(sbi > 0, sbi << 23, 1 << 22).to(tl.float32, bitcast=True)
            xq = xq.to(tl.float8e4nv).to(tl.float32) * descale[:, :, None]
        xq = tl.reshape(xq, (BLOCK_M, BLOCK_K))
        tl.store(
            xq_ptr + offs_m[:, None] * sqm + offs_k[None, :] * sqk,
            xq.to(xq_ptr.dtype.element_ty),
            mask=mask,
        )
        if not DEQUANT:
            tl.store(
                s_ptr + offs_m[:, None] * ssm + offs_b[None, :] * ssk,
                sb.to(tl.uint8),
                mask=(offs_m[:, None] < M) & (offs_b[None, :] < K // 32),
            )

    return _kernel


_MXFP8_QUANT_KERNEL = None


def _mxfp8_e4m3_quantize_triton(
    x: torch.Tensor,
    relu2: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 2D MXFP8 quant (non-swizzled, row-major [M, K//32] scales); with
    `relu2`, of ReLU²(x) (bf16 `x`)."""
    from vllm.triton_utils import triton

    global _MXFP8_QUANT_KERNEL
    if _MXFP8_QUANT_KERNEL is None:
        _MXFP8_QUANT_KERNEL = _mxfp8_quant_triton_kernel()

    M, K = x.shape
    x = x.contiguous()
    xq = torch.empty((M, K), dtype=MXFP8_VALUE_DTYPE, device=x.device)
    scales = torch.empty(
        (M, K // MXFP8_BLOCK_SIZE), dtype=MXFP8_SCALE_DTYPE, device=x.device
    )
    BLOCK_M, BLOCK_K = (1 if M == 1 else 4), 512
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
    _MXFP8_QUANT_KERNEL[grid](
        x,
        xq,
        scales,
        M,
        K,
        x.stride(0),
        x.stride(1),
        xq.stride(0),
        xq.stride(1),
        scales.stride(0),
        scales.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        FP8_MAX=float(torch.finfo(MXFP8_VALUE_DTYPE).max),
        TINY=float(torch.finfo(torch.float32).tiny),
        DEQUANT=False,
        RELU2=relu2,
        num_warps=2,
    )
    return xq, scales


def mxfp8_e4m3_quant_dequant(
    x: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """Round `x` to MXFP8 values in one pass, returned in `x.dtype`.

    Same values as `_mxfp8_e4m3_quantize_torch` followed by dequantization.
    `out` may alias `x`.
    """
    from vllm.triton_utils import triton

    global _MXFP8_QUANT_KERNEL
    if _MXFP8_QUANT_KERNEL is None:
        _MXFP8_QUANT_KERNEL = _mxfp8_quant_triton_kernel()

    assert x.shape[-1] % MXFP8_BLOCK_SIZE == 0
    rows = x.reshape(-1, x.shape[-1])
    if out is None:
        out = torch.empty_like(x)
    out_rows = out.view(rows.shape)
    M, K = rows.shape
    if M == 0:
        return out
    BLOCK_M, BLOCK_K = 4, 512
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, BLOCK_K))
    _MXFP8_QUANT_KERNEL[grid](
        rows,
        out_rows,
        rows,
        M,
        K,
        rows.stride(0),
        rows.stride(1),
        out_rows.stride(0),
        out_rows.stride(1),
        0,
        0,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        FP8_MAX=float(torch.finfo(MXFP8_VALUE_DTYPE).max),
        TINY=float(torch.finfo(torch.float32).tiny),
        DEQUANT=True,
        RELU2=False,
        num_warps=2,
    )
    return out


@functools.cache
def _flashinfer_mxfp8_quantize():
    """FlashInfer's MXFP8 quantize when this device uses it, else None."""
    from vllm.platforms import current_platform
    from vllm.utils.flashinfer import has_flashinfer

    if current_platform.has_device_capability(100) and has_flashinfer():
        from flashinfer import mxfp8_quantize

        return mxfp8_quantize
    return None


def _mxfp8_e4m3_quantize_impl(
    x: torch.Tensor,
    is_sf_swizzled_layout: bool = False,
    alignment: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    from vllm.platforms import current_platform

    flashinfer_mxfp8_quantize = _flashinfer_mxfp8_quantize()
    if flashinfer_mxfp8_quantize is not None:
        x_q, x_scales = flashinfer_mxfp8_quantize(
            x,
            is_sf_swizzled_layout=is_sf_swizzled_layout,
            alignment=alignment if alignment > 0 else 32,
            backend="cute-dsl",
        )
        if x_scales.ndim == 1 and x.ndim == 2 and not is_sf_swizzled_layout:
            x_scales = x_scales.view(x.size(0), -1)
        return x_q, x_scales

    # ROCm: a single fused Triton kernel beats the multi-pass torch path for the
    # common 2D, non-swizzled activation-quant case (used by the native MX
    # linear/MoE). Falls back to torch otherwise (3D weights, swizzled layout).
    if (
        current_platform.is_rocm()
        and not is_sf_swizzled_layout
        and x.ndim == 2
        and x.shape[-1] % MXFP8_BLOCK_SIZE == 0
    ):
        return _mxfp8_e4m3_quantize_triton(x)

    return _mxfp8_e4m3_quantize_torch(x, is_sf_swizzled_layout)


def mxfp8_e4m3_quantize(
    x: torch.Tensor,
    is_sf_swizzled_layout: bool = False,
    alignment: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    # The custom op is only needed as a Dynamo boundary.
    if not torch.compiler.is_compiling():
        return _mxfp8_e4m3_quantize_impl(x, is_sf_swizzled_layout, alignment)
    return torch.ops.vllm.mxfp8_quantize(x, is_sf_swizzled_layout, alignment)


def mxfp8_e4m3_quantize_relu2(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`mxfp8_e4m3_quantize` of `relu_squared(x)` (ReLU² in fp32, rounded to
    `x`'s dtype once, NaN to 0), in one launch for 2D BF16 rows on ROCm."""
    from vllm.platforms import current_platform

    if (
        current_platform.is_rocm()
        and x.ndim == 2
        and x.dtype == torch.bfloat16
        and x.shape[-1] % MXFP8_BLOCK_SIZE == 0
        and _flashinfer_mxfp8_quantize() is None
    ):
        return _mxfp8_e4m3_quantize_triton(x, relu2=True)
    xf = x.float()
    return mxfp8_e4m3_quantize(torch.where(xf > 0, xf * xf, 0.0).to(x.dtype))


def dequant_mxfp8_to_bf16(x: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Dequantize MXFP8 tensor to BF16."""
    x_float = x.to(torch.float32)

    num_blocks = x.shape[-1] // MXFP8_BLOCK_SIZE
    x_blocked = x_float.view(*x.shape[:-1], num_blocks, MXFP8_BLOCK_SIZE)

    descale = torch.exp2(scales.to(torch.float32) - 127.0)

    dequantized = x_blocked * descale.unsqueeze(-1)

    dequantized = dequantized.view(*x.shape)

    return dequantized.to(torch.bfloat16)


def mxfp8_e4m3fn_to_e4m3fnuz(
    w: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reinterpret MXFP8 e4m3fn weights as e4m3fnuz without changing values.

    The same bits read as fnuz are worth half, so each E8M0 exponent goes up
    by one. 0x80 is -0 in fn but NaN in fnuz, so it becomes 0. The weight is
    updated in place. Exponents 254 and 255 cannot be bumped and become 0xFF
    (NaN); real checkpoints never use them.
    """
    assert w.dtype == torch.float8_e4m3fn and scale.dtype == torch.uint8
    w_i8 = w.view(torch.int8)
    w_i8.masked_fill_(w_i8 == -128, 0)
    scale = torch.where(scale >= 254, 255, scale + 1)
    return w_i8.view(torch.float8_e4m3fnuz), scale


def mxfp8_e4m3_quantize_fake(
    x: torch.Tensor,
    is_sf_swizzled_layout: bool = False,
    alignment: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fake implementation for torch.compile tracing."""
    fp_data = torch.empty_like(x, dtype=MXFP8_VALUE_DTYPE)

    block_size = MXFP8_BLOCK_SIZE

    if x.ndim == 2:
        M, N = x.shape
        K = (N + block_size - 1) // block_size
        if is_sf_swizzled_layout:
            M_padded = ((M + 127) // 128) * 128
            K_padded = ((K + 3) // 4) * 4
            scales = torch.empty(
                M_padded * K_padded, dtype=MXFP8_SCALE_DTYPE, device=x.device
            )
        else:
            scales = torch.empty((M, K), dtype=MXFP8_SCALE_DTYPE, device=x.device)
    elif x.ndim == 3:
        B, M, N = x.shape
        K = (N + block_size - 1) // block_size
        if is_sf_swizzled_layout:
            M_padded = ((M + 127) // 128) * 128
            K_padded = ((K + 3) // 4) * 4
            scales = torch.empty(
                B * M_padded * K_padded, dtype=MXFP8_SCALE_DTYPE, device=x.device
            )
        else:
            scales = torch.empty((B, M, K), dtype=MXFP8_SCALE_DTYPE, device=x.device)
    else:
        scale_shape = list(x.shape)
        scale_shape[-1] = (x.shape[-1] + block_size - 1) // block_size
        scales = torch.empty(scale_shape, dtype=MXFP8_SCALE_DTYPE, device=x.device)

    return fp_data, scales


direct_register_custom_op(
    op_name="mxfp8_quantize",
    op_func=_mxfp8_e4m3_quantize_impl,
    fake_impl=mxfp8_e4m3_quantize_fake,
)


def xpu_mxfp8_quantize(
    x: torch.Tensor, dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.xpu_mxfp8_quantize(x, dtype)
