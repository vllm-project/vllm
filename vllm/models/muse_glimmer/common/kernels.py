# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kernels for the Muse Glimmer text decoder."""

from functools import cache

import torch

from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    get_fp8_min_max,
    kFp8DynamicTokenSym,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit
def _apply_gate_kernel(
    X,
    Gate,
    Out,
    stride,
    width: tl.constexpr,
    BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < width
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    gate = tl.load(Gate + row * stride + col, mask, other=0)
    idx = row * width + col
    value = tl.load(X + idx, mask, other=0)
    # Match the rounding of torch.sigmoid on the packed gate.
    weight = tl.sigmoid(gate.to(tl.float32)).to(tl.bfloat16)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(Out + idx, value * weight, mask)


def apply_packed_gate(x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Read the strided gate directly from the packed QKVG projection."""
    if (
        not x.is_contiguous()
        or gate.stride(-1) != 1
        or x.dtype != torch.bfloat16
        or gate.dtype != x.dtype
    ):
        return torch.sigmoid(gate) * x
    n, width = x.shape
    out = torch.empty_like(x)
    if n:
        block = 1024
        _apply_gate_kernel[(n, triton.cdiv(width, block))](
            x,
            gate,
            out,
            gate.stride(0),
            width,
            block,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )
    return out


@triton.jit(do_not_specialize=["num_tokens"])
def _weightless_qk_norm_rope_kernel(
    qkv,
    positions,
    cos_sin_cache,
    q,
    k,
    num_tokens,
    qkv_stride,
    position_stride,
    num_q_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    eps: tl.constexpr,
    q_scale: tl.constexpr,
    BLOCK: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    # Each program handles the same head across a block of tokens.
    tokens = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    head = tl.program_id(1)
    cols = tl.arange(0, 64)
    active = tokens < num_tokens
    rows = tokens.to(tl.int64)
    src = qkv + rows[:, None] * qkv_stride + head * 128 + cols[None, :]
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    x = tl.load(src, active[:, None], 0.0).to(tl.float32)
    y = tl.load(src + 64, active[:, None], 0.0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x + y * y, axis=1) / 128 + eps)
    # Keep both BF16 rounding points in the unfused norm and query scale.
    x = (x * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    y = (y * inv[:, None]).to(tl.bfloat16).to(tl.float32)
    if head < num_q_heads:
        x = (x * q_scale).to(tl.bfloat16).to(tl.float32)
        y = (y * q_scale).to(tl.bfloat16).to(tl.float32)
        dst = q + (rows * num_q_heads + head)[:, None] * 128 + cols[None, :]
    else:
        row = rows * num_kv_heads + head - num_q_heads
        dst = k + row[:, None] * 128 + cols[None, :]

    if cos_sin_cache is not None:
        pos = tl.load(positions + rows * position_stride, active, 0).to(tl.int64)
        angles = cos_sin_cache + pos[:, None] * 128 + cols[None, :]
        cos = tl.load(angles).to(tl.float32)
        sin = tl.load(angles + 64).to(tl.float32)
        x, y = x * cos - y * sin, y * cos + x * sin

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(dst, x, active[:, None])
    tl.store(dst + 64, y, active[:, None])


def fused_weightless_qk_norm_rope(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    num_q_heads: int,
    num_kv_heads: int,
    eps: float,
    q_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize packed BF16 Q/K with 128-wide heads, scale Q and apply NeoX RoPE."""
    n = qkv.shape[0]
    q = qkv.new_empty((n, num_q_heads * 128))
    k = qkv.new_empty((n, num_kv_heads * 128))
    if n == 0:
        return q, k
    block = 8
    grid = (triton.cdiv(n, block), num_q_heads + num_kv_heads)
    _weightless_qk_norm_rope_kernel[grid](
        qkv,
        positions,
        cos_sin_cache,
        q,
        k,
        n,
        qkv.stride(0),
        positions.stride(0),
        num_q_heads,
        num_kv_heads,
        eps,
        q_scale,
        block,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return q, k


@cache
def _bf16_soft_cap_table(
    device: torch.device, scale: float, cap: float
) -> torch.Tensor:
    # The 128 KiB table preserves all four BF16 rounding steps, including tanh.
    bits = torch.arange(1 << 16, device=device, dtype=torch.int32)
    values = bits.to(torch.int16).view(torch.bfloat16)
    return cap * torch.tanh((values * scale) / cap)


@triton.jit(do_not_specialize=["n"])
def _soft_cap_kernel(x, table, out, n, BLOCK: tl.constexpr, launch_pdl: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    values = tl.load(x + offsets, offsets < n, other=0)
    index = values.to(tl.uint16, bitcast=True).to(tl.int32)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out + offsets, tl.load(table + index), offsets < n)


def scale_and_soft_cap(
    logits: torch.Tensor, scale: float, cap: float | None
) -> torch.Tensor:
    """Apply the model's output scale before soft-capping the logits."""
    if cap is None:
        return logits * scale
    if (
        HAS_TRITON
        and logits.is_cuda
        and logits.dtype == torch.bfloat16
        and logits.is_contiguous()
        and logits.numel() > 0
    ):
        table = _bf16_soft_cap_table(logits.device, scale, cap)
        out = torch.empty_like(logits)
        block = 2048
        _soft_cap_kernel[(triton.cdiv(logits.numel(), block),)](
            logits,
            table,
            out,
            logits.numel(),
            block,
            launch_pdl=current_platform.is_arch_support_pdl(),
        )
        return out
    return cap * torch.tanh((logits * scale) / cap)


@triton.jit
def _sandwich_norm_kernel(
    X,
    Residual,
    Post,
    Pre,
    Y,
    ResidualOut,
    QOut,
    ScaleOut,
    x_stride,
    residual_stride,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    POST_EPS: tl.constexpr,
    PRE_EPS: tl.constexpr,
    QUANT_OUT: tl.constexpr,
    FP8_MAX: tl.constexpr,
    MIN_SCALE: tl.constexpr,
    EVICT_FIRST: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    col = tl.arange(0, BLOCK)
    mask = col < WIDTH
    row = tl.program_id(0).to(tl.int64)
    idx = row * WIDTH + col
    ev: tl.constexpr = "evict_first" if EVICT_FIRST else ""
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    x = tl.load(X + row * x_stride + col, mask, other=0.0, eviction_policy=ev).to(
        tl.float32
    )
    r = tl.load(
        Residual + row * residual_stride + col, mask, other=0.0, eviction_policy=ev
    ).to(tl.float32)
    post = tl.load(Post + col, mask, other=0.0).to(tl.float32) + 1.0
    pre = tl.load(Pre + col, mask, other=0.0).to(tl.float32) + 1.0
    scale = tl.rsqrt(tl.sum(x * x, 0) / WIDTH + POST_EPS)
    # Keep the sum in FP32 for the next norm. Stores round to BF16.
    value = x * scale * post + r
    tl.store(ResidualOut + idx, value, mask, eviction_policy=ev)
    scale = tl.rsqrt(tl.sum(value * value, 0) / WIDTH + PRE_EPS)
    pre_norm = value * scale * pre
    if QUANT_OUT:
        # Match the BF16 rounding the unfused norm would hand the quantizer.
        pre_norm = pre_norm.to(tl.bfloat16).to(tl.float32)
        amax = tl.max(tl.abs(pre_norm), axis=0)
        q_scale = amax * (1.0 / FP8_MAX)
        if MIN_SCALE > 0.0:
            q_scale = tl.maximum(q_scale, MIN_SCALE)
        # Match AITER dynamic_per_token_scaled_quant; guard 0 * inf on zero rows.
        inv_scale = tl.where(q_scale == 0.0, 0.0, _rocm_rcp_f32(q_scale))
        q = tl.minimum(tl.maximum(pre_norm * inv_scale, -FP8_MAX), FP8_MAX)
        tl.store(QOut + idx, q.to(QOut.dtype.element_ty), mask=mask, eviction_policy=ev)
        tl.store(ScaleOut + row, q_scale)
    else:
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        tl.store(Y + idx, pre_norm, mask)


def _sandwich_norm_validate(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
) -> tuple[int, int]:
    if x.ndim != 2 or residual.shape != x.shape:
        raise ValueError(
            "fused_sandwich_norm expects matching 2D x and residual tensors, "
            f"got {tuple(x.shape)} and {tuple(residual.shape)}"
        )
    rows, width = x.shape
    assert 0 < width <= 8192
    assert x.stride(-1) == residual.stride(-1) == 1
    assert post_weight.shape == pre_weight.shape == (width,)
    assert post_weight.stride(0) == pre_weight.stride(0) == 1
    assert x.device == residual.device == post_weight.device == pre_weight.device
    return rows, width


def _launch_sandwich_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    *,
    rows: int,
    width: int,
    out: torch.Tensor,
    residual_out: torch.Tensor,
    q_out: torch.Tensor | None = None,
    scale_out: torch.Tensor | None = None,
    fp8_max: float = 0.0,
    min_scale: float = 0.0,
) -> None:
    if rows == 0:
        return
    quant_out = q_out is not None
    # On ROCm FP8, 8 warps and streaming eviction above decode shapes match
    # our measured MI325X sweep; BF16 retains the existing 4-warp PDL config.
    _sandwich_norm_kernel[(rows,)](
        x,
        residual,
        post_weight,
        pre_weight,
        out,
        residual_out,
        q_out if q_out is not None else out,
        scale_out if scale_out is not None else out,
        x.stride(0),
        residual.stride(0),
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
        POST_EPS=post_eps,
        PRE_EPS=pre_eps,
        QUANT_OUT=quant_out,
        FP8_MAX=fp8_max,
        MIN_SCALE=min_scale,
        EVICT_FIRST=quant_out and rows > 128,
        launch_pdl=not quant_out and current_platform.is_arch_support_pdl(),
        num_warps=8 if quant_out else 4,
    )


def fused_sandwich_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, width = _sandwich_norm_validate(x, residual, post_weight, pre_weight)
    y = x.new_empty((rows, width))
    out = torch.empty_like(y)
    _launch_sandwich_norm(
        x,
        residual,
        post_weight,
        pre_weight,
        post_eps,
        pre_eps,
        rows=rows,
        width=width,
        out=y,
        residual_out=out,
    )
    return y, out


@triton.jit
def _rocm_rcp_f32(x):
    return tl.inline_asm_elementwise(
        "v_rcp_f32 $0, $1",
        "=v,v",
        [x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


def _fp8_quant_params_for_consumer(
    consumer: torch.nn.Module,
) -> tuple[float, float] | None:
    """Return `(fp8_max, min_scale)` matching the consumer's quant path, or
    `None` when the effective quant policy cannot be matched safely.

    AITER's `dynamic_per_token_scaled_quant` (used by `QuantFP8.forward_hip`
    when `quant_fp8` dispatches to HIP, AITER linear FP8 is enabled, and
    there is no `scale_ub`) uses `finfo(fp8_dtype).max` (240.0 on gfx942
    FNUZ, 448.0 on OCP FP8) with no minimum scale floor. vLLM's native/CUDA
    kernel uses `get_fp8_min_max()` (224.0 on FNUZ, 448.0 on OCP FP8) with
    `min_scale = 1 / (fp8_max * 512)`.
    """
    from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8

    if getattr(consumer, "input_scale_ub", None) is not None:
        return None
    quant_method = getattr(consumer, "quant_method", None)
    fp8_linear = getattr(quant_method, "fp8_linear", None)
    quant_fp8 = getattr(fp8_linear, "quant_fp8", None)
    if not isinstance(quant_fp8, QuantFP8):
        return None

    # Honor CustomOp dispatch (`-quant_fp8` binds forward_native instead of
    # forward_hip even when `quant_fp8.use_aiter` is True).
    if (
        quant_fp8._forward_method == quant_fp8.forward_hip
        and current_platform.is_rocm()
        and quant_fp8.use_aiter
    ):
        fp8_dtype = current_platform.fp8_dtype()
        return float(torch.finfo(fp8_dtype).max), 0.0

    _, fp8_max = get_fp8_min_max()
    return float(fp8_max), 1.0 / (float(fp8_max) * 512.0)


def _shared_fp8_token_params(
    consumers: tuple[torch.nn.Module | None, ...],
) -> tuple[float, float] | None:
    """Return `(fp8_max, min_scale)` if all live consumers accept
    `kFp8DynamicTokenSym` with default (`None`) scale layout and matching
    quant scale policy; otherwise return `None`.
    """
    live = [c for c in consumers if c is not None]
    if not live:
        return None
    if any(get_input_quant_key(c, None) != kFp8DynamicTokenSym for c in live):
        return None
    first = _fp8_quant_params_for_consumer(live[0])
    if first is None:
        return None
    if any(_fp8_quant_params_for_consumer(c) != first for c in live[1:]):
        return None
    return first


def fused_sandwich_norm_fp8_eager(
    x: torch.Tensor,
    residual: torch.Tensor,
    post_weight: torch.Tensor,
    pre_weight: torch.Tensor,
    post_eps: float,
    pre_eps: float,
    consumers: tuple[torch.nn.Module | None, ...],
) -> tuple[torch.Tensor | QuantizedActivation, torch.Tensor]:
    """Fuse sandwich RMSNorm with dynamic per-token FP8 quant when every live
    consumer accepts `kFp8DynamicTokenSym` on the normalized output.

    Falls back to BF16 `fused_sandwich_norm` when any consumer does not
    accept that key/layout, on non-ROCm/unsupported dtypes, or when scale
    policies disagree.
    """
    rows, width = _sandwich_norm_validate(x, residual, post_weight, pre_weight)
    params = (
        _shared_fp8_token_params(consumers)
        if HAS_TRITON
        and current_platform.is_rocm()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and residual.dtype == torch.bfloat16
        else None
    )
    if params is None:
        y = x.new_empty((rows, width))
        ro = torch.empty_like(y)
        _launch_sandwich_norm(
            x,
            residual,
            post_weight,
            pre_weight,
            post_eps,
            pre_eps,
            rows=rows,
            width=width,
            out=y,
            residual_out=ro,
        )
        return y, ro

    fp8_max, min_scale = params
    ro = torch.empty((rows, width), dtype=x.dtype, device=x.device)
    q = torch.empty((rows, width), dtype=current_platform.fp8_dtype(), device=x.device)
    s = torch.empty((rows, 1), dtype=torch.float32, device=x.device)
    _launch_sandwich_norm(
        x,
        residual,
        post_weight,
        pre_weight,
        post_eps,
        pre_eps,
        rows=rows,
        width=width,
        out=ro,
        residual_out=ro,
        q_out=q,
        scale_out=s,
        fp8_max=fp8_max,
        min_scale=min_scale,
    )
    return (
        QuantizedActivation(
            data=q,
            scale=s,
            orig_dtype=x.dtype,
            orig_shape=x.shape,
            quant_key=kFp8DynamicTokenSym,
            scale_layout=None,
        ),
        ro,
    )
