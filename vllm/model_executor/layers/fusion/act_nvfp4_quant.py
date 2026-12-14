# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.linear import LinearBase


def _act_nvfp4_max_rows(k: int) -> int:
    # Keep groups and padded scale size <= 2^30 so every pid * 128 group and
    # pid * 512 padding offset stays within signed int32.
    groups_per_row = k // 16
    scale_cols = round_up(groups_per_row, 4)
    return min((1 << 30) // groups_per_row, (1 << 30) // scale_cols // 128 * 128)


@triton.jit
def _rcp_ftz(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _f32_binary(a, b, OP: tl.constexpr):
    # Pinned PTX: no contraction or constant folding of the CUDA arithmetic.
    return tl.inline_asm_elementwise(
        OP + " $0, $1, $2;",
        constraints="=f,f,f",
        args=[a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _ex2_approx(x):
    return tl.inline_asm_elementwise(
        "ex2.approx.f32 $0, $1;",
        constraints="=f,f",
        args=[x],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _silu_fast(g):
    # silu() in csrc/quantization/fp4/nvfp4_utils.cuh:
    # __fdividef(x, 1.f + __expf(-x)), as nvcc lowers it without -ftz.
    log2e = tl.full(g.shape, 1.4426950216293335, tl.float32)
    e = _ex2_approx(_f32_binary(-g, log2e, "mul.rn.f32"))
    return _f32_binary(
        g,
        _f32_binary(tl.full(g.shape, 1.0, tl.float32), e, "add.rn.f32"),
        "div.approx.f32",
    )


@triton.jit
def _silu_ieee(g):
    # silu_kernel() in csrc/activation_kernels.cu: x / (1.0f + expf(-x)).
    e = tldevice.exp(-g)
    return _f32_binary(
        g, _f32_binary(tl.full(g.shape, 1.0, tl.float32), e, "add.rn.f32"), "div.rn.f32"
    )


@triton.jit
def _max_ignore_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.NONE)


@triton.jit
def _e4m3_satfinite(x):
    packed = tl.inline_asm_elementwise(
        "{ .reg .b16 v; cvt.rn.satfinite.e4m3x2.f32 v, 0f00000000, $1; "
        "cvt.u32.u16 $0, v; }",
        constraints="=r,f",
        args=[x],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    )
    return packed.to(tl.uint8).to(tl.float8e4nv, bitcast=True)


@triton.jit(do_not_specialize=["M", "NUM_GROUPS", "PADDED_SCALE_SIZE"])
def _act_nvfp4_quant_kernel(
    x_ptr,
    global_scale_ptr,
    output_ptr,
    scale_ptr,
    y_ptr,
    y_rows_ptr,
    M,
    K: tl.constexpr,
    NUM_GROUPS,
    PADDED_SCALE_COLS: tl.constexpr,
    PADDED_SCALE_SIZE,
    GROUPS_PER_CTA: tl.constexpr,
    ACT: tl.constexpr,
    WRITE_Y: tl.constexpr,
    HAS_Y_ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    groups = pid * GROUPS_PER_CTA + tl.arange(0, GROUPS_PER_CTA)
    row = groups // (K // 16)
    col = groups % (K // 16)
    if pid * GROUPS_PER_CTA < NUM_GROUPS:
        pair = tl.arange(0, 8)
        index = row[:, None].to(tl.int64) * K + col[:, None] * 16 + pair[None, :] * 2
        valid = groups[:, None] < NUM_GROUPS
        # Gated activations read [gate | up] rows of width 2 * K.
        X_COLS: tl.constexpr = 2 * K if ACT == "silu_mul" else K
        x_offsets = (
            row[:, None].to(tl.int64) * X_COLS
            + col[:, None] * 16
            + tl.arange(0, 16)[None, :]
        )
        values = tl.load(x_ptr + x_offsets, valid, other=0).to(tl.float32)
        if ACT == "silu_mul":
            up = tl.load(x_ptr + x_offsets + K, valid, other=0).to(tl.float32)
            # Two roundings of silu(gate) * up, one per stock producer:
            # silu_and_mul_nvfp4_quant quantizes the fast-math product rounded
            # once; silu_and_mul (the 16-bit output) rounds silu, then the
            # product, and adds beta = 0 to up (so -0 becomes +0).
            act = _f32_binary(_silu_fast(values), up, "mul.rn.f32")
            if WRITE_Y:
                silu = _silu_ieee(values).to(x_ptr.dtype.element_ty).to(tl.float32)
                up = _f32_binary(up, tl.zeros(up.shape, tl.float32), "add.rn.f32")
                y = _f32_binary(silu, up, "mul.rn.f32").to(x_ptr.dtype.element_ty)
        elif ACT == "gelu":
            # Exact (erf) GELU, as F.gelu(approximate="none").
            act = 0.5 * values * (1.0 + tldevice.erf(values * 0.7071067811865476))
        elif ACT == "relu2_cuda":
            # _C.relu_squared: f > 0 ? f : 0, so NaN becomes 0.
            act = tl.where(values > 0.0, values, 0.0)
            act = act * act
        else:
            tl.static_assert(ACT == "relu2")
            # ReLU propagates NaN; tl.maximum otherwise defaults to maxnum semantics.
            act = tl.maximum(values, 0.0, propagate_nan=tl.PropagateNan.ALL)
            act = act * act
        # Preserve the materialized 16-bit activation boundary before computing amax.
        act = act.to(x_ptr.dtype.element_ty)
        if WRITE_Y:
            if ACT != "silu_mul":
                y = act
            y_valid = valid
            if HAS_Y_ROWS:
                y_valid = y_valid & (row[:, None] < tl.load(y_rows_ptr))
            tl.store(
                y_ptr
                + row[:, None].to(tl.int64) * K
                + col[:, None] * 16
                + tl.arange(0, 16)[None, :],
                y,
                y_valid,
            )
        lo, hi = tl.split(tl.reshape(act.to(tl.float32), (GROUPS_PER_CTA, 8, 2)))
        # Match __habs2 + __hmax2 / __hmax in the CUDA quantizer: GELU can be
        # negative, and individual NaNs are ignored.
        amax = tl.reduce(_max_ignore_nan(tl.abs(lo), tl.abs(hi)), 1, _max_ignore_nan)
        global_scale = tl.load(global_scale_ptr)
        scale = _e4m3_satfinite(global_scale * (amax * _rcp_ftz(6.0)))
        scale_f32 = scale.to(tl.float32)
        inverse = tl.where(
            scale_f32 != 0.0,
            _rcp_ftz(scale_f32 * _rcp_ftz(global_scale)),
            0.0,
        )
        lo = lo * inverse[:, None]
        hi = hi * inverse[:, None]
        packed = tl.inline_asm_elementwise(
            "{ .reg .b8 v; cvt.rn.satfinite.e2m1x2.f32 v, $2, $1; cvt.u32.u8 $0, v; }",
            constraints="=r,f,f",
            args=[lo, hi],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        ).to(tl.uint8)
        tl.store(output_ptr + index // 2, packed, valid)
        scale_index = (
            ((row.to(tl.int64) // 128) * (PADDED_SCALE_COLS // 4) + col // 4) * 512
            + (row % 32) * 16
            + ((row % 128) // 32) * 4
            + col % 4
        )
        tl.store(scale_ptr + scale_index, scale, groups < NUM_GROUPS)

    # Initialize only padding; these stores never overlap the live scale stores.
    if pid < PADDED_SCALE_SIZE // 512:
        offsets = pid * 512 + tl.arange(0, 512)
        padded_row = (
            (pid // (PADDED_SCALE_COLS // 4)) * 128
            + (offsets % 16 // 4) * 32
            + offsets % 512 // 16
        )
        padded_col = (pid % (PADDED_SCALE_COLS // 4)) * 4 + offsets % 4
        is_padding = (padded_row >= M) | (padded_col >= K // 16)
        tl.store(scale_ptr + offsets, 0.0, is_padding)


def _act_nvfp4_out_width(x: torch.Tensor, act: str) -> int:
    return x.shape[1] // 2 if act == "silu_mul" else x.shape[1]


def _act_nvfp4_quant_fake(
    x: torch.Tensor, global_scale: torch.Tensor, act: str
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape[0], _act_nvfp4_out_width(x, act)
    output = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    block_scale = torch.empty(
        (round_up(m, 128), round_up(k // 16, 4)),
        dtype=torch.float8_e4m3fn,
        device=x.device,
    )
    return output, block_scale


def _launch(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    act: str,
    output: torch.Tensor,
    block_scale: torch.Tensor,
    y: torch.Tensor | None,
    y_rows: torch.Tensor | None,
) -> None:
    m, k = output.shape[0], output.shape[1] * 2
    if m == 0:
        return
    scale_cols, scale_size = block_scale.shape[1], block_scale.numel()
    groups = m * (k // 16)
    # Each CTA zeroes at most one 128x4 scale tile, so no constexpr depends on M.
    grid = (max(triton.cdiv(groups, 128), scale_size // 512),)
    _act_nvfp4_quant_kernel[grid](
        x,
        global_scale,
        output,
        block_scale,
        x if y is None else y,
        global_scale if y_rows is None else y_rows,
        M=m,
        K=k,
        NUM_GROUPS=groups,
        PADDED_SCALE_COLS=scale_cols,
        PADDED_SCALE_SIZE=scale_size,
        GROUPS_PER_CTA=128,
        ACT=act,
        WRITE_Y=y is not None,
        HAS_Y_ROWS=y_rows is not None,
        num_warps=4,
        enable_fp_fusion=False,
    )


def _check_input(x: torch.Tensor, act: str, y_rows: torch.Tensor | None = None) -> None:
    # Metadata only (no device reads). vLLM can reuse compiled graphs without
    # checking Dynamo's shape guards, so check before allocating the outputs.
    assert x.ndim == 2 and x.is_contiguous(), "x must be contiguous 2-D"
    assert x.dtype in (torch.float16, torch.bfloat16), x.dtype
    assert act != "silu_mul" or x.shape[1] % 2 == 0, "odd gated width"
    k = _act_nvfp4_out_width(x, act)
    assert k > 0 and k % 16 == 0, f"width {k} is not a multiple of 16"
    assert x.shape[0] <= _act_nvfp4_max_rows(k), "NVFP4 row limit exceeded"
    assert y_rows is None or (
        y_rows.numel() == 1
        and y_rows.dtype == torch.int32
        and y_rows.device == x.device
    ), "y_rows must be one int32 element on x's device"


def _act_nvfp4_quant(
    x: torch.Tensor, global_scale: torch.Tensor, act: str
) -> tuple[torch.Tensor, torch.Tensor]:
    _check_input(x, act)
    output, block_scale = _act_nvfp4_quant_fake(x, global_scale, act)
    _launch(x, global_scale, act, output, block_scale, None, None)
    return output, block_scale


def _act_nvfp4_quant_dual_fake(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    act: str,
    y_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    output, block_scale = _act_nvfp4_quant_fake(x, global_scale, act)
    y = torch.empty(
        (x.shape[0], _act_nvfp4_out_width(x, act)), dtype=x.dtype, device=x.device
    )
    return output, block_scale, y


def _act_nvfp4_quant_dual(
    x: torch.Tensor,
    global_scale: torch.Tensor,
    act: str,
    y_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # The Triton exact GELU differs from F.gelu in the last bit for some
    # inputs, so there is no bitwise 16-bit output to offer for it.
    assert act in ("relu2", "relu2_cuda", "silu_mul"), f"no dual producer for {act}"
    _check_input(x, act, y_rows)
    output, block_scale, y = _act_nvfp4_quant_dual_fake(x, global_scale, act, y_rows)
    _launch(x, global_scale, act, output, block_scale, y, y_rows)
    return output, block_scale, y


# Keep the M-dependent launch geometry outside Dynamo: vLLM drops shape guards.
direct_register_custom_op(
    op_name="act_nvfp4_quant",
    op_func=_act_nvfp4_quant,
    fake_impl=_act_nvfp4_quant_fake,
)
direct_register_custom_op(
    op_name="act_nvfp4_quant_dual",
    op_func=_act_nvfp4_quant_dual,
    fake_impl=_act_nvfp4_quant_dual_fake,
)


def act_nvfp4_quant(
    x: torch.Tensor, linear: LinearBase, act: str
) -> QuantizedActivation:
    """Fuse ReLU2 or exact GELU, selected by act ("relu2" or "gelu"), and block16
    NVFP4 with 128x4 swizzled scales."""
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic

    output, block_scale = torch.ops.vllm.act_nvfp4_quant(
        x, linear.input_global_scale_inv, act
    )
    return QuantizedActivation(
        data=output,
        scale=block_scale,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kNvfp4Dynamic,
    )


def act_nvfp4_quant_dual(
    x: torch.Tensor,
    linear: LinearBase,
    act: str,
    y_rows: torch.Tensor | None = None,
) -> QuantizedActivation:
    """act_nvfp4_quant that also returns the 16-bit activation as `unquantized`.

    act is "relu2" (native ReLU2), "relu2_cuda" (the _C.relu_squared op,
    which maps NaN to 0) or "silu_mul" (x = [gate | up]). The NVFP4 output
    is bitwise that of the stock producer: act_nvfp4_quant for ReLU2,
    and the CUDA silu_and_mul_nvfp4_quant for SiLU-mul. `unquantized` is
    bitwise the stock activation output (for SiLU-mul, the CUDA silu_and_mul;
    the two round silu(gate) * up differently). y_rows, an int32 CUDA tensor
    of one element, limits the rows written to `unquantized` (rows >= y_rows
    are left unwritten); None writes all rows.
    """
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic

    output, block_scale, y = torch.ops.vllm.act_nvfp4_quant_dual(
        x, linear.input_global_scale_inv, act, y_rows
    )
    return QuantizedActivation(
        data=output,
        scale=block_scale,
        orig_dtype=x.dtype,
        orig_shape=y.shape,
        quant_key=kNvfp4Dynamic,
        unquantized=y,
    )
