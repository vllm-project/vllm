# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton expert GEMMs for Nemotron Shortcut's clamped ReLU² experts.

`routed_experts` reproduces the training numerics: the clamp, the ReLU², and
the routing weight are applied after the up projection and rounded to the
activation dtype before the down projection, and the top-k sum is kept in
FP32. Both projections optionally read MXFP8 weights and quantize their
activations in-kernel.
"""

import torch

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton


@triton.jit
def _activate(value, clamp: tl.constexpr, dtype: tl.constexpr):
    if clamp is not None:
        value = (clamp * tldevice.tanh(value / clamp)).to(dtype).to(tl.float32)
    value = tl.maximum(value, 0)
    return (value * value).to(dtype).to(tl.float32)


@triton.jit
def mxfp8_quantize_block(x):
    """Quantize rows of 32 values to E4M3 with E8M0 scales."""
    x = x.to(tl.float32)
    # The scale puts the block amax at the top of the E4M3 range rather than
    # at 1.0, or small elements of the block end up in the subnormals.
    amax = tl.maximum(tl.max(tl.abs(x), axis=1), 1.1754943508222875e-38)
    sb = tl.ceil(tl.log2(amax / 448.0)) + 127.0
    sb = tl.minimum(tl.maximum(sb, 0.0), 254.0)
    # Scale by the reciprocal rather than dividing by exp2(sb - 127): for an
    # all-zero block sb == 0 makes that divisor subnormal in FP32.
    rescale = tl.exp2(127.0 - sb)
    xq = (x * rescale[:, None]).to(tl.float8e4nv)
    return xq, sb.to(tl.uint8)


@triton.jit
def _clamped_relu2_kernel(
    x, weights, output, N: tl.constexpr, CLAMP: tl.constexpr, B: tl.constexpr
):
    # int64: rows * N can pass 2**31 for large batches.
    row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
    cols = tile * B + tl.arange(0, B)
    value = tl.load(x + row * N + cols, cols < N, other=0).to(tl.float32)
    value = _activate(value, CLAMP, x.dtype.element_ty)
    if weights is not None:
        value *= tl.load(weights + row)
    tl.store(output + row * N + cols, value, cols < N)


def clamped_relu2(
    x: torch.Tensor,
    clamp: float | None,
    output: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> None:
    """Apply clamped ReLU², optionally scaling each token-expert row."""
    rows, n = x.shape
    if rows == 0:
        return
    _clamped_relu2_kernel[(rows, triton.cdiv(n, 1024))](
        x, weights, output, n, clamp, 1024, enable_fp_fusion=False
    )


@triton.jit
def _expert_mm(
    x,
    weight,
    weight_scale,
    ids,
    routing,
    output,
    TOP: tl.constexpr,
    IN: tl.constexpr,
    OUT: tl.constexpr,
    FIRST: tl.constexpr,
    BEGIN: tl.constexpr,
    END: tl.constexpr,
    CLAMP: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    MX_BLOCK_SIZE: tl.constexpr,
    MXFP8: tl.constexpr,
    BROADCAST: tl.constexpr,
):
    # Smaller M tiles make Triton emulate dot_scaled with BF16 on SM100.
    BM: tl.constexpr = 128 if MXFP8 else 16
    # int64: with DP, every rank sees all ranks' tokens, so offsets such as
    # assignment * OUT can pass 2**31.
    assignment, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
    expert = tl.load(ids + assignment)
    if (expert < BEGIN) | (expert >= END):
        # Both projections skip this row, and _expert_sum masks it out.
        return

    # int64: the weight offset local * OUT * IN passes 2**31 when one GPU holds
    # many experts (few EP ranks).
    local = (expert - BEGIN).to(tl.int64)
    rows = tl.arange(0, BM)
    cols = tile * BN + tl.arange(0, BN)
    reduction = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    row = assignment // TOP if FIRST else assignment
    for block in range(tl.cdiv(IN, BK)):
        k = block * BK + reduction
        if BROADCAST:
            # One warp shares a single route's input across the MMA rows.
            v = tl.load(x + row * IN + k, k < IN, other=0)
            a = tl.broadcast_to(v[None, :], (BM, BK))
        else:
            a = tl.load(
                x + row * IN + k[None, :],
                (rows[:, None] == 0) & (k[None, :] < IN),
                other=0,
            )
        b = tl.load(
            weight + (local * OUT + cols[None, :]) * IN + k[:, None],
            (cols[None, :] < OUT) & (k[:, None] < IN),
            other=0.0,
        )
        if MXFP8:
            # Quantize each activation block at the input of its projection.
            aq, a_scale = mxfp8_quantize_block(
                a.reshape(BM * (BK // MX_BLOCK_SIZE), MX_BLOCK_SIZE)
            )
            ks = block * (BK // MX_BLOCK_SIZE) + tl.arange(0, BK // MX_BLOCK_SIZE)
            bs = tl.load(
                weight_scale
                + (local * OUT + cols[:, None]) * (IN // MX_BLOCK_SIZE)
                + ks[None, :],
                (cols[:, None] < OUT) & (ks[None, :] < IN // MX_BLOCK_SIZE),
                other=0,
            )
            acc = tl.dot_scaled(
                aq.reshape(BM, BK),
                a_scale.reshape(BM, BK // MX_BLOCK_SIZE),
                "e4m3",
                b,
                bs,
                "e4m3",
                acc,
            )
        else:
            acc = tl.dot(a, b, acc, input_precision="ieee")
    value = acc.to(x.dtype.element_ty).to(tl.float32)
    if FIRST:
        value = _activate(value, CLAMP, x.dtype.element_ty)
        value *= tl.load(routing + assignment)
    tl.store(
        output + assignment * OUT + cols[None, :] + tl.zeros((BM, 1), tl.int32),
        value,
        (rows[:, None] == 0) & (cols[None, :] < OUT),
    )


@triton.jit
def _grouped_expert_mm(
    x,
    weight,
    routing,
    assignments,
    experts,
    padded,
    output,
    count,
    TOP: tl.constexpr,
    IN: tl.constexpr,
    OUT: tl.constexpr,
    FIRST: tl.constexpr,
    CLAMP: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    group = tile // (OUT // BN)
    if group * BM >= tl.load(padded):
        return
    expert = tl.load(experts + group).to(tl.int64)
    rows = tl.load(assignments + group * BM + tl.arange(0, BM)).to(tl.int64)
    live = (rows >= 0) & (rows < count)
    src = rows // TOP if FIRST else rows
    cols = tile % (OUT // BN) * BN + tl.arange(0, BN)
    base = weight + expert * OUT * IN
    acc = tl.zeros((BM, BN), tl.float32)
    for block in range(IN // BK):
        k = block * BK + tl.arange(0, BK)
        a = tl.load(x + src[:, None] * IN + k[None, :], live[:, None], other=0)
        b = tl.load(base + k[:, None] + cols[None, :] * IN)
        acc = tl.dot(a, b, acc, input_precision="ieee")
    value = acc.to(tl.bfloat16).to(tl.float32)
    if FIRST:
        value = _activate(value, CLAMP, tl.bfloat16)
        value *= tl.load(routing + rows, live, other=0)[:, None]
    # Scatter to the original route slots so the FP32 sum stays in expert order.
    tl.store(output + rows[:, None] * OUT + cols[None, :], value, live[:, None])


@triton.jit
def _expert_sum(
    parts,
    ids,
    output,
    TOP: tl.constexpr,
    WIDTH: tl.constexpr,
    BEGIN: tl.constexpr,
    END: tl.constexpr,
    B: tl.constexpr,
):
    # int64: with DP, (token * TOP + route) * WIDTH can pass 2**31.
    token, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
    cols = tile * B + tl.arange(0, B)
    value = tl.full((B,), 0, tl.float32)
    # The caller sorts routes by expert id to keep a fixed accumulation order.
    for route in tl.static_range(TOP):
        expert = tl.load(ids + token * TOP + route)
        part = tl.load(
            parts + (token * TOP + route) * WIDTH + cols,
            (cols < WIDTH) & (expert >= BEGIN) & (expert < END),
            other=0,
        ).to(tl.float32)
        value += part
    tl.store(output + token * WIDTH + cols, value, cols < WIDTH)


def routed_experts(
    x: torch.Tensor,
    up: torch.Tensor,
    down: torch.Tensor,
    ids: torch.Tensor,
    weights: torch.Tensor,
    begin: int,
    clamp: float | None,
    up_scale: torch.Tensor | None = None,
    down_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run the local experts on every route and sum the top-k in FP32.

    `up` and `down` hold the experts `[begin, begin + len(up))`; routes to
    other experts contribute zero, so EP ranks return partial sums.
    """
    ids, order = ids.sort(dim=-1)
    weights = weights.gather(1, order)
    tokens, top = ids.shape
    intermediate, width = up.shape[1:]
    output = torch.empty_like(x, dtype=torch.float32)
    if tokens == 0:
        return output
    aligned_bf16 = (
        x.dtype == up.dtype == down.dtype == torch.bfloat16
        and up_scale is None
        and down_scale is None
        and width % 128 == intermediate % 128 == 0
        # The alignment kernel requires fewer than 1024 experts after padding.
        and 0 < up.shape[0] <= 992
        and current_platform.is_cuda()
    )
    hopper = aligned_bf16 and current_platform.is_device_capability(90)
    # On Hopper a single warp per route beats grouping for short decode passes.
    broadcast = hopper and tokens <= 4
    grouped = (
        not broadcast
        if hopper
        else aligned_bf16
        and tokens >= 8
        and current_platform.is_device_capability_family(100)
    )
    if grouped:
        bm = 16
        if hopper:
            bn, bk, warps = 64, 64, 4
        else:
            bn = 128
            # Smaller K tiles improve occupancy during large prefills.
            bk, warps = (64, 2) if tokens >= 1536 else (128, 4)
        # The alignment kernel drops IDs outside the local expert interval.
        assignments, experts, padded = moe_align_block_size(
            ids - begin if begin else ids, bm, up.shape[0], pad_sorted_ids=True
        )
    elif broadcast:
        bn, bk, warps = 16, 128, 1
    else:
        bn, bk, warps = 64, 32, 4
    stages = {"num_stages": 4} if hopper else {}
    hidden = x.new_empty((tokens * top, intermediate))
    parts = x.new_empty((tokens * top, width))
    for first, inp, matrix, out, scale in (
        (True, x, up, hidden, up_scale),
        (False, hidden, down, parts, down_scale),
    ):
        inner, outer = (width, intermediate) if first else (intermediate, width)
        if grouped:
            _grouped_expert_mm[(experts.numel() * (outer // bn),)](
                inp,
                matrix,
                weights,
                assignments,
                experts,
                padded,
                out,
                tokens * top,
                top,
                inner,
                outer,
                first,
                clamp,
                bm,
                bn,
                bk,
                num_warps=warps,
                enable_fp_fusion=False,
                **stages,
            )
            continue
        # Routed assignments can exceed CUDA's 65535-block grid Y limit, so
        # they go on the X axis.
        _expert_mm[(tokens * top, triton.cdiv(outer, bn))](
            inp,
            matrix,
            scale,
            ids,
            weights,
            out,
            top,
            inner,
            outer,
            first,
            begin,
            begin + up.shape[0],
            clamp,
            bn,
            128 if scale is not None else bk,
            MXFP8_BLOCK_SIZE,
            scale is not None,
            broadcast,
            num_warps=warps,
            enable_fp_fusion=False,
            **stages,
        )
    _expert_sum[(tokens, triton.cdiv(width, 256))](
        parts,
        ids,
        output,
        top,
        width,
        begin,
        begin + up.shape[0],
        256,
        enable_fp_fusion=False,
    )
    return output
