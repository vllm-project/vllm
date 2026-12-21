# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""BF16 activation quantization fused with FP8 dot products."""

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

from .activation_quant import _load_row, _pack, _row_scale
from .types import NvFp4DotConfig
from .wmma import _load_multiplier, _lookup, _scale_value


def _dot4(left, right, acc):
    return fx.Float32(
        llvm.call_intrinsic(
            fx.Float32.ir_type,
            "llvm.amdgcn.dot4.f32.fp8.fp8",
            [fx.Uint32(left).ir_value(), right.ir_value(), acc.ir_value()],
            [],
            [],
        )
    )


@flyc.kernel
def _fused_dot(
    a: fx.Tensor,
    out: fx.Tensor,
    weights,
    scales,
    factor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    width: fx.Constexpr,
    columns: fx.Constexpr,
    prefetch: fx.Constexpr,
):
    t = fx.thread_idx.x
    row = fx.block_idx.x
    waves = (k // width + 31) // 32
    shared = fx.SharedAllocator()
    lds = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
    scratch = (
        shared.allocate(fx.Array[fx.Float32, waves, 16])
        .peek()
        .view(fx.make_layout(waves, 1))
    )
    x = _load_row(a, k, width, False)
    # Each lane of a one-column tile reads one complete K16 group.
    # Start that read before reducing the per-token maximum.
    single = prefetch and columns == 1
    consecutive = (
        columns == 16
        and n <= 1024
        and k % 512 == 0
        and k <= (6144 if n < 256 else 8192)
    )
    panel = prefetch and columns == 16
    if fx.const_expr(single):
        col = fx.block_idx.y
        ix = ((col // 64) * (k // 64) + t // 4) * 256 + (col % 64) * 4 + t % 4
        pair = fx.make_view(fx.get_iter(weights) + ix * 2, fx.make_layout(2, 1)).load()
        raw = scales[ix]
    scale = _row_scale(x, waves, scratch, lds, width, 1, 1, prefetch, False)
    packed = _pack(x, scale, width, prefetch)
    # Four adjacent K16 groups form a K64 panel. Read all four
    # assigned columns before starting the dot products.
    if fx.const_expr(panel):
        dot_col = fx.block_idx.y * columns
        all_words = fx.make_rmem_tensor(32, fx.Int32)
        all_scales = fx.make_rmem_tensor(16, fx.Uint8)
        for j in fx.range_constexpr(4):
            column = dot_col % 64 + t % 4 + 4 * j
            ix = ((dot_col // 64) * (k // 64) + t // 4) * 256 + column * 4
            words = fx.make_view(
                fx.get_iter(weights) + ix * 2, fx.make_layout(8, 1)
            ).load()
            scale_bytes = fx.make_view(
                fx.get_iter(scales) + ix, fx.make_layout(4, 1)
            ).load()
            for d in fx.range_constexpr(4):
                all_words[j * 8 + d * 2] = words[d * 2]
                all_words[j * 8 + d * 2 + 1] = words[d * 2 + 1]
                all_scales[j * 4 + d] = scale_bytes[d]
    # Adjacent lanes read adjacent columns of the same packed K16 group.
    # Each wave still covers all 32 groups by exchanging packed activations.
    lanes = 8 if columns == 8 else min(columns, 4)
    groups = 32 // lanes
    wave = t // 32
    lane = t % 32
    col = fx.block_idx.y * columns
    partials = (
        shared.allocate(fx.Array[fx.Float32, waves * columns, 16])
        .peek()
        .view(fx.make_layout((columns, waves), (waves, 1)))
    )
    # Stream the packed K16 groups on wide dot grids. Use separate hints
    # for the scale byte and the pair of weight words.
    size = n * k
    stream_dot = n >= 2048 and (
        columns == 4 or (columns == 8 and k <= 6144 and size <= 35 * 1024**2)
    )
    if fx.const_expr(stream_dot):
        wptr = fx.get_iter(fx.rocdl.make_buffer_tensor(weights, max_size=False))
        sptr = fx.get_iter(fx.rocdl.make_buffer_tensor(scales, max_size=False))
        middle = 23 * 1024**2 <= size <= 35 * 1024**2
        weight_hint = 6 if middle and columns == 8 else 1
        scale_hint = (5 if columns == 8 else 0) if middle else 1
        load_pair = fx.make_copy_atom(fx.rocdl.BufferCopy64b(weight_hint), fx.Int32)
        load_byte = fx.make_copy_atom(fx.rocdl.BufferCopy8b(scale_hint), fx.Uint8)
    multiplier = _load_multiplier(factor)
    for j in fx.range_constexpr(columns // lanes):
        offset = j * lanes + lane % lanes
        column = col % 64 + offset
        total = fx.Float32(0.0)
        for part in fx.range_constexpr(lanes):
            if fx.const_expr(consecutive):
                # Four consecutive K16 groups occupy one packed K64 panel.
                source = lane // lanes * lanes + part
            else:
                source = lane // lanes + part * groups
            if fx.const_expr(single):
                first, second, byte = pair[0], pair[1], raw
            elif fx.const_expr(panel):
                slot = j * 4 + part
                first, second = all_words[2 * slot], all_words[2 * slot + 1]
                byte = all_scales[slot]
            else:
                group = wave * 32 + source
                if fx.const_expr(k % (width * 32)):
                    # Padded activations are zero. Redirect their weight loads.
                    group = (group < k // width).select(group, fx.Int32(0))
                base = (
                    ((col // 64) * (k // 64) + group // 4) * 256
                    + column * 4
                    + group % 4
                )
                if fx.const_expr(stream_dot):
                    src = fx.make_view(wptr + base * 2, fx.make_layout(2, 1))
                    words = fx.make_fragment_like(src)
                    fx.copy(load_pair, src, words)
                    first, second = words[0], words[1]
                    src = fx.make_view(sptr + base, fx.make_layout(1, 1))
                    raw_scale = fx.make_fragment_like(src)
                    fx.copy(load_byte, src, raw_scale)
                    byte = raw_scale[0]
                else:
                    first, second = weights[base * 2], weights[base * 2 + 1]
                    byte = scales[base]
            lo, hi = _lookup(fx.Uint32(first))
            lo2, hi2 = _lookup(fx.Uint32(second))
            block_scale = _scale_value(fx.Int32(byte) & 255)
            p = fx.Float32(0.0)
            for i, word in enumerate((lo, hi, lo2, hi2)):
                value = packed[i]
                if fx.const_expr(lanes > 1):
                    value = fx.Uint32(fx.gpu.shuffle_idx(value, source, 32))
                p = _dot4(value, word, p)
            total = total + p * block_scale
        for step in fx.range_constexpr(groups.bit_length() - 1):
            total = total + fx.Float32(fx.gpu.shuffle_xor(total, lanes << step, 32))
        if lane < lanes:
            partials[offset, wave] = total
    fx.barrier(address_spaces=lds, scope=gpu.BarrierScope.Workgroup)
    if t < columns:
        result = fx.Float32(0.0)
        for i in fx.range_constexpr(waves):
            result += partials[t, i]
        out[row * n + col + t] = (result * multiplier * scale).to(fx.BFloat16)


@flyc.jit
def _launch_fused_dot(
    a: fx.Tensor,
    out: fx.Tensor,
    weights,
    scales,
    factor,
    n: fx.Constexpr,
    k: fx.Constexpr,
    width: fx.Constexpr,
    columns: fx.Constexpr,
    prefetch: fx.Constexpr,
    stream: fx.Stream,
):
    _fused_dot(a, out, weights, scales, factor, n, k, width, columns, prefetch).launch(
        grid=(fx.get_scalar(a.shape[0]), n // columns, 1),
        block=((k // width + 31) // 32 * 32, 1, 1),
        stream=stream,
    )


_compiled_dots: dict[
    tuple[torch.device, int, int, NvFp4DotConfig], Callable[..., None]
] = {}


def fused_dot(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    factor: torch.Tensor,
    out: torch.Tensor,
    config: NvFp4DotConfig,
) -> None:
    n, k = out.shape[1], x.shape[1]
    args = (
        x,
        out.flatten(),
        weight.view(torch.int32).flatten(),
        scales.view(torch.uint8).flatten(),
        factor,
    )
    stream = fx.Stream(torch.cuda.current_stream(x.device))
    key = (x.device, n, k, config)
    compiled = _compiled_dots.get(key)
    if compiled is not None:
        compiled(*args, n, k, *config, stream)
        return

    tensors = [
        flyc.from_torch_tensor(v, use_32bit_stride=True).mark_shape_dynamic(0)
        for v in args
    ]
    _compiled_dots[key] = flyc.compile(
        _launch_fused_dot, *tensors, n, k, *config, stream
    )
