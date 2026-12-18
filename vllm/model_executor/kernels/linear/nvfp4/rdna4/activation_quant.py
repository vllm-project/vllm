# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Dynamic per-token BF16 to FP8 conversion on RDNA 4."""

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, gpu, llvm, math

from .config_selector import stream_activation


def _maximum(x, y):
    return fx.Float32(arith.maxnumf(x.ir_value(), y.ir_value()))


def _packed_max(x, width):
    # Positive BF16 bit patterns sort as unsigned integers. Reduce both
    # halves in parallel before expanding the largest value to FP32.
    words = x.load().bitcast(fx.Uint32)
    pair_type = ir.VectorType.get([2], ir.IntegerType.get_signless(16))

    def maximum(a, b):
        pair = arith.maxui(
            llvm.bitcast(pair_type, a.ir_value()), llvm.bitcast(pair_type, b.ir_value())
        )
        return fx.Uint32(llvm.bitcast(fx.Uint32.ir_type, pair))

    peaks = fx.make_rmem_tensor(4, fx.Uint32)
    peaks.fill(0)
    for i in fx.range_constexpr(width // 2):
        word = fx.Uint32(words[i]) & 0x7FFF7FFF
        peaks[i % 4] = maximum(fx.Uint32(peaks[i % 4]), word)
    result = fx.Uint32(peaks[0])
    for i in fx.range_constexpr(3):
        result = maximum(result, fx.Uint32(peaks[i + 1]))
    lo = fx.Uint32(result << 16)
    hi = fx.Uint32(result & 0xFFFF0000)
    bits = arith.maxui(lo.ir_value(), hi.ir_value())
    return fx.Float32(arith.bitcast(fx.Float32.ir_type, bits))


@flyc.jit
def _row_scale(
    x,
    waves: fx.Constexpr,
    scratch,
    lds_spaces,
    width: fx.Constexpr,
    rows: fx.Constexpr,
    parts: fx.Constexpr,
    packed_max: fx.Constexpr,
    spread: fx.Constexpr,
    compact: fx.Constexpr = False,
):
    if fx.const_expr(packed_max):
        mx = _packed_max(x, width)
    else:
        # Independent maxima shorten the dependency chain on narrow WMMA grids.
        maxima = fx.make_rmem_tensor(parts, fx.Float32)
        maxima.fill(0)
        for i in fx.range_constexpr(width):
            v = x[i].to(fx.Float32)
            maxima[i % parts] = _maximum(
                fx.Float32(maxima[i % parts]), fx.Float32(math.absf(v.ir_value()))
            )
        mx = fx.Float32(maxima[0])
        for i in fx.range_constexpr(parts - 1):
            mx = _maximum(mx, fx.Float32(maxima[i + 1]))
    lane = fx.thread_idx.x % 32
    if fx.const_expr(spread):
        mx = _maximum(mx, fx.Float32(fx.gpu.shuffle_xor(mx, 4, 32)))
        mx = _maximum(mx, fx.Float32(fx.gpu.shuffle_xor(mx, 16, 32)))
        row = lane % 4 + lane % 16 // 8 * 4
        leader = (lane < 16) & (lane % 8 < 4)
    else:
        for step in fx.range_constexpr((32 // rows).bit_length() - 1):
            mx = _maximum(mx, fx.Float32(fx.gpu.shuffle_xor(mx, rows << step, 32)))
        row = fx.thread_idx.x % rows
        leader = lane < rows
    if leader:
        wave = fx.thread_idx.x // 32
        if fx.const_expr(compact):
            # The largest magnitude is itself a BF16 input magnitude.
            scratch[row * waves + wave] = mx.to(fx.BFloat16)
        else:
            scratch[wave * rows + row] = mx
    fx.barrier(address_spaces=lds_spaces, scope=gpu.BarrierScope.Workgroup)
    # Match the E4M3 scaling floor in dynamic_per_token_scaled_fp8_quant.
    peak = fx.Float32(1.0 / 512.0)
    if fx.const_expr(compact):
        values = fx.make_view(
            fx.get_iter(scratch) + row * waves, fx.make_layout(waves, 1)
        )
        peak = _maximum(peak, _packed_max(values, waves))
    else:
        for i in fx.range_constexpr(waves):
            peak = _maximum(peak, fx.Float32(scratch[i * rows + row]))
    return peak / fx.Float32(448.0)


def _rescale(x, scale, inverse):
    # Correct the shared reciprocal's rounding error at FP8 midpoints.
    q = x * inverse
    error = fx.Float32(llvm.intr_fma(q.ir_value(), scale.ir_value(), (-x).ir_value()))
    return fx.Float32(
        llvm.intr_fma((-error).ir_value(), inverse.ir_value(), q.ir_value())
    )


def _pack(x, scale, width, split=False):
    if split:
        inverse = fx.Float32(
            llvm.call_intrinsic(
                fx.Float32.ir_type, "llvm.amdgcn.rcp.f32", [scale.ir_value()], [], []
            )
        )
        # Keep 16 significant bits so BF16 times hi is exact in FP32.
        # Round down strictly to keep both products the same sign at zero.
        bits = fx.Int32(arith.bitcast(fx.Int32.ir_type, inverse.ir_value()))
        hi = fx.Float32(
            arith.bitcast(fx.Float32.ir_type, ((bits - 1) & -256).ir_value())
        )
        error = fx.Float32(
            llvm.intr_fma(
                (-hi).ir_value(), scale.ir_value(), fx.Float32(1.0).ir_value()
            )
        )
        lo = error * inverse
    else:
        inverse = fx.Float32(1.0) / scale

    def convert(value):
        x32 = value.to(fx.Float32)
        if split:
            return fx.Float32(
                llvm.intr_fma(x32.ir_value(), lo.ir_value(), (x32 * hi).ir_value())
            )
        return _rescale(x32, scale, inverse)

    packed = fx.make_rmem_tensor(width // 4, fx.Uint32)
    for i in fx.range_constexpr(width // 4):
        bits = fx.Int32(0)
        for j in fx.range_constexpr(2):
            low = convert(x[i * 4 + j * 2])
            high = convert(x[i * 4 + j * 2 + 1])
            bits = fx.Int32(
                llvm.call_intrinsic(
                    fx.Int32.ir_type,
                    "llvm.amdgcn.cvt.pk.fp8.f32",
                    [
                        low.ir_value(),
                        high.ir_value(),
                        bits.ir_value(),
                        fx.Boolean(j == 1).ir_value(),
                    ],
                    [],
                    [],
                )
            )
        packed[i] = fx.Uint32(bits)
    return packed


@flyc.jit
def _load_row(a, k: fx.Constexpr, width: fx.Constexpr, stream_input: fx.Constexpr):
    t = fx.thread_idx.x
    row = fx.block_idx.x
    if fx.const_expr(stream_input):
        # Each buffer copy reads exactly eight BF16 values.
        buf = fx.rocdl.make_buffer_tensor(a, max_size=False)
        layout = fx.make_layout((8, k // 8, fx.get_scalar(a.shape[0])), (1, 8, k))
        view = fx.make_view(fx.get_iter(buf), layout)
        load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(6), fx.BFloat16)
        x = fx.make_rmem_tensor(width, fx.BFloat16)
        for part in fx.range_constexpr(width // 8):
            src = fx.slice(view, (None, t * (width // 8) + part, row))
            values = fx.make_fragment_like(src)
            fx.copy(load, src, values)
            for i in fx.range_constexpr(8):
                x[part * 8 + i] = values[i]
    else:
        vec = fx.make_view(
            fx.get_iter(a) + row * k + t * width, fx.make_layout(width, 1)
        )
        load = fx.make_copy_atom(fx.UniversalCopy(128), fx.BFloat16)
        x = fx.make_fragment_like(vec)
        if fx.const_expr(k % (width * 32)):
            # Keep a full wave for the shuffles without reading the next row.
            x.fill(0)
            if t < k // width:
                fx.copy(load, vec, x)
        else:
            fx.copy(load, vec, x)
    return x


@flyc.kernel
def _activation_quant(
    a: fx.Tensor,
    out: fx.Tensor,
    token_scales,
    counters,
    k: fx.Constexpr,
    width: fx.Constexpr,
    stream_input: fx.Constexpr,
    clear_counters: fx.Constexpr,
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
    x = _load_row(a, k, width, stream_input)
    if fx.const_expr(clear_counters):
        # Each output group has a whole number of waves, so no partial store.
        first = (row * (waves * 32) + t) * 4
        if first < fx.get_scalar(counters.shape):
            zeros = fx.make_rmem_tensor(4, fx.Int32)
            zeros.fill(0)
            dst = fx.make_view(fx.get_iter(counters) + first, fx.make_layout(4, 1))
            dst.store(zeros.load())
    scale = _row_scale(x, waves, scratch, lds, width, 1, 1, False, False)
    packed = _pack(x, scale, width)
    dst = fx.make_view(
        fx.get_iter(out) + (row * k + t * width) // 4, fx.make_layout(width // 4, 1)
    )
    dst.store(packed.load().bitcast(fx.Int32))
    if t == 0:
        token_scales[row] = scale


@flyc.jit
def _launch_activation_quant(
    a: fx.Tensor,
    out: fx.Tensor,
    token_scales,
    counters,
    k: fx.Constexpr,
    width: fx.Constexpr,
    stream_input: fx.Constexpr,
    clear_counters: fx.Constexpr,
    stream: fx.Stream,
):
    _activation_quant(
        a, out, token_scales, counters, k, width, stream_input, clear_counters
    ).launch(
        grid=(fx.get_scalar(a.shape[0]), 1, 1),
        block=((k // width + 31) // 32 * 32, 1, 1),
        stream=stream,
    )


_compiled_quant: dict[
    tuple[torch.device, int, int, bool, bool], Callable[..., None]
] = {}


def quantize_activation(
    x: torch.Tensor,
    n: int,
    width: int,
    counters: torch.Tensor | None = None,
    *,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    if workspace is None:
        a = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        tokens = torch.empty(m, device=x.device, dtype=torch.float32)
    else:
        a, tokens = workspace
    stream_input = stream_activation(m, n, k, chunk=workspace is not None)
    params = (k, width, stream_input, counters is not None)
    args = (x, a.view(torch.int32).flatten(), tokens, counters)
    stream = fx.Stream(torch.cuda.current_stream(x.device))
    key = (x.device, *params)
    compiled = _compiled_quant.get(key)
    if compiled is not None:
        compiled(*args, *params, stream)
    else:
        tensors = [
            fx.Empty()
            if v is None
            else flyc.from_torch_tensor(v, use_32bit_stride=True).mark_shape_dynamic(0)
            for v in args
        ]
        _compiled_quant[key] = flyc.compile(
            _launch_activation_quant, *tensors, *params, stream
        )
    return a, tokens
