# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl._mlir.dialects import math as fmath
from flydsl.expr import range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from ..common import (
    _barrier,
    _bits_f32,
    _buffers,
    _fma,
    _lds,
    _load,
    _store4,
)
from ..types import GROUP


@functools.cache
def _build_act_quant(_device, K: int):
    UNITS, G, THREADS = K // 16, K // GROUP, 256
    PASSES = -(-UNITS // THREADS)

    @flyc.kernel
    def glimmer_int4_act_quant(
        x: fx.Tensor, qx: fx.Tensor, xs: fx.Tensor, sx: fx.Tensor
    ):
        xp, qp = _buffers(x, qx)
        shared = fx.SharedAllocator()
        _, peaks = _lds(shared, THREADS // 32, fx.Int32)
        tid = fx.thread_idx.x
        row = fx.block_idx.x
        words = fx.make_rmem_tensor(PASSES * 8, fx.Int32)
        peak = fx.Int32(0)

        def top(a, b):
            return (a > b).select(a, b)

        # Sixteen inputs per lane and pass. Sixteen lanes cover one group.
        for p in range_constexpr(PASSES):
            unit = tid + p * THREADS
            valid = unit < UNITS
            offset = (row * K + valid.select(unit, fx.Int32(0)) * 16) * 2
            for i in range_constexpr(2):
                vec = _load(xp, offset + 16 * i)
                for j in range_constexpr(4):
                    word = valid.select(fx.Int32(vec[j]), fx.Int32(0))
                    words[p * 8 + i * 4 + j] = word
                    peak = top(peak, word & 0x7FFF)
                    peak = top(peak, (word >> 16) & 0x7FFF)
        for step in (16, 8, 4, 2, 1):
            peak = top(peak, fx.Int32(peak.shuffle_xor(step, 32)))
        if tid % 32 == 0:
            peaks[tid // 32] = peak
        _barrier()
        peak = fx.Int32(0)
        for i in range_constexpr(THREADS // 32):
            peak = top(peak, fx.Int32(peaks[i]))

        # One residual step makes both quotients correctly rounded.
        amax = _bits_f32(peak << 16)
        rcp127 = fx.Float32(1.0 / 127.0)
        quot = amax * rcp127
        quot = _fma(_fma(-quot, 127.0, amax), rcp127, quot)
        floor = fx.Float32(2.0**-24)
        quot = (quot > floor).select(quot, floor)
        f16 = llvm.fptrunc(ir.F16Type.get(), quot.ir_value())
        scale = fx.Float32(llvm.fpext(fx.Float32.ir_type, f16))
        inv = fx.Float32(
            llvm.call_intrinsic(
                fx.Float32.ir_type, "llvm.amdgcn.rcp.f32", [scale.ir_value()], [], []
            )
        )

        def quantize(value):
            q = value * inv
            q = _fma(_fma(-q, scale, value), inv, q)
            q = fx.Float32(fmath.roundeven(q.ir_value()))
            code = fx.Int32(llvm.fptosi(ir.IntegerType.get_signless(32), q.ir_value()))
            code = (code > 127).select(fx.Int32(127), code)
            return (code < -127).select(fx.Int32(-127), code)

        for p in range_constexpr(PASSES):
            unit = tid + p * THREADS
            total = fx.Int32(0)
            packed = []
            for i in range_constexpr(4):
                a, b = (
                    fx.Int32(words[p * 8 + 2 * i]),
                    fx.Int32(words[p * 8 + 2 * i + 1]),
                )
                codes = [
                    quantize(_bits_f32(v))
                    for v in (a << 16, a & -65536, b << 16, b & -65536)
                ]
                word = fx.Int32(0)
                for j in range_constexpr(4):
                    total = total + codes[j]
                    word = word | ((codes[j] & 255) << (8 * j))
                packed.append(word)
            for step in (8, 4, 2, 1):
                total = total + fx.Int32(total.shuffle_xor(step, 32))
            if unit < UNITS:
                _store4(qp, row * K + unit * 16, packed)
                if tid % 16 == 0:
                    sx[row * G + unit // 16] = total
        if tid == 0:
            xs[row] = scale

    @flyc.jit
    def launch(
        x: fx.Tensor,
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_int4_act_quant(x, qx, xs, sx).launch(
            grid=(rows,), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def act_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.shape
    qx = x.new_empty((m, k), dtype=torch.int8)
    xs = x.new_empty((m,), dtype=torch.float32)
    sx = x.new_empty((m, k // GROUP), dtype=torch.int32)
    if m == 0:
        return qx, xs, sx
    _build_act_quant(x.device, k)(
        # The row stride of a one-row tensor is arbitrary.
        x.as_strided((m * k,), (1,)),
        qx.view(-1).view(torch.int32),
        xs,
        sx.view(-1),
        m,
        torch.cuda.current_stream(),
    )
    return qx, xs, sx
