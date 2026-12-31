# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from ..common import (
    _CODE_BYTES,
    _FACTOR_BYTES,
    _buffers,
    _code_offset,
    _factor_offset,
    _load,
    _load_f16,
)
from ..types import GROUP


def _bf16_operand(word, scale, offset):
    """Eight codes in the K order of the checkpoint, rounded after dequantizing."""
    i16 = ir.IntegerType.get_signless(16)
    vec16 = ir.VectorType.get([8], i16)
    values = []
    for j in range_constexpr(8):
        shift = (j % 4 * 2 + j // 4) * 4
        code = (word >> shift) & 15
        real = (code.to(fx.Float32) + offset) * scale
        values.append(real.to(fx.BFloat16))
    vector = fx.Vector.from_elements(values, fx.BFloat16).ir_value()
    return llvm.bitcast(vec16, vector)


@functools.cache
def _build_w4a16(_device, k: int, gfx12: bool):
    groups = k // GROUP
    operand_width = 8 if gfx12 else 16
    intrinsic = f"llvm.amdgcn.wmma.f32.16x16x16.bf16.v8f32.v{operand_width}i16"

    @flyc.kernel
    def glimmer_int4_w4a16(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        xp, wp, sp, zp = _buffers(x, qw, ws, off)
        op = fx.get_iter(out)
        tid = fx.thread_idx.x
        lane, wave = tid % 32, tid // 32
        half, pos = lane // 16, lane % 16
        tile = fx.block_idx.x * 2 + wave
        row0 = fx.block_idx.y * 16
        row = row0 + pos
        x_base = (row < m).select(row, fx.Int32(0)) * k * 2
        w_base = _code_offset(tile, k, fx.Int32(0), pos)
        factor = _factor_offset(tile, groups, pos)
        vec8i16 = ir.VectorType.get([8], ir.IntegerType.get_signless(16))
        vec8f32 = ir.VectorType.get([8], ir.F32Type.get())
        acc = fx.make_rmem_tensor(8, fx.Float32)
        acc.fill(0)

        def bits16(left, right):
            vec16 = ir.VectorType.get([16], ir.IntegerType.get_signless(16))
            mask = ir.DenseI32ArrayAttr.get(list(range(16)))
            return llvm.ShuffleVectorOp(vec16, left, right, mask).result

        for g in range(groups):
            scale = _load_f16(sp, factor + g * _FACTOR_BYTES)
            offset = _load_f16(zp, factor + g * _FACTOR_BYTES)
            for block in range(8):
                weights = _load(wp, w_base + g * _CODE_BYTES + block * 512)
                for step in range_constexpr(2):
                    x_at = x_base + (g * GROUP + block * 32 + step * 16) * 2
                    if const_expr(gfx12):
                        a = llvm.bitcast(
                            vec8i16, _load(xp, x_at + half * 16).ir_value()
                        )
                        word = fx.Int32(weights[step * 2 + half])
                        b = _bf16_operand(word, scale, offset)
                    else:
                        a_lo = llvm.bitcast(vec8i16, _load(xp, x_at).ir_value())
                        a_hi = llvm.bitcast(vec8i16, _load(xp, x_at + 16).ir_value())
                        a = bits16(a_lo, a_hi)
                        first = step * 2
                        b_lo = _bf16_operand(fx.Int32(weights[first]), scale, offset)
                        b_hi = _bf16_operand(
                            fx.Int32(weights[first + 1]), scale, offset
                        )
                        b = bits16(b_lo, b_hi)
                    old = fx.Vector.from_elements(
                        [fx.Float32(acc[e]) for e in range(8)], fx.Float32
                    )
                    value = llvm.call_intrinsic(
                        vec8f32,
                        intrinsic,
                        [a, b, old.ir_value()],
                        [],
                        [],
                    )
                    new = fx.Vector(value, shape=8, dtype=fx.Float32)
                    for e in range_constexpr(8):
                        acc[e] = new[e]

        col = tile * 16 + pos
        for e in range_constexpr(8):
            out_row = row0 + (half * 8 + e if const_expr(gfx12) else 2 * e + half)
            if out_row < m:
                value = fx.Float32(acc[e]).to(fx.BFloat16)
                fx.ptr_store(value, op + (out_row * n + col))

    @flyc.jit
    def launch(
        x: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
        grid_n: fx.Int32,
        grid_m: fx.Int32,
        stream: fx.Stream,
    ):
        glimmer_int4_w4a16(x, qw, ws, off, out, m, n).launch(
            grid=(grid_n, grid_m), block=(64,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def w4a16(
    x: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
    *,
    gfx12: bool = True,
) -> torch.Tensor:
    """Multiply BF16 activations by checkpoint weights dequantized to BF16."""
    m, k = x.shape
    n = ws.shape[0]
    out = x.new_empty((m, n))
    if m == 0:
        return out
    x = x.contiguous().view(-1)
    if x.storage_offset() % 8:
        x = x.clone()
    _build_w4a16(x.device, k, gfx12)(
        x,
        qw.view(-1).view(torch.int32),
        ws.view(-1),
        off.view(-1),
        out.view(-1),
        m,
        n,
        n // 32,
        (m + 15) // 16,
        torch.cuda.current_stream(),
    )
    return out
