# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm

from .common import (
    GROUP,
    _at,
    _base,
    _f32,
    _gep,
    _lds_barrier,
    _load,
    _raw,
    _run,
    _stream,
    _ty,
    _vec,
)


@flyc.kernel
def _act_quant(
    x,
    qx,
    xs,
    sx,
    gate,
    sigmoid,
    peaks,
    shared: fx.Constexpr,
    k: fx.Constexpr,
    gate_stride: fx.Constexpr,
):
    """One 256-lane workgroup per row: absmax, INT8 codes, group sums."""
    groups = k // GROUP
    rounds = fx.ceildiv(groups, 8).value
    row = fx.Uint32(fx.block_idx.x)
    thread = fx.Uint32(fx.thread_idx.x)
    lane = thread % 32
    wave = thread // 32
    x_row = _gep(_base(x), row * (2 * k) + lane * 16 + wave * (2 * GROUP))
    q_row = _gep(_base(qx), row * k + lane * 8 + wave * GROUP)
    s_row = _gep(_base(sx), (row * groups + wave) * 4)

    peak = fx.make_rmem_tensor(1, fx.Float32)
    peak[0] = fx.Float32(0)

    def values(step):
        chunk = _load(_gep(x_row, step * 2048 * 2), _vec(8, "bf16"), 2)
        if fx.const_expr(gate_stride != 0):
            offset = row * gate_stride + lane * 8 + wave * GROUP + step * 2048
            gates = _load(_gep(_base(gate), offset * 2), _vec(8, "bf16"), 2)

            def gated(i):
                bits = llvm.bitcast(ir.IntegerType.get_signless(16), _at(gates, i))
                index = fx.Uint32(llvm.zext(_ty("i32"), bits))
                weight = _f32(_load(_gep(_base(sigmoid), index * 2), _ty("bf16"), 2))
                product = _f32(_at(chunk, i)) * weight
                # Triton's unfused BF16 multiply on gfx1100 truncates the product.
                bits = fx.Uint32(llvm.bitcast(_ty("i32"), _raw(product)))
                rounded = _raw(bits & fx.Uint32(0xFFFF0000))
                return fx.Float32(llvm.bitcast(_ty("f32"), rounded))

            return [gated(i) for i in range(8)]
        else:
            return [_f32(_at(chunk, i)) for i in range(8)]

    def absmax(step):
        top = peak[0]
        for value in values(step):
            top = fx.Float32(llvm.intr_maxnum(_raw(top), llvm.intr_fabs(_raw(value))))
        peak[0] = top

    if fx.const_expr(shared):
        top = fx.Float32(_load(_gep(_base(peaks), row * 4), _ty("f32"), 4))
    else:
        for step in fx.range_constexpr(rounds):
            if fx.const_expr(step * 8 + 8 <= groups):
                absmax(step)
            else:
                if step * 8 + wave < groups:
                    absmax(step)

        top = peak[0]
        for shift in fx.range_constexpr(5):
            other = fx.gpu.shuffle_xor(top, 1 << shift, 32)
            top = fx.Float32(llvm.intr_maxnum(_raw(top), _raw(other)))
        shared = fx.SharedAllocator()
        slots = (
            shared.allocate(fx.Array[fx.Float32, 8, 16])
            .peek()
            .view(fx.make_layout(8, 1))
        )
        if lane == 0:
            slots[fx.Int32(wave)] = top
        _lds_barrier()
        top = slots[0]
        for i in fx.range_constexpr(1, 8):
            top = fx.Float32(llvm.intr_maxnum(_raw(top), _raw(slots[i])))
    scale = fx.Float32(
        llvm.intr_maxnum(_raw(top / fx.Float32(127.0)), _raw(fx.Float32(2.0**-24)))
    )
    scale = _f32(llvm.fptrunc(_ty("f16"), _raw(scale)))
    if thread == 0:
        llvm.store(_raw(scale), _gep(_base(xs), row * 4), alignment=4)

    def quantize(step):
        words = []
        total = fx.Int32(0)
        for i, value in enumerate(values(step)):
            code = llvm.intr_rint(_raw(value / scale))
            code = llvm.intr_minnum(code, _raw(fx.Float32(127.0)))
            code = llvm.intr_maxnum(code, _raw(fx.Float32(-127.0)))
            code = fx.Int32(llvm.fptosi(_ty("i32"), code))
            total = total + code
            byte = (fx.Uint32(_raw(code)) & 255) << (8 * (i % 4))
            if i % 4:
                words[-1] = words[-1] | byte
            else:
                words.append(byte)
        pair = llvm.mlir_undef(_vec(2, "i32"))
        for i, word in enumerate(words):
            pair = llvm.insertelement(pair, _raw(word), _raw(fx.Int32(i)))
        llvm.store(pair, _gep(q_row, step * 2048), alignment=4)
        for shift in range(5):
            total = total + fx.gpu.shuffle_xor(total, 1 << shift, 32)
        return total

    for step in fx.range_constexpr(rounds):
        if step * 8 + wave < groups:
            total = quantize(step)
            if lane == 0:
                llvm.store(_raw(total), _gep(s_row, step * 32), alignment=4)


@flyc.kernel
def _group_sums(x, sx, k: fx.Constexpr):
    """FP32 sums of BF16 activations over each 256-column group."""
    groups = k // GROUP
    row = fx.Uint32(fx.block_idx.x)
    thread = fx.Uint32(fx.thread_idx.x)
    lane = thread % 32
    wave = thread // 32
    x_row = _gep(_base(x), row * (2 * k) + thread * 16)
    s_row = _gep(_base(sx), (row * groups + wave) * 4)
    for step in fx.range_constexpr(fx.ceildiv(groups, 8).value):
        if step * 8 + wave < groups:
            chunk = _load(_gep(x_row, step * 4096), _vec(8, "bf16"), 2)
            total = fx.Float32(0)
            for i in fx.range_constexpr(8):
                total = total + _f32(_at(chunk, i))
            for shift in fx.range_constexpr(5):
                total = total + fx.gpu.shuffle_xor(total, 1 << shift, 32)
            if lane == 0:
                llvm.store(_raw(total), _gep(s_row, step * 32), alignment=4)


@flyc.jit
def _launch_group_sums(x, sx, m: fx.Int32, k: fx.Constexpr, stream: fx.Stream):
    _group_sums(x, sx, k).launch(grid=(m, 1, 1), block=(256, 1, 1), stream=stream)


@flyc.jit
def _launch_act_quant(
    x,
    qx,
    xs,
    sx,
    gate,
    sigmoid,
    peaks,
    m: fx.Int32,
    k: fx.Constexpr,
    gate_stride: fx.Constexpr,
    shared: fx.Constexpr,
    stream: fx.Stream,
):
    _act_quant(x, qx, xs, sx, gate, sigmoid, peaks, shared, k, gate_stride).launch(
        grid=(m, 1, 1), block=(256, 1, 1), stream=stream
    )


def act_quant(x, gate=None, sigmoid=None, *, peak=None):
    m, k = x.shape
    qx = torch.empty((m, k), dtype=torch.int8, device=x.device)
    xs = torch.empty(m, dtype=torch.float32, device=x.device)
    sx = torch.empty((m, k // GROUP), dtype=torch.int32, device=x.device)
    args = (m, k, 0 if gate is None else gate.stride(0), peak is not None, _stream(x))
    # K is the row stride: PyTorch leaves it arbitrary for a single row.
    x = x.as_strided((m, k), (k, 1))
    tensors = (
        x,
        qx,
        xs,
        sx,
        x if gate is None else gate,
        x if sigmoid is None else sigmoid,
        xs if peak is None else peak.view(-1),
    )
    _run("act_quant", _launch_act_quant, tensors, range(7), args, {})
    return qx, xs, sx


def group_sums(x):
    m, k = x.shape
    sx = torch.empty((m, k // GROUP), dtype=torch.float32, device=x.device)
    args = (m, k, _stream(x))
    _run("group_sums", _launch_group_sums, (x, sx), range(2), args, {})
    return sx
