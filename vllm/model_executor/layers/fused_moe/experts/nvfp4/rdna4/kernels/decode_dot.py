# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Direct dot4 projection with register quantization and in-wave reduction."""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import gpu, llvm

from ..common import (
    DOWN,
    WAVE,
    _fma,
    _output_pair,
    _pack_fp8,
    _peak_pair,
    _rescale,
    _restore_value,
    _scale_value,
    _weight_codes,
    _weighted,
)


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


def _dot_add(values, sub):
    for bit in fx.range_constexpr(sub.bit_length() - 1):
        values = values + fx.shuffle_xor(values, 1 << bit, WAVE)
    return values


@flyc.kernel
def _decode_dot_impl(
    a: fx.Tensor,
    w: fx.Tensor,
    scales: fx.Tensor,
    factors: fx.Tensor,
    ids: fx.Tensor,
    weights: fx.Tensor,
    out: fx.Tensor,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
):
    (
        VEC,
        SUB,
        STRIP,
        COMPACT,
        MULT,
        SHORT,
        INTERLEAVE,
        WPOL,
        GRID,
        BARRIER,
        CODE,
        TAIL,
    ) = LAYOUT
    PAIR = ACT != DOWN
    COLS = MULT * (2 if PAIR else 1)
    GROUP = WAVE // SUB
    SLOTS = (
        1
        if PAIR
        else (TOP + GROUP - 1) // GROUP * GROUP
        if COMPACT
        else 1 << (TOP - 1).bit_length()
    )
    WIDTH = SUB * SLOTS
    CHANNELS = max(1, WAVE // WIDTH)
    WAVES = max(1, WIDTH // WAVE)
    ACTIVE = min(GROUP, SLOTS)
    GROUPS = K // (16 * VEC)
    STEPS = (GROUPS + SUB - 1) // SUB
    ITEMS = STEPS * VEC
    tid = fx.thread_idx.x
    lane = tid % WAVE
    limb = tid % SUB
    slot = tid // SUB % SLOTS
    BASE = N // MULT
    work = fx.block_idx.x
    if fx.const_expr(GRID):
        row = fx.block_idx.y
        channel = work * CHANNELS + tid // WIDTH
    elif fx.const_expr(STRIP > 0):
        R = fx.get_scalar(out.shape[0])
        span = min(STRIP, BASE // CHANNELS & -(BASE // CHANNELS))
        part = work // span
        row = part % R
        channel = (part // R * span + work % span) * CHANNELS + tid // WIDTH
    else:
        row = work // (BASE // CHANNELS)
        channel = work % (BASE // CHANNELS) * CHANNELS + tid // WIDTH
    route = row if PAIR else row * TOP + fx.min(slot, fx.Int32(TOP - 1))
    token = row // TOP if PAIR else route
    index = ids[route]
    E = fx.get_scalar(factors.shape)
    valid = (index >= 0) & (index < E) & (slot < TOP)
    expert = valid.select(index, fx.Int32(0))
    factor = factors[expert]
    coeff = weights[route]
    av = fx.flat_divide(a, (1, 16))
    read_a = fx.make_copy_atom(fx.UniversalCopy128b(), fx.BFloat16)
    bv = fx.flat_divide(fx.rocdl.make_buffer_tensor(w, max_size=False), (1, 1, 8 * VEC))
    sv = fx.flat_divide(
        fx.rocdl.make_buffer_tensor(scales, max_size=False), (1, 1, VEC)
    )
    read_w = fx.make_copy_atom(
        fx.rocdl.BufferCopy128b(WPOL) if VEC > 1 else fx.rocdl.BufferCopy64b(WPOL),
        fx.Uint8,
    )
    read_s = fx.make_copy_atom(
        fx.rocdl.BufferCopy8b(0) if VEC == 1 else fx.rocdl.BufferCopy16b(0),
        fx.Uint8,
    )

    def output_col(num):
        return channel * MULT + num if INTERLEAVE else channel + BASE * num

    a_reg = fx.make_rmem_tensor(ITEMS * 16, fx.BFloat16)
    reg = fx.flat_divide(a_reg, (16,))
    top = fx.Float32(0)
    packed = fx.Uint32(0)
    for chunk in fx.range_constexpr(STEPS):
        loc = chunk * SUB + limb
        safe = fx.min(loc, fx.Int32(GROUPS - 1))
        for j in fx.range_constexpr(VEC):
            item = chunk * VEC + j
            fx.copy(
                read_a,
                fx.slice(av, (0, None, token, safe * VEC + j)),
                fx.slice(reg, (None, item)),
            )
            if fx.const_expr(SHORT):
                words = a_reg.load().bitcast(fx.Uint32)
                for q in fx.range_constexpr(8):
                    val = fx.Uint32(words[item * 8 + q]) & 2147450879
                    packed = _peak_pair(packed, val)
            else:
                for q in fx.range_constexpr(16):
                    value = fx.absf(a_reg[item * 16 + q].to(fx.Float32))
                    top = fx.maximumf(top, value)
    if fx.const_expr(SHORT):
        peak = fx.make_rmem_tensor(1, fx.Uint32)
        peak[0] = packed
        pair = fx.make_rmem_tensor(2, fx.BFloat16)
        pair.store(peak.load().bitcast(fx.BFloat16))
        top = fx.maximumf(pair[0].to(fx.Float32), pair[1].to(fx.Float32))
    for bit in fx.range_constexpr(SUB.bit_length() - 1):
        top = fx.maximumf(top, fx.shuffle_xor(top, 1 << bit, WAVE))
    scale = (top == 0.0).select(fx.Float32(1.0), top * 0.002232142857142857)
    inverse = 1.0 / scale
    acc = fx.make_rmem_tensor(COLS, fx.Float32)
    acc.fill(0)
    for chunk in fx.range_constexpr(STEPS):
        loc = chunk * SUB + limb
        safe = fx.min(loc, fx.Int32(GROUPS - 1))
        inputs = fx.make_rmem_tensor(4 * VEC, fx.Uint32)
        inv = (loc < GROUPS).select(inverse, fx.Float32(0))
        for j in fx.range_constexpr(VEC):
            item = chunk * VEC + j
            for q in fx.range_constexpr(4):
                first = item * 16 + q // 2 * 8 + q % 2
                inputs[4 * j + q] = _pack_fp8(
                    a_reg[first].to(fx.Float32) * inv,
                    a_reg[first + 2].to(fx.Float32) * inv,
                    a_reg[first + 4].to(fx.Float32) * inv,
                    a_reg[first + 6].to(fx.Float32) * inv,
                )
        for col in fx.range_constexpr(COLS):
            where = (
                0,
                0,
                None,
                expert,
                output_col(col % MULT) + N * (col // MULT),
                safe,
            )
            b = fx.make_rmem_tensor(8 * VEC, fx.Uint8)
            s = fx.make_rmem_tensor(VEC, fx.Uint8)
            fx.copy(read_w, fx.slice(bv, where), b)
            fx.copy(read_s, fx.slice(sv, where), s)
            words = b.load().bitcast(fx.Uint32)
            for j in fx.range_constexpr(VEC):
                w0, w1 = _weight_codes(fx.Uint32(words[2 * j]), CODE)
                w2, w3 = _weight_codes(fx.Uint32(words[2 * j + 1]), CODE)
                value = _dot4(inputs[4 * j], w0, fx.Float32(0))
                value = _dot4(inputs[4 * j + 1], w1, value)
                value = _dot4(inputs[4 * j + 2], w2, value)
                value = _dot4(inputs[4 * j + 3], w3, value)
                acc[col] = _fma(value, _scale_value(s[j].to(fx.Int32)), acc[col])
    totals = fx.make_rmem_tensor(MULT, fx.Float32)
    for c in fx.range_constexpr(MULT):
        dot = _dot_add(acc[c], SUB)
        if fx.const_expr(PAIR):
            up = _dot_add(acc[c + MULT], SUB)
            if limb == 0:
                out[route, output_col(c)] = _output_pair(
                    _rescale(_restore_value(dot, CODE), factor, scale, TAIL),
                    _rescale(_restore_value(up, CODE), factor, scale, TAIL),
                    ACT,
                    False,
                    False,
                    False,
                    TAIL,
                )
        else:
            answer = (
                _weighted(_restore_value(dot, CODE), factor, scale, coeff, TAIL)
                .to(fx.BFloat16)
                .to(fx.Float32)
            )
            total = valid.select(answer, fx.Float32(0))
            for bit in fx.range_constexpr(ACTIVE.bit_length() - 1):
                total = total + fx.shuffle_xor(total, SUB << bit, WAVE)
            totals[c] = total
    if fx.const_expr(not PAIR):
        if fx.const_expr(WAVES > 1):
            tmp = (
                fx.SharedAllocator()
                .allocate(fx.Array[fx.Float32, WAVES * MULT, 16])
                .peek()
                .view(fx.make_layout(WAVES * MULT, 1))
            )
            if lane == 0:
                for c in fx.range_constexpr(MULT):
                    tmp[tid // WAVE * MULT + c] = totals[c]
            if fx.const_expr(BARRIER):
                spaces = ir.ArrayAttr.get(
                    [ir.Attribute.parse("#gpu.address_space<workgroup>")]
                )
                fx.barrier(address_spaces=spaces, scope=gpu.BarrierScope.Workgroup)
            else:
                fx.barrier()
            if tid == 0:
                for wave in fx.range_constexpr(1, WAVES):
                    for c in fx.range_constexpr(MULT):
                        totals[c] = totals[c] + tmp[wave * MULT + c]
        if tid % WIDTH == 0:
            for c in fx.range_constexpr(MULT):
                out[row, output_col(c)] = totals[c].to(fx.BFloat16)


@flyc.jit
def launch_decode_dot(
    a,
    w,
    scales,
    factors,
    ids,
    weights,
    out,
    N: fx.Constexpr,
    K: fx.Constexpr,
    TOP: fx.Constexpr,
    ACT: fx.Constexpr,
    LAYOUT: fx.Constexpr,
    stream: fx.Stream,
):
    _, SUB, _, COMPACT, MULT, _, _, _, GRID, _, _, _ = LAYOUT
    PAIR = ACT != DOWN
    GROUP = WAVE // SUB
    SLOTS = (
        1
        if PAIR
        else (TOP + GROUP - 1) // GROUP * GROUP
        if COMPACT
        else 1 << (TOP - 1).bit_length()
    )
    WIDTH = SUB * SLOTS
    X = N // max(1, WAVE // WIDTH) // MULT
    R = fx.get_scalar(out.shape[0])
    _decode_dot_impl(
        a, w, scales, factors, ids, weights, out, N, K, TOP, ACT, LAYOUT
    ).launch(
        grid=(X, R, 1) if GRID else (R * X, 1, 1),
        block=(max(WAVE, WIDTH), 1, 1),
        stream=stream,
    )
