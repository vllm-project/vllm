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
    _constant_space,
    _f32,
    _fma,
    _gemm,
    _gep,
    _jit_per_device,
    _lds_barrier,
    _load,
    _min,
    _pin_lds,
    _raw,
    _share,
    _shared_parts,
    _strix_extra_smem,
    _ty,
    _uniform,
    _vec,
)


def _wmma(a, b, acc):
    """GFX11 iu8 WMMA, 16x16x16: signed A rows, unsigned B columns.

    Lanes 16-31 repeat the A and B values of lanes 0-15. Lane l keeps column
    l % 16 and, in slot v, row 2 * v + l // 16.
    """
    return fx.rocdl.wmma_i32_16x16x16_iu8_(
        _vec(8, "i32"), a, b, acc, sign_a=True, sign_b=False, clamp=False
    )


def _zeros(n, name):
    return llvm.bitcast(_vec(n, name), llvm.mlir_zero(_vec(n, name)))


def _unpack_codes(chunk, half):
    """16 uint4 codes in two words -> 16 bytes, K ascending."""
    mask = fx.Uint32(0x0F0F0F0F)
    out = llvm.mlir_undef(_vec(4, "i32"))
    for i in range(2):
        word = fx.Uint32(_at(chunk, 2 * half + i))
        out = llvm.insertelement(out, _raw(word & mask), _raw(fx.Int32(2 * i)))
        high = _raw((word >> 4) & mask)
        out = llvm.insertelement(out, high, _raw(fx.Int32(2 * i + 1)))
    return out


def _perm(high, low, select):
    return fx.Uint32(
        fx.rocdl.perm_b32(fx.Uint32(high), fx.Uint32(low), fx.Uint32(select))
    )


def _unpack_bf16(chunk, half):
    """16 centred codes in two words -> code - 7.5 in BF16, which is exact.

    Bit 3 of a stored nibble is the sign and bits 0-2 index 0.5, 1.5, ... 7.5.
    """
    out = llvm.mlir_undef(_vec(8, "i32"))
    for i in range(2):
        word = fx.Uint32(_at(chunk, 2 * half + i))
        for j, nibbles in enumerate((word, word >> 4)):
            index = nibbles & fx.Uint32(0x07070707)
            low = _perm(0xF0D0B090, 0x6020C000, index)
            high = _perm(0x40404040, 0x40403F3F, index)
            high = high ^ ((nibbles << 4) & fx.Uint32(0x80808080))
            for pair, select in enumerate((0x05010400, 0x07030602)):
                slot = _raw(fx.Int32(4 * i + 2 * j + pair))
                out = llvm.insertelement(out, _raw(_perm(high, low, select)), slot)
    return llvm.bitcast(ir.VectorType.get([16], _short()), out)


def _short():
    return ir.IntegerType.get_signless(16)


def _group_wmma(code_ptrs, act_ptrs, stage_k, a16):
    """Products of one group, one 16x16 tile per (row, column) pair.

    INT8 activations give exact INT32 sums. BF16 activations accumulate in FP32.
    """
    kind = "f32" if a16 else "i32"
    acc = [[_zeros(8, kind) for _ in code_ptrs] for _ in act_ptrs]
    steps = stage_k // 16

    def load_act(ptr, step):
        if not a16:
            return _load(_gep(ptr, step * 16), _vec(4, "i32"), 4)
        return _load(_gep(ptr, step * 32), ir.VectorType.get([16], _short()), 2)

    def load_stage(stage):
        first = stage * steps
        a = [[load_act(p, first + i) for i in range(steps)] for p in act_ptrs]
        b = [
            [
                _load(_gep(p, (first // 2 + i) * 512), _vec(4, "i32"), 16)
                for i in range(stage_k // 32)
            ]
            for p in code_ptrs
        ]
        return a, b

    ready = load_stage(0)
    for stage in range(GROUP // stage_k):
        a, b = ready
        if (stage + 1) * stage_k < GROUP:
            ready = load_stage(stage + 1)
        for step in range(steps):
            for col in range(len(code_ptrs)):
                unpack = _unpack_bf16 if a16 else _unpack_codes
                weight = unpack(b[col][step // 2], step % 2)
                for row in range(len(act_ptrs)):
                    old = acc[row][col]
                    if a16:
                        new = fx.rocdl.wmma_f32_16x16x16_bf16_(
                            _vec(8, "f32"), a[row][step], weight, old
                        )
                    else:
                        new = _wmma(a[row][step], weight, old)
                    acc[row][col] = new
    return acc


def _number(ptr, offset, is_float):
    """A group sum of the activations as FP32."""
    value = _load(_gep(ptr, offset), _ty("f32" if is_float else "i32"), 4)
    return value if is_float else llvm.sitofp(_ty("f32"), value)


@flyc.kernel
def _w4_wmma(
    qx,
    xs,
    sx,
    qw,
    ws,
    off,
    y,
    m,
    n: fx.Constexpr,
    k: fx.Constexpr,
    *,
    TILES_M: fx.Constexpr,
    SPLIT: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    A16: fx.Constexpr,
    LDS_CAP_KB: fx.Constexpr = 0,
):
    """Each wave computes 16 * TILES_M rows by 32 columns with INT8 WMMA.

    A workgroup covers WAVES_N column tiles that share the same activation
    rows, so those loads hit in the L0 cache. SPLIT waves share a tile and
    each takes a contiguous run of groups.
    """
    groups = k // GROUP
    m = fx.Uint32(_raw(m))
    blocks_m = (m + (16 * TILES_M - 1)) // (16 * TILES_M)
    block = fx.Uint32(fx.block_idx.x)
    lane = fx.Uint32(fx.thread_idx.x) % 32
    wave = _uniform(fx.Uint32(fx.thread_idx.x) // 32)
    split, wave_n = wave % SPLIT, wave // SPLIT
    tile = (block // blocks_m) * WAVES_N + wave_n
    tile_ok = tile < n // 32
    tile = _min(tile, fx.Uint32(n // 32 - 1))
    first_row = (block % blocks_m) * (16 * TILES_M)
    line, half = lane % 16, lane // 16
    WIDTH = 2 if A16 else 1
    codes, scales, shifts, acts, sums = [], [], [], [], []
    scale_first = tile * (groups * 64)
    for col in fx.range_constexpr(2):
        codes.append(
            _gep(
                _gep(_base(qw), tile * (16 * k)),
                line * 16 + col * 256,
            )
        )
        scales.append(_gep(_gep(_base(ws), scale_first), line * 2 + col * 32))
        shifts.append(_gep(_gep(_base(off), scale_first), line * 2 + col * 32))
    sums_base = _constant_space(_base(sx))
    last_row = m - 1
    for row in fx.range_constexpr(TILES_M):
        # Rows past M repeat the last row and are not stored.
        source = _min(first_row + row * 16 + line, last_row)
        acts.append(_gep(_base(qx), source * (k * WIDTH)))
    for row in fx.range_constexpr(TILES_M * 16):
        sums.append(_gep(sums_base, _min(first_row + row, last_row) * (groups * 4)))
    total = fx.make_rmem_tensor(TILES_M * 16, fx.Float32)
    total.fill(0)
    odd = _raw(half == 1)

    first, count = _share(groups, split, SPLIT)
    for step in range(fx.Int32(_raw(count))):
        group = fx.Uint32(_raw(step)) + first
        dots = _group_wmma(
            [_gep(p, group * 4096) for p in codes],
            [_gep(p, group * (GROUP * WIDTH)) for p in acts],
            STAGE_K,
            A16,
        )
        w = [_f32(_load(_gep(p, group * 64), _ty("f16"), 2)) for p in scales]
        z = [_f32(_load(_gep(p, group * 64), _ty("f16"), 2)) for p in shifts]
        if fx.const_expr(A16):
            z = [value + fx.Float32(7.5) for value in z]
        for row in fx.range_constexpr(TILES_M):
            for v in fx.range_constexpr(8):
                pair = [
                    _number(sums[row * 16 + 2 * v + i], group * 4, A16)
                    for i in range(2)
                ]
                sum_x = fx.Float32(llvm.select(odd, pair[1], pair[0]))
                for col in fx.range_constexpr(2):
                    dot = _at(dots[row][col], v)
                    if fx.const_expr(not A16):
                        dot = llvm.sitofp(_ty("f32"), dot)
                    value = _fma(z[col], sum_x, fx.Float32(dot))
                    slot = (row * 2 + col) * 8 + v
                    total[slot] = _fma(w[col], value, total[slot])

    xs_ptr = _constant_space(_base(xs))
    y_ptr = _gep(_base(y), (tile * 32 + line) * 2)

    def publish(slot, value):
        row = first_row + slot // 16 * 16 + slot % 8 * 2
        pair = [
            _load(_gep(xs_ptr, _min(row + i, last_row) * 4), _ty("f32"), 4)
            for i in range(2)
        ]
        if fx.const_expr(not A16):
            value = value * fx.Float32(llvm.select(odd, pair[1], pair[0]))
        row = row + half
        if (row < m) & tile_ok:
            llvm.store(
                llvm.fptrunc(_ty("bf16"), _raw(value)),
                _gep(_gep(y_ptr, slot % 16 // 8 * 32), row * (n * 2)),
                alignment=2,
            )

    if fx.const_expr(SPLIT == 1):
        if fx.const_expr(LDS_CAP_KB > 0):
            padding = _shared_parts(0, LDS_CAP_KB)
            if fx.thread_idx.x == 0:
                _pin_lds(padding, LDS_CAP_KB * 256)
        for slot in fx.range_constexpr(TILES_M * 16):
            publish(slot, total[slot])
    else:
        slots = TILES_M * 16
        shape = (WAVES_N, SPLIT, slots, 32)
        scratch_elements = WAVES_N * SPLIT * slots * 32
        parts = _shared_parts(scratch_elements, LDS_CAP_KB)
        if fx.const_expr(scratch_elements < LDS_CAP_KB * 256):  # noqa: SIM102
            if fx.thread_idx.x == 0:
                _pin_lds(parts, LDS_CAP_KB * 256)
        parts = parts.view(
            fx.make_layout(shape, (SPLIT * slots * 32, slots * 32, 32, 1))
        )
        wn, sp, ln = fx.Int32(_raw(wave_n)), fx.Int32(_raw(split)), fx.Int32(_raw(lane))
        for slot in fx.range_constexpr(slots):
            parts[wn, sp, slot, ln] = total[slot]
        _lds_barrier()
        if split == 0:
            for slot in fx.range_constexpr(slots):
                value = total[slot]
                for part in fx.range_constexpr(1, SPLIT):
                    value = value + parts[wn, part, slot, ln]
                publish(slot, value)


@_jit_per_device
def _launch_wmma(
    qx,
    xs,
    sx,
    qw,
    ws,
    off,
    y,
    m: fx.Int32,
    extra_smem: fx.Int32,
    n: fx.Constexpr,
    k: fx.Constexpr,
    stream: fx.Stream,
    *,
    TILES_M: fx.Constexpr,
    SPLIT: fx.Constexpr,
    WAVES_N: fx.Constexpr,
    STAGE_K: fx.Constexpr,
    A16: fx.Constexpr,
    LDS_CAP_KB: fx.Constexpr = 0,
):
    blocks = (m + (16 * TILES_M - 1)) // (16 * TILES_M)
    blocks = blocks * fx.ceildiv(n, 32 * WAVES_N).value
    _w4_wmma(
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        y,
        m,
        n,
        k,
        TILES_M=TILES_M,
        SPLIT=SPLIT,
        WAVES_N=WAVES_N,
        STAGE_K=STAGE_K,
        A16=A16,
        LDS_CAP_KB=LDS_CAP_KB,
    ).launch(
        grid=(blocks, 1, 1),
        block=(32 * SPLIT * WAVES_N, 1, 1),
        smem=extra_smem,
        stream=stream,
    )


def wmma(x, xs, sx, qw, ws, off, tiles_m, split, waves_n, stage_k=64, lds_cap_kb=None):
    options = {
        "TILES_M": tiles_m,
        "SPLIT": split,
        "WAVES_N": waves_n,
        "STAGE_K": stage_k,
        "A16": x.dtype == torch.bfloat16,
    }
    static_lds = 0 if split == 1 else waves_n * split * (tiles_m * 16) * 32 * 4
    extra = _strix_extra_smem(static_lds, lds_cap_kb or 0)
    return _gemm(
        _launch_wmma,
        x,
        xs,
        sx,
        qw,
        ws,
        off,
        options,
        extra,
    )
