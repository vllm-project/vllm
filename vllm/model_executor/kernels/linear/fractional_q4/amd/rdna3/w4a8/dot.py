# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm

from ..common import (
    GROUP,
    _at,
    _base,
    _constant_space,
    _dot4,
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


def _group_dots(code_ptr, act_ptrs):
    """Exact INT32 dot products of one 256-column group for every row."""
    words = [
        _load(_gep(code_ptr, chunk * 512), _vec(4, "i32"), 16) for chunk in range(8)
    ]
    dots = [_raw(fx.Int32(0)) for _ in act_ptrs]
    mask = fx.Uint32(0x0F0F0F0F)
    for half in range(16):
        rows = [
            _load(_gep(act_ptr, half * 16), _vec(4, "i32"), 4) for act_ptr in act_ptrs
        ]
        for word in range(2):
            packed = fx.Uint32(_at(words[half // 2], half % 2 * 2 + word))
            low, high = _raw(packed & mask), _raw((packed >> 4) & mask)
            for row, act in enumerate(rows):
                dots[row] = _dot4(low, _at(act, 2 * word), dots[row])
                dots[row] = _dot4(high, _at(act, 2 * word + 1), dots[row])
    return dots


@flyc.kernel
def _w4a8_dot(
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
    ROWS: fx.Constexpr,
    SPLIT: fx.Constexpr,
    LDS_CAP_KB: fx.Constexpr = 0,
):
    """Stream one 32-output tile per workgroup for up to ROWS activation rows.

    SPLIT waves share the tile and each takes a contiguous run of groups. The
    activations are the same for all lanes, so they are scalar loads.
    """
    groups = k // GROUP
    m = fx.Uint32(_raw(m))
    tile = fx.Uint32(fx.block_idx.x)
    lane = fx.Uint32(fx.thread_idx.x) % 32
    wave = _uniform(fx.Uint32(fx.thread_idx.x) // 32)
    codes = _gep(_gep(_base(qw), tile * (16 * k)), lane * 16)
    scale = _gep(_gep(_base(ws), tile * (groups * 64)), lane * 2)
    shift = _gep(_gep(_base(off), tile * (groups * 64)), lane * 2)
    # Rows past m repeat the last row and are not stored.
    rows = [_min(fx.Uint32(row), m - 1) for row in range(ROWS)]
    acts = [_gep(_constant_space(_base(qx)), row * k) for row in rows]
    sums = [_gep(_constant_space(_base(sx)), row * (groups * 4)) for row in rows]
    total = fx.make_rmem_tensor(ROWS, fx.Float32)
    total.fill(0)

    first, count = _share(groups, wave, SPLIT)
    for step in range(fx.Int32(_raw(count))):
        group = fx.Uint32(_raw(step)) + first
        dots = _group_dots(
            _gep(codes, group * 4096), [_gep(p, group * GROUP) for p in acts]
        )
        w = _f32(_load(_gep(scale, group * 64), _ty("f16"), 2))
        z = _f32(_load(_gep(shift, group * 64), _ty("f16"), 2))
        for row in fx.range_constexpr(ROWS):
            sum_x = _load(_gep(sums[row], group * 4), _ty("i32"), 4)
            value = _fma(
                z,
                fx.Float32(llvm.sitofp(_ty("f32"), sum_x)),
                fx.Float32(llvm.sitofp(_ty("f32"), dots[row])),
            )
            total[row] = _fma(w, value, total[row])

    xs_ptr = _constant_space(_base(xs))
    y_ptr = _gep(_base(y), (tile * 32 + lane) * 2)

    def publish(row, value):
        value = value * fx.Float32(_load(_gep(xs_ptr, rows[row] * 4), _ty("f32"), 4))
        if row < m:
            llvm.store(
                llvm.fptrunc(_ty("bf16"), _raw(value)),
                _gep(y_ptr, rows[row] * (n * 2)),
                alignment=2,
            )

    if fx.const_expr(SPLIT == 1):
        if fx.const_expr(LDS_CAP_KB > 0):
            padding = _shared_parts(0, LDS_CAP_KB)
            if fx.thread_idx.x == 0:
                _pin_lds(padding, LDS_CAP_KB * 256)
        for row in fx.range_constexpr(ROWS):
            publish(row, total[row])
    else:
        scratch_elements = SPLIT * ROWS * 32
        parts = _shared_parts(scratch_elements, LDS_CAP_KB)
        if fx.const_expr(scratch_elements < LDS_CAP_KB * 256):  # noqa: SIM102
            if fx.thread_idx.x == 0:
                _pin_lds(parts, LDS_CAP_KB * 256)
        parts = parts.view(fx.make_layout((SPLIT, ROWS, 32), (ROWS * 32, 32, 1)))
        for row in fx.range_constexpr(ROWS):
            parts[fx.Int32(_raw(wave)), row, fx.Int32(_raw(lane))] = total[row]
        _lds_barrier()
        if wave == 0:
            for row in fx.range_constexpr(ROWS):
                value = total[row]
                for part in fx.range_constexpr(1, SPLIT):
                    value = value + parts[part, row, fx.Int32(_raw(lane))]
                publish(row, value)


@_jit_per_device
def _launch_w4a8_dot(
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
    ROWS: fx.Constexpr,
    SPLIT: fx.Constexpr,
    LDS_CAP_KB: fx.Constexpr = 0,
):
    _w4a8_dot(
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
        ROWS=ROWS,
        SPLIT=SPLIT,
        LDS_CAP_KB=LDS_CAP_KB,
    ).launch(
        grid=(n // 32, 1, 1), block=(32 * SPLIT, 1, 1), smem=extra_smem, stream=stream
    )


def dot(qx, xs, sx, qw, ws, off, rows, split, lds_cap_kb=None):
    options = {"ROWS": rows, "SPLIT": split}
    static_lds = 0 if split == 1 else split * rows * 32 * 4
    extra = _strix_extra_smem(static_lds, lds_cap_kb or 0)
    return _gemm(
        _launch_w4a8_dot,
        qx,
        xs,
        sx,
        qw,
        ws,
        off,
        options,
        extra,
    )
