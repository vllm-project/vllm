# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from ..common import (
    _CODE_BYTES,
    _FACTOR_BYTES,
    _LOW,
    _barrier,
    _buffers,
    _code_offset,
    _dot4,
    _factor_offset,
    _fma,
    _lds,
    _load,
    _load_f16,
    _nibbles,
    _w4a8_args,
    _wmma_iu4,
)
from ..types import GROUP, StreamConfig, segment_groups


@functools.cache
def _build_stream(_device, K: int, cfg: StreamConfig):
    """Stream each weight once from memory for a band of up to `rows` rows.

    A wave owns `tiles` blocks of 16 outputs. `waves` waves split K at segment
    boundaries and add their parts through LDS.
    """
    rows, tiles, waves, hint = cfg.rows, cfg.tiles, cfg.waves, cfg.hint
    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    assert SEGS % waves == 0
    WAVE_SEGS = SEGS // waves
    WAVE_G = WAVE_SEGS * SEG
    DOT = rows < 16
    BANDS = 1 if DOT else rows // 16
    ROWS_LANE = rows if DOT else 8
    THREADS = 32 * waves
    COLS = 16 * tiles
    op_kind = "dot" if DOT else "wmma"
    kname = f"gfx12_w4a8_stream_{op_kind}_k{K}_{rows}x{COLS}_w{waves}_h{hint}"

    @flyc.kernel(name=kname)
    def _rdna4_w4a8_stream(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
        qw: fx.Tensor,
        ws: fx.Tensor,
        off: fx.Tensor,
        out: fx.Tensor,
        m: fx.Int32,
        n: fx.Int32,
    ):
        xp, sp, wp, fp, zp = _buffers(qx, sx, qw, ws, off)
        op = fx.get_iter(out)
        shared = fx.SharedAllocator()
        if const_expr(waves > 1):
            part_ptr, parts = _lds(shared, SEGS * rows * COLS, fx.Float32)
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32
        pos, half = lane % 16, lane // 16
        tile0 = fx.block_idx.x * tiles
        row0 = fx.block_idx.y * rows
        group0 = wave * WAVE_G

        def clamp(row):
            # Rows past the end read row 0. Their outputs are dropped.
            return (row < m).select(row, fx.Int32(0))

        # Rows whose partial sums this lane holds, per band of 16.
        if const_expr(DOT):
            local = [[fx.Int32(i) for i in range(ROWS_LANE)]]
            x_rows = [clamp(row0 + i) for i in range(ROWS_LANE)]
        else:
            local = [[half * 8 + b * 16 + i for i in range(8)] for b in range(BANDS)]
            x_rows = [clamp(row0 + b * 16 + pos) for b in range(BANDS)]
        x_base = [r * K + group0 * GROUP + half * 32 for r in x_rows]
        s_base = [[(clamp(row0 + r) * G + group0) * 4 for r in band] for band in local]
        # The two halves of a wave read neighbouring K32 blocks.
        w_base = [
            _code_offset(tile0 + j, K, group0 * 8 + half, pos) for j in range(tiles)
        ]
        f_base = [
            _factor_offset(tile0 + j, G, pos) + group0 * _FACTOR_BYTES
            for j in range(tiles)
        ]

        XW, WW, SW = len(x_rows) * 32, tiles * 16, BANDS * ROWS_LANE
        x_buf = fx.make_rmem_tensor(XW, fx.Int32)
        w_buf = fx.make_rmem_tensor(WW, fx.Int32)
        s_buf = fx.make_rmem_tensor(SW, fx.Int32)
        f_buf = fx.make_rmem_tensor(2 * tiles, fx.Float32)

        def fetch(g):
            codes = [
                _load(wp, base + g * _CODE_BYTES + s * 1024, 4, hint)
                for base in w_base
                for s in range(4)
            ]
            fs = [_load_f16(p, b + g * _FACTOR_BYTES) for b in f_base for p in (fp, zp)]
            vs = [
                _load(xp, base + g * GROUP + s * 64 + t * 16)
                for base in x_base
                for s in range(4)
                for t in range(2)
            ]
            ss = [_load(sp, base + g * 4, 1) for band in s_base for base in band]
            for i, vec in enumerate(codes):
                for j in range_constexpr(4):
                    w_buf[i * 4 + j] = vec[j]
            for i, vec in enumerate(vs):
                for j in range_constexpr(4):
                    x_buf[i * 4 + j] = vec[j]
            for i, word in enumerate(fs):
                f_buf[i] = word
            for i, word in enumerate(ss):
                s_buf[i] = word

        def dot_rows(x, w):
            sums = []
            for r in range_constexpr(ROWS_LANE):
                acc = fx.Int32(0)
                for i in range_constexpr(16):
                    acc = _dot4(x[r * 32 + 2 * i], w[i] & _LOW, acc)
                    acc = _dot4(x[r * 32 + 2 * i + 1], (w[i] >> 4) & _LOW, acc)
                # Each half of the wave holds half of the group.
                sums.append(acc + fx.Int32(acc.shuffle_xor(16, 32)))
            return sums

        def wmma_rows(planes, w):
            acc = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
            for plane in range_constexpr(2):
                if const_expr(plane):
                    acc = fx.Vector.from_elements(
                        [fx.Int32(acc[i]) << 4 for i in range(8)], fx.Int32
                    )
                for t in range_constexpr(8):
                    acc = _wmma_iu4(planes[t][plane], w[2 * t :][:2], acc, plane == 0)
            return [fx.Int32(acc[i]) for i in range(8)]

        def group_dots(x, w):
            """INT32 dot products [band][tile] -> the lane's rows."""
            result = []
            for b in range_constexpr(BANDS):
                planes = (
                    None
                    if DOT
                    else [_nibbles(x[b * 32 + 4 * t :][:4]) for t in range(8)]
                )
                line = []
                for j in range_constexpr(tiles):
                    if const_expr(DOT):
                        line.append(dot_rows(x, w[j * 16 :][:16]))
                    else:
                        line.append(wmma_rows(planes, w[j * 16 :][:16]))
                result.append(line)
            return result

        CELLS = BANDS * tiles * ROWS_LANE
        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS, fx.Float32)
        total.fill(0)

        fetch(fx.Int32(0))
        for seg in range(WAVE_SEGS):
            part.fill(0)
            for step in range(SEG):
                g = seg * SEG + step
                x = [fx.Int32(x_buf[i]) for i in range(XW)]
                w = [fx.Int32(w_buf[i]) for i in range(WW)]
                f = [fx.Float32(f_buf[i]) for i in range(2 * tiles)]
                s = [fx.Int32(s_buf[i]).to(fx.Float32) for i in range(SW)]
                if g + 1 < WAVE_G:
                    fetch(g + 1)
                dots = group_dots(x, w)
                for j in range_constexpr(tiles):
                    scale, offset = f[2 * j], f[2 * j + 1]
                    for b in range_constexpr(BANDS):
                        for i in range_constexpr(ROWS_LANE):
                            c = (b * tiles + j) * ROWS_LANE + i
                            dot = dots[b][j][i].to(fx.Float32)
                            value = _fma(offset, s[b * ROWS_LANE + i], dot)
                            part[c] = _fma(scale, value, part[c])
            if const_expr(waves > 1):
                if const_expr(DOT):  # noqa: SIM108
                    owner = half == 0
                else:
                    owner = lane >= 0
                if owner:
                    base = (wave * WAVE_SEGS + seg) * rows * COLS
                    for b in range_constexpr(BANDS):
                        for j in range_constexpr(tiles):
                            for i in range_constexpr(ROWS_LANE):
                                idx = base + local[b][i] * COLS + j * 16 + pos
                                value = fx.Float32(
                                    part[(b * tiles + j) * ROWS_LANE + i]
                                )
                                fx.ptr_store(value, part_ptr + idx)
            else:
                for c in range_constexpr(CELLS):
                    total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        def emit(row, col, value):
            if row < m:
                scaled = value * fx.Float32(xs[row])
                fx.ptr_store(scaled.to(fx.BFloat16), op + (row * n + col))

        if const_expr(waves > 1):
            _barrier()
            cells = rows * COLS
            for p in range_constexpr(-(-cells // THREADS)):
                cell = tid + p * THREADS
                if cell < cells:
                    value = fx.Float32(0.0)
                    for seg in range_constexpr(SEGS):
                        value = value + fx.Float32(parts[seg * cells + cell])
                    emit(row0 + cell // COLS, tile0 * 16 + cell % COLS, value)
        else:
            if const_expr(DOT):  # noqa: SIM108
                owner = half == 0
            else:
                owner = lane >= 0
            if owner:
                for b in range_constexpr(BANDS):
                    for j in range_constexpr(tiles):
                        for i in range_constexpr(ROWS_LANE):
                            emit(
                                row0 + local[b][i],
                                (tile0 + j) * 16 + pos,
                                fx.Float32(total[(b * tiles + j) * ROWS_LANE + i]),
                            )

    @flyc.jit
    def launch(
        qx: fx.Tensor,
        xs: fx.Tensor,
        sx: fx.Tensor,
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
        _rdna4_w4a8_stream(qx, xs, sx, qw, ws, off, out, m, n).launch(
            grid=(grid_n, grid_m), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def w4a8_stream(qx, xs, sx, qw, ws, off, out, cfg: StreamConfig):
    (m, k), n = qx.shape, ws.shape[0]
    launch = _build_stream(qx.device, k, cfg)
    launch(
        *_w4a8_args(qx, xs, sx, qw, ws, off, out),
        n // (16 * cfg.tiles),
        -(-m // cfg.rows),
        torch.cuda.current_stream(qx.device),
    )
