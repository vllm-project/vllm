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
    _barrier,
    _buffers,
    _code_offset,
    _factor_offset,
    _fma,
    _lds,
    _load,
    _load_f16,
    _nibbles,
    _w4a8_args,
    _wmma_iu4,
)
from ..types import GROUP, StagedConfig, segment_groups


@functools.cache
def _build_staged(_device, K: int, cfg: StagedConfig, tail: bool):
    """Stage each K256 group through shared LDS and preserve FP32 group order."""
    G = K // GROUP
    SEG = segment_groups(G)
    SEGS = G // SEG
    ROWS, BANDS, WAVE_TILES = cfg.rows, cfg.bands, cfg.wave_tiles
    tiles, hint, double_buffer = cfg.tiles, cfg.hint, cfg.double_buffer
    ROW_GROUPS = ROWS // (16 * BANDS)
    assert ROWS % (16 * BANDS) == 0 and tiles % WAVE_TILES == 0
    WAVES = ROW_GROUPS * (tiles // WAVE_TILES)
    assert (ROWS // 4) % WAVES == 0 and (tiles * 4) % WAVES == 0
    THREADS = 32 * WAVES
    X_DW, W_DW = (ROWS // 16) * 1024, tiles * 512
    BUF_DW = X_DW + W_DW
    X_COPIES, W_COPIES = (ROWS // 4) // WAVES, tiles * 4 // WAVES
    BUFFERS = 2 if double_buffer else 1
    assert BUFFERS * BUF_DW * 4 <= 64 * 1024
    kname = (
        f"gfx12_w4a8_staged_k{K}_{ROWS}x{16 * tiles}_b{BANDS}_wt{WAVE_TILES}"
        f"_buf{BUFFERS}_h{hint}_tail{int(tail)}"
    )

    @flyc.kernel(name=kname)
    def _rdna4_w4a8_staged(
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
        lds, _ = _lds(shared, BUFFERS * BUF_DW, fx.Int32)
        tid = fx.thread_idx.x
        wave, lane = tid // 32, tid % 32
        pos, half = lane % 16, lane // 16
        row0 = fx.block_idx.x * ROWS
        tile0 = fx.block_idx.y * tiles
        band0 = wave % ROW_GROUPS * BANDS
        wtile0 = wave // ROW_GROUPS * WAVE_TILES

        def clamp(row):
            return (row < m).select(row, fx.Int32(0))

        def clamp_tile(tile):
            if const_expr(tail):
                return (tile < n // 16).select(tile, fx.Int32(0))
            return tile

        # Staging: each copy moves 512 bytes, one 16-byte word group per lane.
        x_copy = [wave * X_COPIES + c for c in range(X_COPIES)]
        w_copy = [wave * W_COPIES + c for c in range(W_COPIES)]
        x_base = [
            clamp(row0 + c // 4 * 16 + pos) * K + c % 4 * 64 + half * 32 for c in x_copy
        ]
        w_base = [
            _code_offset(clamp_tile(tile0 + c // 4), K, c % 4 * 2 + half, pos)
            for c in w_copy
        ]
        rows = [
            [row0 + (band0 + b) * 16 + half * 8 + i for i in range(8)]
            for b in range(BANDS)
        ]
        s_base = [[clamp(r) * G * 4 for r in band] for band in rows]
        f_base = [
            _factor_offset(clamp_tile(tile0 + wtile0 + j), G, pos)
            for j in range(WAVE_TILES)
        ]

        COPY_W = (2 * X_COPIES + W_COPIES) * 4
        hold = fx.make_rmem_tensor(COPY_W, fx.Int32)
        s_buf = fx.make_rmem_tensor(BANDS * 8, fx.Int32)
        f_buf = fx.make_rmem_tensor(2 * WAVE_TILES, fx.Float32)

        def fetch(g):
            vecs = [_load(xp, b + g * GROUP + t * 16) for b in x_base for t in range(2)]
            vecs += [_load(wp, b + g * _CODE_BYTES, hint=hint) for b in w_base]
            fs = [_load_f16(p, b + g * _FACTOR_BYTES) for b in f_base for p in (fp, zp)]
            ss = [_load(sp, b + g * 4, 1) for band in s_base for b in band]
            for i, vec in enumerate(vecs):
                for j in range_constexpr(4):
                    hold[i * 4 + j] = vec[j]
            for i, word in enumerate(fs):
                f_buf[i] = word
            for i, word in enumerate(ss):
                s_buf[i] = word

        def put(addr, words):
            fx.ptr_store(fx.Vector.from_elements(words, fx.Int32), lds + addr)

        CELLS = BANDS * WAVE_TILES * 8
        part = fx.make_rmem_tensor(CELLS, fx.Float32)
        total = fx.make_rmem_tensor(CELLS, fx.Float32)
        total.fill(0)
        fetch(fx.Int32(0))
        for seg in range(SEGS):
            part.fill(0)
            for step in range(SEG):
                g = seg * SEG + step
                buf = g % BUFFERS * BUF_DW
                # x: [band][nibble plane][K64 step][lane]; w: [tile][K64 step][lane]
                for c in range_constexpr(X_COPIES):
                    words = [fx.Int32(hold[c * 8 + i]) for i in range(8)]
                    first, second = _nibbles(words[:4]), _nibbles(words[4:])
                    addr = x_copy[c] // 4 * 1024 + x_copy[c] % 4 * 128 + lane * 4
                    for plane in range_constexpr(2):
                        put(buf + addr + plane * 512, first[plane] + second[plane])
                for c in range_constexpr(W_COPIES):
                    words = [fx.Int32(hold[X_COPIES * 8 + c * 4 + i]) for i in range(4)]
                    put(buf + X_DW + w_copy[c] * 128 + lane * 4, words)
                f = [fx.Float32(f_buf[i]) for i in range(2 * WAVE_TILES)]
                s = [fx.Int32(s_buf[i]).to(fx.Float32) for i in range(BANDS * 8)]
                if g + 1 < G:
                    fetch(g + 1)
                _barrier()
                acc = [fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)] * (
                    BANDS * WAVE_TILES
                )
                for plane in range_constexpr(2):
                    if const_expr(plane):
                        acc = [
                            fx.Vector.from_elements(
                                [fx.Int32(a[i]) << 4 for i in range(8)], fx.Int32
                            )
                            for a in acc
                        ]
                    for k in range_constexpr(4):
                        x4 = [
                            fx.ptr_load(
                                lds
                                + (
                                    buf
                                    + ((band0 + b) * 2 + plane) * 512
                                    + k * 128
                                    + lane * 4
                                ),
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                            for b in range_constexpr(BANDS)
                        ]
                        w4 = [
                            fx.ptr_load(
                                lds
                                + (
                                    buf + X_DW + (wtile0 + j) * 512 + k * 128 + lane * 4
                                ),
                                result_type=fx.Vector.make_type(4, fx.Int32),
                            )
                            for j in range_constexpr(WAVE_TILES)
                        ]
                        for t in range_constexpr(2):
                            for b in range_constexpr(BANDS):
                                for j in range_constexpr(WAVE_TILES):
                                    c = b * WAVE_TILES + j
                                    acc[c] = _wmma_iu4(
                                        [x4[b][2 * t], x4[b][2 * t + 1]],
                                        [w4[j][2 * t], w4[j][2 * t + 1]],
                                        acc[c],
                                        signed=plane == 0,
                                    )
                        # Keep the reads of later steps from piling up in registers.
                        fx.rocdl.sched_barrier(0)
                for j in range_constexpr(WAVE_TILES):
                    scale, offset = f[2 * j], f[2 * j + 1]
                    for b in range_constexpr(BANDS):
                        for i in range_constexpr(8):
                            c = b * WAVE_TILES + j
                            dot = fx.Int32(acc[c][i]).to(fx.Float32)
                            value = _fma(offset, s[b * 8 + i], dot)
                            part[c * 8 + i] = _fma(scale, value, part[c * 8 + i])
                if const_expr(not double_buffer):
                    _barrier()
            for c in range_constexpr(CELLS):
                total[c] = fx.Float32(total[c]) + fx.Float32(part[c])

        for b in range_constexpr(BANDS):
            for i in range_constexpr(8):
                row = rows[b][i]
                if row < m:
                    scale = fx.Float32(xs[row])
                    for j in range_constexpr(WAVE_TILES):
                        col = (tile0 + wtile0 + j) * 16 + pos
                        value = fx.Float32(total[(b * WAVE_TILES + j) * 8 + i])
                        rounded = (value * scale).to(fx.BFloat16)
                        if const_expr(tail):
                            if col < n:
                                fx.ptr_store(rounded, op + (row * n + col))
                        else:
                            fx.ptr_store(rounded, op + (row * n + col))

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
        grid_m: fx.Int32,
        grid_n: fx.Int32,
        stream: fx.Stream,
    ):
        # Bands of one weight block run together, so its bytes stay in L2.
        _rdna4_w4a8_staged(qx, xs, sx, qw, ws, off, out, m, n).launch(
            grid=(grid_m, grid_n), block=(THREADS,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def w4a8_staged(qx, xs, sx, qw, ws, off, out, cfg: StagedConfig):
    (m, k), n = qx.shape, ws.shape[0]
    launch = _build_staged(qx.device, k, cfg, n % (16 * cfg.tiles) != 0)
    launch(
        *_w4a8_args(qx, xs, sx, qw, ws, off, out),
        -(-m // cfg.rows),
        -(-n // (16 * cfg.tiles)),
        torch.cuda.current_stream(qx.device),
    )
