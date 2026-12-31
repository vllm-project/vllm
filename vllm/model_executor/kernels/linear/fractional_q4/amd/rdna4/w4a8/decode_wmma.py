# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, range_constexpr

from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

from ..common import (
    _CODE_BYTES,
    _barrier,
    _bf16_pair,
    _buffers,
    _code_offset,
    _fma,
    _lane_id,
    _lds,
    _load,
    _nibbles,
    _sload4,
    _uniform,
    _unpack_f16_pair,
    _w4a8_args,
    _wmma_iu4_ab,
)
from ..types import GROUP, DecodeWmmaConfig, segment_groups


@functools.cache
def _build_decode_wmma(_device, K: int, cfg: DecodeWmmaConfig):
    """One 16-row tile with a compile-time choice of activation source.

    Direct loads feed two adjacent N tiles per wave. The staged path shares
    double-buffered nibble planes across waves and owns one N tile per wave.
    Both advance the weight queue in K64 steps and reduce in FP32 segments.
    """
    stage_x, depth = cfg.stage_x, cfg.prefetch_depth
    waves, tiles, hint = cfg.waves_n, cfg.tiles_n, cfg.hint
    groups = K // GROUP
    segment = segment_groups(groups)
    segments = groups // segment
    cells = 8 * tiles
    threads = 32 * waves
    chunks = 8 // waves
    # A 16 x 256 activation buffer holds 256 vectors of four dwords.
    x_vectors = 256
    words = 4 * tiles
    factor_step = 2 if stage_x else 3
    kname = (
        f"gfx12_w4a8_decode_wmma_k{K}_w{waves}_tn{tiles}"
        f"_lds{int(stage_x)}_d{depth}_h{hint}"
    )

    @flyc.kernel(name=kname, known_block_size=[threads, 1, 1])
    def _rdna4_w4a8_decode_wmma(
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
        tid = fx.thread_idx.x
        wave = _uniform(tid >> 5)
        lane = tid & 31
        pos = lane & 15
        half = lane >> 4
        wn = _uniform(wave % waves) if const_expr(waves > 1) else fx.Int32(0)

        first = _uniform(fx.block_idx.x * waves)
        count = _uniform(n // (16 * tiles))
        index = _uniform(first + wn)
        valid = index < count
        safe = _uniform(valid.select(index, fx.Int32(0)))

        row = (pos < m).select(pos, fx.Int32(0))
        x_voff = row * K + (half << 5)
        sx_voff = row * (groups * 4)
        w_voff = [
            _code_offset(safe * tiles + j, K, half, pos) for j in range_constexpr(tiles)
        ]
        if const_expr(stage_x):
            f_base = [_uniform((safe // 2) * (groups * 16) + (safe % 2) * 8)]
            shared = fx.SharedAllocator()
            lds, _ = _lds(shared, 2 * x_vectors * 4, fx.Int32)
            vector = fx.Vector.make_type(4, fx.Int32)
            x_offsets, lds_offsets = [], []
            for i in range_constexpr(chunks):
                chunk = _uniform(wn * chunks + i)
                sub = _uniform(chunk >> 1)
                block = _uniform(chunk & 1)
                x_offsets.append(_uniform(sub * 64 + block * 16))
                lds_offsets.append(_uniform(chunk * 32))

            pending = fx.make_rmem_tensor(chunks * 4, fx.Int32)

            def fetch_x(g):
                offset = _uniform(g * GROUP)
                for i in range_constexpr(chunks):
                    v = _load(xp, x_voff, soffset=_uniform(offset + x_offsets[i]))
                    for e in range_constexpr(4):
                        pending[i * 4 + e] = v[e]

            def store_x(base):
                lid = _lane_id()
                for i in range_constexpr(chunks):
                    hi, lo = _nibbles(
                        [fx.Int32(pending[i * 4 + e]) for e in range_constexpr(4)]
                    )
                    offset = (_uniform(base + lds_offsets[i]) + lid) << 2
                    fx.ptr_store(
                        fx.Vector.from_elements(hi + lo, fx.Int32), lds + offset
                    )
        else:
            strip = _uniform(safe * (groups * 16))
            f_base = [strip, _uniform(strip + 8)]

        queue = fx.make_rmem_tensor(depth * words, fx.Int32)

        def fetch_w(slot: int, g, sub: int):
            offset = _uniform(g * _CODE_BYTES + sub * 1024)
            loaded = [
                _load(wp, w_voff[j], hint=hint, soffset=offset)
                for j in range_constexpr(tiles)
            ]
            for j in range_constexpr(tiles):
                for e in range_constexpr(4):
                    queue[slot * words + 4 * j + e] = loaded[j][e]

        zero = fx.Vector.from_elements([fx.Int32(0)] * 8, fx.Int32)
        part = fx.make_rmem_tensor(cells, fx.Float32)
        if const_expr(segments > 1):
            total = fx.make_rmem_tensor(cells, fx.Float32)
            total.fill(0)

        if const_expr(stage_x):
            fetch_x(fx.Int32(0))
            store_x(fx.Int32(0))
        for d in range_constexpr(depth):
            fetch_w(d, fx.Int32(0), d)
        if const_expr(stage_x):
            _barrier()
        else:
            fx.rocdl.sched_barrier(0)

        for seg in range(segments):
            seg_idx = _uniform(seg)
            part.fill(0)
            for step in range(segment):
                g = _uniform(seg_idx * segment + step)
                nxt = _uniform((g + 1 < groups).select(g + 1, fx.Int32(0)))
                if const_expr(stage_x):
                    parity = _uniform(g & 1)
                    cur_buf = _uniform(
                        (parity == 0).select(fx.Int32(0), fx.Int32(x_vectors))
                    )
                    nxt_buf = _uniform(
                        (parity == 0).select(fx.Int32(x_vectors), fx.Int32(0))
                    )

                acc_hi = [zero for _ in range_constexpr(tiles)]
                acc_lo = [zero for _ in range_constexpr(tiles)]
                factors = []
                sx_raw = None

                for sub in range_constexpr(4):
                    if const_expr(stage_x and sub == 0):
                        fetch_x(nxt)
                    if const_expr(not stage_x):
                        offset = _uniform(g * GROUP + sub * 64)
                        x = [
                            _load(xp, x_voff, soffset=offset),
                            _load(xp, x_voff, soffset=_uniform(offset + 16)),
                        ]

                    # Issue scales and sums before the next weight prefetch.
                    if const_expr(sub == factor_step):
                        sx_raw = _load(sp, sx_voff, width=1, soffset=_uniform(g * 4))
                        for j in range_constexpr(tiles):
                            dw = _uniform(f_base[j] + g * 16)
                            factors.append(
                                (
                                    _sload4(fp, dw),
                                    _sload4(fp, _uniform(dw + 4)),
                                    _sload4(zp, dw),
                                    _sload4(zp, _uniform(dw + 4)),
                                )
                            )

                    w = [fx.Int32(queue[e]) for e in range_constexpr(words)]
                    for d in range_constexpr(depth - 1):
                        for e in range_constexpr(words):
                            queue[d * words + e] = queue[(d + 1) * words + e]
                    if const_expr(not stage_x):
                        fx.rocdl.sched_barrier(0)
                    ahead = sub + depth
                    if const_expr(ahead < 4):
                        fetch_w(depth - 1, g, ahead)
                    else:
                        fetch_w(depth - 1, nxt, ahead - 4)
                    fx.rocdl.sched_barrier(0)

                    if const_expr(stage_x):
                        x = [
                            fx.ptr_load(
                                lds
                                + (
                                    (_uniform(cur_buf + (sub * 2 + t) * 32) + lane) << 2
                                ),
                                result_type=vector,
                            )
                            for t in range_constexpr(2)
                        ]
                        if const_expr(sub == 3):
                            store_x(nxt_buf)
                        fx.rocdl.sched_barrier(0)

                    for t in range_constexpr(2):
                        vals = [fx.Int32(x[t][e]) for e in range_constexpr(4)]
                        if const_expr(stage_x):
                            hi, lo = vals[:2], vals[2:]
                        else:
                            hi, lo = _nibbles(vals)
                        for j in range_constexpr(tiles):
                            start = j * 4 + t * 2
                            pair = w[start : start + 2]
                            acc_hi[j] = _wmma_iu4_ab(pair, hi, acc_hi[j], True)
                            acc_lo[j] = _wmma_iu4_ab(pair, lo, acc_lo[j], False)
                        if const_expr(not stage_x or t == 1):
                            fx.rocdl.sched_barrier(0)

                lower = (_lane_id() >> 4) == 0
                sx_f = fx.Int32(sx_raw).to(fx.Float32)
                for j in range_constexpr(tiles):
                    ws_lo, ws_hi, off_lo, off_hi = factors[j]
                    for e in range_constexpr(4):
                        ww = lower.select(ws_lo[e], ws_hi[e])
                        ow = lower.select(off_lo[e], off_hi[e])
                        w0, w1 = _unpack_f16_pair(ww)
                        o0, o1 = _unpack_f16_pair(ow)
                        i0, i1 = 2 * e, 2 * e + 1
                        hi, lo = acc_hi[j], acc_lo[j]
                        d0 = ((fx.Int32(hi[i0]) << 4) + fx.Int32(lo[i0])).to(fx.Float32)
                        d1 = ((fx.Int32(hi[i1]) << 4) + fx.Int32(lo[i1])).to(fx.Float32)
                        v0 = _fma(o0, sx_f, d0)
                        v1 = _fma(o1, sx_f, d1)
                        part[j * 8 + i0] = _fma(w0, v0, part[j * 8 + i0])
                        part[j * 8 + i1] = _fma(w1, v1, part[j * 8 + i1])
                if const_expr(stage_x):
                    _barrier()

            if const_expr(segments > 1):
                for e in range_constexpr(cells):
                    total[e] = fx.Float32(total[e]) + fx.Float32(part[e])

        ep_lane = _lane_id()
        ep_pos = ep_lane & 15
        ep_half = ep_lane >> 4
        n_dw = fx.Int64(n // 2)
        src = total if const_expr(segments > 1) else part
        if (ep_pos < m) & valid:
            scale = fx.Float32(xs[ep_pos])
            row_dw = fx.Int64(ep_pos) * n_dw
            for j in range_constexpr(tiles):
                col0 = (index * tiles + j) * 16 + ep_half * 8
                result = []
                for e in range_constexpr(4):
                    v0 = fx.Float32(src[j * 8 + 2 * e])
                    v1 = fx.Float32(src[j * 8 + 2 * e + 1])
                    if const_expr(segments == 1):
                        v0 = fx.Float32(0.0) + v0
                        v1 = fx.Float32(0.0) + v1
                    result.append(_bf16_pair(v0 * scale, v1 * scale))
                fx.ptr_store(
                    fx.Vector.from_elements(result, fx.Int32),
                    op + (row_dw + fx.Int64(col0 // 2)),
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
        stream: fx.Stream,
    ):
        _rdna4_w4a8_decode_wmma(qx, xs, sx, qw, ws, off, out, m, n).launch(
            grid=(grid_n,), block=(threads,), stream=stream
        )

    return functools.partial(_run_compiled, launch)


def w4a8_decode_wmma(qx, xs, sx, qw, ws, off, out, cfg: DecodeWmmaConfig):
    k, n = qx.shape[1], ws.shape[0]
    launch = _build_decode_wmma(qx.device, k, cfg)
    launch(
        *_w4a8_args(qx, xs, sx, qw, ws, off, out.view(torch.int32)),
        -(-n // cfg.bn),
        torch.cuda.current_stream(qx.device),
    )
