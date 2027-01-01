# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 indexer decode logits for Kimi-K3.1 (32 heads x 128, 64-key pages).

The scores of AITER's `flydsl_pa_mqa_logits_fp4_rowgroup`, bit for bit: the
same 16x16x128 scaled MFMA per (16 heads, 16 keys), the same per-lane fma chain
over the lane's heads (head 16 mi + 4 g + e, mi then e) and the same permlane
tree over the four lane groups. A chain term is max(logit, 0) * w, which is
AITER's (logit + |logit|) * (w / 2) exactly, in one instruction where AITER's
abs and add pair into two. What differs is the walk: a wave keeps `rows` query
rows of one request in registers and takes every `parts`-th 64-key page of it;
the page entry, the key address and the output offset are scalar (no per-lane
address math) and the scale bytes are picked by the MFMA's byte select. A
walker is the `QMAX / rows` waves of a CTA that read the same pages with the
request's other rows.

Each 64-key step is MFMA plus epilogue issue time (they do not overlap on
gfx950), ~1.2-1.6x under AITER's at 8 / 16 rows. `packed` (two rows' chains in
one v_pk_fma_f32, each in its order), `pipe` (the next tile's MFMAs ahead of
this tile's epilogue) and `mix` (MFMA / epilogue interleave groups) are within
+-5%.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup import (
    _add,
    _ceil_div,
    _fma,
    _permlane_swap,
    _vop,
    _wave_max,
)
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, rocdl
from flydsl.expr.primitive import range_constexpr
from flydsl.expr.typing import Int32, T

from vllm.models.kimi_k3.amd.specialized_decode.mono.common.mx import (
    FP4,
    mfma_scaled,
)

HEADS = 32
PAGE = 64
# query rows a request may have
QMAX = 8
# requests a launch (one build each)
MAX_BATCH = 4
WAVES = 4
CM_NT = 2


def _rsrc(addr, nbytes=None):
    return bo.create_buffer_resource_from_addr(addr, num_records_bytes=nbytes)


def _pk(asm, *args):
    return fx.Vector(
        llvm.inline_asm(
            T.vec(2, T.f32),
            [a.ir_value() for a in args],
            asm,
            "=v" + ",v" * len(args),
            has_side_effects=False,
        )
    )


def _relu(x):
    return fx.max(fx.Float32(x), fx.Float32(0.0))


def _pair(a, b):
    return fx.Vector.from_elements([fx.Float32(a), fx.Float32(b)], fx.Float32)


@functools.cache
def _build(
    rows: int,
    depth: int,
    max_batch: int,
    packed: bool,
    pipe: bool,
    mix: bool,
    prio: bool,
    kv_stride: int,
    kvs_stride: int,
    bt_stride: int,
    kv_nt: bool,
    waves: int,
    ctas: int,
    row_cap: int,
):
    assert row_cap % rows == 0 and waves % (row_cap // rows) == 0
    assert not packed or rows % 2 == 0
    groups = row_cap // rows
    walk_ctas = waves // groups
    n_walk = ctas * walk_ctas
    kv_cm = CM_NT if kv_nt else 0
    name = f"k3_idxl_logits_r{rows}_d{depth}_b{max_batch}" + ("_pk" if packed else "")
    name += (
        ("_pipe" if pipe else "") + ("_mix" if mix else "") + ("" if prio else "_np")
    )
    name += f"_w{waves}_c{ctas}_q{row_cap}"

    @flyc.kernel(name=name, known_block_size=[waves * 64, 1, 1])
    def idxl_logits(
        out_ptr: fx.Int64,  # [rows, stride_out] f32
        q_ptr: fx.Int64,  # [rows, 32, 64] u8 e2m1
        qs_ptr: fx.Int64,  # [rows, 1, 4, 16, 4] u8 e8m0
        w_ptr: fx.Int64,  # [rows, 32] f32
        kv_ptr: fx.Int64,  # page p's keys at kv_ptr + p * kv_stride
        kvs_ptr: fx.Int64,  # page p's scales at kvs_ptr + p * kvs_stride
        bt_ptr: fx.Int64,  # [B, bt_stride] i32
        ends_ptr: fx.Int64,  # [num_rows] i32
        qsl_ptr: fx.Int64,  # [B + 1] i32
        stride_out: Int32,
        batch: Int32,
        num_rows: Int32,
        last_page: Int32,
    ):
        tid = gpu.thread_idx.x
        bid = gpu.block_idx.x

        def uni(v):
            return fx.Int32(rocdl.readfirstlane(T.i32, fx.Int32(v)))

        def lane_of(v, i):
            return fx.Int32(rocdl.readlane(T.i32, fx.Int32(v), fx.Int32(i)))

        wave = uni(tid >> 6)
        lane = fx.Int32(tid % 64)
        ln = lane & 15
        g = (lane >> 4) & 3
        rg = wave % groups
        walker = fx.Int32(bid) * walk_ctas + wave // groups
        walkers = fx.Int32(n_walk)

        # every request's rows and every row's bound, one lane each
        r_qsl = _rsrc(qsl_ptr)
        r_ends = _rsrc(ends_ptr)
        qsl_l = fx.Int32(
            bo.buffer_load(r_qsl, fx.min(lane, batch), vec_width=1, dtype=T.i32)
        )
        ends_l = fx.Int32(
            bo.buffer_load(r_ends, fx.min(lane, num_rows - 1), vec_width=1, dtype=T.i32)
        )
        ends_l = (lane < num_rows).select(ends_l, fx.Int32(0))

        r_q = _rsrc(q_ptr)
        r_qs = _rsrc(qs_ptr)
        r_w = _rsrc(w_ptr)
        r_bt = _rsrc(bt_ptr)
        lane_kv = g * 256 + ln * 4
        lane_kvs = g * 16 + ln

        def load_rows(first):
            """Per row of the wave's (from `first`, clamped to the rows):
            the query's two m-tile operands, its scale dword, its two weight
            quads; flat."""
            raw = []
            for i in range_constexpr(rows):
                row = fx.min(first + rg * rows + fx.Int32(i), num_rows - 1)
                for mi in range_constexpr(2):
                    raw.append(
                        bo.buffer_load(
                            r_q,
                            ((row * HEADS + 16 * mi + ln) * 64 + 16 * g) // 4,
                            vec_width=4,
                            dtype=T.i32,
                        )
                    )
                raw.append(
                    bo.buffer_load(
                        r_qs, (row * 4 + g) * 16 + ln, vec_width=1, dtype=T.i32
                    )
                )
                for mi in range_constexpr(2):
                    raw.append(
                        bo.buffer_load(
                            r_w,
                            row * HEADS + 16 * mi + 4 * g,
                            vec_width=4,
                            dtype=T.i32,
                        )
                    )
            return raw

        def page_at(seq, st):
            return fx.Int32(
                bo.buffer_load(
                    r_bt, seq * bt_stride + st, vec_width=1, dtype=T.i32, is_scalar=True
                )
            )

        def load_keys(page):
            """A page's four key tiles (this lane's 16 B of each) and scale
            dword; flat."""
            phys = fx.min(fx.max(uni(page), fx.Int32(0)), last_page)
            r_k = _rsrc(kv_ptr + fx.Int64(phys) * kv_stride)
            r_s = _rsrc(kvs_ptr + fx.Int64(phys) * kvs_stride)
            kvs = bo.buffer_load(r_s, lane_kvs, vec_width=1, dtype=T.i32)
            kv = [
                bo.buffer_load(
                    r_k,
                    lane_kv + nt * 64,
                    vec_width=4,
                    dtype=T.i32,
                    cache_modifier=kv_cm,
                )
                for nt in range(4)
            ]
            return kv + [kvs]

        firsts, counts, steps = [], [], []
        total = fx.Int32(0)
        for b in range_constexpr(max_batch):
            first = lane_of(qsl_l, b)
            nxt = lane_of(qsl_l, b + 1)
            live = fx.Int32(b) < batch
            inside = (lane >= first) & (lane < nxt)
            n = uni(_wave_max(inside.select(ends_l, fx.Int32(0))))
            n = live.select(fx.max(n, fx.Int32(0)), fx.Int32(0))
            st = (n + fx.Int32(PAGE - 1)) // fx.Int32(PAGE)
            firsts.append(first)
            counts.append(live.select(nxt - first, fx.Int32(0)))
            steps.append(st)
            total = total + st

        # the smallest quota of steps whose walks fit the walkers: from
        # ceil(total / walkers) up; ceil(total / (walkers - batch)) surely fits
        def fits(q):
            rcp = fx.Float32(1.0) / q.to(fx.Float32)
            n = fx.Int32(0)
            for b in range_constexpr(max_batch):
                n = n + _ceil_div(steps[b], q, rcp)
            return n <= walkers

        spare = fx.max(walkers - batch, fx.Int32(1))
        quota = fx.max(
            _ceil_div(total, spare, fx.Float32(1.0) / spare.to(fx.Float32)),
            fx.Int32(1),
        )
        least = fx.max(
            _ceil_div(total, walkers, fx.Float32(1.0) / walkers.to(fx.Float32)),
            fx.Int32(1),
        )
        for t in range_constexpr(max_batch - 1, -1, -1):
            quota = fits(least + t).select(least + t, quota)
        q_rcp = fx.Float32(1.0) / quota.to(fx.Float32)
        base = fx.Int32(0)
        seq = fx.Int32(0)
        j = fx.Int32(0)
        parts = fx.Int32(1)
        n_steps = fx.Int32(0)
        first = fx.Int32(0)
        count_b = fx.Int32(0)
        found = fx.Int32(0)
        for b in range_constexpr(max_batch):
            p_b = _ceil_div(steps[b], quota, q_rcp)
            hit = (walker >= base) & (walker < base + p_b)
            seq = hit.select(fx.Int32(b), seq)
            j = hit.select(walker - base, j)
            parts = hit.select(p_b, parts)
            n_steps = hit.select(steps[b], n_steps)
            first = hit.select(firsts[b], first)
            count_b = hit.select(counts[b], count_b)
            found = hit.select(fx.Int32(1), found)
            base = base + p_b
        p_rcp = fx.Float32(1.0) / parts.to(fx.Float32)
        walk = (found != fx.Int32(0)).select(
            _ceil_div(n_steps - j, parts, p_rcp), fx.Int32(0)
        )
        walk = uni(walk)
        seq, j, parts, n_steps = uni(seq), uni(j), uni(parts), uni(n_steps)

        def run():
            first_u = uni(first)

            def step_of(k):
                return fx.min(j + parts * fx.Int32(k), n_steps - 1)

            def load_page(k):
                return page_at(seq, step_of(k))

            raw = load_rows(first_u)
            keys0 = load_keys(load_page(0))
            q_ops, q_sc, w4s, outs = [], [], [], []
            for i in range_constexpr(rows):
                r = raw[5 * i : 5 * i + 5]
                q_ops.append([fx.Vector(r[0]), fx.Vector(r[1])])
                q_sc.append(fx.Int32(r[2]))
                w4s.append([fx.Vector(w).bitcast(fx.Float32) for w in r[3:5]])
                valid = rg * rows + fx.Int32(i) < count_b
                row = valid.select(first_u + rg * rows + fx.Int32(i), fx.Int32(0))
                end = valid.select(
                    lane_of(ends_l, fx.min(row, fx.Int32(63))), fx.Int32(0)
                )
                end = uni(end)
                addr = out_ptr + fx.Int64(row) * fx.Int64(stride_out) * 4
                outs.append(_rsrc(addr, fx.Int64(end * 4)))
            if fx.const_expr(packed):
                w_lane = [
                    [
                        [_pair(w4s[i][mi][e], w4s[i + 1][mi][e]) for e in range(4)]
                        for mi in range(2)
                    ]
                    for i in range(0, rows, 2)
                ]
            else:
                w_lane = [
                    [[w4s[i][mi][e] for e in range(4)] for mi in range(2)]
                    for i in range(rows)
                ]

            zero4 = fx.Vector.filled(4, 0.0, fx.Float32)

            def head_sums(accs):
                sums = []
                if fx.const_expr(packed):
                    for i in range_constexpr(0, rows, 2):
                        tot = None
                        for mi in range_constexpr(2):
                            for e in range_constexpr(4):
                                t = _pair(
                                    _relu(accs[i][mi][e]), _relu(accs[i + 1][mi][e])
                                )
                                w = w_lane[i // 2][mi][e]
                                tot = (
                                    _pk("v_pk_mul_f32 $0, $1, $2", t, w)
                                    if tot is None
                                    else _pk("v_pk_fma_f32 $0, $1, $2, $3", t, w, tot)
                                )
                        sums += [tot[0], tot[1]]  # type: ignore[index]
                    return sums
                for i in range_constexpr(rows):
                    tot = None
                    for mi in range_constexpr(2):
                        for e in range_constexpr(4):
                            t = _relu(accs[i][mi][e])
                            w = w_lane[i][mi][e]
                            tot = (
                                _vop("v_mul_f32 $0, $1, $2", t, w)
                                if tot is None
                                else _fma(t, w, tot)
                            )
                    sums.append(tot)
                return sums

            def tile_mfmas(kv, kvs, nt):
                if fx.const_expr(prio):
                    rocdl.s_setprio(1)
                accs = [
                    [
                        mfma_scaled(
                            q_ops[i][mi], kv[nt], zero4, q_sc[i], kvs, FP4, FP4, mi, nt
                        )
                        for mi in range(2)
                    ]
                    for i in range(rows)
                ]
                if fx.const_expr(prio):
                    rocdl.s_setprio(0)
                return accs

            def interleave():
                # the next tile's MFMAs each followed by a share of this
                # tile's epilogue (they run in the MFMA's shadow)
                for _ in range_constexpr(rows * 2):
                    rocdl.sched_group_barrier(0x8, 1, 0)
                    rocdl.sched_group_barrier(0x2, 6 if packed else 8, 0)

            def compute_step(kv, kvs, k, after_mfmas):
                per_tile = []
                accs = tile_mfmas(kv, kvs, 0) if pipe else None
                for nt in range_constexpr(4):
                    if fx.const_expr(pipe):
                        cur = accs
                        if nt < 3:
                            accs = tile_mfmas(kv, kvs, nt + 1)
                            if fx.const_expr(not mix):
                                rocdl.sched_barrier(0)
                    else:
                        cur = tile_mfmas(kv, kvs, nt)
                    if fx.const_expr(not (pipe and mix) and nt == (2 if pipe else 3)):
                        rocdl.sched_barrier(0)
                        after_mfmas()
                        rocdl.sched_barrier(0)
                    per_tile.append(head_sums(cur))
                    if fx.const_expr(pipe and mix and nt < 3):
                        interleave()
                        rocdl.sched_barrier(0)
                        if fx.const_expr(nt == 2):
                            after_mfmas()
                            rocdl.sched_barrier(0)
                key = (j + parts * fx.Int32(k)) * PAGE + g * 16 + ln
                for i in range_constexpr(rows):
                    p = [per_tile[nt][i] for nt in range(4)]
                    x, y = _permlane_swap(rocdl.permlane32_swap, p[0], p[2])
                    lo = _add(x, y)
                    x, y = _permlane_swap(rocdl.permlane32_swap, p[1], p[3])
                    hi = _add(x, y)
                    x, y = _permlane_swap(rocdl.permlane16_swap, lo, hi)
                    bo.buffer_store(fx.Float32(_add(x, y)), outs[i], key)

            n_kv = 4
            per_buf = n_kv + 1
            init = []
            later = []
            for first_k in range_constexpr(depth):
                init += keys0 if first_k == 0 else load_keys(load_page(first_k))
                later.append(load_page(depth + first_k))
            init += later
            trips = walk // depth
            for t, state in range(0, fx.Int64(trips), 1, init=init):  # type: ignore[call-overload]
                k0 = fx.Int32(t) * depth
                bufs_in = [
                    (
                        [state[i * per_buf + e] for e in range(n_kv)],
                        state[i * per_buf + n_kv],
                    )
                    for i in range(depth)
                ]
                pages_in = [state[depth * per_buf + i] for i in range(depth)]
                bufs_out, pages_out = [], []  # type: ignore[var-annotated]
                for i in range_constexpr(depth):
                    k = k0 + fx.Int32(i)

                    def refill(
                        i=i, k=k, pages_in=pages_in, bufs=bufs_out, pages=pages_out
                    ):
                        bufs.append(load_keys(pages_in[i]))
                        pages.append(load_page(k + fx.Int32(2 * depth)))

                    compute_step(
                        [fx.Vector(v) for v in bufs_in[i][0]],
                        fx.Int32(bufs_in[i][1]),
                        k,
                        refill,
                    )
                out = []
                for buf in bufs_out:
                    out += buf
                carried = yield out + pages_out
            tail = walk - trips * depth
            for i in range_constexpr(depth - 1):
                if fx.Int32(i) < tail:
                    compute_step(
                        [fx.Vector(carried[i * per_buf + e]) for e in range(n_kv)],
                        fx.Int32(carried[i * per_buf + n_kv]),
                        trips * depth + i,
                        lambda: None,
                    )

        if walk > fx.Int32(0):
            run()

    @flyc.jit
    def launch(
        out: fx.Int64,
        q: fx.Int64,
        qs: fx.Int64,
        w: fx.Int64,
        kv: fx.Int64,
        kvs: fx.Int64,
        bt: fx.Int64,
        ends: fx.Int64,
        qsl: fx.Int64,
        stride_out: fx.Int32,
        batch: fx.Int32,
        num_rows: fx.Int32,
        last_page: fx.Int32,
        grid_x: fx.Int32,
        stream: fx.Stream,
    ):
        idxl_logits(
            out, q, qs, w, kv, kvs, bt, ends, qsl, stride_out, batch, num_rows,
            last_page,
        ).launch(
            grid=(fx.Int64(grid_x), 1, 1), block=(waves * 64, 1, 1), stream=stream
        )  # fmt: skip

    return launch, walk_ctas


def supported(heads: int, num_seqs: int, max_qlen: int, num_rows: int) -> bool:
    return (
        heads == HEADS
        and 1 <= num_seqs <= MAX_BATCH
        and max_qlen <= QMAX
        and num_rows <= 64
    )


def fp4_indexer_logits(
    q_payload: torch.Tensor,
    q_scales: torch.Tensor,
    kv_payload: torch.Tensor,
    kv_scales: torch.Tensor,
    block_table: torch.Tensor,
    weights: torch.Tensor,
    query_starts: torch.Tensor,
    row_ends: torch.Tensor,
    out: torch.Tensor,
    *,
    rows: int = 2,
    depth: int = 2,
    max_batch: int | None = None,
    packed: bool = False,
    pipe: bool = True,
    mix: bool = False,
    prio: bool = True,
    ctas: int = 512,
    kv_nt: bool = False,
    waves: int = WAVES,
    row_cap: int = QMAX,
) -> torch.Tensor:
    """flydsl_pa_mqa_logits_fp4_rowgroup's scores for 64-key pages and 32
    heads (`cache_views`' payload / scale views, `quantize_queries`' query),
    at most QMAX rows a request; columns past a row's bound are not written."""
    num_rows = q_payload.shape[0]
    batch = query_starts.shape[0] - 1
    assert q_payload.shape[1:] == (HEADS, 64) and q_payload.is_contiguous()
    assert q_scales.is_contiguous() and q_scales.shape[0] == num_rows
    assert weights.dtype == torch.float32 and weights.stride() == (HEADS, 1)
    assert block_table.dtype == torch.int32 and block_table.stride(1) == 1
    assert row_ends.dtype == torch.int32 and row_ends.shape == (num_rows,)
    assert query_starts.dtype == torch.int32 and query_starts.is_contiguous()
    assert out.dtype == torch.float32 and out.stride(1) == 1
    max_batch = max_batch or batch
    assert 1 <= batch <= max_batch and num_rows <= 64
    assert row_cap == QMAX or (batch == 1 and num_rows == row_cap == 1)
    launcher, walk_ctas = _build(
        rows,
        depth,
        max_batch,
        packed,
        pipe,
        mix,
        prio,
        kv_payload.stride(0),
        kv_scales.stride(0),
        block_table.stride(0),
        kv_nt,
        waves,
        ctas,
        row_cap,
    )
    _run_compiled(
        launcher,
        out.data_ptr(),
        q_payload.data_ptr(),
        q_scales.data_ptr(),
        weights.data_ptr(),
        kv_payload.data_ptr(),
        kv_scales.data_ptr(),
        block_table.data_ptr(),
        row_ends.data_ptr(),
        query_starts.data_ptr(),
        out.stride(0),
        batch,
        num_rows,
        kv_payload.shape[0] - 1,
        ctas,
        torch.cuda.current_stream(),
    )
    return out
