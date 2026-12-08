"""A new vllm.model_executor.layers.fused_moe.experts.marlin_moe:MarlinExperts.apply, put in its place by the vLLM plugin: new Python that calls new TKDSL kernels."""

import torch
from tkdsl import nvidia as tk  # noqa: F401

from vllm.model_executor.layers.fused_moe.experts.marlin_moe import *  # noqa: F401,F403 - the original's names (import private ones explicitly)

E, TOPK, HIDDEN, INTER = 288, 8, 4096, 2048
LOG2E = 1.4426950408889634
LIMIT = 10.0
NW = 8
THREADS = NW * 32
LIST_CAP = 1024
SUM_CTAS = 148

_list_spec = tk.sv("u32", LIST_CAP)
_cnt_spec = tk.sv("u32", 32)
_red_spec = tk.sv("f32", NW * 32 * 32)


@tk.inline
def _deq(word, bias, slo, shi):
    a0 = tk.ops.bitcast(
        tk.ops.mul(
            tk.ops.sub(
                tk.ops.bitcast((word & 0x000F000F) | 0x43004300, "bf16x2"), bias
            ),
            slo,
        ),
        "u32",
    )
    a2 = tk.ops.bitcast(
        tk.ops.mul(
            tk.ops.sub(
                tk.ops.bitcast(((word >> 4) & 0x000F000F) | 0x43004300, "bf16x2"), bias
            ),
            slo,
        ),
        "u32",
    )
    a1 = tk.ops.bitcast(
        tk.ops.mul(
            tk.ops.sub(
                tk.ops.bitcast(((word >> 8) & 0x000F000F) | 0x43004300, "bf16x2"), bias
            ),
            shi,
        ),
        "u32",
    )
    a3 = tk.ops.bitcast(
        tk.ops.mul(
            tk.ops.sub(
                tk.ops.bitcast(((word >> 12) & 0x000F000F) | 0x43004300, "bf16x2"), bias
            ),
            shi,
        ),
        "u32",
    )
    return (a0, a1, a2, a3)


@tk.inline
def _deq5(word, mk):
    return (
        (word & mk) | 0x43004300,
        ((word >> 8) & mk) | 0x43004300,
        ((word >> 4) & mk) | 0x43004300,
        ((word >> 12) & mk) | 0x43004300,
    )


@tk.inline
def _deqh(word, mk, mk2):
    # fp16 magic decode: a0/a1 = 1024 + n (k rows 0..7), a2/a3 = 1024 + 16 n (k rows 8..15);
    # the B operand's k rows 8..15 are stored pre-divided by 16.
    w8 = word >> 8
    return (
        (word & mk) | 0x64006400,
        (w8 & mk) | 0x64006400,
        (word & mk2) | 0x64006400,
        (w8 & mk2) | 0x64006400,
    )


@tk.inline
def _spl(word):
    lo = word & 0xFFFF
    hi = word >> 16
    return (
        tk.ops.bitcast(lo | (lo << 16), "bf16x2"),
        tk.ops.bitcast(hi | (hi << 16), "bf16x2"),
    )


@tk.inline
def _build_list(ids, npairs, e, tid, lst, cnt):
    if tid == 0:
        tk.shared.store(tk.shared.vector_addr(cnt, 0), tid - tid, dtype="u32")
    tk.sync.sync_threads()
    p = tid
    while p < npairs:
        v = tk.gmem.load("u32", tk.ops.mad_wide_u32(p, 4, ids))
        if v == e:
            slot = tk.shared.atomic(tk.shared.vector_addr(cnt, 0), 1, dtype="u32")
            tk.shared.store(tk.shared.vector_addr(lst, slot), p, dtype="u32")
        p = p + THREADS
    tk.sync.sync_threads()
    return tk.shared.load("u32", tk.shared.vector_addr(cnt, 0))


NS = 4
STAGE = 1280
RINGW = NS * STAGE
_ring_spec = tk.sv("u32", NW * RINGW // 4)
_acc_spec = tk.sv("f32", NW * 1024)
NS2 = 4
STAGE2 = 2560
RINGW2 = NS2 * STAGE2
_ring2_spec = tk.sv("u32", NW * RINGW2 // 4)


@tk.kernel(reqntid=(THREADS, 1, 1), min_blocks_per_sm=2)
def gateup_kernel(x, w1, s1, meta, act):
    tid = tk.arch.thread_idx_x()
    lane = tid & 31
    warp = tid >> 5
    c = tk.arch.block_idx_x()
    it = tk.arch.block_idx_y()
    tk.pdl.wait()
    nit = tk.gmem.load("u32", tk.ops.mad_wide_u32(M_NIT, 4, meta))
    if it < nit:
        alloc = tk.shared_allocator()
        ring = alloc.allocate(_ring2_spec)
        accs = alloc.allocate(_acc_spec)
        cnt = alloc.allocate(_cnt_spec)
        if tid == 0:
            tk.shared.store(
                tk.shared.vector_addr(cnt, 1),
                tk.ops.constant_i32(0x000F000F),
                dtype="u32",
            )
            tk.shared.store(
                tk.shared.vector_addr(cnt, 2),
                tk.ops.constant_i32(0x00F000F0),
                dtype="u32",
            )
        item = tk.gmem.load("u32", tk.ops.mad_wide_u32(M_ITEMS + it, 4, meta))
        e = item & 0xFFFF
        g0 = (item >> 16) << 3
        ce = tk.gmem.load("u32", tk.ops.mad_wide_u32(M_CNT + e, 4, meta))
        lbase = (
            M_LST + tk.gmem.load("u32", tk.ops.mad_wide_u32(M_OFF + e, 4, meta)) + g0
        )
        count = tk.ops.minimum(ce - g0, 8, dtype="u32")
        tk.sync.sync_threads()
        mk = tk.shared.load("u32", tk.shared.vector_addr(cnt, 1))
        mk2 = tk.shared.load("u32", tk.shared.vector_addr(cnt, 2))
        clo = tk.ops.constant_i32(0x64086408)
        chi = tk.ops.constant_i32(0x64806480)
        wbase = ring.smem_u32 + warp * RINGW2
        rw = wbase + lane * 16
        rx = wbase + 2048 + lane * 16
        rl = wbase + 2048 + ((lane >> 3) & 1) * 128 + (lane & 7) * 16
        ab = accs.smem_u32 + warp * 4096 + lane * 16
        wg0 = (e * 256 + warp * 32) * 8192 + 128 * c + 4 * lane
        slot = tk.ops.minimum(lane & 7, count - 1, dtype="u32")
        pair = tk.gmem.load("u32", tk.ops.mad_wide_u32(lbase + slot, 4, meta))
        token = pair >> 3
        xrow = token * HIDDEN + warp * 512 + (lane >> 4) * 16 + ((lane >> 3) & 1) * 8

        wptr = tk.ops.mad_wide_u32(wg0, 4, w1)
        xptr = tk.ops.mad_wide_u32(xrow, 2, x)

        def issue(st):
            so = (st % NS2) * STAGE2
            for sub in range(2):
                i = 2 * st + sub
                tk.cp_async.load(
                    rw,
                    wptr,
                    bytes_=16,
                    destination_offset=so + sub * 1024,
                    source_offset=i * 32768,
                )
                tk.cp_async.load(
                    rw,
                    wptr,
                    bytes_=16,
                    destination_offset=so + sub * 1024 + 512,
                    source_offset=i * 32768 + 16384,
                )
            tk.cp_async.load(
                rx,
                xptr,
                bytes_=16,
                cache_all=False,
                destination_offset=so,
                source_offset=st * 64,
            )

        def load_scales(gi):
            sidx = (e * 32 + warp * 4 + gi) * 4096 + 64 * c + 8 * (lane >> 2)
            return (
                tk.gmem.load("u32", tk.ops.mad_wide_u32(sidx, 2, s1), width=4),
                tk.gmem.load("u32", tk.ops.mad_wide_u32(sidx + 2048, 2, s1), width=4),
            )

        for st in range(NS2 - 1):
            issue(st)
            tk.cp_async.commit_group()
        nxt = load_scales(0)
        for gi in range(4):
            sg, su = nxt
            if gi < 3:
                nxt = load_scales(gi + 1)
            qg = [tk.ops.zero_f32() for _ in range(16)]
            qu = [tk.ops.zero_f32() for _ in range(16)]
            xs = [tk.ops.zero_f32() for _ in range(4)]
            for t2 in range(4):
                st = gi * 4 + t2
                tk.cp_async.wait_group(NS2 - 2)
                tk.sync.sync_warp()
                so = (st % NS2) * STAGE2
                wl = [
                    (
                        tk.shared.load("u32", rw + (so + sub * 1024), width=4),
                        tk.shared.load("u32", rw + (so + sub * 1024 + 512), width=4),
                    )
                    for sub in range(2)
                ]
                xl = [
                    tk.shared.load_matrix(rl + (so + sub * 256), count=2)
                    for sub in range(2)
                ]
                if st + NS2 - 1 < 16:
                    issue(st + NS2 - 1)
                tk.cp_async.commit_group()
                for sub in range(2):
                    wg, wu = wl[sub]
                    xb = (xl[sub][0], xl[sub][1])
                    d = tuple(
                        tk.warp.mma_m16n8k16(
                            (clo, clo, chi, chi),
                            xb,
                            (xs[0], xs[1], xs[2], xs[3]),
                            dtype="f16",
                        )
                    )
                    xs = [d[0], d[1], d[2], d[3]]
                    for j in range(4):
                        ag = _deqh(wg[j], mk, mk2)
                        d = tuple(
                            tk.warp.mma_m16n8k16(
                                ag,
                                xb,
                                (
                                    qg[4 * j],
                                    qg[4 * j + 1],
                                    qg[4 * j + 2],
                                    qg[4 * j + 3],
                                ),
                                dtype="f16",
                            )
                        )
                        qg[4 * j] = d[0]
                        qg[4 * j + 1] = d[1]
                        qg[4 * j + 2] = d[2]
                        qg[4 * j + 3] = d[3]
                        au = _deqh(wu[j], mk, mk2)
                        d = tuple(
                            tk.warp.mma_m16n8k16(
                                au,
                                xb,
                                (
                                    qu[4 * j],
                                    qu[4 * j + 1],
                                    qu[4 * j + 2],
                                    qu[4 * j + 3],
                                ),
                                dtype="f16",
                            )
                        )
                        qu[4 * j] = d[0]
                        qu[4 * j + 1] = d[1]
                        qu[4 * j + 2] = d[2]
                        qu[4 * j + 3] = d[3]
            for j in range(4):
                glo = tk.ops.bitcast(sg[j] << 16, "f32")
                ghi = tk.ops.bitcast(sg[j] & 0xFFFF0000, "f32")
                ulo = tk.ops.bitcast(su[j] << 16, "f32")
                uhi = tk.ops.bitcast(su[j] & 0xFFFF0000, "f32")
                ng = [
                    (glo if q < 2 else ghi) * (qg[4 * j + q] - xs[q]) for q in range(4)
                ]
                nu = [
                    (ulo if q < 2 else uhi) * (qu[4 * j + q] - xs[q]) for q in range(4)
                ]
                if gi > 0:
                    og = tk.shared.load("f32", ab + j * 512, width=4)
                    ou = tk.shared.load("f32", ab + (j + 4) * 512, width=4)
                    ng = [ng[q] + og[q] for q in range(4)]
                    nu = [nu[q] + ou[q] for q in range(4)]
                tk.shared.store(ab + j * 512, tuple(ng), dtype="f32")
                tk.shared.store(ab + (j + 4) * 512, tuple(nu), dtype="f32")
        if ARR:
            tk.pdl.arrive()
        tk.sync.sync_threads()
        j = warp >> 1
        rr = warp & 1
        n = 64 * c + 16 * j + (lane >> 2) + 8 * rr
        hsc = tk.ops.select(rr == 1, 0.0625, 1.0)
        for h in range(2):
            v = j * 4 + 2 * rr + h
            gs = tk.ops.zero_f32()
            us = tk.ops.zero_f32()
            for w in range(NW):
                gs = gs + tk.shared.load(
                    "f32",
                    accs.smem_u32
                    + w * 4096
                    + ((v >> 2) * 32 + lane) * 16
                    + (v & 3) * 4,
                )
                us = us + tk.shared.load(
                    "f32",
                    accs.smem_u32
                    + w * 4096
                    + (((v >> 2) + 4) * 32 + lane) * 16
                    + (v & 3) * 4,
                )
            gb = tk.ops.convert(tk.ops.convert(gs, dtype="bf16"), dtype="f32")
            ub = tk.ops.convert(tk.ops.convert(us, dtype="bf16"), dtype="f32")
            gb = tk.ops.minimum(gb, LIMIT)
            ub = tk.ops.clamp(ub, -LIMIT, LIMIT)
            sig = tk.ops.rcp(1.0 + tk.ops.exp2(gb * (-LOG2E)))
            out = gb * sig * ub
            s = 2 * (lane & 3) + h
            if s < count:
                pr = tk.gmem.load("u32", tk.ops.mad_wide_u32(lbase + s, 4, meta))
                # fp16 act for the fp16 down path: bf16-rounded like Marlin, k rows 8..15 of each 16 divided by 16
                ob = (
                    tk.ops.convert(tk.ops.convert(out, dtype="bf16"), dtype="f32") * hsc
                )
                tk.gmem.store(
                    tk.ops.mad_wide_u32(pr * INTER + n, 2, act),
                    tk.ops.convert(ob, dtype="f16"),
                    dtype="f16",
                )


@tk.kernel(reqntid=(THREADS, 1, 1))
def gateup_r_kernel(x, w1, s1, ids, act, npairs):
    tid = tk.arch.thread_idx_x()
    lane = tid & 31
    warp = tid >> 5
    c = tk.arch.block_idx_x()
    e = tk.arch.block_idx_y()
    alloc = tk.shared_allocator()
    ring = alloc.allocate(_ring_spec)
    lst = alloc.allocate(_list_spec)
    cnt = alloc.allocate(_cnt_spec)
    count = _build_list(ids, npairs, e, tid, lst, cnt)
    bias = tk.ops.bitcast(tk.ops.constant_i32(0x43084308), "bf16x2")
    wbase = ring.smem_u32 + warp * RINGW
    rw = wbase + lane * 16
    rx = wbase + 1024 + lane * 8
    wg0 = (e * 256 + warp * 32) * 8192 + 128 * c + 4 * lane
    g0 = tid - tid
    while g0 < count:
        slot = g0 + (lane >> 2)
        valid = slot < count
        pair = tk.shared.load(
            "u32", tk.shared.vector_addr(lst, tk.ops.select(valid, slot, g0))
        )
        token = pair >> 3
        xrow = token * HIDDEN + warp * 512 + 2 * (lane & 3)

        def issue(i):
            so = (i % NS) * STAGE
            widx = wg0 + i * 8192
            tk.cp_async.load(rw + so, tk.ops.mad_wide_u32(widx, 4, w1), bytes_=16)
            tk.cp_async.load(
                rw + (so + 512), tk.ops.mad_wide_u32(widx + 4096, 4, w1), bytes_=16
            )
            xi = xrow + i * 16
            tk.cp_async.load(
                rx + so, tk.ops.mad_wide_u32(xi, 2, x), bytes_=4, cache_all=True
            )
            tk.cp_async.load(
                rx + (so + 4),
                tk.ops.mad_wide_u32(xi + 8, 2, x),
                bytes_=4,
                cache_all=True,
            )

        def load_scales(gi):
            sidx = (e * 32 + warp * 4 + gi) * 4096 + 64 * c + 8 * (lane >> 2)
            return (
                tk.gmem.load("u32", tk.ops.mad_wide_u32(sidx, 2, s1), width=4),
                tk.gmem.load("u32", tk.ops.mad_wide_u32(sidx + 2048, 2, s1), width=4),
            )

        for i in range(NS - 1):
            issue(i)
            tk.cp_async.commit_group()
        accg = [tk.ops.zero_f32() for _ in range(16)]
        accu = [tk.ops.zero_f32() for _ in range(16)]
        nxt = load_scales(0)
        for gi in range(4):
            sg, su = nxt
            if gi < 3:
                nxt = load_scales(gi + 1)
            sgs = [_spl(sg[j]) for j in range(4)]
            sus = [_spl(su[j]) for j in range(4)]
            for t in range(8):
                i = gi * 8 + t
                tk.cp_async.wait_group(NS - 2)
                so = (i % NS) * STAGE
                wg = tk.shared.load("u32", rw + so, width=4)
                wu = tk.shared.load("u32", rw + (so + 512), width=4)
                b0 = tk.shared.load("u32", rx + so)
                b1 = tk.shared.load("u32", rx + (so + 4))
                xb = (tk.ops.select(valid, b0, 0), tk.ops.select(valid, b1, 0))
                if i + NS - 1 < 32:
                    issue(i + NS - 1)
                tk.cp_async.commit_group()
                for j in range(4):
                    ag = _deq(wg[j], bias, sgs[j][0], sgs[j][1])
                    d = tuple(
                        tk.warp.mma_m16n8k16(
                            ag,
                            xb,
                            (
                                accg[4 * j],
                                accg[4 * j + 1],
                                accg[4 * j + 2],
                                accg[4 * j + 3],
                            ),
                        )
                    )
                    accg[4 * j] = d[0]
                    accg[4 * j + 1] = d[1]
                    accg[4 * j + 2] = d[2]
                    accg[4 * j + 3] = d[3]
                    au = _deq(wu[j], bias, sus[j][0], sus[j][1])
                    d = tuple(
                        tk.warp.mma_m16n8k16(
                            au,
                            xb,
                            (
                                accu[4 * j],
                                accu[4 * j + 1],
                                accu[4 * j + 2],
                                accu[4 * j + 3],
                            ),
                        )
                    )
                    accu[4 * j] = d[0]
                    accu[4 * j + 1] = d[1]
                    accu[4 * j + 2] = d[2]
                    accu[4 * j + 3] = d[3]
        tk.cp_async.wait_all()
        for v in range(16):
            tk.shared.store(wbase + (v * 32 * 4) + lane * 4, accg[v], dtype="f32")
            tk.shared.store(
                wbase + ((16 + v) * 32 * 4) + lane * 4, accu[v], dtype="f32"
            )
        tk.sync.sync_threads()
        j = warp >> 1
        rr = warp & 1
        n = 64 * c + 16 * j + (lane >> 2) + 8 * rr
        for h in range(2):
            v = j * 4 + 2 * rr + h
            gs = tk.ops.zero_f32()
            us = tk.ops.zero_f32()
            for w in range(NW):
                gs = gs + tk.shared.load(
                    "f32", ring.smem_u32 + w * RINGW + (v * 32 + lane) * 4
                )
                us = us + tk.shared.load(
                    "f32", ring.smem_u32 + w * RINGW + ((16 + v) * 32 + lane) * 4
                )
            gb = tk.ops.convert(tk.ops.convert(gs, dtype="bf16"), dtype="f32")
            ub = tk.ops.convert(tk.ops.convert(us, dtype="bf16"), dtype="f32")
            gb = tk.ops.minimum(gb, LIMIT)
            ub = tk.ops.clamp(ub, -LIMIT, LIMIT)
            sig = tk.ops.rcp(1.0 + tk.ops.exp2(gb * (-LOG2E)))
            out = gb * sig * ub
            s = g0 + 2 * (lane & 3) + h
            if s < count:
                pr = tk.shared.load("u32", tk.shared.vector_addr(lst, s))
                tk.gmem.store(
                    tk.ops.mad_wide_u32(pr * INTER + n, 2, act),
                    tk.ops.convert(out, dtype="bf16"),
                    dtype="bf16",
                )
        tk.sync.sync_threads()
        g0 = g0 + 8


@tk.kernel(reqntid=(THREADS, 1, 1))
def down_r_kernel(act, w2, s2, ids, topw, y, npairs):
    tid = tk.arch.thread_idx_x()
    lane = tid & 31
    warp = tid >> 5
    c = tk.arch.block_idx_x()
    e = tk.arch.block_idx_y()
    alloc = tk.shared_allocator()
    lst = alloc.allocate(_list_spec)
    cnt = alloc.allocate(_cnt_spec)
    red = alloc.allocate(_red_spec)
    count = _build_list(ids, npairs, e, tid, lst, cnt)
    bias = tk.ops.bitcast(tk.ops.constant_i32(0x43084308), "bf16x2")
    g0 = tid - tid
    while g0 < count:
        slot = g0 + (lane >> 2)
        valid = slot < count
        pair = tk.shared.load(
            "u32", tk.shared.vector_addr(lst, tk.ops.select(valid, slot, g0))
        )
        arow = pair * INTER + 2 * (lane & 3)
        acc = [tk.ops.zero_f32() for _ in range(16)]
        for gi in range(2):
            kg = warp * 2 + gi
            wd = []
            xb = []
            for t in range(8):
                kt = kg * 8 + t
                widx = (e * 128 + kt) * 8192 + 128 * c + 4 * lane
                wd.append(
                    tk.gmem.load("u32", tk.ops.mad_wide_u32(widx, 4, w2), width=4)
                )
                xi = arow + kt * 16
                b0 = tk.gmem.load("u32", tk.ops.mad_wide_u32(xi, 2, act))
                b1 = tk.gmem.load("u32", tk.ops.mad_wide_u32(xi + 8, 2, act))
                xb.append((tk.ops.select(valid, b0, 0), tk.ops.select(valid, b1, 0)))
            sidx = (e * 16 + kg) * 4096 + 64 * c + 8 * (lane >> 2)
            sd = tk.gmem.load("u32", tk.ops.mad_wide_u32(sidx, 2, s2), width=4)
            sds = [_spl(sd[j]) for j in range(4)]
            pd = acc
            for t in range(8):
                for j in range(4):
                    a = _deq(wd[t][j], bias, sds[j][0], sds[j][1])
                    d = tuple(
                        tk.warp.mma_m16n8k16(
                            a,
                            xb[t],
                            (pd[4 * j], pd[4 * j + 1], pd[4 * j + 2], pd[4 * j + 3]),
                        )
                    )
                    pd[4 * j] = d[0]
                    pd[4 * j + 1] = d[1]
                    pd[4 * j + 2] = d[2]
                    pd[4 * j + 3] = d[3]
            acc = pd
        for v in range(16):
            tk.shared.store(
                tk.shared.vector_addr(red, (warp * 32 + v) * 32 + lane),
                acc[v],
                dtype="f32",
            )
        tk.sync.sync_threads()
        j = warp >> 1
        rr = warp & 1
        n = 64 * c + 16 * j + (lane >> 2) + 8 * rr
        for h in range(2):
            v = j * 4 + 2 * rr + h
            ds = tk.ops.zero_f32()
            for w in range(NW):
                ds = ds + tk.shared.load(
                    "f32", tk.shared.vector_addr(red, (w * 32 + v) * 32 + lane)
                )
            s = g0 + 2 * (lane & 3) + h
            if s < count:
                pr = tk.shared.load("u32", tk.shared.vector_addr(lst, s))
                wt = tk.gmem.load("f32", tk.ops.mad_wide_u32(pr, 4, topw))
                tk.gmem.store(
                    tk.ops.mad_wide_u32(pr * HIDDEN + n, 2, y),
                    tk.ops.convert(ds * wt, dtype="bf16"),
                    dtype="bf16",
                )
        tk.sync.sync_threads()
        g0 = g0 + 8


@tk.inline
def _deq128(word):
    a0 = (word & 0x000F000F) | 0x43004300
    a2 = ((word >> 4) & 0x000F000F) | 0x43004300
    a1 = ((word >> 8) & 0x000F000F) | 0x43004300
    a3 = ((word >> 12) & 0x000F000F) | 0x43004300
    return (a0, a1, a2, a3)


@tk.inline
def _deqh128(word):
    w8 = word >> 8
    return (
        (word & 0x000F000F) | 0x64006400,
        (w8 & 0x000F000F) | 0x64006400,
        (word & 0x00F000F0) | 0x64006400,
        (w8 & 0x00F000F0) | 0x64006400,
    )


@tk.inline
def _deq128_unused(word):
    a0 = (word & 0x000F000F) | 0x43004300
    a2 = ((word >> 4) & 0x000F000F) | 0x43004300
    a1 = ((word >> 8) & 0x000F000F) | 0x43004300
    a3 = ((word >> 12) & 0x000F000F) | 0x43004300
    return (a0, a1, a2, a3)


DW = 4  # warps (64 output columns each) per down CTA
DNS = 8  # cp.async ring stages of 2 kt (must divide 8)
DMB = 4
DTHREADS = DW * 32
DCH = 64 // DW
DSTAGE = 1024
DRINGW = DNS * DSTAGE
AROW = 1040  # one K-quarter (512 bf16) per token row, padded
ASLOT = 8 * AROW
_dring_spec = tk.sv("u32", DW * DRINGW // 4)
_dact_spec = tk.sv("u32", 2 * ASLOT // 4)


@tk.inline
def _build_list_n(ids, npairs, e, tid, lst, cnt, nthreads):
    if tid == 0:
        tk.shared.store(tk.shared.vector_addr(cnt, 0), tid - tid, dtype="u32")
    tk.sync.sync_threads()
    p = tid
    while p < npairs:
        v = tk.gmem.load("u32", tk.ops.mad_wide_u32(p, 4, ids))
        if v == e:
            slot = tk.shared.atomic(tk.shared.vector_addr(cnt, 0), 1, dtype="u32")
            tk.shared.store(tk.shared.vector_addr(lst, slot), p, dtype="u32")
        p = p + nthreads
    tk.sync.sync_threads()
    return tk.shared.load("u32", tk.shared.vector_addr(cnt, 0))


PDL = True
ARR = False
FSUM = True  # fused top-8 sum in down (bf16x2 red into out)
YB = 192
# routing table in the free half of workspace2 (u32 words)
M_CNT, M_OFF, M_NIT, M_ITEMS, M_LST = 0, 288, 576, 640, 1088
M_NIT16, M_ITEMS16 = 577, 2112  # 16-token items for gate/up (after M_LST's 1024 slots)
M_DONE = (
    2560  # per-expert count of finished gate/up CTAs (dataflow handoff gate/up -> down)
)
DFLOW = True
MAX_ITEMS16 = 352  # >= sum over experts of ceil(count/16) for m <= 128
MAX_ITEMS = 416  # >= sum over experts of ceil(count/8) for m <= 128
PREP_T = 512
NCV = 32  # extra prep CTAs converting x to fp16
XOFF = 8192  # bf16 elements of workspace2's meta region reserved for the routing table; xh follows
_pc_spec = tk.sv("u32", 288)
_pw_spec = tk.sv("u32", 48)


@tk.inline
def _wscan(v, lane):
    for d in (1, 2, 4, 8, 16):
        t = tk.warp.shuffle_idx(v, tk.ops.select(lane >= d, lane - d, lane))
        v = v + tk.ops.select(lane >= d, t, lane - lane)
    return v


@tk.kernel(reqntid=(PREP_T, 1, 1))
def prep_kernel(ids, meta, npairs, x, xh, m, xt, out):
    tid = tk.arch.thread_idx_x()
    lane = tid & 31
    warp = tid >> 5
    blk = tk.arch.block_idx_x()
    if blk > 0:
        # x -> fp16 for the fp16 gate/up path; k rows 8..15 of each 16 divided by 16 (exact power-of-2 scaling)
        # xt[token, group] = sum over the 128-row group of 1032 * x'(rows 0..7 of 16) + 1152 * x'(rows 8..15):
        # the fp16 magic-number offsets, subtracted from gate/up's MMA sums instead of a correction MMA.
        g = (blk - 1) * PREP_T + tid
        while g < m * (HIDDEN // 8):
            words = tk.gmem.load("u32", tk.ops.mad_wide_u32(g * 8, 2, x), width=4)
            sc = tk.ops.select((g & 1) == 1, 0.0625, 1.0)
            cw = tk.ops.select((g & 1) == 1, 1152.0, 1032.0)
            outw = []
            part = tk.ops.zero_f32()
            for q in range(4):
                lo, hi = tk.ops.unpack(words[q], dtype="bf16x2")
                pk = tk.ops.pack((lo * sc, hi * sc), dtype="f16")
                outw.append(pk)
                l2, h2 = tk.ops.unpack(pk, dtype="f16x2")
                part = part + l2 + h2
            tk.gmem.store(tk.ops.mad_wide_u32(g * 8, 2, xh), tuple(outw), dtype="u32")
            if FSUM:
                z = tk.ops.bitcast(tk.ops.constant_i32(0), "u32")
                tk.gmem.store(
                    tk.ops.mad_wide_u32(g * 8, 2, out), (z, z, z, z), dtype="u32"
                )
            part = part * cw
            for d in (1, 2, 4, 8):
                part = part + tk.warp.shuffle_xor(part, d)
            if (lane & 15) == 0:
                tk.gmem.store(tk.ops.mad_wide_u32(g >> 4, 4, xt), part, dtype="f32")
            g = g + NCV * PREP_T
        return
    alloc = tk.shared_allocator()
    cnt = alloc.allocate(_pc_spec)
    fill = alloc.allocate(_pc_spec)
    offs = alloc.allocate(_pc_spec)
    wt = alloc.allocate(_pw_spec)
    if tid < E:
        tk.shared.store(tk.shared.vector_addr(cnt, tid), tid - tid, dtype="u32")
        tk.shared.store(tk.shared.vector_addr(fill, tid), tid - tid, dtype="u32")
    tk.sync.sync_threads()
    p = tid
    while p < npairs:
        v = tk.gmem.load("u32", tk.ops.mad_wide_u32(p, 4, ids))
        if tk.ops.lt(v, E, dtype="u32"):
            tk.shared.atomic(tk.shared.vector_addr(cnt, v), 1, dtype="u32")
        p = p + PREP_T
    tk.sync.sync_threads()
    te = tk.ops.select(tid < E, tid, tid - tid)
    c = tk.ops.select(
        tid < E, tk.shared.load("u32", tk.shared.vector_addr(cnt, te)), tid - tid
    )
    npass = (c + 7) >> 3
    npass16 = (c + 15) >> 4
    ic = _wscan(c, lane)
    ip = _wscan(npass, lane)
    ip16 = _wscan(npass16, lane)
    if lane == 31:
        tk.shared.store(tk.shared.vector_addr(wt, warp), ic, dtype="u32")
        tk.shared.store(tk.shared.vector_addr(wt, 16 + warp), ip, dtype="u32")
        tk.shared.store(tk.shared.vector_addr(wt, 32 + warp), ip16, dtype="u32")
    tk.sync.sync_threads()
    if tid < E:
        oc = ic - c
        op = ip - npass
        op16 = ip16 - npass16
        w = tid - tid
        while w < warp:
            oc = oc + tk.shared.load("u32", tk.shared.vector_addr(wt, w))
            op = op + tk.shared.load("u32", tk.shared.vector_addr(wt, 16 + w))
            op16 = op16 + tk.shared.load("u32", tk.shared.vector_addr(wt, 32 + w))
            w = w + 1
        tk.shared.store(tk.shared.vector_addr(offs, tid), oc, dtype="u32")
        tk.gmem.store(tk.ops.mad_wide_u32(M_CNT + tid, 4, meta), c, dtype="u32")
        if DFLOW:
            tk.gmem.store(
                tk.ops.mad_wide_u32(M_DONE + tid, 4, meta), tid - tid, dtype="u32"
            )
        tk.gmem.store(tk.ops.mad_wide_u32(M_OFF + tid, 4, meta), oc, dtype="u32")
        k = tid - tid
        while k < npass:
            tk.gmem.store(
                tk.ops.mad_wide_u32(M_ITEMS + op + k, 4, meta),
                tid | (k << 16),
                dtype="u32",
            )
            k = k + 1
        k = tid - tid
        while k < npass16:
            tk.gmem.store(
                tk.ops.mad_wide_u32(M_ITEMS16 + op16 + k, 4, meta),
                tid | (k << 16),
                dtype="u32",
            )
            k = k + 1
        if tid == E - 1:
            tk.gmem.store(tk.ops.mad_wide_u32(M_NIT, 4, meta), op + npass, dtype="u32")
            tk.gmem.store(
                tk.ops.mad_wide_u32(M_NIT16, 4, meta), op16 + npass16, dtype="u32"
            )
    tk.sync.sync_threads()
    p = tid
    while p < npairs:
        v = tk.gmem.load("u32", tk.ops.mad_wide_u32(p, 4, ids))
        if tk.ops.lt(v, E, dtype="u32"):
            slot = tk.shared.atomic(tk.shared.vector_addr(fill, v), 1, dtype="u32")
            o = tk.shared.load("u32", tk.shared.vector_addr(offs, v))
            tk.gmem.store(
                tk.ops.mad_wide_u32(M_LST + o + slot, 4, meta), p, dtype="u32"
            )
        p = p + PREP_T


@tk.kernel(reqntid=(DTHREADS, 1, 1), min_blocks_per_sm=DMB)
def down_kernel(act, w2, s2, meta, topw, y):
    tid = tk.arch.thread_idx_x()
    lane = tid & 31
    warp = tid >> 5
    c = tk.arch.block_idx_x()
    alloc = tk.shared_allocator()
    ring = alloc.allocate(_dring_spec)
    abuf = alloc.allocate(_dact_spec)
    lst = alloc.allocate(_cnt_spec)
    nitems = tk.gmem.load("u32", tk.ops.mad_wide_u32(M_NIT, 4, meta))
    nt = c * DW + warp
    rw = ring.smem_u32 + warp * DRINGW + lane * 16
    rbm = abuf.smem_u32 + (lane & 7) * AROW + (lane >> 3) * 16
    clo = tk.ops.bitcast(tk.ops.constant_i32(0x64086408), "u32")
    chi = tk.ops.bitcast(tk.ops.constant_i32(0x64806480), "u32")
    item = tk.arch.block_idx_y()
    while item < nitems:
        it = tk.gmem.load("u32", tk.ops.mad_wide_u32(M_ITEMS + item, 4, meta))
        e = it & 0xFFFF
        g0 = (it >> 16) * 8
        count = tk.gmem.load("u32", tk.ops.mad_wide_u32(M_CNT + e, 4, meta))
        lbase = (
            M_LST + tk.gmem.load("u32", tk.ops.mad_wide_u32(M_OFF + e, 4, meta)) + g0
        )
        nv = count - g0
        if tid < 8:
            pv = tk.gmem.load(
                "u32",
                tk.ops.mad_wide_u32(
                    lbase + tk.ops.select(tid < nv, tid, tid - tid), 4, meta
                ),
            )
            tk.shared.store(tk.shared.vector_addr(lst, tid), pv, dtype="u32")
        tk.sync.sync_threads()
        wd0 = (e * 128) * 8192 + 128 * nt + 4 * lane
        sb0 = (e * 16) * 4096 + 64 * nt + 8 * (lane >> 2)

        def issue(i, so):
            kt0 = 2 * i
            tk.cp_async.load(
                rw + so, tk.ops.mad_wide_u32(wd0 + kt0 * 8192, 4, w2), bytes_=16
            )
            tk.cp_async.load(
                rw + (so + 512),
                tk.ops.mad_wide_u32(wd0 + kt0 * 8192 + 8192, 4, w2),
                bytes_=16,
            )

        def issue2(gp, rel, so):
            # stage (group base + rel) from the group's base pointer with immediate offsets
            tk.cp_async.load(
                rw, gp, bytes_=16, destination_offset=so, source_offset=rel * 65536
            )
            tk.cp_async.load(
                rw,
                gp,
                bytes_=16,
                destination_offset=so + 512,
                source_offset=rel * 65536 + 32768,
            )

        if DFLOW:
            tk.gmem.wait(
                tk.ops.mad_wide_u32(M_DONE + e, 4, meta),
                ((count + 7) >> 3) << 4,
                dtype="u32",
                comparison="ge",
                order="acquire",
                scope="gpu",
                backoff=tk.gmem.Backoff(256, 1024),
            )
        else:
            tk.pdl.wait()
        q = tid
        while q < 2 * 8 * 64:
            sl = q >> 9
            tok = (q >> 6) & 7
            part = q & 63
            pair = tk.shared.load("u32", tk.shared.vector_addr(lst, tok))
            tk.cp_async.load(
                abuf.smem_u32 + sl * ASLOT + tok * AROW + part * 16,
                tk.ops.mad_wide_u32(pair * INTER + sl * 512 + part * 8, 2, act),
                bytes_=16,
            )
            q = q + DTHREADS
        tk.cp_async.commit_group()
        gp0 = tk.ops.mad_wide_u32(wd0, 4, w2)
        for i in range(DNS - 1):
            issue2(gp0, i, i * DSTAGE)
            tk.cp_async.commit_group()
        tk.cp_async.wait_group(DNS - 1)
        tk.sync.sync_threads()
        acc = [tk.ops.zero_f32() for _ in range(16)]
        acck = [tk.ops.zero_f32() for _ in range(16)]
        corr = [tk.ops.zero_f32() for _ in range(4)]
        sc = (
            tk.gmem.load("u32", tk.ops.mad_wide_u32(sb0, 2, s2), width=4),
            tk.gmem.load("u32", tk.ops.mad_wide_u32(sb0 + 4096, 2, s2), width=4),
        )
        kk = tid - tid
        while kk < 8:
            if (kk & 1) == 0:
                if kk >= 2:
                    tk.cp_async.wait_group(DNS - 2)
                    tk.sync.sync_threads()
                    if kk < 6:
                        qd = (kk >> 1) + 1
                        q = tid
                        while q < 8 * 64:
                            tok = q >> 6
                            part = q & 63
                            pair = tk.shared.load(
                                "u32", tk.shared.vector_addr(lst, tok)
                            )
                            tk.cp_async.load(
                                abuf.smem_u32
                                + (qd & 1) * ASLOT
                                + tok * AROW
                                + part * 16,
                                tk.ops.mad_wide_u32(
                                    pair * INTER + qd * 512 + part * 8, 2, act
                                ),
                                bytes_=16,
                            )
                            q = q + DTHREADS
                        tk.cp_async.commit_group()
            rbk = rbm + ((kk >> 1) & 1) * ASLOT + (kk & 1) * 512
            gpk = tk.ops.mad_wide_u32(wd0 + kk * 131072, 4, w2)
            kn = tk.ops.select(kk < 7, kk + 1, kk)
            sn = (
                tk.gmem.load(
                    "u32", tk.ops.mad_wide_u32(sb0 + kn * 8192, 2, s2), width=4
                ),
                tk.gmem.load(
                    "u32", tk.ops.mad_wide_u32(sb0 + kn * 8192 + 4096, 2, s2), width=4
                ),
            )
            for p in range(8):
                tk.cp_async.wait_group(DNS - 2)
                so = (p % DNS) * DSTAGE
                wws = (
                    tk.shared.load("u32", rw + so, width=4),
                    tk.shared.load("u32", rw + (so + 512), width=4),
                )
                bs = tk.shared.load_matrix(rbk + p * 64, count=4)
                if p == 0:
                    issue2(gpk, p + DNS - 1, ((p + DNS - 1) % DNS) * DSTAGE)
                else:
                    if kk < 7:
                        issue2(gpk, p + DNS - 1, ((p + DNS - 1) % DNS) * DSTAGE)
                tk.cp_async.commit_group()
                for hh in range(2):
                    wd = wws[hh]
                    b = (bs[2 * hh], bs[2 * hh + 1])
                    for j in range(4):
                        a = _deqh128(wd[j])
                        o = 4 * j
                        d = tuple(
                            tk.warp.mma_m16n8k16(
                                a,
                                b,
                                (acck[o], acck[o + 1], acck[o + 2], acck[o + 3]),
                                dtype="f16",
                            )
                        )
                        acck[o] = d[0]
                        acck[o + 1] = d[1]
                        acck[o + 2] = d[2]
                        acck[o + 3] = d[3]
                    d = tuple(
                        tk.warp.mma_m16n8k16(
                            (clo, clo, chi, chi),
                            b,
                            (corr[0], corr[1], corr[2], corr[3]),
                            dtype="f16",
                        )
                    )
                    corr = [d[0], d[1], d[2], d[3]]
                if p % 4 == 3:
                    scw = sc[p // 4]
                    for j in range(4):
                        slo = tk.ops.bitcast(scw[j] << 16, "f32")
                        shi = tk.ops.bitcast(scw[j] & 0xFFFF0000, "f32")
                        acc[4 * j] = acc[4 * j] + slo * (acck[4 * j] - corr[0])
                        acc[4 * j + 1] = acc[4 * j + 1] + slo * (
                            acck[4 * j + 1] - corr[1]
                        )
                        acc[4 * j + 2] = acc[4 * j + 2] + shi * (
                            acck[4 * j + 2] - corr[0]
                        )
                        acc[4 * j + 3] = acc[4 * j + 3] + shi * (
                            acck[4 * j + 3] - corr[1]
                        )
                    acck = [tk.ops.zero_f32() for _ in range(16)]
                    corr = [tk.ops.zero_f32() for _ in range(4)]
            sc = sn
            kk = kk + 1
        if ARR:
            tk.pdl.arrive()
        tk.cp_async.wait_all()
        if FSUM:
            # fused top-8 sum: pair columns (n, n+1) across lanes L / L^4, then red.add.bf16x2 into out
            odd = ((lane >> 2) & 1) == 1
            s0 = 2 * (lane & 3)
            pr0 = tk.shared.load("u32", tk.shared.vector_addr(lst, s0))
            pr1 = tk.shared.load("u32", tk.shared.vector_addr(lst, s0 + 1))
            wt0 = tk.gmem.load("f32", tk.ops.mad_wide_u32(pr0, 4, topw))
            wt1 = tk.gmem.load("f32", tk.ops.mad_wide_u32(pr1, 4, topw))
            sm = tk.ops.select(odd, s0 + 1, s0)
            prm = tk.ops.select(odd, pr1, pr0)
            for j in range(4):
                for rr in range(2):
                    n = 64 * nt + 16 * j + (lane >> 2) + 8 * rr
                    v0 = tk.ops.convert(
                        tk.ops.convert(acc[4 * j + 2 * rr] * wt0, dtype="bf16"),
                        dtype="f32",
                    )
                    v1 = tk.ops.convert(
                        tk.ops.convert(acc[4 * j + 2 * rr + 1] * wt1, dtype="bf16"),
                        dtype="f32",
                    )
                    r = tk.warp.shuffle_xor(tk.ops.select(odd, v0, v1), 4)
                    lo = tk.ops.select(odd, r, v0)
                    hi = tk.ops.select(odd, v1, r)
                    if sm < nv:
                        col = tk.ops.select(odd, n - 1, n)
                        tk.gmem.reduce(
                            tk.ops.mad_wide_u32((prm >> 3) * HIDDEN + col, 2, y),
                            tk.ops.pack((lo, hi), dtype="bf16"),
                            dtype="bf16x2",
                            order="relaxed",
                            scope="gpu",
                        )
        else:
            for j in range(4):
                for rr in range(2):
                    n = 64 * nt + 16 * j + (lane >> 2) + 8 * rr
                    for h in range(2):
                        s = 2 * (lane & 3) + h
                        if s < nv:
                            pr = tk.shared.load("u32", tk.shared.vector_addr(lst, s))
                            wt = tk.gmem.load("f32", tk.ops.mad_wide_u32(pr, 4, topw))
                            v = acc[4 * j + 2 * rr + h]
                            tk.gmem.store(
                                tk.ops.mad_wide_u32(pr * HIDDEN + n, 2, y),
                                tk.ops.convert(v * wt, dtype="bf16"),
                                dtype="bf16",
                            )
        tk.sync.sync_threads()
        item = item + YB


@tk.kernel(reqntid=(512, 1, 1))
def sum_kernel(y, ids, out, m):
    tid = tk.arch.thread_idx_x()
    t = tk.arch.block_idx_x()
    tk.pdl.wait()
    while t < m:
        accs = [tk.ops.zero_f32() for _ in range(8)]
        for j in range(TOPK):
            p = t * TOPK + j
            eid = tk.gmem.load("u32", tk.ops.mad_wide_u32(p, 4, ids))
            if tk.ops.lt(eid, E, dtype="u32"):
                words = tk.gmem.load(
                    "u32", tk.ops.mad_wide_u32(p * HIDDEN + tid * 8, 2, y), width=4
                )
                for q in range(4):
                    lo, hi = tk.ops.unpack(words[q], dtype="bf16x2")
                    accs[2 * q] = accs[2 * q] + lo
                    accs[2 * q + 1] = accs[2 * q + 1] + hi
        packed = tuple(
            tk.ops.pack((accs[2 * q], accs[2 * q + 1]), dtype="bf16") for q in range(4)
        )
        tk.gmem.store(
            tk.ops.mad_wide_u32(t * HIDDEN + tid * 8, 2, out), packed, dtype="u32"
        )
        t = t + SUM_CTAS


PST = 5120  # bytes per warp pair per stage: W0 2048 | W1 2048 | X0 512 | X1 512
GCMP = True  # gateup2 grid compacted: one 16-CTA slot per 8-token pass
GNS = 4  # ring stages per warp pair (fixed: slots are compile-time)
PRING = GNS * PST
_pring_spec = tk.sv("u32", 4 * PRING // 4)


@tk.inline
def _pair_sync(p):
    if p == 0:
        tk.sync.sync_barrier(1, 64)
    if p == 1:
        tk.sync.sync_barrier(2, 64)
    if p == 2:
        tk.sync.sync_barrier(3, 64)
    if p == 3:
        tk.sync.sync_barrier(4, 64)


@tk.kernel(reqntid=(THREADS, 1, 1), min_blocks_per_sm=2)
def gateup2_kernel(x, w1, s1, meta, act, xt):
    # 16-token items; warps (p, h) = (warp & 3, warp >> 2): pair p covers K rows [1024p, 1024p + 1024).
    # Hot item (> 8 tokens): the pair splits one chunk's weight stream, half h takes tokens 8h..8h+7.
    # Normal item (<= 8 tokens): half h takes chunk 2c+h, the pair shares one x stream.
    tid = tk.arch.thread_idx_x()
    lane = tid & 31
    warp = tid >> 5
    h = warp >> 2
    p = warp & 3
    c = tk.arch.block_idx_x()
    it = tk.arch.block_idx_y()
    tk.pdl.wait()
    if DFLOW:
        tk.pdl.arrive()
    if GCMP:
        nit = tk.gmem.load("u32", tk.ops.mad_wide_u32(M_NIT, 4, meta))
    else:
        nit = tk.gmem.load("u32", tk.ops.mad_wide_u32(M_NIT16, 4, meta))
    zero = tid - tid
    if it < nit:
        if GCMP:
            item = tk.gmem.load("u32", tk.ops.mad_wide_u32(M_ITEMS + it, 4, meta))
            e = item & 0xFFFF
            kp = item >> 16
            g0 = (kp >> 1) << 4
            c = c + ((kp & 1) << 4)
        else:
            item = tk.gmem.load("u32", tk.ops.mad_wide_u32(M_ITEMS16 + it, 4, meta))
            e = item & 0xFFFF
            g0 = (item >> 16) << 4
        ce = tk.gmem.load("u32", tk.ops.mad_wide_u32(M_CNT + e, 4, meta))
        lbase = (
            M_LST + tk.gmem.load("u32", tk.ops.mad_wide_u32(M_OFF + e, 4, meta)) + g0
        )
        ctot = tk.ops.minimum(ce - g0, 16, dtype="u32")
        wm = tk.ops.select(ctot > 8, zero + 1, zero)
        live = tk.ops.select(c < 16, zero + 1, wm)
        if live == 1:
            alloc = tk.shared_allocator()
            ring = alloc.allocate(_pring_spec)
            accs = alloc.allocate(_acc_spec)
            cnt = alloc.allocate(_cnt_spec)
            if tid == 0:
                tk.shared.store(
                    tk.shared.vector_addr(cnt, 1),
                    tk.ops.constant_i32(0x000F000F),
                    dtype="u32",
                )
                tk.shared.store(
                    tk.shared.vector_addr(cnt, 2),
                    tk.ops.constant_i32(0x00F000F0),
                    dtype="u32",
                )
            ab = accs.smem_u32 + warp * 4096 + lane * 16
            for j in range(8):
                tk.shared.store(
                    ab + j * 512,
                    (
                        tk.ops.zero_f32(),
                        tk.ops.zero_f32(),
                        tk.ops.zero_f32(),
                        tk.ops.zero_f32(),
                    ),
                    dtype="f32",
                )
            tk.sync.sync_threads()
            mk = tk.shared.load("u32", tk.shared.vector_addr(cnt, 1))
            mk2 = tk.shared.load("u32", tk.shared.vector_addr(cnt, 2))
            clo = tk.ops.constant_i32(0x64086408)
            chi = tk.ops.constant_i32(0x64806480)
            chunk = tk.ops.select(wm == 1, c, 2 * c + h)
            toklo = wm * 8 * h
            cnth = tk.ops.select(
                wm == 1, tk.ops.select(h == 0, zero + 8, ctot - 8), ctot
            )
            wro = tk.ops.select(wm == 1, zero, h * 2048)
            xro = tk.ops.select(wm == 1, 4096 + h * 512, zero + 4096)
            ld0 = tk.ops.select(
                wm == 1, tk.ops.select(h == 0, zero + 1, zero), zero + 1
            )
            ld1 = tk.ops.select(
                wm == 1, tk.ops.select(h == 1, zero + 1, zero), zero + 1
            )
            xok = tk.ops.select(
                wm == 1, zero + 1, tk.ops.select((lane >> 4) == h, zero + 1, zero)
            )
            pb = ring.smem_u32 + p * PRING
            rwr = pb + wro + lane * 16
            rwd = pb + wro + lane * 16
            rxd = pb + xro + lane * 16
            rl = pb + xro + ((lane >> 3) & 1) * 128 + (lane & 7) * 16
            wg0 = (e * 256 + p * 64) * 8192 + 128 * chunk + 4 * lane
            slot = toklo + tk.ops.minimum(lane & 7, cnth - 1, dtype="u32")
            pair = tk.gmem.load("u32", tk.ops.mad_wide_u32(lbase + slot, 4, meta))
            token = pair >> 3
            xrow = token * HIDDEN + p * 1024 + (lane >> 4) * 16 + ((lane >> 3) & 1) * 8
            tc0 = toklo + tk.ops.minimum(2 * (lane & 3), cnth - 1, dtype="u32")
            tc1 = toklo + tk.ops.minimum(2 * (lane & 3) + 1, cnth - 1, dtype="u32")
            xt0 = (
                tk.gmem.load("u32", tk.ops.mad_wide_u32(lbase + tc0, 4, meta)) >> 3
            ) * 32 + p * 8
            xt1 = (
                tk.gmem.load("u32", tk.ops.mad_wide_u32(lbase + tc1, 4, meta)) >> 3
            ) * 32 + p * 8

            def issue(gw, gx, rel):
                # stage (group base + rel): immediate source offsets from the group's base pointers
                so = (rel % 4) * PST
                sw = rel * 65536
                if ld0 == 1:
                    tk.cp_async.load(
                        rwd, gw, bytes_=16, destination_offset=so, source_offset=sw
                    )
                    tk.cp_async.load(
                        rwd,
                        gw,
                        bytes_=16,
                        destination_offset=so + 512,
                        source_offset=sw + 16384,
                    )
                if ld1 == 1:
                    tk.cp_async.load(
                        rwd,
                        gw,
                        bytes_=16,
                        destination_offset=so + 1024,
                        source_offset=sw + 32768,
                    )
                    tk.cp_async.load(
                        rwd,
                        gw,
                        bytes_=16,
                        destination_offset=so + 1536,
                        source_offset=sw + 49152,
                    )
                if xok == 1:
                    tk.cp_async.load(
                        rxd,
                        gx,
                        bytes_=16,
                        destination_offset=so,
                        source_offset=rel * 64,
                    )

            def load_scales(gi):
                sidx = (e * 32 + p * 8 + gi) * 4096 + 64 * chunk + 8 * (lane >> 2)
                return (
                    tk.gmem.load("u32", tk.ops.mad_wide_u32(sidx, 2, s1), width=4),
                    tk.gmem.load(
                        "u32", tk.ops.mad_wide_u32(sidx + 2048, 2, s1), width=4
                    ),
                    tk.gmem.load("f32", tk.ops.mad_wide_u32(xt0 + gi, 4, xt)),
                    tk.gmem.load("f32", tk.ops.mad_wide_u32(xt1 + gi, 4, xt)),
                )

            gw = tk.ops.mad_wide_u32(wg0, 4, w1)
            gx = tk.ops.mad_wide_u32(xrow, 2, x)
            for st in range(3):
                issue(gw, gx, st)
                tk.cp_async.commit_group()
            nxt = load_scales(zero)
            gi = zero
            while gi < 8:
                sg, su, xta, xtb = nxt
                nxt = load_scales(tk.ops.minimum(gi + 1, 7, dtype="u32"))
                gw = tk.ops.mad_wide_u32(wg0 + gi * 65536, 4, w1)
                gx = tk.ops.mad_wide_u32(xrow + gi * 128, 2, x)
                qg = [tk.ops.zero_f32() for _ in range(16)]
                qu = [tk.ops.zero_f32() for _ in range(16)]
                xs = (
                    [xta, xtb, xta, xtb]
                    if CTAB
                    else [tk.ops.zero_f32() for _ in range(4)]
                )
                for t2 in range(4):
                    so = t2 * PST
                    tk.cp_async.wait_group(2)
                    _pair_sync(p)
                    wl = [
                        (
                            tk.shared.load("u32", rwr + (so + sub * 1024), width=4),
                            tk.shared.load(
                                "u32", rwr + (so + sub * 1024 + 512), width=4
                            ),
                        )
                        for sub in range(2)
                    ]
                    xl = [
                        tk.shared.load_matrix(rl + (so + sub * 256), count=2)
                        for sub in range(2)
                    ]
                    if t2 == 0:
                        issue(gw, gx, 3)
                    else:
                        if gi < 7:
                            issue(gw, gx, t2 + 3)
                    tk.cp_async.commit_group()
                    for sub in range(2):
                        wg, wu = wl[sub]
                        xb = (xl[sub][0], xl[sub][1])
                        if not CTAB:
                            d = tuple(
                                tk.warp.mma_m16n8k16(
                                    (clo, clo, chi, chi),
                                    xb,
                                    (xs[0], xs[1], xs[2], xs[3]),
                                    dtype="f16",
                                )
                            )
                            xs = [d[0], d[1], d[2], d[3]]
                        for j in range(4):
                            ag = _deqh(wg[j], mk, mk2)
                            d = tuple(
                                tk.warp.mma_m16n8k16(
                                    ag,
                                    xb,
                                    (
                                        qg[4 * j],
                                        qg[4 * j + 1],
                                        qg[4 * j + 2],
                                        qg[4 * j + 3],
                                    ),
                                    dtype="f16",
                                )
                            )
                            qg[4 * j] = d[0]
                            qg[4 * j + 1] = d[1]
                            qg[4 * j + 2] = d[2]
                            qg[4 * j + 3] = d[3]
                            au = _deqh(wu[j], mk, mk2)
                            d = tuple(
                                tk.warp.mma_m16n8k16(
                                    au,
                                    xb,
                                    (
                                        qu[4 * j],
                                        qu[4 * j + 1],
                                        qu[4 * j + 2],
                                        qu[4 * j + 3],
                                    ),
                                    dtype="f16",
                                )
                            )
                            qu[4 * j] = d[0]
                            qu[4 * j + 1] = d[1]
                            qu[4 * j + 2] = d[2]
                            qu[4 * j + 3] = d[3]
                for j in range(4):
                    glo = tk.ops.bitcast(sg[j] << 16, "f32")
                    ghi = tk.ops.bitcast(sg[j] & 0xFFFF0000, "f32")
                    ulo = tk.ops.bitcast(su[j] << 16, "f32")
                    uhi = tk.ops.bitcast(su[j] & 0xFFFF0000, "f32")
                    og = tk.shared.load("f32", ab + j * 512, width=4)
                    ou = tk.shared.load("f32", ab + (j + 4) * 512, width=4)
                    ng = [
                        og[q] + (glo if q < 2 else ghi) * (qg[4 * j + q] - xs[q])
                        for q in range(4)
                    ]
                    nu = [
                        ou[q] + (ulo if q < 2 else uhi) * (qu[4 * j + q] - xs[q])
                        for q in range(4)
                    ]
                    tk.shared.store(ab + j * 512, tuple(ng), dtype="f32")
                    tk.shared.store(ab + (j + 4) * 512, tuple(nu), dtype="f32")
                gi = gi + 1
            tk.cp_async.wait_all()
            tk.sync.sync_threads()
            eh = warp >> 2
            j = warp & 3
            chunk_e = tk.ops.select(wm == 1, c, 2 * c + eh)
            tok_e = wm * 8 * eh
            cnt_e = tk.ops.select(
                wm == 1, tk.ops.select(eh == 0, zero + 8, ctot - 8), ctot
            )
            for rr in range(2):
                n = 64 * chunk_e + 16 * j + (lane >> 2) + 8 * rr
                for hh in range(2):
                    q = 2 * rr + hh
                    gs = tk.ops.zero_f32()
                    us = tk.ops.zero_f32()
                    for pp in range(4):
                        base = accs.smem_u32 + (eh * 4 + pp) * 4096 + lane * 16 + q * 4
                        gs = gs + tk.shared.load("f32", base + j * 512)
                        us = us + tk.shared.load("f32", base + (j + 4) * 512)
                    gb = tk.ops.convert(tk.ops.convert(gs, dtype="bf16"), dtype="f32")
                    ub = tk.ops.convert(tk.ops.convert(us, dtype="bf16"), dtype="f32")
                    gb = tk.ops.minimum(gb, LIMIT)
                    ub = tk.ops.clamp(ub, -LIMIT, LIMIT)
                    sig = tk.ops.rcp(1.0 + tk.ops.exp2(gb * (-LOG2E)))
                    out = gb * sig * ub
                    s = 2 * (lane & 3) + hh
                    if s < cnt_e:
                        pr = tk.gmem.load(
                            "u32", tk.ops.mad_wide_u32(lbase + tok_e + s, 4, meta)
                        )
                        ob = tk.ops.convert(
                            tk.ops.convert(out, dtype="bf16"), dtype="f32"
                        ) * (0.0625 if rr == 1 else 1.0)
                        tk.gmem.store(
                            tk.ops.mad_wide_u32(pr * INTER + n, 2, act),
                            tk.ops.convert(ob, dtype="f16"),
                            dtype="f16",
                        )
            if DFLOW:
                tk.sync.sync_threads()
                if tid == 0:
                    tk.sync.fence_release_gpu()
                    tk.gmem.reduce(
                        tk.ops.mad_wide_u32(M_DONE + e, 4, meta),
                        zero + 1,
                        dtype="u32",
                        order="release",
                        scope="gpu",
                    )


@tk.kernel(reqntid=(512, 1, 1))
def sum_kernel_unused(y, ids, out, m):
    tid = tk.arch.thread_idx_x()
    t = tk.arch.block_idx_x()
    tk.pdl.wait()
    while t < m:
        accs = [tk.ops.zero_f32() for _ in range(8)]
        for j in range(TOPK):
            p = t * TOPK + j
            eid = tk.gmem.load("u32", tk.ops.mad_wide_u32(p, 4, ids))
            if tk.ops.lt(eid, E, dtype="u32"):
                words = tk.gmem.load(
                    "u32", tk.ops.mad_wide_u32(p * HIDDEN + tid * 8, 2, y), width=4
                )
                for q in range(4):
                    lo, hi = tk.ops.unpack(words[q], dtype="bf16x2")
                    accs[2 * q] = accs[2 * q] + lo
                    accs[2 * q + 1] = accs[2 * q + 1] + hi
        packed = tuple(
            tk.ops.pack((accs[2 * q], accs[2 * q + 1]), dtype="bf16") for q in range(4)
        )
        tk.gmem.store(
            tk.ops.mad_wide_u32(t * HIDDEN + tid * 8, 2, out), packed, dtype="u32"
        )
        t = t + SUM_CTAS


# ---------------------------------------------------------------------------------------------
# Large-m path (m > DECODE_MAX): tcgen05 grouped GEMMs. Weights are the M=128 operand, decoded
# once per (expert, column tile, chunk of up to BN tokens) into swizzled shared memory; the
# chunk's tokens are the N=BN operand, gathered with cp.async.
# ---------------------------------------------------------------------------------------------
BN = 256
BKS = 64
BSTG = 3
BCTAS = 148
B_DQW = 8  # dequant + epilogue warps
B_XW = 4  # token loader warps
B_MMAW = B_DQW + B_XW
B_THREADS = (B_MMAW + 1) * 32
B_A = tk.st("bf16", 128, BKS, swizzle_bytes=128)
B_B = tk.st("bf16", BN, BKS, swizzle_bytes=128)
B_ACC = tk.tt("f32", 128, BN)
B_MMA = tk.mma_descriptor(
    d=B_ACC,
    a=B_A,
    b=B_B,
    m=128,
    n=BN,
    ab_dtype=tk.BF16,
    d_dtype=tk.F32,
    cta_group=1,
    trans_b=False,
)
BPD = 4
B_SMEM = BSTG * (2 * B_A.byte_size + B_B.byte_size) + 1024
B_FRAG = tk.rt("f32", 32, 32)
B_SUBN = (128, 64)
B_BS = {n: tk.st("bf16", n, BKS, swizzle_bytes=128) for n in B_SUBN}
B_ACCS = {n: tk.tt("f32", 128, n) for n in B_SUBN}
B_MMAS = {
    n: tk.mma_descriptor(
        d=B_ACCS[n],
        a=B_A,
        b=B_BS[n],
        m=128,
        n=n,
        ab_dtype=tk.BF16,
        d_dtype=tk.F32,
        cta_group=1,
        trans_b=False,
    )
    for n in B_SUBN
}
B_TMEM_SLOT = tk.sv("u32", 16)
# routing table for the large path (u32 words in the free half of workspace2)
BM_CNT, BM_OFF, BM_NCH, BM_CH = 0, 288, 576, 640
BM_LST = 1280
BCH_SHIFT = 8  # log2(BN)
BPREP_T = 1024


@tk.kernel(reqntid=(BPREP_T, 1, 1))
def bprep_kernel(ids, meta, npairs):
    tid = tk.arch.thread_idx_x()
    lane = tid & 31
    warp = tid >> 5
    alloc = tk.shared_allocator()
    cnt = alloc.allocate(_pc_spec)
    fill = alloc.allocate(_pc_spec)
    offs = alloc.allocate(_pc_spec)
    wt = alloc.allocate(_pw_spec)
    if tid < E:
        tk.shared.store(tk.shared.vector_addr(cnt, tid), tid - tid, dtype="u32")
        tk.shared.store(tk.shared.vector_addr(fill, tid), tid - tid, dtype="u32")
    tk.sync.sync_threads()
    p = tid
    while p < npairs:
        v = tk.gmem.load("u32", tk.ops.mad_wide_u32(p, 4, ids))
        if tk.ops.lt(v, E, dtype="u32"):
            tk.shared.atomic(tk.shared.vector_addr(cnt, v), 1, dtype="u32")
        p = p + BPREP_T
    tk.sync.sync_threads()
    te = tk.ops.select(tid < E, tid, tid - tid)
    c = tk.ops.select(
        tid < E, tk.shared.load("u32", tk.shared.vector_addr(cnt, te)), tid - tid
    )
    npass = (c + (BN - 1)) >> BCH_SHIFT
    ic = _wscan(c, lane)
    ip = _wscan(npass, lane)
    if lane == 31:
        if warp < 16:
            tk.shared.store(tk.shared.vector_addr(wt, warp), ic, dtype="u32")
            tk.shared.store(tk.shared.vector_addr(wt, 16 + warp), ip, dtype="u32")
    tk.sync.sync_threads()
    if tid < E:
        oc = ic - c
        op = ip - npass
        w = tid - tid
        while w < warp:
            oc = oc + tk.shared.load("u32", tk.shared.vector_addr(wt, w))
            op = op + tk.shared.load("u32", tk.shared.vector_addr(wt, 16 + w))
            w = w + 1
        tk.shared.store(tk.shared.vector_addr(offs, tid), oc, dtype="u32")
        tk.gmem.store(tk.ops.mad_wide_u32(BM_CNT + tid, 4, meta), c, dtype="u32")
        tk.gmem.store(tk.ops.mad_wide_u32(BM_OFF + tid, 4, meta), oc, dtype="u32")
        k = tid - tid
        while k < npass:
            tk.gmem.store(
                tk.ops.mad_wide_u32(BM_CH + op + k, 4, meta),
                tid | (k << 16),
                dtype="u32",
            )
            k = k + 1
        if tid == E - 1:
            tk.gmem.store(tk.ops.mad_wide_u32(BM_NCH, 4, meta), op + npass, dtype="u32")
    tk.sync.sync_threads()
    p = tid
    while p < npairs:
        v = tk.gmem.load("u32", tk.ops.mad_wide_u32(p, 4, ids))
        if tk.ops.lt(v, E, dtype="u32"):
            slot = tk.shared.atomic(tk.shared.vector_addr(fill, v), 1, dtype="u32")
            o = tk.shared.load("u32", tk.shared.vector_addr(offs, v))
            tk.gmem.store(
                tk.ops.mad_wide_u32(BM_LST + o + slot, 4, meta), p, dtype="u32"
            )
        p = p + BPREP_T


ABL = ""  # ablation switches (timing experiments only)


def _build_big(kind):
    gu = kind == "gateup"
    KS = HIDDEN // BKS if gu else INTER // BKS  # k-steps (64 / 32)
    KT_ALL = (
        HIDDEN // 16 if gu else INTER // 16
    )  # Marlin k16 tiles per expert (256 / 128)
    NG = HIDDEN // 128 if gu else INTER // 128  # scale groups (32 / 16)
    NTILES = 16
    KROW = HIDDEN if gu else INTER  # elements per B-operand row

    @tk.inline
    def task_info(meta, task):
        ch = task >> 4
        jt = task & 15
        item = tk.gmem.load("u32", tk.ops.mad_wide_u32(BM_CH + ch, 4, meta))
        e = item & 0xFFFF
        c0 = (item >> 16) << BCH_SHIFT
        ce = tk.gmem.load("u32", tk.ops.mad_wide_u32(BM_CNT + e, 4, meta))
        slot0 = tk.gmem.load("u32", tk.ops.mad_wide_u32(BM_OFF + e, 4, meta)) + c0
        count = tk.ops.minimum(ce - c0, BN, dtype="u32")
        return (e, jt, slot0, count)

    @tk.kernel(reqntid=(B_THREADS, 1, 1), min_blocks_per_sm=1)
    def kernel(xs, w, s, meta, topw, out):
        allocator = tk.dynamic_shared_allocator(B_SMEM, alignment=1024)
        ring = allocator.stages(BSTG, A0=B_A, A1=B_A, B=B_B)
        tmem_slot = allocator.allocate(B_TMEM_SLOT)
        tmem_ready = allocator.mbarrier()
        full = allocator.mbarrier_array(BSTG)
        empty = allocator.mbarrier_array(BSTG)
        acc_full = allocator.mbarrier()
        acc_empty = allocator.mbarrier()
        tid = tk.arch.thread_idx_x()
        warp = tk.uniform.warp_id()
        lane = tk.arch.lane_id()
        cta = tk.arch.block_idx_x()
        if warp == B_MMAW:
            if tk.arch.elect_leader():
                tmem_ready.init(1)
                acc_full.init(1)
                acc_empty.init(B_DQW)
            full.init(B_DQW + 32 * B_XW)
            empty.init(1)
            tk.mbarrier.init_fence()
        tk.sync.sync_threads()
        if warp == B_MMAW:
            arena = tk.tensor_allocator(cta_group=1, cols=512)
            arena.provision(tmem_slot.smem_u32)
            if tk.arch.elect_leader():
                tmem_ready.arrive()
        tk.pdl.wait()
        ntasks = tk.gmem.load("u32", tk.ops.mad_wide_u32(BM_NCH, 4, meta)) * NTILES
        if warp < B_DQW:
            # ---- weight dequant producers, then epilogue ----
            jj = lane & 7
            uh = (lane >> 3) & 1
            ntl = (lane >> 4) & 1
            ktl = warp & 3
            gsel = warp >> 2
            tmem_ready.wait()
            base = tk.shared.load("u32", tmem_slot.smem_u32)
            regions = tk.tensor_allocator(base, cta_group=1, cols=512).stages(2, B_ACC)
            quad = warp & 3
            half = warp >> 2
            c136 = tk.ops.bitcast(tk.ops.constant_i32(0x43084308), "bf16x2")
            it = tid - tid
            tcount = tid - tid
            task = cta
            while task < ntasks:
                e, jt, slot0, count = task_info(meta, task)
                if gu:
                    ntg = tk.ops.select(gsel == 0, 2 * jt, 32 + 2 * jt) + ntl
                else:
                    ntg = 4 * jt + 2 * gsel + ntl
                wbase = (e * KT_ALL + ktl) * 8192 + 128 * ntg + 16 * jj + 8 * uh
                sbase = e * NG * 4096 + 64 * ntg + 8 * jj

                def ldw(kq):
                    if "nold" in ABL:
                        return [kq + i for i in range(12)]
                    wp = tk.ops.mad_wide_u32(wbase + kq * (4 * 8192), 4, w)
                    vals = []
                    for q in range(2):
                        vals.extend(
                            tk.gmem.load(
                                "u32",
                                wp,
                                width=4,
                                byte_offset=16 * q,
                                cache=tk.gmem.CachePolicy.STREAMING,
                            )
                        )
                    vals.extend(
                        tk.gmem.load(
                            "u32",
                            tk.ops.mad_wide_u32(sbase + (kq >> 1) * 4096, 2, s),
                            width=4,
                        )
                    )
                    return vals

                pend = [ldw(tid - tid + i) for i in range(BPD)]
                for kb in tk.range(KS // BPD, kind="dynamic", unroll=1):
                    for jp in range(BPD):
                        k = kb * BPD + jp
                        cur = pend[jp]
                        pend[jp] = ldw(tk.ops.minimum(k + BPD, KS - 1, dtype="u32"))
                        words = cur[:8]
                        sc = cur[8:]
                        stage = it % BSTG
                        use = it // BSTG
                        if "noempty" not in ABL:
                            if it >= BSTG:
                                empty.at(stage, phase=(use - 1) & 1).wait()
                        tsel = tk.ops.select(
                            gsel == 0, ring[stage].A0.smem_u32, ring[stage].A1.smem_u32
                        )
                        for wq in range(4):
                            slo, shi = _spl(sc[wq])
                            for d in range(2):
                                sv = slo if d == 0 else shi
                                nl = 64 * ntl + jj + 16 * wq + 8 * d
                                for h in range(2):
                                    sh = 8 * d + 4 * h
                                    vals = []
                                    for tt in range(2):
                                        wd = words[4 * tt + wq]
                                        v = (
                                            ((wd >> sh) if sh else wd) & 0x000F000F
                                        ) | 0x43004300
                                        if "nodq" not in ABL:
                                            v = tk.ops.bitcast(
                                                tk.ops.mul(
                                                    tk.ops.sub(
                                                        tk.ops.bitcast(v, "bf16x2"),
                                                        c136,
                                                    ),
                                                    sv,
                                                ),
                                                "u32",
                                            )
                                        vals.append(v)
                                    ad = tk.shared.tile_addr(
                                        ring[stage].A0, nl, 16 * ktl + 8 * h + 4 * uh
                                    )
                                    ad = ad - ring[stage].A0.smem_u32 + tsel
                                    tk.shared.store(ad, tuple(vals), dtype="u32")
                        if "pfence" in ABL:
                            tk.sync.fence_async_shared()
                        tk.sync.sync_warp()
                        if tk.arch.elect_leader():
                            full.at(stage).arrive()
                        it = it + 1
                # epilogue: warps 0-3 take even 32-token blocks, warps 4-7 odd ones
                acc_full.with_phase(tcount & 1).wait()
                tk.sync.fence_after_thread_sync()
                nl = 32 * quad + lane
                for cc in range(BN // 32):
                    if half == (cc & 1):
                        f0 = tk.tmem.load(
                            B_FRAG, regions[0], col_offset=32 * cc, superlane=quad << 5
                        )
                        f1 = tk.tmem.load(
                            B_FRAG, regions[1], col_offset=32 * cc, superlane=quad << 5
                        )
                        tk.tmem.wait_load()
                        if cc >= BN // 32 - 2:
                            tk.sync.fence_before_thread_sync()
                            tk.sync.sync_warp()
                            if tk.arch.elect_leader():
                                acc_empty.arrive()
                        if not gu:
                            tl = tk.ops.minimum(32 * cc + lane, count - 1, dtype="u32")
                            prl = tk.gmem.load(
                                "u32", tk.ops.mad_wide_u32(BM_LST + slot0 + tl, 4, meta)
                            )
                            wtl = tk.gmem.load("f32", tk.ops.mad_wide_u32(prl, 4, topw))
                        for r in range(0 if "noepi" in ABL else 32):
                            tok = 32 * cc + r
                            if tok < count:
                                if gu:
                                    gb = tk.ops.convert(
                                        tk.ops.convert(f0.regs[r], dtype="bf16"),
                                        dtype="f32",
                                    )
                                    ub = tk.ops.convert(
                                        tk.ops.convert(f1.regs[r], dtype="bf16"),
                                        dtype="f32",
                                    )
                                    gb = tk.ops.minimum(gb, LIMIT)
                                    ub = tk.ops.clamp(ub, -LIMIT, LIMIT)
                                    if "sigm" not in ABL:
                                        hg = 0.5 * gb
                                        o = (hg + hg * tk.ops.tanh(hg)) * ub
                                    else:
                                        sig = tk.ops.rcp(
                                            1.0 + tk.ops.exp2(gb * (-LOG2E))
                                        )
                                        o = gb * sig * ub
                                    tk.gmem.store(
                                        tk.ops.mad_wide_u32(
                                            (slot0 + tok) * INTER + 128 * jt + nl,
                                            2,
                                            out,
                                        ),
                                        tk.ops.convert(o, dtype="bf16"),
                                        dtype="bf16",
                                    )
                                else:
                                    pr = tk.warp.shuffle_idx(prl, r)
                                    wt = tk.warp.shuffle_idx(wtl, r)
                                    ob = tk.ops.mad_wide_u32(
                                        pr * HIDDEN + 256 * jt + nl, 2, out
                                    )
                                    tk.gmem.store(
                                        ob,
                                        tk.ops.convert(f0.regs[r] * wt, dtype="bf16"),
                                        dtype="bf16",
                                    )
                                    tk.gmem.store(
                                        ob,
                                        tk.ops.convert(f1.regs[r] * wt, dtype="bf16"),
                                        dtype="bf16",
                                        byte_offset=256,
                                    )
                tcount = tcount + 1
                task = task + BCTAS
        elif warp < B_MMAW:
            # ---- token (B operand) loaders ----
            xt = tid - 32 * B_DQW
            it = tid - tid
            task = cta
            pend = tid - tid  # 1 when a stage's copies are outstanding
            pstage = tid - tid
            while task < ntasks:
                e, jt, slot0, count = task_info(meta, task)
                r0 = tk.ops.minimum(xt, count - 1, dtype="u32")
                r1 = tk.ops.minimum(xt + 128, count - 1, dtype="u32")
                if gu:
                    t0 = (
                        tk.gmem.load(
                            "u32", tk.ops.mad_wide_u32(BM_LST + slot0 + r0, 4, meta)
                        )
                        >> 3
                    )
                    t1 = (
                        tk.gmem.load(
                            "u32", tk.ops.mad_wide_u32(BM_LST + slot0 + r1, 4, meta)
                        )
                        >> 3
                    )
                else:
                    t0 = slot0 + r0
                    t1 = slot0 + r1
                p0 = tk.ops.mad_wide_u32(t0 * KROW, 2, xs)
                p1 = tk.ops.mad_wide_u32(t1 * KROW, 2, xs)
                for k in tk.range(KS, kind="dynamic", unroll=1):
                    stage = it % BSTG
                    use = it // BSTG
                    if it >= BSTG:
                        empty.at(stage, phase=(use - 1) & 1).wait()
                    q0 = tk.ops.mad_wide_u32(k, 128, p0)
                    q1 = tk.ops.mad_wide_u32(k, 128, p1)
                    if xt < count:
                        for c in range(0 if "nox" in ABL else 8):
                            tk.cp_async.load(
                                tk.shared.tile_addr(ring[stage].B, xt, 8 * c),
                                q0,
                                bytes_=16,
                                source_offset=16 * c,
                            )
                    if xt + 128 < count:
                        for c in range(0 if "nox" in ABL else 8):
                            tk.cp_async.load(
                                tk.shared.tile_addr(ring[stage].B, xt + 128, 8 * c),
                                q1,
                                bytes_=16,
                                source_offset=16 * c,
                            )
                    tk.cp_async.mbarrier_arrive(full.at(stage))
                    it = it + 1
                task = task + BCTAS
        else:
            # ---- MMA issuer ----
            tmem_ready.wait()
            base = tk.shared.load("u32", tmem_slot.smem_u32)
            regions = tk.tensor_allocator(base, cta_group=1, cols=512).stages(2, B_ACC)
            it = tid - tid
            tcount = tid - tid
            task = cta
            while task < ntasks:
                if tcount >= 1:
                    acc_empty.with_phase((tcount - 1) & 1).wait()
                    tk.sync.fence_after_thread_sync()
                e, jt, slot0, count = task_info(meta, task)

                def issue_n(n, stage, k):
                    if n == BN:
                        mma, r0, r1, bt = B_MMA, regions[0], regions[1], ring[stage].B
                    else:
                        mma = B_MMAS[n]
                        r0 = regions[0].subtile(B_ACCS[n])
                        r1 = regions[1].subtile(B_ACCS[n])
                        bt = ring[stage].B.view(B_BS[n])
                    tk.group(4).mma_ABt(
                        r0,
                        ring[stage].A0,
                        bt,
                        mma,
                        a_desc=ring[stage].A0.matrix_descriptor(mn_major=False),
                        b_desc=bt.matrix_descriptor(mn_major=False),
                        accumulate=k != 0,
                        dst_cta_mask=None,
                    )
                    tk.group(4).mma_ABt(
                        r1,
                        ring[stage].A1,
                        bt,
                        mma,
                        a_desc=ring[stage].A1.matrix_descriptor(mn_major=False),
                        b_desc=bt.matrix_descriptor(mn_major=False),
                        accumulate=k != 0,
                        dst_cta_mask=None,
                    )

                for k in tk.range(KS, kind="dynamic", unroll=1):
                    stage = it % BSTG
                    use = it // BSTG
                    full.at(stage, phase=use & 1).wait()
                    tk.sync.fence_async_shared()
                    tk.sync.fence_after_thread_sync()
                    if tk.arch.elect_leader():
                        if len(B_SUBN) == 0:
                            issue_n(BN, stage, k)
                        elif len(B_SUBN) == 1:
                            if count > B_SUBN[0]:
                                issue_n(BN, stage, k)
                            else:
                                issue_n(B_SUBN[0], stage, k)
                        else:
                            if count > B_SUBN[0]:
                                issue_n(BN, stage, k)
                            elif count > B_SUBN[1]:
                                issue_n(B_SUBN[0], stage, k)
                            else:
                                issue_n(B_SUBN[1], stage, k)
                        tk.mma_commit(B_MMA, empty.at(stage), dst_cta_mask=None)
                    it = it + 1
                if tk.arch.elect_leader():
                    tk.mma_commit(B_MMA, acc_full, dst_cta_mask=None)
                tcount = tcount + 1
                task = task + BCTAS
        tk.sync.sync_threads()
        if warp == B_MMAW:
            base2 = tk.shared.load("u32", tmem_slot.smem_u32)
            tk.tensor_allocator(base2, cta_group=1, cols=512).deprovision()

    return kernel


big_gateup_kernel = _build_big("gateup")
big_down_kernel = _build_big("down")


@tk.jit
def launch_big(x, w1, s1, w2, s2, ids, topw, meta, act, y, out, npairs, m, stream):
    bprep_kernel(ids, meta, npairs).launch(grid=(1, 1, 1), block=BPREP_T, stream=stream)
    big_gateup_kernel(x, w1, s1, meta, topw, act).launch(
        grid=(BCTAS, 1, 1), block=B_THREADS, shared_memory=B_SMEM, stream=stream
    )
    big_down_kernel(act, w2, s2, meta, topw, y).launch(
        grid=(BCTAS, 1, 1), block=B_THREADS, shared_memory=B_SMEM, stream=stream
    )
    sum_kernel(y, ids, out, m).launch(grid=(SUM_CTAS, 1, 1), block=512, stream=stream)


@tk.jit
def launch_gateup(x, w1, s1, meta, act, xt, stream):
    if GU2:
        gateup2_kernel(x, w1, s1, meta, act, xt).launch(
            grid=(16, MAX_ITEMS, 1) if GCMP else (32, MAX_ITEMS16, 1),
            block=THREADS,
            stream=stream,
        )
    else:
        gateup_kernel(x, w1, s1, meta, act).launch(
            grid=(32, MAX_ITEMS, 1), block=THREADS, stream=stream
        )


@tk.jit
def launch_gateup_r(x, w1, s1, ids, act, npairs, stream):
    gateup_r_kernel(x, w1, s1, ids, act, npairs).launch(
        grid=(32, E, 1), block=THREADS, stream=stream
    )


@tk.jit
def launch_down_r(act, w2, s2, ids, topw, y, npairs, stream):
    down_r_kernel(act, w2, s2, ids, topw, y, npairs).launch(
        grid=(64, E, 1), block=THREADS, stream=stream
    )


@tk.jit
def launch_down(act, w2, s2, meta, topw, y, stream):
    down_kernel(act, w2, s2, meta, topw, y).launch(
        grid=(DCH, YB, 1), block=DTHREADS, stream=stream
    )


@tk.jit
def launch_prep(ids, meta, npairs, x, xh, m, xt, stream):
    prep_kernel(ids, meta, npairs, x, xh, m, xt, xh).launch(
        grid=(1 + NCV, 1, 1), block=PREP_T, stream=stream
    )


@tk.jit
def launch_sum(y, ids, out, m, stream):
    sum_kernel(y, ids, out, m).launch(grid=(SUM_CTAS, 1, 1), block=512, stream=stream)


@tk.jit
def launch_decode(
    x, xh, xt, w1, s1, w2, s2, ids, topw, meta, act, y, out, npairs, m, stream
):
    prep_kernel(ids, meta, npairs, x, xh, m, xt, out).launch(
        grid=(1 + NCV, 1, 1), block=PREP_T, stream=stream
    )
    if GU2:
        gateup2_kernel(xh, w1, s1, meta, act, xt).launch(
            grid=(16, MAX_ITEMS, 1) if GCMP else (32, MAX_ITEMS16, 1),
            block=THREADS,
            stream=stream,
            programmatic_stream_serialization=PDL,
            pdl_producer_release=REL1,
        )
    else:
        gateup_kernel(xh, w1, s1, meta, act).launch(
            grid=(32, MAX_ITEMS, 1),
            block=THREADS,
            stream=stream,
            programmatic_stream_serialization=PDL,
            pdl_producer_release=REL1,
        )
    if FSUM:
        down_kernel(act, w2, s2, meta, topw, out).launch(
            grid=(DCH, YB, 1),
            block=DTHREADS,
            stream=stream,
            programmatic_stream_serialization=PDL,
            pdl_producer_release=REL2,
        )
    else:
        down_kernel(act, w2, s2, meta, topw, y).launch(
            grid=(DCH, YB, 1),
            block=DTHREADS,
            stream=stream,
            programmatic_stream_serialization=PDL,
            pdl_producer_release=REL2,
        )
        sum_kernel(y, ids, out, m).launch(
            grid=(SUM_CTAS, 1, 1),
            block=512,
            stream=stream,
            programmatic_stream_serialization=PDL,
            pdl_producer_release=REL2,
        )


REL1 = "implicit"
GU2 = True
CTAB = True  # gate/up magic-offset correction from prep's table instead of an MMA
REL2 = "explicit" if (PDL and (ARR or DFLOW)) else "implicit"
_PROGS = {}


def _prog(name, launcher, *args):
    prog = _PROGS.get(name)
    if prog is None:
        prog = tk.compile(launcher, *args)
        _PROGS[name] = prog
    return prog


def moe_gateup(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    meta: torch.Tensor,
    act: torch.Tensor,
    xt: torch.Tensor,
) -> None:
    st = torch.cuda.current_stream()
    _prog("gateup", launch_gateup, x, w1, s1, meta, act, xt, st)(
        x, w1, s1, meta, act, xt, st
    )


def moe_gateup_r(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    ids: torch.Tensor,
    act: torch.Tensor,
    npairs: int,
) -> None:
    st = torch.cuda.current_stream()
    _prog("gateup_r", launch_gateup_r, x, w1, s1, ids, act, npairs, st)(
        x, w1, s1, ids, act, npairs, st
    )


def moe_down(
    act: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    meta: torch.Tensor,
    topw: torch.Tensor,
    y: torch.Tensor,
) -> None:
    st = torch.cuda.current_stream()
    _prog("down", launch_down, act, w2, s2, meta, topw, y, st)(
        act, w2, s2, meta, topw, y, st
    )


def moe_prep(
    ids: torch.Tensor,
    meta: torch.Tensor,
    npairs: int,
    x: torch.Tensor,
    xh: torch.Tensor,
    m: int,
    xt: torch.Tensor,
) -> None:
    st = torch.cuda.current_stream()
    _prog("prep", launch_prep, ids, meta, npairs, x, xh, m, xt, st)(
        ids, meta, npairs, x, xh, m, xt, st
    )


def moe_down_r(
    act: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    ids: torch.Tensor,
    topw: torch.Tensor,
    y: torch.Tensor,
    npairs: int,
) -> None:
    st = torch.cuda.current_stream()
    _prog("down_r", launch_down_r, act, w2, s2, ids, topw, y, npairs, st)(
        act, w2, s2, ids, topw, y, npairs, st
    )


def moe_sum8(y: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, m: int) -> None:
    st = torch.cuda.current_stream()
    _prog("sum", launch_sum, y, ids, out, m, st)(y, ids, out, m, st)


def moe_decode(
    x: torch.Tensor,
    xh: torch.Tensor,
    xt: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    ids: torch.Tensor,
    topw: torch.Tensor,
    meta: torch.Tensor,
    act: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor,
    npairs: int,
    m: int,
) -> None:
    st = torch.cuda.current_stream()
    _prog(
        "decode",
        launch_decode,
        x,
        xh,
        xt,
        w1,
        s1,
        w2,
        s2,
        ids,
        topw,
        meta,
        act,
        y,
        out,
        npairs,
        m,
        st,
    )(x, xh, xt, w1, s1, w2, s2, ids, topw, meta, act, y, out, npairs, m, st)


def moe_big(
    x: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    ids: torch.Tensor,
    topw: torch.Tensor,
    meta: torch.Tensor,
    act: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor,
    npairs: int,
    m: int,
) -> None:
    st = torch.cuda.current_stream()
    _prog(
        "big",
        launch_big,
        x,
        w1,
        s1,
        w2,
        s2,
        ids,
        topw,
        meta,
        act,
        y,
        out,
        npairs,
        m,
        st,
    )(x, w1, s1, w2, s2, ids, topw, meta, act, y, out, npairs, m, st)


KERNELS = {
    "moe_gateup": ("act",),
    "moe_gateup_r": ("act",),
    "moe_down": ("y",),
    "moe_down_r": ("y",),
    "moe_prep": ("meta", "xh", "xt"),
    "moe_sum8": ("out",),
    "moe_decode": ("xh", "xt", "meta", "act", "y", "out"),
    "moe_big": ("meta", "act", "y", "out"),
}
DECODE_MAX = 128
BIG_MIN = 700  # tcgen05 beats Marlin from about m650 up (m600 0.99x, m828 1.06x)
ROUNDED_MAX = 8  # below this, gate/up rounds weights to bf16 like Marlin (m1 margin)


def apply(
    self,
    output: torch.Tensor,
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    activation: MoEActivation,
    global_num_experts: int,
    expert_map: torch.Tensor | None,
    a1q_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    workspace13: torch.Tensor,
    workspace2: torch.Tensor,
    expert_tokens_meta: mk.ExpertTokensMetadata | None,
    apply_router_weight_on_input: bool,
):
    assert self.w1_scale is not None
    assert self.w2_scale is not None
    m = hidden_states.size(0)
    if m <= DECODE_MAX:
        npairs = m * TOPK
        act = workspace2[: npairs * INTER].view(npairs, INTER)
        y = workspace13.view(-1)[: npairs * HIDDEN].view(npairs, HIDDEN)
        if m < ROUNDED_MAX:
            moe_gateup_r(hidden_states, w1, self.w1_scale, topk_ids, act, npairs)
            moe_down_r(act, w2, self.w2_scale, topk_ids, topk_weights, y, npairs)
            moe_sum8(y, topk_ids, output, m)
        else:
            meta = workspace2[npairs * INTER : 2 * npairs * INTER].view(torch.int32)
            xh = workspace2[
                npairs * INTER + XOFF : npairs * INTER + XOFF + m * HIDDEN
            ].view(torch.float16)
            xt = workspace2[
                npairs * INTER + XOFF + m * HIDDEN : npairs * INTER
                + XOFF
                + m * HIDDEN
                + m * 64
            ].view(torch.float32)
            moe_decode(
                hidden_states,
                xh,
                xt,
                w1,
                self.w1_scale,
                w2,
                self.w2_scale,
                topk_ids,
                topk_weights,
                meta,
                act.view(torch.float16),
                y,
                output,
                npairs,
                m,
            )
        return

    if (
        m >= BIG_MIN
        and expert_map is None
        and not apply_router_weight_on_input
        and self._lora_context is None
    ):
        npairs = m * TOPK
        act = workspace2[: npairs * INTER].view(npairs, INTER)
        y = workspace13.view(-1)[: npairs * HIDDEN].view(npairs, HIDDEN)
        meta = workspace2[npairs * INTER : 2 * npairs * INTER].view(torch.int32)
        moe_big(
            hidden_states,
            w1,
            self.w1_scale,
            w2,
            self.w2_scale,
            topk_ids,
            topk_weights,
            meta,
            act,
            y,
            output,
            npairs,
            m,
        )
        return

    hooked = self._uses_post_gemm2_hook(hidden_states.shape[0])
    ctx = self._lora_context
    if hooked and (apply_router_weight_on_input or ctx is not None):
        raise NotImplementedError(
            "post_gemm2_hook needs unweighted GEMM2 rows; it supports neither "
            "router weights on the input nor LoRA."
        )
    if ctx is None:

        def finalize_expert_output(input, output, topk_ids, expert_map):
            if hooked:
                self._run_post_gemm2_hook(
                    route_major_moe_output(input, topk_weights, topk_ids, expert_map),
                    output,
                )
                return
            self.moe_sum(input, output, topk_ids, expert_map)

        fused_marlin_moe(
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            bias1=self.w1_bias,
            bias2=self.w2_bias,
            w1_scale=self.w1_scale,
            w2_scale=self.w2_scale,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            global_scale1=self.g1_alphas,
            global_scale2=self.g2_alphas,
            w1_zeros=self.w1_zp,
            w2_zeros=self.w2_zp,
            quant_type_id=self.quant_type_id,
            apply_router_weight_on_input=apply_router_weight_on_input,
            global_num_experts=global_num_experts,
            activation=activation,
            activation_func=self.activation,
            activation_config=self.activation_config,
            moe_sum=finalize_expert_output,
            expert_map=expert_map,
            output=output,
            # Workspaces are swapped in workspace_shapes() to account for proper
            # output buffer allocation. Please refer to workspace_shapes().
            intermediate_cache13=workspace2,
            intermediate_cache2=workspace13,
            mul_topk_weights_in_gemm2=not hooked,
        )
        return

    # LoRA path: wrap activation_func and moe_sum to inject LoRA at the
    # two natural injection points.
    #
    # Marlin uses moe_align_block_size (same as TritonExperts) so
    # intermediate_cache1 is indexed by flat (token, expert) pair index,
    # which is compatible with add_lora_fused_moe's scatter mechanism.

    M = hidden_states.size(0)
    top_k_num = topk_ids.size(1)
    lora_state: dict = {}

    def activation_with_lora(
        act_enum: MoEActivation,
        act_output: torch.Tensor,
        act_input: torch.Tensor,
        *,
        topk_ids: torch.Tensor | None = None,
        expert_map: torch.Tensor | None = None,
    ) -> None:
        # act_input  = intermediate_cache1 (M*topk, 2N for gated)
        # act_output = intermediate_cache2 (M*topk, N)

        (
            sorted_token_ids_lora,
            expert_ids_lora,
            num_tokens_post_padded_lora,
            token_lora_mapping,
        ) = self.apply_w13_lora(
            ctx,
            y=act_input,
            x=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
            expert_map=expert_map,
            w1=w1,
            w2=w2,
            num_tokens=M,
            top_k_num=top_k_num,
        )
        lora_state.update(
            {
                "sorted": sorted_token_ids_lora,
                "eids": expert_ids_lora,
                "npad": num_tokens_post_padded_lora,
                "tlm": token_lora_mapping,
            }
        )
        self.activation(
            act_enum,
            act_output,
            act_input,
            topk_ids=topk_ids,
            expert_map=expert_map,
        )
        lora_state["cache2"] = act_output

    def moe_sum_with_lora(
        moe_out: torch.Tensor,
        out: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
    ) -> None:
        # moe_out shape: (M, topk, K)
        self.apply_w2_lora(
            ctx,
            y=moe_out,
            x=lora_state["cache2"],
            topk_weights=topk_weights,
            sorted_token_ids_lora=lora_state["sorted"],
            expert_ids_lora=lora_state["eids"],
            num_tokens_post_padded_lora=lora_state["npad"],
            token_lora_mapping=lora_state["tlm"],
            num_tokens=M,
            w1=w1,
            w2=w2,
            top_k_num=top_k_num,
        )
        self.moe_sum(moe_out, out, topk_ids, expert_map)

    return fused_marlin_moe(
        hidden_states=hidden_states,
        w1=w1,
        w2=w2,
        bias1=self.w1_bias,
        bias2=self.w2_bias,
        w1_scale=self.w1_scale,
        w2_scale=self.w2_scale,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        global_scale1=self.g1_alphas,
        global_scale2=self.g2_alphas,
        w1_zeros=self.w1_zp,
        w2_zeros=self.w2_zp,
        quant_type_id=self.quant_type_id,
        apply_router_weight_on_input=apply_router_weight_on_input,
        global_num_experts=global_num_experts,
        activation=activation,
        activation_func=activation_with_lora,
        activation_config=self.activation_config,
        moe_sum=moe_sum_with_lora,
        expert_map=expert_map,
        output=output,
        intermediate_cache13=workspace2,
        intermediate_cache2=workspace13,
    )


def _parts(self, output, hidden_states, w1, w2, topk_weights, topk_ids, *rest):
    workspace13, workspace2 = rest[5], rest[6]
    m = hidden_states.size(0)
    npairs = m * TOPK
    act = workspace2[: npairs * INTER].view(npairs, INTER)
    y = workspace13.view(-1)[: npairs * HIDDEN].view(npairs, HIDDEN)
    meta = workspace2[npairs * INTER : 2 * npairs * INTER].view(torch.int32)
    xh = workspace2[npairs * INTER + XOFF : npairs * INTER + XOFF + m * HIDDEN].view(
        torch.float16
    )
    xt = workspace2[
        npairs * INTER + XOFF + m * HIDDEN : npairs * INTER + XOFF + m * HIDDEN + m * 64
    ].view(torch.float32)
    act = act.view(torch.float16)
    return [
        ("gateup", lambda: moe_gateup(xh, w1, self.w1_scale, meta, act, xt)),
        ("prep", lambda: moe_prep(topk_ids, meta, npairs, hidden_states, xh, m, xt)),
        ("down", lambda: moe_down(act, w2, self.w2_scale, meta, topk_weights, y)),
        ("sum", lambda: moe_sum8(y, topk_ids, output, m)),
    ]
