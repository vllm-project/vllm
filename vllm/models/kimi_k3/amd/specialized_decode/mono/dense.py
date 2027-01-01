# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""K3.1 layer-zero dense K2 for TP8, eight verifier rows."""

from dataclasses import dataclass
from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import Int32, Int64, T, as_ir_value

from vllm.models.kimi_k3.amd.specialized_decode.mono import layer
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import back, kda
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.debug import region_ids
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    CM_NT,
    ballot,
    bf16_pair,
    bf16_round,
    lds_bytes,
    load_ptr64,
    row_sum,
    rsrc,
    traced,
    unlikely,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import (
    BLOCKS,
    LDS_BYTES,
    THREADS,
    WAVES,
    KernelAbi,
    key_tuple,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ranks import peer_bases
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import (
    Mailbox,
    preg,
    put_sent,
    sent_word,
    sreg,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import gemv, moe
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

S, K, TP, D, N = 8, 7168, 8, 4224, 264
assert D == 33792 // TP and N == D // 16 and (BLOCKS, THREADS) == (256, 512)
_STREAM = fx.Stream(None)
ABI = KernelAbi(
    (
        "core",
        "w_o",
        "prefix",
        "blocks",
        "blk_sm",
        "blk_sr",
        "ares_nw",
        "ares_qk",
        "in_nw",
        "w_gu",
        "w_down",
        "out",
        "scratch",
        "peers",
        "rank",
        "epoch",
        "health",
        "alarm",
    )
)


@dataclass(frozen=True)
class DenseBuild:
    eps: float = 1e-5
    out_eps: float = 1e-5


def loads(c, w, g, k):
    return gemv.tiled_loads(c["lane"], c["wave"], w, g * 16, k)


def up_loads(c, g, start, stop):
    # Split K into complete eight-wave chunks. Keep the first 4/7 in
    # flight through the gate product and issue the rest when gate dies.
    return gemv.tiled_loads(
        c["lane"], c["wave"], c["w_gu"], (g + N) * 16, K, steps=range(start, stop)
    )


def product(c, k, ops):
    return gemv.mfmas(c["lane"], c["wave"], c["xl"], k + gemv.LDS_PAD, k, S, ops)


@traced
def gate_up(c, g, gates):
    # Hold the up loads across the gate MFMA chain.
    first = up_loads(c, g, 0, 4)
    tid, red, other = c["tid"], c["red"], c["red2"]
    fx.ptr_store(product(c, K, gates), red + tid * 4)
    rocdl.sched_barrier(0)
    ups = first + up_loads(c, g, 4, 7)
    fx.ptr_store(product(c, K, ups), other + tid * 4)
    _publish_gate_up(c, g)


DOWN_WORKERS = 240
DOWN_PREFIX = 4096
assert D == DOWN_PREFIX + (BLOCKS - DOWN_WORKERS) * 8 == DOWN_PREFIX + 128


def tail_tile(bid, lane):
    """Map a half tile to its packed 16-row weight group and source lane."""
    half = bid - DOWN_WORKERS
    group = 256 + half // 2 + ((lane // 8) % 2) * N
    src = (lane // 16) * 16 + (half % 2) * 8 + lane % 8
    return group, src


@traced
def gate_up_tail(c, bid):
    """Compute the last 128 outputs on 16 CTAs with eight outputs each.

    Each 16-row tile covers eight gates and their eight matching up rows.
    Retain the packed checkpoint layout, K order and rounding of gate_up.
    """
    group, src = tail_tile(bid, c["lane"])
    ops = gemv.tiled_loads(src, c["wave"], c["w_gu"], group * 16, K)
    tid, red = c["tid"], c["red"]
    fx.ptr_store(product(c, K, ops), red + tid * 4)
    gpu.barrier()
    if tid < 32:
        t, r = tid // 4, (tid % 4) * 2
        at = t * D + DOWN_PREFIX + (bid - DOWN_WORKERS) * 8 + r
        x = [
            moe.situ_vllm(
                bf16_round(row_sum(red, r + j, t)),
                bf16_round(row_sum(red, 8 + r + j, t)),
            )
            for j in range(2)
        ]
        c["put_bf"](c["h"], at, x)
    gpu.barrier()


@traced
def _publish_gate_up(c, g):
    tid, red, other = c["tid"], c["red"], c["red2"]
    gpu.barrier()
    if tid < S * 8:
        t, r = tid // 8, (tid % 8) * 2
        at = t * D + g * 16 + r
        x = [
            moe.situ_vllm(
                bf16_round(row_sum(red, r + j, t)),
                bf16_round(row_sum(other, r + j, t)),
            )
            for j in range(2)
        ]
        c["put_bf"](c["h"], at, x)
    gpu.barrier()


def down_tail_pair(t, group, q):
    """First BF16 pair in a 16-byte operand from the last 128 columns."""
    return (t * D + DOWN_PREFIX + q * 32 + group * 8) // 2


@traced
def _down_tail(c):
    # Wave zero owns chunk 32. The other seven waves retain the clamped
    # weight reads and zero activations of the ordinary 4224-wide product.
    x0 = fx.Vector.filled(4, 0, fx.Int32)
    x1 = fx.Vector.filled(4, 0, fx.Int32)
    x2 = fx.Vector.filled(4, 0, fx.Int32)
    x3 = fx.Vector.filled(4, 0, fx.Int32)
    if c["wave"] == 0:
        t, group = fx.min(c["lane"] % 16, S - 1), c["lane"] // 16
        req = [
            (c["h"], down_tail_pair(t, group, q) + j, 2)
            for q in range(4)
            for j in (0, 2)
        ]
        words = c["poll"](req, batch=8)
        x0 = fx.Vector.from_elements(words[0] + words[1], fx.Int32)
        x1 = fx.Vector.from_elements(words[2] + words[3], fx.Int32)
        x2 = fx.Vector.from_elements(words[4] + words[5], fx.Int32)
        x3 = fx.Vector.from_elements(words[6] + words[7], fx.Int32)
    return x0, x1, x2, x3


def down_output(bid, tid):
    """Output tile, LDS base, token and row pair of a down sender."""
    t, r = tid % 64 // 8, tid % 8 * 2
    return bid + (tid // 64) * DOWN_WORKERS, 32 * (tid // 64), t, r


@traced
def _finish_down(c, bid, ops):
    tid, lane, wave, red = c["tid"], c["lane"], c["wave"], c["red"]
    stride = D + gemv.LDS_PAD
    acc = [gemv.mfmas(lane, wave, c["xl"], stride, DOWN_PREFIX, S, w) for w in ops]
    rocdl.sched_barrier(0)
    x = _down_tail(c)
    for j in range_constexpr(len(ops)):
        for q in range_constexpr(4):
            acc[j] = gemv.mfma_bf16(
                ops[j][4][q].bitcast(fx.BFloat16), x[q].bitcast(fx.BFloat16), acc[j]
            )
    # Each tile uses only the first eight token columns. Place the second
    # in the unused half of each 16-column group and reduce in wave order.
    if lane % 16 < S:
        for j in range_constexpr(len(ops)):
            fx.ptr_store(acc[j], red + tid * 4 + 32 * j)
    gpu.barrier()
    if tid < 64 * len(ops):
        tile, offset, t, r = down_output(bid, tid)
        p = red + offset
        at = back.sent_ix(c["rank"], tile * 16 + r, t, S, K)
        val = sent_word(bf16_pair(row_sum(p, r, t), row_sum(p, r + 1, t)))
        for peer in range_constexpr(TP):
            put_sent(c["finals_peer"][peer], at, val)
    gpu.barrier()


@traced
def down_after_gate_tail(c, bid):
    """Keep the 16 tail producers free and start down on the first 4096 columns."""
    if bid < DOWN_WORKERS:
        wd = c["args"]["w_sd"]
        d0 = loads(c, wd, bid, D)
        kda.poll_rows_to_lds(
            c, c["h"], DOWN_PREFIX, S, c["xl"], D + gemv.LDS_PAD, D, 0, 0
        )
        if bid < K // 16 - DOWN_WORKERS:
            d1 = loads(c, wd, bid + DOWN_WORKERS, D)
            rocdl.sched_barrier(0)
            _finish_down(c, bid, (d0, d1))
        else:
            _finish_down(c, bid, (d0,))


@traced
def down(c, g, ops):
    # One BF16 partial for each TP rank, summed in rank order by stage_reduce.
    tid, red = c["tid"], c["red"]
    fx.ptr_store(product(c, D, ops), red + tid * 4)
    gpu.barrier()
    if tid < S * 8:
        t, r = tid // 8, (tid % 8) * 2
        at = back.sent_ix(c["rank"], g * 16 + r, t, S, K)
        data = sent_word(bf16_pair(row_sum(red, r, t), row_sum(red, r + 1, t)))
        for p in range_constexpr(TP):
            put_sent(c["finals_peer"][p], at, data)
    gpu.barrier()


# ---------------------------------------------------------------- NF12
# K31_DENSE_NF12 (runtime/dense_nf12.py, codec runtime/nf12_stack.py with one base a
# row): the joined lookup launch reads the gate/up from a lossless NF12 copy.
# payload [task 528][chunk 56][plane z/lo/hi][lane 64][4] int32, then side
# [task][lane 64][4]: lanes 0..47 escape entries (four BF16 dwords), lanes 48..63
# dword 0 = the base byte x 0x01010101 of row lane - 48.
NF_TASKS = 2 * N
NF_CHUNKS = K // 128
NF_PAYLOAD = NF_TASKS * NF_CHUNKS * 768  # dwords
NF_BYTES = (NF_PAYLOAD + NF_TASKS * 256) * 4


def nf_side(c, task):
    """The task's side block (escape entries, row bases), one dwordx4 a lane."""
    r_w = rsrc(c["w_gu"], NF_BYTES)
    at = NF_PAYLOAD + task * 256 + c["lane"] * 4
    return fx.Vector(bo.buffer_load(r_w, at, vec_width=4, dtype=T.i32))


def nf_planes(c, task, start, stop):
    """Steps [start, stop) of a 16-row task: per step [z, lo, hi] (chunk wave + 8 i,
    the order ``loads`` and ``up_loads`` feed ``product``)."""
    per, n = gemv.chunks(K)
    assert per * WAVES == n == NF_CHUNKS
    r_w = rsrc(c["w_gu"], NF_BYTES)
    head = task * (n * 768) + c["lane"] * 4
    out = []
    for i in range(start, stop):
        base = head + (c["wave"] + WAVES * i) * 768
        out.append(
            [
                fx.Vector(
                    bo.buffer_load(
                        r_w,
                        base + 256 * p,
                        vec_width=4,
                        dtype=T.i32,
                        cache_modifier=CM_NT,
                    )
                )
                for p in range(3)
            ]
        )
    return out


def _nf_umin(a, b):
    return fx.Int32(
        llvm.call_intrinsic(
            T.i32,
            "llvm.umin.i32",
            [as_ir_value(fx.Int32(a)), as_ir_value(fx.Int32(b))],
            [],
            [],
        )
    )


def _nf_fix(planes, side, i, q, v):
    """Fragment q of chunk i: its escape entry (side lane lo) where z is 0."""
    hit = planes[i][0][q] == fx.Int32(0)
    at = (planes[i][1][q] & 63) * 4
    e = [
        fx.Int32(rocdl.ds_bpermute(T.i32, at, fx.Int32(side[d]).ir_value()))
        for d in range(4)
    ]
    return fx.Vector.from_elements([hit.select(e[d], v[d]) for d in range(4)], fx.Int32)


@traced
def nf_decode(planes, side, lane):
    """nf_planes' operands -> the tiled BF16 operands, bit-exact (gemv.nf12_frag
    with the lane's row base). One wave-uniform escape branch a chunk: the
    chunk's four z words are min-reduced first, and a fragment whose z is 0 takes
    escape entry lo (side lane lo). Pinned: LLVM cannot sink the decode past a
    wait."""
    db = fx.Int32(
        rocdl.ds_bpermute(
            T.i32, (fx.Int32(48) + lane % 16) * 4, fx.Int32(side[0]).ir_value()
        )
    )
    out = []
    for i in range_constexpr(len(planes)):
        zv, lv, hv = planes[i]
        v0, v1, v2, v3 = [gemv.nf12_frag(zv[q], lv[q], hv[q], db) for q in range(4)]
        low = _nf_umin(_nf_umin(zv[0], zv[1]), _nf_umin(zv[2], zv[3]))
        if unlikely(ballot(low == fx.Int32(0)) != 0):
            v0 = _nf_fix(planes, side, i, 0, v0)
            v1 = _nf_fix(planes, side, i, 1, v1)
            v2 = _nf_fix(planes, side, i, 2, v2)
            v3 = _nf_fix(planes, side, i, 3, v3)
        out.append([v0, v1, v2, v3])
    return gemv.nf12_pin(out)


def nf_gates(c, g):
    """Gate task g from the NF12 copy, decoded (call it before the X wait)."""
    return nf_decode(nf_planes(c, g, 0, 7), nf_side(c, g), c["lane"])


@traced
def gate_up_nf(c, g, gates):
    """``gate_up`` on the NF12 copy: the up side block and planes 0..3 are in flight
    through the gate MFMA chain, planes 4..6 after it; same products and SiTU."""
    side = nf_side(c, g + N)
    first = nf_planes(c, g + N, 0, 4)
    tid, red, other = c["tid"], c["red"], c["red2"]
    fx.ptr_store(product(c, K, gates), red + tid * 4)
    rocdl.sched_barrier(0)
    ups = nf_decode(first + nf_planes(c, g + N, 4, 7), side, c["lane"])
    fx.ptr_store(product(c, K, ups), other + tid * 4)
    _publish_gate_up(c, g)


@lru_cache(None)
def build(key):
    lay = layer.scratch_layout(layer.K2Build(tokens=S, nblocks=1, reset=True))
    # Layer zero waits on XRDY and reads xbuf. Its SiTU output can
    # occupy the usual tagged X region under this layer's unique tag.
    h_off, h_bytes = layer.tag_layout()["xt"]
    assert h_bytes >= S * D * 4
    assert kda.vals_all(S, 2, S * 128 * 4)
    keyed = key_tuple(key, kda._SOURCES)
    name = "k31_dense_k2_s8"

    @fx.struct
    class LDS:
        xl: fx.Array[fx.Int32, S * (K + gemv.LDS_PAD) // 2, 16]
        red: fx.Array[fx.Float32, THREADS * 4, 16]
        other: fx.Array[fx.Float32, THREADS * 4, 16]
        vals: fx.Array[fx.Float32, S * 2 * 128, 16]
        delta: fx.Array[fx.Float32, S * 128, 16]

    assert lds_bytes(LDS) <= LDS_BYTES

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def dense(
        core: Int64,
        w_o: Int64,
        prefix: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_gu: Int64,
        w_down: Int64,
        out: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
    ):
        _ = keyed
        tid, bid = fx.thread_idx.x, fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(LDS).peek()
        # K1 has already advanced the epoch and written block zero.
        # K2 layer zero uses slot 128 and parity zero in the peer buffer.
        mb = Mailbox(
            kda.step_tag(epoch, 128) - 1, health, alarm, region_ids(layer.REGIONS)
        )
        bases = peer_bases(peers, TP)
        own = load_ptr64(peers, rank)
        c = {
            "S": S,
            "NS": 2,
            "NB": 1,
            "tid": tid,
            "bid": bid,
            "lane": tid % 64,
            "wave": tid // 64,
            "rank": rank,
            "delta": True,
            "reset": True,
            "vals_all": True,
            "eps": key.eps,
            "out_eps": key.out_eps,
            "put": mb.put,
            "put_bf": mb.put_bf,
            "put_words": mb.put_words,
            "poll": mb.poll,
            "mb": mb,
            "m1b": False,
            "waits": True,
            "sent_ar": True,
            "sent_final": True,
            "fin_one": True,
            "red": lds.red.ptr,
            "red2": lds.other.ptr,
            "xl": lds.xl.ptr,
            "vals": lds.vals.ptr,
            "delta_lds": lds.delta.ptr,
            "xbuf": scratch + fx.Int64(lay["xrow"][0]),
            "h": sreg(scratch, h_off, "h"),
            "w_gu": w_gu,
            "args": {
                "core": core,
                "w_o": w_o,
                "prefix": prefix,
                "blocks": blocks,
                "blk_sm": blk_sm,
                "blk_sr": blk_sr,
                "ares_nw": ares_nw,
                "ares_qk": ares_qk,
                "in_nw": in_nw,
                "out": out,
            },
        }
        for region in ("ars", "finals"):
            off = layer.sent_offset() + layer.sent_layout()[region][0]
            c[region + "_peer"] = [preg(b, off, region) for b in bases]
            c[region + "_own"] = preg(own, off, region)
        for region in ("part", "wgt", "msq", "xrdy"):
            c[region] = sreg(scratch, lay[region][0], region)

        layer.stage_oproj(c, (bid + BLOCKS - 56) % BLOCKS)
        if bid < 56:
            sld = back.slice_loads(c, bid)
            back.stage_reduce(c, bid)
            back.stage_slice_pre(c, bid, sld)
            kda.stage_gates(c, bid)
            kda.stage_mix(c, bid)
            back.rearm_ar(c, bid)

        # Start the first gate reads while 56 CTAs finish the AttnRes seam.
        gates = loads(c, w_gu, bid, K)
        kda.wait_x(c)
        gemv.rows_to_lds_first(tid, c["xbuf"], K, S, c["xl"], K + gemv.LDS_PAD, CM_DEV)
        gate_up(c, bid, gates)
        if bid >= 248:
            gate_up(c, bid + 8, loads(c, w_gu, bid + 8, K))

        # 192 CTAs do two down groups. The single-group CTAs 192..247
        # handle the final reduction so 248..255 can finish the extra SiTU.
        d0 = loads(c, w_down, bid, D)
        kda.poll_rows_to_lds(c, c["h"], D, S, c["xl"], D + gemv.LDS_PAD, D, 0, 0)
        if bid < 192:
            d1 = loads(c, w_down, bid + BLOCKS, D)
            down(c, bid, d0)
            down(c, bid + BLOCKS, d1)
        else:
            down(c, bid, d0)
        if (bid >= 192) & (bid < 248):
            moe.stage_reduce(c, bid - 192)

    @flyc.jit
    def launch(
        core: Int64,
        w_o: Int64,
        prefix: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        ares_nw: Int64,
        ares_qk: Int64,
        in_nw: Int64,
        w_gu: Int64,
        w_down: Int64,
        out: Int64,
        scratch: Int64,
        peers: Int64,
        rank: Int32,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        dense(
            core,
            w_o,
            prefix,
            blocks,
            blk_sm,
            blk_sr,
            ares_nw,
            ares_qk,
            in_nw,
            w_gu,
            w_down,
            out,
            scratch,
            peers,
            rank,
            epoch,
            health,
            alarm,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ABI.check(dense, launch)
    return launch


def launch(key, runner, core, blocks, w, prefix, out):
    """Run after K1. w_gu and w_down must be runtime.tiled.pack layouts."""
    assert layer.SENT_READY and layer.TAG_READY
    assert (
        runner.world == 8
        and runner.dcp == 1
        and runner.scratch.numel() >= layer.tag_end()
    )
    assert core.shape == (8, 1536) and core.is_contiguous()
    assert blocks.shape[0] == S and blocks.shape[2] == K and blocks.stride(2) == 1
    assert (
        prefix.shape == out.shape == (S, K)
        and prefix.is_contiguous()
        and out.is_contiguous()
    )
    for name, shape in (("w_o", (K, 1536)), ("w_gu", (2 * D, K)), ("w_down", (K, D))):
        assert w[name].shape == shape and w[name].is_contiguous()
    for name in ("ares_nw", "ares_qk", "in_nw"):
        assert w[name].numel() == K and w[name].is_contiguous()
    assert all(
        t.dtype == torch.bfloat16 for t in [core, blocks, out, prefix, *w.values()]
    )
    _run_compiled(
        build(key),
        core.data_ptr(),
        w["w_o"].data_ptr(),
        prefix.data_ptr(),
        blocks.data_ptr(),
        blocks.stride(0),
        blocks.stride(1),
        w["ares_nw"].data_ptr(),
        w["ares_qk"].data_ptr(),
        w["in_nw"].data_ptr(),
        w["w_gu"].data_ptr(),
        w["w_down"].data_ptr(),
        out.data_ptr(),
        runner.scratch.data_ptr(),
        runner.peer_table.data_ptr(),
        runner.rank,
        runner.epoch.data_ptr(),
        runner.health.data_ptr(),
        runner.alarm,
        torch.cuda.current_stream(),
    )
