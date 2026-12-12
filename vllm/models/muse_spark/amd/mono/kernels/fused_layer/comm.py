# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# mypy: ignore-errors
# ruff: noqa: E501

# In-kernel communication primitives for the Muse Spark TP8 decode monokernel (MI355X, gfx950).
#
# Wire format ("LL16"): 16-B atoms written with system-scope stores (sc0 sc1) straight into the peer's IPC-mapped
# inbox. The payload is its own flag: an inbox dword holds the SENTINEL 0xFFFFFFFF until the data lands; a payload
# dword equal to the sentinel is canonicalised to 0x7FFFFFFF (still a NaN for bf16 pairs and fp32), so no finite value
# changes. The consumer polls its atoms (system-scope loads, every load re-issued together) until no dword is the
# sentinel, then RE-ARMS the slot (writes the sentinel back, write-through). Each slot has exactly ONE writer and ONE
# reader per round, so two inbox copies by launch parity (LC & 1) suffice: the reader re-arms the slot of parity p
# right after reading it, and the next write of parity p comes two launches later, causally after the kernel boundary
# that completes the re-arm. LC & 1 wraps cleanly at 2^32.
#
# Bounded waits: every spin re-reads the rank's health word (the sticky FAILED word, in the IPC buffer) and the
# s_memrealtime clock (100 MHz); after TIMEOUT_TICKS (2 s) the wave writes a record (code, which, src, atom, bid, wave,
# time, rank) to its own health area, sets its own health word and BROADCASTS a failure word to every peer's health
# word, so all ranks fail-stop within one poll round of the first timeout instead of each waiting 2 s.
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.muse_spark.amd.mono.kernels.dev import memrealtime, traced

W = 8  # ranks
CM_SYS = 17  # sc0 | sc1: system scope (write-through store, coherent load)
SENT = -1  # 0xFFFFFFFF
CANON = 0x7FFFFFFF
TIMEOUT_TICKS = 2 * 100_000_000
HLT_BYTES = 64 * 1024  # health area at the start of every rank's peer buffer
HLT_REC0 = 64  # first record dword; record = 8 dwords, ONE slot a CTA: slot = min(bid, NREC - 1)
NREC = (
    HLT_BYTES // 4 - HLT_REC0
) // 8  # 2040 record slots: every slot lies inside the health area
# If several waves of one CTA time out, the last writer's record stays.
OOB = 0x3FFFFFFF  # element offset past every bound we use (load -> 0, store dropped)
BIG = 0x40000000  # num_records of a region rsrc (1 GiB): every real offset is below, OOB * 4 above


def rs(addr, nbytes=BIG):
    return bo.create_buffer_resource_from_addr(fx.Int64(addr), num_records_bytes=nbytes)


def sel(pl, d):
    """pl[d] for a wave-uniform d (a chain of selects on scalars)."""
    p = pl[0]
    for r in range_constexpr(1, len(pl)):
        p = (d == r).select(pl[r], p)
    return p


def ld4(base, idx, ok=None, cm=0):
    """16 B (4 dwords) at dword idx of base; zeros and no access when not ok."""
    i = fx.Int32(idx) if ok is None else ok.select(fx.Int32(idx), fx.Int32(OOB))
    return fx.Vector(
        bo.buffer_load(rs(base), i, vec_width=4, dtype=T.i32, cache_modifier=cm)
    )


def st4(base, idx, v, ok=None, cm=0):
    """16 B store; dropped (out-of-range offset, no branch) when not ok."""
    i = fx.Int32(idx) if ok is None else ok.select(fx.Int32(idx), fx.Int32(OOB))
    bo.buffer_store(v, rs(base), i, cache_modifier=cm)


def ld1(base, idx, cm=0):
    return fx.Int32(
        bo.buffer_load(
            rs(base), fx.Int32(idx), vec_width=1, dtype=T.i32, cache_modifier=cm
        )
    )


def st1(base, idx, v, ok=None, cm=0):
    i = fx.Int32(idx) if ok is None else ok.select(fx.Int32(idx), fx.Int32(OOB))
    bo.buffer_store(fx.Int32(v), rs(base), i, cache_modifier=cm)


def canon(v):
    """Payload dwords equal to the sentinel -> 0x7FFFFFFF (NaN stays NaN)."""
    return fx.Vector.from_elements(
        [(v[e] == SENT).select(fx.Int32(CANON), fx.Int32(v[e])) for e in range(4)],
        fx.Int32,
    )


def sentinel4():
    return fx.Vector.from_elements([fx.Int32(SENT)] * 4, fx.Int32)


def has_sent(v):
    """Any dword of the i32 vector v is the sentinel."""
    bad = None
    for e in range(v.numel):
        b = fx.Int32(v[e]) == SENT
        bad = b if bad is None else (bad | b)
    return bad


def bf16x8_to_f32(v):
    """i32x4 holding 8 bf16 -> 8 f32 (exact widening), element order low half first."""
    out = []
    for e in range(4):
        w = fx.Int32(v[e])
        out.append((w << 16).bitcast(fx.Float32))
        out.append((w & fx.Int32(-65536)).bitcast(fx.Float32))
    return out


def f32x8_to_bf16(acc):
    """8 f32 -> i32x4 of bf16 pairs (RNE, one rounding)."""
    words = []
    for e in range(4):
        words.append(
            fx.Vector.from_elements([acc[2 * e], acc[2 * e + 1]], fx.Float32)
            .to(fx.BFloat16)
            .bitcast(fx.Int32)[0]
        )
    return fx.Vector.from_elements(words, fx.Int32)


def f32_i32x4(a):
    return fx.Vector.from_elements(
        [fx.Float32(x).bitcast(fx.Int32) for x in a], fx.Int32
    )


@traced
def poll(load_all, hlt, failed, sleep):
    """Re-load until no dword is the sentinel, the rank's health word is set, or 2 s pass. Returns (v, late, failed)."""
    t0 = memrealtime()
    v = load_all()
    late = fx.Int32(0)
    f = failed
    while has_sent(v) & (late == 0) & (f == 0):
        rocdl.s_sleep(sleep)
        v = load_all()
        f = ld1(hlt, 0, CM_SYS)
        late = (memrealtime() - t0 > TIMEOUT_TICKS).select(fx.Int32(1), fx.Int32(0))
    return v, late, f


def fail_record(late, pl, hlt, rank, bid, wave, lane, code, src, aidx):
    """On late (wave-uniform after the poll): lane 0 writes the record, sets the own health word and broadcasts
    (code << 8 | rank + 1) into every peer's health word (system scope). Branch-free stores."""
    ok = (late != 0) & (lane == 0)
    at = fx.Int32(memrealtime() & 0x7FFFFFFF)
    rec = [
        fx.Int32(code),
        fx.Int32(1),
        fx.Int32(src),
        fx.Int32(aidx),
        fx.Int32(bid),
        fx.Int32(wave),
        at,
        fx.Int32(rank),
    ]
    slot = HLT_REC0 + fx.min(fx.Int32(bid), fx.Int32(NREC - 1)) * 8
    for h in range_constexpr(2):
        st4(
            hlt,
            slot + 4 * h,
            fx.Vector.from_elements(rec[4 * h : 4 * h + 4], fx.Int32),
            ok,
            CM_SYS,
        )
    word = fx.Int32(code) * 256 + fx.Int32(rank) + 1
    for r in range_constexpr(W):
        st1(pl[r], 0, word, ok, CM_SYS)


# ------------------------------------------------------------------------------------------------ device API
# A "region" is an inbox area of `na` 16-B atoms per (parity, key) in every rank's peer buffer, at the same dword
# offset `off` on every rank. `key` names the writer (a source rank for a reduce-scatter / one-shot slot, or a block id
# whose single writer is known, e.g. the owner of an all-gather block). Rules: each slot has ONE writer and ONE reader
# a launch; the reader re-arms; par = LC & 1.


class Region:
    """Inbox region: `keys` slots of `na` atoms per parity, at dword `off` of every rank's peer buffer."""

    def __init__(self, off, keys, na):
        self.off, self.keys, self.na = off, keys, na

    @staticmethod
    def dwords(keys, na):
        return 2 * keys * na * 4

    def slot(self, par, key, a):
        return self.off + ((par * self.keys + key) * self.na + a) * 4


def push(peer_base, region, par, key, a, data, ok):
    """Producer: one 16-B atom into the peer's slot (par, key)[a], system scope, no ack wait, no flag.
    `data` must be canon()'d; `ok` false = dropped (branch-free)."""
    st4(peer_base, region.slot(par, key, a), data, ok, CM_SYS)


def wait(
    me,
    pl,
    region,
    par,
    keys,
    atoms,
    oks,
    failed,
    rank,
    bid,
    wave,
    lane,
    code,
    sleep=1,
    sync=True,
):
    """Consumer: poll the atoms (keys[i], atoms[i]) of the own inbox until none is the sentinel (bounded, health),
    then re-arm them. Returns ([i32x4 data], failed'). Loads of all atoms are in flight together each round; issue
    independent loads (weights) BEFORE calling (prefetch before poll; vmcnt is in order)."""
    n = len(atoms)

    def load_all():
        vs = [
            ld4(me, region.slot(par, keys[i], atoms[i]), oks[i], CM_SYS)
            for i in range(n)
        ]
        return fx.Vector.from_elements([v[e] for v in vs for e in range(4)], fx.Int32)

    if sync:
        cat, late, f2 = poll(load_all, me, failed, sleep)
    else:
        cat, late, f2 = load_all(), fx.Int32(0), failed
    fail_record(late, pl, me, rank, bid, wave, lane, code, keys[0], atoms[0])
    for i in range_constexpr(n):
        st4(me, region.slot(par, keys[i], atoms[i]), sentinel4(), oks[i], CM_SYS)
    return [
        fx.Vector.from_elements([cat[4 * i + e] for e in range(4)], fx.Int32)
        for i in range(n)
    ], f2
