# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at a526f0d, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/mono/device/sync.py
"""The tagged mailbox: hand-offs between the CTAs of one GPU (device scope) and
between GPUs (system scope), every address a named region (``Addr``) recorded
when the kernel is traced (``trace``)."""

from __future__ import annotations

from dataclasses import dataclass

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.kimi_k3.amd.specialized_decode.mono.abi import (
    FAILED,
    RECORD_WORDS,
    WAIT_SECONDS,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    CM_SYS,
    bf16_pair,
    ld_i32,
    memrealtime,
    rsrc,
    traced,
    uniform,
    unlikely,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import (
    Space,
    k2sync,
    note,
)

POLL_MAX = 12  # mailbox specs polled per batch (bounds live registers)

WAIT_TICKS = WAIT_SECONDS * 100_000_000  # s_memrealtime ticks at 100 MHz
# (``plan.k2sync``) a pending wait checks the health word and its deadline this
# often, not every poll: the poll loop is then the payload loads alone, and the
# polling threads of every CTA stop hammering the one health word system-scope
CHECK_POLLS = 64


@traced
def _check_first(load_all, pending, health, alarm, region_id, index, tag, initial):
    """Keep the initial tag check outside the retry loop.

    The compiler can use a partial vmcnt here. Joining the loop before
    checking the tags makes it drain younger, independent weight reads.
    A stale batch uses the normal bounded wait and failure reporting.
    """
    v = initial
    if pending(initial):
        rocdl.s_sleep(1)
        v = _spin(load_all, pending, health, alarm, region_id, index, tag)
    return v


@traced
def _spin(load_all, pending, health, alarm, region_id, index, tag):
    """Re-issue ``load_all`` until ``pending`` clears, for at most WAIT_TICKS, and
    not at all once this rank has failed (``health`` word FAILED), so a failed
    step runs to its end instead of hanging. A side-effecting op in the loop keeps
    the loads from being hoisted.

    A CTA's first give-up is recorded in its ``health`` record; it then raises the
    output rank's flag for this rank (``alarm``) and drains that store before it
    sets FAILED, so no later store of this rank's can overtake the flag."""
    if const_expr(k2sync()):
        v, why = _spin_cheap(load_all, pending, health)
    else:
        t0 = memrealtime()
        v = load_all()
        why = fx.Int32(0)  # 1: timed out, 2: the rank had failed
        while pending(v) & (why == 0):
            rocdl.s_sleep(1)
            v = load_all()
            failed = ld_health(health, FAILED) != 0
            late = memrealtime() - t0 > WAIT_TICKS
            why = failed.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
    # The timeout record is cold: out of line when the run kernel asks.
    timed_out = why == 1
    if const_expr(_UNLIKELY_TIMEOUT[0]):
        timed_out = unlikely(timed_out)
    if timed_out:
        bid = fx.block_idx.x
        rec = (bid + 1) * RECORD_WORDS
        if ld_health(health, rec) == 0:
            at = fx.Int32(memrealtime() & 0x7FFFFFFF)
            record = [1, region_id, index, tag, v[1], bid, at, 0]
            for h in range_constexpr(2):  # 16 B a store
                bo.buffer_store(
                    fx.Vector.from_elements(
                        [fx.Int32(w) for w in record[4 * h : 4 * h + 4]], fx.Int32
                    ),
                    rsrc(health),
                    rec + 4 * h,
                    cache_modifier=CM_SYS,
                )
        bo.buffer_store(fx.Int32(1), rsrc(alarm), 0, cache_modifier=CM_SYS)
        rocdl.s_waitcnt(vmcnt=0)
        bo.buffer_store(fx.Int32(1), rsrc(health), FAILED, cache_modifier=CM_SYS)
    return v


# Set by mono.run's run kernel during its trace: [spin timeout record] through
# unlikely (layout only).
_UNLIKELY_TIMEOUT = [False]

# K31_CODE_PREWARM: callable(lane, bid) set by mono.run's run kernel while it is
# traced (None = off); the layer loop's wave 7 calls it at the top of every layer
# to refresh the code image's L2 residency.
_CODE_PREWARM = [None]


@traced
def _spin_cheap(load_all, pending, health):
    """(``plan.k2sync``) ``_spin``'s wait, its fail-stop and deadline checked
    every CHECK_POLLS polls: a wait the data reaches within that many polls
    checks nothing, and the deadline runs from the first check (WAIT_TICKS is
    seconds, the polls microseconds). Returns (the words, why)."""
    v = load_all()
    why = fx.Int32(0)  # 1: timed out, 2: the rank had failed
    polls = fx.Int32(0)
    t0 = fx.Int64(0)
    while pending(v) & (why == 0):
        rocdl.s_sleep(1)
        v = load_all()
        polls = uniform(polls + 1)
        if (polls & (CHECK_POLLS - 1)) == 0:
            now = memrealtime()
            t0 = (polls == CHECK_POLLS).select(now, t0)
            failed = ld_health(health, FAILED) != 0
            late = now - t0 > WAIT_TICKS
            why = failed.select(fx.Int32(2), late.select(fx.Int32(1), fx.Int32(0)))
    return v, why


@traced
def stall(fault_rank, fault_epoch, fault_layer, ticks, rank, epoch, layer, cta=0):
    """The fault hook (tests only): CTA ``cta`` of rank ``fault_rank`` stalls
    ``ticks`` once, in the launch for slot ``fault_layer`` of the step at epoch
    ``fault_epoch``."""
    if (
        (rank == fault_rank)
        & (uniform(ld_i32(epoch, 0)) == fault_epoch)
        & (layer == fault_layer)
        & (fx.block_idx.x == cta)
    ):
        t0 = memrealtime()
        now = memrealtime()
        while now - t0 < ticks:
            rocdl.s_sleep(127)
            now = memrealtime()


def ld_health(health, i):
    return fx.Int32(
        bo.buffer_load(rsrc(health), i, vec_width=1, dtype=T.i32, cache_modifier=CM_SYS)
    )


@dataclass(frozen=True)
class Addr:
    """A mailbox region's address: the region's name and space, recorded when the
    kernel is traced (``trace``), and the traced address. The space also
    sets the hand-off's scope: device for SCRATCH, system for PEER."""

    region: str
    space: Space
    value: object


def sreg(base, offset, region):
    """Scratch region ``region`` at byte ``offset`` of ``base``."""
    return Addr(region, Space.SCRATCH, base + fx.Int64(offset))


def preg(base, offset, region):
    """Peer-symmetric region ``region`` at byte ``offset`` of a rank's buffer
    ``base``."""
    return Addr(region, Space.PEER, base + fx.Int64(offset))


def shift(a, delta):
    """``a`` moved by ``delta`` bytes (a traced or Python integer), same region."""
    return Addr(a.region, a.space, a.value + delta)


# the store / load cache policy of a hand-off in each space
_SCOPE_CM = {Space.SCRATCH: CM_DEV, Space.PEER: CM_SYS}


def _noted(a, kind):
    note(a.region, a.space, kind)
    return a.value


def _tag_triplet(words, op):
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [fx.Int32(w).ir_value() for w in words],
            op + " $0, $1, $2, $3",
            "=v,v,v,v",
            has_side_effects=False,
        )
    )


def _tag_tree(words, op):
    while len(words) > 1:
        if len(words) == 2:
            words = words + [words[-1]]  # min and max are idempotent
        n = len(words) // 3 * 3
        words = [_tag_triplet(words[i : i + 3], op) for i in range(0, n, 3)] + words[n:]
    return words[0]


def _tags_pending(v, nw, tag):
    # Odd words only. Both unsigned extrema equal tag iff every tag in
    # this lane's batch matches, including when stale tags straddle it.
    tags = [v[i] for i in range(1, nw, 2)]
    lo = _tag_tree(tags, "v_min3_u32")
    hi = _tag_tree(tags, "v_max3_u32")
    return (lo != tag) | (hi != tag)


class Mailbox:
    """Tagged-pair hand-off between CTAs (device scope) and GPUs (system scope).

    Every 32-bit value is stored next to this launch's tag; a consumer
    polls the payload until all tags match, so a hand-off costs one round trip
    (no store drain, no separate flag). The tag is ``layer + 1``: it tells the
    layers of one step apart, and the runner zeroes every mailbox at a step's
    start (``StepMailboxes.begin_step``), so a pair from an earlier step never
    carries a live tag. Every address is an ``Addr``: its space picks the scope.
    """

    def __init__(self, layer, health, alarm, region_ids, *, tag_tree=False):
        """``health``: this rank's health words (FAILED, then a wait record a
        CTA); ``alarm``: this rank's flag word on the output rank;
        ``region_ids``: region name -> the id a record names it by."""
        self.tag = layer + 1
        self.health = health
        self.alarm = alarm
        self.region_ids = region_ids
        self.tag_tree = tag_tree

    def put(self, a, i, v):
        bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
        bo.buffer_store(
            fx.Vector.from_elements([bits, self.tag], fx.Int32),
            rsrc(_noted(a, "put")),
            i * 2,
            cache_modifier=_SCOPE_CM[a.space],
        )

    def put_bf(self, a, i, vs):
        """Elements i .. i+len(vs) (2 or 4, i aligned) as packed bf16 pairs, one
        store."""
        words = []
        for j in range_constexpr(len(vs) // 2):
            words += [bf16_pair(vs[2 * j], vs[2 * j + 1]).bitcast(fx.Int32), self.tag]
        bo.buffer_store(
            fx.Vector.from_elements(words, fx.Int32),
            rsrc(_noted(a, "put")),
            i,
            cache_modifier=_SCOPE_CM[a.space],
        )

    def put_words(self, a, i, words):
        """Raw 32-bit words (1 or 2) at pairs i.. as (word, tag). Integer payloads
        (fp8 words) must come this way: through an f32 value a NaN bit pattern is
        not kept."""
        vals = []
        for w in words:
            vals += [fx.Int32(w), self.tag]
        bo.buffer_store(
            fx.Vector.from_elements(vals, fx.Int32),
            rsrc(_noted(a, "put")),
            i * 2,
            cache_modifier=_SCOPE_CM[a.space],
        )

    def poll(self, specs, batch=POLL_MAX, *, issue=False, initial=None):
        """Batched poll of pairs ``specs`` = [(Addr, pair index, npairs in {1, 2})],
        all of one space.

        All pairs are re-loaded together while any tag is stale, so a batch costs
        one round trip after its last producer lands. Returns the value words.

        For a single batch, issue=True returns the raw words, tags included.
        Pass them back as initial to the identical poll in the same generation.
        Only the completed poll may expose payloads to consumers.
        """
        if issue or initial is not None:
            assert 0 < len(specs) <= batch
            assert not (issue and initial is not None)
        if const_expr(len(specs) == 0):
            return []
        if const_expr(len(specs) > batch):
            return self.poll(specs[:batch], batch) + self.poll(specs[batch:], batch)
        spaces = {a.space for a, _, _ in specs}
        assert len(spaces) == 1, f"one poll batch spans {spaces}"
        cm = _SCOPE_CM[spaces.pop()]
        bases = [_noted(a, "poll") for a, _, _ in specs]
        tag = self.tag

        def load_all():
            words = []
            for b, (_, i, n) in zip(bases, specs):
                w = fx.Vector(
                    bo.buffer_load(
                        rsrc(b),
                        fx.Int32(i) * 2,
                        vec_width=2 * n,
                        dtype=T.i32,
                        cache_modifier=cm,
                    )
                )
                words += [w[e] for e in range(2 * n)]
            return fx.Vector.from_elements(words, fx.Int32)

        nw = sum(2 * n for _, _, n in specs)

        def pending(v):
            if self.tag_tree and nw >= 12:
                return _tags_pending(v, nw, tag)
            bad = v[1] != tag
            for e in range_constexpr(3, nw, 2):
                bad = bad | (v[e] != tag)
            return bad

        rid = self.region_ids.get(specs[0][0].region, -1)
        if issue:
            return load_all()
        if initial is not None:
            v = _check_first(
                load_all,
                pending,
                self.health,
                self.alarm,
                rid,
                specs[0][1],
                tag,
                initial,
            )
        else:
            v = _spin(load_all, pending, self.health, self.alarm, rid, specs[0][1], tag)
        outs, e = [], 0
        for _, _, n in specs:
            outs.append([v[e + 2 * q] for q in range(n)])
            e += 2 * n
        return outs


@traced
def publish(put, a, i, v, who):
    """This CTA's plain stores made readable by every CTA, then (thread ``who``)
    the mailbox pair (``a``, i) := v. The stores are drained first: a flag may
    not overtake the data it announces, and a workgroup-scope release fence does
    not wait for them (LLVM's AMDGPU memory model omits vmcnt outside tgsplit
    mode: the workgroup's waves share one CU, the readers here do not)."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if who:
        put(a, i, v)


# ---------------------------------------------------------------- sentinel all-reduce
# (``layer.OPT_SENTS``)
# Push: plain bf16 pair words into the receiver's region, which holds the
# sentinel (all ones, a -NaN pair; a pushed word equal to it is remapped).
# Read: poll off the sentinel, sum, re-arm. Regions alternate by layer parity
# (``layer.sent_layout``), so a word is re-pushed only after its reader ended.
SENT = -1
SENT_NAN = -4128832  # 0xFFC0FFC0


def sent_word(w):
    """A pushed bf16-pair word (an f32-typed ``bf16_pair``), never the
    sentinel."""
    w = w.bitcast(fx.Int32) if isinstance(w, fx.Float32) else fx.Int32(w)
    return (w == fx.Int32(SENT)).select(fx.Int32(SENT_NAN), w)


def put_sent(a, i, word):
    """Word ``i`` of the peer sentinel region ``a`` := ``word`` (``sent_word``),
    system scope."""
    bo.buffer_store(
        fx.Int32(word), rsrc(_noted(a, "put")), i, cache_modifier=_SCOPE_CM[a.space]
    )


def poll_sent4(mb, a, starts):
    """System-scope sentinel polling for eight groups of four adjacent words."""
    base = _noted(a, "poll")
    cm = _SCOPE_CM[a.space]

    def load_all():
        words = []
        for i in starts:
            v = fx.Vector(
                bo.buffer_load(
                    rsrc(base), fx.Int32(i), vec_width=4, dtype=T.i32, cache_modifier=cm
                )
            )
            words.extend([v[0], v[1], v[2], v[3]])
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        bad = v[0] == fx.Int32(SENT)
        for i in range(1, len(starts) * 4):
            bad = bad | (v[i] == fx.Int32(SENT))
        return bad

    rid = mb.region_ids.get(a.region, -1)
    return _spin(load_all, pending, mb.health, mb.alarm, rid, fx.Int32(starts[0]), SENT)


def rearm_sent4(a, starts):
    """Re-arm exactly the aligned dwords this lane consumed with poll_sent4."""
    base = _noted(a, "put")
    zero = fx.Vector.filled(4, SENT, fx.Int32)
    for i in starts:
        bo.buffer_store(
            zero, rsrc(base), fx.Int32(i), cache_modifier=_SCOPE_CM[a.space]
        )


def poll_sent(mb, a, idxs, lives=None, rearm=True):
    """Poll words ``idxs`` of this rank's sentinel region ``a`` until none is
    the sentinel (with fail-stop), then re-arm them. ``lives``: dead indices
    are not waited for or re-armed. A read is destructive: one thread a word.
    ``rearm=False``: the caller re-arms later (``rearm_sent``)."""
    base = _noted(a, "poll")
    cm = _SCOPE_CM[a.space]
    n = len(idxs)
    if const_expr(n == 1):
        idxs = [idxs[0], idxs[0]]  # _spin's record reads v[1]
        if const_expr(lives is not None):
            lives = [lives[0], lives[0]]

    one = const_expr(n == 1 and k2sync())

    def load_all():
        words = [
            fx.Int32(
                bo.buffer_load(
                    rsrc(base),
                    fx.Int32(i),
                    vec_width=1,
                    dtype=T.i32,
                    cache_modifier=cm,
                )
            )
            # (``plan.k2sync``) a single word loaded once, kept twice
            for i in (idxs[:1] if one else idxs)
        ]
        if const_expr(one):
            words = [words[0], words[0]]
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        bad = None
        for e in range_constexpr(len(idxs)):
            b = v[e] == fx.Int32(SENT)
            if const_expr(lives is not None):
                b = b & lives[e]
            bad = b if bad is None else bad | b
        return bad

    rid = mb.region_ids.get(a.region, -1)
    v = _spin(load_all, pending, mb.health, mb.alarm, rid, fx.Int32(idxs[0]), SENT)
    if const_expr(rearm):
        rearm_sent(a, idxs[:n], None if lives is None else lives[:n], noted=False)
    return [v[e] for e in range(n)]


def rearm_sent(a, idxs, lives=None, noted=True):
    """Words ``idxs`` of this rank's sentinel region ``a`` := the sentinel (a
    dead index skipped), after this thread read them (``poll_sent``)."""
    base = _noted(a, "put") if noted else a.value
    cm = _SCOPE_CM[a.space]
    for e in range_constexpr(len(idxs)):
        if const_expr(lives is None):
            bo.buffer_store(
                fx.Int32(SENT), rsrc(base), fx.Int32(idxs[e]), cache_modifier=cm
            )
        else:
            _rearm(base, idxs[e], lives[e], cm)


@traced
def _rearm(base, i, live, cm):
    if live:
        bo.buffer_store(fx.Int32(SENT), rsrc(base), fx.Int32(i), cache_modifier=cm)
