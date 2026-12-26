# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/mono/device/sync.py; `_spin_first` from 0d1da623 kernels/mailbox.py
"""The tagged mailbox: hand-offs between the CTAs of one GPU (device scope) and
between GPUs (system scope), every address a named region (`Addr`)."""

from dataclasses import dataclass
from enum import Enum
from typing import cast

import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr, rocdl
from flydsl.expr.typing import T

from vllm.models.deepseek_v41.amd.mono.common.arch import GFX942
from vllm.models.deepseek_v41.amd.mono.common.ops import (
    CM_DEV,
    CM_SYS,
    bf16_pair,
    rsrc,
    traced,
)
from vllm.models.deepseek_v41.amd.mono.common.plan import (
    BLOCKS,
    FLUSH_GROUP,
    PEER_FINE,
)
from vllm.models.deepseek_v41.amd.mono.common.waits import (
    WAIT_ERR_DENSE_POLL,
    WAIT_ERR_UNCLASSIFIED,
)

POLL_MAX = 12  # mailbox specs polled per batch (bounds live registers)
# Re-polls of a tagged hand-off before the wait sets the sticky error word.
# The same bound as K1's index-projection part wait (stages/ixp.py:52): long
# enough for a rank's first launch of a width, short of the GPU hang timeout.
WAIT_SPIN_LIMIT = 1 << 22


@traced
def flag_error(err, code=WAIT_ERR_UNCLASSIFIED):
    """Set the sticky wait error word at raw device address `err` to the
    wait's code (`common/waits.py`), so the word names the timed-out wait."""
    bo.buffer_store(fx.Int32(code), rsrc(err), 0, cache_modifier=CM_SYS)


@traced
def _spin(
    load_all, pending, limit=WAIT_SPIN_LIMIT, err=None, err_code=WAIT_ERR_UNCLASSIFIED
):
    """Re-issue `load_all` until `pending` clears or `limit` polls pass; a
    side-effecting op in the loop keeps the loads from being hoisted. A wait
    that reaches the limit sets the sticky error word `err` to `err_code` and
    returns the stale value so the kernel ends instead of spinning forever."""
    v = load_all()
    n = fx.Int32(0)
    while pending(v) & (n < limit):
        rocdl.s_sleep(1)
        v = load_all()
        n = n + fx.Int32(1)
    if const_expr(err is not None) and pending(v):
        flag_error(err, err_code)
    return v


@traced
def _spin_first(
    load_all,
    pending,
    between,
    limit=WAIT_SPIN_LIMIT,
    err=None,
    err_code=WAIT_ERR_UNCLASSIFIED,
):
    """`_spin` with `between()` issued after the first pass: vmcnt counts in
    issue order, so the first check waits for the first pass alone.
    -> (values, `between()`'s result)."""
    v = load_all()
    # scheduling barriers: no load moves across `between`
    llvm.InlineAsmOp(None, [], "", "", has_side_effects=True)
    extra = between()
    llvm.InlineAsmOp(None, [], "", "", has_side_effects=True)
    if pending(v):
        v = _spin(load_all, pending, limit, err, err_code)
    return v, extra


class Space(Enum):
    SCRATCH = "scratch"  # this GPU's memory: device-scope hand-off between CTAs
    PEER = "peer"  # a peer-symmetric region: system-scope hand-off between GPUs


@dataclass(frozen=True, slots=True)
class Addr:
    """A mailbox region's address: the region's name and space, and the traced
    address. The space sets the hand-off's scope: device for SCRATCH, system for
    PEER."""

    region: str
    space: Space
    value: object


def sreg(base, offset, region):
    """Scratch region `region` at byte `offset` of `base`."""
    return Addr(region, Space.SCRATCH, base + fx.Int64(offset))


def preg(base, offset, region):
    """Peer-symmetric region `region` at byte `offset` of a rank's buffer
    `base`."""
    return Addr(region, Space.PEER, base + fx.Int64(offset))


# the store / load cache policy of a hand-off in each space. On fine-grained
# peer memory a peer store is plain: it lands in this XCD's L2 and goes out
# with its line at `peer_flush`.
_SCOPE_CM = {Space.SCRATCH: CM_DEV, Space.PEER: CM_SYS}
_PEER_STORE_CM = 0 if PEER_FINE else CM_SYS
# one L2 writeback for FLUSH_GROUP CTAs of an XCD (`peer_flush_shared`)
SHARED_FLUSH = PEER_FINE and not GFX942 and FLUSH_GROUP > 1 and BLOCKS == 128


def xcc_id():
    """The XCD this CTA runs on (HW_REG_XCC_ID)."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [],
            "s_getreg_b32 $0, hwreg(HW_REG_XCC_ID)",
            "=s",
            has_side_effects=True,
        )
    )


@traced
def peer_flush_shared(counter):
    """`peer_flush` once per FLUSH_GROUP CTAs of an XCD: the writeback covers the
    XCD's whole L2, so the last CTA of a group to arrive does it for all.
    `counter`: the byte address of this launch's word (0 at its start), a
    byte-wide arrival count an XCD. Every CTA of the launch must come here the
    same number of times, and none may wait on a peer in between: on 128 CTAs
    an XCD runs 32 (one a CU), so the last arrival always ends a group. Only
    where `SHARED_FLUSH`; elsewhere `peer_flush`."""
    if const_expr(SHARED_FLUSH):
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if fx.Int32(fx.thread_idx.x) == fx.Int32(0):
            sh = (xcc_id() & fx.Int32(3)) << fx.Int32(3)
            ptr = fx.inttoptr(
                fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), counter
            )
            old = fx.Int32(
                fx.llvm.atomic_add(ptr, fx.Int32(1) << sh, syncscope="agent")
            )
            n = ((old >> sh) & fx.Int32(255)) + fx.Int32(1)
            if (n & fx.Int32(FLUSH_GROUP - 1)) == fx.Int32(0):
                fx.memory_fence(
                    ordering=fx.AtomicOrdering.Release,
                    syncscope=rocdl.SyncScope.OneAs,
                )


def _store_cm(a):
    return _PEER_STORE_CM if a.space is Space.PEER else _SCOPE_CM[a.space]


@traced
def peer_flush():
    """This CTA's peer stores so far made visible to the peers polling them:
    on fine-grained peer memory, a system-scope release, which writes this
    XCD's whole L2 back. Every thread of a CTA that pushed calls it after its
    last push of a stage and before it waits on anything (a poll would
    otherwise wait on peers that wait on the lines still in this L2). The
    waves' stores reach L2 first (vmcnt, then the barrier), so one wave's
    writeback covers them all. No-op on uncached memory."""
    if const_expr(PEER_FINE):
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if fx.Int32(fx.thread_idx.x) < fx.Int32(64):
            fx.memory_fence(
                ordering=fx.AtomicOrdering.Release, syncscope=rocdl.SyncScope.OneAs
            )


class Mailbox:
    """Tagged-pair hand-off between CTAs (device scope) and GPUs (system scope).

    Every 32-bit value is stored next to this launch's tag; a consumer
    polls the payload until all tags match, so a hand-off costs one round trip
    (no store drain, no separate flag). The mono layer's launches tag their
    hand-offs with their epoch (`layer.py`), so a pair from an earlier step
    never carries a live tag. Every address is an `Addr`: its space picks the
    scope.
    """

    def __init__(self, tag, err=None, err_code=WAIT_ERR_UNCLASSIFIED):
        self.tag = tag
        # raw Int64 device address of the runner's sticky wait error word
        self.err = err
        # code written to `err` when this mailbox's wait times out
        self.err_code = err_code
        # (zone Int64 base address, local copy Int32, {region: logical byte offset})
        self.dual = None

    def enable_dual(self, zone, local, offs):
        """Per-IOD dual-copy regions (ATOM numa/dual): `offs` region -> its byte
        offset in the dual zone's logical space (< 1 MiB, one 2 MiB page at
        `zone`). Logical byte x lives at zone + (x >> 13) * 16 KiB + copy * 8 KiB
        + x % 8 KiB: copy 0 on the even 8 KiB runs, copy 1 on the odd ones, one
        of them homed on each I/O die. A put writes both copies (same tag); a
        poll reads the copy `local` (the one homed on the polling CTA's die)."""
        self.dual = (zone, local, dict(offs))

    def _dx(self, a):
        """The logical byte offset of dual region `a`, or None."""
        if self.dual is None or a.space is not Space.SCRATCH:
            return None
        return self.dual[2].get(a.region)

    def _didx(self, x0, w, copy):
        """Element (4 B word) index in the dual zone of the region word `w`
        (traced Int32) of copy `copy` (0 / 1 / traced)."""
        x = fx.Int32(x0) + w * fx.Int32(4)
        return (
            ((x >> fx.Int32(13)) << fx.Int32(12))
            + (fx.Int32(copy) << fx.Int32(11))
            + ((x & fx.Int32(8191)) >> fx.Int32(2))
        )

    def _store(self, a, w, vec, cm):
        """Store `vec` at word index `w` of region `a`: both copies if dual."""
        x0 = self._dx(a)
        if const_expr(x0 is None):
            bo.buffer_store(vec, rsrc(a.value), w, cache_modifier=cm)
        else:
            dual = cast(tuple, self.dual)  # set whenever `x0` is not None
            for c in range_constexpr(2):
                bo.buffer_store(
                    vec, rsrc(dual[0]), self._didx(x0, w, c), cache_modifier=cm
                )

    def put(self, a, i, v):
        bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
        self._store(
            a,
            i * 2,
            fx.Vector.from_elements([bits, self.tag], fx.Int32),
            _store_cm(a),
        )

    def put_bf(self, a, i, vs):
        """Elements i .. i+len(vs) (2 or 4, i aligned) as packed bf16 pairs, one
        store."""
        words = []
        for j in range_constexpr(len(vs) // 2):
            words += [bf16_pair(vs[2 * j], vs[2 * j + 1]).bitcast(fx.Int32), self.tag]
        self._store(a, i, fx.Vector.from_elements(words, fx.Int32), _store_cm(a))

    def put_words(self, a, i, words):
        """Raw 32-bit words (1 or 2) at pairs i.. as (word, tag). Integer payloads
        (fp8 words) must come this way: through an f32 value a NaN bit pattern is
        not kept."""
        vals = []
        for w in words:
            vals += [fx.Int32(w), self.tag]
        self._store(a, i * 2, fx.Vector.from_elements(vals, fx.Int32), _store_cm(a))

    def poll(self, specs, batch=POLL_MAX, mixed=False, between=None):
        """Batched poll of pairs `specs` = [(Addr, pair index, npairs in {1, 2})],
        all of one space.

        All pairs are re-loaded together while any tag is stale, so a batch costs
        one round trip after its last producer lands. Returns the value words
        (with `between`, also its result: `_spin_first`)."""
        assert between is None or 0 < len(specs) <= batch
        if const_expr(len(specs) == 0):
            return []
        if const_expr(len(specs) > batch):
            return self.poll(specs[:batch], batch, mixed) + self.poll(
                specs[batch:], batch, mixed
            )
        spaces = {a.space for a, _, _ in specs}
        assert mixed or len(spaces) == 1, f"one poll batch spans {spaces}"
        cms = [_SCOPE_CM[a.space] for a, _, _ in specs]
        bases = [a.value for a, _, _ in specs]
        x0s = [self._dx(a) for a, _, _ in specs]
        tag = self.tag

        def load_all():
            words = []
            for b, cm, x0, (_, i, n) in zip(bases, cms, x0s, specs):
                if const_expr(x0 is None):
                    rs_, at_ = rsrc(b), fx.Int32(i) * 2
                else:
                    dual = cast(tuple, self.dual)  # set whenever `x0` is not None
                    rs_ = rsrc(dual[0])
                    at_ = self._didx(x0, fx.Int32(i) * 2, dual[1])
                w = fx.Vector(
                    bo.buffer_load(
                        rs_,
                        at_,
                        vec_width=2 * n,
                        dtype=T.i32,
                        cache_modifier=cm,
                    )
                )
                words += [w[e] for e in range(2 * n)]
            return fx.Vector.from_elements(words, fx.Int32)

        nw = sum(2 * n for _, _, n in specs)

        def pending(v):
            bad = v[1] != tag
            for e in range_constexpr(3, nw, 2):
                bad = bad | (v[e] != tag)
            return bad

        if const_expr(between is not None):
            v, extra = _spin_first(
                load_all,
                pending,
                between,
                WAIT_SPIN_LIMIT,
                self.err,
                self.err_code,
            )
        else:
            v = _spin(load_all, pending, WAIT_SPIN_LIMIT, self.err, self.err_code)
        outs, e = [], 0
        for _, _, n in specs:
            outs.append([v[e + 2 * q] for q in range(n)])
            e += 2 * n
        if const_expr(between is not None):
            return outs, extra
        return outs


# ---------------------------------------------------------------- tag-free words
# A peer all-gather of bf16 pairs through the mailbox sends a tag word with every
# 32-bit payload. Where a region is all zero whenever a launch starts, the tag is
# not needed: a word is stored bitwise inverted (0 = not written yet), a consumer
# polls until none of its words is 0, then writes 0 back.
# - 0 stands for the payload 0xFFFFFFFF, two bf16 with every bit set (NaNs with an
#   all-ones payload), which no bf16 sum or rounding of these values produces. Were
#   one to occur, the consumer would spin: a hang, never a wrong value.
# - Every word a launch writes is read, and reset, by that launch on the rank
#   holding it, and the parity double buffer (`layer`) orders the reset before the
#   next same-parity launch's writes, as it does the tags of the tagged regions.
def dense_put(a, i, words):
    """Words (1 or 2) at word `i` of tag-free region `a`, inverted, system scope
    (fine-grained peer memory: plain, then `peer_flush`)."""
    enc = [fx.Int32(w) ^ fx.Int32(-1) for w in words]
    v = enc[0] if len(enc) == 1 else fx.Vector.from_elements(enc, fx.Int32)
    bo.buffer_store(v, rsrc(a.value), i, cache_modifier=_PEER_STORE_CM)


# Re-polls (back to back, `s_sleep 1` apart) before a tag-free wait gives up: the
# largest Int32, minutes, far longer than ranks can be apart at a step width's
# first launch (each compiles or loads its kernels then); only a lost word should
# time out. One loop: the poll loop is inlined at every wait.
DENSE_SPIN_LIMIT = (1 << 31) - 1


@traced
def _spin_bounded(load_all, pending):
    """`_spin`, giving up after DENSE_SPIN_LIMIT re-polls."""
    v = load_all()
    spins = fx.Int32(0)
    while pending(v) & (spins < DENSE_SPIN_LIMIT):
        rocdl.s_sleep(1)
        v = load_all()
        spins = spins + 1
    return v


@traced
def _flag_if(bad, err, code=WAIT_ERR_DENSE_POLL):
    """The sticky error word `err` := `code` where `bad`."""
    if bad:
        bo.buffer_store(fx.Int32(code), rsrc(err.value), 0, cache_modifier=CM_SYS)


def dense_poll(specs, batch=POLL_MAX, err=None, err_code=WAIT_ERR_DENSE_POLL):
    """`Mailbox.poll` of tag-free words: specs = [(Addr, word index, nwords in
    {1, 2})]. Re-loads all until none is 0 (one round trip after the last
    producer lands), zeroes the words read, and returns them decoded."""
    if const_expr(len(specs) == 0):
        return []
    if const_expr(len(specs) > batch):
        return dense_poll(specs[:batch], batch, err, err_code) + dense_poll(
            specs[batch:], batch, err, err_code
        )
    nw = sum(n for _, _, n in specs)

    def load_all():
        words = []
        for a, i, n in specs:
            r = bo.buffer_load(
                rsrc(a.value),
                fx.Int32(i),
                vec_width=n,
                dtype=T.i32,
                cache_modifier=CM_SYS,
            )
            words += [fx.Int32(r)] if n == 1 else [fx.Vector(r)[e] for e in range(n)]
        return fx.Vector.from_elements(words, fx.Int32)

    def pending(v):
        bad = v[0] == fx.Int32(0)
        for e in range_constexpr(1, nw):
            bad = bad | (v[e] == fx.Int32(0))
        return bad

    # bounded: past DENSE_SPIN_LIMIT re-polls the sticky error word `err` (an
    # Addr; the runner asserts it is 0) is set and the stale words are taken
    v = _spin_bounded(load_all, pending)
    if const_expr(err is not None):
        _flag_if(pending(v), err, err_code)
    outs, e = [], 0
    for a, i, n in specs:
        zero = (
            fx.Int32(0)
            if n == 1
            else fx.Vector.from_elements([fx.Int32(0)] * n, fx.Int32)
        )
        bo.buffer_store(zero, rsrc(a.value), i, cache_modifier=CM_SYS)
        outs.append([v[e + q] ^ fx.Int32(-1) for q in range(n)])
        e += n
    return outs


@traced
def publish(put, a, i, v, who):
    """This CTA's plain stores made readable by every CTA, then (thread `who`)
    the mailbox pair (`a`, i) := v. The stores are drained first: a flag may
    not overtake the data it announces, and a workgroup-scope release fence does
    not wait for them (LLVM's AMDGPU memory model omits vmcnt outside tgsplit
    mode: the workgroup's waves share one CU, the readers here do not)."""
    rocdl.s_waitcnt(vmcnt=0)
    gpu.barrier()
    if who:
        put(a, i, v)
