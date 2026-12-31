# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A CTA's identity, the grid barrier between phases and the split-K fold's
last-arriver count.

The grid barrier counts arrivals on `STRIPES` counters, a cache line each. The k-th
barrier of a launch waits for `PER_STRIPE * k` on every stripe, so a launch starts from
zeroed counters: launches alternate between two slots, and each zeroes the other.
Every CTA must take every barrier, one CTA a CU, all co-resident.

Every wait is bounded by `WAIT_TICKS`. A CTA that gives up records where and sets
FAILED; all later waits then exit at once.
"""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl.expr import const_expr, rocdl
from flydsl.expr.typing import T, as_ir_value

from vllm.models.qwen4_exp.amd.specialized_decode.wide.abi import (
    FAILED,
    RECORD_WORDS,
    SITE_GRID,
    WAIT_TICKS,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.common.ops import (
    CM_DEV,
    CM_SYS,
    atomic_add,
    drain_stores,
    ld,
    memrealtime,
    st,
    traced,
    uniform,
    unlikely,
)
from vllm.models.qwen4_exp.amd.specialized_decode.wide.layout import BLOCKS, WAVES

STRIPES = 64  # arrival counters: wave 0's lanes poll them all at once
STRIPE_WORDS = 64  # one 256-byte line a counter
PER_STRIPE = BLOCKS // STRIPES
SLOT_WORDS = STRIPES * STRIPE_WORDS  # a launch slot's barrier counters
FOLD_BASE = 2 * SLOT_WORDS  # the fold counters follow both slots' stripes
FOLD_STRIDE = 16  # a fold counter's words: one 64-byte line
FOLD_COUNTERS = 512


def sync_words() -> int:
    """i32 words of a rank's sync buffer: two launch slots, then the fold
    counters."""
    return FOLD_BASE + FOLD_COUNTERS * FOLD_STRIDE


class TraceInvariant:
    """A handle never reassigned inside traced control flow: FlyDSL carries any
    local that is subscripted or has a method called in a dynamic loop or
    branch, and these reference only values defined before it, so they carry
    no IR values and rebuild as themselves."""

    def __extract_to_ir_values__(self):
        return []

    @classmethod
    def __construct_from_ir_values__(cls, values, exemplar):
        return exemplar


class Grid(TraceInvariant):
    """A CTA's identity and its synchronization words (byte addresses).

    `sync` / `sync_next`: this launch's barrier slot and the next one's; `scratch`: an
    LDS word for verdicts; `launch`: `abi.launch_id`, a trace-time int for the
    records; `sh`: the build's sizes (`layout.Shard`); `far_give_up`: a grid barrier's
    give-up code goes behind the rest of the launch's."""

    def __init__(
        self,
        tid,
        bid,
        sync,
        sync_next,
        folds,
        health,
        scratch,
        layer=0,
        launch=0,
        sh=None,
        far_give_up=False,
    ):
        self.sh, self.far_give_up = sh, far_give_up
        self.tid = fx.Int32(tid)
        self.bid = fx.Int32(bid)
        self.lane = self.tid % fx.Int32(64)
        self.wave = self.tid // fx.Int32(64)
        self.sync = fx.Int64(sync)
        self.sync_next = fx.Int64(sync_next)
        self.folds = fx.Int64(folds)
        self.health = fx.Int64(health)
        self.scratch = scratch
        self.layer = fx.Int32(layer)
        self.launch = launch
        # the launch's grid barriers so far: `base` (`at`) and a trace-time count
        self.base, self.barriers = None, 0
        self.claims: list = []  # what the folds since the last one hold (`claim`)
        # the arrival stripe: the XCD the CTA runs on (CTAs are dispatched
        # round-robin over the 8 XCDs), then its rank there
        self.stripe = (self.bid % fx.Int32(8)) * fx.Int32(8) + (
            self.bid // fx.Int32(8)
        ) % fx.Int32(8)
        # where a phase of few independent items runs item i: CTA i % BLOCKS, wave
        # i // BLOCKS, so one wave a CU loads first. ``mirror`` counts from the other
        # end, for a phase that shares the CTAs with another. Loop
        # ``range(g.spread, items, BLOCKS * WAVES)``.
        self.spread = self.wave * fx.Int32(BLOCKS) + self.bid
        self.mirror = (fx.Int32(WAVES - 1) - self.wave) * fx.Int32(BLOCKS) + (
            fx.Int32(BLOCKS - 1) - self.bid
        )

    def at(self, base, barriers: int = 0):
        """The code from here on runs behind `base` (Int32) + `barriers` grid
        barriers: a piece of code that runs behind different numbers of them."""
        self.base, self.barriers = base, barriers
        self.claims.clear()

    def claim(self, what, first: int, count: int):
        """A fold holds `count` words from `first` of `what` (its counters, or its
        partials' address) until the next grid barrier. A second fold could reach
        them before the first is done: its arrivals would count as the first's, its
        partials overwrite them. The build fails instead."""
        address = not isinstance(what, str)
        what = as_ir_value(what) if address else what
        for other, lo, hi in self.claims:
            if isinstance(other, str) == address:
                continue
            # a FlyDSL value's own `==` is an instruction
            same = ir.Value.__eq__(other, what) if address else other == what
            if same and first < hi and lo < first + count:
                raise ValueError(
                    f"two folds of one phase share words {max(first, lo)} to "
                    f"{min(first + count, hi) - 1} of "
                    f"{'their partials' if address else what}"
                )
        self.claims.append((what, first, first + count))


@traced
def give_up(g, site, seen, target, behind=None):
    """A wait that timed out: this CTA's record (once, `abi.RECORD_FIELDS`),
    then FAILED. `behind`: a grid barrier's ballot of stripes behind."""
    rec = (g.bid + 1) * RECORD_WORDS
    lo = hi = fx.Int32(0)
    if const_expr(behind is not None):
        lo = fx.Int32(behind & fx.Int64(0xFFFFFFFF))
        hi = fx.Int32(behind >> fx.Int64(32))
    if ld(g.health, rec, fx.Int32, cm=CM_SYS) == 0:
        at = fx.Int32(memrealtime() & fx.Int64(0x7FFFFFFF))
        words = [fx.Int32(1), fx.Int32(site), fx.Int32(seen), fx.Int32(target)]
        st(g.health, rec, fx.Vector.from_elements(words, fx.Int32), cm=CM_SYS)
        tail = [g.bid, at, g.layer, fx.Int32(g.launch)]
        st(g.health, rec + 4, fx.Vector.from_elements(tail, fx.Int32), cm=CM_SYS)
        mask = [lo, hi, fx.Int32(0), fx.Int32(0)]
        st(g.health, rec + 8, fx.Vector.from_elements(mask, fx.Int32), cm=CM_SYS)
    rocdl.s_waitcnt(vmcnt=0)
    st(g.health, FAILED, fx.Int32(1), cm=CM_SYS)


def failed(g):
    return ld(g.health, FAILED, fx.Int32, cm=CM_SYS) != fx.Int32(0)


@traced
def prologue(g):
    """The launch's first act: CTA 0 zeroes the next launch's barrier slot."""
    if (g.bid == 0) & (g.tid < STRIPES):
        st(g.sync_next, g.tid * STRIPE_WORDS, fx.Int32(0), cm=CM_DEV)


@traced
def _poll_stripes(g, target):
    """Wave 0: poll every stripe until all reached `target`, bounded. A rank
    that failed before this barrier does not wait; one that fails while this
    CTA waits lets it time out on its own (the poll loop stays one load)."""
    lane_word = g.lane * STRIPE_WORDS  # the descriptor base stays wave-uniform
    t0 = memrealtime()
    seen = ld(g.sync, lane_word, fx.Int32, cm=CM_DEV)
    behind = fx.Int64(rocdl.ballot(T.i64, (seen < target).ir_value()))
    why = failed(g).select(fx.Int32(2), fx.Int32(0))
    while (behind != fx.Int64(0)) & (why == 0):
        seen = ld(g.sync, lane_word, fx.Int32, cm=CM_DEV)
        behind = fx.Int64(rocdl.ballot(T.i64, (seen < target).ir_value()))
        late = memrealtime() - t0 > fx.Int64(WAIT_TICKS)
        why = late.select(fx.Int32(1), fx.Int32(0))
    late = (why == 1) & (g.lane == 0)
    late = unlikely(late) if g.far_give_up else late
    if late:
        give_up(g, SITE_GRID, seen, target, behind)


def grid_sync(g, between=None):
    """Make every CTA's stores visible to every CTA and wait for all of them.
    `between()` runs after the arrival, before the wait, and its result is returned: it
    may only load data no CTA writes, or work in the CTA's own LDS."""
    g.barriers += 1
    arrive(g)
    out = None if between is None else between()
    wait(g)
    return out


@traced
def arrive(g):
    """`grid_sync`'s first half."""
    g.claims.clear()
    drain_stores()
    fx.barrier()
    if g.tid == 0:
        atomic_add(g.sync + fx.Int64(g.stripe * (STRIPE_WORDS * 4)), 1)


def wait(g):
    """`grid_sync`'s second half."""
    if g.base is None:
        _wait(g, fx.Int32(g.barriers * PER_STRIPE))
    else:
        _wait(g, (g.base + fx.Int32(g.barriers)) * fx.Int32(PER_STRIPE))


@traced
def _wait(g, target):
    if uniform(g.wave) == 0:
        _poll_stripes(g, target)
    fx.barrier()
    fx.memory_fence(syncscope="workgroup", ordering=fx.AtomicOrdering.Acquire)


@traced
def fold_arrive(g, counter, arrivals):
    """A split-K unit's arrival at fold counter `counter` after its partials:
    True on the CTA that arrives last of `arrivals`, which resets the counter.
    A later fold may reuse the counter and the partials only after a grid barrier:
    folds of one phase need their own."""
    drain_stores()
    fx.barrier()
    if g.tid == 0:
        addr = g.folds + fx.Int64(counter * (FOLD_STRIDE * 4))
        old = atomic_add(addr, 1)
        last = old == fx.Int32(arrivals - 1)
        if last:
            st(addr, 0, fx.Int32(0), cm=CM_DEV)
        fx.ptr_store(last.select(fx.Int32(1), fx.Int32(0)), g.scratch)
    fx.barrier()
    verdict = fx.ptr_load(g.scratch) != fx.Int32(0)
    fx.barrier()
    return verdict
