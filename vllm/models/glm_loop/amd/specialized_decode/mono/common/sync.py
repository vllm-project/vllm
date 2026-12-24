# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from ROCm/ATOM (https://github.com/ROCm/ATOM) at 97359d6, MIT License,
# Copyright (C) 2026, Advanced Micro Devices, Inc.:
# atom/mono/device/sync.py
"""The tagged mailbox between CTAs (device scope) and GPUs (system scope)."""

import flydsl.compiler as flyc
import flydsl.expr as fx
import msgspec
from flydsl.expr import const_expr, gpu, rocdl

from vllm.models.deepseek_v4.amd.mono.common.ops import memrealtime, uniform
from vllm.models.deepseek_v4.amd.mono.common.sync import Space
from vllm.models.glm_loop.amd.specialized_decode.mono.common import guard
from vllm.models.glm_loop.amd.specialized_decode.mono.common.ops import wait_vmem

CHECK_POLLS = 64  # a pending wait checks its deadline and the failure flags this often


def _first_load(load_all, first):
    """`first` when the first load is in flight already, else `load_all()` (plain
    Python: the choice is made at trace time)."""
    return load_all() if first is None else first


@flyc.jit
def _spin(load_all, pending, guarded=True, first=None):
    """Re-issue `load_all` until `pending` clears (`first`: the first load's
    words, issued already).

    Under a guard (`guard.scope`) the wait also stops once its deadline passes
    or once this GPU or a peer failed: a timeout sets the error word and the
    peers' flags, a failure seen elsewhere sets the `peer` word, and then the
    launch stops (`guard.stop_launch`): it never runs on with words that did not
    come. `guarded=False`: a wait the guard need not bound"""
    g = guard.current()
    if const_expr(g is None or not guarded):
        v = _first_load(load_all, first)
        while pending(v):
            rocdl.s_sleep(1)
            v = load_all()
        return v
    site = g.next_site()
    # bound before the traced loops: a local whose method a loop calls becomes loop state
    deadline_of, stopped, fail, note_peer = g.deadline, g.stopped, g.fail, g.note_peer
    v = _first_load(load_all, first)
    if const_expr(g.stop and g.fault_site != site):
        # a failed check stops the launch inside the loop, so the loop carries no stop
        # value: one copies the polled words every poll and spills at large batches
        scalar_deadline, has_peers = g.scalar_deadline, g.has_peers
        t0 = fx.Int64(0)
        polls = fx.Int32(0)
        while pending(v):
            rocdl.s_sleep(1)
            v = load_all()
            polls = uniform(polls + 1)
            if (polls & (CHECK_POLLS - 1)) == 0:
                now = memrealtime()
                t0 = (polls == CHECK_POLLS).select(now, t0)
                if fx.Int32((now - t0) >> guard.TICK_SHIFT) > scalar_deadline():
                    fail(site)
                # a failed wait on this GPU has stopped the launch already
                if const_expr(has_peers):
                    if stopped():
                        note_peer()
        return v
    stop = fx.Int32(0)  # 1: this wait timed out; 2: a failure elsewhere
    if const_expr(g.fault_site == site):
        # a `fault_site` test build: once armed, this rank stalls here until the deadline
        armed = g.armed()
        t0 = memrealtime()
        deadline = deadline_of()
        while armed & (stop == 0):
            rocdl.s_sleep(1)
            v = load_all()
            late = (memrealtime() - t0) > deadline
            stop = late.select(fx.Int32(1), stopped().select(fx.Int32(2), fx.Int32(0)))
    # a wait the data reaches within CHECK_POLLS polls checks nothing; the deadline
    # runs from the first check
    t0 = fx.Int64(0)
    polls = fx.Int32(0)
    while pending(v) & (stop == 0):
        rocdl.s_sleep(1)
        v = load_all()
        polls = polls + 1
        if (polls & (CHECK_POLLS - 1)) == 0:
            now = memrealtime()
            t0 = (polls == CHECK_POLLS).select(now, t0)
            late = (now - t0) > deadline_of()
            stop = late.select(fx.Int32(1), stopped().select(fx.Int32(2), fx.Int32(0)))
    if stop == 1:
        fail(site)
    if stop == 2:
        note_peer()
    return v


class Addr(msgspec.Struct, frozen=True):
    """A mailbox region's name, space and traced address; the space sets the scope."""

    region: str
    space: Space
    value: object


def shift(a, delta):
    """`a` moved by `delta` bytes (a traced or Python integer), same region."""
    return Addr(a.region, a.space, a.value + delta)


@flyc.jit
def publish(put, a, i, v, who):
    """Drain this CTA's plain stores, then store mailbox pair (`a`, i) := v from thread `who`."""
    wait_vmem()
    gpu.barrier()
    if who:
        put(a, i, v)
