# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device helpers shared by the Qwen4 MoE megakernel's kernels: cross-rank
signals and waits, indexing of routing slots and source slabs, warp scans."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64

from . import ptx

NO_EXPERT = -1


@cute.jit
def signal_peers_once(ctr, G, pb, flag_off, rank, value=None):
    """The last CTA to arrive bumps every peer's flag for this rank once
    (stores `value` into it if given).

    Call after a CTA barrier that follows the CTA's (completed) remote writes.
    """
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        old = cute.arch.atomic_add(ptx.gptr(ctr), 1, sem="acq_rel", scope="gpu")
        if old == G - 1:
            ptx.st_b32(ctr, 0)
            # One release fence, then independent relaxed signals: chained
            # red.release ops would each wait for the previous one's ack.
            cute.arch.fence_acq_rel_sys()
            for d in cutlass.range_constexpr(len(pb)):
                flag = pb[d] + flag_off + rank * 8
                if cutlass.const_expr(value is None):
                    cute.arch.red(
                        ptx.gptr(flag, Int64, 8),
                        1,
                        op="add",
                        dtype="u64",
                        sem="relaxed",
                        scope="sys",
                    )
                else:
                    ptx.st_relaxed_sys_b64(flag, value)


@cute.jit
def wait_flag(flag, target, cnt=None):
    """Spin until the int64 at `flag` (or, if given, the one at `cnt`)
    reaches `target`, then acquire it."""
    if cutlass.const_expr(cnt is None):
        while ptx.ld_relaxed_sys_b64(flag) - target < 0:
            pass
        ptx.ld_acquire_sys_b64(flag)
    else:
        pend = Int32(1)
        while pend != 0:
            pend = Int32(ptx.ld_relaxed_sys_b64(flag) - target < 0) * Int32(
                ptx.ld_relaxed_sys_b64(cnt) - target < 0
            )
        ptx.ld_acquire_sys_b64(flag)
        ptx.ld_acquire_sys_b64(cnt)


@cute.jit
def wait_flags(flags, target, num_ranks: int, counts=None):
    """Thread q < num_ranks waits for source q, then the CTA syncs; with
    `counts`, source q has arrived once its flag or its counter reaches
    `target` (sources that send everything before signalling bump the
    counter)."""
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < num_ranks:
        if cutlass.const_expr(counts is None):
            wait_flag(flags + tidx * 8, target)
        else:
            wait_flag(flags + tidx * 8, target, counts + tidx * 8)
    cute.arch.barrier()


@cute.jit
def local_of(expert_id, lo_e, local_experts: int):
    """Local GEMM expert index of a routing slot, or -1."""
    res = Int32(-1)
    le = expert_id - lo_e
    if expert_id >= 0:
        if le >= 0:
            if le < local_experts:
                res = le
    return res


@cute.jit
def pick(vals, q):
    """`vals[q]` for a dynamic index `q` into a short list."""
    res = vals[0] * Int32(q == 0)
    for k in cutlass.range_constexpr(1, len(vals)):
        res = res + vals[k] * Int32(q == k)
    return res


@cute.jit
def warp_incl_scan(lane, v):
    """Inclusive prefix sum of `v` over the lanes of a warp."""
    incl = v
    for d in cutlass.range_constexpr(5):
        up = cute.arch.shuffle_sync_up(incl, 1 << d)
        if lane >= (1 << d):
            incl = incl + up
    return incl


@cute.jit
def src_of(i, es):
    """Split a flat index over the source slabs (starts `es` of sources
    1, 2, ...) into (src, rem)."""
    s = Int32(0)
    base = Int32(0)
    for q in cutlass.range_constexpr(len(es)):
        if i >= es[q]:
            s = Int32(q + 1)
            base = es[q]
    return s, i - base
