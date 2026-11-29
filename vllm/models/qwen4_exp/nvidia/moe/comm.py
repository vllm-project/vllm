# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device helpers shared by the Qwen4 MoE megakernel's kernels: cross-rank
signals and waits, indexing of routing slots and source slabs, warp scans."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32

from . import ptx

NO_EXPERT = -1


@cute.jit
def signal_peers_once(ctr, G, pb, flag_off, rank):
    """The last CTA to arrive bumps every peer's flag for this rank once.

    Call after a CTA barrier that follows the CTA's (completed) remote writes.
    """
    tidx, _, _ = cute.arch.thread_idx()
    if tidx == 0:
        old = ptx.atom_add_acq_rel_gpu(ctr, 1)
        if old == G - 1:
            ptx.st_b32(ctr, 0)
            # One release fence, then independent relaxed signals: chained
            # red.release ops would each wait for the previous one's ack.
            ptx.fence_acq_rel_sys()
            for d in cutlass.range_constexpr(len(pb)):
                ptx.red_relaxed_sys_add(pb[d] + flag_off + rank * 4, 1)


@cute.jit
def wait_flags(flags, target, num_ranks: int):
    """Thread q < num_ranks waits for source q, then the CTA syncs."""
    tidx, _, _ = cute.arch.thread_idx()
    if tidx < num_ranks:
        addr = flags + tidx * 4
        while ptx.ld_relaxed_sys(addr) - target < 0:
            pass
        ptx.ld_acquire_sys(addr)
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
