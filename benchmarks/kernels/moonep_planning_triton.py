# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Standalone Triton counterparts for the MoonEP planning benchmark."""

from vllm.triton_utils import HAS_TRITON, tl, triton

if not HAS_TRITON:
    raise RuntimeError("CUDA selection requires Triton")


@triton.jit
def select_kernel(
    counts,
    selected,
    groups,
    E: tl.constexpr,
    LOCAL: tl.constexpr,
    B: tl.constexpr,
    TILE: tl.constexpr,
    METHOD: tl.constexpr,
):
    d = tl.program_id(1)
    ids = tl.arange(0, TILE)
    others = tl.load(counts + d * E + ids, mask=ids < E, other=0)
    remote = (ids // LOCAL != d) & (others > 0)
    out = selected + d * B
    if METHOD == "compact":
        # One program per destination, with E/R slots after the local groups.
        positions = tl.cumsum(remote.to(tl.int32), axis=0) - 1
        take = remote & (positions < B)
        tl.store(out + positions, ids, mask=take)
        tl.store(groups + d * (2 * LOCAL) + LOCAL + positions, others, mask=take)
    elif METHOD == "argmax":
        row = groups + d * (E + B)
        work = tl.where(remote, others, 0)
        for slot in range(B):
            best = tl.max(work, 0)
            e = tl.max(tl.where(work == best, ids, -1), 0)
            tl.store(out + slot, e, mask=best > 0)
            tl.store(row + E + slot, best)
            tl.store(row + e, 0, mask=best > 0)
            work = tl.where(ids == e, 0, work)
    else:
        row = groups + d * (E + B)
        for e in range(tl.program_id(0), E, tl.num_programs(0)):
            n = tl.load(counts + d * E + e)
            ahead = (others > n) | ((others == n) & (ids > e))
            slot = tl.sum((remote & ahead).to(tl.int32), 0)
            take = (n > 0) & (e // LOCAL != d) & (slot < B)
            tl.store(out + slot, e, mask=take)
            tl.store(row + E + slot, n, mask=take)
            tl.store(row + e, 0, mask=take)
