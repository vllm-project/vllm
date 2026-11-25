# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The decode step's picks sorted into groups of 16 picks of one expert, on
the GPU, bit for bit the table of `pick_groups` in the tests'
`dsv41_largestep_reference`, so the routed MoE needs no host step inside a CUDA
graph. Table int32 [G, 4 + 16]: the
expert, three zeros, then 16 picks (-1 past the last). `count` gets G.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from vllm.models.deepseek_v41.amd.mono.attention.device import kernel_symbol
from vllm.models.deepseek_v41.amd.mono.common.ops import (
    ballot,
    lanes_below,
    popcount,
    rsrc,
)

from .shapes import EXPERTS, GROUP, GROUP_WORDS, TOPK

THREADS = 512
WAVES = THREADS // 64
# Expert ids fit in KEY_BITS bits, and KEY_NONE (all ones) is no expert: the
# place step matches lanes by these bits.
KEY_BITS = 9
KEY_NONE = (1 << KEY_BITS) - 1
# 384 = 64 requests x 6 tokens (DSpark 5), the largest decode step at
# concurrency 64. LDS: 384 x 6 pick ids (9 KB), counts, scan, firsts, cursors,
# per-wave counts and group experts (about 44 KB in all).
MAX_ROWS = 384
MAX_PICKS = MAX_ROWS * TOPK
_STREAM = fx.Stream(None)


# One launcher a shape for the process: the 40 layers share it, and it stays
# alive as long as the CUDA graphs that launch it (FlyDSL unloads a kernel's
# code object when its launcher is collected).
@functools.cache
def build_moe_sort(experts: int = EXPERTS):
    assert experts <= THREADS
    name = kernel_symbol("dsv41_ls_moe_sort", e=experts, v=2)

    assert experts < KEY_NONE
    max_groups = experts + MAX_PICKS // GROUP

    @fx.struct
    class _Lds:
        ids: fx.Array[fx.Int32, MAX_PICKS, 16]
        cnt: fx.Array[fx.Int32, THREADS, 16]
        scan: fx.Array[fx.Int32, 2 * THREADS, 16]
        first: fx.Array[fx.Int32, THREADS, 16]
        cursor: fx.Array[fx.Int32, THREADS, 16]
        wcnt: fx.Array[fx.Int32, WAVES * THREADS, 16]
        gexp: fx.Array[fx.Int32, max_groups, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(topk_ids: Int64, picks: Int32, table: Int64, count: Int64):
        lds = fx.SharedAllocator().allocate(_Lds).peek()
        ids, cnt, scan = lds.ids.ptr, lds.cnt.ptr, lds.scan.ptr
        firstg, cursor, wcnt, gexp = (
            lds.first.ptr,
            lds.cursor.ptr,
            lds.wcnt.ptr,
            lds.gexp.ptr,
        )
        tid = fx.thread_idx.x
        wave = tid // 64
        lane = tid % 64
        fx.ptr_store(fx.Int32(0), cnt + tid)
        fx.ptr_store(fx.Int32(0), cursor + tid)
        gpu.barrier()
        # 1. count. The router gives CUDA graph padding rows expert -1
        # (VLLM_MOE_SKIP_PADDING). Such a pick is not counted: -1 as an LDS
        # index would add to the word before `cnt`. Step 4 never places it,
        # so it is left out of every group.
        for i in range(tid, picks, THREADS):
            e = fx.Int32(bo.buffer_load(rsrc(topk_ids), i, vec_width=1, dtype=T.i32))
            # `i < MAX_PICKS` always holds (the caller checks the rows). It
            # is here so that MAX_PICKS, which sets the LDS size, is a scalar
            # of the kernel and so part of FlyDSL's compile cache key: the key
            # does not see the LDS struct, and a 256-row build must never be
            # reused for 384 rows (the same bug as the prefill tile sort).
            if i < MAX_PICKS:
                fx.ptr_store(e, ids + i)
            if (e >= 0) & (e < experts):
                fx.llvm.atomic_add(cnt + e, fx.Int32(1), syncscope="workgroup")
        gpu.barrier()
        # 2. groups an expert, then an inclusive prefix sum (two LDS buffers,
        # each step reads one and writes the other)
        n = fx.ptr_load(cnt + tid)
        ng = (tid < experts).select((n + GROUP - 1) // GROUP, fx.Int32(0))
        fx.ptr_store(ng, scan + tid)
        gpu.barrier()
        src = 0
        off = 1
        while off < THREADS:
            v = fx.ptr_load(scan + src * THREADS + tid)
            if tid >= off:
                v = v + fx.ptr_load(scan + src * THREADS + tid - off)
            fx.ptr_store(v, scan + (1 - src) * THREADS + tid)
            gpu.barrier()
            src = 1 - src
            off = off * 2
        incl = fx.ptr_load(scan + src * THREADS + tid)
        total = fx.ptr_load(scan + src * THREADS + THREADS - 1)
        first = incl - ng
        fx.ptr_store(first, firstg + tid)
        if tid == THREADS - 1:
            bo.buffer_store(incl, rsrc(count), 0)
        for gi in range(0, ng, 1):
            fx.ptr_store(tid, gexp + first + gi)
        gpu.barrier()
        # 3. the table words no pick goes to: each group's expert and three
        # zeros, and -1 in the slots past the expert's last pick. These are
        # exactly the words step 4 does not write, so no word has two writers.
        for idx in range(tid, total * GROUP_WORDS, THREADS):
            g = idx // GROUP_WORDS
            w = idx % GROUP_WORDS
            ge = fx.ptr_load(gexp + g)
            filled = fx.min(
                fx.ptr_load(cnt + ge) - (g - fx.ptr_load(firstg + ge)) * GROUP,
                fx.Int32(GROUP),
            )
            if w == 0:
                bo.buffer_store(ge, rsrc(table), idx)
            if (w >= 1) & (w < 4):
                bo.buffer_store(fx.Int32(0), rsrc(table), idx)
            if (w >= 4) & (w - 4 >= filled):
                bo.buffer_store(fx.Int32(-1), rsrc(table), idx)
        # 4. place, THREADS picks a round, in pick order: pick i of expert e
        # goes to slot rank(i) of e's picks, rank = the picks of e before it,
        # from the earlier rounds (cursor), the earlier waves of this round
        # (wcnt) and the earlier lanes of this wave (the lanes with the same
        # KEY_BITS bits, found with one ballot a bit).
        for base in range(0, picks, THREADS):
            for z in range_constexpr(WAVES):
                fx.ptr_store(fx.Int32(0), wcnt + z * THREADS + tid)
            gpu.barrier()
            pi = base + tid
            pe = fx.ptr_load(ids + fx.min(pi, picks - 1))
            ok = (pi < picks) & (pe >= 0) & (pe < experts)
            key = ok.select(pe, fx.Int32(KEY_NONE))
            same = fx.Int64(-1)
            for b in range_constexpr(KEY_BITS):
                bit = ((key >> b) & 1) == 1
                bal = ballot(bit)
                same = same & bit.select(bal, bal ^ fx.Int64(-1))
            below = lanes_below(same, lane)
            if ok & (below == 0):
                fx.ptr_store(popcount(same), wcnt + wave * THREADS + pe)
            gpu.barrier()
            if ok:
                rank = fx.ptr_load(cursor + pe) + below
                for z in range_constexpr(WAVES):
                    rank = rank + (wave > z).select(
                        fx.ptr_load(wcnt + z * THREADS + pe), fx.Int32(0)
                    )
                at = (fx.ptr_load(firstg + pe) + rank // GROUP) * GROUP_WORDS + 4
                bo.buffer_store(pi, rsrc(table), at + rank % GROUP)
            gpu.barrier()
            if tid < experts:
                add = fx.Int32(0)
                for z in range_constexpr(WAVES):
                    add = add + fx.ptr_load(wcnt + z * THREADS + tid)
                fx.ptr_store(fx.ptr_load(cursor + tid) + add, cursor + tid)
            gpu.barrier()
        return

    @flyc.jit
    def launch(
        topk_ids: Int64,
        picks: Int32,
        table: Int64,
        count: Int64,
        stream: fx.Stream = _STREAM,
    ):
        kernel(topk_ids, picks, table, count).launch(
            grid=(1,), block=(THREADS,), stream=stream
        )

    return launch
