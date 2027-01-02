# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The decode step's picks sorted into groups of 16 picks of one expert, on
the GPU, bit for bit the table of `pick_groups` in the tests'
`dsv41_largestep_reference`, so the routed MoE needs no host step inside a CUDA
graph. Table int32 [G, 4 + 16]: the
expert, three zeros, then 16 picks (-1 past the last). `count` gets G. A token
picks an expert at most once, so a pick's place among its expert's picks is the
number of earlier tokens in the expert's token mask.
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl.expr import gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T

from vllm.models.deepseek_v41.amd.mono.attention.device import kernel_symbol
from vllm.models.deepseek_v41.amd.mono.common.ops import popcount, rsrc

from .shapes import EXPERTS, GROUP, GROUP_WORDS, TOPK

THREADS = 512
MAX_ROWS = 256
MAX_PICKS = MAX_ROWS * TOPK
MASK_WORDS = MAX_ROWS // 32
_STREAM = fx.Stream(None)


# One launcher a shape for the process: the 40 layers share it, and it stays
# alive as long as the CUDA graphs that launch it (FlyDSL unloads a kernel's
# code object when its launcher is collected).
@functools.cache
def build_moe_sort(experts: int = EXPERTS):
    assert experts <= THREADS
    name = kernel_symbol("dsv41_ls_moe_sort", e=experts)

    max_groups = experts + MAX_PICKS // GROUP

    @fx.struct
    class _Lds:
        mask: fx.Array[fx.Int32, THREADS * MASK_WORDS, 16]
        scan: fx.Array[fx.Int32, 2 * THREADS, 16]
        first: fx.Array[fx.Int32, THREADS, 16]
        slots: fx.Array[fx.Int32, max_groups * GROUP, 16]

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kernel(topk_ids: Int64, picks: Int32, table: Int64, count: Int64):
        lds = fx.SharedAllocator().allocate(_Lds).peek()
        mask, scan = lds.mask.ptr, lds.scan.ptr
        first, slots = lds.first.ptr, lds.slots.ptr
        tid = fx.thread_idx.x
        for w in range_constexpr(MASK_WORDS):
            fx.ptr_store(fx.Int32(0), mask + tid * MASK_WORDS + w)
        for i in range(tid, max_groups * GROUP, THREADS):
            fx.ptr_store(fx.Int32(-1), slots + i)
        gpu.barrier()
        # 1. each expert's token mask. The router gives CUDA graph padding rows
        # expert -1 (VLLM_MOE_SKIP_PADDING): such a pick is in no mask and no
        # group.
        mine = []
        for r in range_constexpr(MAX_PICKS // THREADS):
            i = tid + r * THREADS
            e = fx.Int32(-1)
            if i < picks:
                e = fx.Int32(
                    bo.buffer_load(rsrc(topk_ids), i, vec_width=1, dtype=T.i32)
                )
            mine.append(e)
            t = i // TOPK
            if (e >= 0) & (e < experts):
                bit = fx.Int32(1) << (t % 32)
                fx.llvm.atomic_or(
                    mask + e * MASK_WORDS + t // 32, bit, syncscope="workgroup"
                )
        gpu.barrier()
        # 2. groups an expert, then an inclusive prefix sum (two LDS buffers,
        # each step reads one and writes the other)
        n = fx.Int32(0)
        for w in range_constexpr(MASK_WORDS):
            n = n + popcount(fx.ptr_load(mask + tid * MASK_WORDS + w))
        ng = (n + GROUP - 1) // GROUP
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
        first0 = fx.ptr_load(scan + src * THREADS + tid) - ng
        fx.ptr_store(first0, first + tid)
        total = fx.ptr_load(scan + src * THREADS + THREADS - 1)
        gpu.barrier()
        # 3. place: an expert's picks in pick order
        for r in range_constexpr(MAX_PICKS // THREADS):
            i = tid + r * THREADS
            e = mine[r]
            t = i // TOPK
            if (e >= 0) & (e < experts):
                k = fx.Int32(0)
                for w in range_constexpr(MASK_WORDS):
                    m = fx.ptr_load(mask + e * MASK_WORDS + w)
                    below = (fx.Int32(1) << (t % 32)) - 1
                    m = (w < t // 32).select(
                        m, (w == t // 32).select(m & below, fx.Int32(0))
                    )
                    k = k + popcount(m)
                fx.ptr_store(i, slots + fx.ptr_load(first + e) * GROUP + k)
        gpu.barrier()
        # 4. the table's rows and the group count
        for g in range(first0, first0 + ng, 1):
            zero = fx.Int32(0)
            head = fx.Vector.from_elements([tid, zero, zero, zero], fx.Int32)
            bo.buffer_store(head, rsrc(table), g * GROUP_WORDS)
        for i in range(tid, total * GROUP, THREADS):
            at = i // GROUP * GROUP_WORDS + 4 + i % GROUP
            bo.buffer_store(fx.ptr_load(slots + i), rsrc(table), at)
        if tid == 0:
            bo.buffer_store(total, rsrc(count), 0)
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
