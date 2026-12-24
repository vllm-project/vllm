# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The front of GLM-5.4's low-latency NVFP4 MoE (`ll_moe_nvfp4`) at 9-64 rows in
one kernel: router gate, top-8 and the routing record of the fused GEMMs.

The stock front runs three kernels between the boundary and the GEMMs (the
gate's `ll_bf16_gemm` split-K kernel, `RouteTop8Rows`, DSv4.1's
`RoutedExpertRoute`), each waiting for the one before it to complete.
`MoeFront` is one launch of clusters of six CTAs:

1. Gate clusters: the arithmetic of `ll_bf16_gemm`'s split-K kernel
   (`LLBf16SplitK`, split 6, 256-wide K tiles). Split `z` of a logit covers K
   tiles `z, z + 6, z + 12, z + 18`; chain `w` of the split accumulates, with
   `mma.sync.m16n8k16`, the K blocks `w, w + 4, w + 8, w + 12` of each tile in
   that order; the four chains' sums are added in chain order, then the six
   splits' in split order, with `LLBf16SplitK`'s reductions. A cluster is one
   (rows, experts) tile, CTA `z` its split `z` (the per-element arithmetic does
   not depend on the tiling); the weight tiles are loaded before the
   grid-dependency wait. CTA `r` adds up the tile rows `m` with `m % 6 == r`
   and stores their logits.
2. The selecting cluster (cluster 0): one warp per row polls the row's logits
   (the buffer holds a NaN sentinel no FP32 sum produces between calls; the
   warp restores it after reading), selects as `RouteTop8Rows` does
   (`sm103/moe/routing.py`: sigmoid, bias, top-8, weights normalized, scaled
   and rounded to BF16; `top8_sorted`, the same rounds) and stores the ids
   into CTA 0's shared memory, whose threads then build DSv4.1's routing
   record and permutation (`finish_record`, build_record's result).

So the logits, ids, weights, permutation and record are bitwise those of the
three kernels at 17-64 rows, and at 9-16 rows wherever the stock gate also
runs split 6 (10, 11, 13-15). At 9, 12 and 16 rows the stock gate runs split 8:
there the front's logits are its split-6 sums, FP32 reassociations of the same
products (as the stock gate's own split changes between row counts), so a
weight can differ in its last BF16 bit and a tied top-8 pick can differ.
The kernel also runs at 65-128 rows (`MAX_ROWS`), where the stock gate is
cuBLAS: there the logits are FP32 reassociations of the same products and a
weight can differ in its last BF16 bit, so the front never runs above
`DEFAULT_ROWS` (64; `config.max_rows` only lowers it).

PDL: the gate CTAs let the dependent (the GEMMs) launch when they exit, the
selecting CTAs at entry, so the GEMMs' set-up overlaps the selection while the
gate leaves the SMs to the side stream's shared expert; the GEMMs read the
record only after their grid-dependency wait, which returns once this grid has
completed. The weights and the bias are read before this kernel's wait; the
activations, and every store, after it.
"""

from __future__ import annotations

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream, make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op

from vllm.model_executor.kernels.linear.cute_dsl._ll_bf16_splitk import (
    LLBf16SplitK,
    set_block_rank,
    st_shared_remote_f32,
)
from vllm.models.common.ops.moe_tail_fusion.primitives import current_cu_stream
from vllm.models.deepseek_v41.nvidia.specialized_decode.moe.routed_expert_front_cute import (  # noqa: E501
    store_cta0_shared,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.moe.routed_expert_route_cute import (  # noqa: E501
    MAX_EXPERTS,
    PREFIX_LEVELS,
    TILE,
    WORDS,
    clear_scratch,
    count_and_rank,
    levels_for,
    mask_words_for,
    max_tiles,
    present_words,
    record_words,
    slot_expert,
    tile_words,
    write_slot,
    zero_record,
)

from .sm103.moe._core_ptx import ld_nc_v4_f32, st_global_b32, st_global_b32f
from .sm103.moe.routing import PER_LANE
from .sm103.primitives.ptx_tc import (
    routing_add,
    routing_key,
    routing_sigmoid,
    routing_weight,
)

HIDDEN, EXPERTS, TOP_K = 6144, 256, 8
SPLIT_K = 6  # ll_bf16_gemm's split-K for (6144, 256) at 17-64 rows (most of 5-16)
TILE_K = 256
SPLIT_TILES = HIDDEN // TILE_K // SPLIT_K  # K tiles per split: 4
CHAINS = 4  # LLBf16SplitK's MMA warps: the K blocks of a tile, interleaved
THREADS = 256
WARPS = THREADS // 32
MIN_ROWS, MAX_ROWS = 9, 128
# From here up the stock gate runs split 6 at every row count (bitwise front).
BITWISE_ROWS = 17
# ll_bf16_gemm calls the split-K kernel with its default epilogue scale.
GATE_SCALE = 1.0
# The logits buffer's value between calls: a NaN no FP32 arithmetic returns.
SENTINEL = 0xFFFFFFFF


@dsl_user_op
def ld_relaxed_v4(address: Int64, *, loc=None, ip=None):
    """Four words at GPU scope, relaxed (polled)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.relaxed.gpu.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    ]


@dsl_user_op
def st_relaxed_v4(address: Int64, value, *, loc=None, ip=None):
    """The word `value` four times at `address`, relaxed at GPU scope."""
    v = Uint32(value).ir_value(loc=loc, ip=ip)
    llvm.inline_asm(
        None,
        [Int64(address).ir_value(loc=loc, ip=ip), v],
        "st.relaxed.gpu.global.v4.b32 [$0], {$1, $1, $1, $1};",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def as_f32(bits, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.bitcast(T.f32(), Uint32(bits).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


def _unit_modes(t: cute.Tensor, n: int) -> cute.Tensor:
    """`t` with `n` trailing size-1 modes (one MMA's operands as `cute.gemm`
    takes them)."""
    layout = t.layout
    for _ in range(n):
        layout = cute.append(layout, cute.make_layout(1))
    return cute.make_tensor(t.iterator, layout)


# Batcher's odd-even merge sort of eight.
_SORT8 = (
    (0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (1, 2), (5, 6),
    (0, 4), (1, 5), (2, 6), (3, 7), (2, 4), (3, 5), (1, 2), (3, 4), (5, 6),
)  # fmt: skip


@dsl_user_op
def _order(ka, ia, kb, ib, *, loc=None, ip=None):
    """(ka, ia, kb, ib) with the larger key first (the lower index on a tie)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Uint32(v).ir_value(loc=loc, ip=ip) for v in (ka, ia, kb, ib)],
        "{\n.reg .pred p, q, r;\nsetp.gt.u32 p, $6, $4;\nsetp.eq.u32 q, $6, $4;\n"
        "setp.lt.u32 r, $7, $5;\nand.pred q, q, r;\nor.pred p, p, q;\n"
        "selp.b32 $0, $6, $4, p;\nselp.b32 $1, $7, $5, p;\n"
        "selp.b32 $2, $4, $6, p;\nselp.b32 $3, $5, $7, p;\n}",
        "=r,=r,=r,=r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return [
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(4)
    ]


@dsl_user_op
def _select(flag, a, b, *, loc=None, ip=None) -> Uint32:
    """`a` if `flag` (an int) is nonzero, else `b`."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(v).ir_value(loc=loc, ip=ip) for v in (flag, a, b)],
            "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nselp.b32 $0, $2, $3, p;\n}",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def top8_sorted(scores, keys, lane: Int32):
    """`sm103/moe/routing.top8_rows` with the lane's eight keys sorted first
    (larger key first, the lower expert on a tie), so a round takes the head
    of each lane: the same rounds, winners and sums. Returns (the expert
    chosen in round `lane`, its score, the sum of the 8 chosen scores); lanes
    >= 8 get (0, 0)."""
    key = [Uint32(k) for k in keys]
    idx = [Uint32(j) for j in range(PER_LANE)]
    for a, b in _SORT8:
        key[a], idx[a], key[b], idx[b] = _order(key[a], idx[a], key[b], idx[b])
    chosen = Uint32(0)
    for rnd in cutlass.range_constexpr(TOP_K):
        # A lane's popped keys are 0, below every key (an exhausted lane
        # offers 0, as in top8_rows).
        top = Uint32(cute.arch.warp_redux_sync(key[0], "max"))
        candidate = _select(
            Uint32(key[0] == top), Uint32(lane * PER_LANE) + idx[0], Uint32(0xFFFFFFFF)
        )
        winner = Uint32(cute.arch.warp_redux_sync(candidate, "min"))
        won = Uint32(Int32(winner >> 3) == lane)
        for j in cutlass.range_constexpr(PER_LANE - 1):
            key[j] = _select(won, key[j + 1], key[j])
            idx[j] = _select(won, idx[j + 1], idx[j])
        key[PER_LANE - 1] = _select(won, Uint32(0), key[PER_LANE - 1])
        if lane == rnd:
            chosen = winner
    chosen_i = Int32(chosen)
    source = (chosen_i >> 3) & 31
    mine = Float32(0.0)
    for j in cutlass.range_constexpr(PER_LANE):
        value = cute.arch.shuffle_sync(scores[j], source)
        if (chosen_i & 7) == j:
            mine = value
    if lane >= TOP_K:
        mine = Float32(0.0)
    total = mine
    for offset in (16, 8, 4, 2, 1):
        total = routing_add(total, cute.arch.shuffle_sync_bfly(total, offset))
    return chosen_i, mine, total


@cute.jit
def finish_record(
    present: cute.Tensor,
    rows_of: cute.Tensor,
    ids: cute.Tensor,
    permuted: cute.Tensor,
    record: cute.Tensor,
    rows: Int32,
    thread: Int32,
    levels: cutlass.Constexpr[int],
):
    """DSv4.1's `build_record` with the expert bitmap's levels taken from
    each expert's count (level `l` marks the experts of more than `8 l` rows,
    as `mark_slot` and `mark_level` set them) by one ballot per word and level
    instead of a shared-memory atomic per slot; the row masks, the word
    prefix and `write_slot` are build_record's, so the permutation and the
    record are the same. One CTA of `THREADS` threads (a warp per 32
    experts); `present` and `rows_of` zeroed."""
    mask_words = mask_words_for(levels)
    warp = thread >> 5
    lane = thread & 31
    slots = rows * TOP_K
    # Each slot's row in its expert's row mask (`mark_slot`'s second half).
    for j in cutlass.range_constexpr(MAX_ROWS * TOP_K // THREADS):
        slot = thread + j * THREADS
        expert = slot_expert(ids, slot, slots, Int32(EXPERTS))
        if expert >= 0:
            row = slot // TOP_K
            cute.arch.atomic_or(
                rows_of.iterator + expert * mask_words + (row >> 5),
                Uint32(1) << Uint32(row & 31),
                scope="cta",
            )
    cute.arch.sync_threads()
    expert = thread
    count = Int32(0)
    for word in cutlass.range_constexpr(mask_words):
        count += Int32(cute.arch.popc(rows_of[expert * mask_words + word]))
    for level in cutlass.range_constexpr(levels):
        bits = Uint32(cute.arch.vote_ballot_sync(count > TILE * level))
        if lane == 0:
            present[level * WORDS + warp] = bits
    cute.arch.sync_threads()
    if cutlass.const_expr(levels > PREFIX_LEVELS):
        prefix = levels * WORDS
        if thread < 32:
            column = Int32(0)
            if thread < WORDS:
                for level in cutlass.range_constexpr(levels):
                    column += Int32(cute.arch.popc(present[level * WORDS + thread]))
            words_below = Int32(0)
            for word in cutlass.range_constexpr(WORDS):
                column_of_word = cute.arch.shuffle_sync(column, word)
                if word < thread:
                    words_below += column_of_word
            if thread <= WORDS:
                present[prefix + thread] = Uint32(words_below)
        cute.arch.sync_threads()
    words = tile_words(max_tiles(rows, Int32(TOP_K), Int32(EXPERTS)))
    for j in cutlass.range_constexpr(MAX_ROWS * TOP_K // THREADS):
        slot = thread + j * THREADS
        if slot < slots:
            e = slot_expert(ids, slot, slots, Int32(EXPERTS))
            row = slot // TOP_K
            n, rank = count_and_rank(rows_of, e, row, mask_words)
            write_slot(
                present, permuted, record, slot, slots, words, e, row, n, rank, levels
            )


class MoeFront(LLBf16SplitK):
    """The fused front (module docstring) for calls of up to `max_rows` rows:
    gate tiles of `16 * m_tiles` rows by `n_tile` experts."""

    def __init__(self, m_tiles: int, n_tile: int, max_rows: int):
        super().__init__(
            tile_n=n_tile, tile_k=TILE_K, num_stages=SPLIT_TILES,
            num_dma_warps=CHAINS, split_k=SPLIT_K, use_pdl=True,
        )  # fmt: skip
        assert n_tile % 16 == 0 and EXPERTS % n_tile == 0
        self.tile_m = 16 * m_tiles
        self.m_tiles = m_tiles
        self.n_atoms = n_tile // 8
        # The two warps of a chain split the m tiles, else the n atoms.
        self.split_m = m_tiles >= 2
        assert self.split_m or self.n_atoms >= 2
        self.max_rows = max_rows
        self.levels = levels_for(max_rows)
        # Rows of a tile one CTA adds up (`m % 6 == rank`).
        self.owned_rows = -(-self.tile_m // SPLIT_K)

    @cute.jit
    def __call__(
        self,
        x_ptr: cute.Pointer,
        w_ptr: cute.Pointer,
        logits_ptr: Int64,
        bias_ptr: Int64,
        route_scale: Float32,
        ids_ptr: Int64,
        weights_ptr: Int64,
        permuted_ptr: cute.Pointer,
        record_ptr: cute.Pointer,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        """`x` BF16 [rows, 6144], `w` the gate's BF16 [256, 6144], `logits`
        FP32 [max_rows, 256] holding `SENTINEL` (restored); outputs: `ids`
        int32 / `weights` FP32 [rows, 8], `permuted` int32 [rows, 8], the
        record; rows in [1, max_rows]."""
        bM, bN, bK = self.tile_m, self.tile_n, self.tile_k
        mA = cute.make_tensor(
            x_ptr, cute.make_layout((rows, HIDDEN), stride=(HIDDEN, 1))
        )
        mB = cute.make_tensor(
            w_ptr, cute.make_layout((EXPERTS, HIDDEN), stride=(HIDDEN, 1))
        )
        slots = cute.make_layout(rows * TOP_K)
        permuted = cute.make_tensor(permuted_ptr, slots)
        record = cute.make_tensor(
            record_ptr, cute.make_layout(record_words(rows, TOP_K, EXPERTS))
        )
        sA_layout = self._make_smem_layout_AB(
            mA.element_type, self.copy_bits, (bM, bK, SPLIT_TILES)
        )
        sB_layout = self._make_smem_layout_AB(
            mB.element_type, self.copy_bits, (bN, bK, SPLIT_TILES)
        )
        atom_g2s = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(
                cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL
            ),
            mA.element_type,
            num_bits_per_copy=self.copy_bits,
        )
        tiled_copy_A = self._make_gmem_tiled_copy(
            atom_g2s, mA.element_type, self.copy_bits, THREADS
        )
        tiled_copy_B = self._make_gmem_tiled_copy(
            atom_g2s, mB.element_type, self.copy_bits, THREADS
        )
        # One m16n8k16 per fragment slice.
        op = cute.nvgpu.warp.MmaF16BF16Op(self.ab_dtype, self.acc_dtype, self.mma_shape)
        tiled_mma = cute.make_tiled_mma(
            op, cute.make_layout(self.atom_layout), permutation_mnk=(16, 8, 16)
        )
        gate_clusters = (EXPERTS // bN) * ((rows + bM - 1) // bM)
        self.kernel(
            mA, mB, logits_ptr, bias_ptr, route_scale, ids_ptr, weights_ptr,
            permuted, record, rows, sA_layout, sB_layout, tiled_copy_A,
            tiled_copy_B, tiled_mma,
        ).launch(
            grid=[SPLIT_K, 1 + gate_clusters, 1],
            block=[THREADS, 1, 1],
            cluster=[SPLIT_K, 1, 1],
            stream=stream,
            use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self,
        mA: cute.Tensor,
        mB: cute.Tensor,
        logits: Int64,
        bias: Int64,
        route_scale: Float32,
        ids_out: Int64,
        weights_out: Int64,
        permuted: cute.Tensor,
        record: cute.Tensor,
        rows: Int32,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_copy_A: cute.TiledCopy,
        tiled_copy_B: cute.TiledCopy,
        tiled_mma: cute.TiledMma,
    ):
        bN = self.tile_n
        tidx, _, _ = cute.arch.thread_idx()
        rank, cluster, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        levels = self.levels
        owned = self.owned_rows * bN
        bitmap_words = present_words(levels)
        mask_size = MAX_EXPERTS * mask_words_for(levels)
        selected = self.max_rows * TOP_K

        @cute.struct
        class Shared:
            a: cute.struct.Align[
                cute.struct.MemRange[mA.element_type, cute.cosize(sA_layout)], 128
            ]
            b: cute.struct.Align[
                cute.struct.MemRange[mB.element_type, cute.cosize(sB_layout)], 128
            ]
            # The selecting cluster's ids and record scratch.
            scratch: cute.struct.Align[
                cute.struct.MemRange[Int32, selected + bitmap_words + mask_size], 16
            ]
            # The six splits' sums of the rows this CTA adds up, written by
            # every CTA of the cluster.
            partials: cute.struct.Align[
                cute.struct.MemRange[Float32, SPLIT_K * owned], 16
            ]

        storage = cutlass.utils.SmemAllocator().allocate(Shared)
        if cluster == 0:
            self.select_and_route(
                storage, logits, bias, route_scale, ids_out, weights_out, permuted,
                record, rows, rank, tidx, warp, lane,
            )  # fmt: skip
        else:
            n_grp = (cluster - 1) % (EXPERTS // bN)
            m_grp = (cluster - 1) // (EXPERTS // bN)
            self.gate_tile(
                mA, mB, logits, rows, storage, rank, n_grp, m_grp, tidx, warp, lane,
                sA_layout, sB_layout, tiled_copy_A, tiled_copy_B, tiled_mma,
            )  # fmt: skip

    @cute.jit
    def select_and_route(
        self, storage, logits, bias, route_scale, ids_out, weights_out, permuted,
        record, rows, rank, tidx, warp, lane,
    ):  # fmt: skip
        """The selecting cluster (module docstring)."""
        # The GEMMs launch once the gate CTAs have exited (their trigger) and
        # these CTAs have started: their set-up overlaps the selection, and
        # the gate leaves the SMs to the side stream's shared expert.
        cute.arch.griddepcontrol_launch_dependents()
        levels = self.levels
        bitmap_words = present_words(levels)
        mask_size = MAX_EXPERTS * mask_words_for(levels)
        selected = self.max_rows * TOP_K
        scratch = storage.scratch.data_ptr()
        ids_shared = cute.make_tensor(scratch, cute.make_layout(selected))
        present = cute.make_tensor(
            cute.recast_ptr(scratch + selected, dtype=Uint32),
            cute.make_layout(bitmap_words),
        )
        rows_of = cute.make_tensor(
            cute.recast_ptr(scratch + selected + bitmap_words, dtype=Uint32),
            cute.make_layout(mask_size),
        )
        b0 = ld_nc_v4_f32(bias + Int64(lane * PER_LANE) * 4)
        b1 = ld_nc_v4_f32(bias + Int64(lane * PER_LANE) * 4 + 16)
        if rank == 0:
            clear_scratch(present, rows_of, tidx, THREADS, levels)
        # CTA 0 running, its scratch cleared, before the stores into it.
        cute.arch.cluster_arrive_relaxed()
        cute.arch.griddepcontrol_wait()
        cute.arch.cluster_wait()
        if rank == 0:
            zero_record(record, rows, Int32(TOP_K), Int32(EXPERTS), tidx, THREADS)
        n = rank * WARPS + warp
        while n < rows:
            src = logits + Int64(n * EXPERTS + lane * PER_LANE) * 4
            words = cute.make_rmem_tensor((PER_LANE,), Uint32)
            pending = Int32(1)
            while pending != 0:
                w0 = ld_relaxed_v4(src)
                w1 = ld_relaxed_v4(src + 16)
                mine_pending = Int32(0)
                for j, v in enumerate((*w0, *w1)):
                    words[j] = v
                    if v == Uint32(SENTINEL):
                        mine_pending = Int32(1)
                pending = Int32(cute.arch.vote_any_sync(mine_pending != 0))
            st_relaxed_v4(src, Uint32(SENTINEL))
            st_relaxed_v4(src + 16, Uint32(SENTINEL))
            logit = [as_f32(words[j]) for j in range(PER_LANE)]
            bias_v = (*b0, *b1)
            scores = [routing_sigmoid(logit[j]) for j in range(PER_LANE)]
            keys = [routing_key(scores[j], bias_v[j]) for j in range(PER_LANE)]
            chosen, mine, total = top8_sorted(scores, keys, lane)
            if lane < TOP_K:
                slot = Int64(n * TOP_K + lane) * 4
                st_global_b32(ids_out + slot, Uint32(chosen))
                st_global_b32f(
                    weights_out + slot, routing_weight(route_scale, mine, total)
                )
                store_cta0_shared(ids_shared.iterator + n * TOP_K + lane, chosen)
            n += SPLIT_K * WARPS
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if rank == 0:
            finish_record(
                present, rows_of, ids_shared, permuted, record, rows, tidx, levels
            )

    @cute.jit
    def gate_tile(
        self, mA, mB, logits, rows, storage, rank, n_grp, m_grp, tidx, warp, lane,
        sA_layout, sB_layout, tiled_copy_A, tiled_copy_B, tiled_mma,
    ):  # fmt: skip
        """Split `rank` of the (m_grp, n_grp) tile, then the logits of the tile
        rows this CTA adds up."""
        bM, bN, bK = self.tile_m, self.tile_n, self.tile_k
        owned = self.owned_rows * bN
        sA = storage.a.get_tensor(sA_layout)
        sB = storage.b.get_tensor(sB_layout)
        # Each chain's sums reuse A's tiles once every MMA has read them.
        red = cute.make_tensor(
            cute.recast_ptr(storage.a.data_ptr(), dtype=Float32),
            cute.make_layout((CHAINS, bM * bN), stride=(bM * bN, 1)),
        )
        partials = cute.make_tensor(
            storage.partials.data_ptr(),
            cute.make_layout((SPLIT_K, owned), stride=(owned, 1)),
        )
        # Peer CTAs must be running before the DSMEM stores.
        cute.arch.cluster_arrive_relaxed()

        cta_tiler = (bM, bN, bK)
        gA = cute.local_tile(
            mA, tiler=cta_tiler, coord=(m_grp, n_grp, None), proj=(1, None, 1)
        )
        gB = cute.local_tile(
            mB, tiler=cta_tiler, coord=(m_grp, n_grp, None), proj=(None, 1, 1)
        )
        gA = cute.make_tensor(gA.iterator.align(16), gA.layout)
        gB = cute.make_tensor(gB.iterator.align(16), gB.layout)
        cA = cute.local_tile(
            cute.make_identity_tensor(mA.layout.shape), tiler=cta_tiler,
            coord=(m_grp, n_grp, None), proj=(1, None, 1),
        )  # fmt: skip
        thr_A = tiled_copy_A.get_slice(tidx)
        thr_B = tiled_copy_B.get_slice(tidx)
        tAgA = thr_A.partition_S(gA)
        tAsA = thr_A.partition_D(sA)
        tBgB = thr_B.partition_S(gB)
        tBsB = thr_B.partition_D(sB)
        tAcA = thr_A.partition_S(cA)

        # Warp (chain w, half h): K blocks w + 4 ki of each tile, for its half
        # of the m tiles (else of the n atoms).
        w = warp % CHAINS
        h = warp // CHAINS
        mt = self.m_tiles // 2 if self.split_m else self.m_tiles
        nt = self.n_atoms if self.split_m else self.n_atoms // 2
        k_blocks = TILE_K // 16 // CHAINS
        thr_mma = tiled_mma.get_slice(lane)
        # The split's weight tiles (static) before the wait.
        for j in cutlass.range_constexpr(SPLIT_TILES):
            cute.copy(tiled_copy_B, tBgB[None, None, None, rank + SPLIT_K * j],
                      tBsB[None, None, None, j])  # fmt: skip
        cute.arch.cp_async_commit_group()
        tCsB = thr_mma.partition_B(sB)
        tCrB = tiled_mma.make_fragment_B(tCsB[None, None, None, 0])
        tiled_s2r_B = cute.make_tiled_copy_B(
            cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 2), mB.element_type
            ),
            tiled_mma,
        )
        thr_s2r_B = tiled_s2r_B.get_slice(lane)
        tCsB_v = thr_s2r_B.partition_S(sB)
        tCrB_v = thr_s2r_B.retile(tCrB)
        cute.arch.griddepcontrol_wait()
        tApA_flat, tApA = self._make_pred(tAcA, rank, mA.shape[0], HIDDEN)
        for j in cutlass.range_constexpr(SPLIT_TILES):
            self._fill_pred(tApA_flat, tAcA, rank + SPLIT_K * j, mA.shape[0], HIDDEN)
            cute.copy(tiled_copy_A, tAgA[None, None, None, rank + SPLIT_K * j],
                      tAsA[None, None, None, j], pred=tApA)  # fmt: skip
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()
        red_tile = cute.make_tensor(
            cute.domain_offset((w, 0), red).iterator,
            cute.make_layout((bM, bN), stride=(bN, 1)),
        )
        tCsC = thr_mma.partition_C(red_tile)
        tCrC = tiled_mma.make_fragment_C(tCsC)
        tCrC.fill(0.0)
        tCsA = thr_mma.partition_A(sA)
        tCrA = tiled_mma.make_fragment_A(tCsA[None, None, None, 0])
        tiled_s2r_A = cute.make_tiled_copy_A(
            cute.make_copy_atom(
                cute.nvgpu.warp.LdMatrix8x8x16bOp(False, 4), mA.element_type
            ),
            tiled_mma,
        )
        thr_s2r_A = tiled_s2r_A.get_slice(lane)
        tCsA_v = thr_s2r_A.partition_S(sA)
        tCrA_v = thr_s2r_A.retile(tCrA)
        for hh in cutlass.range_constexpr(2):
            # Static fragment indices per half (register arrays).
            m0 = hh * mt if self.split_m else 0
            n0 = 0 if self.split_m else hh * nt
            if h == hh:
                for kt in cutlass.range_constexpr(SPLIT_TILES):
                    # The tile's fragments first, then its MMAs.
                    for ki in cutlass.range_constexpr(k_blocks):
                        kb = w + CHAINS * ki
                        for i in cutlass.range_constexpr(mt):
                            cute.copy(tiled_s2r_A, tCsA_v[None, m0 + i, kb, kt],
                                      tCrA_v[None, m0 + i, ki])  # fmt: skip
                        for j in cutlass.range_constexpr(nt):
                            cute.copy(tiled_s2r_B, tCsB_v[None, n0 + j, kb, kt],
                                      tCrB_v[None, n0 + j, ki])  # fmt: skip
                    for ki in cutlass.range_constexpr(k_blocks):
                        for i in cutlass.range_constexpr(mt):
                            for j in cutlass.range_constexpr(nt):
                                acc = _unit_modes(tCrC[None, m0 + i, n0 + j], 2)
                                cute.gemm(
                                    tiled_mma,
                                    acc,
                                    _unit_modes(tCrA[None, m0 + i, ki], 1),
                                    _unit_modes(tCrB[None, n0 + j, ki], 1),
                                    acc,
                                )
        cute.arch.sync_threads()  # every MMA has read A before its tiles are reused
        for hh in cutlass.range_constexpr(2):
            m0 = hh * mt if self.split_m else 0
            n0 = 0 if self.split_m else hh * nt
            if h == hh:
                for i in cutlass.range_constexpr(mt):
                    for j in cutlass.range_constexpr(nt):
                        cute.autovec_copy(
                            tCrC[None, m0 + i, n0 + j], tCsC[None, m0 + i, n0 + j]
                        )
        cute.arch.sync_threads()
        cute.arch.cluster_wait()
        # Tile row m goes to CTA m % 6, at its row m // 6 of `partials`.
        for e in cutlass.range(tidx, bM * bN, THREADS, unroll=1):
            total = (
                red[None, e]
                .load()
                .reduce(
                    cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0
                )
            )
            total = total * GATE_SCALE
            m = e // bN
            slot = (m // SPLIT_K) * bN + e - m * bN
            my_slot = cute.domain_offset((rank, slot), partials).iterator
            st_shared_remote_f32(set_block_rank(my_slot, m % SPLIT_K), total)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        row0 = m_grp * bM
        for s in cutlass.range(tidx, owned, THREADS, unroll=1):
            m = (s // bN) * SPLIT_K + rank
            if m < bM and row0 + m < rows:
                acc = (
                    partials[None, s]
                    .load()
                    .reduce(
                        cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0
                    )
                )
                n = n_grp * bN + s - (s // bN) * bN
                st_global_b32f(logits + Int64((row0 + m) * EXPERTS + n) * 4, acc)


# ---------------------------------------------------------------- host
def _fake(dtype, align: int):
    return make_ptr(dtype, align, cute.AddressSpace.gmem, assumed_align=align)


def _ptr(dtype, t: torch.Tensor, align: int):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


@cache
def compiled(device_index: int, m_tiles: int, n_tile: int, max_rows: int):
    with torch.accelerator.device_index(device_index):
        z = Int64(0)
        return cute.compile(
            MoeFront(m_tiles, n_tile, max_rows),
            _fake(cutlass.BFloat16, 16), _fake(cutlass.BFloat16, 16), z, z,
            Float32(1.0), z, z, _fake(cutlass.Int32, 4), _fake(cutlass.Int32, 4),
            Int32(1), make_fake_stream(),
        )  # fmt: skip


@cache
def logits_buffer(device_index: int) -> torch.Tensor:
    """The device's logits scratch, `SENTINEL` between calls (the selecting
    warps restore it); calls on one stream use it one after another."""
    return torch.full(
        (MAX_ROWS, EXPERTS),
        -1,
        dtype=torch.int32,
        device=torch.device("cuda", device_index),
    )


def run(cfg, x, weight, bias, scale, ids, weights, permuted, record):
    """One launch of the front compiled for `cfg` = (m_tiles, n_tile, max_rows)."""
    rows = x.shape[0]
    index = x.device.index
    compiled(index, *cfg)(
        _ptr(cutlass.BFloat16, x, 16), _ptr(cutlass.BFloat16, weight, 16),
        Int64(logits_buffer(index).data_ptr()), Int64(bias.data_ptr()), Float32(scale),
        Int64(ids.data_ptr()), Int64(weights.data_ptr()),
        _ptr(cutlass.Int32, permuted, 4), _ptr(cutlass.Int32, record, 4),
        Int32(rows), current_cu_stream(),
    )  # fmt: skip


# ---------------------------------------------------------------- dispatch
# The most rows the front runs at by default: where the stock gate is the
# split-K kernel whose arithmetic the front's is (above, cuBLAS).
DEFAULT_ROWS = 64
# The most rows the front runs at (`config.max_rows("moe_front")`, at most
# DEFAULT_ROWS; set by `ll_moe_nvfp4.enabled`); 0 keeps the stock front.
FRONT_ROWS: list[int] = [DEFAULT_ROWS]


def tile_for(rows: int) -> tuple[int, int]:
    """(m tiles, experts) of a gate tile at `rows`, swept on GB300 (the whole
    MoE layer, us at 17 / 32 / 48 / 64 rows: 16 x 64 tiles 57.9 / 77.6 / 89.9 /
    98.3, 16 x 32 58.0 / 77.8 / 91.7 / 100.9, 32 x 32 58.2 / 77.8 / 90.1 /
    98.7; 96 / 128 rows: 32 x 64 110.6 / 117.4, 16 x 64 111.6 / 117.4)."""
    return (1, 64) if rows <= 64 else (2, 64)


def widths(max_rows: int) -> list[int]:
    from .ll_moe_nvfp4 import WIDTHS

    return [w for w in WIDTHS if w >= MIN_ROWS and w // 2 < max_rows]


def covers(rows: int) -> bool:
    return MIN_ROWS <= rows <= FRONT_ROWS[0]


def supported(gate: torch.nn.Module, bias: torch.Tensor) -> bool:
    """Whether the front stands in for `gate`'s stock dispatch at every row count
    it covers (`MIN_ROWS` to `FRONT_ROWS`): the BF16 gate on `ll_bf16_gemm`
    (which the gate takes up to its `LL_BF16_MAX_TOKENS` rows) on its split-K
    kernel, at split 6 from `BITWISE_ROWS` (below it also split 8)."""
    from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16

    weight = getattr(gate, "weight", None)
    if (
        weight is None
        or not getattr(gate, "allow_ll_bf16_gemm", False)
        or getattr(gate, "bias", None) is not None
        or weight.dtype != torch.bfloat16
        or tuple(weight.shape) != (EXPERTS, HIDDEN)
        or not weight.is_contiguous()
        or bias.dtype != torch.float32
        or bias.numel() != EXPERTS
        or not bias.is_contiguous()
        or FRONT_ROWS[0] > gate.LL_BF16_MAX_TOKENS
    ):
        return False
    for rows in range(MIN_ROWS, FRONT_ROWS[0] + 1):
        key = ll_bf16.ll_bf16_gemm_kernel.dispatch(M=rows, K=HIDDEN, N=EXPERTS)
        splits = (SPLIT_K,) if rows >= BITWISE_ROWS else (SPLIT_K, 8)
        if key.backend != "splitk" or key.split_k not in splits:
            return False
    return True


def warmup(device_index: int) -> None:
    """Compile every variant up to `FRONT_ROWS` (outside graph capture)."""
    for width in widths(FRONT_ROWS[0]):
        for rows in range(max(MIN_ROWS, width // 2 + 1), width + 1):
            compiled(device_index, *tile_for(rows), width)
    logits_buffer(device_index)


def front(weight: torch.Tensor, x: torch.Tensor, bias: torch.Tensor, scale: float):
    """The gate, top-8 and routing record of BF16 `x` [rows, 6144]: (ids int32
    [rows, 8], weights FP32 [rows, 8], (permuted int32 [rows, 8], record))."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.moe import (
        routed_expert_gemm as host,
    )

    from .ll_moe_nvfp4 import width

    rows = x.shape[0]
    device = x.device
    ids = torch.empty((rows, TOP_K), dtype=torch.int32, device=device)
    weights = torch.empty((rows, TOP_K), dtype=torch.float32, device=device)
    permuted = torch.empty((rows, TOP_K), dtype=torch.int32, device=device)
    record = torch.empty(
        host.route_words(host.max_ctas(rows, TOP_K, EXPERTS)),
        dtype=torch.int32,
        device=device,
    )
    run(
        (*tile_for(rows), width(rows)),
        x,
        weight,
        bias,
        scale,
        ids,
        weights,
        permuted,
        record,
    )
    return ids, weights, (permuted, record)
