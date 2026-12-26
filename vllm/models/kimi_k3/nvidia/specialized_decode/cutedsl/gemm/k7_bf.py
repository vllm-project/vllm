# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from FlashInfer v0.7.0.post1 (Apache-2.0):
# flashinfer/gemm/kernels/dense_bf16_gemm_sm100_splitk.py
"""K7: the split-K GEMM of `splitk.py` for decode GEMMs with every row of a step in
one token tile (MMA-N up to 256), a configurable K tile (64 / 128), any split (K
tiles distributed floor/ceil over the cluster) and a subtiled epilogue whose
32-column subtiles are reduced by their owner CTA (blocked ownership; mailbox: the
owned subtiles only), so wide token tiles fit next to the pipeline. Arithmetic as
`SplitKGemm`: exact FP32 K slices, the peers' partials summed in cluster-rank order
by the owner, rounded once.

Derived from (the docstring of the original follows):

FlashInfer 0.7.0.post1 `SplitKDenseGemmKernel` (`dense_bf16_gemm_sm100_splitk`)
reduced to our use (PDL, no bias) with the weight (kernel-A) TMA issued through a
device tensor map with an L2 evict_first policy, and its synchronization fixed: the
owner waits for the peers' `st.async` partials at `.acquire.cluster`; the MMA warp
waits for TMEM-pointer phase 0 before its release arrival (else its phase-1 wait can
pass before the epilogue has read TMEM); `tcgen05.fence::*_thread_sync` around
every mbarrier hand-off of tcgen05 work.

Each cluster rank accumulates an exact K slice in FP32; peers publish partials to
rank 0 through DSMEM, which reduces, casts and stores once. Kernel-M carries public N
and kernel-N public M."""

from dataclasses import dataclass

import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Float32, Int32
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05
from cutlass.cutlass_dsl import dsl_user_op
from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import (
    _store_shared_remote_v4,
)

from .splitk import SplitKGemm, _asm, _fence_tcgen05, _smem, _wait_cluster

__all__ = ["K7Tactic", "K7SplitKGemm"]


@dataclass(frozen=True)
class K7Tactic:
    mma_m: int  # weight rows per CTA (64 / 128)
    mma_n: (
        int  # token tile (8 .. 256, multiple of 8; >= 32: multiple of 32 for subtiles)
    )
    split_k: int  # cluster size along K (1 .. 8)
    ab_stages: int
    cta_k: int = 64  # K per pipeline stage (64 or 128)
    # alias (split > 1; opt-in K31_K7_ALIAS=1, MOE-FRONT2): the split-K reduce
    # mailbox aliases the A / B pipeline stages (dead once the CTA's last MMA has
    # completed; peers store only after a cluster-wide 'stages free' mbarrier), so
    # the pipeline gets the whole SMEM: 3 -> 5 stages at 192 token rows split 4,
    # 2 -> 5 at split 8. Same K slices, same partials, same owner-side reduction
    # order: bitwise vs alias=False.
    alias: bool = False
    # dyn_epi (split > 1; opt-in K31_K7_DYNEPI=1, MOE-FRONT2): the epilogue's
    # subtile loop is a runtime loop (one copy of the peer-send / owner-reduce code
    # instead of one per subtile, which measured slower at 160-192
    # token tiles). Same subtile order, same arithmetic: bitwise.
    dyn_epi: bool = False

    @property
    def epi_n(self):
        if self.mma_m == 128 and self.mma_n % 32 == 0 and self.mma_n > 32:
            return 32
        return self.mma_n

    @property
    def subtiles(self):
        return self.mma_n // self.epi_n

    @property
    def owned(self):
        return -(-self.subtiles // self.split_k)

    def mailbox_elements(self):
        if self.split_k == 1:
            return 0
        return (self.split_k - 1) * self.owned * self.mma_m * self.epi_n

    def smem_bytes(self):
        ab = (self.mma_m + self.mma_n) * self.cta_k * 2 * self.ab_stages
        if self.alias and self.split_k > 1:
            return max(ab, 4 * self.mailbox_elements()) + 2048
        return ab + 4 * self.mailbox_elements() + 2048


SMEM_CAPACITY = 232448


def k7_stages(mma_m, mma_n, split, cta_k=64, cap=8, alias=False):
    """The deepest pipeline that fits next to the reduce mailbox (alias: in the whole
    SMEM; the stages must then also hold the mailbox)."""
    t = K7Tactic(mma_m, mma_n, split, 1, cta_k)
    per = (mma_m + mma_n) * cta_k * 2
    if alias and split > 1:
        st = max(2, min(cap, (SMEM_CAPACITY - 4096) // per))
        assert st * per >= 4 * t.mailbox_elements(), (
            "K7 alias: the stages cannot hold the mailbox"
        )
        return st
    return max(2, min(cap, (SMEM_CAPACITY - 4 * t.mailbox_elements() - 4096) // per))


# --- K7 alias helpers (MOE-FRONT2) ------------------------------------------------


@dsl_user_op
def _trap(*, loc=None, ip=None):
    _asm("trap;", "", [], loc, ip)


@dsl_user_op
def _arrive_remote(mbar, peer, *, loc=None, ip=None):
    """One release arrival (cluster scope) on CTA `peer`'s copy of the local mbarrier
    `mbar`."""
    code = "{ .reg .b32 ra; mapa.shared::cluster.u32 ra, $0, $1; "
    code += "mbarrier.arrive.release.cluster.shared::cluster.b64 _, [ra]; }"
    _asm(code, "r,r", [mbar.toint().ir_value(), peer.ir_value()], loc, ip)


@dsl_user_op
def _st_async_v4_at(v0, v1, v2, v3, addr, mbar, peer, *, loc=None, ip=None):
    """`st.async` of four FP32 to CTA `peer`'s SMEM byte address `addr` (Int32, local
    window), completing 16 transaction bytes on `peer`'s copy of `mbar` (as
    FlashInfer's _store_shared_remote_v4)."""
    code = "{ .reg .b32 ra, rb; mapa.shared::cluster.u32 ra, $0, $6; "
    code += "mapa.shared::cluster.u32 rb, $5, $6; "
    code += "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
    code += "[ra], {$1, $2, $3, $4}, [rb]; }"
    vals = [Float32(v).bitcast(Int32).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)]
    operands = [addr.ir_value(), *vals, mbar.toint().ir_value(), peer.ir_value()]
    _asm(code, "r,r,r,r,r,r,r", operands, loc, ip)


@dsl_user_op
def _ld_shared_v4(addr, *, loc=None, ip=None):
    """Four FP32 from the local SMEM byte address `addr` (Int32)."""
    ty = llvm.StructType.get_literal([Float32.mlir_type] * 4)
    v = llvm.inline_asm(
        ty, [addr.ir_value()], "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r", has_side_effects=True, is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    )  # fmt: skip
    return tuple(
        Float32(llvm.extractvalue(Float32.mlir_type, v, [i], loc=loc, ip=ip))
        for i in range(4)
    )


class K7SplitKGemm(SplitKGemm):
    """BF16 GEMM with a cluster-local, subtile-owner split-K reduction; `a_map` is the
    device address of A's tensor map (box {64, mma_m}, 128-byte swizzle). The launch
    and the weight, activation and MMA warps are SplitKGemm's."""

    def __init__(self, *, tactic: K7Tactic):
        self.acc_dtype = cutlass.Float32
        self.cta_m, self.cta_n, self.cta_k = tactic.mma_m, tactic.mma_n, tactic.cta_k
        assert (
            self.cta_k in (64, 128) and 8 <= self.cta_n <= 256 and self.cta_n % 8 == 0
        )
        self.num_ab_stage, self.split_k = tactic.ab_stages, tactic.split_k
        self.threads_per_cta, self.epilog_threads = 256, 128
        self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.cluster_shape = (1, tactic.split_k, 1)
        self.epi_n, self.subtiles, self.owned = (
            tactic.epi_n,
            tactic.subtiles,
            tactic.owned,
        )
        self.vpt = (
            tactic.mma_m * self.epi_n // self.epilog_threads
        )  # values per thread per subtile
        assert self.vpt % 4 == 0, "remote stores move 4 values"
        self.vpp = self.epilog_threads * self.vpt  # values per peer per subtile
        self.mailbox_elements = max(4, tactic.mailbox_elements())
        self.subtile_bytes = (tactic.split_k - 1) * self.vpp * 4
        self.alias = bool(tactic.alias) and tactic.split_k > 1
        self.dyn_epi = bool(tactic.dyn_epi) and tactic.split_k > 1
        self.sa_bytes = tactic.mma_m * tactic.cta_k * 2 * tactic.ab_stages
        if self.alias:
            ab = (tactic.mma_m + tactic.mma_n) * tactic.cta_k * 2 * tactic.ab_stages
            assert ab >= 4 * self.mailbox_elements, (
                "K7 alias: the A / B stages must hold the mailbox"
            )

    @cute.experimental.kernel
    def kernel(
        self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mBias: cute.Tensor,
        a_map: cutlass.Int64,
    ):  # fmt: skip
        """A (M, K, L) and B (N, K, L) K-major, C (M, N, L) M-major; bias unused."""
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        majors = (utils.LayoutEnum.from_tensor(t).mma_major_mode() for t in (mA, mB))
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype, ab_dtype, *majors, self.acc_dtype, self.cta_group,
            self.mma_tiler_mn,
        )  # fmt: skip

        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        shape = (tiled_mma, mnk_tiler, ab_dtype, stages)
        sA = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_a(*shape))
        sB = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_b(*shape))
        acc_layout = cute_ext.make_tmem_layout_acc(
            tiled_mma, self.mma_tiler_mn, acc_stage=1
        )
        bar_full = _smem(cutlass.Int64, stages, 8).iterator
        bar_empty = _smem(cutlass.Int64, stages, 8).iterator
        bar_tma_epilog = _smem(cutlass.Int64, 1, 8).iterator  # FlashInfer's bias
        bar_mma_epilog = _smem(cutlass.Int64, 1, 8).iterator
        bar_tmem_alloc = _smem(cutlass.Int64, 1, 8).iterator
        tmem_base_ptr = _smem(cutlass.Int32, 1, 4).iterator
        # split 1: compile-time dead
        mailbox, bar_reduce, bar_free = sA, bar_mma_epilog, bar_mma_epilog
        if cutlass.const_expr(self.split_k > 1):
            if cutlass.const_expr(self.alias):
                # alias: the mailbox is the A / B stages (byte-addressed from sA's
                # base, sB contiguous); bar_free = 'every cluster CTA's stages free'
                bar_free = _smem(cutlass.Int64, 1, 8).iterator
            else:
                mailbox = _smem(cutlass.Float32, self.mailbox_elements, 128)
            bar_reduce = _smem(cutlass.Int64, self.subtiles, 8).iterator

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                if cutlass.const_expr(self.split_k > 1):
                    # Owner arrival plus peer transaction-byte credits, per subtile.
                    for j in range(self.subtiles):
                        cute.arch.mbarrier_init(bar_reduce + j, 1)
                    if cutlass.const_expr(self.alias):
                        # one arrival per cluster CTA
                        cute.arch.mbarrier_init(bar_free, self.split_k)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_arrive_relaxed()  # peers' barriers before their stores
        else:
            cute.arch.barrier()

        # K tiles distributed floor/ceil over the cluster.
        k_tiles = cute.size(mA, mode=[1]) // self.cta_k
        k_tile_start = (split_rank * k_tiles) // self.split_k
        k_tile_count = ((split_rank + 1) * k_tiles) // self.split_k - k_tile_start

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()

        # Warp 3 is idle; warps 4-7 run the epilogue.
        tiles = (k_tile_start, k_tile_count)
        if warp_idx == 0:
            self.weight_warp(bar_full, bar_empty, sA, a_map, bidx * self.cta_m, *tiles)
        elif warp_idx == 1:
            b_tile = cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx))
            b_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")
            self.activation_warp(bar_full, bar_empty, b_tile, sB, b_map, *tiles)
        elif warp_idx == 2:
            k_blocks = self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2])
            self.mma_warp(
                bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc, tiled_mma, sA, sB,
                tmem_base_ptr, acc_layout, k_blocks, k_tile_count,
            )  # fmt: skip
        elif warp_idx >= 4:
            tile = cute.local_tile(mC, (self.cta_m, self.cta_n), (bidx, n_idx, l_idx))
            rtile = cute.local_tile(
                mBias, (self.cta_m, self.cta_n), (bidx, n_idx, l_idx)
            )
            self.epilog_warp(
                bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout, tile, rtile,
                cute.arch.thread_idx()[0] - 128, mC.element_type,
                utils.LayoutEnum.from_tensor(mC), mailbox, bar_reduce, split_rank,
                sB, bar_free,
            )  # fmt: skip

    # --- split-K epilogue pieces (alias / dyn_epi share them) ---------------------

    @cute.experimental.jit
    def alias_free(self, epi_tid: cutlass.Int32, mailbox, sB, bar_free):
        """alias (after this CTA's MMAs completed): tell every cluster CTA that this
        CTA's stages are free, then wait until every CTA's are; returns the mailbox
        byte address (sA's base). alias=False: 0, no code."""
        mbase = Int32(0)
        if cutlass.const_expr(self.alias):
            mbase = mailbox.iterator.toint()
            if epi_tid == 0:
                if sB.iterator.toint() != mbase + Int32(self.sa_bytes):
                    _trap()  # sB must follow sA (the mailbox spans both)
                for r in cutlass.range_constexpr(self.split_k):
                    _arrive_remote(bar_free, Int32(r))
            _wait_cluster(bar_free, Int32(0))
        return mbase

    @cute.experimental.jit
    def send_partial(
        self, rAcc, mailbox, mbase: cutlass.Int32, base, peer,
        epi_tid: cutlass.Int32, mbar, owner,
    ):  # fmt: skip
        """Peer: this subtile's FP32 partial -> the owner's mailbox slot `peer`
        (thread-interleaved 16 B chunks: conflict-free smem banks)."""
        vpt, vpp = self.vpt, self.vpp
        for i in cutlass.range_constexpr(0, vpt, 4):
            words = (rAcc[i], rAcc[i + 1], rAcc[i + 2], rAcc[i + 3])
            off = base + peer * vpp + (i // 4) * (4 * self.epilog_threads)
            if cutlass.const_expr(self.alias):
                addr = mbase + (off + epi_tid * 4) * Int32(4)
                _st_async_v4_at(*words, addr, mbar, owner)
            else:
                slot = mailbox.iterator + off + epi_tid * 4
                _store_shared_remote_v4(*words, slot, mbar, owner)

    @cute.experimental.jit
    def owner_reduce(
        self, rAcc, mailbox, mbase: cutlass.Int32, base, epi_tid: cutlass.Int32, mbar
    ):
        """Owner: wait for the peers' partials of this subtile and add them in peer
        order (alias: 16 B shared loads; the same adds in the same order)."""
        vpt, vpp = self.vpt, self.vpp
        if epi_tid == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(mbar, self.subtile_bytes)
        _wait_cluster(mbar, Int32(0))
        for p in cutlass.range_constexpr(self.split_k - 1):
            if cutlass.const_expr(self.alias):
                for i in cutlass.range_constexpr(0, vpt, 4):
                    off = base + p * vpp + (i // 4) * (4 * self.epilog_threads)
                    f0, f1, f2, f3 = _ld_shared_v4(mbase + (off + epi_tid * 4) * Int32(4))
                    rAcc[i] = rAcc[i] + f0
                    rAcc[i + 1] = rAcc[i + 1] + f1
                    rAcc[i + 2] = rAcc[i + 2] + f2
                    rAcc[i + 3] = rAcc[i + 3] + f3
            else:
                for i in cutlass.range_constexpr(vpt):
                    chunk = base + p * vpp + (i // 4) * (4 * self.epilog_threads) + i % 4
                    rAcc[i] = rAcc[i] + mailbox[chunk + epi_tid * 4]

    @cute.experimental.jit
    def epilog_warp(
        self, bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr,
        acc_layout: cutlass.Constexpr, gD_tile: cute.Tensor, gR_tile: cute.Tensor,
        epi_tid: cutlass.Int32, c_dtype: cutlass.Constexpr, d_layout: cutlass.Constexpr,
        mailbox, bar_reduce, split_rank: cutlass.Int32, sB=None, bar_free=None,
    ):  # fmt: skip
        # Wait until MMA publishes the TMEM base pointer.
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _fence_tcgen05()
        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]
        epi_tile = (self.cta_m, self.epi_n)
        load_op = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k), d_layout, c_dtype, self.acc_dtype,
            epi_tile, False,
        )  # fmt: skip
        acc_epi = cute.flat_divide(acc_view, epi_tile)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            load_op, acc_epi[None, None, 0, 0]
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)

        # Match each epilogue thread's TMEM partition in RMEM.
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rmem = cute.AddressSpace.rmem
        rAcc = cute_ext.allocate(self.acc_dtype, rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(c_dtype, rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        cute.arch.mbarrier_wait(bar_mma_epilog, 0)
        _fence_tcgen05()
        mbase = self.alias_free(epi_tid, mailbox, sB, bar_free)
        vpt, vpp = self.vpt, self.vpp
        blk, nsub = self.owned, self.subtiles
        # Blocked ownership (rank r owns subtiles [r*blk, (r+1)*blk)) of 32-column
        # subtiles; the owner sums the peers' FP32 partials in rank order and stores
        # them. Each rank visits its own block last, so every rank sends all of its
        # partials before waiting on any (no wait chains through peers' stores).
        rot = ((split_rank + Int32(1)) * blk) % nsub
        if cutlass.const_expr(self.dyn_epi):
            # dyn_epi: the same visiting order as the unrolled loop below, at run time
            for jj in cutlass.range(nsub, unroll=1):
                j = (jj + rot) % nsub
                cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, j], rAcc)
                if jj == nsub - 1:
                    cute.arch.fence_view_async_tmem_load()
                    _fence_tcgen05(before=True)
                    cute.arch.mbarrier_arrive(bar_tmem_alloc)
                owner = j // blk
                base = (j - owner * blk) * (self.split_k - 1) * vpp
                if split_rank != owner:
                    peer = split_rank
                    if split_rank > owner:
                        peer = split_rank - Int32(1)
                    self.send_partial(
                        rAcc, mailbox, mbase, base, peer, epi_tid, bar_reduce + j, owner
                    )
                else:
                    self.owner_reduce(rAcc, mailbox, mbase, base, epi_tid, bar_reduce + j)
                    rD.store(rAcc.load().to(c_dtype))
                    cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, j])
        for jj in cutlass.range_constexpr(0 if self.dyn_epi else nsub):
            j = jj
            if cutlass.const_expr(self.split_k > 1):
                j = (Int32(jj) + rot) % nsub
            cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, j], rAcc)
            if cutlass.const_expr(jj == nsub - 1):
                # Make tcgen05.ld visible before TMEM release and RMEM use.
                cute.arch.fence_view_async_tmem_load()
                _fence_tcgen05(before=True)
                cute.arch.mbarrier_arrive(bar_tmem_alloc)
            if cutlass.const_expr(self.split_k > 1):
                owner = j // blk
                base = (j - owner * blk) * (self.split_k - 1) * vpp
                if split_rank != owner:
                    peer = split_rank
                    if split_rank > owner:
                        peer = split_rank - Int32(1)
                    if cutlass.const_expr(self.alias):
                        self.send_partial(
                            rAcc, mailbox, mbase, base, peer, epi_tid, bar_reduce + j,
                            owner,
                        )  # fmt: skip
                    else:
                        for i in cutlass.range_constexpr(0, vpt, 4):
                            words = (rAcc[i], rAcc[i + 1], rAcc[i + 2], rAcc[i + 3])
                            # thread-interleaved 16 B chunks: conflict-free smem banks
                            slot = (
                                mailbox.iterator
                                + base
                                + peer * vpp
                                + (i // 4) * (4 * self.epilog_threads)
                            )
                            slot = slot + epi_tid * 4
                            _store_shared_remote_v4(*words, slot, bar_reduce + j, owner)
                else:
                    if cutlass.const_expr(self.alias):
                        self.owner_reduce(
                            rAcc, mailbox, mbase, base, epi_tid, bar_reduce + j
                        )
                    else:
                        if epi_tid == 0:
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                bar_reduce + j, self.subtile_bytes
                            )
                        _wait_cluster(bar_reduce + j, Int32(0))
                        for p in cutlass.range_constexpr(self.split_k - 1):
                            for i in cutlass.range_constexpr(vpt):
                                chunk = (
                                    base
                                    + p * vpp
                                    + (i // 4) * (4 * self.epilog_threads)
                                    + i % 4
                                )
                                rAcc[i] = rAcc[i] + mailbox[chunk + epi_tid * 4]
                    rD.store(rAcc.load().to(c_dtype))
                    cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, j])
            else:
                rD.store(rAcc.load().to(c_dtype))
                # Preserve TMEM coordinates; the copy predicates output tails.
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, j])
