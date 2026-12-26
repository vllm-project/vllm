# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PK7 (SEG-A, Phase 0 of the per-layer segment engine): the persistent K7 core.

K7 (k7_bf.K7SplitKGemm; here k7_pair.K7SplitKGemm) runs one weight tile per CTA: every CTA pays its own fill (barrier init, TMEM alloc, first
weight bytes) and its own epilogue while its SM streams nothing; a multi-wave GEMM (the lm_head [163840, 7168]: 1280
128-row tiles = 8.4 waves on 152 SMs) pays that per wave. PK7 keeps one CTA (cta_group::2 pair: one cluster of 2) per SM
resident across all its tiles:
- W0 (weights) and W1 (activations) stream through ONE continuous ring of `ab_stages` SMEM stages across tile
  boundaries (the stage / phase counters never reset), so tile i+1's weight bytes arrive during tile i's last MMAs and
  its epilogue;
- the MMA warp accumulates into one of TWO TMEM accumulators (tile i in buffer i % 2) and commits `acc_full[buf]`;
- the epilogue warpgroup drains buffer i % 2 (TMEM -> registers -> BF16 -> global) and releases it (`acc_empty[buf]`,
  one arrival per epilogue warp of each CTA of the pair, on the pair leader's copy) while the MMA warp already
  accumulates tile i+1 into the other buffer.
Static schedule: cluster c of `ncta / cluster` takes tiles c, c + nclusters, ... (`ncta` is a launch argument; any value
is correct, co-residency only affects speed). Split 1 only (GEMM-only G, Phase 0): every output tile is one pair's full
K in order with the same M256 (pair) / M128 MMA as K7 split 1, hence bitwise equal to K7 split 1 (and to the stock
cuBLAS head where K7 split 1 is, k7_lat.md t7).

`trace` (bench-only): %globaltimer stamps into the bias operand, 32 x u64 per CTA (256 B * cta): 0 entry, 1 activation
PDL wait released, 2 + 2 i / 3 + 2 i the MMA warp's first / last full stage of tile i (i < 12), 26 last epilogue store
done, 27 weight warp done issuing."""

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32, Int64
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05

from cutlass.cutlass_dsl import dsl_user_op

from .k7_pair import (
    ATOM_K,
    K7SplitKGemm,
    K7Tactic,
    _acquire_tensor_map,
    _arrive_remote,
    _asm,
    _fence_tcgen05,
    _smem,
    _wait_cluster,
)


@dsl_user_op
def _tma_prefetch_l2(tensor_map, k0, row0, *, loc=None, ip=None):
    """One {64, rows} box of A at (k0, row0) prefetched into L2 (no SMEM, no barrier)."""
    code = "cp.async.bulk.prefetch.tensor.2d.L2.global.tile [$0, {$1, $2}];"
    _asm(code, "l,r,r", [tensor_map.ir_value(), k0.ir_value(), row0.ir_value()], loc, ip)

TRACE_SLOTS = 32
TRACE_TILES = 12

__all__ = ["PK7Gemm", "pk7_tactic"]


def pk7_tactic(m, *, pair=True, cta_k=64, stages=None, trace=False):
    """The PK7 tactic for `m` token rows (split 1): mma_n as K7 (multiple of 32 above 32 rows), the deepest ring."""
    from .k7_pair import k7_stages

    # (the pair needs mma_n % 32 == 0: each CTA holds half the token tile)
    mma_n = -(-m // 16) * 16 if (m <= 32 and not pair) else -(-m // 32) * 32
    mma_n = min(mma_n, 256)
    st = stages or k7_stages(128, mma_n, 1, cta_k, pair=pair)
    return K7Tactic(128, mma_n, 1, st, cta_k, pair=pair, trace=trace)


class PK7Gemm(K7SplitKGemm):
    """Persistent split-1 K7: out[M, N] tiles of 128 (pair: 256) weight rows x all token rows, one cluster per SM."""

    def __init__(self, *, tactic: K7Tactic, diag: int = 0, pf: int = 0, hint: int = 0, tc: bool = False):
        assert tactic.split_k == 1 and not tactic.alias and not tactic.residual, tactic
        super().__init__(tactic=tactic)
        self.cx = 2 if self.pair else 1
        # bench-only diagnostics (wrong results): 1 = no MMAs (the ring's data movement alone), 2 = no activation
        # loads (the weight stream alone; W1 still arms the ring)
        self.diag = int(diag)
        # W0 L2 prefetch distance in ring positions (0 = off): the weight box `pf` positions past the current load is
        # prefetched into L2 (cp.async.bulk.prefetch.tensor), so the bytes in flight per SM are no longer capped by the
        # SMEM ring
        self.pf = int(pf)
        # weight-load L2 cache hint: 0 = evict_first (K7), 1 = none (= K7Tactic.whint; either sets it)
        self.hint = int(hint) or self.whint
        self.whint = self.hint
        # tile-contiguous weights (PK7Projection(tc=True)): the A map is over W' = [N / 128 x K / 64 blocks of 128 rows x
        # 64 cols] so every {64, 128} box is one contiguous 16 KB run of HBM (same SMEM image: bitwise)
        self.tc = bool(tc)
        # two accumulators of mma_n FP32 columns each; TMEM allocations are powers of two >= 32 columns
        need = 2 * tactic.mma_n
        self.tmem_cols = next(c for c in (32, 64, 128, 256, 512) if c >= need)

    @cute.experimental.jit
    def __call__(
        self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, bias: cute.Tensor,
        a_map: cutlass.Int64, ncta: cutlass.Int32, stream: _cuda.CUstream,
    ):  # fmt: skip
        self.kernel(a, b, c, bias, a_map).launch(
            grid=(ncta, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            cluster=(self.cx, 1, 1),
            smem=cute.Int64(utils.get_smem_capacity_in_bytes("sm_100")),
            stream=stream,
            use_pdl=True,
        )

    def tstamp(self, tslot, idx):
        if self.trace:
            from .k7_pair import _stamp

            _stamp(tslot + Int64(8) * Int64(idx))

    @cute.experimental.kernel
    def kernel(
        self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mBias: cute.Tensor,
        a_map: cutlass.Int64,
    ):  # fmt: skip
        """A (M, K, L) and B (N, K, L) K-major, C (M, N, L) M-major; bias = the trace buffer (trace) or unused."""
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        majors = (utils.LayoutEnum.from_tensor(t).mma_major_mode() for t in (mA, mB))
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype, ab_dtype, *majors, self.acc_dtype, self.cta_group,
            self.mma_tiler_mn,
        )  # fmt: skip
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        gdim = cute.arch.grid_dim()
        _, pair_v, leader = self.ranks()
        cid = block_idx[0] // self.cx
        ncl = gdim[0] // self.cx
        n_tiles = (cute.size(mA, mode=[0]) // self.cta_m) // self.cx
        my_tiles = (n_tiles - cid + ncl - Int32(1)) // ncl
        k_tiles = cute.size(mA, mode=[1]) // self.cta_k
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tslot = Int64(0)
        if cutlass.const_expr(self.trace):
            tslot = mBias.iterator.toint() + Int64(block_idx[0]) * Int64(8 * TRACE_SLOTS)
            if cute.arch.thread_idx()[0] == 0:
                self.tstamp(tslot, 0)

        shape = (tiled_mma, mnk_tiler, ab_dtype, stages)
        sA = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_a(*shape))
        sB = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_b(*shape))
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=2)
        bar_full = _smem(cutlass.Int64, stages, 8).iterator
        bar_empty = _smem(cutlass.Int64, stages, 8).iterator
        acc_full = _smem(cutlass.Int64, 2, 8).iterator
        acc_empty = _smem(cutlass.Int64, 2, 8).iterator
        bar_tmem_alloc = _smem(cutlass.Int64, 1, 8).iterator
        tmem_base_ptr = _smem(cutlass.Int32, 1, 4).iterator

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 4 if self.pair else 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                for i in range(2):
                    cute.arch.mbarrier_init(acc_full + i, 1)
                    # one arrival per epilogue warp of every CTA of the pair (on the leader's copy)
                    cute.arch.mbarrier_init(acc_empty + i, 4 * self.cx)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.pair):
            cute.arch.cluster_arrive_relaxed()
            cute.arch.cluster_wait()
        else:
            cute.arch.barrier()

        if warp_idx == 0:
            self.pk_weight_warp(bar_full, bar_empty, sA, a_map, cid, ncl, my_tiles, k_tiles, pair_v, leader, tslot)
        elif warp_idx == 1:
            b_tile = cute.local_tile(mB, (self.b_rows, self.cta_k), (pair_v, None, 0))
            b_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")
            self.pk_activation_warp(bar_full, bar_empty, b_tile, sB, b_map, my_tiles, k_tiles, leader, tslot)
        elif warp_idx == 2:
            k_blocks = self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2])
            self.pk_mma_warp(
                bar_full, bar_empty, acc_full, acc_empty, bar_tmem_alloc, tiled_mma, sA, sB, tmem_base_ptr,
                acc_layout, k_blocks, my_tiles, k_tiles, pair_v, leader, tslot,
            )  # fmt: skip
        elif warp_idx >= 4:
            self.pk_epilog(
                acc_full, acc_empty, bar_tmem_alloc, tmem_base_ptr, acc_layout, mC, cid, ncl, my_tiles,
                cute.arch.thread_idx()[0] - 128, mC.element_type, utils.LayoutEnum.from_tensor(mC), pair_v,
                leader, tslot,
            )  # fmt: skip
        if cutlass.const_expr(self.pair):
            # no CTA of the pair exits while its peer may still touch its SMEM / TMEM (remote barriers, MMA operands)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

    @cute.experimental.jit
    def pk_weight_warp(
        self, bar_full, bar_empty, s_tile: cute.Tensor, a_map: cutlass.Int64, cid: cutlass.Int32,
        ncl: cutlass.Int32, my_tiles: cutlass.Int32, k_tiles: cutlass.Int32, pair_v: cutlass.Int32,
        leader: cutlass.Int32, tslot: cutlass.Int64,
    ):  # fmt: skip
        """A: the CTA's weight boxes of all its tiles through one continuous ring (issued before the PDL wait)."""
        stages = self.num_ab_stage
        stage_bytes = cute.size_in_bytes(
            s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))
        )
        _acquire_tensor_map(a_map)
        atoms = self.cta_k // ATOM_K
        stage = Int32(0)
        phase = Int32(1)
        # prefetch cursor (tile pi, K tile pk), `pf` positions ahead of the loads
        pi = Int32(0)
        pk = Int32(0)
        if cutlass.const_expr(self.pf > 0):
            for _ in cutlass.range(self.pf, unroll=1):
                pi, pk = self.pk_prefetch(a_map, cid, ncl, my_tiles, k_tiles, pair_v, pi, pk)
        for i in cutlass.range(my_tiles, unroll=1):
            row0 = ((cid + i * ncl) * self.cx + pair_v) * self.cta_m
            blk0 = ((cid + i * ncl) * self.cx + pair_v) * (k_tiles * atoms)
            for k_tile in cutlass.range(k_tiles, unroll=1):
                if cutlass.const_expr(self.pf > 0):
                    pi, pk = self.pk_prefetch(a_map, cid, ncl, my_tiles, k_tiles, pair_v, pi, pk)
                cute.arch.mbarrier_wait(bar_empty + stage, phase)
                with cute.arch.elect_one():
                    self._arm(bar_full + stage, stage_bytes, leader)
                with cute.arch.elect_one():
                    k0 = k_tile * self.cta_k
                    tile = s_tile[None, None, None, stage].iterator
                    for atom in cutlass.range_constexpr(atoms):
                        if cutlass.const_expr(self.tc):
                            self._weight_box(tile + atom * self.cta_m * ATOM_K, bar_full + stage, a_map, Int32(0),
                                             (blk0 + k_tile * atoms + atom) * self.cta_m)
                        else:
                            self._weight_box(tile + atom * self.cta_m * ATOM_K, bar_full + stage, a_map,
                                             k0 + atom * ATOM_K, row0)
                stage = stage + Int32(1)
                if stage == stages:
                    stage = Int32(0)
                    phase = phase ^ Int32(1)
        if cutlass.const_expr(self.trace):
            if cute.arch.lane_idx() == 0:
                self.tstamp(tslot, 27)
        cute.arch.griddepcontrol_launch_dependents()
        self.pk_drain(bar_empty, stage, phase)

    @cute.experimental.jit
    def pk_prefetch(self, a_map: cutlass.Int64, cid: cutlass.Int32, ncl: cutlass.Int32, my_tiles: cutlass.Int32,
                    k_tiles: cutlass.Int32, pair_v: cutlass.Int32, pi: cutlass.Int32, pk: cutlass.Int32):
        """Prefetch the weight boxes of ring position (pi, pk) into L2 (if it exists); return the next position."""
        if pi < my_tiles:
            with cute.arch.elect_one():
                row = ((cid + pi * ncl) * self.cx + pair_v) * self.cta_m
                for atom in cutlass.range_constexpr(self.cta_k // ATOM_K):
                    _tma_prefetch_l2(a_map, pk * self.cta_k + atom * ATOM_K, row)
        pk = pk + Int32(1)
        if pk == k_tiles:
            pk = Int32(0)
            pi = pi + Int32(1)
        return pi, pk

    @cute.experimental.jit
    def pk_activation_warp(
        self, bar_full, bar_empty, g_tile: cute.Tensor, s_tile: cute.Tensor, cta_v_map: cute.Layout,
        my_tiles: cutlass.Int32, k_tiles: cutlass.Int32, leader: cutlass.Int32, tslot: cutlass.Int64,
    ):  # fmt: skip
        """B (the activations, the same rows for every tile): after the PDL wait, through the same ring."""
        stages = self.num_ab_stage
        stage_bytes = cute.size_in_bytes(
            s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))
        )
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.trace):
            if cute.arch.lane_idx() == 0:
                self.tstamp(tslot, 1)
        op = cute_ext.OperationTypeEnum.SM100_TMA_LOAD_2SM if self.pair else cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        stage = Int32(0)
        phase = Int32(1)
        for i in cutlass.range(my_tiles, unroll=1):
            for k_tile in cutlass.range(k_tiles, unroll=1):
                cute.arch.mbarrier_wait(bar_empty + stage, phase)
                if cutlass.const_expr(self.diag & 2):
                    with cute.arch.elect_one():
                        self._arm(bar_full + stage, 0, leader)
                else:
                    with cute.arch.elect_one():
                        self._arm(bar_full + stage, stage_bytes, leader)
                    cute_ext.tma_load(
                        g_tile[None, None, k_tile],
                        s_tile[None, None, None, stage],
                        (bar_full + stage).value,
                        cta_v_map=cta_v_map,
                        tma_operation_type=op,
                        update_expect_tx=False,
                    )
                stage = stage + Int32(1)
                if stage == stages:
                    stage = Int32(0)
                    phase = phase ^ Int32(1)
        self.pk_drain(bar_empty, stage, phase)

    @cute.experimental.jit
    def pk_drain(self, bar_empty, stage: cutlass.Int32, phase: cutlass.Int32):
        """Wait until the MMA released every ring stage (the CTA's SMEM stays valid for the pair's last MMAs)."""
        stages = self.num_ab_stage
        for _ in cutlass.range(stages, unroll=1):
            cute.arch.mbarrier_wait(bar_empty + stage, phase)
            stage = stage + Int32(1)
            if stage == stages:
                stage = Int32(0)
                phase = phase ^ Int32(1)

    @cute.experimental.jit
    def pk_mma_warp(
        self, bar_full, bar_empty, acc_full, acc_empty, bar_tmem_alloc,
        tiled_mma: cute.TiledMma, sA: cute.Tensor, sB: cute.Tensor, tmem_base_ptr,
        acc_layout: cutlass.Constexpr, mma_inst_tile_k: cutlass.Constexpr, my_tiles: cutlass.Int32,
        k_tiles: cutlass.Int32, pair_v: cutlass.Int32, leader: cutlass.Int32, tslot: cutlass.Int64,
    ):  # fmt: skip
        cute.arch.alloc_tmem(self.tmem_cols, tmem_base_ptr, is_two_cta=self.pair)
        _fence_tcgen05(before=True)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=self.pair)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        acc_all = cute.make_tensor(tmem_ptr, acc_layout)
        cmask = None
        if cutlass.const_expr(self.pair):
            cmask = Int32(3) << leader
        if pair_v == 0:
            mma_atom = cute.make_mma_atom(tiled_mma.op)
            stage = Int32(0)
            phase = Int32(0)
            for i in cutlass.range(my_tiles, unroll=1):
                buf = i % Int32(2)
                # both CTAs' epilogues released this buffer (tile i - 2); a fresh barrier passes parity 1
                _wait_cluster(acc_empty + buf, ((i // Int32(2)) & Int32(1)) ^ Int32(1))
                _fence_tcgen05()
                accumulator = acc_all[None, None, None, buf]
                for k_tile in cutlass.range(k_tiles, unroll=1):
                    cute.arch.mbarrier_wait(bar_full + stage, phase)
                    _fence_tcgen05()
                    if cutlass.const_expr(self.trace):
                        if cute.arch.lane_idx() == 0:
                            if i < TRACE_TILES:
                                if k_tile == 0:
                                    self.tstamp(tslot, Int32(2) + Int32(2) * i)
                                if k_tile == k_tiles - 1:
                                    self.tstamp(tslot, Int32(3) + Int32(2) * i)
                    for k_block in range(0 if self.diag & 1 else mma_inst_tile_k):
                        accumulate = k_tile != 0 if k_block == 0 else True
                        mma_atom.set(tcgen05.Field.ACCUMULATE, accumulate)
                        cute_ext.dot(
                            mma_atom,
                            cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                            cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                            accumulator,
                        )
                    with cute.arch.elect_one():
                        tcgen05.commit(bar_empty + stage, cmask, self.cta_group)
                    stage = stage + Int32(1)
                    if stage == self.num_ab_stage:
                        stage = Int32(0)
                        phase = phase ^ Int32(1)
                with cute.arch.elect_one():
                    tcgen05.commit(acc_full + buf, cmask, self.cta_group)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)  # the release lands in phase 1
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        _fence_tcgen05()
        cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols, is_two_cta=self.pair)

    @cute.experimental.jit
    def pk_epilog(
        self, acc_full, acc_empty, bar_tmem_alloc, tmem_base_ptr, acc_layout: cutlass.Constexpr,
        mC: cute.Tensor, cid: cutlass.Int32, ncl: cutlass.Int32, my_tiles: cutlass.Int32,
        epi_tid: cutlass.Int32, c_dtype: cutlass.Constexpr, d_layout: cutlass.Constexpr, pair_v: cutlass.Int32,
        leader: cutlass.Int32, tslot: cutlass.Int64,
    ):  # fmt: skip
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _fence_tcgen05()
        acc_all = cute.make_tensor(cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr), acc_layout)
        epi_tile = (self.cta_m, self.epi_n)
        load_op = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k), d_layout, c_dtype, self.acc_dtype,
            epi_tile, False,
        )  # fmt: skip
        acc_epi0 = cute.flat_divide(acc_all[((None, None), 0, 0, 0)], epi_tile)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(load_op, acc_epi0[None, None, 0, 0])
        gD0 = cute.flat_divide(cute.local_tile(mC, (self.cta_m, self.cta_n), (pair_v, 0, 0)), epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD0, epi_tid)
        rmem = cute.AddressSpace.rmem
        rAcc = cute_ext.allocate(self.acc_dtype, rmem, rmem_layout, alignment=32)
        rD = cute_ext.allocate(c_dtype, rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)
        nsub = self.subtiles
        lane = cute.arch.lane_idx()
        for i in cutlass.range(my_tiles, unroll=1):
            buf = i % Int32(2)
            cute.arch.mbarrier_wait(acc_full + buf, (i // Int32(2)) & Int32(1))
            _fence_tcgen05()
            acc_epi = cute.flat_divide(acc_all[((None, None), 0, 0, buf)], epi_tile)
            m_blk = (cid + i * ncl) * self.cx + pair_v
            gD_epi = cute.flat_divide(cute.local_tile(mC, (self.cta_m, self.cta_n), (m_blk, 0, 0)), epi_tile)
            for j in cutlass.range_constexpr(nsub):
                cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, j], rAcc)
                if cutlass.const_expr(j == nsub - 1):
                    # every tcgen05.ld of this buffer done -> release it to the pair leader's MMA warp
                    cute.arch.fence_view_async_tmem_load()
                    _fence_tcgen05(before=True)
                    cute.arch.sync_warp()
                    # only tiles i + 2 < my_tiles have a waiter; a later remote arrival could land after the leader
                    # exited (in the next grid's CTA under PDL)
                    if lane == 0:
                        if i + Int32(2) < my_tiles:
                            _arrive_remote(acc_empty + buf, leader)
                rD.store(rAcc.load().to(c_dtype))
                cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, j])
        if cutlass.const_expr(self.trace):
            if epi_tid == 0:
                self.tstamp(tslot, 26)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)


# ---------------------------------------------------------------- host side

from functools import cache as _cache  # noqa: E402


@_cache
def compile_pk7(tactic, arch, diag=0, pf=0, hint=0, tc=False):
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0)
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), cutlass.Int32(0), make_fake_stream())
    return cute.experimental.compile(PK7Gemm(tactic=tactic, diag=diag, pf=pf, hint=hint, tc=tc), *args, options=f"--gpu-arch={arch}")


def sm_count(device):
    import torch

    return torch.cuda.get_device_properties(device).multi_processor_count


def tile_contiguous(weight):
    """W [N, K] -> W' [N / 128, K / 64, 128, 64] (a new tensor): block (row block, K64 tile) = one contiguous 16 KB run,
    the byte order PK7's tc map reads with {64, 128} SW128 boxes (the same SMEM image as the row-major map)."""
    n, k = weight.shape
    assert n % 128 == 0 and k % 64 == 0, (n, k)
    return weight.view(n // 128, 128, k // 64, 64).permute(0, 2, 1, 3).contiguous()


class PK7Projection:
    """`out[M, N] = x[M, K] @ weight[N, K]^T` (BF16 out) on PK7, one tactic per row count (caller-owned outputs).
    `ncta` (default: the SM count rounded down to the cluster) is the persistent grid."""

    def __init__(self, weight, tactics, *, ncta=None, diag=0, pf=0, hint=0, l2promo=256, tc=False, tc_weight=None):
        from .projection import PreparedProjection

        self.base = PreparedProjection(weight, {})
        self.tactics = dict(tactics)
        self.kernels = {}
        self.diag = diag
        self.pf = pf
        self.hint, self.l2promo, self.tc = hint, l2promo, tc
        self.wtc = None
        if tc_weight is not None:
            # the caller already holds W' (e.g. the lm_head re-laid out in place: `weight` is then only the [N, K]
            # shape carrier and must not be read as row-major)
            self.tc, self.wtc = True, tc_weight
        elif tc:
            self.wtc = tile_contiguous(weight).view(-1, 64)  # bench: a second copy
        cx = 2 if any(t.pair for t in self.tactics.values()) else 1
        self.ncta = ncta or (sm_count(weight.device) // cx) * cx

    def prepare(self):
        import torch

        from ..common.host import architecture

        b = self.base
        n = b.weight.shape[0]
        for rows, t in self.tactics.items():
            assert n % (t.mma_m * (2 if t.pair else 1)) == 0, (n, t)
        with torch.accelerator.device_index(b.device.index):
            for rows, t in self.tactics.items():
                self.kernels[rows] = (compile_pk7(t, architecture(b.device), self.diag, self.pf, self.hint, self.tc),
                                      self.weight_map(t.mma_m))
        return self

    def weight_map(self, rows):
        """A's device TMA map (box {64, rows}, SW128); `l2promo` 256 = PreparedProjection's (K7's) map."""
        if self.l2promo == 256 and not self.tc:
            return self.base.weight_map(rows)
        import cuda.bindings.driver as cuda
        import torch

        from ..common.host import tensor_maps

        w = self.base.weight if self.wtc is None else self.wtc
        key = ("pk7", rows, self.l2promo, self.tc)
        if key not in self.base.maps:
            promo = {0: cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_NONE,
                     256: cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                     64: cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_64B,
                     128: cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_128B}[self.l2promo]
            dtype = {torch.bfloat16: cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16}[w.dtype]
            n, k = w.shape
            spec = (w.data_ptr(), dtype, (k, n), (w.stride(0) * w.element_size(),), (64, rows),
                    cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B, promo)
            self.base.maps[key] = tensor_maps([spec], w.device)
        return (Int64(self.base.maps[key].data_ptr()),)

    def run(self, x, out, trace=None):
        from ..common.host import stream as current_stream
        from .projection import matrix_view

        b = self.base
        code, extra = self.kernels[x.shape[0]]
        y = matrix_view(out, output=True)
        bias = y if trace is None else matrix_view(trace, output=True)
        code(b.weight_view, matrix_view(x), y, bias, *extra, Int32(self.ncta), current_stream(b.device))
        return out
