# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""PK7-TT2 (used by runtime/lmhead_tp4.py: the lm_head node-TP4 shard at 4 S > 256 rows): PK7 with TWO token tiles per weight tile.

PK7 holds one token tile (mma_n <= 256) per weight tile; at 4 x 84 = 336 rows the lm_head shard ran in two chunks and
streamed the 587 MB shard twice (G 191 us vs 95.5). Here every weight stage feeds two MMAs (token tile 0 -> TMEM
accumulator 0, token tile 1 -> accumulator 1; 2 x mma_n <= 512 columns), so the weight is streamed once. The cross-tile
TMEM double buffer is given up: the MMA warp waits for the epilogue to drain both accumulators of tile i - 1 before tile i.
Arithmetic per output element: the same tcgen05 M256 (pair) MMAs over the same K stages in the same order, FP32 accumulate,
one BF16 rounding -> bitwise equal to PK7 / K7 split 1 (each token tile is an independent MMA N slice).
Activation rows >= M are TMA zero-filled; output columns >= M of token tile 1 land in the caller's buffer rows (the caller
passes a buffer with >= 2 mma_n rows)."""
import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass import Int32, Int64
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import tcgen05

# PK7 (pk7.py) builds on the K7 pair core (k7_pair.py, = k7_bf.py of the reference tree), so the helpers come from there
from .k7_pair import SMEM_CAPACITY, K7Tactic, _arrive_remote, _fence_tcgen05, _smem, _wait_cluster
from .pk7 import PK7Gemm


def tt2_tactic(m, cta_k=64):
    """Two token tiles of mma_n = ceil(m / 2) rounded up to 32 (pair), the deepest ring with 2 B stages."""
    half = -(-m // 2)
    mma_n = min(256, -(-half // 32) * 32)
    per = (128 + 2 * (mma_n // 2)) * cta_k * 2
    st = max(2, min(8, (SMEM_CAPACITY - 4096) // per))
    return K7Tactic(128, mma_n, 1, st, cta_k, pair=True)


class PK7Tt2(PK7Gemm):
    def __init__(self, *, tactic: K7Tactic, hint: int = 0, tc: bool = False):
        super().__init__(tactic=tactic, hint=hint, tc=tc)
        need = 2 * tactic.mma_n
        self.tmem_cols = next(c for c in (32, 64, 128, 256, 512) if c >= need)

    @cute.experimental.jit
    def __call__(self, a: cute.Tensor, b: cute.Tensor, c: cute.Tensor, bias: cute.Tensor,
                 a_map: cutlass.Int64, ncta: cutlass.Int32, stream: _cuda.CUstream):  # fmt: skip
        self.kernel(a, b, c, bias, a_map).launch(
            grid=(ncta, 1, 1), block=(self.threads_per_cta, 1, 1), cluster=(self.cx, 1, 1),
            smem=cute.Int64(utils.get_smem_capacity_in_bytes("sm_100")), stream=stream, use_pdl=True,
        )

    @cute.experimental.kernel
    def kernel(self, mA: cute.Tensor, mB: cute.Tensor, mC: cute.Tensor, mBias: cute.Tensor,
               a_map: cutlass.Int64):  # fmt: skip
        stages = self.num_ab_stage
        ab_dtype = mA.element_type
        majors = (utils.LayoutEnum.from_tensor(t).mma_major_mode() for t in (mA, mB))
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype, ab_dtype, *majors, self.acc_dtype, self.cta_group, self.mma_tiler_mn,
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

        shape = (tiled_mma, mnk_tiler, ab_dtype, stages)
        sA = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_a(*shape))
        sB = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_b(*shape))
        sB2 = _smem(ab_dtype, None, 1024, sm100_utils.make_smem_layout_b(*shape))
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
            b_tile2 = cute.local_tile(mB, (self.b_rows, self.cta_k), (Int32(2) + pair_v, None, 0))
            b_map = cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B")
            self.tt_activation_warp(bar_full, bar_empty, b_tile, b_tile2, sB, sB2, b_map, my_tiles, k_tiles, leader)
        elif warp_idx == 2:
            k_blocks = self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2])
            self.tt_mma_warp(
                bar_full, bar_empty, acc_full, acc_empty, bar_tmem_alloc, tiled_mma, sA, sB, sB2, tmem_base_ptr,
                acc_layout, k_blocks, my_tiles, k_tiles, pair_v, leader,
            )  # fmt: skip
        elif warp_idx >= 4:
            self.tt_epilog(
                acc_full, acc_empty, bar_tmem_alloc, tmem_base_ptr, acc_layout, mC, cid, ncl, my_tiles,
                cute.arch.thread_idx()[0] - 128, mC.element_type, utils.LayoutEnum.from_tensor(mC), pair_v, leader,
            )  # fmt: skip
        if cutlass.const_expr(self.pair):
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()

    @cute.experimental.jit
    def tt_activation_warp(self, bar_full, bar_empty, g_tile: cute.Tensor, g_tile2: cute.Tensor, s_tile: cute.Tensor,
                           s_tile2: cute.Tensor, cta_v_map: cute.Layout, my_tiles: cutlass.Int32,
                           k_tiles: cutlass.Int32, leader: cutlass.Int32):  # fmt: skip
        stages = self.num_ab_stage
        stage_bytes = cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0)))
        cute.arch.griddepcontrol_wait()
        op = cute_ext.OperationTypeEnum.SM100_TMA_LOAD_2SM if self.pair else cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        stage = Int32(0)
        phase = Int32(1)
        for i in cutlass.range(my_tiles, unroll=1):
            for k_tile in cutlass.range(k_tiles, unroll=1):
                cute.arch.mbarrier_wait(bar_empty + stage, phase)
                with cute.arch.elect_one():
                    self._arm(bar_full + stage, 2 * stage_bytes, leader)
                cute_ext.tma_load(g_tile[None, None, k_tile], s_tile[None, None, None, stage], (bar_full + stage).value,
                                  cta_v_map=cta_v_map, tma_operation_type=op, update_expect_tx=False)
                cute_ext.tma_load(g_tile2[None, None, k_tile], s_tile2[None, None, None, stage],
                                  (bar_full + stage).value, cta_v_map=cta_v_map, tma_operation_type=op,
                                  update_expect_tx=False)
                stage = stage + Int32(1)
                if stage == stages:
                    stage = Int32(0)
                    phase = phase ^ Int32(1)
        self.pk_drain(bar_empty, stage, phase)

    @cute.experimental.jit
    def tt_mma_warp(self, bar_full, bar_empty, acc_full, acc_empty, bar_tmem_alloc, tiled_mma: cute.TiledMma,
                    sA: cute.Tensor, sB: cute.Tensor, sB2: cute.Tensor, tmem_base_ptr, acc_layout: cutlass.Constexpr,
                    mma_inst_tile_k: cutlass.Constexpr, my_tiles: cutlass.Int32, k_tiles: cutlass.Int32,
                    pair_v: cutlass.Int32, leader: cutlass.Int32):  # fmt: skip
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
            acc0 = acc_all[None, None, None, 0]
            acc1 = acc_all[None, None, None, 1]
            for i in cutlass.range(my_tiles, unroll=1):
                # the epilogue drained both accumulators of tile i - 1 (a fresh barrier passes parity 1)
                _wait_cluster(acc_empty + 0, (i & Int32(1)) ^ Int32(1))
                _fence_tcgen05()
                for k_tile in cutlass.range(k_tiles, unroll=1):
                    cute.arch.mbarrier_wait(bar_full + stage, phase)
                    _fence_tcgen05()
                    for k_block in range(mma_inst_tile_k):
                        accumulate = k_tile != 0 if k_block == 0 else True
                        mma_atom.set(tcgen05.Field.ACCUMULATE, accumulate)
                        cute_ext.dot(mma_atom, cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                                     cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3), acc0)
                    for k_block in range(mma_inst_tile_k):
                        accumulate = k_tile != 0 if k_block == 0 else True
                        mma_atom.set(tcgen05.Field.ACCUMULATE, accumulate)
                        cute_ext.dot(mma_atom, cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                                     cute.append_ones(sB2[None, None, k_block, stage], up_to_rank=3), acc1)
                    with cute.arch.elect_one():
                        tcgen05.commit(bar_empty + stage, cmask, self.cta_group)
                    stage = stage + Int32(1)
                    if stage == self.num_ab_stage:
                        stage = Int32(0)
                        phase = phase ^ Int32(1)
                with cute.arch.elect_one():
                    tcgen05.commit(acc_full + 0, cmask, self.cta_group)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 1)
        _fence_tcgen05()
        cute.arch.dealloc_tmem(tmem_ptr, self.tmem_cols, is_two_cta=self.pair)

    @cute.experimental.jit
    def tt_epilog(self, acc_full, acc_empty, bar_tmem_alloc, tmem_base_ptr, acc_layout: cutlass.Constexpr,
                  mC: cute.Tensor, cid: cutlass.Int32, ncl: cutlass.Int32, my_tiles: cutlass.Int32,
                  epi_tid: cutlass.Int32, c_dtype: cutlass.Constexpr, d_layout: cutlass.Constexpr,
                  pair_v: cutlass.Int32, leader: cutlass.Int32):  # fmt: skip
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.mbarrier_wait(bar_tmem_alloc, 0)
        _fence_tcgen05()
        acc_all = cute.make_tensor(cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr), acc_layout)
        epi_tile = (self.cta_m, self.epi_n)
        load_op = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k), d_layout, c_dtype, self.acc_dtype, epi_tile, False,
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
            cute.arch.mbarrier_wait(acc_full + 0, i & Int32(1))
            _fence_tcgen05()
            m_blk = (cid + i * ncl) * self.cx + pair_v
            for t in cutlass.range_constexpr(2):
                acc_epi = cute.flat_divide(acc_all[((None, None), 0, 0, t)], epi_tile)
                gD_epi = cute.flat_divide(cute.local_tile(mC, (self.cta_m, self.cta_n), (m_blk, t, 0)), epi_tile)
                for j in cutlass.range_constexpr(nsub):
                    cute_ext.partition_and_copy(thr_t2r, acc_epi[None, None, 0, j], rAcc)
                    if cutlass.const_expr(t == 1 and j == nsub - 1):
                        cute.arch.fence_view_async_tmem_load()
                        _fence_tcgen05(before=True)
                        cute.arch.sync_warp()
                        if lane == 0:
                            if i + Int32(1) < my_tiles:
                                _arrive_remote(acc_empty + 0, leader)
                    rD.store(rAcc.load().to(c_dtype))
                    cute_ext.partition_and_copy(thr_t2r, rD, gD_epi[None, None, 0, j])
        cute.arch.mbarrier_arrive(bar_tmem_alloc)


_CACHE = {}


def compile_tt2(tactic, arch, hint=1, tc=True):
    from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

    key = (tactic, arch, hint, tc)
    if key in _CACHE:
        return _CACHE[key]

    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0)
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), cutlass.Int32(0), make_fake_stream())
    _CACHE[key] = cute.experimental.compile(PK7Tt2(tactic=tactic, hint=hint, tc=tc), *args,
                                            options=f"--gpu-arch={arch}")
    return _CACHE[key]


class Tt2Runner:
    """Runs PK7-TT2 on an existing PK7Projection's prepared base / weight map (same W' view, same ncta)."""

    def __init__(self, eng, rows_list):
        from ..common.host import architecture

        self.eng = eng
        b = eng.base
        self.kernels = {}
        for m in rows_list:
            t = tt2_tactic(m)
            self.kernels[m] = (compile_tt2(t, architecture(b.device), hint=eng.hint or 1, tc=eng.tc),
                               eng.weight_map(t.mma_m), t)

    def run(self, x, out):
        from ..common.host import stream as current_stream
        from .projection import matrix_view

        b = self.eng.base
        code, extra, _ = self.kernels[x.shape[0]]
        y = matrix_view(out, output=True)
        code(b.weight_view, matrix_view(x), y, y, *extra, Int32(self.eng.ncta), current_stream(b.device))
        return out
