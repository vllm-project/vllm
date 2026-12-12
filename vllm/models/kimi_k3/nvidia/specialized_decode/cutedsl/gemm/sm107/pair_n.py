# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Pair-N sm_107 MXFP8 GEMM: one weight pass for two 192-token sub-tiles.

The ``swap_ab`` 2-CTA (256 W, 192 tokens) tile of ``dense_blockscaled_gemm_sm107``, with
each cluster owning a PAIR of consecutive N192 token tiles (2p, 2p+1): per k-block the TMA
warp loads the weight operand A (and SFA) once and both token sub-tiles B[2p], B[2p+1]
(and their SFB), and the MMA warp issues two MMAs that read the same A stage into the two
192-column TMEM accumulators. A cluster covers 384 tokens, so 49 x ceil(R / 384) clusters
(98 at R 385-768, one wave), each reading its 256 weight rows once.

Per output element the K order is the N192 tile's (same k-blocks, same MMA instruction,
same SFB words: sub 0 is an even N192 tile, sub 1 an odd one with the 2-word TMEM shift),
so the result is bitwise the N192 swap tile's. A sub-tile past the last row is loaded as
TMA zero fill and its store is clipped by the C descriptor.

Scope: swap_ab (weight = A), MMA tiler (256, 192), cluster (2, 1), one producer, no
prefetch, no push / die claim / MXFP8 output. Its own module: nothing here changes the
code of the parent kernel or its helpers.
"""

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import cutlass.utils.rubin_helpers as sm107_utils
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.tcgen05.mma import CollectorOp
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from .dense_blockscaled_gemm_sm107 import Sm107BlockScaledPersistentDenseGemmKernel
from .epilogue_utils import epilogue_tma_store_with_alpha

PAIR = 2  # token sub-tiles per cluster


class Sm107PairNGemmKernel(Sm107BlockScaledPersistentDenseGemmKernel):
    """``Sm107BlockScaledPersistentDenseGemmKernel`` on the pair-N schedule (module
    docstring). Constructed with the sub-tile's MMA tiler (256, 192, 128)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not (self.weight_is_a and self.use_2cta_instrs and self.mma_tiler[:2] == (256, 192)
                and self.cluster_shape_mn == (2, 1) and self.num_producers == 1
                and not self.enable_breuse and not self.push and not self.die_claim
                and self.prefetch_dist_param == 0):  # fmt: skip
            raise ValueError("pair-N: swap_ab 2-CTA (256, 192) cluster (2, 1), one producer, no prefetch")

    @staticmethod
    def _compute_grid(c, cta_tile_shape_mnk, cluster_shape_mn, max_active_clusters,
                      swizzle_size=1, raster_order="m"):  # fmt: skip
        # the scheduler walks pair tiles: N = PAIR x 192 tokens
        pair_tile = (cta_tile_shape_mnk[0], cta_tile_shape_mnk[1] * PAIR, cta_tile_shape_mnk[2])
        return Sm107BlockScaledPersistentDenseGemmKernel._compute_grid(
            c, pair_tile, cluster_shape_mn, max_active_clusters, swizzle_size, raster_order
        )

    def _setup_attributes(self):
        super()._setup_attributes()
        tiled_mma = sm107_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype, self.b_dtype, self.a_major_mode, self.b_major_mode, self.sf_dtype,
            self.sf_vec_size, self.cta_group, self.mma_inst_shape,
            a_collector_op=CollectorOp.DISCARD, b_collector_op=CollectorOp.DISCARD,
            atom_layout_mnk=(1, 1, 1), permutation_mnk=self._get_mma_permutation_mnk(),
        )  # fmt: skip
        mt, sv = self.mma_tiler, self.sf_vec_size
        a1 = cute.size_in_bytes(self.a_dtype, sm100_utils.make_smem_layout_a(tiled_mma, mt, self.a_dtype, 1))
        b1 = cute.size_in_bytes(self.b_dtype, sm100_utils.make_smem_layout_b(tiled_mma, mt, self.b_dtype, 1))
        sfa1 = cute.size_in_bytes(self.sf_dtype, blockscaled_utils.make_smem_layout_sfa(tiled_mma, mt, sv, 1))
        sfb1 = cute.size_in_bytes(self.sf_dtype, blockscaled_utils.make_smem_layout_sfb(tiled_mma, mt, sv, 1))
        c1 = cute.size_in_bytes(
            self.c_dtype, sm100_utils.make_smem_layout_epi(self.c_dtype, self.c_layout, self.epi_tile, 1)
        )
        per_stage = a1 + PAIR * (b1 + sfb1) + sfa1
        stages = (self.smem_capacity - 1024 - 2 * c1) // per_stage
        if getattr(self, "max_ab_stages", 0):
            stages = min(stages, self.max_ab_stages)
        self.num_ab_stage = stages
        self.num_c_stage = 2 + (self.smem_capacity - stages * per_stage - 1024 - 2 * c1) // c1
        self.pair_stage_bytes = per_stage
        # one slot of each operand: stage s holds A[s], SFA[s], B[PAIR s + j], SFB[PAIR s + j]
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(tiled_mma, mt, self.a_dtype, stages)
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(tiled_mma, mt, self.b_dtype, PAIR * stages)
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(tiled_mma, mt, sv, stages)
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(tiled_mma, mt, sv, PAIR * stages)
        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype, self.c_layout, self.epi_tile, self.num_c_stage
        )
        # the parent's tx count covers one B and one SFB slot; the pair loads PAIR of each
        self.pair_extra_tx_bytes = (PAIR - 1) * (b1 + sfb1) * 2
        # TMEM: PAIR x 192 accumulator columns (= the parent's 2 acc stages), SFA, PAIR SFB regions
        assert self.num_acc_stage == PAIR, self.num_acc_stage
        self.pair_tmem_cols = self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols + PAIR * self.num_sfb_tmem_cols
        assert self.pair_tmem_cols <= self.num_tmem_alloc_cols, (self.pair_tmem_cols, self.num_tmem_alloc_cols)
        print(
            f"[PAIRN] stages={stages} c_stages={self.num_c_stage} stage_bytes={per_stage} (A {a1} B {b1}x{PAIR} "
            f"SFA {sfa1} SFB {sfb1}x{PAIR} C {c1}) tmem_cols={self.pair_tmem_cols} (acc "
            f"{self.num_accumulator_tmem_cols} sfa {self.num_sfa_tmem_cols} sfb {self.num_sfb_tmem_cols}x{PAIR})"
        )

    @cute.jit
    def kernel_impl(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_bkeep,
        tiled_mma_breuse,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        tCtSFA_layout: cute.Layout,
        tCtSFB_layout: cute.Layout,
        c_smem_layout_staged,
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
        epilogue_op: cutlass.Constexpr,
        cluster_shape_mn,
        num_tma_producer: int,
        is_a_mcast: bool,
        is_b_mcast: bool,
        alpha: cute.Tensor,
        mSFC_mnl=None,
    ):
        alpha_value = alpha[0].to(self.c_dtype)
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_c)

        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(cta_rank_in_cluster)
        tidx, _, _ = cute.arch.thread_idx()

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, num_tma_producer),
            tx_count=self.num_tma_load_bytes + self.pair_extra_tx_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, len(self.epilog_warp_id) * 2),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
            arch=self.arch,
        )
        pipeline_init_arrive(cluster_shape_mn=cluster_shape_mn, is_relaxed=True)

        sC = storage.sC.get_tensor(c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner)
        sA = storage.sA.get_tensor(a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner)
        sB = storage.sB.get_tensor(b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        a_full_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
        )
        b_full_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
        )
        sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
        )
        sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1
        )

        gA_mkl = cute.local_tile(mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gB_nkl = cute.local_tile(mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None))
        gSFA_mkl = cute.local_tile(mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))
        gSFB_nkl = cute.local_tile(
            mSFB_nkl, cute.slice_(self.mma_tiler_sfb, (0, None, None)), (None, None, None)
        )
        gC_mnl = cute.local_tile(mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None))
        k_tile_cnt = cute.size(gA_mkl, mode=[3])

        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        tCgC = thr_mma.partition_C(gC_mnl)

        a_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a, block_in_cluster_coord_vmnk[2], a_cta_layout,
            cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3),
        )  # fmt: skip
        b_cta_layout = cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b, block_in_cluster_coord_vmnk[1], b_cta_layout,
            cute.group_modes(sB, 0, 3), cute.group_modes(tCgB, 0, 3),
        )  # fmt: skip
        tAsSFA, tAgSFA = cpasync.tma_partition(
            tma_atom_sfa, block_in_cluster_coord_vmnk[2], a_cta_layout,
            cute.group_modes(sSFA, 0, 3), cute.group_modes(tCgSFA, 0, 3),
        )  # fmt: skip
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        sfb_cta_layout = cute.make_layout(cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape)
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb, block_in_cluster_coord_sfb_vmnk[1], sfb_cta_layout,
            cute.group_modes(sSFB, 0, 3), cute.group_modes(tCgSFB, 0, 3),
        )  # fmt: skip
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, self.num_acc_stage))

        pipeline_init_wait(cluster_shape_mn=cluster_shape_mn)

        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()

        # TMA warp
        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            pre_left = cutlass.Int32(0)
            if cutlass.const_expr(self.prewait_stages > 0):
                if work_tile.is_valid_tile:
                    p_tc = work_tile.tile_idx
                    p_m = p_tc[0] // 2
                    p_a = tAgA[(None, p_m, None, p_tc[2])]
                    p_sfa = tAgSFA[(None, p_m, None, p_tc[2])]
                    pre_state = ab_producer_state.clone()
                    n_pre = cutlass.const_expr(min(self.prewait_stages, self.num_ab_stage))
                    for pk in cutlass.range_constexpr(n_pre):
                        ab_pipeline.producer_acquire(pre_state)
                        cute.copy(
                            tma_atom_a, p_a[(None, pre_state.count)], tAsA[(None, pre_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(pre_state),
                            mcast_mask=a_full_mcast_mask,
                        )  # fmt: skip
                        cute.copy(
                            tma_atom_sfa, p_sfa[(None, pre_state.count)], tAsSFA[(None, pre_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(pre_state),
                            mcast_mask=sfa_full_mcast_mask,
                        )  # fmt: skip
                        pre_state.advance()
                    pre_left = cutlass.Int32(n_pre)
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            while work_tile.is_valid_tile:
                tc = work_tile.tile_idx
                m_crd = tc[0] // 2
                n0 = tc[1] * PAIR  # first N192 token tile of the pair
                tAgA_slice = tAgA[(None, m_crd, None, tc[2])]
                tAgSFA_slice = tAgSFA[(None, m_crd, None, tc[2])]
                tBgB_s0 = tBgB[(None, n0, None, tc[2])]
                tBgB_s1 = tBgB[(None, n0 + 1, None, tc[2])]
                tBgSFB_s0 = tBgSFB[(None, n0, None, tc[2])]
                tBgSFB_s1 = tBgSFB[(None, n0 + 1, None, tc[2])]
                ab_producer_state.reset_count()
                peek_ab_empty_status = cutlass.Boolean(1)
                if ab_producer_state.count < k_tile_cnt:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):
                    kc = ab_producer_state.count
                    si = ab_producer_state.index
                    bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                    if k_tile >= pre_left:
                        ab_pipeline.producer_acquire(ab_producer_state, peek_ab_empty_status)
                        cute.copy(tma_atom_a, tAgA_slice[(None, kc)], tAsA[(None, si)],
                                  tma_bar_ptr=bar, mcast_mask=a_full_mcast_mask)  # fmt: skip
                        cute.copy(tma_atom_sfa, tAgSFA_slice[(None, kc)], tAsSFA[(None, si)],
                                  tma_bar_ptr=bar, mcast_mask=sfa_full_mcast_mask)  # fmt: skip
                    cute.copy(tma_atom_b, tBgB_s0[(None, kc)], tBsB[(None, si * PAIR)],
                              tma_bar_ptr=bar, mcast_mask=b_full_mcast_mask)  # fmt: skip
                    cute.copy(tma_atom_sfb, tBgSFB_s0[(None, kc)], tBsSFB[(None, si * PAIR)],
                              tma_bar_ptr=bar, mcast_mask=sfb_full_mcast_mask)  # fmt: skip
                    cute.copy(tma_atom_b, tBgB_s1[(None, kc)], tBsB[(None, si * PAIR + 1)],
                              tma_bar_ptr=bar, mcast_mask=b_full_mcast_mask)  # fmt: skip
                    cute.copy(tma_atom_sfb, tBgSFB_s1[(None, kc)], tBsSFB[(None, si * PAIR + 1)],
                              tma_bar_ptr=bar, mcast_mask=sfb_full_mcast_mask)  # fmt: skip
                    ab_producer_state.advance()
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if ab_producer_state.count < k_tile_cnt:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(ab_producer_state)
                pre_left = cutlass.Int32(0)
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            ab_pipeline.producer_tail(ab_producer_state)

        # MMA warp
        if warp_idx == self.mma_warp_id:
            if cutlass.const_expr(self.use_pdl and self.quiet_wait):
                cute.arch.griddepcontrol_wait()
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            sf_base = acc_tmem_ptr + self.num_accumulator_tmem_cols
            tCtSFA = cute.make_tensor(cute.recast_ptr(sf_base, dtype=self.sf_dtype), tCtSFA_layout)
            sfb0_col = sf_base + self.num_sfa_tmem_cols
            sfb1_col = sfb0_col + self.num_sfb_tmem_cols
            tCtSFB0 = cute.make_tensor(cute.recast_ptr(sfb0_col, dtype=self.sf_dtype), tCtSFB_layout)
            tCtSFB1 = cute.make_tensor(cute.recast_ptr(sfb1_col, dtype=self.sf_dtype), tCtSFB_layout)
            # MMA views: sub 0 is an even N192 tile (no shift), sub 1 an odd one (2 words)
            tCtSFB0_mma = tCtSFB0
            tCtSFB1_mma = cute.make_tensor(cute.recast_ptr(sfb1_col + 2, dtype=self.sf_dtype), tCtSFB_layout)
            sfa_s2t = self._mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            sfb0_s2t = self._mainloop_s2t_copy_and_partition(sSFB, tCtSFB0)
            sfb1_s2t = self._mainloop_s2t_copy_and_partition(sSFB, tCtSFB1)

            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            while work_tile.is_valid_tile:
                ab_consumer_state.reset_count()
                peek_ab_full_status = cutlass.Boolean(1)
                if ab_consumer_state.count < k_tile_cnt and is_leader_cta:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)
                acc_state0 = acc_producer_state.clone()
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)
                tCtAcc0 = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                acc_producer_state.advance()
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)
                tCtAcc1 = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                for k_tile in range(k_tile_cnt):
                    if is_leader_cta:
                        ab_pipeline.consumer_wait(ab_consumer_state, peek_ab_full_status)
                        si = ab_consumer_state.index
                        st = (None, None, None, None, si)
                        cute.copy(sfa_s2t.tiled_copy, sfa_s2t.sSF_compact[st], sfa_s2t.tSF_compact)
                        st0 = (None, None, None, None, si * PAIR)
                        st1 = (None, None, None, None, si * PAIR + 1)
                        cute.copy(sfb0_s2t.tiled_copy, sfb0_s2t.sSF_compact[st0], sfb0_s2t.tSF_compact)
                        cute.copy(sfb1_s2t.tiled_copy, sfb1_s2t.sSF_compact[st1], sfb1_s2t.tSF_compact)
                        num_kblocks = cute.size(tCrA, mode=[2])
                        for k_block in cutlass.range(num_kblocks, unroll_full=True):
                            a_crd = (None, None, k_block, si)
                            sf_crd = (None, None, k_block)
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0 or k_block != 0)
                            cute.gemm(
                                tiled_mma, tCtAcc0,
                                [tCrA[a_crd], tCtSFA[sf_crd]],
                                [tCrB[(None, None, k_block, si * PAIR)], tCtSFB0_mma[sf_crd]],
                                tCtAcc0,
                            )  # fmt: skip
                            cute.gemm(
                                tiled_mma, tCtAcc1,
                                [tCrA[a_crd], tCtSFA[sf_crd]],
                                [tCrB[(None, None, k_block, si * PAIR + 1)], tCtSFB1_mma[sf_crd]],
                                tCtAcc1,
                            )  # fmt: skip
                        ab_pipeline.consumer_release(ab_consumer_state)
                    ab_consumer_state.advance()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if ab_consumer_state.count < k_tile_cnt:
                        if is_leader_cta:
                            peek_ab_full_status = ab_pipeline.consumer_try_wait(ab_consumer_state)
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_state0)
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
            acc_pipeline.producer_tail(acc_producer_state)

        # epilogue warps: sub 0 -> N192 tile 2p, sub 1 -> tile 2p + 1 (rows past R are clipped)
        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_alloc_cols)
            if cutlass.const_expr(self.use_pdl and self.quiet_wait):
                cute.arch.griddepcontrol_wait()
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage,
                producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 32 * len(self.epilogue_warp_id)),
            )
            work_tile = tile_sched.initial_work_tile_info()
            tiles_done = cutlass.Int32(0)
            while work_tile.is_valid_tile:
                tc = work_tile.tile_idx
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()
                for sub in cutlass.range_constexpr(PAIR):
                    acc_consumer_state = epilogue_tma_store_with_alpha(
                        self, tidx, warp_idx, tma_atom_c, tCtAcc, sC, tCgC, epi_tile,
                        tiles_done, epilogue_op, alpha_value,
                        (tc[0] // 2, tc[1] * PAIR + sub, tc[2]),
                        acc_consumer_state, acc_pipeline, c_pipeline,
                    )  # fmt: skip
                    tiles_done = tiles_done + 1
            c_pipeline.producer_tail()
            tmem.relinquish_alloc_permit()
            tmem.free(acc_tmem_ptr)
