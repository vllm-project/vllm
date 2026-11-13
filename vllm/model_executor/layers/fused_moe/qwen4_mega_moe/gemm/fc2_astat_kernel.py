# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

# Derived from fc2_kernel.py (vendored from FlashInfer 0.7.2.post1,
# blockscaled_contiguous_grouped_gemm_finalize_fusion.py).

"""FC2 with A-stationary tiles for qwen4_mega_moe.

Same contract as ``fc2_kernel`` with fused finalize: grouped NVFP4 GEMM, then
``bf16(alpha[e] * router_scale * acc)`` of every valid permuted row is
bulk-reduced into its token row of ``out`` (or bulk-copied to the home rank's
combine slot with ``direct_write_home_rank``).

Difference: a cluster takes whole M tiles and walks all N tiles of each (its
CTAs split the N tiles), so the A rows and block scales of the M tile are
loaded once into a K-tile ring and stay there while only B streams. A and B
have separate pipelines. On large batches FC2's per-SM load traffic and its
scatter-reduce share one path to memory, so fewer A bytes per output tile also
shorten the reduce-bound epilogue.

Schedule: M tiles are handed out in rounds of one per cluster (concurrent
clusters work on neighbouring M tiles, i.e. mostly the same expert, and share
its weights in L2). Odd rounds reverse the cluster order: with an even cluster
count a fixed order would give every cluster the same position within its
experts' tiles (e.g. only full or only nearly empty last tiles). The M tiles
of the last, partial round are split into single cluster tiles so every
cluster ends with the same tile count +- 1.

With ``red_warps`` the bulk reduces leave the epilogue warps: these fill the
two column halves of the output tile in smem one after the other and dedicated
warps reduce each half while the next one is converted. The reduce is bound by
the SMs' outbound bandwidth, so the epilogue warps no longer stall on it.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu import cpasync, tcgen05

from .. import ptx
from .utils import (
    L2_EVICT_FIRST,
    blk_reduce_bf16,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
    is_power_of_2,
)

_INFO = 6
# Tile flags: load / wait for the A ring at this tile, release it after.
_A_NEW = 1
_A_LAST = 2


def _producer_state(stages: int, cnt):
    return pipeline.PipelineState(stages, cnt, cnt % stages, ((cnt // stages) & 1) ^ 1)


def _consumer_state(stages: int, cnt):
    return pipeline.PipelineState(stages, cnt, cnt % stages, (cnt // stages) & 1)


class Fc2AStationaryKernel:
    """A-stationary FC2 (NVFP4 A/B, E4M3 block scales, bf16 out).

    Args:
        sf_vec_size: Block-scale vector size (16).
        mma_tiler_mn: MMA tile (128 or 256 (2-CTA), 128 or 256).
        cluster_shape_mn: Cluster shape; A is multicast along N.
        n: Problem N (output columns), a multiple of the cluster N extent.
        k: Problem K, a multiple of the K-tile.
        enable_pdl: Programmatic dependent launch.
        direct_write_home_rank: See ``fc2_kernel``.
        k_blocks: MMA instructions per K-tile.
        a_stages: K-tile slots of the A ring (>= K-tiles per M tile).
        b_stages: B pipeline stages (default: what fits).
        evict_first: L2 evict-first loads: bit 0 B and its scales, bit 1 A
            and its scales.

    """

    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: tuple[int, int],
        cluster_shape_mn: tuple[int, int],
        n: int,
        k: int,
        enable_pdl: bool = True,
        direct_write_home_rank: bool = False,
        k_blocks: int = 2,
        a_stages: int = 0,
        b_stages: int = 0,
        evict_first: int = 0,
        red_warps: int = 0,
        red_groups: int = 1,
    ):
        self.sf_vec_size = sf_vec_size
        self.evict_first = evict_first
        self.red_warps = red_warps
        self.red_warp = red_warps > 0
        # 2: the first half of the reduce warps takes column half 0 of every
        # tile, the second half column half 1, so both halves reduce at once.
        self.red_groups = red_groups
        assert red_groups in (1, 2) and red_warps % red_groups == 0
        self.enable_pdl = enable_pdl
        self.direct_write_home_rank = direct_write_home_rank
        self.k_blocks = k_blocks
        self.req_a_stages = a_stages
        self.req_b_stages = b_stages
        self.n_dim = n
        self.k_dim = k
        self.acc_dtype = cutlass.Float32
        self.use_2cta_instrs = mma_tiler_mn[0] == 256
        self.cluster_shape_mn = cluster_shape_mn
        self.mma_tiler = (*mma_tiler_mn, 1)
        self.cta_group = (
            tcgen05.CtaGroup.TWO if self.use_2cta_instrs else tcgen05.CtaGroup.ONE
        )
        self.occupancy = 1
        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.sched_warp_id = 6
        self.meta_load_warp_id = 7
        self.red_warp_id = 8
        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * (8 + red_warps)
        self.threads_wo_sched = self.threads_per_warp * 7
        self.cta_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1, num_threads=self.threads_per_cta
        )
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=2, num_threads=32 * len(self.epilog_warp_id)
        )
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=3,
            num_threads=32 * len((self.mma_warp_id, *self.epilog_warp_id)),
        )
        self.sched_sync_barrier = pipeline.NamedBarrier(
            barrier_id=4, num_threads=self.threads_per_warp
        )
        self.num_smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")

    def _setup_attributes(self):
        self.mma_inst_shape_mn = (self.mma_tiler[0], self.mma_tiler[1])
        self.mma_inst_shape_mn_sfb = (
            self.mma_inst_shape_mn[0] // (2 if self.use_2cta_instrs else 1),
            cute.round_up(self.mma_inst_shape_mn[1], 128),
        )
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mn,
        )
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        self.mma_tiler = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            mma_inst_shape_k * self.k_blocks,
        )
        self.mma_tiler_sfb = (
            self.mma_inst_shape_mn_sfb[0],
            self.mma_inst_shape_mn_sfb[1],
            mma_inst_shape_k * self.k_blocks,
        )
        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            cute.nvgpu.tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_mn_sfb,
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma_sfb.thr_id.shape,),
        )
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        assert not self.is_b_mcast

        assert self.k_dim % self.mma_tiler[2] == 0
        self.k_tiles = self.k_dim // self.mma_tiler[2]
        assert self.n_dim % (self.mma_tiler[1] * self.cluster_shape_mn[1]) == 0
        # Cluster tiles per M tile; CTA r of the cluster takes N tile
        # np * cluster_n + r.
        self.n_pairs = self.n_dim // (self.mma_tiler[1] * self.cluster_shape_mn[1])

        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk,
            self.use_2cta_instrs,
            self.gemm_output_layout,
            self.out_dtype,
        )
        self.epi_tile_n = cute.size(self.epi_tile[1])

        self.num_acc_stage = 1 if self.mma_tiler[1] == 256 else 2
        self.num_tile_stage = 2
        self.num_meta_stage = 2
        a1 = sm100_utils.make_smem_layout_a(tiled_mma, self.mma_tiler, self.a_dtype, 1)
        b1 = sm100_utils.make_smem_layout_b(tiled_mma, self.mma_tiler, self.b_dtype, 1)
        sfa1 = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        sfb1 = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, 1
        )
        a_bytes = cute.size_in_bytes(self.a_dtype, a1) + cute.size_in_bytes(
            self.sf_dtype, sfa1
        )
        b_bytes = cute.size_in_bytes(self.b_dtype, b1) + cute.size_in_bytes(
            self.sf_dtype, sfb1
        )
        c_pad = 16 // (self.out_dtype.width // 8)
        c_bytes = (
            self.cta_tile_shape_mnk[0]
            * (self.cta_tile_shape_mnk[1] + c_pad)
            * (self.out_dtype.width // 8)
        )
        meta_bytes = self.cta_tile_shape_mnk[0] * 8 * self.num_meta_stage
        avail = self.num_smem_capacity - 1024 - c_bytes - meta_bytes
        self.num_a_stage = self.req_a_stages or self.k_tiles + 1
        assert self.num_a_stage >= self.k_tiles
        self.num_b_stage = self.req_b_stages or (
            (avail - self.num_a_stage * a_bytes) // b_bytes
        )
        assert self.num_a_stage * a_bytes + self.num_b_stage * b_bytes <= avail, (
            self.num_a_stage,
            self.num_b_stage,
        )
        assert self.num_b_stage >= 2

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, self.mma_tiler, self.a_dtype, self.num_a_stage
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, self.mma_tiler, self.b_dtype, self.num_b_stage
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_a_stage
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma, self.mma_tiler, self.sf_vec_size, self.num_b_stage
        )
        self.c_smem_layout_staged = cute.make_layout(
            (self.cta_tile_shape_mnk[0], self.cta_tile_shape_mnk[1], 1),
            stride=(
                self.cta_tile_shape_mnk[1] + c_pad,
                1,
                self.cta_tile_shape_mnk[0] * (self.cta_tile_shape_mnk[1] + 8),
            ),
        )
        self.overlapping_accum = self.num_acc_stage == 1
        sf_atom_mn = 32
        self.num_sfa_tmem_cols = (
            self.cta_tile_shape_mnk[0] // sf_atom_mn
        ) * self.k_blocks
        self.num_sfb_tmem_cols = (self.mma_tiler_sfb[1] // sf_atom_mn) * self.k_blocks
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = (
            self.cta_tile_shape_mnk[1] * self.num_acc_stage
            if not self.overlapping_accum
            else self.cta_tile_shape_mnk[1] * 2 - self.num_sf_tmem_cols
        )
        self.iter_acc_early_release_in_epilogue = (
            self.num_sf_tmem_cols // self.epi_tile_n
        )
        self.num_tmem_alloc_cols = 512

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        out: cute.Tensor,
        sfa: cute.Tensor,
        sfb: cute.Tensor,
        tile_idx_to_expert_idx: cute.Tensor,
        num_non_exiting_tiles: cute.Tensor,
        tile_idx_to_mn_limit: cute.Tensor,
        alpha: cute.Tensor,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        permuted_idx_to_expanded_idx: cute.Tensor,
        token_final_scales: cute.Tensor,
        direct_args: tuple,
    ):
        self.a_dtype: type[cutlass.Numeric] = a.element_type
        self.b_dtype: type[cutlass.Numeric] = b.element_type
        self.out_dtype: type[cutlass.Numeric] = out.element_type
        self.sf_dtype: type[cutlass.Numeric] = sfa.element_type
        self.final_scale_dtype: type[cutlass.Numeric] = token_final_scales.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b).mma_major_mode()
        self.gemm_output_layout = utils.LayoutEnum.ROW_MAJOR
        self.topK = token_final_scales.shape[1]
        self._setup_attributes()

        sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(a.shape, self.sf_vec_size)
        sfa = cute.make_tensor(sfa.iterator, sfa_layout)
        sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(b.shape, self.sf_vec_size)
        sfb = cute.make_tensor(sfb.iterator, sfb_layout)

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mn,
        )
        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            cute.nvgpu.tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_mn_sfb,
        )
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        a_op = sm100_utils.cluster_shape_to_tma_atom_A(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            a,
            a_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        b_op = sm100_utils.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b,
            b_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        sfa_op = sm100_utils.cluster_shape_to_tma_atom_A(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        sfa_smem_layout = cute.slice_(
            self.sfa_smem_layout_staged, (None, None, None, 0)
        )
        tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
            sfa_op,
            sfa,
            sfa_smem_layout,
            self.mma_tiler,
            tiled_mma,
            self.cluster_layout_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        sfb_smem_layout = cute.slice_(
            self.sfb_smem_layout_staged, (None, None, None, 0)
        )
        tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sfb_op,
            sfb,
            sfb_smem_layout,
            self.mma_tiler_sfb,
            tiled_mma_sfb,
            self.cluster_layout_sfb_vmnk.shape,
            internal_type=cutlass.Int16,
        )
        self.num_a_load_bytes = (
            cute.size_in_bytes(self.a_dtype, a_smem_layout)
            + cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        ) * atom_thr_size
        self.num_b_load_bytes = (
            cute.size_in_bytes(self.b_dtype, b_smem_layout)
            + cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        ) * atom_thr_size

        grid = (*self.cluster_shape_mn, max_active_clusters)
        self.buffer_align_bytes = 1024

        @cute.struct
        class SharedStorage:
            # (m tile, n tile, expert, valid, mn_limit, flags)
            sInfo: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, _INFO * self.num_tile_stage],
                1,
            ]
            a_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_a_stage * 2]
            b_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_b_stage * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tile_info_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.num_tile_stage * 2
            ]
            meta_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_meta_stage * 2]
            # red_warps: (full, empty) barriers of the two halves of sC, in
            # fill order, and their (m start, n start, mn_limit, meta stage).
            red_mbar_ptr: cute.struct.MemRange[cutlass.Int64, 4]
            red_info: cute.struct.MemRange[cutlass.Int32, 8]
            tmem_dealloc_mbar_ptr: cutlass.Int64
            tmem_holding_buf: cutlass.Int32
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sSFB: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.out_dtype, cute.cosize(self.c_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            meta_token_idx: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Int32, self.cta_tile_shape_mnk[0] * self.num_meta_stage
                ],
                1,
            ]
            meta_scale: cute.struct.Align[
                cute.struct.MemRange[
                    self.final_scale_dtype,
                    self.cta_tile_shape_mnk[0] * self.num_meta_stage,
                ],
                1,
            ]

        self.shared_storage = SharedStorage

        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_sfa,
            tma_tensor_sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            out,
            tile_idx_to_expert_idx,
            num_non_exiting_tiles,
            tile_idx_to_mn_limit,
            alpha,
            permuted_idx_to_expanded_idx,
            token_final_scales,
            *direct_args,
            self.cluster_layout_vmnk,
            self.cluster_layout_sfb_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            self.topK,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.enable_pdl,
        )

    def mainloop_s2t_copy_and_partition(self, sSF: cute.Tensor, tSF: cute.Tensor):
        tCsSF_compact = cute.filter_zeros(sSF)
        tCtSF_compact = cute.filter_zeros(tSF)
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype
        )
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(
            tiled_copy_s2t, tCsSF_compact_s2t_
        )
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)
        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    @cute.jit
    def _home_base(self, src_rank, b0, b1, b2, b3, b4, b5, b6, b7):
        base = b0
        if src_rank == 1:
            base = b1
        if src_rank == 2:
            base = b2
        if src_rank == 3:
            base = b3
        if src_rank == 4:
            base = b4
        if src_rank == 5:
            base = b5
        if src_rank == 6:
            base = b6
        if src_rank == 7:
            base = b7
        return base

    @cute.jit
    def _unit_tile(self, i, cluster_id, nclusters, rounds):
        """(M tile, cluster N index) of this cluster's i-th work item."""
        m = cutlass.Int32(0)
        np_ = cutlass.Int32(0)
        full = rounds * self.n_pairs
        if i < full:
            r = i // self.n_pairs
            c = cluster_id
            if r % 2 == 1:
                c = nclusters - 1 - cluster_id
            m = r * nclusters + c
            np_ = i - r * self.n_pairs
        else:
            t = (i - full) * nclusters + cluster_id
            m = rounds * nclusters + t // self.n_pairs
            np_ = t % self.n_pairs
        return m, np_

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_atom_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        out: cute.Tensor,
        tile_idx_to_expert_idx: cute.Tensor,
        num_non_exiting_tiles: cute.Tensor,
        tile_idx_to_mn_limit: cute.Tensor,
        alpha: cute.Tensor,
        permuted_idx_to_expanded_idx: cute.Tensor,
        token_final_scales: cute.Tensor,
        rlocal_addr: cutlass.Int64,
        dst_base0: cutlass.Int64,
        dst_base1: cutlass.Int64,
        dst_base2: cutlass.Int64,
        dst_base3: cutlass.Int64,
        dst_base4: cutlass.Int64,
        dst_base5: cutlass.Int64,
        dst_base6: cutlass.Int64,
        dst_base7: cutlass.Int64,
        rows_per_src: cutlass.Int32,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: cute.Layout,
        epi_tile: cute.Tile,
        topK: cutlass.Int32,
    ):
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)

        use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader_cta = mma_tile_coord_v == 0
        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )
        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )
        tidx, _, _ = cute.arch.thread_idx()

        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        a_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.a_mbar_ptr.data_ptr(),
            num_stages=self.num_a_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.num_mcast_ctas_a
            ),
            tx_count=self.num_a_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            mcast_mode_mn=(1, 0),
        )
        b_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.b_mbar_ptr.data_ptr(),
            num_stages=self.num_b_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
            tx_count=self.num_b_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            mcast_mode_mn=(0, 1),
        )
        num_acc_consumer_threads = (
            len(self.epilog_warp_id)
            * self.threads_per_warp
            * (2 if use_2cta_instrs else 1)
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, num_acc_consumer_threads
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        tile_info_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.tile_info_mbar_ptr.data_ptr(),
            num_stages=self.num_tile_stage,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.threads_per_warp
            ),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.threads_wo_sched
            ),
        )
        meta_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.meta_mbar_ptr.data_ptr(),
            num_stages=self.num_meta_stage,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, self.threads_per_warp
            ),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                self.threads_per_warp
                * (self.red_warps if self.red_warp else len(self.epilog_warp_id)),
            ),
        )
        red_mbar = storage.red_mbar_ptr.data_ptr().toint()
        sRedInfo = storage.red_info.get_tensor(cute.make_layout((4, 2)))
        if cutlass.const_expr(self.red_warp):
            if warp_idx == self.red_warp_id:
                with cute.arch.elect_one():
                    for h in cutlass.range_constexpr(2):
                        ptx.mbar_init(
                            red_mbar + h * 8,
                            self.threads_per_warp * len(self.epilog_warp_id),
                        )
                        ptx.mbar_init(
                            red_mbar + 16 + h * 8, self.red_warps // self.red_groups
                        )
                    ptx.mbar_fence_init()
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=use_2cta_instrs,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar_ptr.ptr,
        )
        tmem.allocate(self.num_tmem_alloc_cols)

        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_arrive_relaxed()

        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)
        sC = storage.sC.get_tensor(c_smem_layout_staged)
        sInfo = storage.sInfo.get_tensor(
            cute.make_layout((_INFO, self.num_tile_stage), stride=(1, _INFO))
        )
        meta_layout = cute.make_layout(
            (self.cta_tile_shape_mnk[0], self.num_meta_stage),
            stride=(1, self.cta_tile_shape_mnk[0]),
        )
        sMetaTokenIdx = storage.meta_token_idx.get_tensor(meta_layout)
        sMetaScale = storage.meta_scale.get_tensor(meta_layout)

        a_full_mcast_mask = None
        b_full_mcast_mask = None
        sfa_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or use_2cta_instrs):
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

        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        gSFB_nkl = cute.local_tile(
            mSFB_nkl,
            cute.slice_(self.mma_tiler_sfb, (0, None, None)),
            (None, None, None),
        )
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
        tCgA = thr_mma.partition_A(gA_mkl)
        tCgB = thr_mma.partition_B(gB_nkl)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)

        a_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tAsSFA, tAgSFA = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfa,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )
        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)
        sfb_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
        )
        tBsSFB, tBgSFB = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfb,
            block_in_cluster_coord_sfb_vmnk[1],
            sfb_cta_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        if cutlass.const_expr(self.overlapping_accum):
            tCtAcc_fake = tiled_mma.make_fragment_C(cute.append(acc_shape, 2))
            tCtAcc_fake = cute.make_tensor(
                tCtAcc_fake.iterator,
                cute.make_layout(
                    tCtAcc_fake.shape,
                    stride=(
                        tCtAcc_fake.stride[0],
                        tCtAcc_fake.stride[1],
                        tCtAcc_fake.stride[2],
                        (256 - self.num_sf_tmem_cols) * tCtAcc_fake.stride[0][1],
                    ),
                ),
            )
        else:
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, self.num_acc_stage)
            )
        gC_mnl = cute.local_tile(
            out, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        tCgC = thr_mma.partition_C(gC_mnl)

        griddepcontrol_wait()

        # Work items of this cluster: rounds of one M tile per cluster, then
        # the last partial round split into single cluster tiles.
        nclusters = cute.arch.grid_dim()[2]
        cluster_id = bidz
        cta_n = block_in_cluster_coord_vmnk[2]
        num_valid_tiles = num_non_exiting_tiles[0]
        rounds = num_valid_tiles // nclusters
        tail_items = (
            (num_valid_tiles - rounds * nclusters) * self.n_pairs
            - cluster_id
            + nclusters
            - 1
        ) // nclusters
        n_items = rounds * self.n_pairs + tail_items

        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_wait()
        else:
            self.cta_sync_barrier.arrive_and_wait()

        #
        # Scheduler warp
        #
        if warp_idx == self.sched_warp_id:
            tile_info_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_tile_stage
            )
            prev_m = cutlass.Int32(-1)
            cur_m, cur_np = self._unit_tile(
                cutlass.Int32(0), cluster_id, nclusters, rounds
            )
            i = cutlass.Int32(0)
            while i < n_items:
                nxt_m, nxt_np = self._unit_tile(i + 1, cluster_id, nclusters, rounds)
                flags = cutlass.Int32(0)
                if cur_m != prev_m:
                    flags = flags | _A_NEW
                if nxt_m != cur_m:
                    flags = flags | _A_LAST
                if i + 1 == n_items:
                    flags = flags | _A_LAST
                tile_info_pipeline.producer_acquire(tile_info_producer_state)
                expert_idx = tile_idx_to_expert_idx[cur_m]
                mn_limit = tile_idx_to_mn_limit[cur_m]
                with cute.arch.elect_one():
                    st = tile_info_producer_state.index
                    sInfo[(0, st)] = cur_m * cute.size(tiled_mma.thr_id.shape) + (
                        mma_tile_coord_v
                    )
                    sInfo[(1, st)] = cur_np * self.cluster_shape_mn[1] + cta_n
                    sInfo[(2, st)] = expert_idx
                    sInfo[(3, st)] = cutlass.Int32(1)
                    sInfo[(4, st)] = mn_limit
                    sInfo[(5, st)] = flags
                cute.arch.fence_proxy("async.shared", space="cta")
                self.sched_sync_barrier.arrive_and_wait()
                tile_info_pipeline.producer_commit(tile_info_producer_state)
                tile_info_producer_state.advance()
                prev_m = cur_m
                cur_m = nxt_m
                cur_np = nxt_np
                i += 1
            tile_info_pipeline.producer_acquire(tile_info_producer_state)
            with cute.arch.elect_one():
                st = tile_info_producer_state.index
                sInfo[(0, st)] = cutlass.Int32(0)
                sInfo[(1, st)] = cutlass.Int32(0)
                sInfo[(2, st)] = cutlass.Int32(-1)
                sInfo[(3, st)] = cutlass.Int32(0)
                sInfo[(4, st)] = cutlass.Int32(0)
                sInfo[(5, st)] = cutlass.Int32(0)
            cute.arch.fence_proxy("async.shared", space="cta")
            self.sched_sync_barrier.arrive_and_wait()
            tile_info_pipeline.producer_commit(tile_info_producer_state)
            tile_info_producer_state.advance()
            tile_info_pipeline.producer_tail(tile_info_producer_state)

        #
        # TMA load warp
        #
        if warp_idx == self.tma_warp_id:
            b_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_b_stage
            )
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            a_cnt = cutlass.Int32(0)
            tile_info = cute.make_rmem_tensor((_INFO,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for f in cutlass.range_constexpr(_INFO):
                tile_info[f] = sInfo[(f, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            b_policy = (
                cutlass.Int64(L2_EVICT_FIRST)
                if cutlass.const_expr(self.evict_first & 1)
                else None
            )
            a_policy = (
                cutlass.Int64(L2_EVICT_FIRST)
                if cutlass.const_expr(self.evict_first & 2)
                else None
            )
            while is_valid_tile:
                m_coord = tile_info[0] // cute.size(tiled_mma.thr_id.shape)
                tAgA_slice = tAgA[(None, m_coord, None, 0)]
                tAgSFA_slice = tAgSFA[(None, m_coord, None, 0)]
                tBgB_slice = tBgB[(None, tile_info[1], None, tile_info[2])]
                tBgSFB_slice = tBgSFB[(None, tile_info[1], None, tile_info[2])]
                a_new = (tile_info[5] & _A_NEW) != 0
                for k_tile in cutlass.range_constexpr(self.k_tiles):
                    if a_new:
                        a_state = _producer_state(self.num_a_stage, a_cnt + k_tile)
                        a_pipeline.producer_acquire(a_state)
                        a_bar = a_pipeline.producer_get_barrier(a_state)
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, k_tile)],
                            tAsA[(None, a_state.index)],
                            tma_bar_ptr=a_bar,
                            mcast_mask=a_full_mcast_mask,
                            cache_policy=a_policy,
                        )
                        cute.copy(
                            tma_atom_sfa,
                            tAgSFA_slice[(None, k_tile)],
                            tAsSFA[(None, a_state.index)],
                            tma_bar_ptr=a_bar,
                            mcast_mask=sfa_full_mcast_mask,
                            cache_policy=a_policy,
                        )
                    b_pipeline.producer_acquire(b_producer_state)
                    b_bar = b_pipeline.producer_get_barrier(b_producer_state)
                    cute.copy(
                        tma_atom_b,
                        tBgB_slice[(None, k_tile)],
                        tBsB[(None, b_producer_state.index)],
                        tma_bar_ptr=b_bar,
                        mcast_mask=b_full_mcast_mask,
                        cache_policy=b_policy,
                    )
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB_slice[(None, k_tile)],
                        tBsSFB[(None, b_producer_state.index)],
                        tma_bar_ptr=b_bar,
                        mcast_mask=sfb_full_mcast_mask,
                        cache_policy=b_policy,
                    )
                    b_producer_state.advance()
                if a_new:
                    a_cnt = a_cnt + self.k_tiles

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for f in cutlass.range_constexpr(_INFO):
                    tile_info[f] = sInfo[(f, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            a_pipeline.producer_tail(_producer_state(self.num_a_stage, a_cnt))
            b_pipeline.producer_tail(b_producer_state)

        #
        # MMA warp
        #
        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols, dtype=self.sf_dtype
            )
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)
            (
                tiled_copy_s2t_sfa,
                tCsSFA_compact_s2t,
                tCtSFA_compact_s2t,
            ) = self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            (
                tiled_copy_s2t_sfb,
                tCsSFB_compact_s2t,
                tCtSFB_compact_s2t,
            ) = self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)

            b_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_b_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            a_base = cutlass.Int32(0)
            a_next = cutlass.Int32(0)
            tile_info = cute.make_rmem_tensor((_INFO,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for f in cutlass.range_constexpr(_INFO):
                tile_info[f] = sInfo[(f, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                a_new = (tile_info[5] & _A_NEW) != 0
                a_last = (tile_info[5] & _A_LAST) != 0
                if a_new:
                    a_base = a_next
                    a_next = a_next + self.k_tiles
                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_producer_state.phase ^ 1
                else:
                    acc_stage_index = acc_producer_state.index
                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for k_tile in cutlass.range_constexpr(self.k_tiles):
                    a_state = _consumer_state(self.num_a_stage, a_base + k_tile)
                    if is_leader_cta:
                        if a_new:
                            a_pipeline.consumer_wait(a_state)
                        b_pipeline.consumer_wait(b_consumer_state)
                        cute.copy(
                            tiled_copy_s2t_sfa,
                            tCsSFA_compact_s2t[(None, None, None, None, a_state.index)],
                            tCtSFA_compact_s2t,
                        )
                        cute.copy(
                            tiled_copy_s2t_sfb,
                            tCsSFB_compact_s2t[
                                (None, None, None, None, b_consumer_state.index)
                            ],
                            tCtSFB_compact_s2t,
                        )
                        num_kblocks = cute.size(tCrA, mode=[2])
                        for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                            sf_kblock_coord = (None, None, kblock_idx)
                            tiled_mma.set(
                                tcgen05.Field.SFA,
                                tCtSFA[sf_kblock_coord].iterator,
                            )
                            tiled_mma.set(
                                tcgen05.Field.SFB,
                                tCtSFB[sf_kblock_coord].iterator,
                            )
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[(None, None, kblock_idx, a_state.index)],
                                tCrB[(None, None, kblock_idx, b_consumer_state.index)],
                                tCtAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        b_pipeline.consumer_release(b_consumer_state)
                        if a_last:
                            a_pipeline.consumer_release(a_state)
                    b_consumer_state.advance()
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for f in cutlass.range_constexpr(_INFO):
                    tile_info[f] = sInfo[(f, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            acc_pipeline.producer_tail(acc_producer_state)

        #
        # Metadata loader warp
        #
        if warp_idx == self.meta_load_warp_id:
            meta_lane = tidx % self.threads_per_warp
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            meta_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_meta_stage
            )
            tile_info = cute.make_rmem_tensor((_INFO,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for f in cutlass.range_constexpr(_INFO):
                tile_info[f] = sInfo[(f, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                tile_m_start = tile_info[0] * self.cta_tile_shape_mnk[0]
                alpha_val = alpha[tile_info[2]]
                meta_pipeline.producer_acquire(meta_producer_state)
                meta_stage = meta_producer_state.index
                # Padding rows (beyond mn_limit) may hold out-of-range indices:
                # gather their scale from token 0; the epilogue skips them.
                for j in cutlass.range(
                    self.cta_tile_shape_mnk[0] // self.threads_per_warp,
                    unroll_full=True,
                ):
                    r = meta_lane + j * self.threads_per_warp
                    permuted_row = tile_m_start + r
                    expanded_idx = permuted_idx_to_expanded_idx[permuted_row]
                    safe_idx = cutlass.max(expanded_idx, cutlass.Int32(0))
                    token_idx = safe_idx // topK
                    topk_idx = safe_idx % topK
                    is_valid_row = cutlass.Int32(permuted_row < tile_info[4])
                    gather_tok = token_idx * is_valid_row
                    token_scale = token_final_scales[(gather_tok, topk_idx)]
                    output_idx = token_idx
                    if cutlass.const_expr(self.direct_write_home_rank):
                        if is_valid_row != 0:
                            rl = ptx.ld_b32(rlocal_addr + cutlass.Int64(token_idx) * 4)
                            if rl == 1:
                                output_idx = token_idx | (1 << 30)
                    sMetaTokenIdx[(r, meta_stage)] = output_idx
                    sMetaScale[(r, meta_stage)] = alpha_val * token_scale
                cute.arch.fence_proxy("async.shared", space="cta")
                meta_pipeline.producer_commit(meta_producer_state)
                meta_producer_state.advance()

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for f in cutlass.range_constexpr(_INFO):
                    tile_info[f] = sInfo[(f, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            meta_pipeline.producer_tail(meta_producer_state)

        #
        # Epilogue warps
        #
        if warp_idx < self.mma_warp_id:
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
            epi_tidx = tidx % 128
            (
                tiled_copy_t2r,
                tTR_tAcc_base,
                tTR_rAcc,
            ) = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_base, tCgC, epi_tile, use_2cta_instrs
            )
            tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.out_dtype)
            tiled_copy_r2s, tRS_rC, tRS_sC = self.epilog_smem_copy_and_partition(
                epi_tidx, tTR_rC, sC, tiled_copy_t2r
            )
            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )
            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            meta_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_meta_stage
            )
            tile_info = cute.make_rmem_tensor((_INFO,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            for f in cutlass.range_constexpr(_INFO):
                tile_info[f] = sInfo[(f, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()
            epi_cnt = cutlass.Int32(0)

            while is_valid_tile:
                tile_m_start = tile_info[0] * self.cta_tile_shape_mnk[0]
                permuted_row = tile_m_start + epi_tidx
                is_valid_row = permuted_row < tile_info[4]
                meta_pipeline.consumer_wait(meta_consumer_state)
                meta_scale = sMetaScale[(epi_tidx, meta_consumer_state.index)]

                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_consumer_state.phase
                    reverse_subtile = (
                        cutlass.Boolean(True)
                        if acc_stage_index == 0
                        else cutlass.Boolean(False)
                    )
                else:
                    acc_stage_index = acc_consumer_state.index
                tTR_tAcc = tTR_tAcc_base[
                    (None, None, None, None, None, acc_stage_index)
                ]
                acc_pipeline.consumer_wait(acc_consumer_state)
                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])
                half_cnt = subtile_cnt // 2
                for subtile_idx in cutlass.range(subtile_cnt):
                    real_subtile_idx = subtile_idx
                    if cutlass.const_expr(self.overlapping_accum):
                        if reverse_subtile:
                            real_subtile_idx = subtile_cnt - 1 - subtile_idx
                    tTR_tAcc_mn = tTR_tAcc[(None, None, None, real_subtile_idx)]
                    cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
                    if cutlass.const_expr(self.overlapping_accum):
                        if subtile_idx == self.iter_acc_early_release_in_epilogue:
                            cute.arch.fence_view_async_tmem_load()
                            acc_pipeline.consumer_release(acc_consumer_state)
                            acc_consumer_state.advance()
                    acc_vec = tTR_rAcc.load()
                    tRS_rC.store((meta_scale * acc_vec).to(self.out_dtype))
                    # red_warps: the halves fill the two column halves of sC in
                    # processing order (slot), whatever columns they hold.
                    c_subtile = real_subtile_idx
                    if cutlass.const_expr(self.red_warp):
                        slot = subtile_idx // half_cnt
                        c_subtile = slot * half_cnt + real_subtile_idx % half_cnt
                        if subtile_idx % half_cnt == 0:
                            while (
                                ptx.mbar_try_wait(
                                    red_mbar + 16 + slot * 8, (epi_cnt & 1) ^ 1
                                )
                                == 0
                            ):
                                pass
                    if is_valid_row:
                        cute.copy(
                            tiled_copy_r2s,
                            tRS_rC,
                            tRS_sC[(None, None, c_subtile, None)],
                        )
                    if cutlass.const_expr(self.red_warp):
                        if subtile_idx % half_cnt == half_cnt - 1:
                            cute.arch.fence_proxy("async.shared", space="cta")
                            if epi_tidx == 0:
                                sRedInfo[(0, slot)] = tile_m_start
                                sRedInfo[(1, slot)] = tile_info[
                                    1
                                ] * self.cta_tile_shape_mnk[1] + (
                                    real_subtile_idx // half_cnt
                                ) * (self.cta_tile_shape_mnk[1] // 2)
                                sRedInfo[(2, slot)] = tile_info[4]
                                sRedInfo[(3, slot)] = meta_consumer_state.index
                            ptx.mbar_expect_tx(red_mbar + slot * 8, 0)
                if cutlass.const_expr(self.red_warp):
                    if cutlass.const_expr(not self.overlapping_accum):
                        cute.arch.fence_view_async_tmem_load()
                        acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()
                    meta_consumer_state.advance()
                    epi_cnt += 1
                else:
                    cute.arch.fence_proxy("async.shared", space="cta")
                    is_partial_tile = (
                        tile_info[4] < tile_m_start + self.cta_tile_shape_mnk[0]
                    )
                    if cutlass.const_expr(not self.overlapping_accum):
                        cute.arch.fence_view_async_tmem_load()
                        acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()
                    if is_partial_tile:
                        self.epilog_sync_barrier.arrive_and_wait()

                    # In a partial tile spread the valid rows over all warps.
                    reduce_row = epi_tidx
                    if is_partial_tile:
                        reduce_row = (epi_tidx % self.threads_per_warp) * len(
                            self.epilog_warp_id
                        ) + (epi_tidx // self.threads_per_warp)
                    if tile_m_start + reduce_row < tile_info[4]:
                        coord_n = tile_info[1] * self.cta_tile_shape_mnk[1]
                        row_bytes_tile = cutlass.Int32(
                            self.cta_tile_shape_mnk[1] * (self.out_dtype.width // 8)
                        )
                        reduce_token_idx = sMetaTokenIdx[
                            (reduce_row, meta_consumer_state.index)
                        ]
                        direct = cutlass.Int32(0)
                        if cutlass.const_expr(self.direct_write_home_rank):
                            direct = (reduce_token_idx >> 30) & 1
                            reduce_token_idx = reduce_token_idx & ((1 << 30) - 1)
                        if direct != 0:
                            src_rank = reduce_token_idx // rows_per_src
                            t_in_src = reduce_token_idx - src_rank * rows_per_src
                            base = dst_base0
                            if src_rank == 1:
                                base = dst_base1
                            if src_rank == 2:
                                base = dst_base2
                            if src_rank == 3:
                                base = dst_base3
                            if src_rank == 4:
                                base = dst_base4
                            if src_rank == 5:
                                base = dst_base5
                            if src_rank == 6:
                                base = dst_base6
                            if src_rank == 7:
                                base = dst_base7
                            ptx.bulk_s2g(
                                base
                                + cutlass.Int64(t_in_src) * (self.n_dim * 2)
                                + cutlass.Int64(coord_n) * 2,
                                sC[reduce_row, None, 0].iterator.toint(),
                                row_bytes_tile,
                            )
                        else:
                            blk_reduce_bf16(
                                cute.domain_offset((reduce_token_idx, coord_n, 0), out),
                                sC[reduce_row, None, 0],
                                row_bytes_tile,
                            )
                    cute.arch.cp_async_bulk_commit_group()
                    cute.arch.cp_async_bulk_wait_group(0, read=True)
                    self.epilog_sync_barrier.arrive_and_wait()
                    meta_pipeline.consumer_release(meta_consumer_state)
                    meta_consumer_state.advance()

                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                for f in cutlass.range_constexpr(_INFO):
                    tile_info[f] = sInfo[(f, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            if cutlass.const_expr(self.red_warp):
                # Stop marker for the reduce warps.
                for h in cutlass.range_constexpr(self.red_groups):
                    while (
                        ptx.mbar_try_wait(red_mbar + 16 + h * 8, (epi_cnt & 1) ^ 1)
                        == 0
                    ):
                        pass
                    if epi_tidx == 0:
                        sRedInfo[(3, h)] = cutlass.Int32(-1)
                    ptx.mbar_expect_tx(red_mbar + h * 8, 0)
            tmem.relinquish_alloc_permit()
            self.epilog_sync_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)

        #
        # Reduce warps: bulk-reduce each column half of sC once the epilogue
        # warps filled it, then hand the half back.
        #
        if cutlass.const_expr(self.red_warp):
            if warp_idx >= self.red_warp_id:
                lane = tidx - self.red_warp_id * self.threads_per_warp
                group_warps = self.red_warps // self.red_groups
                # this group's first column half
                q0 = cutlass.Int32(0)
                if cutlass.const_expr(self.red_groups == 2):
                    q0 = lane // (self.threads_per_warp * group_warps)
                    lane = lane % (self.threads_per_warp * group_warps)
                meta_release_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_meta_stage
                )
                half_n = self.cta_tile_shape_mnk[1] // 2
                half_bytes = cutlass.Int32(half_n * (self.out_dtype.width // 8))
                red_cnt = cutlass.Int32(0)
                while ptx.mbar_try_wait(red_mbar + q0 * 8, 0) == 0:
                    pass
                meta_idx = sRedInfo[(3, q0)]
                while meta_idx >= 0:
                    for qi in cutlass.range_constexpr(3 - self.red_groups):
                        q = q0 + qi
                        if cutlass.const_expr(qi == 1):
                            while ptx.mbar_try_wait(red_mbar + 8, red_cnt & 1) == 0:
                                pass
                        m_start = sRedInfo[(0, q)]
                        n_start = sRedInfo[(1, q)]
                        nrows = cutlass.min(
                            sRedInfo[(2, q)] - m_start, self.cta_tile_shape_mnk[0]
                        )
                        r = lane
                        while r < nrows:
                            token = sMetaTokenIdx[(r, meta_idx)]
                            src = cute.domain_offset((r, q * half_n, 0), sC)
                            if cutlass.const_expr(self.direct_write_home_rank):
                                if (token >> 30) & 1 != 0:
                                    token = token & ((1 << 30) - 1)
                                    src_rank = token // rows_per_src
                                    ptx.bulk_s2g(
                                        self._home_base(
                                            src_rank,
                                            dst_base0,
                                            dst_base1,
                                            dst_base2,
                                            dst_base3,
                                            dst_base4,
                                            dst_base5,
                                            dst_base6,
                                            dst_base7,
                                        )
                                        + cutlass.Int64(token - src_rank * rows_per_src)
                                        * (self.n_dim * 2)
                                        + cutlass.Int64(n_start) * 2,
                                        src.iterator.toint(),
                                        half_bytes,
                                    )
                                else:
                                    blk_reduce_bf16(
                                        cute.domain_offset((token, n_start, 0), out),
                                        src,
                                        half_bytes,
                                    )
                            else:
                                blk_reduce_bf16(
                                    cute.domain_offset((token, n_start, 0), out),
                                    src,
                                    half_bytes,
                                )
                            r += self.threads_per_warp * group_warps
                        cute.arch.cp_async_bulk_commit_group()
                        cute.arch.cp_async_bulk_wait_group(0, read=True)
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            ptx.mbar_expect_tx(red_mbar + 16 + q * 8, 0)
                    meta_pipeline.consumer_release(meta_release_state)
                    meta_release_state.advance()
                    red_cnt += 1
                    while ptx.mbar_try_wait(red_mbar + q0 * 8, red_cnt & 1) == 0:
                        pass
                    meta_idx = sRedInfo[(3, q0)]

        griddepcontrol_launch_dependents()

    def epilog_tmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        tAcc: cute.Tensor,
        gC_mnl: cute.Tensor,
        epi_tile: cute.Tile,
        use_2cta_instrs,
    ):
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk,
            self.gemm_output_layout,
            self.out_dtype,
            self.acc_dtype,
            epi_tile,
            use_2cta_instrs,
        )
        tAcc_epi = cute.flat_divide(tAcc[((None, None), 0, 0, None)], epi_tile)
        tiled_copy_t2r = tcgen05.make_tmem_copy(
            copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
        )
        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)
        gC_mnl_epi = cute.flat_divide(
            gC_mnl[((None, None), 0, 0, None, None, None)], epi_tile
        )
        tTR_gC = thr_copy_t2r.partition_D(gC_mnl_epi)
        tTR_rAcc = cute.make_rmem_tensor(
            tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
        )
        return tiled_copy_t2r, tTR_tAcc, tTR_rAcc

    def epilog_smem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        tTR_rC: cute.Tensor,
        sC: cute.Tensor,
        tiled_copy_t2r: cute.TiledCopy,
    ):
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), self.out_dtype)
        tiled_copy_r2s = cute.make_tiled_copy_D(atom, tiled_copy_t2r)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sC = thr_copy_r2s.partition_D(sC)
        tRS_rC = tiled_copy_r2s.retile(tTR_rC)
        return tiled_copy_r2s, tRS_rC, tRS_sC

    @staticmethod
    def can_implement(
        mma_tiler_mn: tuple[int, int],
        cluster_shape_mn: tuple[int, int],
        n: int,
        k: int,
        k_blocks: int,
    ) -> bool:
        if mma_tiler_mn[0] not in (128, 256) or mma_tiler_mn[1] not in (128, 256):
            return False
        if mma_tiler_mn[0] // cluster_shape_mn[0] != 128:
            return False
        if not (
            is_power_of_2(cluster_shape_mn[0]) and is_power_of_2(cluster_shape_mn[1])
        ):
            return False
        if cluster_shape_mn[0] * cluster_shape_mn[1] > 4:
            return False
        if n % (mma_tiler_mn[1] * cluster_shape_mn[1]) or n % 128:
            return False
        return k % (64 * k_blocks) == 0

    @cute.jit
    def wrapper(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        tile_idx_to_group_idx_ptr: cute.Pointer,
        tile_idx_to_mn_limit_ptr: cute.Pointer,
        permuted_idx_to_expanded_idx_ptr: cute.Pointer,
        num_non_exiting_tiles_ptr: cute.Pointer,
        token_final_scales_ptr: cute.Pointer,
        m: cutlass.Int64,
        l: cutlass.Int64,  # noqa: E741
        num_tokens: cutlass.Int64,
        top_k: cutlass.Int64,
        rlocal_addr: cutlass.Int64,
        dst_base0: cutlass.Int64,
        dst_base1: cutlass.Int64,
        dst_base2: cutlass.Int64,
        dst_base3: cutlass.Int64,
        dst_base4: cutlass.Int64,
        dst_base5: cutlass.Int64,
        dst_base6: cutlass.Int64,
        dst_base7: cutlass.Int64,
        rows_per_src: cutlass.Int32,
        tile_size: cutlass.Constexpr,
        scaling_vector_size: cutlass.Constexpr,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        n = self.n_dim
        k = self.k_dim
        scale_k = k // scaling_vector_size
        num_tiles = m // tile_size
        a = cute.make_tensor(
            a_ptr, layout=cute.make_ordered_layout((m, k, 1), order=(1, 0, 2))
        )
        b = cute.make_tensor(
            b_ptr, layout=cute.make_ordered_layout((n, k, l), order=(1, 0, 2))
        )
        a_sf = cute.make_tensor(
            a_sf_ptr,
            layout=cute.make_ordered_layout(
                (32, 4, m // 128, 4, scale_k // 4, 1), order=(2, 1, 4, 0, 3, 5)
            ),
        )
        b_sf = cute.make_tensor(
            b_sf_ptr,
            layout=cute.make_ordered_layout(
                (32, 4, n // 128, 4, scale_k // 4, l), order=(2, 1, 4, 0, 3, 5)
            ),
        )
        c = cute.make_tensor(
            c_ptr, layout=cute.make_ordered_layout((num_tokens, n, 1), order=(1, 0, 2))
        )
        alpha = cute.make_tensor(alpha_ptr, layout=cute.make_layout((l,)))
        tile_idx_to_group_idx = cute.make_tensor(
            tile_idx_to_group_idx_ptr, layout=cute.make_layout((num_tiles,))
        )
        tile_idx_to_mn_limit = cute.make_tensor(
            tile_idx_to_mn_limit_ptr, layout=cute.make_layout((num_tiles,))
        )
        permuted_idx_to_expanded_idx = cute.make_tensor(
            permuted_idx_to_expanded_idx_ptr, layout=cute.make_layout((m,))
        )
        num_non_exiting_tiles = cute.make_tensor(
            num_non_exiting_tiles_ptr, layout=cute.make_layout((1,))
        )
        token_final_scales = cute.make_tensor(
            token_final_scales_ptr,
            layout=cute.make_ordered_layout((num_tokens, top_k), order=(1, 0)),
        )
        return self(
            a,
            b,
            c,
            a_sf,
            b_sf,
            tile_idx_to_group_idx,
            num_non_exiting_tiles,
            tile_idx_to_mn_limit,
            alpha,
            max_active_clusters=max_active_clusters,
            stream=stream,
            permuted_idx_to_expanded_idx=permuted_idx_to_expanded_idx,
            token_final_scales=token_final_scales,
            direct_args=(
                rlocal_addr,
                dst_base0,
                dst_base1,
                dst_base2,
                dst_base3,
                dst_base4,
                dst_base5,
                dst_base6,
                dst_base7,
                rows_per_src,
            ),
        )
