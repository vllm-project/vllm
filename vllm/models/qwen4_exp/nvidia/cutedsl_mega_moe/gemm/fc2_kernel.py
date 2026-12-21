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

# Vendored from FlashInfer 0.7.2.post1:
# flashinfer/fused_moe/cute_dsl/blackwell/
#   blockscaled_contiguous_grouped_gemm_finalize_fusion.py
# Trimmed to the NVFP4 x NVFP4 fused-finalize path: 1-CTA 128x256 MMA tiles,
# bf16 output.

"""Persistent warp-specialized grouped NVFP4 GEMM with fused MoE finalize for SM100
(CuTe DSL).

A (permuted_m x K) holds the rows of each expert in 128-row tiles, B is
(N x K x num_experts); both are K-major NVFP4 with E4M3 block scales (vector 16)
in the MMA layout, B's rows in `umma.sw64_tiles_`. Each valid permuted row r
with e = permuted_idx_to_expanded_idx[r] adds bf16(alpha[expert] *
token_final_scales[e // topK, e % topK] * acc) into token row e // topK of the
output with a bulk bf16 reduce-add.

Warps: 0-3 epilogue (TMEM -> registers -> smem -> bulk reduce), 4 MMA
(tcgen05.mma block-scaled, scale factors copied smem -> TMEM), 5 TMA loads (A
and its scales multicast across the cluster's N CTAs; B by bulk copies), 6
tile scheduler, 7 per-row finalize metadata loader. Tiles from
num_non_exiting_tiles on are not scheduled and rows past a tile's mn_limit are
not written.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu import cpasync, tcgen05

from vllm.cute_utils import EVICT_FIRST

from .. import ptx, umma
from .utils import blk_reduce_bf16, prefetch_b_tile

# FlashInfer monkey-patches the tile scheduler here for nvidia-cutlass-dsl < 4.4
# (no cutlass.__version__); the vendored copy requires a newer DSL instead.
if not hasattr(cutlass, "__version__"):
    raise ImportError("qwen4_mega_moe GEMM kernels require nvidia-cutlass-dsl >= 4.4")


class Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel:
    """Grouped NVFP4 GEMM with fused finalize (see the module docstring).

    Args:
        sf_vec_size: Block-scale vector size (16).
        mma_tiler_mn: MMA tile (128, 256), one CTA per MMA.
        cluster_shape_mn: Cluster shape (1, N); A is multicast along N.

    """

    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: tuple[int, int],
        cluster_shape_mn: tuple[int, int],
        direct_write_home_rank: bool = False,
        evict_first_b: bool = False,
        b_runs_k_tiles: int = 0,
    ):
        self.sf_vec_size = sf_vec_size
        # > 0 (K // 128): each cluster takes a contiguous range of M tiles for
        # each N tile pair in turn (all clusters add into the columns of one
        # pair at a time), and B gets its own pipeline of one stage per K tile
        # (A gets the rest of the smem), loaded by a tile with B flag bit 0
        # (the first of a run of one expert's tiles) and released by one with
        # bit 1 (the last), so consecutive M tiles of an expert keep their B
        # tile in smem.
        self.b_runs_k_tiles = b_runs_k_tiles
        # qwen4_mega_moe: a token row with a single local expert needs no
        # pre-sum, so its tiles are bulk-copied straight into the home rank's
        # combine slot (dst_base[src] + t * row_bytes) instead of reduced into
        # `out`. rlocal[row] holds the row's local expert count.
        self.direct_write_home_rank = direct_write_home_rank
        # B (weight) tiles are read once per call: load them evict-first.
        self.evict_first_b = evict_first_b
        self.acc_dtype = cutlass.Float32
        self.cluster_shape_mn = cluster_shape_mn
        # K dimension is deferred in _setup_attributes
        self.mma_tiler = (*mma_tiler_mn, 1)

        self.occupancy = 1
        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.sched_warp_id = 6
        self.meta_load_warp_id = 7
        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * len(
            (
                *self.epilog_warp_id,
                self.mma_warp_id,
                self.tma_warp_id,
                self.sched_warp_id,
                self.meta_load_warp_id,
            )
        )
        self.threads_wo_sched = self.threads_per_warp * len(
            (
                *self.epilog_warp_id,
                self.mma_warp_id,
                self.tma_warp_id,
                self.meta_load_warp_id,
            )
        )

        # Set barrier for cta sync, epilogue sync and tmem ptr sync
        self.cta_sync_barrier = pipeline.NamedBarrier(
            barrier_id=1,
            num_threads=self.threads_per_cta,
        )
        self.epilog_sync_barrier = pipeline.NamedBarrier(
            barrier_id=2,
            num_threads=32 * len(self.epilog_warp_id),
        )
        self.tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=3,
            num_threads=32 * len((self.mma_warp_id, *self.epilog_warp_id)),
        )
        self.sched_sync_barrier = pipeline.NamedBarrier(
            barrier_id=4,
            num_threads=self.threads_per_warp,
        )
        self.num_smem_capacity = umma.smem_capacity()

    def _setup_attributes(self):
        """Set up configurations that are dependent on GEMM inputs

        This method configures various attributes based on the input tensor properties
        (data types, leading dimensions) and kernel settings:
        - Configuring tiled MMA
        - Computing MMA/cluster/tile shapes
        - Computing cluster layout
        - Computing multicast CTAs for A/B
        - Computing epilogue subtile
        - Setting up A/B/C stage counts in shared memory
        - Computing A/B/C shared memory layout
        - Computing tensor memory allocation columns
        """
        self.mma_inst_shape_mn = (
            self.mma_tiler[0],
            self.mma_tiler[1],
        )
        # (CTA_Tile_Shape_M, Round_Up(MMA_Tile_Shape_N, 128), MMA_Inst_Shape_K)
        self.mma_inst_shape_mn_sfb = (
            self.mma_inst_shape_mn[0],
            cute.round_up(self.mma_inst_shape_mn[1], 128),
        )

        # Configure tiled mma
        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            tcgen05.CtaGroup.ONE,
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

        # Compute mma/cluster/tile shapes
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        # Two MMAs per K-tile (128) halve the A/B stage, so 5 stages fit next
        # to the epilogue smem instead of 2.
        mma_inst_tile_k = 2
        self.mma_tiler = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )

        self.mma_tiler_sfb = (
            self.mma_inst_shape_mn_sfb[0],
            self.mma_inst_shape_mn_sfb[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )

        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )

        self.cta_tile_shape_mnk_sfb = (
            self.mma_tiler_sfb[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler_sfb[1],
            self.mma_tiler_sfb[2],
        )

        # Compute cluster layout
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma.thr_id.shape,),
        )

        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)),
            (tiled_mma_sfb.thr_id.shape,),
        )

        # Compute number of multicast CTAs for A/B
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        # Compute epilogue subtile
        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk,
            False,
            self.gemm_output_layout,
            self.out_dtype,
        )

        self.epi_tile_n = cute.size(self.epi_tile[1])

        # Setup A/B/C/Scale stage count in shared memory and ACC stage count in tensor
        # memory
        (
            self.num_acc_stage,
            self.num_ab_stage,
            self.num_b_stage,
            self.num_c_stage,
            self.num_tile_stage,
            self.num_meta_stage,
        ) = self._compute_stages(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.b_dtype,
            self.out_dtype,
            self.cta_tile_shape_mnk,
            self.sf_dtype,
            self.sf_vec_size,
            self.final_scale_dtype,
            self.num_smem_capacity,
            self.occupancy,
            self.b_runs_k_tiles,
        )

        # Compute A/B/C/Scale shared memory layout
        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.num_ab_stage,
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            tiled_mma,
            self.mma_tiler,
            self.b_dtype,
            self.num_b_stage,
        )
        self.sfa_smem_layout_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            self.num_ab_stage,
        )
        self.sfb_smem_layout_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma,
            self.mma_tiler,
            self.sf_vec_size,
            self.num_b_stage,
        )

        swizzled_pad = 16 // (self.out_dtype.width // 8)
        self.c_smem_layout_staged = cute.make_layout(
            (self.cta_tile_shape_mnk[0], self.cta_tile_shape_mnk[1], self.num_c_stage),
            stride=(
                self.cta_tile_shape_mnk[1] + swizzled_pad,
                1,
                self.cta_tile_shape_mnk[0] * (self.cta_tile_shape_mnk[1] + 8),
            ),
        )

        sf_atom_mn = 32

        self.num_sfa_tmem_cols = (
            self.cta_tile_shape_mnk[0] // sf_atom_mn
        ) * mma_inst_tile_k
        self.num_sfb_tmem_cols = (
            self.cta_tile_shape_mnk_sfb[1] // sf_atom_mn
        ) * mma_inst_tile_k
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        # The N-tile 256 accumulator is double buffered, the two buffers
        # overlapping where the scale factors leave no room.
        self.num_accumulator_tmem_cols = (
            self.cta_tile_shape_mnk[1] * 2 - self.num_sf_tmem_cols
        )

        # The epilogue releases the accumulator once past the overlap.
        self.iter_acc_early_release_in_epilogue = (
            self.num_sf_tmem_cols // self.epi_tile_n
        )

        # Compute the number of tensor memory allocation columns
        self.num_tmem_alloc_cols = umma.TMEM_COLS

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
        """Execute the GEMM operation in steps:
        - Setup static attributes before smem/grid/tma computation
        - Setup TMA load/store atoms and tensors
        - Compute grid size with regard to hardware constraints
        - Define shared storage for kernel
        - Launch the kernel synchronously

        Args:
            a (cute.Tensor): Input tensor A
            b (cute.Tensor): Input tensor B
            out (cute.Tensor): Finalized output tensor (shape [seq_len, n])
            sfa (cute.Tensor): Scale factor tensor A
            sfb (cute.Tensor): Scale factor tensor B
            tile_idx_to_expert_idx (cute.Tensor): Mapping from tile index to expert
                ID, shape (permuted_m/cta_tile_m,) where cta_tile_m is the CTA tile
                M size
            tile_idx_to_mn_limit (cute.Tensor): Per tile, the end of its valid
                rows in the permuted order, shape (permuted_m/cta_tile_m,)
            num_non_exiting_tiles (cute.Tensor): Number of valid tiles
                (valid_m/cta_tile_m), shape (1,)
            alpha (cute.Tensor): Alpha tensor for each group
            max_active_clusters (cutlass.Constexpr): Maximum number of active clusters
            stream (cuda.CUstream): CUDA stream for asynchronous execution
            permuted_idx_to_expanded_idx (cute.Tensor): Mapping from permuted index to
                expanded index, shape (permuted_m,)
            token_final_scales (cute.Tensor): Token-wise scaling factors, shape (m,
                topK)
            direct_args (tuple): The direct writes' `rlocal` address, 8
                destination bases and rows per source, then the addresses of B
                and its scales for the L2 prefetch

        Raises:
            TypeError: If input data types are incompatible with the MMA instruction.

        """
        # Setup static attributes before smem/grid/tma computation
        self.a_dtype: type[cutlass.Numeric] = a.element_type
        self.b_dtype: type[cutlass.Numeric] = b.element_type
        self.out_dtype: type[cutlass.Numeric] = out.element_type
        self.sf_dtype: type[cutlass.Numeric] = sfa.element_type
        self.final_scale_dtype: type[cutlass.Numeric] = token_final_scales.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b).mma_major_mode()
        self.gemm_output_layout = utils.LayoutEnum.ROW_MAJOR

        self.topK = token_final_scales.shape[1]

        # Setup attributes that dependent on gemm inputs
        self._setup_attributes()
        # Setup sfa/sfb tensor by filling A/B tensor to scale factor atom layout
        # ((Atom_M, Rest_M),(Atom_K, Rest_K),RestL)
        sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(a.shape, self.sf_vec_size)
        sfa = cute.make_tensor(sfa.iterator, sfa_layout)

        # ((Atom_N, Rest_N),(Atom_K, Rest_K),RestL)
        sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(b.shape, self.sf_vec_size)
        sfb = cute.make_tensor(sfb.iterator, sfb_layout)

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            tcgen05.CtaGroup.ONE,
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

        # Setup TMA load for A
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

        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))

        # Setup TMA load for SFA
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

        # Setup TMA load for SFB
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

        a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        sfa_copy_size = cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        sfb_copy_size = cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        self.num_b_load_bytes = (b_copy_size + sfb_copy_size) * atom_thr_size
        self.num_tma_load_bytes = (a_copy_size + sfa_copy_size) * atom_thr_size
        if cutlass.const_expr(not self.b_runs_k_tiles):
            self.num_tma_load_bytes += self.num_b_load_bytes

        self.tile_sched_params, grid = self._compute_grid(
            (a.shape[0], b.shape[0], a.shape[2]),
            self.cta_tile_shape_mnk,
            self.cluster_shape_mn,
            max_active_clusters,
        )

        self.buffer_align_bytes = 1024

        # Define shared storage for kernel
        @cute.struct
        class SharedStorage:
            # (bidx, bidy, bidz, valid, mn_limit, B flags)
            sInfo: cute.struct.Align[
                cute.struct.MemRange[cutlass.Int32, 6 * self.num_tile_stage],
                # 1 byte alignment
                1,
            ]
            ab_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            b_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_b_stage * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tile_info_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.num_tile_stage * 2
            ]
            meta_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_meta_stage * 2]
            tmem_holding_buf: cutlass.Int32
            # (MMA, MMA_M, MMA_K, STAGE)
            sA: cute.struct.Align[
                cute.struct.MemRange[
                    self.a_dtype,
                    cute.cosize(self.a_smem_layout_staged.outer),
                ],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_N, MMA_K, STAGE)
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype,
                    cute.cosize(self.b_smem_layout_staged.outer),
                ],
                self.buffer_align_bytes,
            ]
            # (granularity_m, repeat_m), (granularity_k, repeat_k), num_scale_stage)
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            # (granularity_n, repeat_n), (granularity_k, repeat_k), num_scale_stage)
            sSFB: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfb_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]

            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.out_dtype,
                    cute.cosize(self.c_smem_layout_staged),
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

        # Launch the kernel synchronously
        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            tma_atom_a,
            tma_tensor_a,
            b,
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
            self.tile_sched_params,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            smem=self.shared_storage.size_in_bytes(),  # ty: ignore[missing-attribute]
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
        )
        return

    def mainloop_s2t_copy_and_partition(
        self,
        sSF: cute.Tensor,
        tSF: cute.Tensor,
    ) -> tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """Make tiledCopy for smem to tmem load for scale factor tensor, then use it to
        partition smem memory (source) and
        tensor memory (destination).

        Args:
            sSF (cute.Tensor): The scale factor tensor in smem
            tSF (cute.Tensor): The scale factor tensor in tmem

        Returns:
            Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]: A tuple containing
                (tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t) where:
                - tiled_copy_s2t: The tiled copy operation for smem to tmem load for
                  scale factor tensor(s2t)
                - tCsSF_compact_s2t: The partitioned scale factor tensor in smem
                - tSF_compact_s2t: The partitioned scale factor tensor in tmem

        """
        # (MMA, MMA_MN, MMA_K, STAGE)
        tCsSF_compact = cute.filter_zeros(sSF)
        # (MMA, MMA_MN, MMA_K)
        tCtSF_compact = cute.filter_zeros(tSF)

        # Make S2T CopyAtom and tiledCopy
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(tcgen05.CtaGroup.ONE),
            self.sf_dtype,
        )
        tiled_copy_s2t = tcgen05.make_s2t_copy(copy_atom_s2t, tCtSF_compact)
        thr_copy_s2t = tiled_copy_s2t.get_slice(0)

        # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, STAGE)
        tCsSF_compact_s2t_ = thr_copy_s2t.partition_S(tCsSF_compact)
        # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K, STAGE)
        tCsSF_compact_s2t = tcgen05.get_s2t_smem_desc_tensor(
            tiled_copy_s2t, tCsSF_compact_s2t_
        )
        # ((ATOM_V, REST_V), Rest_Tiler, MMA_MN, MMA_K)
        tCtSF_compact_s2t = thr_copy_s2t.partition_D(tCtSF_compact)

        return tiled_copy_s2t, tCsSF_compact_s2t, tCtSF_compact_s2t

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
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
        pf_b: cutlass.Int64,
        pf_sfb: cutlass.Int64,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: cute.Layout,
        epi_tile: cute.Tile,
        topK: cutlass.Int32,
        tile_sched_params: utils.PersistentTileSchedulerParams,
    ):
        """GPU device kernel performing the Persistent batched GEMM computation."""
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        #
        # Prefetch tma desc
        #
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_atom_a)
            cpasync.prefetch_descriptor(tma_atom_sfa)
            cpasync.prefetch_descriptor(tma_atom_sfb)

        #
        # Setup cta/thread coordinates
        #
        # Coords inside cluster
        bidx, bidy, bidz = cute.arch.block_idx()
        mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )

        block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
            cta_rank_in_cluster
        )

        # Coord inside cta
        tidx, _, _ = cute.arch.thread_idx()

        #
        # Alloc and init: a+b full/empty, accumulator full/empty
        #
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        # Initialize mainloop ab_pipeline (barrier) and states
        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        ab_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )
        # B shares the A stages, or has one stage per K tile, own to each CTA
        b_pipeline = ab_pipeline
        if cutlass.const_expr(self.b_runs_k_tiles):
            b_pipeline = pipeline.PipelineTmaUmma.create(
                barrier_storage=storage.b_mbar_ptr.data_ptr(),
                num_stages=self.num_b_stage,
                producer_group=ab_pipeline_producer_group,
                consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread, 1),
                tx_count=self.num_b_load_bytes,
            )

        # Initialize acc_pipeline (barrier) and states
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilog_warp_id) * self.threads_per_warp
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        # Initialize tile info pipeline (barrier) and states
        tile_info_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_per_warp * 1,
        )
        tile_info_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_wo_sched,
        )
        tile_info_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.tile_info_mbar_ptr.data_ptr(),
            num_stages=self.num_tile_stage,
            producer_group=tile_info_pipeline_producer_group,
            consumer_group=tile_info_pipeline_consumer_group,
        )

        # Initialize metadata pipeline (meta loader warp -> epilogue warps)
        meta_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_per_warp * 1,
        )
        meta_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_per_warp * len(self.epilog_warp_id),
        )
        meta_pipeline = pipeline.PipelineAsync.create(
            barrier_storage=storage.meta_mbar_ptr.data_ptr(),
            num_stages=self.num_meta_stage,
            producer_group=meta_pipeline_producer_group,
            consumer_group=meta_pipeline_consumer_group,
        )

        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
        )
        tmem.allocate(self.num_tmem_alloc_cols)

        # Cluster arrive after barrier init
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_arrive_relaxed()

        #
        # Setup smem tensor A/B/C/Scale/ExpandedIdx
        #
        # (MMA, MMA_M, MMA_K, STAGE)
        sA = storage.sA.get_tensor(
            a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
        )
        # (MMA, MMA_N, MMA_K, STAGE)
        sB = storage.sB.get_tensor(
            b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
        )
        # (granularity_m, repeat_m), (granularity_k, repeat_k), num_scale_stage)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        # (granularity_n, repeat_n), (granularity_k, repeat_k), num_scale_stage)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        sC = storage.sC.get_tensor(c_smem_layout_staged)

        # (bidx, bidy, bidz, valid, mn_limit, B flags)
        info_layout = cute.make_layout((6, self.num_tile_stage), stride=(1, 6))
        sInfo = storage.sInfo.get_tensor(info_layout)

        # Per-row finalize metadata staged by the meta loader warp: (row, stage)
        meta_layout = cute.make_layout(
            (self.cta_tile_shape_mnk[0], self.num_meta_stage),
            stride=(1, self.cta_tile_shape_mnk[0]),
        )
        sMetaTokenIdx = storage.meta_token_idx.get_tensor(meta_layout)
        sMetaScale = storage.meta_scale.get_tensor(meta_layout)

        #
        # Compute multicast mask for A/B buffer full
        #
        a_full_mcast_mask = None
        sfa_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast):
            a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
            )
            sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1
            )

        #
        # Local_tile partition global tensors
        #
        # (bM, bK, loopM, loopK, loopL)
        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )

        # (bM, bK, RestM, RestK, RestL)
        gSFA_mkl = cute.local_tile(
            mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )

        # (bN, bK, RestN, RestK, RestL)
        gSFB_nkl = cute.local_tile(
            mSFB_nkl,
            cute.slice_(self.mma_tiler_sfb, (0, None, None)),
            (None, None, None),
        )

        k_tile_cnt = cutlass.Int32(cute.size(gA_mkl, mode=[3]))

        #
        # Partition global tensor for TiledMMA_A/B
        #
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
        # (MMA, MMA_M, MMA_K, loopM, loopK, loopL)
        tCgA = thr_mma.partition_A(gA_mkl)
        # (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)

        #
        # Partition global/shared tensor for TMA load A/B
        #
        # TMA load A partition_S/D
        a_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
        )
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), loopM, loopK, loopL)
        tAsA, tAgA = cpasync.tma_partition(
            tma_atom_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )

        #  TMA load SFA partition_S/D
        sfa_cta_layout = a_cta_layout
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestM, RestK, RestL)

        tAsSFA, tAgSFA = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfa,
            block_in_cluster_coord_vmnk[2],
            sfa_cta_layout,
            cute.group_modes(sSFA, 0, 3),
            cute.group_modes(tCgSFA, 0, 3),
        )

        tAsSFA = cute.filter_zeros(tAsSFA)
        tAgSFA = cute.filter_zeros(tAgSFA)

        # TMA load SFB partition_S/D
        sfb_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
        )
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), RestN, RestK, RestL)
        tBsSFB, tBgSFB = cute.nvgpu.cpasync.tma_partition(
            tma_atom_sfb,
            block_in_cluster_coord_sfb_vmnk[1],
            sfb_cta_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(tCgSFB, 0, 3),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)

        #
        # Partition shared/tensor memory tensor for TiledMMA_A/B/C
        #
        # (MMA, MMA_M, MMA_K, STAGE)
        tCrA = tiled_mma.make_fragment_A(sA)
        # (MMA, MMA_N, MMA_K, STAGE)
        tCrB = tiled_mma.make_fragment_B(sB)
        # (MMA, MMA_M, MMA_N)
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])

        # (MMA, MMA_M, MMA_N, STAGE): two overlapping buffers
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

        gC_mnl = cute.local_tile(
            out, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )

        # (MMA, MMA_M, MMA_N, loopM, loopN, loopL)
        tCgC = thr_mma.partition_C(gC_mnl)

        #
        # qwen4_mega_moe: the scheduler warp L2-prefetches the B rows (and
        # block scales) of its first tile before the grid dependency wait.
        # That early read of num_non_exiting_tiles and the tile lists
        # (DispatchSort's) needs them complete at launch: FC1 triggers its
        # dependents only after its own grid dependency wait.
        #
        n_rank = block_in_cluster_coord_vmnk[2]
        # b_runs: N tile pairs
        n_pairs = cutlass.Int32(
            cute.size(mB_nkl, mode=[0])
            // (self.mma_tiler[1] * self.cluster_shape_mn[1])
        )
        if warp_idx == self.sched_warp_id:
            if cutlass.const_expr(self.b_runs_k_tiles):
                lo, hi = self._run_range(num_non_exiting_tiles[0], 0, n_pairs)
                if lo < hi:
                    self._prefetch_b(
                        pf_b, pf_sfb, tile_idx_to_expert_idx[lo], n_rank, mB_nkl
                    )
            else:
                pf_sched = utils.StaticPersistentTileScheduler.create(
                    tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
                )
                pf_tile = pf_sched.initial_work_tile_info()
                pf_m = pf_tile.tile_idx[0] // cute.size(tiled_mma.thr_id.shape)
                if pf_tile.is_valid_tile and pf_m < num_non_exiting_tiles[0]:
                    self._prefetch_b(
                        pf_b,
                        pf_sfb,
                        tile_idx_to_expert_idx[pf_m],
                        pf_tile.tile_idx[1],
                        mB_nkl,
                    )
        cute.arch.griddepcontrol_wait()

        #
        # Persistent tile scheduler state. Emit the first tile before the
        # cluster wait so consumers can start as soon as it completes; the
        # main scheduler loop resumes from the next tile.
        #
        tile_sched = utils.StaticPersistentTileScheduler.create(
            tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
        )
        work_tile = tile_sched.initial_work_tile_info()

        tile_info_producer_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_tile_stage
        )

        num_valid_tiles = num_non_exiting_tiles[0]
        is_continue = cutlass.Boolean(1)
        # b_runs: N tile pair run_j, its M tiles [run_lo, run_hi), next run_m
        run_j, run_m = cutlass.Int32(0), cutlass.Int32(0)
        run_lo, run_hi = cutlass.Int32(0), cutlass.Int32(0)
        if cutlass.const_expr(self.b_runs_k_tiles):
            # the static scheduler below emits nothing
            is_continue = cutlass.Boolean(0)

        if warp_idx == self.sched_warp_id:
            if cutlass.const_expr(self.b_runs_k_tiles):
                run_lo, run_hi = self._run_range(num_valid_tiles, run_j, n_pairs)
                run_m = run_lo
                if run_m < run_hi:
                    tile_info_pipeline.producer_acquire(tile_info_producer_state)
                    self._put_run_tile(
                        sInfo,
                        tile_info_producer_state.index,
                        run_m,
                        run_j,
                        run_lo,
                        run_hi,
                        n_rank,
                        tile_idx_to_expert_idx,
                        tile_idx_to_mn_limit,
                    )
                    tile_info_pipeline.producer_commit(tile_info_producer_state)
                    tile_info_producer_state.advance()
                    run_m += 1
            elif work_tile.is_valid_tile:
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_m = cur_tile_coord[0] // cute.size(
                    tiled_mma.thr_id.shape
                )
                tile_idx = mma_tile_coord_m

                if tile_idx < num_valid_tiles:
                    tile_info_pipeline.producer_acquire(tile_info_producer_state)
                    self._put_tile_info(
                        sInfo,
                        tile_info_producer_state.index,
                        (
                            cur_tile_coord[0],
                            cur_tile_coord[1],
                            tile_idx_to_expert_idx[tile_idx],
                            cutlass.Int32(work_tile.is_valid_tile),
                            tile_idx_to_mn_limit[tile_idx],
                            cutlass.Int32(3),
                        ),
                    )
                    tile_info_pipeline.producer_commit(tile_info_producer_state)
                    tile_info_producer_state.advance()
                else:
                    is_continue = cutlass.Boolean(0)

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

        #
        # Cluster wait after early scheduler/TMEM setup
        #
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_wait()
        else:
            self.cta_sync_barrier.arrive_and_wait()

        #
        # Specialized Schedule warp
        #
        if warp_idx == self.sched_warp_id:
            #
            # Persistent tile scheduling loop, starting after the pre-emitted
            # first tile.
            #
            if cutlass.const_expr(self.b_runs_k_tiles):
                while run_j < n_pairs:
                    if run_m == run_hi:
                        run_j += 1
                        run_lo, run_hi = self._run_range(
                            num_valid_tiles, run_j, n_pairs
                        )
                        run_m = run_lo
                    else:
                        tile_info_pipeline.producer_acquire(tile_info_producer_state)
                        self._put_run_tile(
                            sInfo,
                            tile_info_producer_state.index,
                            run_m,
                            run_j,
                            run_lo,
                            run_hi,
                            n_rank,
                            tile_idx_to_expert_idx,
                            tile_idx_to_mn_limit,
                        )
                        tile_info_pipeline.producer_commit(tile_info_producer_state)
                        tile_info_producer_state.advance()
                        run_m += 1
            while work_tile.is_valid_tile and is_continue:
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_m = cur_tile_coord[0] // cute.size(
                    tiled_mma.thr_id.shape
                )
                tile_idx = mma_tile_coord_m
                if tile_idx < num_valid_tiles:
                    tile_info_pipeline.producer_acquire(tile_info_producer_state)
                    self._put_tile_info(
                        sInfo,
                        tile_info_producer_state.index,
                        (
                            cur_tile_coord[0],
                            cur_tile_coord[1],
                            tile_idx_to_expert_idx[tile_idx],
                            cutlass.Int32(work_tile.is_valid_tile),
                            tile_idx_to_mn_limit[tile_idx],
                            cutlass.Int32(3),
                        ),
                    )
                    tile_info_pipeline.producer_commit(tile_info_producer_state)
                    tile_info_producer_state.advance()

                else:
                    is_continue = cutlass.Boolean(0)

                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            tile_info_pipeline.producer_acquire(tile_info_producer_state)
            self._put_tile_info(
                sInfo,
                tile_info_producer_state.index,
                (
                    work_tile.tile_idx[0],
                    work_tile.tile_idx[1],
                    cutlass.Int32(-1),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                ),
            )
            tile_info_pipeline.producer_commit(tile_info_producer_state)
            tile_info_producer_state.advance()
            tile_info_pipeline.producer_tail(tile_info_producer_state)

        #
        # Specialized TMA load warp
        #
        if warp_idx == self.tma_warp_id:
            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )
            b_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_b_stage
            )
            # B: bytes per row, per 128-row block and per smem stage
            b_row = cute.size(mB_nkl, mode=[1]) // 2
            b_block = cutlass.Int64(b_row) * umma.TILE_ROWS
            b_stage = cute.size_in_bytes(
                self.b_dtype, cute.slice_(b_smem_layout_staged, (None, None, None, 0))
            )

            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )

            # Get the first tile info from pipeline (scheduler has filtered out tiles >=
            # num_non_exiting_tiles)
            tile_info = cute.make_rmem_tensor((6,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
            tile_info[1] = sInfo[(1, tile_info_consumer_state.index)]
            tile_info[2] = sInfo[(2, tile_info_consumer_state.index)]
            tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
            tile_info[5] = sInfo[(5, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                mma_tile_coord_mnl = (
                    tile_info[0] // cute.size(tiled_mma.thr_id.shape),
                    tile_info[1],
                    tile_info[2],
                )
                #
                # Slice to per mma tile index
                #
                # ((atom_v, rest_v), loopK)
                tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, 0)]

                # ((atom_v, rest_v), RestK)
                tAgSFA_slice = tAgSFA[(None, mma_tile_coord_mnl[0], None, 0)]

                slice_n = mma_tile_coord_mnl[1]
                # ((atom_v, rest_v), RestK)
                tBgSFB_slice = tBgSFB[(None, slice_n, None, mma_tile_coord_mnl[2])]
                b_tile = pf_b + b_row * cutlass.Int64(
                    mma_tile_coord_mnl[2] * cute.size(mB_nkl, mode=[0])
                    + slice_n * self.mma_tiler[1]
                )

                # Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt
                ab_producer_state.reset_count()
                peek_ab_empty_status = cutlass.Boolean(1)
                if ab_producer_state.count < k_tile_cnt:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                        ab_producer_state
                    )
                #
                # Tma load loop
                #
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):  # noqa: B007
                    tAgA_k = tAgA_slice[(None, ab_producer_state.count)]
                    tAgSFA_k = tAgSFA_slice[(None, ab_producer_state.count)]
                    tBgSFB_k = tBgSFB_slice[(None, ab_producer_state.count)]
                    tAsA_pipe = tAsA[(None, ab_producer_state.index)]
                    tAsSFA_pipe = tAsSFA[(None, ab_producer_state.index)]
                    tBsSFB_pipe = tBsSFB[(None, ab_producer_state.index)]

                    tma_bar = ab_pipeline.producer_get_barrier(ab_producer_state)
                    b_copy = (
                        b_tile + ab_producer_state.count * umma.TILE_BYTES,
                        b_block,
                        tma_atom_sfb,
                        tBgSFB_k,
                        sfb_full_mcast_mask,
                    )
                    if cutlass.const_expr(self.b_runs_k_tiles):
                        # a run's first tile loads B into the B stage of K tile
                        if tile_info[5] & 1 == 1:
                            b_pipeline.producer_acquire(b_producer_state)
                            self._load_b(
                                *b_copy,
                                sB.iterator.toint() + k_tile * b_stage,
                                tBsSFB[(None, k_tile)],
                                b_pipeline.producer_get_barrier(b_producer_state),
                            )
                            b_producer_state.advance()

                    # Conditionally wait for AB buffer empty
                    ab_pipeline.producer_acquire(
                        ab_producer_state, peek_ab_empty_status
                    )

                    # TMA load A/B
                    cute.copy(
                        tma_atom_a,
                        tAgA_k,
                        tAsA_pipe,
                        tma_bar_ptr=tma_bar,
                        mcast_mask=a_full_mcast_mask,
                    )
                    if cutlass.const_expr(not self.b_runs_k_tiles):
                        self._load_b(
                            *b_copy,
                            sB.iterator.toint() + ab_producer_state.index * b_stage,
                            tBsSFB_pipe,
                            tma_bar,
                        )
                    cute.copy(
                        tma_atom_sfa,
                        tAgSFA_k,
                        tAsSFA_pipe,
                        tma_bar_ptr=tma_bar,
                        mcast_mask=sfa_full_mcast_mask,
                    )

                    # Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt +
                    # k_tile + 1
                    ab_producer_state.advance()
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if ab_producer_state.count < k_tile_cnt:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                            ab_producer_state
                        )

                #
                # Advance to next tile
                #
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
                tile_info[1] = sInfo[(1, tile_info_consumer_state.index)]
                tile_info[2] = sInfo[(2, tile_info_consumer_state.index)]
                tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
                tile_info[5] = sInfo[(5, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy(
                    "async.shared",
                    space="cta",
                )
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            #
            # Wait A/B buffer empty
            #
            ab_pipeline.producer_tail(ab_producer_state)
            if cutlass.const_expr(self.b_runs_k_tiles):
                b_pipeline.producer_tail(b_producer_state)

        #
        # Specialized MMA warp
        #
        if warp_idx == self.mma_warp_id:
            #
            # Bar sync for retrieve tensor memory ptr from shared mem
            #
            tmem.wait_for_alloc()

            #
            # Retrieving tensor memory ptr and make accumulator tensor
            #
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            # Make SFA tmem tensor
            sfa_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols,
                dtype=self.sf_dtype,
            )
            # (MMA, MMA_M, MMA_K)
            tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

            # Make SFB tmem tensor
            # Make SFB tmem tensor
            sfb_tmem_ptr = cute.recast_ptr(
                acc_tmem_ptr + self.num_accumulator_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            )
            # (MMA, MMA_N, MMA_K)
            tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                self.mma_tiler,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            )
            tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)

            # Partition for S2T copy of SFA/SFB
            #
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

            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            # b_runs: B stages waited for by a tile with B flag bit 0 and
            # released by one with bit 1
            b_wait_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_b_stage
            )
            b_release_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_b_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )

            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )

            # Get the first tile info from pipeline (scheduler has filtered out tiles >=
            # num_non_exiting_tiles)
            tile_info = cute.make_rmem_tensor((6,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
            tile_info[1] = sInfo[(1, tile_info_consumer_state.index)]
            tile_info[2] = sInfo[(2, tile_info_consumer_state.index)]
            tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
            tile_info[5] = sInfo[(5, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                # Peek (try_wait) AB buffer full for k_tile = 0
                ab_consumer_state.reset_count()
                peek_ab_full_status = cutlass.Boolean(1)
                if ab_consumer_state.count < k_tile_cnt:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(
                        ab_consumer_state
                    )

                # Accumulator stage index of the overlapped buffers
                acc_stage_index = acc_producer_state.phase ^ 1

                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]
                #
                # Wait for accumulator buffer empty
                #
                acc_pipeline.producer_acquire(acc_producer_state)
                #
                # Reset the ACCUMULATE field for each tile
                #
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                #
                # Mma mainloop
                #
                for k_tile in cutlass.range(k_tile_cnt):  # noqa: B007
                    # Conditionally wait for AB buffer full
                    ab_pipeline.consumer_wait(ab_consumer_state, peek_ab_full_status)
                    b_stage = ab_consumer_state.index
                    if cutlass.const_expr(self.b_runs_k_tiles):
                        b_stage = k_tile
                        if tile_info[5] & 1 == 1:
                            b_pipeline.consumer_wait(b_wait_state)
                            b_wait_state.advance()

                    #  Copy SFA/SFB from smem to tmem
                    s2t_stage_coord = (
                        None,
                        None,
                        None,
                        None,
                        ab_consumer_state.index,
                    )
                    tCsSFA_compact_s2t_staged = tCsSFA_compact_s2t[s2t_stage_coord]
                    tCsSFB_compact_s2t_staged = tCsSFB_compact_s2t[
                        (None, None, None, None, b_stage)
                    ]
                    cute.copy(
                        tiled_copy_s2t_sfa,
                        tCsSFA_compact_s2t_staged,
                        tCtSFA_compact_s2t,
                    )
                    cute.copy(
                        tiled_copy_s2t_sfb,
                        tCsSFB_compact_s2t_staged,
                        tCtSFB_compact_s2t,
                    )

                    # tCtAcc += tCrA * tCrSFA * tCrB * tCrSFB
                    num_kblocks = cute.size(tCrA, mode=[2])

                    for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
                        kblock_coord = (
                            None,
                            None,
                            kblock_idx,
                            ab_consumer_state.index,
                        )

                        # Set SFA/SFB tensor to tiled_mma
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
                            tCrA[kblock_coord],
                            tCrB[(None, None, kblock_idx, b_stage)],
                            tCtAcc,
                        )

                        # Enable accumulate on tCtAcc after first kblock
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                    # Async arrive AB buffer empty
                    ab_pipeline.consumer_release(ab_consumer_state)
                    if cutlass.const_expr(self.b_runs_k_tiles):
                        if tile_info[5] & 2 == 2:
                            b_pipeline.consumer_release(b_release_state)
                            b_release_state.advance()

                    # Peek (try_wait) AB buffer full for k_tile = k_tile + 1
                    ab_consumer_state.advance()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if ab_consumer_state.count < k_tile_cnt:
                        peek_ab_full_status = ab_pipeline.consumer_try_wait(
                            ab_consumer_state
                        )

                #
                # Async arrive accumulator buffer full(each kblock)
                #
                acc_pipeline.producer_commit(acc_producer_state)

                # Peek (try_wait) Acc buffer empty for k_tile = k_tile + 1
                acc_producer_state.advance()
                #
                # Advance to next tile
                #
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
                tile_info[1] = sInfo[(1, tile_info_consumer_state.index)]
                tile_info[2] = sInfo[(2, tile_info_consumer_state.index)]
                tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
                tile_info[5] = sInfo[(5, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy(
                    "async.shared",
                    space="cta",
                )
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            #
            # Wait for accumulator buffer empty
            #
            acc_pipeline.producer_tail(acc_producer_state)

        #
        # Specialized metadata loader warp
        #
        if warp_idx == self.meta_load_warp_id:
            meta_lane = tidx % self.threads_per_warp

            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )
            meta_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_meta_stage
            )
            tile_info = cute.make_rmem_tensor((5,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
            tile_info[2] = sInfo[(2, tile_info_consumer_state.index)]
            tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
            tile_info[4] = sInfo[(4, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                tile_m_start = tile_info[0] * self.cta_tile_shape_mnk[0]
                expert_idx = tile_info[2]
                alpha_val = alpha[expert_idx]

                meta_pipeline.producer_acquire(meta_producer_state)
                meta_stage = meta_producer_state.index
                # Strided row assignment keeps the permuted_idx loads and smem
                # stores coalesced (each fixed j: 32 lanes touch 32 contiguous
                # rows). Rows beyond mn_limit are padding: their expanded_idx is
                # not guaranteed to be in range, so gate the token_final_scales
                # gather to token 0 for them (branchless) to keep it in-bounds.
                # The epilogue ignores padding rows via its own is_valid_row, so
                # the value staged for them is irrelevant.
                for j in cutlass.range(
                    self.cta_tile_shape_mnk[0] // self.threads_per_warp,
                    unroll_full=True,
                ):
                    r = meta_lane + j * self.threads_per_warp
                    permuted_row = tile_m_start + r
                    expanded_idx = permuted_idx_to_expanded_idx[permuted_row]
                    # max(., 0) keeps topk_idx in-bounds for padding rows (-1);
                    # the is_valid gate keeps token_idx in-bounds (padding rows
                    # may hold out-of-range garbage, not just -1).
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
                tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
                tile_info[2] = sInfo[(2, tile_info_consumer_state.index)]
                tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
                tile_info[4] = sInfo[(4, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy("async.shared", space="cta")
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            meta_pipeline.producer_tail(meta_producer_state)

        #
        # Specialized epilogue warps
        #
        if warp_idx < self.mma_warp_id:
            #
            # Bar sync for retrieve tensor memory ptr from shared memory
            #
            tmem.wait_for_alloc()

            #
            # Retrieving tensor memory ptr and make accumulator tensor
            #
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

            #
            # Partition for epilogue
            #
            epi_tidx = tidx % 128
            (
                tiled_copy_t2r,
                tTR_tAcc_base,
                tTR_rAcc,
            ) = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_base, tCgC, epi_tile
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

            # Get the first tile info
            tile_info = cute.make_rmem_tensor((5,), cutlass.Int32)

            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
            tile_info[1] = sInfo[(1, tile_info_consumer_state.index)]
            tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
            tile_info[4] = sInfo[(4, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                tile_m_start = tile_info[0] * self.cta_tile_shape_mnk[0]
                permuted_row = tile_m_start + epi_tidx
                is_valid_row = permuted_row < tile_info[4]

                # Read per-row finalize metadata prefetched by the meta loader
                # warp (combined_scale = alpha * token_scale).
                meta_pipeline.consumer_wait(meta_consumer_state)
                meta_scale = sMetaScale[(epi_tidx, meta_consumer_state.index)]

                # Accumulator stage index of the overlapped buffers
                acc_stage_index = acc_consumer_state.phase
                reverse_subtile = (
                    cutlass.Boolean(True)
                    if acc_stage_index == 0
                    else cutlass.Boolean(False)
                )

                # Set tensor memory buffer for current tile
                # (T2R, T2R_M, T2R_N, EPI_M, EPI_M)
                tTR_tAcc = tTR_tAcc_base[
                    (None, None, None, None, None, acc_stage_index)
                ]

                #
                # Wait for accumulator buffer full
                #
                acc_pipeline.consumer_wait(acc_consumer_state)

                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                #
                # Process sub-tiles with vectorized scatter-add
                # Following TensorRT-LLM's direct G2R (global to register) approach
                #
                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])

                for subtile_idx in cutlass.range(subtile_cnt):
                    real_subtile_idx = subtile_idx
                    if reverse_subtile:
                        real_subtile_idx = subtile_cnt - 1 - subtile_idx
                    #
                    # Load accumulator from tensor memory buffer to register
                    #
                    tTR_tAcc_mn = tTR_tAcc[(None, None, None, real_subtile_idx)]

                    cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)

                    #
                    # Async arrive accumulator buffer empty once past the overlap
                    #
                    if subtile_idx == self.iter_acc_early_release_in_epilogue:
                        # Fence for TMEM load
                        cute.arch.fence_view_async_tmem_load()
                        acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()

                    # Get vectorized accumulator and apply the combined finalize scale
                    acc_vec = tTR_rAcc.load()
                    acc_vec_final = meta_scale * acc_vec

                    tRS_rC.store(acc_vec_final.to(self.out_dtype))
                    if is_valid_row:
                        cute.copy(
                            tiled_copy_r2s,
                            tRS_rC,
                            tRS_sC[(None, None, real_subtile_idx, None)],
                        )

                # Make all R2S smem writes visible to the async bulk-reduce proxy.
                cute.arch.fence_proxy(
                    "async.shared",
                    space="cta",
                )
                is_partial_tile = (
                    tile_info[4] < tile_m_start + self.cta_tile_shape_mnk[0]
                )

                if is_partial_tile:
                    self.epilog_sync_barrier.arrive_and_wait()

                # Atomically reduce into token rows (or copy to the home rank).
                reduce_row = epi_tidx
                if is_partial_tile:
                    reduce_row = (epi_tidx % self.threads_per_warp) * len(
                        self.epilog_warp_id
                    ) + (epi_tidx // self.threads_per_warp)
                reduce_permuted_row = tile_m_start + reduce_row
                is_valid_reduce_row = reduce_permuted_row < tile_info[4]
                if is_valid_reduce_row:
                    coord_n = tile_info[1] * self.cta_tile_shape_mnk[1]
                    valid_columns = cutlass.min(
                        cutlass.Int64(out.shape[1]) - coord_n,
                        cutlass.Int64(self.cta_tile_shape_mnk[1]),
                    )
                    if valid_columns > 0:
                        reduce_token_idx = sMetaTokenIdx[
                            (reduce_row, meta_consumer_state.index)
                        ]
                        direct = cutlass.Int32(0)
                        if cutlass.const_expr(self.direct_write_home_rank):
                            direct = (reduce_token_idx >> 30) & 1
                            reduce_token_idx = reduce_token_idx & ((1 << 30) - 1)
                        scatter_out_offset = cute.domain_offset(
                            (reduce_token_idx, coord_n, 0), out
                        )
                        valid_copy_size = cutlass.Int32(
                            valid_columns * (self.out_dtype.width // 8)
                        )
                        # `fc2` requires N % 128 == 0, so each output row ends
                        # on a 16-byte boundary, matching the bulk-copy
                        # instruction's size and address requirements.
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
                            row_bytes = cutlass.Int64(out.shape[1]) * 2
                            ptx.bulk_s2g(
                                base
                                + cutlass.Int64(t_in_src) * row_bytes
                                + cutlass.Int64(coord_n) * 2,
                                sC[reduce_row, None, 0].iterator.toint(),
                                valid_copy_size,
                            )
                        else:
                            blk_reduce_bf16(
                                scatter_out_offset,
                                sC[reduce_row, None, 0],
                                valid_copy_size,
                            )

                cute.arch.cp_async_bulk_commit_group()
                cute.arch.cp_async_bulk_wait_group(0, read=True)
                self.epilog_sync_barrier.arrive_and_wait()

                # Release the prefetched metadata slot for this tile.
                meta_pipeline.consumer_release(meta_consumer_state)
                meta_consumer_state.advance()

                #
                # Advance to next tile
                #
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
                tile_info[1] = sInfo[(1, tile_info_consumer_state.index)]
                tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
                tile_info[4] = sInfo[(4, tile_info_consumer_state.index)]
                is_valid_tile = tile_info[3] == 1
                cute.arch.fence_proxy(
                    "async.shared",
                    space="cta",
                )
                tile_info_pipeline.consumer_release(tile_info_consumer_state)
                tile_info_consumer_state.advance()
            #
            # Dealloc the tensor memory buffer
            #
            tmem.relinquish_alloc_permit()
            self.epilog_sync_barrier.arrive_and_wait()
            tmem.free(tmem_ptr)

        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.direct_write_home_rank):
            # the home ranks read the direct writes once FC2 is complete
            cute.arch.cp_async_bulk_wait_group(0)

    @cute.jit
    def _put_tile_info(self, sInfo, index, fields):
        """Scheduler warp: one tile's fields into tile info stage `index`."""
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(len(fields)):
                sInfo[(i, index)] = cutlass.Int32(fields[i])
        cute.arch.fence_proxy("async.shared", space="cta")
        self.sched_sync_barrier.arrive_and_wait()

    @cute.jit
    def _load_b(self, src, block, atom_sfb, gSFB, mask_sfb, dst, sSFB, bar):
        """TMA warp: one K tile of B (its tiles at `src`, 128-row blocks
        `block` bytes apart) into smem at `dst`, and its scales."""
        with cute.arch.elect_one():
            for i in cutlass.range_constexpr(self.mma_tiler[1] // umma.TILE_ROWS):
                ptx.bulk_g2s(
                    dst + i * umma.TILE_BYTES,
                    src + i * block,
                    umma.TILE_BYTES,
                    bar.toint(),
                    self.evict_first_b,
                )
        policy = EVICT_FIRST if cutlass.const_expr(self.evict_first_b) else None
        cute.copy(
            atom_sfb,
            gSFB,
            sSFB,
            tma_bar_ptr=bar,
            mcast_mask=mask_sfb,
            cache_policy=policy,
        )

    @cute.jit
    def _prefetch_b(self, pf_b, pf_sfb, expert, n_tile, mB_nkl):
        with cute.arch.elect_one():
            prefetch_b_tile(
                pf_b,
                pf_sfb,
                expert,
                n_tile,
                self.mma_tiler[1],
                cute.size(mB_nkl, mode=[0]),
                cute.size(mB_nkl, mode=[1]),
                self.sf_vec_size,
            )

    @cute.jit
    def _run_range(self, num_tiles, j, n_pairs):
        """b_runs: the cluster's M tiles `[lo, hi)` for N tile pair `j`: an
        equal share of the M tiles, the shares rotated by `ncl / n_pairs`
        clusters per pair, so that a cluster's work sums `n_pairs` shares."""
        ncl = cute.arch.cluster_dim()[2]
        c = (cute.arch.cluster_idx()[2] + j * (ncl // n_pairs)) % ncl
        return num_tiles * c // ncl, num_tiles * (c + 1) // ncl

    @cute.jit
    def _put_run_tile(
        self,
        sInfo,
        index,
        m,
        j,
        lo,
        hi,
        n_rank,
        tile_idx_to_expert_idx,
        tile_idx_to_mn_limit,
    ):
        """b_runs: the tile info of M tile `m` of the cluster's N tiles `j`
        in its range `[lo, hi)`; its B flags: bit 0 the first tile of a run of
        one expert's tiles (loads B), bit 1 the last (releases B)."""
        e = tile_idx_to_expert_idx[m]
        prev_e = tile_idx_to_expert_idx[cutlass.max(m - 1, lo)]
        next_e = tile_idx_to_expert_idx[cutlass.min(m + 1, hi - 1)]
        first = (m == lo) | (prev_e != e)
        last = (m + 1 == hi) | (next_e != e)
        self._put_tile_info(
            sInfo,
            index,
            (
                m,
                j * self.cluster_shape_mn[1] + n_rank,
                e,
                cutlass.Int32(1),
                tile_idx_to_mn_limit[m],
                cutlass.Int32(first) | (cutlass.Int32(last) << 1),
            ),
        )

    def epilog_tmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        tAcc: cute.Tensor,
        gC_mnl: cute.Tensor,
        epi_tile: cute.Tile,
    ) -> tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """Make tiledCopy for tensor memory load, then use it to partition tensor memory
        (source) and register array
        (destination).

        Args:
            tidx (cutlass.Int32): The thread index in epilogue warp groups
            tAcc (cute.Tensor): The accumulator tensor to be copied and partitioned
            gC_mnl (cute.Tensor): The global tensor C
            epi_tile (cute.Tile): The epilogue tiler

        Returns:
            Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]: A tuple containing
                (tiled_copy_t2r, tTR_tAcc, tTR_rAcc) where:
                - tiled_copy_t2r: The tiled copy operation for tmem to register
                  copy(t2r)
                - tTR_tAcc: The partitioned accumulator tensor
                - tTR_rAcc: The accumulated tensor in register used to hold t2r results

        """
        # Make tiledCopy for tensor memory load
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk,
            self.gemm_output_layout,
            self.out_dtype,
            self.acc_dtype,
            epi_tile,
            False,
        )

        # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, STAGE)
        tAcc_epi = cute.flat_divide(
            tAcc[((None, None), 0, 0, None)],
            epi_tile,
        )
        # (EPI_TILE_M, EPI_TILE_N)
        tiled_copy_t2r = tcgen05.make_tmem_copy(
            copy_atom_t2r, tAcc_epi[(None, None, 0, 0, 0)]
        )

        thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
        # (T2R, T2R_M, T2R_N, EPI_M, EPI_M, STAGE)
        tTR_tAcc = thr_copy_t2r.partition_S(tAcc_epi)

        # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, loopM, loopN, loopL)
        gC_mnl_epi = cute.flat_divide(
            gC_mnl[((None, None), 0, 0, None, None, None)], epi_tile
        )

        # (T2R, T2R_M, T2R_N, EPI_M, EPI_N, loopM, loopN, loopL)
        tTR_gC = thr_copy_t2r.partition_D(gC_mnl_epi)
        # (T2R, T2R_M, T2R_N)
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
    ) -> tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """Create tiled copy for register to shared memory (R2S)."""
        atom = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(),
            self.out_dtype,
        )

        tiled_copy_r2s = cute.make_tiled_copy_D(atom, tiled_copy_t2r)
        # (R2S, R2S_M, R2S_N, PIPE_D)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sC = thr_copy_r2s.partition_D(sC)
        tRS_rC = tiled_copy_r2s.retile(tTR_rC)
        return tiled_copy_r2s, tRS_rC, tRS_sC

    @staticmethod
    def _compute_stages(
        tiled_mma: cute.TiledMma,
        mma_tiler_mnk: tuple[int, int, int],
        a_dtype: type[cutlass.Numeric],
        b_dtype: type[cutlass.Numeric],
        out_dtype: type[cutlass.Numeric],
        cta_tile: cute.Tile,
        sf_dtype: type[cutlass.Numeric],
        sf_vec_size: int,
        final_scale_dtype: type[cutlass.Numeric],
        num_smem_capacity: int,
        occupancy: int,
        b_runs_k_tiles: int,
    ) -> tuple[int, int, int, int, int, int]:
        """Computes the number of stages for A/B/C operands based on heuristics.

        Args:
            tiled_mma (cute.TiledMma): The tiled MMA object defining the core
                computation.
            mma_tiler_mnk (tuple[int, int, int]): The shape (M, N, K) of the MMA tiler.
            a_dtype (type[cutlass.Numeric]): Data type of operand A.
            b_dtype (type[cutlass.Numeric]): Data type of operand B.
            out_dtype (type[cutlass.Numeric]): Data type of operand C (output).
            cta_tile (cute.Tile): The CTA tile shape.
            sf_dtype (type[cutlass.Numeric]): Data type of scale factor.
            sf_vec_size (int): Vector size of scale factor.
            final_scale_dtype (type[cutlass.Numeric]): Data type of the router
                scales.
            num_smem_capacity (int): Total available shared memory capacity in bytes.
            occupancy (int): Target number of CTAs per SM (occupancy).
            b_runs_k_tiles (int): B stages of the B runs (0: B shares the A
                stages).

        Returns:
            tuple[int, int, int, int, int, int]: The number of ACC, A (and B),
                B, C, tile info and metadata stages.

        """
        # Default ACC stages
        # One ACC stage: the N-tile 256 accumulator buffers overlap
        num_acc_stage = 1

        # Default C stages
        num_c_stage = 1

        # Default Tile info stages
        num_tile_stage = 2

        # Metadata loader pipeline depth (meta warp -> epilogue). Lets the loader
        # prefetch the per-row {token_idx, combined_scale} ahead of the epilogue.
        num_meta_stage = 2
        # Per-row metadata smem held by the loader: token_idx (int32) +
        # combined_scale (final_scale_dtype), cta_M rows per stage.
        token_idx_bytes = cutlass.Int32.width // 8
        scale_bytes = final_scale_dtype.width // 8
        meta_smem_bytes = cta_tile[0] * (token_idx_bytes + scale_bytes) * num_meta_stage

        # Calculate smem layout and size for one stage of A, B, and C
        a_smem_layout_stage_one = sm100_utils.make_smem_layout_a(
            tiled_mma,
            mma_tiler_mnk,
            a_dtype,
            1,  # a tmp 1 stage is provided
        )
        b_smem_layout_staged_one = sm100_utils.make_smem_layout_b(
            tiled_mma,
            mma_tiler_mnk,
            b_dtype,
            1,  # a tmp 1 stage is provided
        )

        sfa_smem_layout_staged_one = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma,
            mma_tiler_mnk,
            sf_vec_size,
            1,  # a tmp 1 stage is provided
        )

        sfb_smem_layout_staged_one = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma,
            mma_tiler_mnk,
            sf_vec_size,
            1,  # a tmp 1 stage is provided
        )

        # satisfy 16B alignment for the output tensor
        swizzled_pad = 16 // (out_dtype.width // 8)
        c_smem_layout_staged_one = cute.make_layout(
            (cta_tile[0], cta_tile[1]), stride=(cta_tile[1] + swizzled_pad, 1)
        )

        a_bytes_per_stage = cute.size_in_bytes(
            a_dtype, a_smem_layout_stage_one
        ) + cute.size_in_bytes(sf_dtype, sfa_smem_layout_staged_one)
        b_bytes_per_stage = cute.size_in_bytes(
            b_dtype, b_smem_layout_staged_one
        ) + cute.size_in_bytes(sf_dtype, sfb_smem_layout_staged_one)
        # 1024B alignment for mbar
        mbar_helpers_bytes = 1024

        c_bytes_per_stage = cute.size_in_bytes(out_dtype, c_smem_layout_staged_one)
        c_bytes = c_bytes_per_stage * num_c_stage

        # Calculate A/B stages:
        # Start with total smem per CTA (capacity / occupancy)
        # Subtract reserved bytes, initial C stages bytes, and the per-row
        # metadata smem held by the loader warp
        # Divide remaining by bytes needed per A/B stage
        free_bytes = num_smem_capacity // occupancy - (
            mbar_helpers_bytes + c_bytes + meta_smem_bytes
        )
        if b_runs_k_tiles:
            num_b_stage = b_runs_k_tiles
            num_ab_stage = (
                free_bytes - num_b_stage * b_bytes_per_stage
            ) // a_bytes_per_stage
        else:
            num_ab_stage = free_bytes // (a_bytes_per_stage + b_bytes_per_stage)
            num_b_stage = num_ab_stage

        return (  # type: ignore[return-value]
            num_acc_stage,
            num_ab_stage,
            num_b_stage,
            num_c_stage,
            num_tile_stage,
            num_meta_stage,
        )

    @staticmethod
    def _compute_grid(
        gemm_shape: tuple[int, int, int],
        cta_tile_shape_mnk: tuple[int, int, int],
        cluster_shape_mn: tuple[int, int],
        max_active_clusters: cutlass.Constexpr,
    ) -> tuple[utils.PersistentTileSchedulerParams, tuple[int, int, int]]:
        """Use persistent tile scheduler to compute the grid size based on GEMM shape.

        Args:
            gemm_shape (tuple[int, int, int]): The GEMM computation shape (M, N, L)
            cta_tile_shape_mnk (tuple[int, int, int]): The shape (M, N, K) of the CTA
                tile.
            cluster_shape_mn (tuple[int, int]): Shape of each cluster in M, N
                dimensions.
            max_active_clusters (cutlass.Constexpr): Maximum number of active clusters.

        Returns:
            Tuple[utils.PersistentTileSchedulerParams, tuple[int, int, int]]: A tuple
                containing:
                - tile_sched_params: Parameters for the persistent tile scheduler.
                - grid: Grid shape for kernel launch.

        """
        (m, n, l) = gemm_shape  # noqa: E741

        num_ctas_m = cute.ceil_div(m, cta_tile_shape_mnk[0])
        num_ctas_n = cute.ceil_div(n, cta_tile_shape_mnk[1])
        num_ctas_l = l

        num_ctas_mnl = (num_ctas_m, num_ctas_n, num_ctas_l)
        cluster_shape_mnl = (*cluster_shape_mn, 1)

        tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl, cluster_shape_mnl, raster_along_m=False
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            tile_sched_params, max_active_clusters
        )

        return tile_sched_params, grid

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
        n: cutlass.Int64,
        k: cutlass.Int64,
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
        pf_b: cutlass.Int64,
        pf_sfb: cutlass.Int64,
        tile_size: cutlass.Constexpr,
        scaling_vector_size: cutlass.Constexpr,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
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
                pf_b,
                pf_sfb,
            ),
        )
