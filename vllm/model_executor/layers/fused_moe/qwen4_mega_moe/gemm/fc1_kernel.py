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
#   blockscaled_contiguous_gather_grouped_gemm_act_fusion.py
# Trimmed to the SM100 1-CTA 128x256 NVFP4 SwiGLU path with NVFP4 output.


import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass._mlir.dialects import math
from cutlass.cute.nvgpu import cpasync, tcgen05

from .. import ptx
from .custom_pipeline import PipelineCpAsyncUmma
from .utils import (
    DEFAULT_SWIGLU_ALPHA,
    DEFAULT_SWIGLU_BETA,
    DEFAULT_SWIGLU_LIMIT,
    L2_EVICT_FIRST,
    fmin,
    griddepcontrol_launch_dependents,
    griddepcontrol_wait,
    prefetch_b_tile,
)

"""
Persistent FC1 GEMM for SM100 with A-row gather and SwiGLU fusion:
acc = alpha[expert] * (SFA * A[token_ids]) @ (SFB * B[expert]), then
C = NVFP4(SwiGLU(up, gate)) with generated block scales SFC. A and SFA are
gathered with LDGSTS, B and SFB loaded with TMA, and 1-CTA tcgen05 block-scaled
MMAs accumulate 128x256 tiles in TMEM. The scheduler warp ends the tile stream
at ``num_non_exiting_tiles``; A rows at or past a tile's mn_limit are not read.
"""


# FlashInfer monkey-patches the tile scheduler here for nvidia-cutlass-dsl < 4.4
# (no cutlass.__version__); the vendored copy requires a newer DSL instead.
if not hasattr(cutlass, "__version__"):
    raise ImportError("qwen4_mega_moe GEMM kernels require nvidia-cutlass-dsl >= 4.4")

# Reciprocal of the largest Float4E2M1FN magnitude.
FP4_RCP_MAX = 1 / 6.0


class BlockScaledContiguousGatherGroupedGemmKernel:
    """FC1 of qwen4_mega_moe: C = up * silu(gate) of the gathered GEMM, NVFP4.

    B rows are up/gate interleaved in groups of 64, so C has N / 2 columns.
    Warp roles: epilogue (0-3), LDGSTS A/SFA (4-7), MMA (8), TMA B/SFB (9),
    scheduler (10) and, with `sfa_warp_k`, the SFA loader (11). Launched with
    programmatic dependent launch.

    Args:
        sf_vec_size: Block-scale vector size (16).
        mma_tiler_mn: MMA tile (128, 256).
        cluster_shape_mn: (1, 1), or (mcast_tiles, 1) with `mcast_tiles`.
        topk: Experts per token in the token id mapping.

    """

    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: tuple[int, int],
        cluster_shape_mn: tuple[int, int],
        topk: cutlass.Int64,
        stream_group: int = 0,
        stream_sources: int = 4,
        pusher=None,
        evict_first_b: bool = False,
        prefetch_first_tiles: int = 0,
        sfa_warp_k: int = 0,
        sfa_ahead: int = 3,
        mcast_tiles: int = 0,
        prefetch_tables: bool = False,
    ):
        self.sf_vec_size = sf_vec_size
        self.topk = topk
        # qwen4_mega_moe streaming dispatch: A rows arrive while FC1 runs. A
        # tile of expert e starts once every source has flagged all groups
        # g <= e // stream_group (int32 flag [g][source] == epoch + 1, or the
        # source's whole-dispatch counter reached epoch + 1). 0 = off.
        self.stream_group = stream_group
        self.stream_sources = stream_sources
        # qwen4_mega_moe: object with ``num_ctas``, ``ring``, ``fit(smem,
        # warps)`` (a copy sized to the B stages, with ``warps``) and ``run(peers,
        # rank, lws, cta, smem, mbars)``. Its first ``num_ctas`` CTAs run it
        # (staging in the B stages) before their roles; tiles are then claimed
        # from a counter, so these CTAs join the GEMM once done.
        self.pusher = pusher
        # B (weight) tiles are read once per call: load them evict-first so
        # they do not push the FC1 output out of L2 before FC2 reads it.
        self.evict_first_b = evict_first_b
        # qwen4_mega_moe: the scheduler warps L2-prefetch the B rows (and
        # block scales) of their first persistent tiles before the grid
        # dependency wait, without reading the tile lists: M-tile m is taken
        # as expert m (true while every expert has exactly one M-tile).
        self.prefetch_first_tiles = prefetch_first_tiles
        # With prefetch_first_tiles: first wait until the int32 at pf_flag
        # reaches the epoch word at pf_epoch + 1 (the preceding kernel stores
        # it once the tile lists are complete), then prefetch the listed
        # experts.
        self.prefetch_tables = prefetch_tables
        # qwen4_mega_moe: with ``sfa_warp_k`` (the static K) warp 11 loads the
        # A scales, 16 B per row and K-tile and ``sfa_ahead`` K-tiles ahead,
        # instead of 4 B LDGSTS per row and scale atom in the A warps.
        self.sfa_warp = sfa_warp_k > 0
        self.sfa_k_tiles = sfa_warp_k // 256
        self.sfa_ahead = sfa_ahead
        # qwen4_mega_moe: 1-CTA MMAs on a (mcast_tiles, 1) cluster that takes
        # consecutive tiles. The CTAs whose tiles belong to one expert split
        # every B (and SFB) stage into cluster-size slices, each issued by one
        # of them and multicast to all of them. Tiles past the last one join
        # the last tile's group without rows.
        self.mcast_tiles = mcast_tiles
        if mcast_tiles:
            assert mcast_tiles in (2, 4) and mma_tiler_mn[0] == 128
            assert tuple(cluster_shape_mn) == (mcast_tiles, 1)
            assert pusher is None and stream_group == 0
        self.info_fields = 6 if mcast_tiles else 5
        # GEMM1 output is split into interleaved up/gate halves.
        self.out_n_factor = 2
        self.acc_dtype = cutlass.Float32
        self.cluster_shape_mn = cluster_shape_mn
        # K dimension is deferred in _setup_attributes
        self.mma_tiler = (*mma_tiler_mn, 1)

        self.cta_group = tcgen05.CtaGroup.ONE

        self.occupancy = 1
        self.epilog_warp_id = (0, 1, 2, 3)
        self.ldgsts_a_warp_id = (
            4,
            5,
            6,
            7,
        )
        self.mma_warp_id = 8
        self.tma_b_warp_id = 9
        self.sched_warp_id = 10
        self.sfa_warp_id = 11
        self.threads_per_warp = 32
        self.threads_per_cta = self.threads_per_warp * len(
            (
                self.mma_warp_id,
                *self.ldgsts_a_warp_id,
                self.tma_b_warp_id,
                *self.epilog_warp_id,
                self.sched_warp_id,
                self.sfa_warp_id,
            )
        )
        self.warps_wo_sched = len(
            (
                *self.epilog_warp_id,
                self.mma_warp_id,
                self.tma_b_warp_id,
                *self.ldgsts_a_warp_id,
            )
        )
        # warp 11 loads the A scales
        if self.sfa_warp:
            self.warps_wo_sched += 1
        self.threads_wo_sched = self.threads_per_warp * self.warps_wo_sched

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

        self.num_smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        SM100_TMEM_CAPACITY_COLUMNS = 512
        self.num_tmem_alloc_cols = SM100_TMEM_CAPACITY_COLUMNS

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

        # Compute mma/cluster/tile shapes
        mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
        mma_inst_tile_k = 4
        self.mma_tiler = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )

        self.mma_tiler_sfa = (
            self.mma_inst_shape_mn[0],
            self.mma_inst_shape_mn[1],
            mma_inst_shape_k * mma_inst_tile_k // self.sf_vec_size,
        )

        self.mma_tiler_sfb = (
            self.mma_inst_shape_mn_sfb[0],
            self.mma_inst_shape_mn_sfb[1],
            mma_inst_shape_k * mma_inst_tile_k,
        )

        self.mma_tiler_c = (
            self.mma_inst_shape_mn[0],
            self.mma_inst_shape_mn[1] // self.out_n_factor,
            mma_inst_shape_k * mma_inst_tile_k,
        )

        self.cta_tile_shape_mnk = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )

        self.cta_tile_shape_mnk_sfa = (
            self.mma_tiler_sfa[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler_sfa[1],
            self.mma_tiler_sfa[2],
        )

        self.cta_tile_shape_mnk_sfb = (
            self.mma_tiler_sfb[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler_sfb[1],
            self.mma_tiler_sfb[2],
        )

        self.cta_tile_shape_mnk_c = (
            self.mma_tiler_c[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler_c[1],
            self.mma_tiler_c[2],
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
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.is_b_mcast = self.num_mcast_ctas_b > 1

        # Compute epilogue subtile
        self.epi_tile = (128, 64)
        self.epi_tile_cnt = (
            self.cta_tile_shape_mnk_c[0] // self.epi_tile[0],
            self.cta_tile_shape_mnk_c[1] // self.epi_tile[1],
        )

        # Setup A/B/C/Scale stage count in shared memory and ACC stage count in tensor
        # memory
        (
            self.num_acc_stage,
            self.num_ab_stage,
            self.num_c_stage,
            self.num_tile_stage,
        ) = self._compute_stages(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.b_dtype,
            self.epi_tile,
            self.c_dtype,
            self.c_layout,
            self.sf_dtype,
            self.sf_vec_size,
            self.num_smem_capacity,
            self.occupancy,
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
            self.num_ab_stage,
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
            self.num_ab_stage,
        )

        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.c_dtype,
            self.c_layout,
            self.epi_tile,
            self.num_c_stage,
        )

        # Compute number of TMEM columns for SFA/SFB/Accumulator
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

        self.epi_tile_n_required = self.out_n_factor * cute.size(self.epi_tile[1])
        # The epilogue releases the accumulator once past the overlap.
        self.iter_acc_early_release_in_epilogue = (
            self.num_sf_tmem_cols // self.epi_tile_n_required
        )

        # Each LDGSTS instruction transfers 128 bits (32 NVFP4 elements).
        self.a_elements_per_ldgsts = 128 // self.a_dtype.width
        self.sfa_copies_per_thread = self.mma_tiler[2] // (self.sf_vec_size * 4)

    @cute.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        sfa: cute.Tensor,
        sfb: cute.Tensor,
        sfc_tensor: cute.Tensor,
        norm_const_tensor: cute.Tensor,
        tile_idx_to_expert_idx: cute.Tensor,
        tile_idx_to_mn_limit: cute.Tensor,
        token_id_mapping_tensor: cute.Tensor,
        num_non_exiting_tiles: cute.Tensor,
        alpha: cute.Tensor,
        pf_flag: cutlass.Int64,
        pf_epoch: cutlass.Int64,
        wait_flags: cutlass.Int64,
        wait_cnt: cutlass.Int64,
        wait_epoch: cutlass.Int64,
        push_peers: cutlass.Int64,
        push_rank: cutlass.Int32,
        tile_ctr: cutlass.Int64,
        pf_b: cutlass.Int64,
        pf_sfb: cutlass.Int64,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        """Set up the TMA atoms, shared storage and grid, then launch.

        `sfc_tensor` receives the generated block scales of C, computed with
        the (1,) global scale `norm_const_tensor`; see `wrapper` for the
        other tensors and `__init__` for the scalar arguments.
        """
        # Setup static attributes before smem/grid/tma computation
        self.a_dtype: type[cutlass.Numeric] = a.element_type
        self.b_dtype: type[cutlass.Numeric] = b.element_type
        self.c_dtype: type[cutlass.Numeric] = c.element_type
        self.sf_dtype: type[cutlass.Numeric] = sfa.element_type
        self.a_major_mode = utils.LayoutEnum.from_tensor(a).mma_major_mode()
        self.b_major_mode = utils.LayoutEnum.from_tensor(b).mma_major_mode()
        self.c_layout = utils.LayoutEnum.from_tensor(c)

        # Setup attributes that dependent on gemm inputs
        self._setup_attributes()

        # Setup sfb tensor by filling B tensor to scale factor atom layout
        # ((Atom_N, Rest_N),(Atom_K, Rest_K),RestL)
        sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(b.shape, self.sf_vec_size)
        sfb = cute.make_tensor(sfb.iterator, sfb_layout)

        # Setup sfc tensor by filling C tensor to scale factor atom layout
        sfc_layout = blockscaled_utils.tile_atom_to_shape_SF(c.shape, self.sf_vec_size)
        sfc_tensor = cute.make_tensor(sfc_tensor.iterator, sfc_layout)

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

        # Setup TMA load for B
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

        b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
        sfb_copy_size = cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        self.num_tma_load_bytes = (b_copy_size + sfb_copy_size) * atom_thr_size

        # Setup TMA store for C
        epi_smem_layout = cute.slice_(self.c_smem_layout_staged, (None, None, 0))
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            c,
            epi_smem_layout,
            self.epi_tile,
        )

        # Compute grid size
        self.tile_sched_params, grid = self._compute_grid(
            c,
            self.cta_tile_shape_mnk_c,
            self.cluster_shape_mn,
            max_active_clusters,
        )

        self.buffer_align_bytes = 1024

        # Define shared storage for kernel
        num_push_mbar = 1
        if cutlass.const_expr(self.pusher is not None):
            b_bytes = (
                cute.cosize(self.b_smem_layout_staged.outer) * self.b_dtype.width // 8
            )
            self.pusher = self.pusher.fit(b_bytes, self.threads_per_cta // 32)
            num_push_mbar = self.pusher.warps * self.pusher.ring

        @cute.struct
        class SharedStorage:
            # (bidx, bidy, bidz, valid, mn_limit[, mcast group])
            sInfo: cute.struct.Align[
                cute.struct.MemRange[
                    cutlass.Int32, self.info_fields * self.num_tile_stage
                ],
                # 1 byte alignment
                1,
            ]
            a_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            b_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tile_info_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.num_tile_stage * 2
            ]
            tmem_holding_buf: cutlass.Int32
            push_mbar: cute.struct.MemRange[cutlass.Int64, num_push_mbar]
            # (EPI_TILE_M, EPI_TILE_N, STAGE)
            sC: cute.struct.Align[
                cute.struct.MemRange[
                    self.c_dtype,
                    cute.cosize(self.c_smem_layout_staged.outer),
                ],
                self.buffer_align_bytes,
            ]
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

        self.shared_storage = SharedStorage

        # Launch the kernel synchronously
        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            a,
            tma_atom_b,
            tma_tensor_b,
            sfa,
            tma_atom_sfb,
            tma_tensor_sfb,
            tma_atom_c,
            tma_tensor_c,
            sfc_tensor,
            norm_const_tensor,
            tile_idx_to_expert_idx,
            tile_idx_to_mn_limit,
            token_id_mapping_tensor,
            num_non_exiting_tiles,
            alpha,
            pf_flag,
            pf_epoch,
            wait_flags,
            wait_cnt,
            wait_epoch,
            push_peers,
            push_rank,
            tile_ctr,
            pf_b,
            pf_sfb,
            self.cluster_layout_vmnk,
            self.cluster_layout_sfb_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            self.tile_sched_params,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=True,
        )
        return

    @cute.jit
    def _claim_tile(self, tile_sched, tile_ctr):
        """Next linear tile from a global counter (same order as static)."""
        idx = cutlass.Int32(0)
        if cute.arch.lane_idx() == 0:
            idx = ptx.atom_add_gpu(tile_ctr, 1)
        idx = cute.arch.shuffle_sync(idx, 0)
        return tile_sched._get_current_work_for_linear_idx(idx)

    @cute.jit
    def _stream_wait(self, expert_idx, mark, wait_flags, wait_cnt, target):
        """Lane s < stream_sources waits until source s flagged groups up to
        expert_idx's; `mark` is the next unchecked group (per lane)."""
        lane = cute.arch.lane_idx()
        g = expert_idx // self.stream_group
        res = mark
        if lane < self.stream_sources:
            cnt = wait_cnt + cutlass.Int64(lane) * 4
            while res <= g:
                flag = wait_flags + cutlass.Int64(res * self.stream_sources + lane) * 4
                st = cutlass.Int32(0)
                while st == 0:
                    if ptx.ld_acquire_sys(flag) - target >= 0:
                        st = cutlass.Int32(1)
                    if ptx.ld_acquire_sys(cnt) - target >= 0:
                        st = cutlass.Int32(2)
                if st == 2:
                    res = cutlass.Int32(1 << 20)
                else:
                    res = res + 1
        cute.arch.sync_warp()
        return res

    @cute.jit
    def _sfa_producer(
        self,
        tile_info_pipeline,
        sInfo,
        a_pipeline,
        sSFA,
        token_ids,
        mSFA_mkl,
    ):
        """Warp 11 with `sfa_warp`: lane `i` loads the scales of rows
        `i + 32 j` (16 B per row and K-tile) and stores the 4 B of its four
        rows in one scale atom as one 16 B line of the atom. Then it arrives
        on the A stage. Padding rows take token 0's scales (their A rows are
        zero-filled); with the streaming dispatch, where token 0 may still be
        in flight, zeros without a load."""
        lane = cute.arch.lane_idx()
        tile_m = self.cta_tile_shape_mnk[0]
        sf_ktile_bytes = self.mma_tiler[2] // self.sf_vec_size
        sf_row_bytes = cute.size(mSFA_mkl, mode=[1])
        sf_base = mSFA_mkl.iterator.toint()
        sfa_lane = sSFA[((((lane, 0), None), None), None, None, None)]
        st = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Producer, self.num_ab_stage
        )
        info_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_tile_stage
        )
        tile_info = cute.make_rmem_tensor((5,), cutlass.Int32)
        srcs = cute.make_rmem_tensor((4,), cutlass.Int64)
        valid = cute.make_rmem_tensor((4,), cutlass.Int32)
        tile_info_pipeline.consumer_wait(info_state)
        tile_info[0] = sInfo[(0, info_state.index)]
        tile_info[3] = sInfo[(3, info_state.index)]
        tile_info[4] = sInfo[(4, info_state.index)]
        is_valid_tile = tile_info[3] == 1
        cute.arch.fence_proxy("async.shared", space="cta")
        tile_info_pipeline.consumer_release(info_state)
        info_state.advance()
        while is_valid_tile:
            for j in cutlass.range_constexpr(4):
                r = tile_info[0] * tile_m + 32 * j + lane
                tok = cutlass.Int32(0)
                valid[j] = cutlass.Int32(0)
                if r < tile_info[4]:
                    tok = token_ids[r] // self.topk
                    valid[j] = cutlass.Int32(1)
                srcs[j] = sf_base + cutlass.Int64(tok) * sf_row_bytes
            w = [None] * self.sfa_k_tiles
            for k_tile in cutlass.range_constexpr(self.sfa_k_tiles + self.sfa_ahead):
                if cutlass.const_expr(k_tile < self.sfa_k_tiles):
                    if cutlass.const_expr(self.stream_group > 0):
                        w[k_tile] = [
                            ptx.ld_v4_pred(srcs[j] + k_tile * sf_ktile_bytes, valid[j])
                            for j in range(4)
                        ]
                    else:
                        w[k_tile] = [
                            ptx.ld_v4(srcs[j] + k_tile * sf_ktile_bytes)
                            for j in range(4)
                        ]
                kt = k_tile - self.sfa_ahead
                if cutlass.const_expr(kt >= 0):
                    a_pipeline.sync_object_empty.wait(st.index, st.phase)
                    dst = sfa_lane[(None, None, None, None, st.index)].iterator.toint()
                    for b in cutlass.range_constexpr(4):
                        ptx.sts_v4(
                            dst + 512 * b,
                            w[kt][0][b],
                            w[kt][1][b],
                            w[kt][2][b],
                            w[kt][3][b],
                        )
                    ptx.fence_proxy_async_shared()
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(a_pipeline.producer_get_barrier(st))
                    st.advance()
            tile_info_pipeline.consumer_wait(info_state)
            tile_info[0] = sInfo[(0, info_state.index)]
            tile_info[3] = sInfo[(3, info_state.index)]
            tile_info[4] = sInfo[(4, info_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy("async.shared", space="cta")
            tile_info_pipeline.consumer_release(info_state)
            info_state.advance()

    def mainloop_s2t_copy_and_partition(
        self,
        sSF: cute.Tensor,
        tSF: cute.Tensor,
    ) -> tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """Make tiledCopy for smem to tmem load for scale factor tensor, then use it to
        partition smem memory (source) and tensor memory (destination).

        :param sSF: The scale factor tensor in smem
        :type sSF: cute.Tensor
        :param tSF: The scale factor tensor in tmem
        :type tSF: cute.Tensor

        :return: A tuple containing (tiled_copy_s2t, tCsSF_compact_s2t,
            tCtSF_compact_s2t) where:
            - tiled_copy_s2t: The tiled copy operation for smem to tmem load for scale
                factor tensor(s2t)
            - tCsSF_compact_s2t: The partitioned scale factor tensor in smem
            - tSF_compact_s2t: The partitioned scale factor tensor in tmem
        :rtype: Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]
        """
        # (MMA, MMA_MN, MMA_K, STAGE)
        tCsSF_compact = cute.filter_zeros(sSF)
        # (MMA, MMA_MN, MMA_K)
        tCtSF_compact = cute.filter_zeros(tSF)

        # Make S2T CopyAtom and tiledCopy
        copy_atom_s2t = cute.make_copy_atom(
            tcgen05.Cp4x32x128bOp(self.cta_group),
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

    # GPU device kernel
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        mA_mkl: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        mSFA_mkl: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        mC_mnl: cute.Tensor,
        mSFC_mnl: cute.Tensor,
        norm_const_tensor: cute.Tensor,
        tile_idx_to_expert_idx: cute.Tensor,
        tile_idx_to_mn_limit: cute.Tensor,
        token_id_mapping_tensor: cute.Tensor,
        num_non_exiting_tiles: cute.Tensor,
        alpha: cute.Tensor,
        pf_flag: cutlass.Int64,
        pf_epoch: cutlass.Int64,
        wait_flags: cutlass.Int64,
        wait_cnt: cutlass.Int64,
        wait_epoch: cutlass.Int64,
        push_peers: cutlass.Int64,
        push_rank: cutlass.Int32,
        tile_ctr: cutlass.Int64,
        pf_b: cutlass.Int64,
        pf_sfb: cutlass.Int64,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
        tile_sched_params: utils.PersistentTileSchedulerParams,
    ):
        """GPU device kernel performing the Persistent batched GEMM computation."""
        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        #
        # Prefetch tma desc
        #
        if warp_idx == self.tma_b_warp_id:
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_sfb)
            cpasync.prefetch_descriptor(tma_atom_c)
        if cutlass.const_expr(self.prefetch_first_tiles > 0):
            if warp_idx == self.sched_warp_id:
                pf_sched = utils.StaticPersistentTileScheduler.create(
                    tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
                )
                pf_tile = pf_sched.initial_work_tile_info()
                pf_valid = cute.size(mB_nkl, mode=[2])
                if cutlass.const_expr(self.prefetch_tables):
                    pf_target = ptx.ld_volatile_b32(pf_epoch) + 1
                    while ptx.ld_acquire_gpu(pf_flag) - pf_target < 0:
                        pass
                    pf_valid = num_non_exiting_tiles[0]
                for w in cutlass.range_constexpr(self.prefetch_first_tiles):
                    if cutlass.const_expr(w > 0):
                        pf_sched.advance_to_next_work()
                        pf_tile = pf_sched.get_current_work()
                    pf_m = pf_tile.tile_idx[0] // cute.size(tiled_mma.thr_id.shape)
                    if pf_tile.is_valid_tile and pf_m < pf_valid:
                        pf_e = pf_m
                        if cutlass.const_expr(self.prefetch_tables):
                            pf_e = tile_idx_to_expert_idx[pf_m]
                        with cute.arch.elect_one():
                            prefetch_b_tile(
                                pf_b,
                                pf_sfb,
                                pf_e,
                                pf_tile.tile_idx[1],
                                self.mma_tiler[1],
                                cute.size(mB_nkl, mode=[0]),
                                cute.size(mB_nkl, mode=[1]),
                                self.sf_vec_size,
                            )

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
        # Alloc and init: a+b full/empty, accumulator full/empty barriers
        #
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        # Pipeline Init: Initialize A pipeline for LDGSTS operations
        # Producer: 4 warps (warps 4-7) with 128 threads total for LDGSTS operations
        # Consumer: MMA warp for consuming A/SFA data
        a_pipeline_producer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread,
            self.threads_per_warp * 4 + (1 if self.sfa_warp else 0),
        )

        a_pipeline = PipelineCpAsyncUmma.create(
            barrier_storage=storage.a_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=a_pipeline_producer_group,
            consumer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )

        # Pipeline Init: Initialize B pipeline for TMA operations
        # Using PipelineTmaUmma for B/SFB since they use TMA load with multicast support
        # Producer: TMA B/SFB warp (warp 9) - 1 warp issuing TMA operations
        # Consumer: MMA warp for consuming B/SFB data
        b_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_b
        b_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        b_pipeline = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.b_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=b_pipeline_producer_group,
            consumer_group=b_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,  # Total bytes loaded by TMA (B + SFB)
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        # Pipeline Init: Initialize acc_pipeline (barrier) and states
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

        # Pipeline Init:Initialize tile info pipeline (barrier) and states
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

        # Tensor memory allocator
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=self.tmem_alloc_barrier,
            allocator_warp_id=self.epilog_warp_id[0],
        )

        # Cluster arrive after barrier init
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_arrive_relaxed()

        #
        # Setup smem tensor A/B/C/Scale
        #
        # (EPI_TILE_M, EPI_TILE_N, STAGE)
        sC = storage.sC.get_tensor(
            c_smem_layout_staged.outer, swizzle=c_smem_layout_staged.inner
        )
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
        # (bidx, bidy, bidz, valid, mn_limit[, mcast group])
        info_layout = cute.make_layout(
            (self.info_fields, self.num_tile_stage), stride=(1, self.info_fields)
        )
        sInfo = storage.sInfo.get_tensor(info_layout)

        #
        # Compute multicast mask for A/B buffer full
        #
        b_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(self.is_b_mcast):
            b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
            )
            sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
                cluster_layout_sfb_vmnk, block_in_cluster_coord_sfb_vmnk, mcast_mode=1
            )

        #
        # Local_tile partition global tensors
        #
        # (bM, bK, loopM, loopK, loopL)
        gA_mkl = cute.local_tile(
            mA_mkl,
            cute.slice_(self.cta_tile_shape_mnk, (None, 0, None)),
            (None, None, None),
        )
        # (bN, bK, loopN, loopK, loopL)
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )

        # (bM, bK, RestM, RestK, RestL)
        gSFA_mkl = cute.local_tile(
            mSFA_mkl,
            cute.slice_(self.cta_tile_shape_mnk_sfa, (None, 0, None)),
            (None, None, None),
        )

        # (bN, bK, RestN, RestK, RestL)
        gSFB_nkl = cute.local_tile(
            mSFB_nkl,
            cute.slice_(self.mma_tiler_sfb, (0, None, None)),
            (None, None, None),
        )

        gToken_ml = cute.local_tile(
            token_id_mapping_tensor,
            cute.slice_(self.cta_tile_shape_mnk, (None, 0, 0)),
            (None,),
        )

        # (bM, bN, loopM, loopN, loopL)
        gC_mnl = cute.local_tile(
            mC_mnl, cute.slice_(self.mma_tiler_c, (None, None, 0)), (None, None, None)
        )
        k_tile_cnt = cutlass.Int32(cute.size(gA_mkl, mode=[3]))

        #
        # Partition global tensor for TiledMMA_A/B/C
        #
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
        # (MMA, MMA_N, MMA_K, loopN, loopK, loopL)
        tCgB = thr_mma.partition_B(gB_nkl)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        # (MMA, MMA_M, MMA_N, loopM, loopN, loopL)
        tCgC = thr_mma.partition_C(gC_mnl)

        #
        # Partition global/shared tensor for TMA load B
        #
        # TMA load B partition_S/D
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        # ((atom_v, rest_v), STAGE)
        # ((atom_v, rest_v), loopM, loopK, loopL)
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )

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

        #
        # Cluster wait before tensor memory alloc
        #
        if cute.size(self.cluster_shape_mn) > 1:
            cute.arch.cluster_wait()
        else:
            self.cta_sync_barrier.arrive_and_wait()

        griddepcontrol_wait()

        if cutlass.const_expr(self.pusher is not None):
            # persistent CTA index (the scheduler's linear start) is bidz
            if bidz < self.pusher.num_ctas:
                # wait_epoch is the pusher's workspace (its epoch word is at 0)
                self.pusher.run(
                    push_peers,
                    push_rank,
                    wait_epoch,
                    bidz,
                    storage.sB.data_ptr().toint(),
                    storage.push_mbar.data_ptr().toint(),
                )

        #
        # Specialized Schedule Warp
        #
        if warp_idx == self.sched_warp_id:
            #
            # Persistent tile scheduling loop
            #
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            # First tile
            work_tile = tile_sched.initial_work_tile_info()

            tile_info_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_tile_stage
            )

            num_non_exiting_tiles_value = num_non_exiting_tiles[0]
            wait_target = cutlass.Int32(0)
            if cutlass.const_expr(self.stream_group > 0):
                wait_target = ptx.ld_volatile_b32(wait_epoch) + 1
            wait_mark = cutlass.Int32(0)

            if cutlass.const_expr(self.pusher is not None):
                work_tile = self._claim_tile(tile_sched, tile_ctr)
            is_continue = cutlass.Boolean(1)
            while work_tile.is_valid_tile and is_continue:
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_m = cur_tile_coord[0] // cute.size(
                    tiled_mma.thr_id.shape
                )
                lead_m = mma_tile_coord_m
                if cutlass.const_expr(self.mcast_tiles):
                    lead_m = mma_tile_coord_m - mma_tile_coord_m % self.mcast_tiles
                if lead_m < num_non_exiting_tiles_value:
                    if cutlass.const_expr(self.stream_group > 0):
                        wait_mark = self._stream_wait(
                            tile_idx_to_expert_idx[mma_tile_coord_m],
                            wait_mark,
                            wait_flags,
                            wait_cnt,
                            wait_target,
                        )
                    tile_info_pipeline.producer_acquire(tile_info_producer_state)
                    cur_tile_coord = work_tile.tile_idx
                    last_m = num_non_exiting_tiles_value - 1
                    src_m = mma_tile_coord_m
                    if cutlass.const_expr(self.mcast_tiles):
                        src_m = cutlass.min(mma_tile_coord_m, last_m)
                    expert_idx = tile_idx_to_expert_idx[src_m]
                    mn_limit = tile_idx_to_mn_limit[src_m]
                    # cluster ranks whose tiles share this tile's expert
                    group = cutlass.Int32(0)
                    if cutlass.const_expr(self.mcast_tiles):
                        if mma_tile_coord_m > last_m:
                            mn_limit = cutlass.Int32(0)
                        for j in cutlass.range_constexpr(self.mcast_tiles):
                            e_j = tile_idx_to_expert_idx[
                                cutlass.min(lead_m + j, last_m)
                            ]
                            if e_j == expert_idx:
                                group = group + (1 << j)
                    with cute.arch.elect_one():
                        if cutlass.const_expr(self.mcast_tiles):
                            sInfo[(5, tile_info_producer_state.index)] = group
                        sInfo[(0, tile_info_producer_state.index)] = cur_tile_coord[0]
                        sInfo[(1, tile_info_producer_state.index)] = cur_tile_coord[1]
                        sInfo[(2, tile_info_producer_state.index)] = expert_idx
                        sInfo[(3, tile_info_producer_state.index)] = cutlass.Int32(
                            work_tile.is_valid_tile
                        )
                        sInfo[(4, tile_info_producer_state.index)] = mn_limit
                        # fence view async shared
                    cute.arch.fence_proxy(
                        "async.shared",
                        space="cta",
                    )

                    self.sched_sync_barrier.arrive_and_wait()
                    tile_info_pipeline.producer_commit(tile_info_producer_state)
                    tile_info_producer_state.advance()
                else:
                    is_continue = cutlass.Boolean(0)

                if cutlass.const_expr(self.pusher is not None):
                    work_tile = self._claim_tile(tile_sched, tile_ctr)
                else:
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()

            tile_info_pipeline.producer_acquire(tile_info_producer_state)
            with cute.arch.elect_one():
                sInfo[(0, tile_info_producer_state.index)] = work_tile.tile_idx[0]
                sInfo[(1, tile_info_producer_state.index)] = work_tile.tile_idx[1]
                sInfo[(2, tile_info_producer_state.index)] = -1
                sInfo[(3, tile_info_producer_state.index)] = cutlass.Int32(0)
                sInfo[(4, tile_info_producer_state.index)] = -1
                if cutlass.const_expr(self.mcast_tiles):
                    sInfo[(5, tile_info_producer_state.index)] = cutlass.Int32(0)
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            self.sched_sync_barrier.arrive_and_wait()
            tile_info_pipeline.producer_commit(tile_info_producer_state)
            tile_info_producer_state.advance()
            tile_info_pipeline.producer_tail(tile_info_producer_state)

        if cutlass.const_expr(self.sfa_warp):
            if warp_idx == self.sfa_warp_id:
                self._sfa_producer(
                    tile_info_pipeline,
                    sInfo,
                    a_pipeline,
                    sSFA,
                    token_id_mapping_tensor,
                    mSFA_mkl,
                )

        #
        # Specialized LDGSTS A/SFA warps (warps 4-7)
        # These warps use LDGSTS instructions to load A and SFA from global to shared
        # memory
        # with gather/permutation capability enabled by token_id_mapping
        #
        if (
            warp_idx <= self.ldgsts_a_warp_id[-1]
            and warp_idx >= self.ldgsts_a_warp_id[0]
        ):
            #
            # Setup LDGSTS copy atoms for A and SFA
            # A: 8x LDGSTS.128 per thread with swizzle_128B for A matrix.
            # Each copy contains 32 FP4 elements.
            # SFA: one LDGSTS.32 per scale-factor atom in the MMA K tile
            # (4 atoms for NVFP4).
            #
            a_atom_copy = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(cache_mode=cpasync.LoadCacheMode.GLOBAL),
                mA_mkl.element_type,
                num_bits_per_copy=128,
            )
            a_thread_layout = cute.make_layout((16, 8), stride=(8, 1))
            a_value_layout = cute.make_layout(
                (1, self.a_elements_per_ldgsts),
                stride=(self.a_elements_per_ldgsts, 1),
            )
            a_tiled_copy = cute.make_tiled_copy_tv(
                a_atom_copy,
                a_thread_layout,
                a_value_layout,
            )

            sfa_atom_copy = cute.make_copy_atom(
                cute.nvgpu.cpasync.CopyG2SOp(),
                mSFA_mkl.element_type,
                num_bits_per_copy=32,
            )
            tidx_in_warpgroup = tidx % 128

            sA_tiled = cute.make_tensor(
                sA.iterator,
                layout=cute.make_layout(
                    (
                        self.cta_tile_shape_mnk[0],
                        self.cta_tile_shape_mnk[2],
                        self.num_ab_stage,
                    ),
                    stride=(
                        self.cta_tile_shape_mnk[2],
                        1,
                        self.cta_tile_shape_mnk[0] * self.cta_tile_shape_mnk[2],
                    ),
                ),
            )
            a_thr_copy = a_tiled_copy.get_slice(tidx_in_warpgroup)
            tAsA_tiled = a_thr_copy.partition_D(sA_tiled)

            a_token_offset_tensor = cute.make_rmem_tensor(
                cute.make_layout((8,)),
                cutlass.Int32,
            )
            a_predicate_tensor = cute.make_rmem_tensor(
                cute.make_layout((8,)),
                cutlass.Boolean,
            )
            sfa_token_offset_tensor = cute.make_rmem_tensor(
                cute.make_layout((1,)),
                cutlass.Int32,
            )
            sfa_predicate_tensor = cute.make_rmem_tensor(
                cute.make_layout((1,)),
                cutlass.Boolean,
            )
            #
            # Persistent tile scheduling loop
            #
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            # First tile
            work_tile = tile_sched.initial_work_tile_info()

            a_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )

            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )

            # Get the first tile info
            tile_info = cute.make_rmem_tensor((5,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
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
                # Load token IDs for gather operation
                # For A matrix: each thread loads 8 token offsets (for 8 LDGSTS.128
                # operations)
                # For SFA matrix: each thread loads 1 token offset.
                gToken_ml_tile = gToken_ml[(None, tile_info[0])]
                for i in range(8):
                    token_ml_tile_offset = (tidx_in_warpgroup // 8) + i * 16
                    a_token_offset_tensor[i] = gToken_ml_tile[token_ml_tile_offset]
                    a_predicate_tensor[i] = (
                        cutlass.Boolean(1)
                        if tile_info[0] * self.cta_tile_shape_mnk[0]
                        + token_ml_tile_offset
                        < tile_info[4]
                        else cutlass.Boolean(0)
                    )
                    a_token_offset_tensor[i] = (
                        a_token_offset_tensor[i] // self.topk
                        if tile_info[0] * self.cta_tile_shape_mnk[0]
                        + token_ml_tile_offset
                        < tile_info[4]
                        else 0
                    )

                token_ml_tile_offset = (
                    8 * (tidx_in_warpgroup // 32)
                    + 32 * ((tidx_in_warpgroup % 32) // 8)
                    + (tidx_in_warpgroup % 8)
                )
                sfa_token_offset_tensor[0] = (
                    gToken_ml_tile[token_ml_tile_offset] // self.topk
                )
                sfa_predicate_tensor[0] = (
                    cutlass.Boolean(1)
                    if tile_info[0] * self.cta_tile_shape_mnk[0] + token_ml_tile_offset
                    < tile_info[4]
                    else cutlass.Boolean(0)
                )
                relative_sfa_token_offset = sfa_token_offset_tensor[0]

                tAgA = gA_mkl[(None, None, 0, None, 0)]
                A_gmem_thread_offset = cute.assume(
                    (tidx_in_warpgroup % 8) * self.a_elements_per_ldgsts,
                    divby=self.a_elements_per_ldgsts,
                )
                tAgSFA = gSFA_mkl[(relative_sfa_token_offset, None, 0, None, 0)]

                tAsSFA = sSFA[
                    (
                        (
                            (
                                (
                                    8 * (tidx_in_warpgroup // 32)
                                    + (tidx_in_warpgroup % 8),
                                    (tidx_in_warpgroup % 32) // 8,
                                ),
                                None,
                            ),
                            None,
                        ),
                        None,
                        None,
                        None,
                    )
                ]

                # Peek (try_wait) SCALE buffer empty
                a_producer_state.reset_count()
                peek_a_empty_status = cutlass.Boolean(1)
                if a_producer_state.count < k_tile_cnt:
                    peek_a_empty_status = a_pipeline.producer_try_acquire(
                        a_producer_state
                    )

                #
                # Load A and SFA with LDGSTS and gather/permutation
                # Each K-tile iteration loads one K-tile of A and SFA from GMEM to SMEM
                # using LDGSTS instructions with token-based gather addressing
                #
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):  # noqa: B007
                    # Conditionally wait for AB buffer empty
                    a_pipeline.producer_acquire(a_producer_state, peek_a_empty_status)

                    tAgA_ktile = tAgA[(None, None, a_producer_state.count)]
                    tAsA_ktile = tAsA_tiled[(None, None, None, a_producer_state.index)]

                    tAgSFA_ktile = tAgSFA[(None, a_producer_state.count)]
                    tAsSFA_ktile = tAsSFA[
                        (
                            None,
                            None,
                            None,
                            None,
                            a_producer_state.index,
                        )
                    ]

                    for i in range(8):
                        #
                        # Load A matrix: 8x LDGSTS.128 per thread with swizzle_128B
                        # Each LDGSTS.128 loads a_elements_per_ldgsts values.
                        # Global memory address is computed using token offset for
                        # gather operation
                        # Predicate mask guards against invalid token IDs (padding
                        # tokens marked as -1)
                        #
                        A_gmem_slice_offset = A_gmem_thread_offset + cute.assume(
                            a_token_offset_tensor[i] * tAgA_ktile.layout[0].stride,
                            divby=self.a_elements_per_ldgsts,
                        )
                        A_gmem_slice_offset = cute.assume(
                            A_gmem_slice_offset,
                            divby=self.a_elements_per_ldgsts,
                        )
                        tAgA_slice_ptr = tAgA_ktile.iterator + A_gmem_slice_offset
                        tAgA_slice = cute.make_tensor(
                            tAgA_slice_ptr,
                            layout=cute.make_layout((self.a_elements_per_ldgsts,)),
                        )

                        tAsA_slice = cute.make_tensor(
                            tAsA_ktile[(None, i, None)].iterator,
                            layout=cute.make_layout((self.a_elements_per_ldgsts,)),
                        )
                        a_predicate_slice = cute.make_rmem_tensor(
                            cute.make_layout((1,)), cutlass.Boolean
                        )
                        # Row validity does not guard a partial final K tile.
                        a_predicate_slice[0] = a_predicate_tensor[i] & (
                            a_producer_state.count * self.cta_tile_shape_mnk[2]
                            + A_gmem_thread_offset
                            < cute.size(mA_mkl, mode=[1])
                        )

                        cute.copy_atom_call(
                            a_atom_copy, tAgA_slice, tAsA_slice, pred=a_predicate_slice
                        )

                    for i in range(0 if self.sfa_warp else self.sfa_copies_per_thread):
                        #
                        # Load SFA: 4x LDGSTS.32 per thread with 512-element block
                        # swizzling
                        # Each LDGSTS.32 loads 4 scale factor elements (32 bits) from
                        # GMEM to SMEM
                        # Uses same token offset as A matrix for consistent gather
                        # operation
                        #
                        swizzled_iterator = (tidx_in_warpgroup % 32) // 8 ^ i
                        tAgSFA_slice_ptr = tAgSFA_ktile.iterator + 4 * swizzled_iterator
                        tAgSFA_slice = cute.make_tensor(
                            tAgSFA_slice_ptr, layout=cute.make_layout((4,))
                        )

                        tAsSFA_slice_ptr = (
                            tAsSFA_ktile.iterator + 512 * swizzled_iterator
                        )
                        tAsSFA_slice = cute.make_tensor(
                            tAsSFA_slice_ptr, cute.make_layout((4,))
                        )

                        sfa_tail_predicate = cute.make_rmem_tensor(
                            cute.make_layout((1,)), cutlass.Boolean
                        )
                        sfa_tail_predicate[0] = sfa_predicate_tensor[0] & (
                            a_producer_state.count * self.cta_tile_shape_mnk_sfa[2]
                            + 4 * swizzled_iterator
                            < cute.size(mSFA_mkl, mode=[1])
                        )
                        cute.copy_atom_call(
                            sfa_atom_copy,
                            tAgSFA_slice,
                            tAsSFA_slice,
                            pred=sfa_tail_predicate,
                        )

                    a_pipeline.producer_commit(a_producer_state)

                    # Peek (try_wait) A buffer empty for k_tile = prefetch_k_tile_cnt +
                    # k_tile + 1
                    a_producer_state.advance()
                    peek_a_empty_status = cutlass.Boolean(1)
                    if a_producer_state.count < k_tile_cnt:
                        peek_a_empty_status = a_pipeline.producer_try_acquire(
                            a_producer_state
                        )

                #
                # Advance to next tile
                #
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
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
            # Wait A pipeline buffer empty
            #
            a_pipeline.producer_tail(a_producer_state)

        #
        # Specialized TMA B/SFB load warp (warp 9)
        # This warp uses TMA instructions to load B and SFB from global to shared memory
        # with multicast support to reduce L2 memory traffic
        #
        if warp_idx == self.tma_b_warp_id:
            #
            # Persistent tile scheduling loop
            #
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            # First tile
            work_tile = tile_sched.initial_work_tile_info()

            b_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )

            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )

            # Get the first tile info
            tile_info = cute.make_rmem_tensor((5,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
            tile_info[1] = sInfo[(1, tile_info_consumer_state.index)]
            tile_info[2] = sInfo[(2, tile_info_consumer_state.index)]
            tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
            if cutlass.const_expr(self.mcast_tiles):
                tile_info[4] = sInfo[(5, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            if cutlass.const_expr(self.mcast_tiles):
                # every slice of a stage: (smem, gmem) as cluster rank i
                slices_b = [
                    cpasync.tma_partition(
                        tma_atom_b,
                        i,
                        b_cta_layout,
                        cute.group_modes(sB, 0, 3),
                        cute.group_modes(tCgB, 0, 3),
                    )
                    for i in range(self.mcast_tiles)
                ]
                slices_sfb = [
                    tuple(
                        cute.filter_zeros(t)
                        for t in cpasync.tma_partition(
                            tma_atom_sfb,
                            i,
                            sfb_cta_layout,
                            cute.group_modes(sSFB, 0, 3),
                            cute.group_modes(tCgSFB, 0, 3),
                        )
                    )
                    for i in range(self.mcast_tiles)
                ]
                my_rank = block_in_cluster_coord_vmnk[1]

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
                tBgB_slice = tBgB[
                    (None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])
                ]

                slice_n = mma_tile_coord_mnl[1]
                # ((atom_v, rest_v), RestK)
                tBgSFB_slice = tBgSFB[(None, slice_n, None, mma_tile_coord_mnl[2])]

                if cutlass.const_expr(self.mcast_tiles):
                    slices_gb = [
                        g[(None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])]
                        for _, g in slices_b
                    ]
                    slices_gsfb = [
                        g[(None, slice_n, None, mma_tile_coord_mnl[2])]
                        for _, g in slices_sfb
                    ]
                    # the group's members issue its slices round-robin
                    group_lo = cutlass.Int32(0)
                    group_size = cutlass.Int32(0)
                    for j in cutlass.range_constexpr(self.mcast_tiles - 1, -1, -1):
                        if (tile_info[4] >> j) % 2 == 1:
                            group_lo = cutlass.Int32(j)
                            group_size = group_size + 1
                    group_mask = cutlass.Int16(tile_info[4])
                    my_slot = my_rank - group_lo

                # Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt
                b_producer_state.reset_count()
                peek_ab_empty_status = cutlass.Boolean(1)
                if b_producer_state.count < k_tile_cnt:
                    peek_ab_empty_status = b_pipeline.producer_try_acquire(
                        b_producer_state
                    )
                #
                # Tma load loop
                #
                for k_tile in cutlass.range(0, k_tile_cnt, 1, unroll=1):  # noqa: B007
                    # Conditionally wait for B buffer empty
                    b_pipeline.producer_acquire(b_producer_state, peek_ab_empty_status)

                    tBgB_k = tBgB_slice[(None, b_producer_state.count)]
                    tBgSFB_k = tBgSFB_slice[(None, b_producer_state.count)]
                    tBsB_pipe = tBsB[(None, b_producer_state.index)]
                    tBsSFB_pipe = tBsSFB[(None, b_producer_state.index)]

                    tma_bar = b_pipeline.producer_get_barrier(b_producer_state)
                    b_policy = (
                        cutlass.Int64(L2_EVICT_FIRST)
                        if cutlass.const_expr(self.evict_first_b)
                        else None
                    )

                    if cutlass.const_expr(self.mcast_tiles):
                        for i in cutlass.range_constexpr(self.mcast_tiles):
                            if i % group_size == my_slot:
                                cute.copy(
                                    tma_atom_b,
                                    slices_gb[i][(None, b_producer_state.count)],
                                    slices_b[i][0][(None, b_producer_state.index)],
                                    tma_bar_ptr=tma_bar,
                                    mcast_mask=group_mask,
                                    cache_policy=b_policy,
                                )
                                cute.copy(
                                    tma_atom_sfb,
                                    slices_gsfb[i][(None, b_producer_state.count)],
                                    slices_sfb[i][0][(None, b_producer_state.index)],
                                    tma_bar_ptr=tma_bar,
                                    mcast_mask=group_mask,
                                    cache_policy=b_policy,
                                )
                    else:
                        # TMA load B
                        cute.copy(
                            tma_atom_b,
                            tBgB_k,
                            tBsB_pipe,
                            tma_bar_ptr=tma_bar,
                            mcast_mask=b_full_mcast_mask,
                            cache_policy=b_policy,
                        )

                        # TMA load SFB
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB_k,
                            tBsSFB_pipe,
                            tma_bar_ptr=tma_bar,
                            mcast_mask=sfb_full_mcast_mask,
                            cache_policy=b_policy,
                        )

                    # Peek (try_wait) AB buffer empty for k_tile = prefetch_k_tile_cnt +
                    # k_tile + 1
                    b_producer_state.advance()
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if b_producer_state.count < k_tile_cnt:
                        peek_ab_empty_status = b_pipeline.producer_try_acquire(
                            b_producer_state
                        )

                #
                # Advance to next tile
                #
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
                tile_info[1] = sInfo[(1, tile_info_consumer_state.index)]
                tile_info[2] = sInfo[(2, tile_info_consumer_state.index)]
                tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
                if cutlass.const_expr(self.mcast_tiles):
                    tile_info[4] = sInfo[(5, tile_info_consumer_state.index)]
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

            #
            # Persistent tile scheduling loop
            #
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            a_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )

            b_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )

            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )

            # Get the first tile info from pipeline (scheduler has filtered out tiles >=
            # num_non_exiting_tiles)
            tile_info = cute.make_rmem_tensor((4,), cutlass.Int32)
            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
            tile_info[1] = sInfo[(1, tile_info_consumer_state.index)]
            tile_info[2] = sInfo[(2, tile_info_consumer_state.index)]
            tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            while is_valid_tile:
                # Peek (try_wait) AB buffer full for k_tile = 0
                a_consumer_state.reset_count()
                peek_a_full_status = cutlass.Boolean(1)
                if a_consumer_state.count < k_tile_cnt:
                    peek_a_full_status = a_pipeline.consumer_try_wait(a_consumer_state)

                b_consumer_state.reset_count()
                peek_b_full_status = cutlass.Boolean(1)
                if b_consumer_state.count < k_tile_cnt:
                    peek_b_full_status = b_pipeline.consumer_try_wait(b_consumer_state)

                # Accumulator stage index of the overlapped buffers
                acc_stage_index = acc_producer_state.phase ^ 1

                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]
                #
                # Wait for accumulator buffer empty
                #
                acc_pipeline.producer_acquire(acc_producer_state)
                #
                # Mma mainloop
                #

                #
                # Reset the ACCUMULATE field for each tile
                #
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                for k_tile in cutlass.range(k_tile_cnt):  # noqa: B007
                    # Set tensor memory buffer for current tile
                    # (MMA, MMA_M, MMA_N)

                    # Conditionally wait for AB buffer full
                    a_pipeline.consumer_wait(a_consumer_state, peek_a_full_status)
                    b_pipeline.consumer_wait(b_consumer_state, peek_b_full_status)

                    #  Copy SFA/SFB from smem to tmem
                    s2t_stage_coord = (
                        None,
                        None,
                        None,
                        None,
                        b_consumer_state.index,
                    )
                    tCsSFA_compact_s2t_staged = tCsSFA_compact_s2t[s2t_stage_coord]
                    tCsSFB_compact_s2t_staged = tCsSFB_compact_s2t[s2t_stage_coord]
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
                            b_consumer_state.index,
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
                            tCrB[kblock_coord],
                            tCtAcc,
                        )
                        # Enable accumulate on tCtAcc after first kblock
                        tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                    # Async arrive AB buffer empty
                    a_pipeline.consumer_release(a_consumer_state)
                    b_pipeline.consumer_release(b_consumer_state)

                    # Peek (try_wait) AB buffer full for k_tile = k_tile + 1
                    a_consumer_state.advance()
                    peek_a_full_status = cutlass.Boolean(1)
                    if a_consumer_state.count < k_tile_cnt:
                        peek_a_full_status = a_pipeline.consumer_try_wait(
                            a_consumer_state
                        )

                    b_consumer_state.advance()
                    peek_b_full_status = cutlass.Boolean(1)
                    if b_consumer_state.count < k_tile_cnt:
                        peek_b_full_status = b_pipeline.consumer_try_wait(
                            b_consumer_state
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
        # Specialized epilogue warps
        #
        if warp_idx <= self.epilog_warp_id[-1]:
            #
            # Alloc tensor memory buffer
            #
            tmem.allocate(self.num_tmem_alloc_cols)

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
                tTR_rAcc_up,
                tTR_rAcc_gate,
            ) = self.epilog_tmem_copy_and_partition(
                epi_tidx, tCtAcc_base, tCgC, epi_tile
            )

            tTR_rC = cute.make_rmem_tensor(tTR_rAcc_up.shape, self.c_dtype)
            tiled_copy_r2s, tRS_rC, tRS_sC = self.epilog_smem_copy_and_partition(
                tiled_copy_t2r, tTR_rC, epi_tidx, sC
            )
            (
                tma_atom_c,
                bSG_sC,
                bSG_gC_partitioned,
            ) = self.epilog_gmem_copy_and_partition(
                epi_tidx, tma_atom_c, tCgC, epi_tile, sC
            )

            norm_const = norm_const_tensor[0]
            # (EPI_TILE_M, EPI_TILE_N, RestM, RestN, RestL)
            gSFC_mnl = cute.local_tile(mSFC_mnl, epi_tile, (None, None, None))

            thr_copy_t2r = tiled_copy_t2r.get_slice(tidx)
            # (T2R, T2R_M, T2R_N, RestM, RestN, RestL)
            tCgSFC_mnl = thr_copy_t2r.partition_D(gSFC_mnl)
            tCgSFC_mnl = cute.filter_zeros(tCgSFC_mnl)
            # (T2R, T2R_M, T2R_N)
            tCrSFC = cute.make_rmem_tensor(
                tCgSFC_mnl[(None, None, None, 0, 0, 0)].layout,
                self.sf_dtype,
            )
            tCrSFC_pvscale = cute.make_rmem_tensor_like(tCrSFC, cutlass.Float32)

            #
            # Persistent tile scheduling loop
            #
            tile_sched = utils.StaticPersistentTileScheduler.create(
                tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work_tile = tile_sched.initial_work_tile_info()

            acc_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_acc_stage
            )

            # Threads/warps participating in tma store pipeline
            c_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread,
                32 * len(self.epilog_warp_id),
            )
            c_pipeline = pipeline.PipelineTmaStore.create(
                num_stages=self.num_c_stage,
                producer_group=c_producer_group,
            )

            tile_info_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_tile_stage
            )

            # Get the first tile info
            tile_info = cute.make_rmem_tensor((5,), cutlass.Int32)

            tile_info_pipeline.consumer_wait(tile_info_consumer_state)
            tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
            tile_info[1] = sInfo[(1, tile_info_consumer_state.index)]
            tile_info[2] = sInfo[(2, tile_info_consumer_state.index)]
            tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
            is_valid_tile = tile_info[3] == 1
            cute.arch.fence_proxy(
                "async.shared",
                space="cta",
            )
            tile_info_pipeline.consumer_release(tile_info_consumer_state)
            tile_info_consumer_state.advance()

            num_prev_subtiles = cutlass.Int32(0)
            while is_valid_tile:
                mma_tile_coord_mnl = (
                    tile_info[0] // cute.size(tiled_mma.thr_id.shape),
                    tile_info[1],
                    tile_info[2],
                )
                #
                # Get alpha for current group
                #

                expert_idx = mma_tile_coord_mnl[2]
                alpha_val = alpha[expert_idx]

                #
                # Slice to per mma tile index
                #
                # ((ATOM_V, REST_V), EPI_M, EPI_N)
                bSG_gC = bSG_gC_partitioned[
                    (
                        None,
                        None,
                        None,
                        mma_tile_coord_mnl[0],
                        mma_tile_coord_mnl[1],
                        0,
                    )
                ]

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

                # (T2R, T2R_M, T2R_N, RestM, RestN)
                tCgSFC_mn = tCgSFC_mnl[
                    (
                        None,
                        None,
                        None,
                        None,
                        None,
                        0,
                    )
                ]

                #
                # Wait for accumulator buffer full
                #
                acc_pipeline.consumer_wait(acc_consumer_state)

                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))
                bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))

                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])

                for subtile_idx in cutlass.range(0, subtile_cnt, 2):
                    real_subtile_idx = subtile_idx // 2
                    if reverse_subtile:
                        real_subtile_idx = (
                            self.cta_tile_shape_mnk[1] // self.epi_tile_n_required
                            - 1
                            - real_subtile_idx
                        )
                    #
                    # Load accumulator from tensor memory buffer to register
                    #
                    tTR_tAcc_mn_up = tTR_tAcc[(None, None, None, real_subtile_idx * 2)]
                    tTR_tAcc_mn_gate = tTR_tAcc[
                        (None, None, None, real_subtile_idx * 2 + 1)
                    ]
                    cute.copy(tiled_copy_t2r, tTR_tAcc_mn_up, tTR_rAcc_up)
                    cute.copy(tiled_copy_t2r, tTR_tAcc_mn_gate, tTR_rAcc_gate)

                    #
                    # Async arrive accumulator buffer empty once past the
                    # overlap, counted in read order: the first subtile pairs
                    # read hold the overlap in both read orders.
                    #
                    if subtile_idx // 2 == self.iter_acc_early_release_in_epilogue:
                        # Fence for TMEM load
                        cute.arch.fence_view_async_tmem_load()
                        acc_pipeline.consumer_release(acc_consumer_state)
                        acc_consumer_state.advance()

                    acc_vec_up = tTR_rAcc_up.load()
                    acc_vec_gate = tTR_rAcc_gate.load()

                    #
                    # SwiGLU, with the OAI variant parameters specializing the
                    # same formula:
                    # gate * sigmoid(swiglu_alpha * gate) * (up + swiglu_beta).
                    #
                    tCompute = cute.make_rmem_tensor(acc_vec_gate.shape, self.acc_dtype)
                    swiglu_alpha = cutlass.Float32(DEFAULT_SWIGLU_ALPHA)
                    swiglu_beta = cutlass.Float32(DEFAULT_SWIGLU_BETA)
                    swiglu_limit = cutlass.Float32(DEFAULT_SWIGLU_LIMIT)
                    LOG2_E = cutlass.Float32(1.4426950408889634)
                    for i in cutlass.range_constexpr(0, cute.size(tTR_rAcc_up), 2):
                        acc_vec_up_alpha = cute.arch.mul_packed_f32x2(
                            (acc_vec_up[i], acc_vec_up[i + 1]),
                            (
                                cutlass.Float32(alpha_val),
                                cutlass.Float32(alpha_val),
                            ),
                        )
                        acc_vec_gate_alpha = cute.arch.mul_packed_f32x2(
                            (acc_vec_gate[i], acc_vec_gate[i + 1]),
                            (
                                cutlass.Float32(alpha_val),
                                cutlass.Float32(alpha_val),
                            ),
                        )
                        gate_clamped = (
                            fmin(acc_vec_gate_alpha[0], swiglu_limit, nan=True),
                            fmin(acc_vec_gate_alpha[1], swiglu_limit, nan=True),
                        )
                        up_clamped = (
                            -fmin(
                                -fmin(acc_vec_up_alpha[0], swiglu_limit, nan=True),
                                swiglu_limit,
                                nan=True,
                            ),
                            -fmin(
                                -fmin(acc_vec_up_alpha[1], swiglu_limit, nan=True),
                                swiglu_limit,
                                nan=True,
                            ),
                        )
                        gate_sigmoid_log2e = cute.arch.mul_packed_f32x2(
                            gate_clamped,
                            (
                                -(swiglu_alpha * LOG2_E),
                                -(swiglu_alpha * LOG2_E),
                            ),
                        )
                        (
                            tCompute[i],
                            tCompute[i + 1],
                        ) = cute.arch.add_packed_f32x2(
                            (
                                cute.math.exp2(gate_sigmoid_log2e[0], fastmath=True),
                                cute.math.exp2(gate_sigmoid_log2e[1], fastmath=True),
                            ),
                            (1.0, 1.0),
                        )
                        tCompute[i] = cute.arch.rcp_approx(tCompute[i])
                        tCompute[i + 1] = cute.arch.rcp_approx(tCompute[i + 1])
                        (
                            tCompute[i],
                            tCompute[i + 1],
                        ) = cute.arch.mul_packed_f32x2(
                            (tCompute[i], tCompute[i + 1]),
                            gate_clamped,
                        )
                        up_biased = cute.arch.add_packed_f32x2(
                            up_clamped,
                            (
                                swiglu_beta,
                                swiglu_beta,
                            ),
                        )
                        (
                            tCompute[i],
                            tCompute[i + 1],
                        ) = cute.arch.mul_packed_f32x2(
                            (tCompute[i], tCompute[i + 1]),
                            (
                                up_biased[0],
                                up_biased[1],
                            ),
                        )

                    #
                    # Quantization path for Float4E2M1FN output:
                    # 1. Compute per-vector absolute max from SwiGLU result
                    # 2. Generate scale factor C (SFC) based on max values
                    # 3. Store SFC to global memory
                    # 4. Quantize output by scaling with reciprocal of SFC
                    #
                    # Assume subtile partitioned always happens on n dimension
                    sfc_subtile_idx_mn = (
                        tile_info[0] * self.epi_tile_cnt[0],
                        tile_info[1] * self.epi_tile_cnt[1] + real_subtile_idx,
                    )
                    tCgSFC = tCgSFC_mn[
                        (
                            None,
                            None,
                            None,
                            *sfc_subtile_idx_mn,
                        )
                    ]

                    #
                    # Get absolute max across a vector and Compute SFC
                    #
                    tTR_rAcc_frg = cute.logical_divide(
                        tCompute, cute.make_layout(self.sf_vec_size)
                    )
                    acc_frg = tTR_rAcc_frg.load()

                    # Apply element-wise absolute value using math.absf (supports
                    # vectors)
                    abs_acc_frg_ir = math.absf(acc_frg.ir_value())
                    abs_acc_frg = type(acc_frg)(
                        abs_acc_frg_ir, acc_frg.shape, acc_frg.dtype
                    )

                    for vi in cutlass.range_constexpr(abs_acc_frg.shape[1]):
                        tCrSFC_pvscale[vi] = abs_acc_frg[None, vi].reduce(
                            cute.ReductionOp.MAX,
                            cutlass.Float32(0.0),
                            0,  # Use 0.0 as init for abs values
                        )
                    for vi in cutlass.range_constexpr(0, abs_acc_frg.shape[1], 2):
                        tCrSFC_pvscale[vi], tCrSFC_pvscale[vi + 1] = (
                            cute.arch.mul_packed_f32x2(
                                (tCrSFC_pvscale[vi], tCrSFC_pvscale[vi + 1]),
                                (FP4_RCP_MAX, FP4_RCP_MAX),
                            )
                        )
                        tCrSFC_pvscale[vi], tCrSFC_pvscale[vi + 1] = (
                            cute.arch.mul_packed_f32x2(
                                (tCrSFC_pvscale[vi], tCrSFC_pvscale[vi + 1]),
                                (norm_const, norm_const),
                            )
                        )

                    tCrSFC.store(tCrSFC_pvscale.load().to(self.sf_dtype))

                    #
                    # Store SFC to global memory
                    #
                    # TODO: Need to think about predicate on it
                    # if cute.elem_less():
                    cute.autovec_copy(tCrSFC, tCgSFC)

                    #
                    # Compute quantized output values and convert to C type
                    #
                    fp32_max = cutlass.Float32(3.40282346638528859812e38)
                    tCrSFC_qpvscale_up = tCrSFC.load().to(cutlass.Float32)
                    for vi in cutlass.range_constexpr(0, cute.size(tCrSFC), 2):
                        acc_scale = cute.arch.mul_packed_f32x2(
                            (
                                cute.arch.rcp_approx(tCrSFC_qpvscale_up[vi]),
                                cute.arch.rcp_approx(tCrSFC_qpvscale_up[vi + 1]),
                            ),
                            (norm_const, norm_const),
                        )
                        acc_scale_min0 = fmin(acc_scale[0], fp32_max, nan=True)
                        acc_scale_min1 = fmin(acc_scale[1], fp32_max, nan=True)

                        vec0 = tTR_rAcc_frg[None, vi]
                        vec1 = tTR_rAcc_frg[None, vi + 1]
                        for ei in cutlass.range_constexpr(self.sf_vec_size):
                            vec0[ei], vec1[ei] = cute.arch.mul_packed_f32x2(
                                (vec0[ei], vec1[ei]),
                                (acc_scale_min0, acc_scale_min1),
                            )

                    acc_vec = tiled_copy_r2s.retile(tCompute).load()
                    tRS_rC.store(acc_vec.to(self.c_dtype))

                    #
                    # Store C to shared memory
                    #
                    num_prev_subtiles = num_prev_subtiles + 1
                    c_buffer = num_prev_subtiles % self.num_c_stage

                    cute.copy(
                        tiled_copy_r2s,
                        tRS_rC,
                        tRS_sC[(None, None, None, c_buffer)],
                    )
                    # Fence and barrier to make sure shared memory store is visible to
                    # TMA store
                    cute.arch.fence_proxy(
                        "async.shared",
                        space="cta",
                    )
                    self.epilog_sync_barrier.arrive_and_wait()
                    #
                    # TMA store C to global memory
                    #
                    if warp_idx == self.epilog_warp_id[0]:
                        cute.copy(
                            tma_atom_c,
                            bSG_sC[(None, c_buffer)],
                            bSG_gC[(None, real_subtile_idx)],
                        )
                        # Fence and barrier to make sure shared memory store is visible
                        # to TMA store
                        c_pipeline.producer_commit()
                        c_pipeline.producer_acquire()
                    self.epilog_sync_barrier.arrive_and_wait()

                #
                # Advance to next tile
                #
                tile_info_pipeline.consumer_wait(tile_info_consumer_state)
                tile_info[0] = sInfo[(0, tile_info_consumer_state.index)]
                tile_info[1] = sInfo[(1, tile_info_consumer_state.index)]
                tile_info[2] = sInfo[(2, tile_info_consumer_state.index)]
                tile_info[3] = sInfo[(3, tile_info_consumer_state.index)]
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
            #
            # Wait for C store complete
            #
            c_pipeline.producer_tail()

        griddepcontrol_launch_dependents()

    def epilog_tmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        tAcc: cute.Tensor,
        gC_mnl: cute.Tensor,
        epi_tile: cute.Tile,
    ) -> tuple[cute.TiledCopy, cute.Tensor, cute.Tensor, cute.Tensor]:
        """Make tiledCopy for tensor memory load, then use it to partition tensor memory
        (source) and register array (destination).

        :param tidx: The thread index in epilogue warp groups
        :type tidx: cutlass.Int32
        :param tAcc: The accumulator tensor to be copied and partitioned
        :type tAcc: cute.Tensor
        :param gC_mnl: The global tensor C
        :type gC_mnl: cute.Tensor
        :param epi_tile: The epilogue tiler
        :type epi_tile: cute.Tile

        :return: A tuple containing (tiled_copy_t2r, tTR_tAcc, tTR_rAcc_up,
            tTR_rAcc_gate) where:
            - tiled_copy_t2r: The tiled copy operation for tmem to register copy(t2r)
            - tTR_tAcc: The partitioned accumulator tensor
            - tTR_rAcc_up: The partitioned accumulator tensor for acc up
            - tTR_rAcc_gate: The partitioned accumulator tensor for acc gate
        :rtype: Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor, cute.Tensor]
        """
        # Make tiledCopy for tensor memory load
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            self.cta_tile_shape_mnk,
            self.c_layout,
            self.c_dtype,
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
        tTR_rAcc_up = cute.make_rmem_tensor(
            tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
        )
        # (T2R, T2R_M, T2R_N)
        tTR_rAcc_gate = cute.make_rmem_tensor(
            tTR_gC[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
        )
        return tiled_copy_t2r, tTR_tAcc, tTR_rAcc_up, tTR_rAcc_gate

    def epilog_smem_copy_and_partition(
        self,
        tiled_copy_t2r: cute.TiledCopy,
        tTR_rC: cute.Tensor,
        tidx: cutlass.Int32,
        sC: cute.Tensor,
    ) -> tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]:
        """Make tiledCopy for shared memory store, then use it to partition register
        array (source) and shared memory (destination).

        :param tiled_copy_t2r: The tiled copy operation for tmem to register copy(t2r)
        :type tiled_copy_t2r: cute.TiledCopy
        :param tTR_rC: The partitioned accumulator tensor
        :type tTR_rC: cute.Tensor
        :param tidx: The thread index in epilogue warp groups
        :type tidx: cutlass.Int32
        :param sC: The shared memory tensor to be copied and partitioned
        :type sC: cute.Tensor
        :type sepi: cute.Tensor

        :return: A tuple containing (tiled_copy_r2s, tRS_rC, tRS_sC) where:
            - tiled_copy_r2s: The tiled copy operation for register to smem copy(r2s)
            - tRS_rC: The partitioned tensor C (register source)
            - tRS_sC: The partitioned tensor C (smem destination)
        :rtype: Tuple[cute.TiledCopy, cute.Tensor, cute.Tensor]
        """
        copy_atom_r2s = sm100_utils.get_smem_store_op(
            self.c_layout, self.c_dtype, self.acc_dtype, tiled_copy_t2r
        )
        tiled_copy_r2s = cute.make_tiled_copy_D(copy_atom_r2s, tiled_copy_t2r)
        # (R2S, R2S_M, R2S_N, PIPE_D)
        thr_copy_r2s = tiled_copy_r2s.get_slice(tidx)
        tRS_sC = thr_copy_r2s.partition_D(sC)
        # (R2S, R2S_M, R2S_N)
        tRS_rC = tiled_copy_r2s.retile(tTR_rC)
        return tiled_copy_r2s, tRS_rC, tRS_sC

    def epilog_gmem_copy_and_partition(
        self,
        tidx: cutlass.Int32,
        atom: cute.CopyAtom,
        gC_mnl: cute.Tensor,
        epi_tile: cute.Tile,
        sC: cute.Tensor,
    ) -> tuple[cute.CopyAtom, cute.Tensor, cute.Tensor]:
        """Partition shared memory (source) and global memory (destination) for
        the TMA store of C.

        :param tidx: The thread index in epilogue warp groups
        :type tidx: cutlass.Int32
        :param atom: The TMA store atom of C
        :type atom: cute.CopyAtom
        :param gC_mnl: The global tensor C
        :type gC_mnl: cute.Tensor
        :param epi_tile: The epilogue tiler
        :type epi_tile: cute.Tile
        :param sC: The shared memory tensor to be copied and partitioned
        :type sC: cute.Tensor

        :return: A tuple containing (tma_atom_c, bSG_sC, bSG_gC) where:
            - tma_atom_c: The TMA copy atom
            - bSG_sC: The partitioned shared memory tensor C
            - bSG_gC: The partitioned global tensor C
        :rtype: Tuple[cute.CopyAtom, cute.Tensor, cute.Tensor]
        """
        # (EPI_TILE_M, EPI_TILE_N, EPI_M, EPI_N, loopM, loopN, loopL)
        gC_epi = cute.flat_divide(
            gC_mnl[((None, None), 0, 0, None, None, None)], epi_tile
        )
        tma_atom_c = atom
        sC_for_tma_partition = cute.group_modes(sC, 0, 2)
        gC_for_tma_partition = cute.group_modes(gC_epi, 0, 2)
        # ((ATOM_V, REST_V), EPI_M, EPI_N)
        # ((ATOM_V, REST_V), EPI_M, EPI_N, loopM, loopN, loopL)
        bSG_sC, bSG_gC = cpasync.tma_partition(
            tma_atom_c,
            0,
            cute.make_layout(1),
            sC_for_tma_partition,
            gC_for_tma_partition,
        )
        return tma_atom_c, bSG_sC, bSG_gC

    @staticmethod
    def _compute_stages(
        tiled_mma: cute.TiledMma,
        mma_tiler_mnk: tuple[int, int, int],
        a_dtype: type[cutlass.Numeric],
        b_dtype: type[cutlass.Numeric],
        epi_tile: cute.Tile,
        c_dtype: type[cutlass.Numeric],
        c_layout: utils.LayoutEnum,
        sf_dtype: type[cutlass.Numeric],
        sf_vec_size: int,
        num_smem_capacity: int,
        occupancy: int,
    ) -> tuple[int, int, int, int]:
        """Computes the number of stages for A/B/C operands based on heuristics.

        :param tiled_mma: The tiled MMA object defining the core computation.
        :type tiled_mma: cute.TiledMma
        :param mma_tiler_mnk: The shape (M, N, K) of the MMA tiler.
        :type mma_tiler_mnk: tuple[int, int, int]
        :param a_dtype: Data type of operand A.
        :type a_dtype: type[cutlass.Numeric]
        :param b_dtype: Data type of operand B.
        :type b_dtype: type[cutlass.Numeric]
        :param epi_tile: The epilogue tile shape.
        :type epi_tile: cute.Tile
        :param c_dtype: Data type of operand C (output).
        :type c_dtype: type[cutlass.Numeric]
        :param c_layout: Layout of operand C.
        :type c_layout: utils.LayoutEnum
        :param sf_dtype: Data type of scale factor.
        :type sf_dtype: type[cutlass.Numeric]
        :param sf_vec_size: Vector size of scale factor.
        :type sf_vec_size: int
        :param num_smem_capacity: Total available shared memory capacity in bytes.
        :type num_smem_capacity: int
        :param occupancy: Target number of CTAs per SM (occupancy).
        :type occupancy: int

        :return: A tuple containing the computed number of stages for:
                 (ACC stages, A/B operand stages, C stages, tile info stages)
        :rtype: tuple[int, int, int, int]
        """
        # One ACC stage: the N-tile 256 accumulator buffers overlap
        num_acc_stage = 1

        # Default C stages
        num_c_stage = 2

        # Default Tile info stages
        num_tile_stage = 2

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

        c_smem_layout_staged_one = sm100_utils.make_smem_layout_epi(
            c_dtype,
            c_layout,
            epi_tile,
            1,
        )

        ab_bytes_per_stage = (
            cute.size_in_bytes(a_dtype, a_smem_layout_stage_one)
            + cute.size_in_bytes(b_dtype, b_smem_layout_staged_one)
            + cute.size_in_bytes(sf_dtype, sfa_smem_layout_staged_one)
            + cute.size_in_bytes(sf_dtype, sfb_smem_layout_staged_one)
        )
        # 1024B alignment
        mbar_helpers_bytes = 1024
        c_bytes_per_stage = cute.size_in_bytes(c_dtype, c_smem_layout_staged_one)
        c_bytes = c_bytes_per_stage * num_c_stage

        # Calculate A/B stages:
        # Start with total smem per CTA (capacity / occupancy)
        # Subtract reserved bytes and initial C stages bytes
        # Divide remaining by bytes needed per A/B stage
        num_ab_stage = (
            num_smem_capacity // occupancy - (mbar_helpers_bytes + c_bytes)
        ) // ab_bytes_per_stage

        # Refine epilogue stages:
        # Calculate remaining smem after allocating for A/B stages and reserved bytes
        # Add remaining unused smem to epilogue
        num_c_stage += (
            num_smem_capacity
            - occupancy * ab_bytes_per_stage * num_ab_stage
            - occupancy * (mbar_helpers_bytes + c_bytes)
        ) // (occupancy * c_bytes_per_stage)
        return num_acc_stage, num_ab_stage, num_c_stage, num_tile_stage

    @staticmethod
    def _compute_grid(
        c: cute.Tensor,
        cta_tile_shape_mnk: tuple[int, int, int],
        cluster_shape_mn: tuple[int, int],
        max_active_clusters: cutlass.Constexpr,
    ) -> tuple[utils.PersistentTileSchedulerParams, tuple[int, int, int]]:
        """Use persistent tile scheduler to compute the grid size for the output tensor
        C.

        :param c: The output tensor C
        :type c: cute.Tensor
        :param cta_tile_shape_mnk: The shape (M, N, K) of the CTA tile.
        :type cta_tile_shape_mnk: tuple[int, int, int]
        :param cluster_shape_mn: Shape of each cluster in M, N dimensions.
        :type cluster_shape_mn: tuple[int, int]
        :param max_active_clusters: Maximum number of active clusters.
        :type max_active_clusters: cutlass.Constexpr

        :return: A tuple containing:
            - tile_sched_params: Parameters for the persistent tile scheduler.
            - grid: Grid shape for kernel launch.
        :rtype: Tuple[utils.PersistentTileSchedulerParams, tuple[int, int, int]]
        """
        c_shape = cute.slice_(cta_tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        cluster_shape_mnl = (*cluster_shape_mn, 1)

        tile_sched_params = utils.PersistentTileSchedulerParams(
            num_ctas_mnl, cluster_shape_mnl, raster_along_m=False
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            tile_sched_params, max_active_clusters
        )

        return tile_sched_params, grid

    @staticmethod
    def can_implement(
        mma_tiler_mn: tuple[int, int],
        cluster_shape_mn: tuple[int, int],
        m: int,
        n: int,
        k: int,
        l: int,  # noqa: E741
        mcast_tiles: int = 0,
    ) -> bool:
        """Whether the kernel supports this tile, cluster and (m, n, k, l)."""
        if tuple(mma_tiler_mn) != (128, 256) or mcast_tiles not in (0, 2, 4):
            return False
        cluster_m = mcast_tiles if mcast_tiles else 1
        if tuple(cluster_shape_mn) != (cluster_m, 1):
            return False
        # 16 B aligned K-major FP4 rows of A and B
        if k % 32:
            return False
        # The SFC store has no column predicate, so a partial N tile would
        # write past the end of the output row.
        return n % mma_tiler_mn[1] == 0

    @cute.jit
    def wrapper(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        a_sf_ptr: cute.Pointer,
        b_sf_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        c_sf_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        tile_idx_to_group_idx_ptr: cute.Pointer,
        tile_idx_to_mn_limit_ptr: cute.Pointer,
        token_id_mapping_ptr: cute.Pointer,
        num_non_exiting_tiles_ptr: cute.Pointer,
        global_sf_ptr: cute.Pointer,
        orig_m: cutlass.Int64,
        m: cutlass.Int64,
        n: cutlass.Int64,
        k: cutlass.Int64,
        l: cutlass.Int64,  # noqa: E741
        pf_flag: cutlass.Int64,
        pf_epoch: cutlass.Int64,
        wait_flags: cutlass.Int64,
        wait_cnt: cutlass.Int64,
        wait_epoch: cutlass.Int64,
        push_peers: cutlass.Int64,
        push_rank: cutlass.Int32,
        tile_ctr: cutlass.Int64,
        pf_b: cutlass.Int64,
        pf_sfb: cutlass.Int64,
        tile_size: cutlass.Constexpr,
        scaling_vector_size: cutlass.Constexpr,
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
    ):
        scale_k = k // scaling_vector_size
        inter_size = n // self.out_n_factor
        num_tiles = m // tile_size
        a = cute.make_tensor(
            a_ptr, layout=cute.make_ordered_layout((orig_m, k, 1), order=(1, 0, 2))
        )
        a_sf = cute.make_tensor(
            a_sf_ptr,
            layout=cute.make_ordered_layout((orig_m, scale_k, 1), order=(1, 0, 2)),
        )
        b = cute.make_tensor(
            b_ptr, layout=cute.make_ordered_layout((n, k, l), order=(1, 0, 2))
        )
        b_sf = cute.make_tensor(
            b_sf_ptr,
            layout=cute.make_ordered_layout(
                (32, 4, n // 128, 4, scale_k // 4, l), order=(2, 1, 4, 0, 3, 5)
            ),
        )
        c = cute.make_tensor(
            c_ptr, layout=cute.make_ordered_layout((m, inter_size, 1), order=(1, 0, 2))
        )
        c_sf = cute.make_tensor(
            c_sf_ptr,
            layout=cute.make_ordered_layout(
                (
                    32,
                    4,
                    m // 128,
                    4,
                    cute.ceil_div(inter_size, scaling_vector_size * 4),
                    l,
                ),
                order=(2, 1, 4, 0, 3, 5),
            ),
        )
        alpha = cute.make_tensor(alpha_ptr, layout=cute.make_layout((l,)))

        tile_idx_to_group_idx = cute.make_tensor(
            tile_idx_to_group_idx_ptr, layout=cute.make_layout((num_tiles,))
        )
        tile_idx_to_mn_limit = cute.make_tensor(
            tile_idx_to_mn_limit_ptr, layout=cute.make_layout((num_tiles,))
        )
        token_id_mapping = cute.make_tensor(
            token_id_mapping_ptr, layout=cute.make_layout((m,))
        )
        num_non_exiting_tiles = cute.make_tensor(
            num_non_exiting_tiles_ptr, layout=cute.make_layout((1,))
        )
        global_sf = cute.make_tensor(global_sf_ptr, layout=cute.make_layout((1,)))

        return self(
            a,
            b,
            c,
            a_sf,
            b_sf,
            c_sf,
            global_sf,
            tile_idx_to_group_idx,
            tile_idx_to_mn_limit,
            token_id_mapping,
            num_non_exiting_tiles,
            alpha,
            pf_flag,
            pf_epoch,
            wait_flags,
            wait_cnt,
            wait_epoch,
            push_peers,
            push_rank,
            tile_ctr,
            pf_b,
            pf_sfb,
            max_active_clusters=max_active_clusters,
            stream=stream,
        )
