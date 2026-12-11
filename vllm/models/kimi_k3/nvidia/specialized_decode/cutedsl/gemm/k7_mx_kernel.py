# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: D200, D202, D212, D413, D417, E501, I001, SIM102, UP006, UP007, UP035, UP045

# K7MxSplitKGemmKernel is modified from Sm100BlockScaledSplitKGemmKernel in FlashInfer 0.7.4
# (flashinfer/gemm/kernels/dense_blockscaled_gemm_sm100_splitk.py), which carries the notice
# below. Modified by the vLLM contributors: token tiles up to 256 (MMA-N), any split 1-8 with K
# blocks distributed floor/ceil over the cluster (rank = grid z), blocked ownership of the
# epilogue subtiles (each CTA reduces only the subtiles it owns, visiting its own block last),
# thread-interleaved 16-byte mailbox chunks, the weight operand's first pipeline stages loaded
# before the PDL wait, and the reduce mbarrier waited on at cluster scope.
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

# This kernel keeps FlashInfer's block-scaled MXFP8 mainloop and adapts the
# cluster-local reduction protocol from NVIDIA DKG's FP8 split-K tutorial.

from typing import Optional, Tuple, Union

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
from cutlass.cute.nvgpu import cpasync, tcgen05

from cutlass.cute.arch import griddepcontrol_launch_dependents, griddepcontrol_wait
from cutlass.pipeline import PipelineTmaUmma, PipelineUmmaAsync
from cutlass import Float32, Int32
from cutlass._mlir.dialects import llvm
from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100 import (
    _per_token_fragment_plan,
)
from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100_common import (
    _Sm100BlockScaledGemmCommon,
)

from cutlass.cutlass_dsl import (
    T,
    dsl_user_op,
    extract_mlir_values,
    new_from_mlir_values,
)


@dsl_user_op
def _map_shared_rank(
    smem_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc=None,
    ip=None,
) -> Int32:
    """Map a local shared-memory pointer to a peer CTA in the cluster."""
    smem_ptr_i32 = smem_ptr.toint(loc=loc, ip=ip).ir_value()
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [smem_ptr_i32, peer_cta_rank_in_cluster.ir_value()],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _store_shared_remote_v4(
    value0: Float32,
    value1: Float32,
    value2: Float32,
    value3: Float32,
    smem_ptr: cute.Pointer,
    mbar_ptr: cute.Pointer,
    peer_cta_rank_in_cluster: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Store four FP32 values to peer SMEM and complete 16 mbarrier bytes."""
    remote_smem_ptr = _map_shared_rank(
        smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
    ).ir_value()
    remote_mbar_ptr = _map_shared_rank(
        mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip
    ).ir_value()
    values = [
        value0.bitcast(Int32).ir_value(loc=loc, ip=ip),
        value1.bitcast(Int32).ir_value(loc=loc, ip=ip),
        value2.bitcast(Int32).ir_value(loc=loc, ip=ip),
        value3.bitcast(Int32).ir_value(loc=loc, ip=ip),
    ]
    llvm.inline_asm(
        None,
        [remote_smem_ptr, *values, remote_mbar_ptr],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
        "[$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _mbarrier_wait_cluster(
    mbar_ptr: cute.Pointer, phase: Int32, *, loc=None, ip=None
) -> None:
    """Wait on a local mbarrier at `.acquire.cluster` scope.

    The split-K partials arrive from peer CTAs through `st.async` with `complete_tx`; a `.cta`-scope acquire does not
    synchronize with a release performed by another CTA of the cluster.
    """
    llvm.inline_asm(
        None,
        [
            mbar_ptr.toint().ir_value(loc=loc, ip=ip),
            Int32(phase).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred P1; LAB_WAIT: "
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [$0], $1, 10000000; "
        "@P1 bra.uni DONE; bra.uni LAB_WAIT; DONE: }",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _SplitKOneTileScheduler:
    """One-work-item scheduler for a physical K-cluster.

    Grid X/Y identify the output tile. Every CTA in grid Z belongs to the same
    physical cluster and uses its cluster rank as the logical K-slice index.
    """

    def __init__(self, tile_idx, num_tiles_executed):
        self._tile_idx = tile_idx
        self._num_tiles_executed = num_tiles_executed
        self._tile_idx_num_values = None

    @staticmethod
    @cute.jit
    def create(block_idx, cta_rank_in_cluster):
        tile_idx = (
            cutlass.Int32(block_idx[0]),
            cutlass.Int32(block_idx[1]),
            cutlass.Int32(cta_rank_in_cluster),
        )
        return _SplitKOneTileScheduler(tile_idx, cutlass.Int32(0))

    def __extract_mlir_values__(self):
        tile_idx_values = extract_mlir_values(self._tile_idx)
        self._tile_idx_num_values = len(tile_idx_values)
        return tile_idx_values + extract_mlir_values(self._num_tiles_executed)

    def __new_from_mlir_values__(self, values):
        if self._tile_idx_num_values is None:
            raise ValueError("Split-K scheduler tile width was not recorded")
        width = self._tile_idx_num_values
        tile_idx = new_from_mlir_values(self._tile_idx, values[:width])
        num_tiles_executed = new_from_mlir_values(
            self._num_tiles_executed, values[width:]
        )
        return _SplitKOneTileScheduler(tile_idx, num_tiles_executed)

    @cute.jit
    def get_current_work(self):
        return utils.WorkTileInfo(
            self._tile_idx,
            self._num_tiles_executed < cutlass.Int32(1),
        )

    @cute.jit
    def initial_work_tile_info(self):
        return self.get_current_work()

    @cute.jit
    def advance_to_next_work(self):
        self._num_tiles_executed += cutlass.Int32(1)

    @property
    @cute.jit
    def num_tiles_executed(self):
        return self._num_tiles_executed


class K7MxSplitKGemmKernel(_Sm100BlockScaledGemmCommon):
    """Low-M MXFP8 GEMM with an in-kernel split-K reduction.

    The kernel is specialized for the swap_ab=True dense MXFP8 path with
    R128C4 scale-factor layout. A physical (1, 1, split_k_slices) cluster
    computes one output tile. Each CTA accumulates a disjoint K slice in FP32;
    peer CTAs send their partials through distributed shared memory, and the
    owner CTA writes the final BF16/FP16 output without a global workspace or
    second reduction kernel.

    The supported tactics use an MMA-M tile of 128, MMA-N tiles of 8/16/32,
    and two or four K slices.
    """

    MAX_M = 256
    MMA_INST_BITS_K = 256
    MMA_INST_TILE_K = 4
    SUPPORTED_MMA_TILER_MN = (
        (128, 8),
        (128, 16),
        (128, 32),
        (128, 64),
        (128, 128),
        (128, 192),
        (128, 256),
    )
    SUPPORTED_SPLIT_K_SLICES = (1, 2, 3, 4, 5, 6, 7, 8)

    @classmethod
    def supports_m(cls, m: int) -> bool:
        """Return whether the specialized low-M policy supports M."""
        return m <= cls.MAX_M

    @classmethod
    def mma_tiler_mn_for_m(cls, m: int) -> Tuple[int, int]:
        """Return the specialized MMA tile selected for M."""
        if not cls.supports_m(m):
            raise ValueError(f"MXFP8 split-K requires M <= {cls.MAX_M}, got {m}")
        tile_n = next(t[1] for t in cls.SUPPORTED_MMA_TILER_MN if t[1] >= m)
        return (128, tile_n)

    @classmethod
    def mma_tilers_for_m(cls, m: int) -> Tuple[Tuple[int, int], ...]:
        """Return every supported MMA tile for M, widest-covering first.

        Tiles narrower than M split the tokens over several N tiles (the SFB
        sub-tile addressing in the mainloop covers this); the tile from
        :meth:`mma_tiler_mn_for_m` is the one that covers M in a single tile.
        """
        max_tile_n = cls.mma_tiler_mn_for_m(m)[1]
        return tuple(t for t in cls.SUPPORTED_MMA_TILER_MN if t[1] <= max_tile_n)

    @classmethod
    def supports_mma_tiler_for_m(cls, mma_tiler_mn: Tuple[int, int], m: int) -> bool:
        """Return whether ``mma_tiler_mn`` is a valid tile for M."""
        return cls.supports_m(m) and tuple(mma_tiler_mn) in cls.mma_tilers_for_m(m)

    @classmethod
    def is_valid_tactic(
        cls,
        m: int,
        k: int,
        ab_dtype,
        split_k_slices: int,
    ) -> bool:
        """Return whether the MXFP8 shape satisfies this kernel's K tiling."""
        if ab_dtype.width not in (4, 8):
            return False
        tile_k = (cls.MMA_INST_BITS_K * cls.MMA_INST_TILE_K) // ab_dtype.width
        return (
            cls.supports_m(m)
            and split_k_slices in cls.SUPPORTED_SPLIT_K_SLICES
            and k % tile_k == 0
            and k // tile_k >= split_k_slices
        )

    def __init__(
        self,
        sf_vec_size: int,
        mma_tiler_mn: Tuple[int, int],
        split_k_slices: int,
        enable_pdl: bool = True,
        per_token_alpha: Optional[str] = None,
    ):
        """Configure one low-M split-K tactic.

        Args:
            sf_vec_size: MXFP8 scale-factor vector size; must be 32.
            mma_tiler_mn: MMA tile shape; supported values are (128, 8),
                (128, 16), and (128, 32).
            split_k_slices: Physical cluster-K size; must be 2 or 4.
            enable_pdl: Whether to enable programmatic dependent launch.
            per_token_alpha: ``None`` for a scalar alpha, else the C extent
                ``alpha`` holds one scale per coordinate of (``"m"`` per row,
                ``"n"`` per column; the swap_ab callers of this kernel use
                ``"n"``). The scale is applied by the owner CTA after the
                FP32 cluster reduction, so the sum order is unchanged.
        """

        self.per_token_alpha = per_token_alpha
        self.acc_dtype = cutlass.Float32
        if sf_vec_size not in (16, 32):
            raise ValueError(
                f"block-scaled split-K requires sf_vec_size=16 (NVFP4) or 32 "
                f"(MXFP8), got {sf_vec_size}"
            )
        self.sf_vec_size = sf_vec_size
        if mma_tiler_mn not in self.SUPPORTED_MMA_TILER_MN:
            raise ValueError(
                "K7 MXFP8 split-K requires mma_tiler_mn=(128, 8/16/32/64/128/192/256), "
                f"got {mma_tiler_mn}"
            )
        if split_k_slices not in self.SUPPORTED_SPLIT_K_SLICES:
            raise ValueError(f"split_k_slices must be 1..8, got {split_k_slices}")
        self.cluster_shape_mn = (1, 1)
        self.cluster_shape_mnk = (1, 1, split_k_slices)
        # K dimension is deferred in _setup_attributes
        self.mma_tiler = (*mma_tiler_mn, 1)
        self.enable_pdl = enable_pdl
        self.split_k_slices = split_k_slices
        self.cta_group = tcgen05.CtaGroup.ONE

        self.occupancy = 1
        # Set specialized warp ids
        self.epilog_warp_id = (
            0,
            1,
            2,
            3,
        )
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * len(
            (self.mma_warp_id, self.tma_warp_id, *self.epilog_warp_id)
        )
        # Set barrier id for cta sync, epilogue sync and tmem ptr sync
        self.cta_sync_bar_id = 0
        self.epilog_sync_bar_id = 1
        self.tmem_ptr_sync_bar_id = 2
        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")
        SM100_TMEM_CAPACITY_COLUMNS = 512
        self.num_tmem_alloc_cols = SM100_TMEM_CAPACITY_COLUMNS

    def _setup_attributes(self):
        """Set up configurations that are dependent on GEMM inputs

        This method configures various attributes based on the input tensor properties
        (data types, leading dimensions) and kernel settings:
        - Configuring tiled MMA
        - Computing MMA/cluster/tile shapes
        - Computing cluster layout
        - Computing multicast CTAs for A/B/SFA/SFB
        - Computing epilogue subtile
        - Setting up A/B/SFA/SFB/C stage counts in shared memory
        - Computing A/B/SFA/SFB/C shared memory layout
        - Computing tensor memory allocation columns
        """
        # Compute mma instruction shapes
        mma_inst_bits_k = self.MMA_INST_BITS_K
        # (MMA_Tile_Shape_M, MMA_Tile_Shape_N, MMA_Inst_Shape_K)
        self.mma_inst_shape_mnk = (
            self.mma_tiler[0],
            self.mma_tiler[1],
            mma_inst_bits_k // self.a_dtype.width,
        )
        # (CTA_Tile_Shape_M, Round_Up(MMA_Tile_Shape_N, 128), MMA_Inst_Shape_K)
        self.mma_inst_shape_mnk_sfb = (
            self.mma_inst_shape_mnk[0],
            cute.round_up(self.mma_inst_shape_mnk[1], 128),
            self.mma_inst_shape_mnk[2],
        )

        tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            self.cta_group,
            self.mma_inst_shape_mnk[:2],
        )

        tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
            self.a_dtype,
            self.b_dtype,
            self.a_major_mode,
            self.b_major_mode,
            self.sf_dtype,
            self.sf_vec_size,
            cute.nvgpu.tcgen05.CtaGroup.ONE,
            self.mma_inst_shape_mnk_sfb[:2],
        )

        # Compute mma/cluster/tile shapes
        mma_inst_tile_k = self.MMA_INST_TILE_K
        self.mma_tiler = (
            self.mma_inst_shape_mnk[0],
            self.mma_inst_shape_mnk[1],
            self.mma_inst_shape_mnk[2] * mma_inst_tile_k,
        )
        self.mma_tiler_sfb = (
            self.mma_inst_shape_mnk_sfb[0],
            self.mma_inst_shape_mnk_sfb[1],
            self.mma_inst_shape_mnk_sfb[2] * mma_inst_tile_k,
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
        # Number of CTA N tiles covered by one (128-wide) SFB tile
        self.sfb_sub_tiles_per_tile = max(
            1, self.cta_tile_shape_mnk_sfb[1] // self.cta_tile_shape_mnk[1]
        )
        # The S2T copy of a sub-tile starts up to 31 token rows (16 B each) into
        # the 512 B SF block and reads the same length, so pad sSFB by one block.
        self.sfb_smem_pad_bytes = 512 if self.cta_tile_shape_mnk[1] < 64 else 0

        # Compute cluster layout
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (tiled_mma.thr_id.shape,),
        )
        self.cluster_layout_sfb_vmnk = cute.tiled_divide(
            cute.make_layout(self.cluster_shape_mnk),
            (tiled_mma_sfb.thr_id.shape,),
        )

        # Compute number of multicast CTAs for A/B
        self.num_mcast_ctas_a = cute.size(self.cluster_layout_vmnk.shape[2])
        self.num_mcast_ctas_b = cute.size(self.cluster_layout_vmnk.shape[1])
        self.num_mcast_ctas_sfb = cute.size(self.cluster_layout_sfb_vmnk.shape[1])
        self.is_a_mcast = self.num_mcast_ctas_a > 1
        self.is_b_mcast = self.num_mcast_ctas_b > 1
        self.is_sfb_mcast = self.num_mcast_ctas_sfb > 1

        # Compute epilogue subtile
        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk,
            False,
            self.c_layout,
            self.c_dtype,
        )

        self.epi_tile_n = cute.size(self.epi_tile[1])
        self.num_epilogue_subtiles = (
            self.cta_tile_shape_mnk[0]
            * self.cta_tile_shape_mnk[1]
            // (cute.size(self.epi_tile[0]) * cute.size(self.epi_tile[1]))
        )
        self.num_epilogue_threads = 32 * len(self.epilog_warp_id)
        self.reduce_values_per_thread = (
            cute.size(self.epi_tile[0]) * cute.size(self.epi_tile[1])
        ) // (self.num_epilogue_threads)
        owned_subtiles = -(-self.num_epilogue_subtiles // self.split_k_slices)
        self.owned_block = owned_subtiles
        self.reduce_mailbox_elements = max(
            4,
            (self.split_k_slices - 1)
            * owned_subtiles
            * cute.size(self.epi_tile[0])
            * cute.size(self.epi_tile[1]),
        )
        self.reduce_smem_bytes = (
            self.reduce_mailbox_elements * cutlass.Float32.width // 8
            + self.num_epilogue_subtiles * 8
        )

        # Setup A/B/C stage count in shared memory and ACC stage count in tensor memory
        self.num_acc_stage, self.num_ab_stage, self.num_c_stage = self._compute_stages(
            tiled_mma,
            self.mma_tiler,
            self.a_dtype,
            self.a_major_mode,
            self.b_dtype,
            self.b_major_mode,
            self.epi_tile,
            self.c_dtype,
            self.c_layout,
            self.sf_dtype,
            self.sf_vec_size,
            self.smem_capacity,
            self.occupancy,
            1024 + self.reduce_smem_bytes + self.sfb_smem_pad_bytes,
        )

        # Compute A/B/SFA/SFB/C shared memory layout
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

        self.overlapping_accum = self.num_acc_stage == 1
        sf_tile_mn = 32
        self.num_sfa_tmem_cols = (
            self.cta_tile_shape_mnk[0] // sf_tile_mn
        ) * mma_inst_tile_k
        self.num_sfb_tmem_cols = (
            self.cta_tile_shape_mnk_sfb[1] // sf_tile_mn
        ) * mma_inst_tile_k
        self.num_sf_tmem_cols = self.num_sfa_tmem_cols + self.num_sfb_tmem_cols
        self.num_accumulator_tmem_cols = (
            self.cta_tile_shape_mnk[1] * self.num_acc_stage
            if not self.overlapping_accum
            else self.cta_tile_shape_mnk[1] * 2 - self.num_sf_tmem_cols
        )

        # Only when overlapping_accum is enabled, we need to release accumulator buffer early in epilogue
        self.iter_acc_early_release_in_epilogue = (
            self.num_sf_tmem_cols // self.epi_tile_n
        )

    @cute.jit
    def __call__(
        self,
        a_tensor: cute.Tensor,
        b_tensor: cute.Tensor,
        sfa_tensor: cute.Tensor,
        sfb_tensor: cute.Tensor,
        c_tensor: cute.Tensor,
        alpha: cute.Tensor,  # Single-element tensor containing alpha value
        max_active_clusters: cutlass.Constexpr,
        stream: cuda.CUstream,
        epilogue_op: cutlass.Constexpr = lambda x: x,
    ):
        """Execute the GEMM operation in steps:
        - Setup static attributes before smem/grid/tma computation
        - Setup TMA load/store atoms and tensors
        - Compute grid size with regard to hardware constraints
        - Define shared storage for kernel
        - Launch the kernel synchronously

        Args:
            a_tensor (cute.Tensor): Input tensor A
            b_tensor (cute.Tensor): Input tensor B
            sfa_tensor (cute.Tensor): Scale factor tensor A
            sfb_tensor (cute.Tensor): Scale factor tensor B
            c_tensor (cute.Tensor): Output tensor C
            max_active_clusters (cutlass.Constexpr): Maximum number of active clusters
            stream (cuda.CUstream): CUDA stream for asynchronous execution
            epilogue_op (cutlass.Constexpr): Optional elementwise lambda function to apply to the output tensor

        Raises:
            TypeError: If input data types are incompatible with the MMA instruction.
        """
        (
            tiled_mma,
            tiled_mma_sfb,
            tma_op_a,
            tma_tensor_a,
            tma_op_b,
            tma_tensor_b,
            tma_op_sfa,
            tma_tensor_sfa,
            tma_op_sfb,
            tma_tensor_sfb,
            tma_op_c,
            tma_tensor_c,
        ) = self._prepare_tma(
            a_tensor,
            b_tensor,
            sfa_tensor,
            sfb_tensor,
            c_tensor,
        )

        # Compute grid size
        grid = self._compute_grid(c_tensor, self.cta_tile_shape_mnk)

        self.buffer_align_bytes = 1024

        # Define shared storage for kernel
        @cute.struct
        class SharedStorage:
            ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            ab_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
            acc_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            acc_empty_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage]
            tmem_holding_buf: cutlass.Int32
            reduce_full_mbar_ptr: cute.struct.MemRange[
                cutlass.Int64, self.num_epilogue_subtiles
            ]
            reduce_mailbox: cute.struct.Align[
                cute.struct.MemRange[cutlass.Float32, self.reduce_mailbox_elements],
                128,
            ]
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
                    self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_N, MMA_K, STAGE)
            sB: cute.struct.Align[
                cute.struct.MemRange[
                    self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)
                ],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_M, MMA_K, STAGE)
            sSFA: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)
                ],
                self.buffer_align_bytes,
            ]
            # (MMA, MMA_N, MMA_K, STAGE)
            sSFB: cute.struct.Align[
                cute.struct.MemRange[
                    self.sf_dtype,
                    cute.cosize(self.sfb_smem_layout_staged) + self.sfb_smem_pad_bytes,
                ],
                self.buffer_align_bytes,
            ]

        self.shared_storage = SharedStorage

        # Launch the kernel synchronously
        self.kernel(
            tiled_mma,
            tiled_mma_sfb,
            tma_op_a,
            tma_tensor_a,
            tma_op_b,
            tma_tensor_b,
            tma_op_sfa,
            tma_tensor_sfa,
            tma_op_sfb,
            tma_tensor_sfb,
            tma_op_c,
            tma_tensor_c,
            self.cluster_layout_vmnk,
            self.cluster_layout_sfb_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            epilogue_op,
            alpha,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=self.cluster_shape_mnk,
            smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
            min_blocks_per_mp=1,
            stream=stream,
            use_pdl=self.enable_pdl,
        )
        return

    # GPU device kernel
    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        tma_op_a: cute.CopyAtom,
        mA_mkl: cute.Tensor,
        tma_op_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        tma_op_sfa: cute.CopyAtom,
        mSFA_mkl: cute.Tensor,
        tma_op_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        tma_op_c: Optional[cute.CopyAtom],
        mC_mnl: cute.Tensor,
        cluster_layout_vmnk: cute.Layout,
        cluster_layout_sfb_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        c_smem_layout_staged: Union[cute.Layout, cute.ComposedLayout, None],
        epi_tile: cute.Tile,
        epilogue_op: cutlass.Constexpr,
        alpha: cute.Tensor,
    ):
        """
        GPU device kernel performing the Persistent batched GEMM computation.
        """
        # Keep alpha in FP32 for precision: the accumulator is in FP32 and alpha
        # may be a very small scaling factor. Converting to c_dtype (e.g., FP16)
        # before multiplication could cause overflow when acc values are large.
        if cutlass.const_expr(self.per_token_alpha is not None):
            # Per-token mode: the scale is folded per subtile (or per tile)
            # in the epilogue; the scalar multiply below must be the identity.
            alpha_value = cutlass.Float32(1.0)
        else:
            alpha_value = alpha[0].to(cutlass.Float32)

        warp_idx = cute.arch.warp_idx()
        warp_idx = cute.arch.make_warp_uniform(warp_idx)

        #
        # Prefetch tma desc
        #
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_op_a)
            cpasync.prefetch_descriptor(tma_op_b)
            cpasync.prefetch_descriptor(tma_op_sfa)
            cpasync.prefetch_descriptor(tma_op_sfb)
            cpasync.prefetch_descriptor(tma_op_c)

        #
        # Setup cta/thread coordinates
        #
        # Coords inside cluster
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
        # Coord inside cta
        tidx, _, _ = cute.arch.thread_idx()

        #
        # Alloc and init: a+b full/empty, accumulator full/empty, tensor memory dealloc barrier
        #
        smem = utils.SmemAllocator()
        storage = smem.allocate(self.shared_storage)

        tmem_holding_buf = storage.tmem_holding_buf.ptr
        reduce_full_mbar_ptr = storage.reduce_full_mbar_ptr.data_ptr()

        # Initialize mainloop ab_pipeline (barrier) and states
        ab_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
        ab_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_tma_producer
        )
        ab_pipeline = PipelineTmaUmma.create(
            barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=ab_pipeline_producer_group,
            consumer_group=ab_pipeline_consumer_group,
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        # Initialize acc_pipeline (barrier) and states
        acc_pipeline_producer_group = pipeline.CooperativeGroup(pipeline.Agent.Thread)
        num_acc_consumer_threads = len(self.epilog_warp_id)
        acc_pipeline_consumer_group = pipeline.CooperativeGroup(
            pipeline.Agent.Thread, num_acc_consumer_threads
        )
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=acc_pipeline_producer_group,
            consumer_group=acc_pipeline_consumer_group,
            cta_layout_vmnk=cluster_layout_vmnk,
        )

        if warp_idx == self.tma_warp_id:
            with cute.arch.elect_one():
                for subtile_idx in cutlass.range_constexpr(self.num_epilogue_subtiles):
                    cute.arch.mbarrier_init(reduce_full_mbar_ptr + subtile_idx, 1)
        cute.arch.mbarrier_init_fence()

        # Cluster arrive after barrier init
        if cute.size(self.cluster_shape_mnk) > 1:
            cute.arch.cluster_arrive_relaxed(aligned=True)

        #
        # Setup smem tensor A/B/SFA/SFB/C
        reduce_mailbox = storage.reduce_mailbox.get_tensor(
            cute.make_layout((self.reduce_mailbox_elements,))
        )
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
        # (MMA, MMA_M, MMA_K, STAGE)
        sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
        # (MMA, MMA_N, MMA_K, STAGE)
        sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

        #
        # Compute multicast mask for A/B/SFA/SFB buffer full
        #
        a_full_mcast_mask = None
        b_full_mcast_mask = None
        sfa_full_mcast_mask = None
        sfb_full_mcast_mask = None
        if cutlass.const_expr(self.is_a_mcast or self.is_b_mcast):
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

        #
        # Local_tile partition global tensors
        #
        # (bM, bK, RestM, RestK, RestL)
        gA_mkl = cute.local_tile(
            mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
        )
        # (bN, bK, RestN, RestK, RestL)
        gB_nkl = cute.local_tile(
            mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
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
        # (bM, bN, RestM, RestN, RestL)
        gC_mnl = cute.local_tile(
            mC_mnl, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
        )
        total_k_block_cnt = cutlass.Int32(cute.size(gA_mkl, mode=[3]))
        k_block_cnt = total_k_block_cnt
        k_block_first = cutlass.Int32(0)
        if cutlass.const_expr(self.split_k_slices > 1):
            # K7: floor/ceil K ranges (any split); the cluster spans grid z, so the rank is bidz
            k_block_first = (
                cutlass.Int32(bidz) * total_k_block_cnt
            ) // self.split_k_slices
            k_block_cnt = (
                (cutlass.Int32(bidz) + 1) * total_k_block_cnt
            ) // self.split_k_slices - k_block_first

        #
        # Partition global tensor for TiledMMA_A/B/C
        #
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
        # (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
        tCgA = thr_mma.partition_A(gA_mkl)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgB = thr_mma.partition_B(gB_nkl)
        # (MMA, MMA_M, MMA_K, RestM, RestK, RestL)
        tCgSFA = thr_mma.partition_A(gSFA_mkl)
        # (MMA, MMA_N, MMA_K, RestN, RestK, RestL)
        tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
        # (MMA, MMA_M, MMA_N, RestM, RestN, RestL)
        tCgC = thr_mma.partition_C(gC_mnl)

        if cutlass.const_expr(self.per_token_alpha is not None):
            # Identity tensor over C, partitioned like tCgC, so the epilogue can
            # recover each accumulator element's (m, n) coordinate.
            cC_mnl = cute.local_tile(
                cute.make_identity_tensor(mC_mnl.shape),
                cute.slice_(self.mma_tiler, (None, None, 0)),
                (None, None, None),
            )
            # (MMA, MMA_M, MMA_N, RestM, RestN, RestL)
            tCcC = thr_mma.partition_C(cC_mnl)

        #
        # Partition global/shared tensor for TMA load A/B
        #
        # TMA load A partition_S/D
        a_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
        )
        # ((copy_v, rest_v), STAGE)
        # ((copy_v, rest_v), RestM, RestK, RestL)
        tAsA, tAgA = cpasync.tma_partition(
            tma_op_a,
            block_in_cluster_coord_vmnk[2],
            a_cta_layout,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        # TMA load B partition_S/D
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        # ((copy_v, rest_v), STAGE)
        # ((copy_v, rest_v), RestN, RestK, RestL)
        tBsB, tBgB = cpasync.tma_partition(
            tma_op_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )

        #  TMA load SFA partition_S/D
        sfa_cta_layout = a_cta_layout
        # ((copy_v, rest_v), STAGE)
        # ((copy_v, rest_v), RestM, RestK, RestL)
        tAsSFA, tAgSFA = cute.nvgpu.cpasync.tma_partition(
            tma_op_sfa,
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
        # ((copy_v, rest_v), STAGE)
        # ((copy_v, rest_v), RestN, RestK, RestL)
        tBsSFB, tBgSFB = cute.nvgpu.cpasync.tma_partition(
            tma_op_sfb,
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
        # (MMA, MMA_M, MMA_N, STAGE)
        if cutlass.const_expr(self.overlapping_accum):
            num_acc_stage_overlapped = 2
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, num_acc_stage_overlapped)
            )
            # (MMA, MMA_M, MMA_N, STAGE)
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
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, self.num_acc_stage)
            )

        #
        # Cluster wait before tensor memory alloc
        #
        if cute.size(self.cluster_shape_mnk) > 1:
            cute.arch.cluster_wait()
        else:
            cute.arch.barrier(
                barrier_id=self.cta_sync_bar_id, number_of_threads=self.threads_per_cta
            )

        # PDL bookend: griddepcontrol_wait is always emitted; the actual PDL
        # behavior is controlled by use_pdl= in .launch(). The griddepcontrol
        # instructions are effectively no-ops when PDL is not enabled at
        # the driver level.
        #
        # Specialized TMA load warp
        #
        if warp_idx == self.tma_warp_id:
            #
            # Persistent tile scheduling loop
            #
            tile_sched = _SplitKOneTileScheduler.create(
                cute.arch.block_idx(), cta_rank_in_cluster
            )
            work_tile = tile_sched.initial_work_tile_info()

            ab_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_ab_stage
            )

            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )

                input_l = mma_tile_coord_mnl[2]
                k_block_start = cutlass.Int32(0)
                if cutlass.const_expr(self.split_k_slices > 1):
                    # C L is the split-K index; dense inputs always use L=0.
                    input_l = cutlass.Int32(0)
                    k_block_start = k_block_first

                #
                # Slice to per mma tile index
                #
                # ((copy_v, rest_v), RestK)
                tAgA_slice = tAgA[(None, mma_tile_coord_mnl[0], None, input_l)]
                # ((copy_v, rest_v), RestK)
                tBgB_slice = tBgB[(None, mma_tile_coord_mnl[1], None, input_l)]

                # ((copy_v, rest_v), RestK)
                tAgSFA_slice = tAgSFA[(None, mma_tile_coord_mnl[0], None, input_l)]
                slice_n = mma_tile_coord_mnl[1]
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    slice_n = mma_tile_coord_mnl[1] // 2
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] < 64):
                    # Several narrow N tiles share one 128-wide SFB tile; the MMA
                    # reads its sub-tile through a shifted TMEM address below.
                    slice_n = mma_tile_coord_mnl[1] // self.sfb_sub_tiles_per_tile
                # ((copy_v, rest_v), RestK)
                tBgSFB_slice = tBgSFB[(None, slice_n, None, input_l)]

                # K7 PDL prologue: the weight operand (A, SFA) of the first stages before the
                # wait for the previous kernel; its activations (B, SFB) right after it.
                ab_producer_state.reset_count()
                pre_cnt = cutlass.min(k_block_cnt, cutlass.Int32(self.num_ab_stage))
                for _k_pre in cutlass.range(0, pre_cnt, 1, unroll=1):
                    ab_pipeline.producer_acquire(ab_producer_state)
                    cute.copy(
                        tma_op_a,
                        tAgA_slice[(None, k_block_start + ab_producer_state.count)],
                        tAsA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_op_sfa,
                        tAgSFA_slice[(None, k_block_start + ab_producer_state.count)],
                        tAsSFA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=sfa_full_mcast_mask,
                    )
                    ab_producer_state.advance()
                griddepcontrol_wait()
                pre_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_ab_stage
                )
                for _k_pre in cutlass.range(0, pre_cnt, 1, unroll=1):
                    cute.copy(
                        tma_op_b,
                        tBgB_slice[(None, k_block_start + pre_state.count)],
                        tBsB[(None, pre_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(pre_state),
                        mcast_mask=b_full_mcast_mask,
                    )
                    cute.copy(
                        tma_op_sfb,
                        tBgSFB_slice[(None, k_block_start + pre_state.count)],
                        tBsSFB[(None, pre_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(pre_state),
                        mcast_mask=sfb_full_mcast_mask,
                    )
                    pre_state.advance()
                # Peek (try_wait) AB buffer empty for the first steady-state k_block
                peek_ab_empty_status = cutlass.Boolean(1)
                if ab_producer_state.count < k_block_cnt:
                    peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                        ab_producer_state
                    )
                #
                # Tma load loop (the remaining k_blocks)
                #
                for _k_block in cutlass.range(pre_cnt, k_block_cnt, 1, unroll=1):
                    # Conditionally wait for AB buffer empty
                    ab_pipeline.producer_acquire(
                        ab_producer_state, peek_ab_empty_status
                    )

                    # TMA load A/B/SFA/SFB
                    cute.copy(
                        tma_op_a,
                        tAgA_slice[(None, k_block_start + ab_producer_state.count)],
                        tAsA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=a_full_mcast_mask,
                    )
                    cute.copy(
                        tma_op_b,
                        tBgB_slice[(None, k_block_start + ab_producer_state.count)],
                        tBsB[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=b_full_mcast_mask,
                    )
                    cute.copy(
                        tma_op_sfa,
                        tAgSFA_slice[(None, k_block_start + ab_producer_state.count)],
                        tAsSFA[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=sfa_full_mcast_mask,
                    )
                    cute.copy(
                        tma_op_sfb,
                        tBgSFB_slice[(None, k_block_start + ab_producer_state.count)],
                        tBsSFB[(None, ab_producer_state.index)],
                        tma_bar_ptr=ab_pipeline.producer_get_barrier(ab_producer_state),
                        mcast_mask=sfb_full_mcast_mask,
                    )

                    # Peek (try_wait) AB buffer empty for k_block = prefetch_k_block_cnt + k_block + 1
                    ab_producer_state.advance()
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if ab_producer_state.count < k_block_cnt:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                            ab_producer_state
                        )

                #
                # Advance to next tile
                #
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            #
            # Wait A/B buffer empty
            #
            ab_pipeline.producer_tail(ab_producer_state)

        #
        # Specialized MMA warp
        #
        if warp_idx == self.mma_warp_id:
            #
            # Bar sync for retrieve tensor memory ptr from shared mem
            #
            tmem_ptr_read_threads = 32 * len((self.mma_warp_id, *self.epilog_warp_id))
            cute.arch.barrier(
                barrier_id=self.tmem_ptr_sync_bar_id,
                number_of_threads=tmem_ptr_read_threads,
            )

            #
            # Retrieving tensor memory ptr and make accumulator/SFA/SFB tensor
            #
            # Make accumulator tmem tensor
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype,
                alignment=16,
                ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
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
            #
            # Partition for S2T copy of SFA/SFB
            #
            tiled_copy_s2t_sfa, tCsSFA_compact_s2t, tCtSFA_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
            )
            tiled_copy_s2t_sfb, tCsSFB_compact_s2t, tCtSFB_compact_s2t = (
                self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)
            )

            #
            # Persistent tile scheduling loop
            #
            tile_sched = _SplitKOneTileScheduler.create(
                cute.arch.block_idx(), cta_rank_in_cluster
            )
            work_tile = tile_sched.initial_work_tile_info()

            ab_consumer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Consumer, self.num_ab_stage
            )
            acc_producer_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )

            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )

                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_producer_state.phase ^ 1
                else:
                    acc_stage_index = acc_producer_state.index

                # Set tensor memory buffer for current tile
                # (MMA, MMA_M, MMA_N)
                tCtAcc = tCtAcc_base[(None, None, None, acc_stage_index)]

                # Peek (try_wait) AB buffer full for k_block = 0
                ab_consumer_state.reset_count()
                peek_ab_full_status = cutlass.Boolean(1)
                if ab_consumer_state.count < k_block_cnt and is_leader_cta:
                    peek_ab_full_status = ab_pipeline.consumer_try_wait(
                        ab_consumer_state
                    )

                #
                # Wait for accumulator buffer empty
                #
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_producer_state)

                tCtSFB_mma = tCtSFB
                tCsSFB_s2t_tile = tCsSFB_compact_s2t
                if cutlass.const_expr(self.cta_tile_shape_mnk[1] == 192):
                    # If this is an ODD tile, shift the TMEM start address for cta_tile_shape_n=192 case by two words (ignores first 64 columns of SFB)
                    offset = (
                        cutlass.Int32(2)
                        if mma_tile_coord_mnl[1] % 2 == 1
                        else cutlass.Int32(0)
                    )
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr
                        + self.num_accumulator_tmem_cols
                        + self.num_sfa_tmem_cols
                        + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] == 64):
                    # Move in increments of 64 columns of SFB
                    offset = cutlass.Int32((mma_tile_coord_mnl[1] % 2) * 2)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr
                        + self.num_accumulator_tmem_cols
                        + self.num_sfa_tmem_cols
                        + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                elif cutlass.const_expr(self.cta_tile_shape_mnk[1] < 64):
                    # Sub-tile of the 128-wide SFB tile. SF for token 32*c + l
                    # lives in TMEM column c, lane l: shift the MMA's SFB address
                    # by one column per 32 tokens and start the S2T copy's smem
                    # source at the remaining token row (16 B per row of the
                    # 32x4 SF block) so the sub-tile's first token lands in lane 0.
                    tok_off = (
                        mma_tile_coord_mnl[1] % self.sfb_sub_tiles_per_tile
                    ) * self.cta_tile_shape_mnk[1]
                    offset = cutlass.Int32(tok_off // 32)
                    shifted_ptr = cute.recast_ptr(
                        acc_tmem_ptr
                        + self.num_accumulator_tmem_cols
                        + self.num_sfa_tmem_cols
                        + offset,
                        dtype=self.sf_dtype,
                    )
                    tCtSFB_mma = cute.make_tensor(shifted_ptr, tCtSFB_layout)
                    sSFB_shifted = cute.make_tensor(
                        sSFB.iterator + cutlass.Int32(tok_off % 32) * 16,
                        sSFB.layout,
                    )
                    _, tCsSFB_s2t_tile, _ = self.mainloop_s2t_copy_and_partition(
                        sSFB_shifted, tCtSFB
                    )

                #
                # Reset the ACCUMULATE field for each tile
                #
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                #
                # Mma mainloop
                #
                for _k_block in range(k_block_cnt):
                    if is_leader_cta:
                        # Conditionally wait for AB buffer full
                        ab_pipeline.consumer_wait(
                            ab_consumer_state, peek_ab_full_status
                        )

                        #  Copy SFA/SFB from smem to tmem
                        s2t_stage_coord = (
                            None,
                            None,
                            None,
                            None,
                            ab_consumer_state.index,
                        )
                        tCsSFA_compact_s2t_staged = tCsSFA_compact_s2t[s2t_stage_coord]
                        tCsSFB_compact_s2t_staged = tCsSFB_s2t_tile[s2t_stage_coord]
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
                        num_kphases = cute.size(tCrA, mode=[2])
                        for kphase_idx in cutlass.range(num_kphases, unroll_full=True):
                            kphase_coord = (
                                None,
                                None,
                                kphase_idx,
                                ab_consumer_state.index,
                            )

                            # Set SFA/SFB tensor to tiled_mma
                            sf_kphase_coord = (None, None, kphase_idx)
                            tiled_mma.set(
                                tcgen05.Field.SFA,
                                tCtSFA[sf_kphase_coord].iterator,
                            )
                            tiled_mma.set(
                                tcgen05.Field.SFB,
                                tCtSFB_mma[sf_kphase_coord].iterator,
                            )

                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[kphase_coord],
                                tCrB[kphase_coord],
                                tCtAcc,
                            )

                            # Enable accumulate on tCtAcc after first kphase
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)

                        # Async arrive AB buffer empty
                        ab_pipeline.consumer_release(ab_consumer_state)

                    # Peek (try_wait) AB buffer full for k_block = k_block + 1
                    ab_consumer_state.advance()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if ab_consumer_state.count < k_block_cnt:
                        if is_leader_cta:
                            peek_ab_full_status = ab_pipeline.consumer_try_wait(
                                ab_consumer_state
                            )

                #
                # Async arrive accumulator buffer full
                #
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_producer_state)
                acc_producer_state.advance()

                #
                # Advance to next tile
                #
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            #
            # Wait for accumulator buffer empty
            #
            acc_pipeline.producer_tail(acc_producer_state)
        #
        # Specialized epilogue warps
        #
        if warp_idx < self.mma_warp_id:
            griddepcontrol_wait()
            #
            # Alloc tensor memory buffer
            #
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.alloc_tmem(
                    self.num_tmem_alloc_cols,
                    tmem_holding_buf,
                    is_two_cta=False,
                )

            #
            # Bar sync for retrieve tensor memory ptr from shared memory
            #
            tmem_ptr_read_threads = 32 * len((self.mma_warp_id, *self.epilog_warp_id))
            cute.arch.barrier(
                barrier_id=self.tmem_ptr_sync_bar_id,
                number_of_threads=tmem_ptr_read_threads,
            )

            #
            # Retrieving tensor memory ptr and make accumulator tensor
            #
            acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                self.acc_dtype,
                alignment=16,
                ptr_to_buffer_holding_addr=tmem_holding_buf,
            )
            # (MMA, MMA_M, MMA_N, STAGE)
            tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

            #
            # Partition for epilogue
            #
            epi_tidx = tidx
            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = (
                self.epilog_tmem_copy_and_partition(
                    epi_tidx, tCtAcc_base, tCgC, epi_tile, False
                )
            )

            if cutlass.const_expr(self.per_token_alpha is not None):
                # Partitioned like tCgC, so this mirrors the t2r register
                # fragment element for element.
                # (T2R, T2R_M, T2R_N, EPI_M, EPI_N, RestM, RestN, RestL)
                tTR_cC_partitioned = tiled_copy_t2r.get_slice(epi_tidx).partition_D(
                    cute.flat_divide(
                        tCcC[((None, None), 0, 0, None, None, None)], epi_tile
                    )
                )
                alpha_extent = (
                    mC_mnl.shape[0]
                    if cutlass.const_expr(self.per_token_alpha == "m")
                    else mC_mnl.shape[1]
                )
                token_axis = 0 if self.per_token_alpha == "m" else 1
                # Static plan: which fragment elements share a token, and
                # whether the token is constant across the epilogue subtiles.
                _frag_layout = tTR_cC_partitioned.layout
                _frag_shape = _frag_layout.shape
                _frag_stride = _frag_layout.stride
                alpha_plan = _per_token_fragment_plan(
                    tuple(_frag_shape[0:3]), tuple(_frag_stride[0:3]), token_axis
                )
                _subtile_plan = _per_token_fragment_plan(
                    tuple(_frag_shape[3:5]), tuple(_frag_stride[3:5]), token_axis
                )
                alpha_token_per_tile = (
                    alpha_plan is not None
                    and len(alpha_plan[1]) == 1
                    and _subtile_plan is not None
                    and _subtile_plan[1] == [0]
                )

            tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.c_dtype)
            tiled_copy_r2s, tRS_rC, tRS_sC = self.epilog_smem_copy_and_partition(
                tiled_copy_t2r, tTR_rC, epi_tidx, sC
            )
            tma_op_c, bSG_sC, bSG_gC_partitioned = self.epilog_gmem_copy_and_partition(
                epi_tidx, tma_op_c, tCgC, epi_tile, sC
            )

            #
            # Persistent tile scheduling loop
            #
            tile_sched = _SplitKOneTileScheduler.create(
                cute.arch.block_idx(), cta_rank_in_cluster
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

            while work_tile.is_valid_tile:
                # Get tile coord from tile scheduler
                cur_tile_coord = work_tile.tile_idx
                mma_tile_coord_mnl = (
                    cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                    cur_tile_coord[1],
                    cur_tile_coord[2],
                )

                #
                # Slice to per mma tile index
                #
                # ((COPY_V, REST_V), EPI_M, EPI_N)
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

                if cutlass.const_expr(self.per_token_alpha is not None):
                    # (T2R, T2R_M, T2R_N, (EPI_M, EPI_N))
                    tTR_cC = tTR_cC_partitioned[
                        (
                            None,
                            None,
                            None,
                            None,
                            None,
                            *mma_tile_coord_mnl,
                        )
                    ]
                    tTR_cC = cute.group_modes(tTR_cC, 3, cute.rank(tTR_cC))
                    if cutlass.const_expr(alpha_token_per_tile):
                        # Every element this thread holds in this tile has
                        # the same token: one clamped load per tile, applied
                        # through the scalar alpha multiply below.
                        tile_token = tTR_cC[(0, 0, 0, 0)][token_axis]
                        tile_token = cutlass.min(tile_token, alpha_extent - 1)
                        alpha_value = alpha[tile_token].to(cutlass.Float32)

                if cutlass.const_expr(self.overlapping_accum):
                    acc_stage_index = acc_consumer_state.phase
                    reverse_subtile = (
                        cutlass.Boolean(True)
                        if acc_stage_index == 0
                        else cutlass.Boolean(False)
                    )
                else:
                    acc_stage_index = acc_consumer_state.index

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
                bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))

                #
                # Store accumulator to global memory in sub-tiles
                #
                subtile_cnt = cute.size(tTR_tAcc.shape, mode=[3])

                rot_start = (
                    (cta_rank_in_cluster + cutlass.Int32(1)) * self.owned_block
                ) % self.num_epilogue_subtiles
                for subtile_idx in cutlass.range(subtile_cnt):
                    real_subtile_idx = subtile_idx
                    if cutlass.const_expr(self.split_k_slices > 1):
                        real_subtile_idx = (
                            subtile_idx + rot_start
                        ) % self.num_epilogue_subtiles
                    elif cutlass.const_expr(self.overlapping_accum):
                        if reverse_subtile:
                            real_subtile_idx = (
                                self.cta_tile_shape_mnk[1] // self.epi_tile_n
                                - 1
                                - subtile_idx
                            )
                    #
                    # Load accumulator from tensor memory buffer to register
                    #
                    tTR_tAcc_mn = tTR_tAcc[(None, None, None, real_subtile_idx)]
                    cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)

                    #
                    # Async arrive accumulator buffer empty earlier when overlapping_accum is enabled
                    #
                    if cutlass.const_expr(self.overlapping_accum):
                        if subtile_idx == self.iter_acc_early_release_in_epilogue:
                            # Fence for TMEM load
                            cute.arch.fence_view_async_tmem_load()
                            with cute.arch.elect_one():
                                acc_pipeline.consumer_release(acc_consumer_state)
                            acc_consumer_state.advance()
                    # Retile the FP32 accumulator fragment into the same register
                    # order used by the existing shared-memory epilogue.
                    tRS_rAcc = tiled_copy_r2s.retile(tTR_rAcc)
                    owner_rank = cutlass.Int32(real_subtile_idx // self.owned_block)
                    peer_count = self.split_k_slices - 1
                    values_per_thread = self.reduce_values_per_thread
                    values_per_peer = self.num_epilogue_threads * values_per_thread
                    subtile_mailbox_base = (
                        (real_subtile_idx - owner_rank * self.owned_block)
                        * peer_count
                        * values_per_peer
                    )
                    reduce_mbar_ptr = reduce_full_mbar_ptr + real_subtile_idx

                    if cta_rank_in_cluster != owner_rank:
                        peer_slot = cta_rank_in_cluster
                        if cta_rank_in_cluster > owner_rank:
                            peer_slot = cta_rank_in_cluster - cutlass.Int32(1)
                        remote_thread_base = (
                            subtile_mailbox_base
                            + peer_slot * values_per_peer
                            + epi_tidx * 4
                        )
                        for value_idx in cutlass.range_constexpr(
                            0, values_per_thread, 4
                        ):
                            _store_shared_remote_v4(
                                tRS_rAcc[value_idx],
                                tRS_rAcc[value_idx + 1],
                                tRS_rAcc[value_idx + 2],
                                tRS_rAcc[value_idx + 3],
                                reduce_mailbox.iterator
                                + remote_thread_base
                                + (value_idx // 4) * (4 * self.num_epilogue_threads),
                                reduce_mbar_ptr,
                                owner_rank,
                            )
                    else:
                        if cutlass.const_expr(self.split_k_slices > 1):
                            if warp_idx == self.epilog_warp_id[0]:
                                with cute.arch.elect_one():
                                    cute.arch.mbarrier_arrive_and_expect_tx(
                                        reduce_mbar_ptr,
                                        peer_count
                                        * (
                                            cute.size(epi_tile[0])
                                            * cute.size(epi_tile[1])
                                        )
                                        * 4,
                                    )
                            _mbarrier_wait_cluster(reduce_mbar_ptr, 0)

                        local_thread_base = subtile_mailbox_base + epi_tidx * 4
                        for peer_slot in cutlass.range_constexpr(peer_count):
                            peer_thread_base = (
                                local_thread_base + peer_slot * values_per_peer
                            )
                            for value_idx in cutlass.range_constexpr(values_per_thread):
                                tRS_rAcc[value_idx] = (
                                    tRS_rAcc[value_idx]
                                    + reduce_mailbox[
                                        peer_thread_base
                                        + (value_idx // 4)
                                        * (4 * self.num_epilogue_threads)
                                        + value_idx % 4
                                    ]
                                )

                        #
                        # Fold the per-token scale into the reduced FP32
                        # accumulators (tRS_rAcc is a retiled view of tTR_rAcc).
                        #
                        if cutlass.const_expr(
                            self.per_token_alpha is not None
                            and not alpha_token_per_tile
                        ):
                            tTR_cC_subtile = tTR_cC[
                                (None, None, None, real_subtile_idx)
                            ]
                            if cutlass.const_expr(alpha_plan is not None):
                                # Static token offsets: one clamped load per
                                # distinct token per subtile.
                                offsets, distinct = alpha_plan
                                token0 = tTR_cC_subtile[0][token_axis]
                                loaded = {}
                                for d in distinct:
                                    tok = cutlass.min(token0 + d, alpha_extent - 1)
                                    loaded[d] = alpha[tok].to(cutlass.Float32)
                                for i in cutlass.range_constexpr(len(offsets)):
                                    tTR_rAcc[i] = tTR_rAcc[i] * loaded[offsets[i]]
                            else:
                                for i in cutlass.range_constexpr(
                                    cute.size(tTR_cC_subtile)
                                ):
                                    coord = tTR_cC_subtile[i]
                                    token = cutlass.min(
                                        coord[token_axis], alpha_extent - 1
                                    )
                                    tTR_rAcc[i] = tTR_rAcc[i] * alpha[token].to(
                                        cutlass.Float32
                                    )

                        # Apply alpha and cast only after the FP32 cluster sum.
                        acc_vec = tRS_rAcc.load()
                        acc_vec = epilogue_op((alpha_value * acc_vec).to(self.c_dtype))
                        tRS_rC.store(acc_vec)

                        c_buffer = subtile_idx % self.num_c_stage
                        cute.copy(
                            tiled_copy_r2s,
                            tRS_rC,
                            tRS_sC[(None, None, None, c_buffer)],
                        )
                        cute.arch.fence_proxy(
                            "async.shared",
                            space="cta",
                        )
                        epilog_threads = 32 * len(self.epilog_warp_id)
                        cute.arch.barrier(
                            barrier_id=self.epilog_sync_bar_id,
                            number_of_threads=epilog_threads,
                        )

                        if warp_idx == self.epilog_warp_id[0]:
                            cute.copy(
                                tma_op_c,
                                bSG_sC[(None, c_buffer)],
                                bSG_gC[(None, real_subtile_idx)],
                            )
                            c_pipeline.producer_commit()
                            c_pipeline.producer_acquire()
                        cute.arch.barrier(
                            barrier_id=self.epilog_sync_bar_id,
                            number_of_threads=epilog_threads,
                        )

                #
                # Async arrive accumulator buffer empty
                #
                if cutlass.const_expr(not self.overlapping_accum):
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()

                #
                # Advance to next tile
                #
                tile_sched.advance_to_next_work()
                work_tile = tile_sched.get_current_work()

            #
            # Dealloc the tensor memory buffer
            #
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            epilog_threads = 32 * len(self.epilog_warp_id)
            cute.arch.barrier(
                barrier_id=self.epilog_sync_bar_id, number_of_threads=epilog_threads
            )
            if warp_idx == self.epilog_warp_id[0]:
                cute.arch.dealloc_tmem(
                    acc_tmem_ptr, self.num_tmem_alloc_cols, is_two_cta=False
                )
            #
            # Wait for C store complete
            #
            c_pipeline.producer_tail()

        griddepcontrol_launch_dependents()

    def _compute_grid(
        self,
        c: cute.Tensor,
        cta_tile_shape_mnk: Tuple[int, int, int],
    ) -> Tuple[int, int, int]:
        """Return one physical K-cluster for every output tile."""
        c_shape = cute.slice_(cta_tile_shape_mnk, (None, None, 0))
        gc = cute.zipped_divide(c, tiler=c_shape)
        num_ctas_mnl = gc[(0, (None, None, None))].shape
        return (num_ctas_mnl[0], num_ctas_mnl[1], self.split_k_slices)
