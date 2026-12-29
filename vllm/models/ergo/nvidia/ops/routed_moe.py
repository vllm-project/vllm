# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Adapted from FlashInfer's low_latency_blockscaled_gemm.py. This kernel
# schedules both projections in one grid and uses Ergo's ReLU² epilogue.
#
# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Persistent TP8 routed experts on the TRT-LLM shuffled MXFP4 weights.

Each tile groups up to eight tokens for one expert. All FC1 work precedes
FC2 in the queue, so a CTA waiting for its intermediate only depends on
work already claimed by running CTAs. The weight warp streams ahead while
the activation warp waits for the four FC1 fragments of that tile. FC2
writes BF16 partials to the caller's per-route destinations.
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32, cute
from cutlass.cute.nvgpu import LoadCacheMode, cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.experimental import primitives as prims
from cutlass.pipeline import (
    Agent,
    CooperativeGroup,
    PipelineAsync,
    PipelineUmmaAsync,
    PipelineUserType,
    make_pipeline_state,
    pipeline_init_arrive,
    pipeline_init_wait,
)
from cutlass.tensor_utils import LayoutEnum

import vllm.envs as envs
from vllm.cute_utils import EVICT_FIRST
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (
    NEXT_STAGE,
    load_global_u32x4,
    load_volatile_u32,
    sanitize_negative_zero_u32,
    store_global_u32x2,
)

from .. import ERGO_CONFIG

EXPERTS = ERGO_CONFIG["num_experts"]
HIDDEN = ERGO_CONFIG["hidden_size"]
TOP_K = ERGO_CONFIG["num_experts_per_tok"]
PERSISTENT_MOE_TP = 8
INTERMEDIATE = ERGO_CONFIG["moe_intermediate_size"] // PERSISTENT_MOE_TP
# One 128-row scale atom (512 bytes) for each 128 columns of an FC2 input tile.
FC2_SCALE_BYTES = INTERMEDIATE // 128 * 512
TILE = 8
WORK_STAGES = 4
TMEM_COLUMNS = 128
BAR_TMEM_ALLOC = 1
BAR_FC1_STORE = 2


@cute.jit
def gather(dst: cute.Pointer, src: cute.Pointer, nbytes: cutlass.Constexpr[int]):
    # Only the 16-byte activation copy can bypass L1.
    mode = LoadCacheMode.GLOBAL if nbytes == 16 else LoadCacheMode.ALWAYS
    op = cpasync.CopyG2SOp(mode)
    atom = cute.make_copy_atom(op, dst.dtype, num_bits_per_copy=nbytes * 8)
    layout = cute.make_layout((nbytes,))
    data = cute.make_tensor(cute.recast_ptr(src, dtype=dst.dtype), layout)
    cute.copy_atom_call(atom, data, cute.make_tensor(dst, layout))


@cute.jit
def pack_ue8m0_scales(a: Float32, b: Float32):
    # Flush before the zero check, but preserve subnormal scales for UE8M0.
    a = cute.arch.fmax(a, a, ftz=True)
    b = cute.arch.fmax(b, b, ftz=True)
    # A zero block gets scale 1.
    a = Float32(cutlass.select_(a == 0.0, Float32(448.0), a))
    b = Float32(cutlass.select_(b == 0.0, Float32(448.0), b))
    inv = Float32(1.0 / 448.0)
    x, y = cute.arch.mul_packed_f32x2((a, b), (inv, inv), rnd="rn", ftz=False)
    # Unsaturated round-up preserves the NaN code for infinity.
    return Uint32(
        Uint16(prims.cvt_f32x2_to_f8x2(y, x, cutlass.Float8E8M0FNU, rnd="rp"))
    )


@cute.jit
def quantize_e4m3x2(lo: Float32, hi: Float32, inverse_bits: Uint32):
    inv = inverse_bits.bitcast(Float32)
    lo, hi = cute.arch.mul_packed_f32x2((lo, hi), (inv, inv), rnd="rn", ftz=True)
    return Uint16(
        prims.cvt_f32x2_to_f8x2(hi, lo, cutlass.Float8E4M3FN, rnd="rn", sat="satfinite")
    )


class PersistentRoutedMoE:
    def __init__(self):
        self.cta_m, self.cta_n, self.cta_k = 128, TILE, 256
        self.fc1_tiles = INTERMEDIATE // self.cta_m
        self.fc2_tiles = HIDDEN // self.cta_m
        self.fc1_k_tiles = HIDDEN // self.cta_k
        self.fc2_k_tiles = INTERMEDIATE // self.cta_k
        self.num_ab_stage = 6
        self.num_acc_stage = 4
        self.gather_lag = 2
        self.first_epilogue_warp = 4
        self.sf_vec_size = 32
        self.cta_group = tcgen05.CtaGroup.ONE
        self.num_acc_tmem_cols = self.cta_n * self.num_acc_stage
        # Both scale tensors occupy a full 128-row atom in TMEM.
        self.scale_tmem_cols = 4 * (self.cta_k // self.sf_vec_size)
        assert self.num_acc_tmem_cols + 2 * self.scale_tmem_cols <= TMEM_COLUMNS

    def _s2t_copy(self, smem: cute.Tensor, tmem: cute.Tensor):
        src, dst = cute.filter_zeros(smem), cute.filter_zeros(tmem)
        atom = cute.make_copy_atom(tcgen05.Cp4x32x128bOp(self.cta_group), self.sf_dtype)
        copy = tcgen05.make_s2t_copy(atom, dst)
        thread = copy.get_slice(0)
        desc = tcgen05.get_s2t_smem_desc_tensor(copy, thread.partition_S(src))
        return copy, desc, thread.partition_D(dst)

    @cute.jit
    def __call__(
        self,
        w1: cute.Tensor,
        s1: cute.Tensor,
        w2: cute.Tensor,
        s2: cute.Tensor,
        x: cute.Tensor,
        scales: cute.Tensor,
        intermediate: cute.Tensor,
        fc2_scales: cute.Tensor,
        stage_state: cute.Tensor,
        destinations: cute.Tensor,
        stage_stride: Int32,
        num_tiles: cute.Tensor,
        expert_ids: cute.Tensor,
        row_limits: cute.Tensor,
        token_ids: cute.Tensor,
        job_counter: cute.Tensor,
        tile_counters: cute.Tensor,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        self.a_dtype = cutlass.Float4E2M1FN
        self.b_dtype = cutlass.Float8E4M3FN
        self.sf_dtype = cutlass.Float8E8M0FNU
        padded_rows = intermediate.shape[0]

        def weights(w, s, m, k):
            a = cute.make_tensor(
                cute.recast_ptr(w.iterator, dtype=self.a_dtype),
                cute.make_ordered_layout((m, k, EXPERTS), order=(1, 0, 2)),
            )
            sf = cute.make_tensor(
                cute.recast_ptr(s.iterator, dtype=self.sf_dtype),
                blockscaled_utils.tile_atom_to_shape_SF(a.shape, self.sf_vec_size),
            )
            return a, sf

        a1, sfa1 = weights(w1, s1, INTERMEDIATE, HIDDEN)
        a2, sfa2 = weights(w2, s2, HIDDEN, INTERMEDIATE)
        b = cute.make_tensor(
            cute.recast_ptr(intermediate.iterator, dtype=self.b_dtype),
            cute.make_ordered_layout((padded_rows, INTERMEDIATE, 1), order=(1, 0, 2)),
        )
        # FC2 loads one 128-row scale atom per eight-row activation tile.
        sfb = cute.make_tensor(
            cute.recast_ptr(fc2_scales.iterator, dtype=self.sf_dtype),
            blockscaled_utils.tile_atom_to_shape_SF(
                (padded_rows // TILE * 128, INTERMEDIATE, 1),
                self.sf_vec_size,
            ),
        )
        scale_words = cute.make_tensor(
            cute.recast_ptr(scales.iterator, dtype=Uint32),
            cute.make_layout((x.shape[0], HIDDEN // 128), stride=(HIDDEN // 128, 1)),
        )
        fc2_words = cute.make_tensor(
            cute.recast_ptr(intermediate.iterator, dtype=Uint32),
            cute.make_layout(
                (padded_rows, INTERMEDIATE // 4), stride=(INTERMEDIATE // 4, 1)
            ),
        )
        a_major = LayoutEnum.from_tensor(a1).mma_major_mode()
        b_major = LayoutEnum.from_tensor(b).mma_major_mode()

        def make_mma(n):
            return sm100_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                a_major,
                b_major,
                self.sf_dtype,
                self.sf_vec_size,
                self.cta_group,
                (self.cta_m, n),
            )

        tiled_mma = make_mma(self.cta_n)
        tile_mnk = (self.cta_m, self.cta_n, self.cta_k)
        stages = self.num_ab_stage
        a_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, tile_mnk, cutlass.Int8, stages
        )
        b_staged = sm100_utils.make_smem_layout_b(
            tiled_mma, tile_mnk, self.b_dtype, stages
        )
        sfa_staged = blockscaled_utils.make_smem_layout_sfa(
            tiled_mma, tile_mnk, self.sf_vec_size, stages
        )
        # B scales use the whole 128-row atom even though only eight rows are live.
        tiled_mma_sfb = make_mma(128)
        sfb_shape = (self.cta_m, 128, self.cta_k)
        sfb_staged = blockscaled_utils.make_smem_layout_sfb(
            tiled_mma_sfb, sfb_shape, self.sf_vec_size, stages
        )
        op = cpasync.CopyBulkTensorTileG2SOp()
        a_smem_layout = cute.slice_(a_staged, (None, None, None, 0))
        sfa_smem_layout = cute.slice_(sfa_staged, (None, None, None, 0))
        b_smem_layout = cute.slice_(b_staged, (None, None, None, 0))
        sfb_smem_layout = cute.slice_(sfb_staged, (None, None, None, 0))

        def weight_tma(a, sf):
            atom, tensor = cute.nvgpu.make_tiled_tma_atom_A(
                op,
                a,
                a_smem_layout,
                tile_mnk,
                tiled_mma,
                internal_type=cutlass.Int8,
            )
            sf_atom, scales = cute.nvgpu.make_tiled_tma_atom_A(
                op,
                sf,
                sfa_smem_layout,
                tile_mnk,
                tiled_mma,
                internal_type=cutlass.Int16,
            )
            return atom, tensor, sf_atom, scales

        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            op, b, b_smem_layout, tile_mnk, tiled_mma
        )
        tma_atom_sfb, tma_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            op,
            sfb,
            sfb_smem_layout,
            sfb_shape,
            tiled_mma_sfb,
            internal_type=cutlass.Int16,
        )
        self.tma_bytes_a = cute.size_in_bytes(
            self.a_dtype, a_smem_layout
        ) + cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        self.tma_bytes_b = cute.size_in_bytes(
            self.b_dtype, b_smem_layout
        ) + cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        self.fused_kernel(
            tiled_mma,
            tiled_mma_sfb,
            weight_tma(a1, sfa1),
            weight_tma(a2, sfa2),
            (tma_atom_b, tma_b, tma_atom_sfb, tma_sfb),
            (num_tiles, expert_ids, row_limits, token_ids),
            (fc2_words, fc2_scales, (destinations, stage_state, stage_stride)),
            (x, scale_words),
            job_counter,
            tile_counters,
            (a_staged, b_staged, sfa_staged, sfb_staged),
        ).launch(
            grid=(ctas, 1, 1),
            block=(256, 1, 1),
            cluster=(1, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def fused_kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        fc1_weights: tuple,
        fc2_weights: tuple,
        fc2_inputs: tuple,
        routing: tuple,
        outputs: tuple,
        fc1_inputs: tuple,
        job_counter: cute.Tensor,
        tile_counters: cute.Tensor,
        smem_layouts: tuple,
    ):
        tma_atom_a1, mA1, tma_atom_sfa1, mSFA1 = fc1_weights
        tma_atom_a2, mA2, tma_atom_sfa2, mSFA2 = fc2_weights
        tma_atom_b, mB, tma_atom_sfb, mSFB = fc2_inputs
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        if warp_idx == 0:
            for atom in (
                tma_atom_a1,
                tma_atom_sfa1,
                tma_atom_a2,
                tma_atom_sfa2,
                tma_atom_b,
                tma_atom_sfb,
            ):
                cpasync.prefetch_descriptor(atom)

        ab_stages = self.num_ab_stage
        acc_stages = self.num_acc_stage

        @cute.struct
        class SharedStorage:
            ab_pipeline_bars: cute.struct.MemRange[Int64, ab_stages * 2]
            acc_pipeline_bars: cute.struct.MemRange[Int64, acc_stages * 2]
            tmem_base_ptr: Int32
            queue_full: cute.struct.MemRange[Int64, WORK_STAGES]
            queue_empty: cute.struct.MemRange[Int64, WORK_STAGES]
            jobs: cute.struct.MemRange[Int32, WORK_STAGES]

        smem = cutlass.memory.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        work_queue = (
            cute.make_tensor(storage.jobs.data_ptr(), cute.make_layout(WORK_STAGES)),
            storage.queue_full.data_ptr(),
            storage.queue_empty.data_ptr(),
        )
        ab_pipeline = PipelineAsync.create(
            barrier_storage=storage.ab_pipeline_bars.data_ptr(),
            num_stages=ab_stages,
            producer_group=CooperativeGroup(Agent.Thread, 2),
            consumer_group=CooperativeGroup(Agent.Thread),
            defer_sync=True,
        )
        ab_full_bar = ab_pipeline.sync_object_full.barrier_storage
        ab_empty_bar = ab_pipeline.sync_object_empty.barrier_storage
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_pipeline_bars.data_ptr(),
            num_stages=acc_stages,
            producer_group=CooperativeGroup(Agent.Thread),
            consumer_group=CooperativeGroup(Agent.Thread, 128),
            defer_sync=True,
        )
        if warp_idx == 0:
            with cute.arch.elect_one():
                for j in cutlass.range_constexpr(WORK_STAGES):
                    cute.arch.mbarrier_init(work_queue[1] + j, 1)
                    # The activation warp, MMA warp and four epilogue warps.
                    cute.arch.mbarrier_init(work_queue[2] + j, 6)
        pipeline_init_arrive(cluster_shape_mn=None, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=None)
        a, b, sfa, sfb = smem_layouts
        sA = smem.allocate_tensor(cutlass.Int8, a.outer, 128, a.inner)
        sB = smem.allocate_tensor(self.b_dtype, b.outer, 128, b.inner)
        sSFA = smem.allocate_tensor(self.sf_dtype, sfa, 128)
        sSFB = smem.allocate_tensor(self.sf_dtype, sfb, 128)

        # The first job is claimed too, not fixed per CTA: every resident CTA
        # could otherwise wait in FC2 for a producer that isn't scheduled. This
        # claim doesn't need the routing. A second one here would give each CTA
        # two neighbouring jobs, which is slower with few tiles.
        first_job = Int32(0)
        if tidx == 0:
            first_job = cute.arch.atomic_add(job_counter.iterator, Int32(1))
        # Routing determines both the live queue length and the expert IDs.
        cute.arch.griddepcontrol_wait()
        num_tiles, expert_ids, row_limits, token_ids = routing
        tiles = num_tiles[0]
        fc1_jobs = tiles * self.fc1_tiles
        total_jobs = fc1_jobs + tiles * self.fc2_tiles
        thr_mma = tiled_mma.get_slice(Int32(0))
        tmem_addr = storage.tmem_base_ptr.ptr
        acc_shape = tiled_mma.partition_shape_C((self.cta_m, self.cta_n))
        acc_layout = tiled_mma.make_fragment_C(
            cute.append(acc_shape, self.num_acc_stage)
        ).layout

        def partition(atom, tensor, smem_tensor, shape, partition_operand):
            tile = cute.local_tile(tensor, shape, (None, None, None))
            return cpasync.tma_partition(
                atom,
                0,
                cute.make_layout(1),
                cute.group_modes(smem_tensor, 0, 3),
                cute.group_modes(partition_operand(tile), 0, 3),
            )

        if warp_idx == 0:
            mk = self.cta_m, self.cta_k
            tAsA, tAgA1 = partition(tma_atom_a1, mA1, sA, mk, thr_mma.partition_A)
            _, tAgA2 = partition(tma_atom_a2, mA2, sA, mk, thr_mma.partition_A)
            tAsSFA, tAgSFA1 = partition(
                tma_atom_sfa1, mSFA1, sSFA, mk, thr_mma.partition_A
            )
            _, tAgSFA2 = partition(tma_atom_sfa2, mSFA2, sSFA, mk, thr_mma.partition_A)
            self.weight_warp(
                first_job,
                work_queue,
                expert_ids,
                fc1_jobs,
                total_jobs,
                job_counter,
                ab_full_bar,
                ab_empty_bar,
                (tma_atom_a1, tAgA1, tma_atom_sfa1, cute.filter_zeros(tAgSFA1)),
                (tma_atom_a2, tAgA2, tma_atom_sfa2, cute.filter_zeros(tAgSFA2)),
                tAsA,
                cute.filter_zeros(tAsSFA),
            )
        elif warp_idx == 1:
            nk = self.cta_n, self.cta_k
            tBsB, tBgB = partition(tma_atom_b, mB, sB, nk, thr_mma.partition_B)
            tBsSFB, tBgSFB = partition(
                tma_atom_sfb,
                mSFB,
                sSFB,
                (128, self.cta_k),
                tiled_mma_sfb.get_slice(Int32(0)).partition_B,
            )
            self.activation_warp(
                (tma_atom_b, tBsB, tBgB),
                (tma_atom_sfb, cute.filter_zeros(tBsSFB), cute.filter_zeros(tBgSFB)),
                sB,
                sSFB,
                ab_full_bar,
                ab_empty_bar,
                row_limits,
                token_ids,
                fc1_inputs,
                tile_counters,
                work_queue,
                fc1_jobs,
            )
        elif warp_idx == 2:
            # Only the MMA and epilogue warps need the published TMEM address.
            cute.arch.barrier(barrier_id=BAR_TMEM_ALLOC, number_of_threads=32 + 128)
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_addr)
            tCtAcc_base = cute.make_tensor(tmem_ptr, acc_layout)
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            tCtSFA = cute.make_tensor(
                cute.recast_ptr(tmem_ptr + self.num_acc_tmem_cols, dtype=self.sf_dtype),
                blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma,
                    tiled_mma.shape_mnk,
                    self.sf_vec_size,
                    cute.slice_(sSFA.layout, (None, None, None, 0)),
                ),
            )
            tCtSFB = cute.make_tensor(
                cute.recast_ptr(
                    tmem_ptr + self.num_acc_tmem_cols + self.scale_tmem_cols,
                    dtype=self.sf_dtype,
                ),
                blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma,
                    tiled_mma.shape_mnk,
                    self.sf_vec_size,
                    cute.slice_(sSFB.layout, (None, None, None, 0)),
                ),
            )
            copy_sfa, tCsSFA_s2t, tCtSFA_s2t = self._s2t_copy(sSFA, tCtSFA)
            copy_sfb, tCsSFB_s2t, tCtSFB_s2t = self._s2t_copy(sSFB, tCtSFB)
            ab_state = make_pipeline_state(PipelineUserType.Consumer, self.num_ab_stage)
            acc_state = make_pipeline_state(
                PipelineUserType.Producer, self.num_acc_stage
            )
            queue_read = make_pipeline_state(PipelineUserType.Consumer, WORK_STAGES)
            job = self.read_work(work_queue, queue_read.index, queue_read.phase)
            queue_read.advance()
            while job >= 0:
                k_tiles = Int32(self.fc2_k_tiles)
                if job < fc1_jobs:
                    k_tiles = Int32(self.fc1_k_tiles)
                acc_pipeline.producer_acquire(acc_state)
                tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
                for k_tile in cutlass.range(k_tiles, unroll=1):
                    cute.arch.mbarrier_wait(
                        ab_full_bar + ab_state.index, ab_state.phase
                    )
                    cute.copy(
                        copy_sfa,
                        tCsSFA_s2t[(None, None, None, None, ab_state.index)],
                        tCtSFA_s2t,
                    )
                    cute.copy(
                        copy_sfb,
                        tCsSFB_s2t[(None, None, None, None, ab_state.index)],
                        tCtSFB_s2t,
                    )
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        [tCrA[(None, None, None, ab_state.index)], tCtSFA],
                        [tCrB[(None, None, None, ab_state.index)], tCtSFB],
                        tCtAcc,
                    )
                    with cute.arch.elect_one():
                        tcgen05.commit(
                            ab_empty_bar + ab_state.index, None, self.cta_group
                        )
                    ab_state.advance()
                acc_pipeline.producer_commit(acc_state)
                acc_state.advance()
                job = self.read_work(work_queue, queue_read.index, queue_read.phase)
                queue_read.advance()
        elif warp_idx >= self.first_epilogue_warp:
            if warp_idx == self.first_epilogue_warp:
                cute.arch.alloc_tmem(TMEM_COLUMNS, tmem_addr)
                cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.barrier(barrier_id=BAR_TMEM_ALLOC, number_of_threads=32 + 128)
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_addr)
            self.epilogue(
                tidx - 32 * self.first_epilogue_warp,
                cute.make_tensor(tmem_ptr, acc_layout),
                acc_pipeline,
                tiled_mma,
                row_limits,
                outputs,
                tile_counters,
                work_queue,
                fc1_jobs,
            )

        # All four epilogue warps must finish reading TMEM before its owner frees it.
        cute.arch.barrier()
        if warp_idx == self.first_epilogue_warp:
            tmem_ptr = cute.arch.retrieve_tmem_ptr(Float32, 16, tmem_addr)
            cute.arch.dealloc_tmem(tmem_ptr, TMEM_COLUMNS)

    @cute.jit
    def routing_tile(self, job: Int32, fc1_jobs: Int32, total_jobs: Int32) -> Int32:
        tile = Int32(0)
        if job < fc1_jobs:
            tile = job // self.fc1_tiles
        elif job < total_jobs:
            tile = (job - fc1_jobs) // self.fc2_tiles
        return tile

    @cute.jit
    def load_weights(self, weights, coord, stage, destination):
        ab_full_bar, ab_empty_bar, tAsA, tAsSFA = destination
        atom, gA, sf_atom, gSFA = weights
        cute.arch.mbarrier_wait(ab_empty_bar + stage.index, stage.phase)
        full = ab_full_bar + stage.index
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(full, self.tma_bytes_a)
        cute.copy(
            atom,
            gA[coord],
            tAsA[(None, stage.index)],
            tma_bar_ptr=full,
            cache_policy=Int64(EVICT_FIRST),
        )
        cute.copy(
            sf_atom,
            gSFA[coord],
            tAsSFA[(None, stage.index)],
            tma_bar_ptr=full,
            cache_policy=Int64(EVICT_FIRST),
        )

    @cute.jit
    def weight_warp(
        self,
        first_job: Int32,
        work_queue: tuple,
        expert_ids: cute.Tensor,
        fc1_jobs: Int32,
        total_jobs: Int32,
        job_counter: cute.Tensor,
        ab_full_bar: cute.Pointer,
        ab_empty_bar: cute.Pointer,
        fc1_weights: tuple,
        fc2_weights: tuple,
        tAsA: cute.Tensor,
        tAsSFA: cute.Tensor,
    ):
        jobs, queue_full, queue_empty = work_queue
        lane = cute.arch.lane_idx()
        destination = ab_full_bar, ab_empty_bar, tAsA, tAsSFA
        state = make_pipeline_state(PipelineUserType.Producer, self.num_ab_stage)
        queue_write = make_pipeline_state(PipelineUserType.Producer, WORK_STAGES)
        job = cute.arch.shuffle_sync(first_job, 0)
        expert = expert_ids[self.routing_tile(job, fc1_jobs, total_jobs)]
        claimed_job = Int32(0)
        if lane == 0:
            claimed_job = cute.arch.atomic_add(job_counter.iterator, Int32(1))
        while job < total_jobs:
            next_job = cute.arch.shuffle_sync(claimed_job, 0)
            if lane == 0:
                claimed_job = cute.arch.atomic_add(job_counter.iterator, Int32(1))
            next_expert = expert_ids[self.routing_tile(next_job, fc1_jobs, total_jobs)]
            cute.arch.mbarrier_wait(queue_empty + queue_write.index, queue_write.phase)
            if lane == 0:
                jobs[queue_write.index] = job
                cute.arch.mbarrier_arrive(queue_full + queue_write.index)
            queue_write.advance()
            if job < fc1_jobs:
                m_tile = job % self.fc1_tiles
                for k_tile in cutlass.range(self.fc1_k_tiles, unroll=1):
                    self.load_weights(
                        fc1_weights, (None, m_tile, k_tile, expert), state, destination
                    )
                    state.advance()
            else:
                m_tile = (job - fc1_jobs) % self.fc2_tiles
                for k_tile in cutlass.range_constexpr(self.fc2_k_tiles):
                    self.load_weights(
                        fc2_weights, (None, m_tile, k_tile, expert), state, destination
                    )
                    state.advance()
            job = next_job
            expert = next_expert
        # Each CTA claims once per job it runs and twice more. The last claim
        # of all resets the counter for the next launch.
        last_claim = total_jobs + 2 * cute.arch.grid_dim()[0] - 1
        if (lane == 0) & (claimed_job == last_claim):
            cute.arch.store(job_counter.iterator, Int32(0))
        cute.arch.mbarrier_wait(queue_empty + queue_write.index, queue_write.phase)
        if lane == 0:
            jobs[queue_write.index] = Int32(-1)
            cute.arch.mbarrier_arrive(queue_full + queue_write.index)
        # The shared sender can start setup. Its wait keeps the reduction
        # behind the last FC2 stores.
        cute.arch.griddepcontrol_launch_dependents()
        for _ in cutlass.range(self.num_ab_stage, unroll=1):
            cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
            state.advance()

    @cute.jit
    def read_work(self, work_queue: tuple, index: Int32, phase: Int32) -> Int32:
        # Keep the state advance in the caller so CuTe carries it across iterations.
        jobs, queue_full, queue_empty = work_queue
        cute.arch.mbarrier_wait(queue_full + index, phase)
        job = jobs[index]
        # All lanes must read the job before lane 0 returns the slot.
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            cute.arch.mbarrier_arrive(queue_empty + index)
        return job

    @cute.jit
    def activation_warp(
        self,
        activation: tuple,
        scales: tuple,
        sB: cute.Tensor,
        sSFB: cute.Tensor,
        ab_full_bar: cute.Pointer,
        ab_empty_bar: cute.Pointer,
        row_limits: cute.Tensor,
        token_ids: cute.Tensor,
        fc1_inputs: tuple,
        tile_counters: cute.Tensor,
        work_queue: tuple,
        fc1_jobs: Int32,
    ):
        tma_atom_b, tBsB, tBgB = activation
        tma_atom_sfb, tBsSFB, tBgSFB = scales
        inputs, scale_words = fc1_inputs
        lane = cute.arch.lane_idx()
        stages = self.num_ab_stage
        gather_lag = self.gather_lag
        row_bytes = self.cta_k
        chunks = row_bytes // 16
        atoms = self.cta_k // 128
        b_stage_bytes = self.cta_n * row_bytes
        sf_stage_bytes = 512 * atoms
        per_lane = self.cta_n * chunks // 32
        sf_per_lane = cute.ceil_div(self.cta_n * atoms, 32)
        input_rows = cute.make_rmem_tensor((per_lane,), Int32)
        scale_rows = cute.make_rmem_tensor((sf_per_lane,), Int32)
        k_bytes = HIDDEN
        k_words = HIDDEN // 128
        state = make_pipeline_state(PipelineUserType.Producer, stages)
        queue_read = make_pipeline_state(PipelineUserType.Consumer, WORK_STAGES)
        groups_issued = Int32(0)
        job = self.read_work(work_queue, queue_read.index, queue_read.phase)
        queue_read.advance()
        self.gather_rows(input_rows, scale_rows, job, fc1_jobs, row_limits, token_ids)
        while job >= 0:
            if job < fc1_jobs:
                for k_tile in cutlass.range(self.fc1_k_tiles, unroll=1):
                    cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
                    for j in cutlass.range_constexpr(sf_per_lane):
                        u = lane + 32 * j
                        if scale_rows[j] >= 0:
                            r = u // atoms
                            atom = u - r * atoms
                            gather(
                                sSFB.iterator
                                + state.index * sf_stage_bytes
                                + atom * 512
                                + r * 16,
                                scale_words.iterator
                                + scale_rows[j] * k_words
                                + k_tile * atoms
                                + atom,
                                4,
                            )
                    for j in cutlass.range_constexpr(per_lane):
                        if input_rows[j] >= 0:
                            u = lane + 32 * j
                            r = u // chunks
                            c = u - r * chunks
                            # Explicit 128-byte swizzling lets ptxas hoist the shifts
                            # out of the K loop. Keep the resulting pointer unswizzled.
                            linear = (
                                sB.iterator.toint()
                                + state.index * b_stage_bytes
                                + (c // 8) * (self.cta_n * 128)
                                + r * 128
                                + (c % 8) * 16
                            )
                            gather(
                                cute.make_ptr(
                                    sB.iterator.dtype,
                                    linear ^ (((linear >> 7) & 7) << 4),
                                    cute.AddressSpace.smem,
                                    assumed_align=16,
                                ),
                                inputs.iterator
                                + input_rows[j] * k_bytes
                                + k_tile * row_bytes
                                + c * 16,
                                16,
                            )
                    cute.arch.cp_async_commit_group()
                    if groups_issued >= gather_lag:
                        cute.arch.cp_async_wait_group(gather_lag)
                        # MMA reads the gathered activations through the async proxy.
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            stage = (state.index + stages - gather_lag) % stages
                            cute.arch.mbarrier_arrive(ab_full_bar + stage)
                    groups_issued += 1
                    state.advance()
            else:
                n_tile = (job - fc1_jobs) // self.fc2_tiles
                fc1_done = tile_counters.iterator + n_tile
                count = cute.arch.load(fc1_done, Int32, sem="acquire", scope="gpu")
                while count < self.fc1_tiles:  # Back off between polls.
                    prims.nanosleep(100)
                    count = cute.arch.load(fc1_done, Int32, sem="acquire", scope="gpu")
                # Make the FC1 stores visible to FC2's TMA loads.
                cute.arch.fence_proxy("async.global")
                for k_tile in cutlass.range_constexpr(self.fc2_k_tiles):
                    cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            ab_full_bar + state.index, self.tma_bytes_b
                        )
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, n_tile, k_tile, 0)],
                        tBsB[(None, state.index)],
                        tma_bar_ptr=ab_full_bar + state.index,
                    )
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB[(None, n_tile, k_tile, 0)],
                        tBsSFB[(None, state.index)],
                        tma_bar_ptr=ab_full_bar + state.index,
                    )
                    state.advance()
            next_job = self.read_work(work_queue, queue_read.index, queue_read.phase)
            queue_read.advance()
            if job < fc1_jobs:
                if next_job >= 0 and next_job < fc1_jobs:
                    self.gather_rows(
                        input_rows,
                        scale_rows,
                        next_job,
                        fc1_jobs,
                        row_limits,
                        token_ids,
                    )
                else:
                    # FC2 may depend on our own last FC1 tile.
                    cute.arch.cp_async_wait_group(0)
                    for j in cutlass.range_constexpr(gather_lag):
                        cute.arch.fence_proxy("async.shared", space="cta")
                        cute.arch.sync_warp()
                        with cute.arch.elect_one():
                            stage = (state.index + stages - gather_lag + j) % stages
                            cute.arch.mbarrier_arrive(ab_full_bar + stage)
            job = next_job
        for _ in cutlass.range(stages, unroll=1):
            cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
            state.advance()

    @cute.jit
    def gather_rows(self, input_rows, scale_rows, job, fc1_jobs, row_limits, token_ids):
        lane = cute.arch.lane_idx()
        chunks = self.cta_k // 16
        atoms = self.cta_k // 128
        for j in cutlass.range_constexpr(cute.size(input_rows)):
            input_rows[j] = Int32(-1)
        for j in cutlass.range_constexpr(cute.size(scale_rows)):
            scale_rows[j] = Int32(-1)
        if job >= 0 and job < fc1_jobs:
            n_tile = job // self.fc1_tiles
            row0 = n_tile * self.cta_n
            limit = row_limits[n_tile]
            for j in cutlass.range_constexpr(cute.size(input_rows)):
                r = (lane + 32 * j) // chunks
                row = token_ids[row0 + r]
                if row0 + r < limit:
                    input_rows[j] = row
            for j in cutlass.range_constexpr(cute.size(scale_rows)):
                u = lane + 32 * j
                r = u // atoms
                if u < self.cta_n * atoms:
                    row = token_ids[row0 + r]
                    if row0 + r < limit:
                        scale_rows[j] = row

    @cute.jit
    def epilogue(
        self,
        epi_tid: Int32,
        tCtAcc_base: cute.Tensor,
        acc_pipeline,
        tiled_mma: cute.TiledMma,
        row_limits: cute.Tensor,
        outputs: tuple,
        tile_counters: cute.Tensor,
        work_queue: tuple,
        fc1_jobs: Int32,
    ):
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k),
            LayoutEnum.COL_MAJOR,
            cutlass.BFloat16,
            Float32,
            (self.cta_m, self.cta_n),
            False,
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(
            copy_atom_t2r, tCtAcc_base[((None, None), 0, 0, 0)]
        )
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tid)
        tDtAcc_base = thr_copy_t2r.partition_S(tCtAcc_base[((None, None), 0, 0, None)])
        destinations, stage_state, stage_stride = outputs[2]
        stage = Int32(load_volatile_u32(stage_state.iterator + NEXT_STAGE))
        stage_offset = stage * stage_stride
        coord_c = cute.make_identity_tensor((HIDDEN, row_limits.shape[0] * TILE, 1))
        tCcC = tiled_mma.get_slice(Int32(0)).partition_C(
            cute.local_tile(coord_c, (self.cta_m, self.cta_n), (None, None, None))
        )
        tDcC_all = thr_copy_t2r.partition_D(
            tCcC[((None, None), 0, 0, None, None, None)]
        )
        tDrAcc = cute.make_rmem_tensor(
            tDcC_all[(None, None, None, 0, 0, 0)].shape, Float32
        )
        state = make_pipeline_state(PipelineUserType.Consumer, self.num_acc_stage)
        queue_read = make_pipeline_state(PipelineUserType.Consumer, WORK_STAGES)
        job = self.read_work(work_queue, queue_read.index, queue_read.phase)
        queue_read.advance()
        while job >= 0:
            acc_pipeline.consumer_wait(state)
            cute.copy(
                tiled_copy_t2r,
                tDtAcc_base[(None, None, None, state.index)],
                tDrAcc,
            )
            cute.arch.fence_view_async_tmem_load()
            acc_pipeline.consumer_release(state)
            state.advance()
            if job < fc1_jobs:
                n_tile = job // self.fc1_tiles
                m_tile = job % self.fc1_tiles
                self.store_fc1(tDrAcc, outputs, row_limits, n_tile, m_tile)
                # One lane publishes the stores of all four warps.
                cute.arch.barrier(barrier_id=BAR_FC1_STORE, number_of_threads=128)
                if epi_tid == 0:
                    cute.arch.fence_proxy("async.global")
                    cute.arch.red(
                        tile_counters.iterator + n_tile,
                        Uint32(1),
                        op="add",
                        dtype="u32",
                        sem="release",
                        scope="gpu",
                    )
            else:
                n_tile = (job - fc1_jobs) // self.fc2_tiles
                m_tile = (job - fc1_jobs) % self.fc2_tiles
                self.store_fc2(
                    tDrAcc,
                    tDcC_all[(None, None, None, m_tile, n_tile, 0)],
                    destinations,
                    stage_offset,
                    row_limits[n_tile],
                )
            job = self.read_work(work_queue, queue_read.index, queue_read.phase)
            queue_read.advance()

    @cute.jit
    def store_fc1(self, tDrAcc, outputs, row_limits, n_tile, m_tile):
        fc2_words, fc2_scales, _ = outputs
        warp = (
            cute.arch.make_warp_uniform(cute.arch.warp_idx()) - self.first_epilogue_warp
        )
        lane = cute.arch.lane_idx()
        row0 = n_tile * TILE
        valid = row_limits[n_tile] - row0
        # A warp owns 32 logical channels after undoing the TRT-LLM row shuffle.
        # TMEM supplies two tokens for each of four channels to each lane.
        for i in cutlass.range_constexpr(8):
            pos = cute.arch.fmax(tDrAcc[i], Float32(0.0), ftz=True)
            tDrAcc[i] = pos * pos
        a = cute.arch.fmax(tDrAcc[0], tDrAcc[2], ftz=True)
        b = cute.arch.fmax(tDrAcc[1], tDrAcc[3], ftz=True)
        for j in cutlass.range_constexpr(2, 4):
            a = cute.arch.fmax(a, tDrAcc[2 * j], ftz=True)
            b = cute.arch.fmax(b, tDrAcc[2 * j + 1], ftz=True)
        for shift in cutlass.range_constexpr(4, 1, -1):
            a = cute.arch.fmax(a, cute.arch.shuffle_sync_bfly(a, 1 << shift), ftz=True)
            b = cute.arch.fmax(b, cute.arch.shuffle_sync_bfly(b, 1 << shift), ftz=True)
        packed_scales = pack_ue8m0_scales(a, b)
        for t in cutlass.range_constexpr(2):
            token = (lane % 4) * 2 + t
            if token < valid:
                code = (packed_scales >> Uint32(8 * t)) & Uint32(255)
                # After /448, finite scales never reach code 254 (subnormal inverse).
                inverse_bits = (Uint32(254) - code) << Uint32(23)
                lo = quantize_e4m3x2(tDrAcc[t], tDrAcc[2 + t], inverse_bits)
                hi = quantize_e4m3x2(tDrAcc[4 + t], tDrAcc[6 + t], inverse_bits)
                word = m_tile * 32 + warp * 8 + lane // 4
                fc2_words[row0 + token, word] = Uint32(lo) | (Uint32(hi) << Uint32(16))
                if lane < 4:
                    fc2_scales[n_tile, m_tile * 512 + token * 16 + warp] = Uint8(code)

    @cute.jit
    def store_fc2(self, tDrAcc, tDcC, destinations, stage_offset, row_limit):
        tDrC = cute.make_rmem_tensor(tDrAcc.shape, cutlass.BFloat16)
        tDrC.store(tDrAcc.load().to(cutlass.BFloat16))
        # The 16dp256b TMEM load interleaves two adjacent rows. Undoing
        # TRT-LLM's weight shuffle puts four channels of each row together.
        assert cute.size(tDrC) == 8
        first = tDcC[0][1]
        channel = (tDcC[0][0] & -32) | ((tDcC[0][0] & 7) << 2)
        offset = 2 * Int64(stage_offset + channel)
        words = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        words.store(load_global_u32x4(destinations.iterator + first))
        ptrs = cute.recast_tensor(words, Int64)
        bits = cute.recast_tensor(tDrC, Uint16)
        for j in cutlass.range_constexpr(2):
            if first + j < row_limit:
                lo = Uint32(bits[j]) | (Uint32(bits[j + 2]) << Uint32(16))
                hi = Uint32(bits[j + 4]) | (Uint32(bits[j + 6]) << Uint32(16))
                store_global_u32x2(
                    ptrs[j] + offset,
                    (sanitize_negative_zero_u32(lo), sanitize_negative_zero_u32(hi)),
                )


def supports_persistent_moe(config: FusedMoEConfig) -> bool:
    """The kernel reads fixed-size, TP-sharded, shuffled MXFP4 experts."""
    return (
        config.tp_size == PERSISTENT_MOE_TP
        and config.pcp_size == 1
        and config.num_experts == config.num_local_experts == EXPERTS
        and config.experts_per_token == TOP_K
        and config.hidden_dim == config.hidden_dim_unpadded == HIDDEN
        and config.intermediate_size_per_partition
        == config.intermediate_size_per_partition_unpadded
        == INTERMEDIATE
        and config.in_dtype == torch.bfloat16
        and not config.is_lora_enabled
        and not config.moe_parallel_config.enable_eplb
        and not envs.VLLM_BATCH_INVARIANT
    )


@cache
def compiled_moe():
    """One specialization for all token counts and grid sizes."""
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Compile the routed experts before CUDA graph capture")
    num_tokens = cute.sym_int32()
    padded_rows = cute.sym_int32(divisibility=TILE)

    def matrix(dtype, m, n, align=16):
        return make_fake_tensor(dtype, (m, n), (n, 1), assumed_align=align)

    routing_and_counters = [
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4)
        for _ in range(6)
    ]

    return cute.compile(
        PersistentRoutedMoE(),
        matrix(Uint8, EXPERTS * INTERMEDIATE, HIDDEN // 2, 32),
        matrix(Uint8, EXPERTS * INTERMEDIATE, HIDDEN // 32),
        matrix(Uint8, EXPERTS * HIDDEN, INTERMEDIATE // 2, 32),
        matrix(Uint8, EXPERTS * HIDDEN, INTERMEDIATE // 32),
        matrix(Uint8, num_tokens, HIDDEN),
        matrix(Uint8, num_tokens, HIDDEN // 32),
        matrix(Uint8, padded_rows, INTERMEDIATE),
        matrix(Uint8, cute.sym_int32(), FC2_SCALE_BYTES),
        make_fake_tensor(Int32, (2,), (1,), assumed_align=4),
        make_fake_tensor(Int64, (cute.sym_int32(),), (1,), assumed_align=16),
        Int32(1),
        *routing_and_counters,
        Int32(1),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def max_ctas(num_tokens: int, tile_n: int) -> int:
    """The routed MoE op's bound on the CTAs of `num_tokens` tokens
    (TRT-LLM's `getMaxNumCtasInBatchDim`): one per expert for the first 256
    routes, one per `tile_n` after."""
    routes = num_tokens * TOP_K
    filled = min(EXPERTS, routes)
    return filled + (routes - filled) // tile_n


def routed_moe(
    x: torch.Tensor,
    scales: torch.Tensor,
    w1: torch.Tensor,
    s1: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    slot,
    job_counter: torch.Tensor,
    tile_counters: torch.Tensor,
    destinations: torch.Tensor,
    stage_state: torch.Tensor,
    stage_stride: int,
) -> None:
    """Store live FC2 rows at their destinations. Zero tile_counters before each
    call. job_counter starts at zero and each call resets it. The next call claims
    from it before its PDL wait, so between two calls that share a job_counter
    some kernel must wait for the first one."""
    num_tokens = x.shape[0]
    max_tiles = max_ctas(num_tokens, TILE)
    padded_rows = max_tiles * TILE
    assert x.shape == (num_tokens, HIDDEN) and x.dtype == torch.float8_e4m3fn
    assert scales.shape == (num_tokens, HIDDEN // 32)
    assert (
        slot.tile_n == TILE
        and slot.expanded_idx_to_permuted_idx.numel() == num_tokens * TOP_K
    )
    assert slot.num_non_exiting_ctas.numel() == 1
    assert slot.cta_idx_xy_to_batch_idx.numel() >= max_tiles
    assert slot.cta_idx_xy_to_mn_limit.numel() >= max_tiles
    assert slot.permuted_idx_to_token_idx.numel() >= padded_rows
    assert job_counter.numel() == 1 and tile_counters.numel() >= max_tiles
    assert destinations.numel() >= padded_rows
    if num_tokens:
        compiled_moe()(
            w1.view(torch.uint8).view(EXPERTS * INTERMEDIATE, -1),
            s1.view(torch.uint8).view(EXPERTS * INTERMEDIATE, -1),
            w2.view(torch.uint8).view(EXPERTS * HIDDEN, -1),
            s2.view(torch.uint8).view(EXPERTS * HIDDEN, -1),
            x.view(torch.uint8),
            scales,
            scales.new_empty((padded_rows, INTERMEDIATE)),
            scales.new_empty((max_tiles, FC2_SCALE_BYTES)),
            stage_state,
            destinations,
            stage_stride,
            slot.num_non_exiting_ctas,
            slot.cta_idx_xy_to_batch_idx,
            slot.cta_idx_xy_to_mn_limit,
            slot.permuted_idx_to_token_idx,
            job_counter,
            tile_counters,
            # Leave more SMs for the shared expert at small batch sizes.
            128 if num_tokens <= 18 else 140,
        )
