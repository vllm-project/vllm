# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Router-First SM103 Cluster Split-K DSMEM Head-Push GEMM + 4-Warp Overlapped Zero-P1 Early-PDL OwnerA2AStage.

Design:
  1. Router-First weight packing: w_head_576 [576, 7168] = cat([w_rot(112), zeros(16), w_lat(448)]).
     bidx 0..1 compute & push FP32 router logits FIRST over MNNVL so 4W Zero-P1 OwnerA2AStage wakes up
     Warps 0..3 Top-16 routing immediately while bidx 2..8 stream BF16 latents concurrently!
  2. Hoisted epilogue addressing: cur, nbytes, and every unicast destination address (peer_uc[q] + slot)
     are computed BEFORE waiting on bar_mma_epilog (100% hidden behind MMA mainloop, 0 div/ld in critical path!).
  3. Supports mma_n in (16, 32, 64) so M=64 can run at sk=4 (mma_n=16).
  4. MoeHeadOwnerA2AStage4WZeroP1Kernel:
       - Worker CTAs skip Phase 1 completely (no griddepcontrol_wait -> overlaps with DsmemPushGemm epilogue!).
       - Phase 2a: All 224 threads poll all 8 peers' router logits into logits_smem -> barrier().
       - Phase 2b || Phase 3 OVERLAPPED:
           * Warps 0..3: 4-warp parallel Top-16 routing + WP896 slot_map/hist!
           * Warps 4..7: Poll all 8 peers' 224 latent blocks + register-direct NVFP4 quant + trailing pad!
       - Early-PDL: barrier() -> griddepcontrol_launch_dependents() (wakes GenphaseTokenComm!) -> THEN clear_dirty_stages!
       - Rotator CTA (bidx == m_own): griddepcontrol_wait() FIRST (guarantees all DsmemPushGemm CTAs exited)
         -> arrivals == m_own -> rotate flags -> griddepcontrol_launch_dependents().
"""

from __future__ import annotations

import functools
import struct
from typing import Any

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Int64
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack, make_ptr
from cutlass.experimental import primitives as prims

from . import lamport_ar as _lam
from .lamport_allgather import (
    sanitize_f32,
)
from .lamport_ar import (
    mbarrier_test_wait_acquire_cluster,
)
from .bf16_ar_push_gemm import (
    OWNER_RANK,
    SplitKTactic,
    _AB_BUFFER_ALIGN_BYTES,
    _AB_ELEMENT_BYTES,
    _CARVEOUT_132K_MIN_BYTES,
    _CARVEOUT_132K_PAD_BYTES,
    _CTA_K,
    _EPILOG_BARRIER_ID,
    _EVICT_FIRST,
    _FP32_BYTES,
    _MAILBOX_ALIGN_BYTES,
    _MBARRIER_BYTES,
    _SMEM_CAPACITY_BYTES,
    _TMEM_POINTER_BYTES,
    _TRANSPOSE_ALIGN_BYTES,
    _align_up,
    _load_shared_f32x4,
    _load_shared_u32x4,
    _mbarrier_test_wait_cta,
    _store_shared_remote_v4,
)
from . import (
    moe_head_shard as _mhs,
)
from .helix_head_owner_a2a_stage import (
    LATENT_ROWS,
    ROUTER_ROWS,
    _NUM_WARPS,
    _THREADS,
    MoeHeadOwnerA2AStage4WKernel,
    MoeHeadOwnerA2AStageKernel,
    _bar_sync_w03,
    _lds_i32,
    _nvfp4_quant_regs,
    _sts_v4_b32,
)
from .route_ptx import (
    _div_rn_f32,
    _lds_b32,
    _renormalize,
    _sts_b32,
    _unit_scale_fast_path,
    _warp_sum_f32,
)
from .route_tail import (
    _CAND_BYTES,
    _WIDE_BIAS_WORDS,
    NUM_EXPERTS,
    TOP_K,
    _count_greater4,
    _f32_bits,
    _ld_nc_v4_f32,
    _lds_b64_or_zero,
    _lds_f32,
    _rcp_approx_ftz,
    _st_global_b32,
    _sts_v4_f32,
    _syncwarp,
)
from .dep_nvfp4_stage import _ld_global_i32, _load_rows, _physical_slot, eplb_pointers

HEAD_N_PAD = 576        # Router-First: 112 router + 16 pad (bidx 0..1) + 448 latent (bidx 2..8) = 9 x 64 M-tiles!
ROUTER_TILES = 2        # bidx 0..1 -> cols 0..111 valid FP32 router logits (28 x 16B vecs)
ROUTER_VALID_VECS = 28
OWN_VECS = 84           # 28 router + 56 latent 16B vecs per rank
ROW_BYTES = 8 * OWN_VECS * 16  # 10752 B per local token
MAX_M = 384


def select_head_dsmem_tactic(m_group: int) -> tuple[SplitKTactic, bool] | None:
    """Select the MNNVL tactic + pdl_in_epilog flag for m_group, or None for fallback."""
    import os
    from vllm.k31_genphase import _environment

    if m_group == 64:
        if _environment.get("TLLM_K31_L6_HEAD_DSMEM_M64_N16", "0").strip() == "1":
            return (SplitKTactic(64, 16, 4, 5), False)
        return (SplitKTactic(64, 32, 4, 6), True)
    if m_group == 128:
        if _environment.get("TLLM_K31_L6_HEAD_DSMEM_72CTA", "0").strip() == "1":
            return (SplitKTactic(64, 64, 4, 5), True)
        return (SplitKTactic(64, 32, 4, 6), True)
    if m_group in (72, 96):
        return (SplitKTactic(64, 32, 4, 6), True)
    if m_group in (48, 144):
        return (SplitKTactic(64, 48, 4, 6), True)
    if m_group in (288, 384):
        # A four-way split needs more CTAs than one wave holds.
        return (SplitKTactic(64, 64, 2, 6), True)
    if m_group in (192, 240, 256):
        if _environment.get("TLLM_K31_L6_HEAD_DSMEM_M256_SK1", "0").strip() == "1":
            return (SplitKTactic(64, 64, 1, 6), True)
        if _environment.get("TLLM_K31_L6_HEAD_DSMEM_72CTA", "0").strip() == "1":
            return (SplitKTactic(64, 64, 2, 6), True)
        return (SplitKTactic(64, 64, 4, 5), True)
    return None


def precompile_head_dsmem_push(use_pdl: bool = True, device_index: int = 0) -> None:
    """Precompile the head push kernels outside CUDA graph capture."""
    for m_g in (64, 128, 256, 384):
        sel = select_head_dsmem_tactic(m_g)
        if sel is not None:
            tc, pdl_epi = sel
            compiled_head_dsmem_push(tc, 7168, bool(use_pdl), bool(pdl_epi), device_index)
    for wpf in (True, False):
        for idt in (Int64, Int32):
            compiled_zero_p1_stage_4w(8, bool(use_pdl), wpf, idt, True)


def pack_head_weight_router_first(w_lat_s: torch.Tensor, w_rot_s: torch.Tensor) -> torch.Tensor:
    """Pack [448, K] latent + [112, K] router into Router-First [576, K] BF16 for HelixHeadDsmemPushGemm."""
    pad = torch.zeros((16, w_rot_s.shape[1]), dtype=w_rot_s.dtype, device=w_rot_s.device)
    return torch.cat([w_rot_s, pad, w_lat_s], dim=0).contiguous()


def _head_smem_bytes(tactic: SplitKTactic) -> int:
    ab = (
        _align_up(tactic.mma_m * _CTA_K * _AB_ELEMENT_BYTES * tactic.ab_stages, _AB_BUFFER_ALIGN_BYTES)
        + tactic.mma_n * _CTA_K * _AB_ELEMENT_BYTES * tactic.ab_stages
    )
    cursor = _align_up(ab, _MBARRIER_BYTES) + (2 * tactic.ab_stages + 3) * _MBARRIER_BYTES
    cursor = _align_up(cursor, _TMEM_POINTER_BYTES) + _TMEM_POINTER_BYTES
    cursor = _align_up(cursor, _TRANSPOSE_ALIGN_BYTES) + tactic.mma_m * tactic.mma_n * _FP32_BYTES
    if tactic.split_k == 1:
        return cursor
    return (
        _align_up(
            _align_up(cursor, _MAILBOX_ALIGN_BYTES)
            + (tactic.split_k - 1) * tactic.mma_m * tactic.mma_n * _FP32_BYTES,
            _MBARRIER_BYTES,
        )
        + _MBARRIER_BYTES
    )


class HelixHeadDsmemPushGemmKernel:
    """Router-First SM103 tcgen05 swap-AB Split-K DSMEM-reduced Head GEMM with hoisted 16B Lamport push."""

    def __init__(
        self,
        *,
        tactic: SplitKTactic,
        use_pdl: bool = True,
        pdl_in_epilog: bool = True,
        world: int = 8,
    ) -> None:
        if tactic.mma_m != 64:
            raise ValueError(f"HelixHeadDsmemPushGemmKernel requires mma_m=64, got {tactic.mma_m}")
        if world != 8:
            raise ValueError(f"world=8 required, got {world}")
        raw_smem = _head_smem_bytes(tactic)
        if raw_smem + 1024 > _SMEM_CAPACITY_BYTES:
            raise ValueError(
                f"Tactic {tactic} needs {raw_smem} B SMEM > capacity {_SMEM_CAPACITY_BYTES} B"
            )
        smem_bytes = min(_align_up(raw_smem, 1024) + 1024, _SMEM_CAPACITY_BYTES)
        if _CARVEOUT_132K_MIN_BYTES < smem_bytes < _CARVEOUT_132K_PAD_BYTES:
            smem_bytes = _CARVEOUT_132K_PAD_BYTES
        self.smem_bytes = smem_bytes
        self.world = world
        self.acc_dtype = cutlass.Float32
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = _CTA_K
        self.num_tmem_cols = max(32, 1 << (tactic.mma_n - 1).bit_length())
        self.num_ab_stage = tactic.ab_stages
        self.split_k = tactic.split_k
        self.use_pdl = use_pdl
        self.pdl_in_epilog = pdl_in_epilog

        self.threads_per_cta = 256
        self.epilog_threads = 128
        self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.cluster_shape = (1, tactic.split_k, 1)

        values_per_thread = (tactic.mma_m * tactic.mma_n) // self.epilog_threads
        if values_per_thread % 4:
            raise ValueError(f"values_per_thread={values_per_thread} not divisible by 4")
        self.mailbox_elements = (tactic.split_k - 1) * self.epilog_threads * values_per_thread
        self.expected_transaction_bytes = self.mailbox_elements * _FP32_BYTES

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        peer_ptrs: cutlass.Int64,
        flags: cutlass.Int64,
        rank: cutlass.Int32,
        m_own: cutlass.Int32,
        stream: _cuda.CUstream,
    ):
        ab_dtype = a.element_type
        tiled_mma = sm100_utils.make_trivial_tiled_mma(
            ab_dtype,
            ab_dtype,
            utils.LayoutEnum.from_tensor(a).mma_major_mode(),
            utils.LayoutEnum.from_tensor(b).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler_mn,
        )
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            tiled_mma, mnk_tiler, ab_dtype, self.num_ab_stage
        )
        a_smem_layout = cute.slice_(a_smem_layout_staged, (None, None, None, 0))
        tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
            cpasync.CopyBulkTensorTileG2SOp(),
            a,
            a_smem_layout,
            mnk_tiler,
            tiled_mma,
            (1, 1, 1, 1),
        )
        self.kernel(
            tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            b,
            c,
            a_smem_layout_staged,
            peer_ptrs,
            flags,
            rank,
            m_own,
        ).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,
        mB: cute.Tensor,
        mC: cute.Tensor,
        a_smem_layout_staged: cute.ComposedLayout,
        peer_ptrs: cutlass.Int64,
        flags: cutlass.Int64,
        rank: cutlass.Int32,
        m_own: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        ab_dtype = mB.element_type
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        n_idx = block_idx[1] // self.split_k
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype, cute.AddressSpace.smem, a_smem_layout_staged, alignment=_AB_BUFFER_ALIGN_BYTES
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )
        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        c_tiler_mn = (self.cta_m, self.cta_n)

        bar_full = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=_MBARRIER_BYTES).iterator
        bar_empty = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(stages), alignment=_MBARRIER_BYTES).iterator
        bar_tma_epilog = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES).iterator
        bar_mma_epilog = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES).iterator
        bar_tmem_alloc = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES).iterator
        tmem_base_ptr = cute_ext.allocate(cutlass.Int32, cute.AddressSpace.smem, cute.make_layout(1), alignment=_TMEM_POINTER_BYTES).iterator

        staging = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout((self.cta_m, self.cta_n), stride=(1, self.cta_m)),
            alignment=_TRANSPOSE_ALIGN_BYTES,
        )

        if cutlass.const_expr(self.split_k > 1):
            mailbox = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(self.mailbox_elements),
                alignment=_MAILBOX_ALIGN_BYTES,
            )
            bar_reduce = cute_ext.allocate(cutlass.Int64, cute.AddressSpace.smem, cute.make_layout(1), alignment=_MBARRIER_BYTES).iterator
        else:
            mailbox = sA
            bar_reduce = bar_mma_epilog

        if warp_idx == 0:
            with cute.arch.elect_one():
                for i in range(stages):
                    cute.arch.mbarrier_init(bar_full + i, 2)
                    cute.arch.mbarrier_init(bar_empty + i, 1)
                cute.arch.mbarrier_init(bar_tma_epilog, 32)
                cute.arch.mbarrier_init(bar_mma_epilog, 1)
                cute.arch.mbarrier_init(bar_tmem_alloc, 160)
                if cutlass.const_expr(self.split_k > 1):
                    cute.arch.mbarrier_init(bar_reduce, 1)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        k_tile_count = cute.ceil_div(cute.size(mB, mode=[1]), self.cta_k) // self.split_k
        k_tile_start = split_rank * k_tile_count

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()

        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            gA = cute.local_tile(mA, cute.slice_(mnk_tiler, (None, 0, None)), (None, None, None))
            tCgA = tiled_mma.get_slice(0).partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a, 0, cute.make_layout(1),
                cute.group_modes(sA, 0, 3), cute.group_modes(tCgA, 0, 3),
            )
            self.dma_warp_a(
                bar_full, bar_empty, tma_atom_a,
                tAgA[(None, bidx, None, l_idx)], tAsA,
                cute.size_in_bytes(ab_dtype, cute.slice_(a_smem_layout_staged, (None, None, None, 0))),
                k_tile_start, k_tile_count,
            )
        elif warp_idx == 1:
            self.dma_warp(
                bar_full, bar_empty, bar_tma_epilog,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                sB, cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_tile_start, k_tile_count, False,
            )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc,
                tiled_mma, sA, sB, tmem_base_ptr, acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx >= 4:
            self.epilog_warp(
                bar_mma_epilog, bar_tmem_alloc, tmem_base_ptr, acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.arch.thread_idx()[0] - 128,
                utils.LayoutEnum.from_tensor(mC),
                mailbox, bar_reduce, split_rank, staging,
                cute.size(mC, mode=[1]), n_idx, bidx,
                peer_ptrs, flags, rank, m_own,
            )

    @cute.experimental.jit
    def dma_warp_a(
        self, bar_full, bar_empty, tma_atom_a, tAgA_slice, tAsA,
        tx_bytes: cutlass.Constexpr, k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            _mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, tx_bytes)
            cute.copy(
                tma_atom_a, tAgA_slice[(None, k_tile_start + k_tile)], tAsA[(None, stage)],
                tma_bar_ptr=bar_full + stage, cache_policy=cutlass.Int64(_EVICT_FIRST),
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def dma_warp(
        self, bar_full, bar_empty, bar_tma_epilog, g_tile, s_tile, cta_v_map,
        k_tile_start: cutlass.Int32, k_tile_count: cutlass.Int32, is_a: cutlass.Constexpr,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(not is_a and self.use_pdl):
            cute.arch.griddepcontrol_wait()
            if cutlass.const_expr(not self.pdl_in_epilog):
                cute.arch.griddepcontrol_launch_dependents()
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            _mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(s_tile.element_type, cute.slice_(s_tile.layout, (None, None, None, 0))),
                )
            cute_ext.tma_load(
                g_tile[None, None, k_tile_start + k_tile],
                s_tile[None, None, None, stage],
                (bar_full + stage).value,
                cta_v_map=cta_v_map,
                tma_operation_type=self.tma_op,
                update_expect_tx=False,
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def _drain_producer(self, bar_empty, empty_phase: cutlass.Int32, k_tile_count: cutlass.Int32):
        stages = self.num_ab_stage
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            _mbarrier_test_wait_cta(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self, bar_full, bar_empty, bar_mma_epilog, bar_tmem_alloc,
        tiled_mma, sA, sB, tmem_base_ptr, acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr, k_tile_count: cutlass.Int32,
    ):
        num_tmem_cols = self.num_tmem_cols
        cute.arch.alloc_tmem(num_tmem_cols, tmem_base_ptr, is_two_cta=False)
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr)
        accumulator = cute.make_tensor(tmem_ptr, acc_layout)[None, None, None, 0]
        mma_atom = cute.make_mma_atom(tiled_mma.op)
        full_phase = cutlass.Int32(0)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % self.num_ab_stage
            _mbarrier_test_wait_cta(bar_full + stage, full_phase)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            for k_block in range(mma_inst_tile_k):
                mma_atom.set(tcgen05.Field.ACCUMULATE, (k_tile != 0) if k_block == 0 else True)
                cute_ext.dot(
                    mma_atom,
                    cute.append_ones(sA[None, None, k_block, stage], up_to_rank=3),
                    cute.append_ones(sB[None, None, k_block, stage], up_to_rank=3),
                    accumulator,
                )
            with cute.arch.elect_one():
                tcgen05.commit(bar_empty + stage, None, self.cta_group)
            if stage == self.num_ab_stage - 1:
                full_phase = full_phase ^ 1

        with cute.arch.elect_one():
            tcgen05.commit(bar_mma_epilog, None, self.cta_group)
        _mbarrier_test_wait_cta(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        _mbarrier_test_wait_cta(bar_tmem_alloc, 1)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        split_rank: cutlass.Int32,
        staging: cute.Tensor,
        rows: cutlass.Int32,
        n_idx: cutlass.Int32,
        m_idx: cutlass.Int32,
        peer_ptrs: cutlass.Int64,
        flags: cutlass.Int64,
        rank: cutlass.Int32,
        m_own: cutlass.Int32,
    ):
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        _mbarrier_test_wait_cta(bar_tmem_alloc, 0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)

        acc_view = cute.make_tensor(
            cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_ptr),
            acc_layout,
        )[((None, None), 0, 0, 0)]

        epi_tile = (self.cta_m, self.cta_n)
        tiled_copy_t2r = cute.nvgpu.tcgen05.make_tmem_copy(
            sm100_utils.get_tmem_load_op(
                (self.cta_m, self.cta_n, self.cta_k),
                d_layout,
                cutlass.Float32,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(self.acc_dtype, cute.AddressSpace.rmem, rmem_layout, alignment=32)
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        # Precompute ALL destination Lamport addresses in registers while MMA runs!
        # Router (m_idx < 2): 16 chunks/tok; Latent (m_idx >= 2): 8 chunks/tok -> max iters = cta_n*16 // 128
        rot_chunks_per_tok = self.cta_m // 4  # 16
        lat_chunks_per_tok = self.cta_m // 8  # 8
        tot_rot = self.cta_n * rot_chunks_per_tok
        tot_lat = self.cta_n * lat_chunks_per_tok
        n_rot_iters = (tot_rot + self.epilog_threads - 1) // self.epilog_threads
        n_lat_iters = (tot_lat + self.epilog_threads - 1) // self.epilog_threads
        dst_addrs = cute.make_rmem_tensor((n_rot_iters,), cutlass.Int64)

        if split_rank == OWNER_RANK:
            if cutlass.const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            cur, _d, nbytes, _s = _lam.ld_volatile_v4(flags)
            if m_idx < Int32(ROUTER_TILES):
                for i in cutlass.range_constexpr(n_rot_iters):
                    chunk = epi_tid + Int32(i * self.epilog_threads)
                    token = chunk // Int32(rot_chunks_per_tok)
                    col_vec = chunk - token * Int32(rot_chunks_per_tok)
                    j_local = m_idx * Int32(16) + col_vec
                    tok = n_idx * Int32(self.cta_n) + token
                    if chunk < Int32(tot_rot) and tok < rows and j_local < Int32(ROUTER_VALID_VECS):
                        q = tok // m_own
                        local_t = tok - q * m_own
                        peer_uc = _lam.ld_nc_u64(peer_ptrs + Int64(q) * Int64(8))
                        push_off = Int64(local_t) * Int64(ROW_BYTES) + Int64(
                            rank * Int32(OWN_VECS) + j_local
                        ) * Int64(16)
                        dst_addrs[i] = _lam.stage_addr(peer_uc, cur, Int32(0), 1, nbytes) + push_off
                    else:
                        dst_addrs[i] = Int64(0)
            else:
                lat_tile = m_idx - Int32(ROUTER_TILES)
                for i in cutlass.range_constexpr(n_lat_iters):
                    chunk = epi_tid + Int32(i * self.epilog_threads)
                    token = chunk // Int32(lat_chunks_per_tok)
                    col_vec = chunk - token * Int32(lat_chunks_per_tok)
                    tok = n_idx * Int32(self.cta_n) + token
                    if chunk < Int32(tot_lat) and tok < rows:
                        q = tok // m_own
                        local_t = tok - q * m_own
                        peer_uc = _lam.ld_nc_u64(peer_ptrs + Int64(q) * Int64(8))
                        push_off = Int64(local_t) * Int64(ROW_BYTES) + Int64(
                            rank * Int32(OWN_VECS) + Int32(28) + lat_tile * Int32(8) + col_vec
                        ) * Int64(16)
                        dst_addrs[i] = _lam.stage_addr(peer_uc, cur, Int32(0), 1, nbytes) + push_off
                    else:
                        dst_addrs[i] = Int64(0)

        _mbarrier_test_wait_cta(bar_mma_epilog, 0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        cute.arch.fence_view_async_tmem_load()
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        # Release dependent (OwnerA2AStage) right as MMA completes & non-owner CTAs exit!
        if cutlass.const_expr(self.use_pdl and self.pdl_in_epilog):
            cute.arch.griddepcontrol_launch_dependents()

        # Cluster DSMEM FP32 split-K reduction into OWNER_RANK
        if cutlass.const_expr(self.split_k > 1):
            values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
            values_per_peer = cutlass.const_expr(self.epilog_threads * values_per_thread)
            group_stride = cutlass.const_expr(self.epilog_threads * 4)
            if split_rank != OWNER_RANK:
                for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                    _store_shared_remote_v4(
                        rAcc[value_idx], rAcc[value_idx + 1], rAcc[value_idx + 2], rAcc[value_idx + 3],
                        mailbox.iterator
                        + (split_rank - Int32(1)) * values_per_peer
                        + (value_idx // 4) * group_stride
                        + epi_tid * 4,
                        bar_reduce,
                        Int32(OWNER_RANK),
                    )
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(bar_reduce, self.expected_transaction_bytes)
                while mbarrier_test_wait_acquire_cluster(bar_reduce.toint(), Int32(0)) == 0:
                    pass
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                        partials = _load_shared_f32x4(
                            mailbox.iterator
                            + peer * values_per_peer
                            + (value_idx // 4) * group_stride
                            + epi_tid * 4
                        )
                        for lv in cutlass.range_constexpr(4):
                            rAcc[value_idx + lv] = rAcc[value_idx + lv] + partials[lv]

        if split_rank == OWNER_RANK:
            cute_ext.partition_and_copy(thr_t2r, rAcc, staging)
            cute.arch.barrier(barrier_id=_EPILOG_BARRIER_ID, number_of_threads=self.epilog_threads)

            if m_idx < Int32(ROUTER_TILES):
                # Router-First tiles (bidx 0..1): pure hoisted 16B FP32 unicast push!
                for i in cutlass.range_constexpr(n_rot_iters):
                    dst = dst_addrs[i]
                    if dst != Int64(0):
                        chunk = epi_tid + Int32(i * self.epilog_threads)
                        token = chunk // Int32(rot_chunks_per_tok)
                        col_vec = chunk - token * Int32(rot_chunks_per_tok)
                        v = _load_shared_u32x4(staging.iterator + token * Int32(self.cta_m) + col_vec * Int32(4))
                        _lam.st_v4(
                            dst,
                            sanitize_f32(v[0]),
                            sanitize_f32(v[1]),
                            sanitize_f32(v[2]),
                            sanitize_f32(v[3]),
                        )
            else:
                # Latent tiles (bidx 2..8): pure hoisted 16B BF16 unicast push!
                for i in cutlass.range_constexpr(n_lat_iters):
                    dst = dst_addrs[i]
                    if dst != Int64(0):
                        chunk = epi_tid + Int32(i * self.epilog_threads)
                        token = chunk // Int32(lat_chunks_per_tok)
                        col_vec = chunk - token * Int32(lat_chunks_per_tok)
                        col = col_vec * Int32(8)
                        va = _load_shared_u32x4(staging.iterator + token * Int32(self.cta_m) + col)
                        vb = _load_shared_u32x4(staging.iterator + token * Int32(self.cta_m) + col + Int32(4))
                        _lam.st_v4(
                            dst,
                            sanitize_f32(_mhs._bf16x2_of_f32_words(va[0], va[1])),
                            sanitize_f32(_mhs._bf16x2_of_f32_words(va[2], va[3])),
                            sanitize_f32(_mhs._bf16x2_of_f32_words(vb[0], vb[1])),
                            sanitize_f32(_mhs._bf16x2_of_f32_words(vb[2], vb[3])),
                        )


@cute.experimental.jit
def _launch_head_push(
    gemm_op: cutlass.Constexpr,
    weight: cute.Tensor,
    tokens: cute.Pointer,
    out: cute.Tensor,
    rows: Int32,
    peer_ptrs: cutlass.Int64,
    flags: cutlass.Int64,
    rank: Int32,
    m_own: Int32,
    stream: _cuda.CUstream,
):
    k = cute.size(weight, mode=[1])
    m_a = cute.make_tensor(weight.iterator, cute.make_layout((HEAD_N_PAD, k, 1), stride=(k, 1, 0)))
    m_b = cute.make_tensor(tokens, cute.make_layout((rows, k, 1), stride=(k, 1, 0)))
    m_c = cute.make_tensor(out.iterator, cute.make_layout((HEAD_N_PAD, rows, 1), stride=(1, HEAD_N_PAD, 0)))
    gemm_op(m_a, m_b, m_c, peer_ptrs, flags, rank, m_own, stream)


@functools.cache
def compiled_head_dsmem_push(
    tactic: SplitKTactic,
    k: int = 7168,
    use_pdl: bool = True,
    pdl_in_epilog: bool = True,
    device_index: int = 0,
):
    device = torch.device("cuda", device_index)
    kernel = HelixHeadDsmemPushGemmKernel(
        tactic=tactic, use_pdl=use_pdl, pdl_in_epilog=pdl_in_epilog, world=8
    )
    weight = torch.empty((HEAD_N_PAD, k), dtype=torch.bfloat16, device=device)
    tokens = torch.empty((MAX_M, k), dtype=torch.bfloat16, device=device)
    out = torch.empty((MAX_M, HEAD_N_PAD), dtype=torch.float32, device=device)
    return cute_ext.compile(
        _launch_head_push,
        kernel,
        from_dlpack(weight, assumed_align=32),
        make_ptr(cutlass.BFloat16, tokens.data_ptr(), cute.AddressSpace.gmem, assumed_align=32),
        from_dlpack(out, assumed_align=32).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
        Int32(MAX_M),
        cutlass.Int64(0),
        cutlass.Int64(0),
        Int32(0),
        Int32(MAX_M // 8),
        _cuda.CUstream(torch.cuda.current_stream(device).cuda_stream),
    )


def run_head_dsmem_push(
    x: torch.Tensor,
    w_head_576: torch.Tensor,
    out_dummy: torch.Tensor,
    ws: Any,
    tactic: SplitKTactic,
    *,
    use_pdl: bool = True,
    pdl_in_epilog: bool = True,
) -> None:
    m, k = x.shape
    fn = compiled_head_dsmem_push(tactic, k, bool(use_pdl), bool(pdl_in_epilog), x.device.index)
    fn(
        from_dlpack(w_head_576.detach(), assumed_align=32),
        make_ptr(cutlass.BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=32),
        from_dlpack(out_dummy, assumed_align=32).mark_compact_shape_dynamic(mode=0, stride_order=(0, 1)),
        Int32(m),
        cutlass.Int64(ws.peer_ptrs.data_ptr()),
        cutlass.Int64(ws.flags.data_ptr()),
        Int32(ws.rank),
        Int32(m // ws.world),
        _cuda.CUstream(torch.cuda.current_stream(x.device).cuda_stream),
    )


class MoeHeadOwnerA2AStage4WZeroP1Kernel(MoeHeadOwnerA2AStage4WKernel):
    """4-Warp Overlapped Zero-Phase-1 Early-PDL OwnerA2AStage paired with Router-First HelixHeadDsmemPushGemm.

    - Worker CTAs (bidx < m_own): NO griddepcontrol_wait (overlaps with DsmemPushGemm epilogue!).
      1) Load bias into SMEM + poll ALL 8 peers' router logits (224 x 16B) -> barrier().
      2) OVERLAPPED SPLIT:
           * Warps 0..3: 4-warp parallel Top-16 routing + EPLB slot map and load
           * Warps 4..7: Poll ALL 8 peers' 224 latent blocks + register-direct NVFP4 quant + trailing pad!
      3) barrier() -> Early-PDL griddepcontrol_launch_dependents() (wakes GenphaseTokenComm!)
      4) Phase 4: ALL 256 threads clear_dirty_stages behind GenphaseTokenComm!
    - Rotator CTA (bidx == m_own): griddepcontrol_wait() FIRST (all DsmemPushGemm CTAs exited!) -> arrivals == m_own
      -> rotate flags -> griddepcontrol_launch_dependents().
    """

    def __init__(self, world: int, use_pdl: bool, eplb: bool = False, early_pdl: bool = True):
        super().__init__(world, 128, 512, use_pdl, 1, 1)
        self.eplb = bool(eplb)
        self.early_pdl = bool(early_pdl)

    @cute.jit
    def __call__(
        self,
        router_in: Int64, latent_in: Int64, uc_local: Int64, peer_ptrs: Int64, flags: Int64,
        bias_addr: Int64, ids_ptr: cute.Pointer, vals_addr: Int64, scale_bits: Int64,
        xq_addr: Int64, xsf_addr: Int64, real_rows_addr: Int64,
        slots_addr: Int64, load_addr: Int64, record_addr: Int64, unpadded_addr: Int64,
        m_group: Int32, m_own: Int32, capacity: Int32, sf_stride: Int32,
        rank: Int32, row_offset: Int32, stream: _cuda.CUstream,
    ):
        # bias, logits, 4 x 68 + 64 candidates, top-16 (id, score)
        words = _WIDE_BIAS_WORDS + NUM_EXPERTS + (4 * 68 + 64) * 4 + TOP_K * 2

        @cute.struct
        class SharedStorage:
            scratch: cute.struct.Align[cute.struct.MemRange[Int32, words], 16]

        self.shared_storage = SharedStorage
        self.kernel(
            router_in, latent_in, uc_local, peer_ptrs, flags,
            bias_addr, ids_ptr, vals_addr, scale_bits,
            xq_addr, xsf_addr, real_rows_addr,
            slots_addr, load_addr, record_addr, unpadded_addr,
            m_group, m_own, capacity, sf_stride, rank, row_offset,
        ).launch(
            grid=(m_own + Int32(1), 1, 1),
            block=(_THREADS, 1, 1),
            smem=SharedStorage.size_in_bytes(),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        router_in: Int64,
        latent_in: Int64,
        uc_local: Int64,
        peer_ptrs: Int64,
        flags: Int64,
        bias_addr: Int64,
        ids_ptr: cute.Pointer,
        vals_addr: Int64,
        scale_bits: Int64,
        xq_addr: Int64,
        xsf_addr: Int64,
        real_rows_addr: Int64,
        slots_addr: Int64,
        load_addr: Int64,
        record_addr: Int64,
        unpadded_addr: Int64,
        m_group: Int32,
        m_own: Int32,
        capacity: Int32,
        sf_stride: Int32,
        rank: Int32,
        row_offset: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        arrivals = _lam.arrivals_addr(flags)
        row_bytes = self.vecs * 16

        if bidx == m_own:
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_wait()
            if tidx == 0:
                cur, _, nbytes, _, _, _, _, _ = _lam.lamport_state(flags)
                arrived = _lam.ld_acquire_u32(arrivals)
                while arrived < m_own:
                    arrived = _lam.ld_acquire_u32(arrivals)
                _lam.st_v4(flags, (cur + 1) % _lam.NUM_BUFFERS, cur, nbytes, Int32(1))
                _lam.st_v4(flags + Int64(16), m_own * row_bytes, Int32(0), Int32(0), Int32(0))
                _lam.st_u32(arrivals, Int32(0))
            if cutlass.const_expr(self.use_pdl):
                _lam.griddepcontrol_launch_dependents()
        else:
            local_t = bidx
            storage = utils.SmemAllocator().allocate(self.shared_storage)
            scratch = storage.scratch.data_ptr().toint()
            bias_smem = scratch
            logits_smem = bias_smem + _WIDE_BIAS_WORDS * 4
            cand_all = logits_smem + NUM_EXPERTS * 4
            merge_smem = cand_all + 4 * 68 * _CAND_BYTES
            top_smem = merge_smem + 64 * _CAND_BYTES

            cur, dirty, nbytes, dstages, c0, c1, c2, c3 = _lam.lamport_state(flags)
            load_rows = Int32(0)
            if cutlass.const_expr(self.eplb):
                load_rows = _load_rows(record_addr, unpadded_addr)
            if tidx < NUM_EXPERTS // 4:
                bv = _ld_nc_v4_f32(bias_addr + Int64(tidx * 16))
                _sts_v4_f32(bias_smem + tidx * 16, bv[0], bv[1], bv[2], bv[3])

            cute.arch.barrier()
            if tidx == 0:
                _lam.red_release_add(arrivals, Int32(1))

            live_m = m_own
            if real_rows_addr != Int64(0):
                rr = _ld_global_i32(real_rows_addr)
                if rr < live_m:
                    live_m = rr
                if live_m < Int32(0):
                    live_m = Int32(0)

            rcp6 = _rcp_approx_ftz(Float32(6.0))
            ids_t = cute.make_tensor(ids_ptr, cute.make_layout(capacity * TOP_K))
            row_xq = xq_addr + Int64(local_t) * Int64(LATENT_ROWS // 2)
            row_xsf = xsf_addr + Int64(local_t) * Int64(sf_stride)
            local_stage = _lam.stage_addr(uc_local, cur, Int32(0), 1, nbytes) + Int64(local_t) * row_bytes

            # Phase 2a ONLY: Poll ALL 8 peers' router logits (pushed FIRST by Router-First DsmemPushGemm!)
            if tidx < 224:
                q = tidx // 28
                j = tidx - q * 28
                recv_r = Int64(q * self.own_vecs + j) * 16
                rr_v = _lam.poll_v4(local_stage + recv_r)
                _sts_v4_b32(logits_smem + (q * 28 + j) * 16, rr_v[0], rr_v[1], rr_v[2], rr_v[3])

            cute.arch.barrier()

            # OVERLAPPED SPLIT:
            #   Warps 0..3: 4-warp parallel Top-16 routing
            #   Warps 4..7: Poll ALL 8 peers' 224 latent blocks + register-direct NVFP4 quant + trailing pad!
            if warp < 4:
                if local_t < live_m:
                    self._warp_top16_7slots(
                        warp, lane, logits_smem, bias_smem,
                        cand_all + warp * 68 * _CAND_BYTES, merge_smem,
                    )
                    _bar_sync_w03()
                    if warp == 0:
                        for c0_i in cutlass.range_constexpr(2):
                            c_idx = lane + c0_i * 32
                            key = _lds_b64_or_zero(Int32(1), merge_smem + c_idx * _CAND_BYTES)
                            rk = Int32(0)
                            for o in cutlass.range_constexpr(0, 64, 4):
                                rk = _count_greater4(rk, merge_smem + o * _CAND_BYTES, key)
                            if rk < TOP_K:
                                _sts_b32(top_smem + rk * 8, Int32(65535) - (Int32(key) & Int32(0xFFFF)))
                                _sts_b32(top_smem + rk * 8 + 4, _lds_b32(merge_smem + c_idx * _CAND_BYTES + 8))
                        _syncwarp()
                        expert = Int32(0)
                        score = Float32(0.0)
                        if lane < TOP_K:
                            expert = _lds_b32(top_smem + lane * 8)
                            score = _lds_f32(top_smem + lane * 8 + 4)
                        total = _warp_sum_f32(score)
                        weight = Float32(0.0)
                        if _unit_scale_fast_path(scale_bits, total) != 0:
                            weight = _div_rn_f32(score, total)
                        else:
                            weight = _renormalize(score, total, scale_bits)
                        weight_bits = _f32_bits(weight)
                        if lane < TOP_K:
                            out = local_t * TOP_K + lane
                            if cutlass.const_expr(self.eplb):
                                expert = _physical_slot(
                                    slots_addr, load_addr, load_rows, expert, row_offset + local_t
                                )
                            ids_t[out] = ids_t.element_type(expert)
                            _st_global_b32(vals_addr + Int64(out * 4), weight_bits)
                else:
                    if warp == 0 and lane < TOP_K:
                        out = local_t * TOP_K + lane
                        ids_t[out] = ids_t.element_type(-1)
                        _st_global_b32(vals_addr + Int64(out * 4), Int32(0))
            else:
                t4 = tidx - Int32(128)
                for pass_i in cutlass.range_constexpr(2):
                    blk_idx = t4 + Int32(pass_i * 128)
                    if blk_idx < Int32(224):
                        q = blk_idx // Int32(28)
                        b = blk_idx - q * Int32(28)
                        recv_l = Int64(q * self.own_vecs + 28 + b * 2) * 16
                        ra = _lam.poll_v4(local_stage + recv_l)
                        rb = _lam.poll_v4(local_stage + recv_l + Int64(16))
                        if local_t < live_m:
                            _nvfp4_quant_regs(
                                ra[0], ra[1], ra[2], ra[3], rb[0], rb[1], rb[2], rb[3],
                                row_xq + Int64(blk_idx * 8), row_xsf + Int64(blk_idx), rcp6,
                            )
                if bidx == 0:
                    tot_pad = (capacity - m_own) * TOP_K
                    for ps in cutlass.range(t4, tot_pad, Int32(128), unroll=1):
                        slot = m_own * TOP_K + ps
                        ids_t[slot] = ids_t.element_type(-1)
                        _st_global_b32(vals_addr + Int64(slot * 4), Int32(0))

            cute.arch.barrier()
            # Early-PDL: ALL outputs (activation, sf, topk_idx, topk_weights) are committed!
            # Release GenphaseTokenComm IMMEDIATELY BEFORE clear_dirty_stages!
            if cutlass.const_expr(self.use_pdl and self.early_pdl):
                _lam.griddepcontrol_launch_dependents()

            _lam.clear_dirty_stages(
                uc_local, dirty, nbytes, dstages, c0, c1, c2, c3,
                bidx * _THREADS + tidx, m_own * _THREADS,
            )

            if cutlass.const_expr(self.use_pdl and not self.early_pdl):
                _lam.griddepcontrol_launch_dependents()


@functools.cache
def compiled_zero_p1_stage_4w(
    world: int = 8,
    use_pdl: bool = True,
    eplb: bool = False,
    id_type=Int64,
    early_pdl: bool = True,
):
    kernel = MoeHeadOwnerA2AStage4WZeroP1Kernel(world, use_pdl, eplb, early_pdl)
    a = Int64(1 << 20)
    ids_ptr = make_ptr(id_type, 1 << 20, cute.AddressSpace.gmem, assumed_align=16)
    return cute.compile(
        kernel,
        a, a, a, a, a, a,
        ids_ptr,
        a, Int64(0), a, a, Int64(0), *(Int64(0),) * 4,
        Int32(8), Int32(1), Int32(64), Int32(224), Int32(0), Int32(0),
        _cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


def run_zero_p1_stage_4w(
    ws: Any,
    bias: torch.Tensor,
    routed_scaling_factor: float,
    bucket: Any,
    m_group: int,
    *,
    real_rows: torch.Tensor | None = None,
    use_pdl: bool = True,
    eplb_state: Any = None,
    row_offset: int = 0,
    early_pdl: bool = True,
) -> None:
    m_own = m_group // ws.world
    id_type = Int32 if bucket.topk_idx.dtype == torch.int32 else Int64
    fn = compiled_zero_p1_stage_4w(ws.world, bool(use_pdl), eplb_state is not None, id_type, bool(early_pdl))
    scale_bits = struct.unpack("<Q", struct.pack("<d", float(routed_scaling_factor)))[0]
    if scale_bits >= (1 << 63):
        scale_bits -= 1 << 64
    ids_ptr = make_ptr(id_type, bucket.topk_idx.data_ptr(), cute.AddressSpace.gmem, assumed_align=16)
    stream = _cuda.CUstream(torch.cuda.current_stream(bias.device).cuda_stream)
    fn(
        Int64(0), Int64(0),
        Int64(ws.uc_local),
        Int64(ws.peer_ptrs.data_ptr()),
        Int64(ws.flags.data_ptr()),
        Int64(bias.data_ptr()),
        ids_ptr,
        Int64(bucket.topk_weights.data_ptr()),
        Int64(scale_bits),
        Int64(bucket.activation.data_ptr()),
        Int64(bucket.activation_sf.data_ptr()),
        Int64(real_rows.data_ptr() if real_rows is not None else 0),
        *(eplb_pointers(eplb_state) if eplb_state is not None else (Int64(0),) * 4),
        Int32(m_group), Int32(m_own), Int32(bucket.max_tokens),
        Int32(bucket.activation_sf.stride(0)), Int32(ws.rank), Int32(row_offset),
        stream,
    )


# ---------------------------------------------------------------------------
# L6 J-145 R4 (strictly default-OFF via TLLM_K31_L6_OWNER_STAGE_SPLIT2=1):
# Split OwnerA2AStage from (m_own + 1) -> (2 * m_own + 1) CTAs:
#   - bidx in [0, m_own)        : Router-logits poll -> 4W Top-16 routing + WP896 + trailing pad!
#   - bidx in [m_own, 2*m_own)  : ZERO wait for router logits! All 224 threads 1-pass latent poll + NVFP4 quant!
#   - bidx == 2 * m_own         : Rotator CTA (gdc_wait + arrived == 2*m_own -> rotate flags -> gdc_launch).
# Both worker groups emit early-PDL gdc_launch_dependents() BEFORE 2x-wider clear_dirty_stages!
# ---------------------------------------------------------------------------
