# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted from FlashInfer (Apache-2.0; upstream notice: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.):
# https://github.com/flashinfer-ai/flashinfer/blob/4b6f2ead50642001033179b1f77cb443c794a9cb/flashinfer/gemm/kernels/dense_bf16_gemm_sm100_splitk.py
"""Low-M BF16 up-projection shard of the fused latent-MoE tail.

A tcgen05 GEMM with an in-kernel cluster split-K reduction (each cluster rank
accumulates an exact K slice in FP32, peers publish partials to rank 0 through
DSMEM). Rank 0 rounds the sum to BF16, adds this rank's BF16 shared-expert
shard in FP32, rounds again, turns -0 into +0 (the mailbox's empty marker) and
stores the tile through the multicast mapping of the symmetric mailbox, so the
store is the all-gather. The problem is swapped: kernel-M carries the shard's
output columns (the weight rows), kernel-N the tokens. The weight loads do not
wait for the producer grid (PDL); the token loads and the shared shard do.
"""

from __future__ import annotations

import dataclasses
import os
from vllm.k31_genphase import _environment

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch as _torch
from cutlass import BFloat16, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as prims

from vllm.k31_genphase.lamport_ar import (
    mbarrier_test_wait_acquire_cluster,
)

from .moe_tail_primitives import stmc_bf16x8

#: Per-CTA SMEM capacity reported by CuTeDSL on SM100/SM103.
_SMEM_CAPACITY_BYTES = utils.get_smem_capacity_in_bytes("sm_100")

#: K extent of one CTA tile.
_CTA_K = 128

#: Kernel-M tiles; 64 increases CTA count for low-M decode shapes.
_SUPPORTED_MMA_M = (64, 128)

#: Kernel-N carries the tokens.
_SUPPORTED_MMA_N = (8, 16, 32, 64, 128)

#: Physical cluster-K sizes; split 1 compiles out the DSMEM path.
_SUPPORTED_SPLIT_K = (1, 2, 3, 4, 7, 14)

#: Largest token count this GEMM serves.
_MAX_M = 128

#: Bytes per FP32 partial exchanged through DSMEM.
_FP32_BYTES = 4

#: DSMEM mailbox base alignment, in bytes.
_MAILBOX_ALIGN_BYTES = 128

#: Size and alignment of one mbarrier, in bytes.
_MBARRIER_BYTES = 8

#: Size and alignment of the TMEM base pointer slot.
_TMEM_POINTER_BYTES = 4

#: Alignment of the staged output tile.
_TRANSPOSE_ALIGN_BYTES = 128

#: Bytes per BF16/FP16 element.
_AB_ELEMENT_BYTES = 2

#: Alignment of the A/B shared-memory buffers.
_AB_BUFFER_ALIGN_BYTES = 1024

#: A/B pipeline stage bounds. One stage is useful only for a single K tile.
_MIN_AB_STAGES = 1
_MAX_AB_STAGES = 12

#: L2 eviction hint for streamed cold weight tiles (CacheHintSm90::EVICT_FIRST).
_EVICT_FIRST = 0x12F0000000000000


@dataclasses.dataclass(frozen=True)
class SplitKTactic:
    """One specialization; mma_m carries public N and mma_n carries public M."""

    mma_m: int
    mma_n: int
    split_k: int
    ab_stages: int


def _align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def _smem_bytes(
    tactic: SplitKTactic,
    ab_stages: int,
) -> int:
    """Mirror the device allocator's shared-memory layout."""
    cursor = (
        _align_up(
            tactic.mma_m * _CTA_K * _AB_ELEMENT_BYTES * ab_stages,
            _AB_BUFFER_ALIGN_BYTES,
        )
        + tactic.mma_n * _CTA_K * _AB_ELEMENT_BYTES * ab_stages
    )

    cursor = _align_up(cursor, _MBARRIER_BYTES)
    cursor += 2 * ab_stages * _MBARRIER_BYTES
    cursor += 3 * _MBARRIER_BYTES
    cursor = _align_up(cursor, _TMEM_POINTER_BYTES)
    cursor += _TMEM_POINTER_BYTES
    # Output tile staged for 16-byte multicast stores.
    cursor = (
        _align_up(cursor, _TRANSPOSE_ALIGN_BYTES) + tactic.mma_m * tactic.mma_n * _AB_ELEMENT_BYTES
    )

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


def _max_ab_stages_for(
    tactic: SplitKTactic,
    smem_capacity: int,
) -> int:
    return next(
        (
            stages
            for stages in range(_MAX_AB_STAGES, -1, -1)
            if _smem_bytes(tactic, stages) <= smem_capacity
        ),
        0,
    )


def validate_tactic(
    tactic: SplitKTactic,
    m: int,
    n: int,
    k: int,
    *,
    smem_capacity: int = _SMEM_CAPACITY_BYTES,
) -> None:
    """Reject a tactic that cannot serve ``(m, n, k)``."""
    if tactic.mma_m not in _SUPPORTED_MMA_M:
        raise ValueError(f"unsupported mma_m={tactic.mma_m}")
    if tactic.mma_n not in _SUPPORTED_MMA_N:
        raise ValueError(f"unsupported mma_n={tactic.mma_n}")
    if tactic.split_k not in _SUPPORTED_SPLIT_K:
        raise ValueError(f"unsupported split_k={tactic.split_k}")
    if not _MIN_AB_STAGES <= tactic.ab_stages <= _MAX_AB_STAGES:
        raise ValueError(
            f"ab_stages must be in [{_MIN_AB_STAGES}, {_MAX_AB_STAGES}], got {tactic.ab_stages}"
        )
    if not 1 <= m <= _MAX_M:
        raise ValueError(f"this low-M policy requires 1 <= M <= {_MAX_M}, got {m}")
    if n <= 0:
        raise ValueError(f"N must be positive, got {n}")
    if k <= 0 or k % _CTA_K or (k // _CTA_K) % tactic.split_k:
        raise ValueError(
            f"K={k} with CTA_K={_CTA_K} does not divide evenly across split_k={tactic.split_k}"
        )
    smem_bytes = _smem_bytes(tactic, tactic.ab_stages)
    if smem_bytes > smem_capacity:
        raise ValueError(
            f"tactic {tactic} needs {smem_bytes} B of shared memory but only "
            f"{smem_capacity} B are available; max ab_stages is "
            f"{_max_ab_stages_for(tactic, smem_capacity)}"
        )


__all__ = ["SplitKMulticastUpProjection", "SplitKTactic", "tactic_for_m", "whole_k_tactic_for_m"]


@dsl_user_op
def _map_shared_rank(
    smem_ptr: "cute.Pointer",
    peer_cta_rank_in_cluster: "Int32",
    *,
    loc=None,
    ip=None,
) -> "Int32":
    """Map an SMEM pointer into a peer CTA's address space."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                smem_ptr.toint(loc=loc, ip=ip).ir_value(),
                peer_cta_rank_in_cluster.ir_value(),
            ],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _store_shared_remote_v4(
    value0,
    value1,
    value2,
    value3,
    smem_ptr: "cute.Pointer",
    mbar_ptr: "cute.Pointer",
    peer_cta_rank_in_cluster: "Int32",
    *,
    loc=None,
    ip=None,
) -> None:
    """Publish four FP32 partials into a peer's SMEM, crediting 16 bytes."""
    llvm.inline_asm(
        None,
        [
            _map_shared_rank(smem_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip).ir_value(),
            value0.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value1.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value2.bitcast(Int32).ir_value(loc=loc, ip=ip),
            value3.bitcast(Int32).ir_value(loc=loc, ip=ip),
            _map_shared_rank(mbar_ptr, peer_cta_rank_in_cluster, loc=loc, ip=ip).ir_value(),
        ],
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 "
        "[$0], {$1, $2, $3, $4}, [$5];",
        "r,r,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


#: Rank that gathers partials and stores the output.
OWNER_RANK = 0

#: Named barrier of the four epilogue warps (0 is the CTA barrier).
_EPILOG_BARRIER_ID = 3


@dsl_user_op
def _load_shared_u32x4(smem_ptr: "cute.Pointer", *, loc=None, ip=None):
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import vector

    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [smem_ptr.toint(loc=loc, ip=ip).ir_value()],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    packed = vector.from_elements(
        ir.VectorType.get([4], T.i32()),
        [llvm.extractvalue(T.i32(), out, [i]) for i in range(4)],
    )
    return cute.TensorSSA(packed, 4, cutlass.Uint32)


@dsl_user_op
def _st_shared_f32x4(smem_ptr, a, b, c, d, *, loc=None, ip=None):
    """Four FP32 values to one 16-byte local shared-memory vector."""
    llvm.inline_asm(
        None,
        [
            smem_ptr.toint(loc=loc, ip=ip).ir_value(),
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            cutlass.Float32(c).ir_value(loc=loc, ip=ip),
            cutlass.Float32(d).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_shared_f32x4(smem_ptr: "cute.Pointer", *, loc=None, ip=None):
    """Four FP32 values from one 16-byte shared-memory vector."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [smem_ptr.toint(loc=loc, ip=ip).ir_value()],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return [cutlass.Float32(llvm.extractvalue(T.f32(), out, [i])) for i in range(4)]


@dsl_user_op
def _mbarrier_test_wait_acquire_cta(mbar_smem_i32, parity, *, loc=None, ip=None) -> Int32:
    """Poll a CTA-scoped mbarrier phase via ``mbarrier.test_wait`` (zero ``TRYWAIT``)."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(mbar_smem_i32).ir_value(loc=loc, ip=ip),
                Int32(parity).ir_value(loc=loc, ip=ip),
            ],
            "{\n.reg .pred p;\n"
            "mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p, [$1], $2;\n"
            "selp.u32 $0, 1, 0, p;\n}",
            "=r,r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


class SplitKDenseGemmKernel:
    """Standalone BF16/FP16 GEMM with a cluster-local split-K reduction."""

    def __init__(
        self,
        *,
        tactic: SplitKTactic,
        hidden_dim: int,
    ) -> None:
        self.hidden_dim = hidden_dim
        self.smem_bytes = min(
            _align_up(_smem_bytes(tactic, tactic.ab_stages), 1024) + 1024, _SMEM_CAPACITY_BYTES
        )
        self.acc_dtype = cutlass.Float32
        self.cta_m = tactic.mma_m
        self.cta_n = tactic.mma_n
        self.cta_k = _CTA_K
        self.num_ab_stage = tactic.ab_stages
        self.split_k = tactic.split_k
        # AO05 (default off, tactic (64, 64, 4, *) only): register-direct split-K reduce-scatter. Every cluster rank
        # reduces and stores one quarter of the tile instead of rank 0 reducing all of it; same FP32 summation order.
        self.ao_rd = False

        self.threads_per_cta = 256
        self.epilog_threads = 128
        self.mma_tiler_mn = (tactic.mma_m, tactic.mma_n)
        self.cta_group = tcgen05.CtaGroup.ONE
        self.tma_op = cute_ext.OperationTypeEnum.SM90_TMA_LOAD
        self.cluster_shape = (1, tactic.split_k, 1)

        values_per_thread = (tactic.mma_m * tactic.mma_n) // self.epilog_threads
        if values_per_thread % 4:
            raise ValueError(
                f"CTA tile ({tactic.mma_m}, {tactic.mma_n}) gives "
                f"{values_per_thread} "
                "values per epilogue thread; remote stores require a multiple of 4"
            )
        self.mailbox_elements = (tactic.split_k - 1) * self.epilog_threads * values_per_thread
        self.expected_transaction_bytes = self.mailbox_elements * _FP32_BYTES

    @cute.experimental.jit
    def __call__(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        c: cute.Tensor,
        bias: cute.Tensor,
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
        # Grid-y packs output-N tile and cluster rank.
        self.kernel(tiled_mma, tma_atom_a, tma_tensor_a, b, c, bias, a_smem_layout_staged).launch(
            grid=(
                cute.ceil_div(c.layout.shape[0], self.cta_m),
                cute.ceil_div(c.layout.shape[1], self.cta_n) * self.split_k,
                c.layout.shape[2],
            ),
            block=(self.threads_per_cta, 1, 1),
            cluster=self.cluster_shape,
            # The tactic's own footprint (not the whole SMEM) so small tiles
            # can run two CTAs per SM.
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=True,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        mA: cute.Tensor,  # (Gemm_M, Gemm_K, Gemm_L) TMA coordinate tensor
        mB: cute.Tensor,  # (Gemm_N, Gemm_K, Gemm_L), K-major
        mC: cute.Tensor,  # (Gemm_M, Gemm_N, Gemm_L), M-major
        mBias: cute.Tensor,  # Broadcast bias
        a_smem_layout_staged: cute.ComposedLayout,
    ):
        """Allocate storage and dispatch the specialized warps."""
        stages = self.num_ab_stage
        ab_dtype = mB.element_type
        mnk_tiler = (self.mma_tiler_mn[0], self.mma_tiler_mn[1], self.cta_k)
        block_idx = cute.arch.block_idx()
        bidx = block_idx[0]
        if cutlass.const_expr(self.split_k > 1):
            split_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            n_idx = block_idx[1] // self.split_k
        else:
            split_rank = Int32(0)
            n_idx = block_idx[1]
        l_idx = block_idx[2]
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())

        sA = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            a_smem_layout_staged,
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )
        sB = cute_ext.allocate(
            ab_dtype,
            cute.AddressSpace.smem,
            sm100_utils.make_smem_layout_b(tiled_mma, mnk_tiler, ab_dtype, stages),
            alignment=_AB_BUFFER_ALIGN_BYTES,
        )

        acc_layout = cute_ext.make_tmem_layout_acc(tiled_mma, self.mma_tiler_mn, acc_stage=1)
        c_tiler_mn = (self.cta_m, self.cta_n)

        bar_full = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_empty = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(stages),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_tma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_mma_epilog = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        bar_tmem_alloc = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_MBARRIER_BYTES,
        ).iterator
        tmem_base_ptr = cute_ext.allocate(
            cutlass.Int32,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=_TMEM_POINTER_BYTES,
        ).iterator
        # Column-contiguous output tile: lets the owner store 16-byte vectors
        # (the TMEM partition gives each thread one column of many tokens).
        staging = cute_ext.allocate(
            mC.element_type,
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
            bar_reduce = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=_MBARRIER_BYTES,
            ).iterator
        else:
            # Dummy operands for the compile-time-elided reduction.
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
                    # Owner arrival plus peer transaction-byte credits.
                    cute.arch.mbarrier_init(bar_reduce, 1)

        cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.split_k > 1):
            # Publish peer barriers before cross-CTA stores.
            cute.arch.cluster_arrive_relaxed()
        else:
            cute.arch.barrier()

        # Host validation guarantees an equal, tail-free K partition.
        k_tile_count = cute.size(mB, mode=[1]) // self.cta_k // self.split_k
        k_tile_start = split_rank * k_tile_count

        if cutlass.const_expr(self.split_k > 1):
            cute.arch.cluster_wait()

        # Warp 3 is idle; warps 4-7 run the epilogue.
        if warp_idx == 0:
            cpasync.prefetch_descriptor(tma_atom_a)
            gA = cute.local_tile(
                mA,
                cute.slice_(mnk_tiler, (None, 0, None)),
                (None, None, None),
            )
            tCgA = tiled_mma.get_slice(0).partition_A(gA)
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                0,
                cute.make_layout(1),
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            self.dma_warp_a(
                bar_full,
                bar_empty,
                tma_atom_a,
                tAgA[(None, bidx, None, l_idx)],
                tAsA,
                cute.size_in_bytes(
                    ab_dtype,
                    cute.slice_(a_smem_layout_staged, (None, None, None, 0)),
                ),
                k_tile_start,
                k_tile_count,
            )
        elif warp_idx == 1:
            self.dma_warp(
                bar_full,
                bar_empty,
                bar_tma_epilog,
                cute.local_tile(mB, (self.cta_n, self.cta_k), (n_idx, None, l_idx)),
                sB,
                cute_ext.get_cta_v_map_ab(mB, mnk_tiler, tiled_mma, "B"),
                k_tile_start,
                k_tile_count,
                False,
            )
        elif warp_idx == 2:
            self.mma_warp(
                bar_full,
                bar_empty,
                bar_mma_epilog,
                bar_tmem_alloc,
                tiled_mma,
                sA,
                sB,
                tmem_base_ptr,
                acc_layout,
                self.cta_k // cute.size(tiled_mma.shape_mnk, mode=[2]),
                k_tile_count,
            )
        elif warp_idx >= 4:
            self.epilog_warp(
                bar_tma_epilog,
                bar_mma_epilog,
                bar_tmem_alloc,
                tmem_base_ptr,
                acc_layout,
                cute.local_tile(mC, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.local_tile(mBias, c_tiler_mn, (bidx, n_idx, l_idx)),
                cute.arch.thread_idx()[0] - 128,
                mC.element_type,
                utils.LayoutEnum.from_tensor(mC),
                mailbox,
                bar_reduce,
                split_rank,
                staging,
                cute.size(mC, mode=[1]),
                n_idx,
                cute.size(mC, mode=[0]) - bidx * self.cta_m,
            )

    @cute.experimental.jit
    def _wait_bar(self, bar_ptr, phase):
        while _mbarrier_test_wait_acquire_cta(bar_ptr.toint(), phase) == Int32(0):
            pass

    @cute.experimental.jit
    def dma_warp_a(
        self,
        bar_full,
        bar_empty,
        tma_atom_a: cute.CopyAtom,
        tAgA_slice: cute.Tensor,
        tAsA: cute.Tensor,
        tx_bytes: cutlass.Constexpr,
        k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            self._wait_bar(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(bar_full + stage, tx_bytes)
            cute.copy(
                tma_atom_a,
                tAgA_slice[(None, k_tile_start + k_tile)],
                tAsA[(None, stage)],
                tma_bar_ptr=bar_full + stage,
                cache_policy=Int64(_EVICT_FIRST),
            )
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1
        cute.arch.griddepcontrol_launch_dependents()
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def dma_warp(
        self,
        bar_full,
        bar_empty,
        bar_tma_epilog,
        g_tile: cute.Tensor,
        s_tile: cute.Tensor,
        cta_v_map: cute.Layout,
        k_tile_start: cutlass.Int32,
        k_tile_count: cutlass.Int32,
        is_a: cutlass.Constexpr,
    ):
        stages = self.num_ab_stage
        if cutlass.const_expr(not is_a):
            cute.arch.griddepcontrol_wait()

        empty_phase = cutlass.Int32(1)
        for k_tile in cutlass.range(k_tile_count, unroll=1):
            stage = k_tile % stages
            self._wait_bar(bar_empty + stage, empty_phase)
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_full + stage,
                    cute.size_in_bytes(
                        s_tile.element_type,
                        cute.slice_(s_tile.layout, (None, None, None, 0)),
                    ),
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

        if cutlass.const_expr(is_a):
            cute.arch.griddepcontrol_launch_dependents()
        else:
            cute.arch.mbarrier_arrive(bar_tma_epilog)
        self._drain_producer(bar_empty, empty_phase, k_tile_count)

    @cute.experimental.jit
    def _drain_producer(
        self,
        bar_empty,
        empty_phase: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        stages = self.num_ab_stage
        for tail in cutlass.range(stages, unroll=1):
            stage = (tail + k_tile_count) % stages
            self._wait_bar(bar_empty + stage, empty_phase)
            if stage == stages - 1:
                empty_phase = empty_phase ^ 1

    @cute.experimental.jit
    def mma_warp(
        self,
        bar_full,
        bar_empty,
        bar_mma_epilog,
        bar_tmem_alloc,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        mma_inst_tile_k: cutlass.Constexpr,
        k_tile_count: cutlass.Int32,
    ):
        num_tmem_cols = max(32, 1 << (self.cta_n - 1).bit_length())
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
            self._wait_bar(bar_full + stage, full_phase)
            prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
            for k_block in range(mma_inst_tile_k):
                if k_block == 0:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                else:
                    mma_atom.set(tcgen05.Field.ACCUMULATE, True)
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
        # Phase 0 (the allocation, with the epilogue's first arrivals) completes before this warp's phase-1 arrival.
        self._wait_bar(bar_tmem_alloc, 0)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        self._wait_bar(bar_tmem_alloc, 1)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        cute.arch.dealloc_tmem(tmem_ptr, num_tmem_cols, is_two_cta=False)

    @cute.experimental.jit
    def epilog_warp(
        self,
        bar_tma_epilog,
        bar_mma_epilog,
        bar_tmem_alloc,
        tmem_base_ptr,
        acc_layout: cutlass.Constexpr,
        gD_tile: cute.Tensor,
        gBias_tile: cute.Tensor,
        epi_tid: cutlass.Int32,
        c_dtype: cutlass.Constexpr,
        d_layout: cutlass.Constexpr,
        mailbox,
        bar_reduce,
        split_rank: cutlass.Int32,
        staging: cute.Tensor,
        rows: cutlass.Int32,
        n_idx: cutlass.Int32,
        m_valid: cutlass.Int32,
    ):
        """``m_valid``: this tile's output columns inside the shard (the last tile of a shard that is
        not a whole number of tiles, e.g. 224 columns at TP32, stores only those)."""
        # Wait until MMA publishes the TMEM base pointer.
        cute.arch.mbarrier_arrive(bar_tmem_alloc)
        self._wait_bar(bar_tmem_alloc, 0)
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
                c_dtype,
                self.acc_dtype,
                epi_tile,
                False,
            ),
            acc_view,
        )
        gD_epi = cute.flat_divide(gD_tile, epi_tile)

        # Match each epilogue thread's TMEM partition in RMEM.
        rmem_layout = cute_ext.make_t2r_rmem_layout(tiled_copy_t2r, gD_epi, epi_tid)
        rAcc = cute_ext.allocate(
            self.acc_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        rD = cute_ext.allocate(
            c_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        thr_t2r = tiled_copy_t2r.get_slice(epi_tid)

        bias_dtype = gBias_tile.element_type
        rBias = cute_ext.allocate(
            bias_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        rBiasAcc = cute_ext.allocate(
            self.acc_dtype,
            cute.AddressSpace.rmem,
            rmem_layout,
            alignment=32,
        )
        bias_rank = Int32(OWNER_RANK)
        if cutlass.const_expr(self.ao_rd):
            bias_rank = split_rank
        if split_rank == bias_rank:
            self._wait_bar(bar_tma_epilog, 0)
            bias_tile = cute.flat_divide(gBias_tile, epi_tile)[None, None, 0, 0]
            bias_src = thr_t2r.partition_D(bias_tile)
            cute.autovec_copy(bias_src, rBias)
            rBiasAcc.store(rBias.load().to(self.acc_dtype))

        self._wait_bar(bar_mma_epilog, 0)
        prims.tcgen05_fence(prims.Tcgen05Fence.AFTER_THREAD_SYNC)
        cute_ext.partition_and_copy(thr_t2r, acc_view, rAcc)
        # Make tcgen05.ld visible before TMEM release and RMEM use.
        cute.arch.fence_view_async_tmem_load()
        prims.tcgen05_fence(prims.Tcgen05Fence.BEFORE_THREAD_SYNC)
        cute.arch.mbarrier_arrive(bar_tmem_alloc)

        # Peers publish FP32 partials; only rank 0 reduces and stores. The mailbox holds, per peer
        # and per 4-value group, the 128 epilogue threads' 16-byte vectors side by side, so the
        # peers' remote stores and the owner's loads are bank-conflict free.
        if cutlass.const_expr(self.ao_rd):
            # Epilogue registers [8q, 8q + 8) hold tile tokens [16q, 16q + 16) on every thread (t2r partition
            # (((2,2,8),1),1,1):(((1@1,8@0,8@1),0),0,0)), so rank q reduces register quarter q of every thread.
            assert self.split_k == 4 and self.cta_m == 64 and self.cta_n == 64
            assert cute.size(rmem_layout) == 32
            qv = 8
            slot = self.epilog_threads * qv
            if epi_tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bar_reduce, (self.split_k - 1) * slot * _FP32_BYTES
                )
            mine = split_rank * Int32(slot)
            for q in cutlass.range_constexpr(self.split_k):
                for g in cutlass.range_constexpr(2):
                    v = q * qv + g * 4
                    dst = mailbox.iterator + mine + Int32(g * self.epilog_threads * 4) + epi_tid * 4
                    if split_rank == Int32(q):
                        _st_shared_f32x4(dst, rAcc[v], rAcc[v + 1], rAcc[v + 2], rAcc[v + 3])
                    else:
                        _store_shared_remote_v4(
                            rAcc[v], rAcc[v + 1], rAcc[v + 2], rAcc[v + 3], dst, bar_reduce, Int32(q)
                        )
            while mbarrier_test_wait_acquire_cluster(bar_reduce.toint(), Int32(0)) == 0:
                pass
            # Rank order: ((rank 0 + rank 1) + rank 2) + rank 3, per value.
            sums = [None] * qv
            for src_rank in cutlass.range_constexpr(self.split_k):
                for g in cutlass.range_constexpr(2):
                    w = _load_shared_f32x4(
                        mailbox.iterator + Int32(src_rank * slot + g * self.epilog_threads * 4) + epi_tid * 4
                    )
                    for j in cutlass.range_constexpr(4):
                        k = g * 4 + j
                        sums[k] = w[j] if src_rank == 0 else sums[k] + w[j]
            for q in cutlass.range_constexpr(self.split_k):
                if split_rank == Int32(q):
                    for k in cutlass.range_constexpr(qv):
                        rAcc[q * qv + k] = sums[k]
        if cutlass.const_expr(self.split_k > 1 and not self.ao_rd):
            assert cute.size(rmem_layout) == self.mailbox_elements // (
                (self.split_k - 1) * self.epilog_threads
            )
            values_per_thread = cutlass.const_expr(cute.size(rmem_layout))
            values_per_peer = cutlass.const_expr(self.epilog_threads * values_per_thread)
            group_stride = cutlass.const_expr(self.epilog_threads * 4)
            if split_rank != OWNER_RANK:
                for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                    _store_shared_remote_v4(
                        rAcc[value_idx],
                        rAcc[value_idx + 1],
                        rAcc[value_idx + 2],
                        rAcc[value_idx + 3],
                        mailbox.iterator
                        + (split_rank - Int32(1)) * values_per_peer
                        + (value_idx // 4) * group_stride
                        + epi_tid * 4,
                        bar_reduce,
                        Int32(OWNER_RANK),
                    )
            else:
                if epi_tid == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        bar_reduce, self.expected_transaction_bytes
                    )
                while mbarrier_test_wait_acquire_cluster(bar_reduce.toint(), Int32(0)) == 0:
                    pass
                # Rank order: ((rank 0 + rank 1) + rank 2) + rank 3, per value.
                for peer in cutlass.range_constexpr(self.split_k - 1):
                    for value_idx in cutlass.range_constexpr(0, values_per_thread, 4):
                        partials = _load_shared_f32x4(
                            mailbox.iterator
                            + peer * values_per_peer
                            + (value_idx // 4) * group_stride
                            + epi_tid * 4
                        )
                        for lane_value in cutlass.range_constexpr(4):
                            rAcc[value_idx + lane_value] = (
                                rAcc[value_idx + lane_value] + partials[lane_value]
                            )

        store_rank = Int32(OWNER_RANK)
        if cutlass.const_expr(self.ao_rd):
            store_rank = split_rank
        if split_rank == store_rank:
            # Round the GEMM to BF16, add the BF16 shared shard in FP32, round
            # again (the unfused tail's rounding points); -0 -> +0 keeps every
            # stored fragment distinct from the mailbox's empty marker.
            fused = (rAcc.load().to(c_dtype).to(self.acc_dtype) + rBiasAcc.load()).to(c_dtype)
            fused = cute.where(fused == cute.zeros_like(fused), cute.zeros_like(fused), fused)
            rD.store(fused)
            cute_ext.partition_and_copy(thr_t2r, rD, staging)
            cute.arch.barrier(barrier_id=_EPILOG_BARRIER_ID, number_of_threads=self.epilog_threads)
            chunks_per_token = self.cta_m // 8
            total_chunks = self.cta_n * chunks_per_token
            out_base = gD_tile.iterator.toint()
            if cutlass.const_expr(self.ao_rd):
                # Rank r owns tile tokens [16r, 16r + 16): chunks [128r, 128r + 128), one per thread.
                assert total_chunks == self.split_k * self.epilog_threads
                chunk = epi_tid + split_rank * Int32(self.epilog_threads)
                token = chunk // Int32(chunks_per_token)
                column = (chunk - token * Int32(chunks_per_token)) * Int32(8)
                if n_idx * Int32(self.cta_n) + token < rows and column < m_valid:
                    stmc_bf16x8(
                        out_base + (cutlass.Int64(token) * self.hidden_dim + cutlass.Int64(column)) * 2,
                        _load_shared_u32x4(staging.iterator + token * Int32(self.cta_m) + column),
                    )
            else:
                for i in cutlass.range_constexpr(
                    (total_chunks + self.epilog_threads - 1) // self.epilog_threads
                ):
                    chunk = epi_tid + Int32(i * self.epilog_threads)
                    token = chunk // Int32(chunks_per_token)
                    column = (chunk - token * Int32(chunks_per_token)) * Int32(8)
                    if (
                        chunk < Int32(total_chunks)
                        and n_idx * Int32(self.cta_n) + token < rows
                        and column < m_valid
                    ):
                        packed = _load_shared_u32x4(
                            staging.iterator + token * Int32(self.cta_m) + column
                        )
                        stmc_bf16x8(
                            out_base
                            + (cutlass.Int64(token) * self.hidden_dim + cutlass.Int64(column)) * 2,
                            packed,
                        )

        # The reduction mbarrier covers remote stores; no cluster barrier needed.


@cute.experimental.jit
def _launch(
    gemm_op: cutlass.Constexpr,
    weight: cute.Tensor,
    tokens: cute.Tensor,
    shared: cute.Tensor,
    rows: Int32,
    output_multicast: cutlass.Int64,
    hidden_dim: cutlass.Constexpr,
    shard_dim: cutlass.Constexpr,
    max_m: cutlass.Constexpr,
    stream: _cuda.CUstream,
):
    """``weight`` [shard, K] and ``tokens`` [M, K] K-major; ``shared`` the
    rank's [max_m, shard] slice (row stride ``hidden_dim``); the output is this
    rank's [M, shard] slice of the [max_m, hidden_dim] mailbox at
    ``output_multicast`` (multicast address of the slice's first element)."""
    k = cute.size(weight, mode=[1])
    m_a = cute.make_tensor(weight.iterator, cute.make_layout((shard_dim, k, 1), stride=(k, 1, 0)))
    m_b = cute.make_tensor(tokens.iterator, cute.make_layout((rows, k, 1), stride=(k, 1, 0)))
    m_c = cute.make_tensor(
        cute.make_ptr(BFloat16, output_multicast, cute.AddressSpace.gmem, assumed_align=16),
        cute.make_layout((shard_dim, rows, 1), stride=(1, hidden_dim, 0)),
    )
    m_s = cute.make_tensor(
        shared.iterator, cute.make_layout((shard_dim, max_m, 1), stride=(1, hidden_dim, 0))
    )
    gemm_op(m_a, m_b, m_c, m_s, stream)


def tactic_for_m(m: int, shard_dim: int, latent_dim: int = 3584) -> SplitKTactic:
    """Measured choice per token count (shard 896 at TP8, 448 at TP16, 224 at TP32)."""
    if (
        shard_dim <= 224
        and m <= 8
        and (latent_dim // _CTA_K) % 14 == 0
        and _environment.get("TRTLLM_K31_MOE_TAIL_SPLITK14", "0").strip().lower()
        in ("1", "true", "yes", "on")
    ):
        return SplitKTactic(64, 8, 14, 2)
    if shard_dim <= 448 and m <= 16 and (latent_dim // _CTA_K) % 7 == 0:
        # TP16 (7 weight tiles -> 49 CTAs) / TP32 (4 weight tiles -> 28 CTAs), M <= 16:
        # 7-way K split gives 4 K-tiles/CTA (all 4 resident in SMEM) and lifts SM utilization.
        return SplitKTactic(64, 8 if m <= 8 else 16, 7, 4)
    if shard_dim == 896 and 8 < m <= 64:
        # TP8 (14 weight tiles), 9-64 tokens: token tiles of half the bucket (84-112 CTAs, each
        # owner's epilogue reduces half the values); the bucket's split-K map, so the same bits.
        return SplitKTactic(64, 8 if m <= 16 else 16, 4 if m <= 32 else 2, 7)
    if m <= 32 and (shard_dim >= 896 or m <= 16):
        # One token tile; 14 x 4 CTAs at TP8 (all K stages resident).
        base = SplitKTactic(64, next(n for n in (8, 16, 32) if n >= m), 4, _MIN_AB_STAGES)
        return dataclasses.replace(
            base, ab_stages=min(_max_ab_stages_for(base, _SMEM_CAPACITY_BYTES), 7)
        )
    # Larger M: every K stage resident (measured: deeper K pipelines beat more
    # CTAs). TP8 (14 weight tiles): 32-token tiles, split 2 (one wave up to 128
    # tokens). TP16 (7 weight tiles): split 4 to keep enough CTAs.
    if shard_dim >= 896:
        return SplitKTactic(64, 32, 2, 7)
    return SplitKTactic(64, 16 if m <= 64 else 32, 4, 7)


#: Whole-K tactics (split 1): (largest token count, token tile, A/B stages), ascending; the last serves any M above.
#: GB300, the 224 x 3584 TP32 shard, cold weights, CUDA graph, us per call at 33-192 rows: token tile 16 with 11
#: stages 5.38-5.39 (8 / 12: 5.38-5.55; 16 / 7: 5.73; 32 / 9: 5.90; 64 / 6: 8.3-8.6); cuBLAS's whole 7168 x 3584
#: GEMM 11.4-13.8.
_WHOLE_K_TILES = ((192, 16, 11),)


def whole_k_tactic_for_m(m: int) -> SplitKTactic:
    """Tactic that accumulates the whole K in one pass (no DSMEM reduction), for the rows where the unfused path's
    cuBLAS GEMM does not split K (the two-shot-only tail): the same bits as that GEMM."""
    _, mma_n, stages = next((t for t in _WHOLE_K_TILES if m <= t[0]), _WHOLE_K_TILES[-1])
    return SplitKTactic(64, mma_n, 1, stages)


_COMPILED: dict = {}


class SplitKMulticastUpProjection:
    """Compiled launchers per tactic for one (shard, latent, hidden, max_m)."""

    def __init__(self, *, latent_dim: int, hidden_dim: int, shard_dim: int, max_m: int) -> None:
        if latent_dim % _CTA_K:
            raise ValueError("latent_dim must be a multiple of 128")
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.shard_dim = shard_dim
        self.max_m = max_m

    def compile_for(self, m: int, device: _torch.device, whole_k: bool = False):
        """The launcher of ``m`` tokens' tactic: ``tactic_for_m``, or with ``whole_k`` ``whole_k_tactic_for_m``."""
        tactic = (
            whole_k_tactic_for_m(m) if whole_k else tactic_for_m(m, self.shard_dim, self.latent_dim)
        )
        if (self.latent_dim // _CTA_K) % tactic.split_k:
            raise ValueError(f"{tactic} does not split K={self.latent_dim}")
        if _smem_bytes(tactic, tactic.ab_stages) > _SMEM_CAPACITY_BYTES:
            raise ValueError(f"{tactic} exceeds shared memory")
        key = (device.index, tactic, self.latent_dim, self.hidden_dim, self.shard_dim, self.max_m)
        if key not in _COMPILED:
            kernel = SplitKDenseGemmKernel(tactic=tactic, hidden_dim=self.hidden_dim)
            weight = _torch.empty(
                (self.shard_dim, self.latent_dim), dtype=_torch.bfloat16, device=device
            )
            tokens = _torch.empty(
                (self.max_m, self.latent_dim), dtype=_torch.bfloat16, device=device
            )
            shared = _torch.empty(
                (self.max_m, self.hidden_dim), dtype=_torch.bfloat16, device=device
            )
            _COMPILED[key] = cute_ext.compile(
                _launch,
                kernel,
                from_dlpack(weight, assumed_align=32),
                from_dlpack(tokens, assumed_align=32).mark_compact_shape_dynamic(
                    mode=0, stride_order=(0, 1)
                ),
                from_dlpack(shared[:, : self.shard_dim], assumed_align=32),
                Int32(self.max_m),
                cutlass.Int64(0),
                self.hidden_dim,
                self.shard_dim,
                self.max_m,
                _cuda.CUstream(_torch.cuda.current_stream(device).cuda_stream),
            )
        return _COMPILED[key]

    def __call__(self, compiled, weight, tokens, shared_shard, output_multicast: int) -> None:
        compiled(
            from_dlpack(weight.detach(), assumed_align=32),
            from_dlpack(tokens, assumed_align=32).mark_compact_shape_dynamic(
                mode=0, stride_order=(0, 1)
            ),
            from_dlpack(shared_shard, assumed_align=32),
            Int32(tokens.shape[0]),
            cutlass.Int64(output_multicast),
            _cuda.CUstream(_torch.cuda.current_stream(tokens.device).cuda_stream),
        )
