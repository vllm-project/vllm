# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from FlashInfer 0.7.3.dev20261030 (Apache-2.0):
# flashinfer/gemm/kernels/dense_bf16_gemm_warp_splitk.py
"""`silu(x @ gate^T) * (x @ up^T)` for up to 16 rows of BF16 `x`, w = [gate; up].

One CTA computes 16 output columns for all rows. One warp streams its weight
rows, one the activations, and four multiply with mma.sync, each a quarter of
every K tile. They sum their partials through shared memory.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.runtime import make_fake_tensor
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims
from cutlass.experimental.cuda import TensorMap

from vllm.cute_utils import EVICT_FIRST, EVICT_NORMAL
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import VllmCuTeDSLJitKernel
from vllm.models.ergo.nvidia.ops.qkv_tcgen05 import BK, _tma_g2s_2d, tensor_map

MMA_SYNC_ROWS = 16  # above, tcgen05 (SmallMTcgen05) is faster
MMA_M, MMA_N, MMA_K = MMA_SHAPE = (16, 8, 16)
# A tile of weight rows: gate rows, then the up rows they pair with.
W_TILE, K_TILE = 32, 256
OUT_COLS = W_TILE // 2
WARP_LOAD_W, WARP_LOAD_X, LOAD_WARPS = 0, 1, 2
MMA_WARPS = 4
THREADS = (LOAD_WARPS + MMA_WARPS) * 32
# In shared memory each weight row starts 16 bytes further into a 128-byte line than
# the row before, so the eight rows of an `ldmatrix` don't share a bank.
W_STRIDE = K_TILE + 8
W_STAGE = W_TILE * W_STRIDE
K_PHASES = K_TILE // (MMA_WARPS * MMA_K)
M_ITERS = W_TILE // MMA_M
# Two FP32 of padding per 32 partials reduce shared-memory bank conflicts.
PARTIAL_GROUP, PADDED_GROUP = 32, 34


def _partial_offset(feature, token, token_tile: int):
    group_rows = PARTIAL_GROUP // token_tile
    return (
        (feature % group_rows) * token_tile
        + (feature // group_rows) * PADDED_GROUP
        + token
    )


def _smem_bytes(token_tile: int, stages: int) -> int:
    rings = (W_STAGE + token_tile * K_TILE) * 2 * stages
    return rings + 2 * 8 * stages  # two mbarriers per stage


def _w_fragment_offset(lane, mma_warp, m_iter, phase):
    """Element offset of one lane's `ldmatrix.x4` address in a weight stage."""
    linear = lane % 16 + (lane // 16) * 128 + phase * 256
    row = linear % MMA_M + m_iter * MMA_M
    col = linear // MMA_M + mma_warp * (K_TILE // MMA_WARPS)
    return row * W_STRIDE + col


def _x_pair_offset(lane, mma_warp, n_iter, pair, token_tile):
    """Element offset of one lane's `ldmatrix.x4` address in an activation stage."""
    linear = (
        lane % 8
        + ((lane % 32) // 8) * (token_tile * 8)
        + pair * 2 * token_tile * 16
        + n_iter * 8
    )
    row = linear % token_tile
    # One box of BK columns per MMA warp, with TMA's 128 B swizzle.
    col = (linear // token_tile) ^ ((row % 8) * 8)
    return (mma_warp * token_tile + row) * BK + col


@dsl_user_op
def _ldmatrix_x4(smem, offset, *, loc=None, ip=None):
    return prims.ldmatrix(
        smem.iterator.raw_ptr() + offset,
        num=4,
        layout=prims.MMALayout.ROW,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _copy_weight_row(dst, src, mbar, *, loc=None, ip=None):
    """Start copying one row of a K tile into shared memory. In the drafter's layers
    on B300, whole rows were faster than tiled TMA boxes and than cp.async."""
    llvm.inline_asm(
        None,
        [
            dst.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            Int64(src).ir_value(loc=loc, ip=ip),
            Int32(K_TILE * 2).ir_value(loc=loc, ip=ip),
            Int32(mbar.toint()).ir_value(loc=loc, ip=ip),
            # So that the rows of x, which every CTA reads, stay in L2.
            Int64(EVICT_FIRST).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        ".L2::cache_hint [$0], [$1], $2, [$3], $4;",
        "r,l,r,r,l,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _load_weight_tile(
    s_w: cute.Tensor,
    weight: cute.Tensor,
    full: cute.Pointer,
    block: Int32,
    k_tile: Int32,
    stage: Int32,
) -> None:
    cute.arch.mbarrier_arrive_and_expect_tx(full + stage, W_TILE * K_TILE * 2)
    for row in cutlass.range_constexpr(W_TILE):
        weight_row = block * OUT_COLS + row % OUT_COLS
        weight_row = weight_row + row // OUT_COLS * (cute.size(weight, mode=[0]) // 2)
        _copy_weight_row(
            s_w.iterator + stage * W_STAGE + row * W_STRIDE,
            Int64(weight.iterator.toint())
            + (Int64(weight_row) * cute.size(weight, mode=[1]) + k_tile * K_TILE) * 2,
            full + stage,
        )


class Fc1MmaSync:
    def __init__(self, token_tile: int):
        self.token_tile = token_tile
        limit = cutlass.utils.get_smem_capacity_in_bytes("sm_100")
        self.stages = limit // _smem_bytes(token_tile, 1)  # as deep as fits
        # Measured in the drafter's layers on B300 and GB300: leaving over 1.2 KB of an
        # SM free costs 1 us per launch at 8 rows; at 16 rows, filling it costs 0.5 us.
        spare = limit - _smem_bytes(token_tile, self.stages)
        self.padding = spare // 8 if token_tile == 8 else 0

    @cute.jit
    def __call__(self, weight, x, out, stream: cuda_driver.CUstream):
        m, k = x.shape
        # Boxes of exactly m rows: filling the rest with zeros would cost time.
        tm_x = tensor_map(x.iterator.toint(), k, m, m)
        self.kernel(weight, tm_x, out).launch(
            grid=(weight.shape[0] // W_TILE, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        weight: cute.Tensor,
        tm_x: cutlass.GridConstant[TensorMap],
        out: cute.Tensor,
    ):
        block, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        token_tile, stages = self.token_tile, self.stages
        partial_stride = W_TILE * token_tile // PARTIAL_GROUP * PADDED_GROUP
        k_tiles = cute.size(weight, mode=[1]) // K_TILE

        smem = cutlass.memory.SmemAllocator()
        x_stage = token_tile * K_TILE
        s_ring = smem.allocate_tensor(
            BFloat16, cute.make_layout((W_STAGE + x_stage) * stages), 1024
        )
        # x first: TMA needs its boxes 128-byte aligned, which weight stages aren't.
        s_x = cute.make_tensor(s_ring.iterator, cute.make_layout(x_stage * stages))
        s_w = cute.make_tensor(
            s_ring.iterator + x_stage * stages, cute.make_layout(W_STAGE * stages)
        )
        # The partials overlay the rings after the last multiply.
        partials = cute.make_tensor(
            cute.recast_ptr(s_ring.iterator, dtype=Float32),
            cute.make_layout(MMA_WARPS * partial_stride),
        )
        full = smem.allocate_array(Int64, stages, byte_alignment=8)
        empty = smem.allocate_array(Int64, stages + self.padding, byte_alignment=8)

        if warp_idx == WARP_LOAD_W:
            with cute.arch.elect_one():
                nvvm.prefetch(tm_x.get_ptr().ir_value(), tensormap=True)
                for stage in cutlass.range_constexpr(stages):
                    # The W and X loaders both arrive on a stage's full barrier.
                    cute.arch.mbarrier_init(full + stage, 2)
                    cute.arch.mbarrier_init(empty + stage, MMA_WARPS)
                # The first tile only needs this lane's own init.
                _load_weight_tile(s_w, weight, full, block, Int32(0), Int32(0))
        cute.arch.barrier()

        if warp_idx == WARP_LOAD_W:
            empty_phase = Int32(1)
            stage = Int32(1)
            for k_tile in cutlass.range(1, k_tiles, unroll=1):
                cute.arch.mbarrier_wait(empty + stage, empty_phase)
                # The MMA warps' arrives don't wait for their last reads of the stage.
                cute.arch.fence_proxy("async.shared", space="cta")
                with cute.arch.elect_one():
                    _load_weight_tile(s_w, weight, full, block, k_tile, stage)
                stage = stage + 1
                if stage == stages:
                    stage = Int32(0)
                    empty_phase = empty_phase ^ 1
        elif warp_idx == WARP_LOAD_X:
            # The next kernel starts with its own weights: launch it right away.
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()
            empty_phase = Int32(1)
            stage = Int32(0)
            for k_tile in cutlass.range(k_tiles, unroll=1):
                cute.arch.mbarrier_wait(empty + stage, empty_phase)
                cute.arch.fence_proxy("async.shared", space="cta")  # as above
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        full + stage, cute.size(out, mode=[0]) * K_TILE * 2
                    )
                    for box in cutlass.range_constexpr(MMA_WARPS):
                        _tma_g2s_2d(
                            Int32(s_x.iterator.toint())
                            + (stage * MMA_WARPS + box) * token_tile * BK * 2,
                            tm_x.get_ptr().toint(),
                            k_tile * K_TILE + box * BK,
                            Int32(0),
                            full + stage,
                            Int64(EVICT_NORMAL),
                        )
                stage = stage + 1
                if stage == stages:
                    stage = Int32(0)
                    empty_phase = empty_phase ^ 1
        else:
            mma_warp = warp_idx - LOAD_WARPS
            n_iters = token_tile // MMA_N
            values_per_lane = W_TILE * token_tile // cute.arch.WARP_SIZE
            acc = cute.make_rmem_tensor(cute.make_layout(values_per_lane), Float32)
            acc.fill(0.0)
            # Constant per lane except for the stage: computed outside the loop.
            w_offsets = tuple(
                tuple(
                    _w_fragment_offset(lane, mma_warp, m_iter, phase)
                    for phase in range(K_PHASES)
                )
                for m_iter in range(M_ITERS)
            )
            x_offsets = tuple(
                tuple(
                    _x_pair_offset(lane, mma_warp, n_iter, pair, token_tile)
                    for pair in range(K_PHASES // 2)
                )
                for n_iter in range(n_iters)
            )
            full_phase = Int32(0)
            # Fully unrolled, stages and phases are constants.
            for k_tile in cutlass.range(k_tiles, unroll_full=True):
                stage = k_tile % stages
                cute.arch.mbarrier_wait(full + stage, full_phase)
                w_base = stage * W_STAGE
                x_base = stage * x_stage
                w_regs = tuple(
                    tuple(
                        _ldmatrix_x4(s_w, w_base + w_offsets[m_iter][phase])
                        for phase in range(K_PHASES)
                    )
                    for m_iter in range(M_ITERS)
                )
                x_regs = tuple(
                    tuple(
                        _ldmatrix_x4(s_x, x_base + x_offsets[n_iter][pair])
                        for pair in range(K_PHASES // 2)
                    )
                    for n_iter in range(n_iters)
                )
                for phase in cutlass.range_constexpr(K_PHASES):
                    for n_iter in cutlass.range_constexpr(n_iters):
                        x_pair = x_regs[n_iter][phase // 2]
                        x_half = (phase % 2) * 2
                        for m_iter in cutlass.range_constexpr(M_ITERS):
                            base = (m_iter * n_iters + n_iter) * 4
                            result = prims.mma_sync(
                                llvm.StructType.get_literal([Float32.mlir_type] * 4),
                                shape=MMA_SHAPE,
                                layout_a=prims.MMALayout.ROW,
                                layout_b=prims.MMALayout.COL,
                                operand_a=[
                                    w_regs[m_iter][phase][i].ir_value()
                                    for i in range(4)
                                ],
                                operand_b=[
                                    x_pair[x_half + i].ir_value() for i in range(2)
                                ],
                                operand_c=[acc[base + i].ir_value() for i in range(4)],
                                multiplicand_a_ptx_type=prims.MMAType.BF16,
                                multiplicand_b_ptx_type=prims.MMAType.BF16,
                            )
                            for i in cutlass.range_constexpr(4):
                                acc[base + i] = Float32(
                                    llvm.extractvalue(Float32.mlir_type, result, [i])
                                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(empty + stage)
                if stage == stages - 1:
                    full_phase = full_phase ^ 1
            prims.barrier_cta_sync(1, thread_count=MMA_WARPS * 32)
            for value in cutlass.range_constexpr(values_per_lane):
                atom = value % 4
                m_iter = value // 4 // n_iters
                n_iter = value // 4 % n_iters
                feature = lane // 4 + 8 * (atom // 2) + m_iter * MMA_M
                token = MMA_N * n_iter + 2 * (lane % 4) + atom % 2
                partials[
                    mma_warp * partial_stride
                    + _partial_offset(feature, token, token_tile)
                ] = acc[value]
            prims.barrier_cta_sync(1, thread_count=MMA_WARPS * 32)

            # All MMA warps share the outputs: one alone took 0.7 us longer.
            lanes = MMA_WARPS * 32
            for value in cutlass.range_constexpr(OUT_COLS * token_tile // lanes):
                col = lane % OUT_COLS
                token = (value * lanes + mma_warp * 32 + lane) // OUT_COLS
                gate = Float32(0)
                up = Float32(0)
                for peer in cutlass.range_constexpr(MMA_WARPS):
                    base = peer * partial_stride
                    gate = (
                        gate + partials[base + _partial_offset(col, token, token_tile)]
                    )
                    up = (
                        up
                        + partials[
                            base + _partial_offset(col + OUT_COLS, token, token_tile)
                        ]
                    )
                if token < cute.size(out, mode=[0]):
                    # cute.math.rcp has a slow path even with fastmath.
                    sigmoid = cute.arch.rcp_approx(
                        1.0 + cute.math.exp(-gate, fastmath=True)
                    )
                    out[token, block * OUT_COLS + col] = (gate * sigmoid * up).to(
                        out.element_type
                    )


class Fc1MmaSyncJit(VllmCuTeDSLJitKernel["Fc1MmaSyncJit.CompileKey"]):
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        token_tile: int
        n: int
        k: int

    @staticmethod
    def kernel(key: CompileKey) -> Fc1MmaSync:
        return Fc1MmaSync(key.token_tile)

    def get_warmup_keys(self, rows: Iterable[int], n: int, k: int) -> list[CompileKey]:
        assert n % W_TILE == 0 and k % K_TILE == 0
        return [self.CompileKey(8 if m <= 8 else 16, n, k) for m in rows]

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        n, k = compile_key.n, compile_key.k
        m = cute.sym_int32()
        weight = make_fake_tensor(BFloat16, (n, k), (k, 1), assumed_align=16)
        x = make_fake_tensor(BFloat16, (m, k), (k, 1), assumed_align=16)
        out = make_fake_tensor(BFloat16, (m, n // 2), (n // 2, 1), assumed_align=16)
        return weight, x, out

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor):
        (compile_key,) = self.get_warmup_keys((x.shape[0],), *weight.shape)
        self._get_or_compile(compile_key)(weight, x, out)


FC1_MMA_SYNC_JIT = Fc1MmaSyncJit()
