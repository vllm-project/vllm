# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90a WarpSplitK GEMM with zero-copy NVLS Lamport multicast publish epilogue
(`ERGO_SM90_LAMPORT_WARP_ZC=1`).

Combines FlashInfer's SM90a-native `CpAsyncWarpSplitKKernel` (cp.async L2
evict_first + ldmatrix.x4 + mma.sync.m16n8k16 + PDL, zero cluster barriers,
M=1..64) with the LamportMailbox zero-copy `multimem.st` epilogue from
`unpooler.py` — eliminating both the 4-wave SM90a Unpooler tax AND the separate
Lamport publish kernel launch AND the unused HBM output write across all 64
`attention.wo` and 63 `shared_expert.down_proj` projections (M=1..64).
"""

from __future__ import annotations

import functools
import os

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch as _torch
from cutlass import Int32, Int64, Uint32, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import warp
from cutlass.cute.runtime import from_dlpack
from cutlass.experimental import primitives as prims

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.gemm.warp_splitk import (
    _A_LOADER_WARPS,
    _COMPUTE_WARPS,
    _CTA_RESERVED_SMEM,
    _MAILBOX_GROUP_VALUES,
    _MAILBOX_PADDED_GROUP_VALUES,
    _MAX_M,
    _MMA_SHAPE,
    _SM_SMEM_BYTES,
    WarpSplitKTactic,
    _a_fragment_offset,
    _b_pair_offset,
    _issue_weight_tile,
    _l2_policy_evict_first,
    _ldmatrix_x4,
    _make_smem_layout,
    _partial_offset,
    _smem_bytes,
    _view,
    check_tactic,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.mailbox import (
    LamportMailbox,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (
    ACTIVE_STAGE,
    NEXT_STAGE,
    load_volatile_u32,
    pack_bf16x2_rn,
    sanitize_negative_zero_u32x4,
    shuffle_sync_idx_u32,
    stmc_bf16x8,
    store_global_u32,
)


class WarpSplitKLamportKernel:
    """CpAsyncWarpSplitKKernel (output_tile=32) whose 4-warp parallel epilogue publishes
    directly into a LamportMailbox via NVLS `multimem.st` (no HBM output write)."""

    def __init__(
        self,
        tactic: WarpSplitKTactic,
        *,
        tp: int,
        rank: int,
        capacity_m: int,
        hidden_local: int,
        use_pdl: bool = True,
    ) -> None:
        if tactic.output_tile != 32:
            raise ValueError(
                "WarpSplitKLamportKernel requires output_tile=32, "
                f"got {tactic.output_tile}"
            )
        if tactic.token_tile % (2 * _COMPUTE_WARPS) != 0:
            raise ValueError(
                "WarpSplitKLamportKernel requires token_tile divisible by "
                f"{2 * _COMPUTE_WARPS}, got {tactic.token_tile}"
            )
        self.output_tile = tactic.output_tile
        self.token_tile = tactic.token_tile
        self.k_tile = tactic.k_tile
        self.stages = tactic.stages
        self.b_loader_warps = tactic.b_loader_warps
        self.compute_warp_base = _A_LOADER_WARPS + self.b_loader_warps
        self.threads = (self.compute_warp_base + _COMPUTE_WARPS) * 32
        self.load_threads = self.compute_warp_base * 32
        self.use_pdl = use_pdl
        self.smem_bytes = _smem_bytes(tactic) + 16
        self.tp = tp
        self.rank = rank
        self.capacity_m = capacity_m
        self.hidden_local = hidden_local

    @cute.experimental.jit
    def __call__(
        self,
        weight,
        activation,
        stage_state,
        mailbox_multicast_address: Int64,
        stream: _cuda.CUstream,
    ):
        sA_layout = _make_smem_layout(
            weight.element_type, self.output_tile, self.k_tile, self.stages
        )
        sB_layout = _make_smem_layout(
            activation.element_type, self.token_tile, self.k_tile, self.stages
        )
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(weight.element_type, cutlass.Float32, _MMA_SHAPE),
            cute.make_layout((1, 1, _COMPUTE_WARPS)),
            permutation_mnk=(self.output_tile, self.token_tile, self.k_tile),
        )
        self.kernel(
            weight,
            activation,
            stage_state,
            mailbox_multicast_address,
            sA_layout,
            sB_layout,
            tiled_mma,
        ).launch(
            grid=(
                cute.ceil_div(weight.shape[0], self.output_tile),
                cute.ceil_div(activation.shape[0], self.token_tile),
                1,
            ),
            block=(self.threads, 1, 1),
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        weight: cute.Tensor,
        activation: cute.Tensor,
        stage_state: cute.Tensor,
        mailbox_multicast_address: Int64,
        sA_layout: cute.ComposedLayout,
        sB_layout: cute.ComposedLayout,
        tiled_mma: cute.TiledMma,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        output_tile_idx, token_tile_idx, _ = cute.arch.block_idx()
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane_idx = tidx % cute.arch.WARP_SIZE
        reuse_stages = cute.size(weight, mode=[1]) > self.stages * self.k_tile

        sA = cute_ext.allocate(
            weight.element_type,
            cute.AddressSpace.smem,
            sA_layout,
            alignment=1024,
        )
        sB = cute_ext.allocate(
            activation.element_type,
            cute.AddressSpace.smem,
            sB_layout,
            alignment=1024,
        )
        values_per_lane = self.output_tile * self.token_tile // cute.arch.WARP_SIZE
        partial_stride = (
            self.output_tile * self.token_tile // _MAILBOX_GROUP_VALUES
        ) * _MAILBOX_PADDED_GROUP_VALUES
        partials = cute_ext.allocate(
            cutlass.Float32,
            cute.AddressSpace.smem,
            cute.make_layout(_COMPUTE_WARPS * partial_stride),
            alignment=16,
        )
        bar_full_arr = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(self.stages),
            alignment=8,
        )
        bar_empty_arr = cute_ext.allocate(
            cutlass.Int64,
            cute.AddressSpace.smem,
            cute.make_layout(self.stages),
            alignment=8,
        )
        s_stage = cute_ext.allocate(
            Uint32,
            cute.AddressSpace.smem,
            cute.make_layout(1),
            alignment=4,
        )
        bar_full = bar_full_arr.iterator
        bar_empty = bar_empty_arr.iterator
        k_tile_count = cute.size(weight, mode=[1]) // self.k_tile

        if warp_idx < _A_LOADER_WARPS:
            _issue_weight_tile(
                sA,
                weight,
                tidx,
                output_tile_idx,
                0,
                0,
                cutlass.Int64(0),
                self.output_tile,
                self.k_tile,
                False,
            )
        if warp_idx == self.compute_warp_base:  # noqa: SIM102
            if lane_idx < self.stages:
                cute.arch.mbarrier_init(bar_full + lane_idx, self.load_threads)
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_init(bar_empty + lane_idx, _COMPUTE_WARPS)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()

        if warp_idx < _A_LOADER_WARPS:
            weight_policy = _l2_policy_evict_first()
            empty_phase = cutlass.Int32(1)
            prims.cp_async_mbarrier_arrive(bar_full.llvm_ptr, noinc=True)
            for k_tile in cutlass.range(1, k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                _issue_weight_tile(
                    sA,
                    weight,
                    tidx,
                    output_tile_idx,
                    k_tile,
                    stage,
                    weight_policy,
                    self.output_tile,
                    self.k_tile,
                    True,
                )
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
        elif warp_idx < self.compute_warp_base:
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            b_loader_threads = self.b_loader_warps * 32
            local_tid = tidx - _A_LOADER_WARPS * 32
            copy_count = self.token_tile * self.k_tile // (8 * b_loader_threads)
            empty_phase = cutlass.Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                for copy_idx in cutlass.range_constexpr(copy_count):
                    linear = local_tid * 8 + copy_idx * b_loader_threads * 8
                    row = linear // self.k_tile
                    col = linear % self.k_tile
                    global_row = token_tile_idx * self.token_tile + row
                    if global_row < cute.size(activation, mode=[0]):
                        dst = (
                            sB.iterator.raw_ptr()
                            + stage * self.token_tile * self.k_tile
                            + row * self.k_tile
                            + (col ^ ((row % 8) * 8))
                        )
                        src = activation.iterator.raw_ptr() + activation.layout(
                            (global_row, k_tile * self.k_tile + col)
                        )
                        prims.cp_async_shared_global(dst, src, 16, "cg")
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
        else:
            mma_tid = tidx - self.compute_warp_base * cute.arch.WARP_SIZE
            compute_warp = warp_idx - self.compute_warp_base
            thr_mma = tiled_mma.get_slice(mma_tid)
            acc = cute.make_rmem_tensor(
                thr_mma.partition_shape_C((self.output_tile, self.token_tile)),
                cutlass.Float32,
            )
            acc.fill(0.0)
            k_phases = self.k_tile // (_COMPUTE_WARPS * _MMA_SHAPE[2])
            m_iters = self.output_tile // _MMA_SHAPE[0]
            n_iters = self.token_tile // _MMA_SHAPE[1]
            a_offsets = tuple(
                tuple(
                    _a_fragment_offset(
                        lane_idx, compute_warp, m_iter, phase, self.k_tile
                    )
                    for phase in range(k_phases)
                )
                for m_iter in range(m_iters)
            )
            b_offsets = tuple(
                tuple(
                    _b_pair_offset(
                        lane_idx,
                        compute_warp,
                        n_iter,
                        pair,
                        self.token_tile,
                        self.k_tile,
                    )
                    for pair in range(k_phases // 2)
                )
                for n_iter in range(n_iters)
            )
            a_stage_elems = self.output_tile * self.k_tile
            b_stage_elems = self.token_tile * self.k_tile
            full_phase = cutlass.Int32(0)
            for k_tile in cutlass.range(k_tile_count, unroll_full=True):
                stage = k_tile % self.stages
                cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                a_base = stage * a_stage_elems
                b_base = stage * b_stage_elems
                a_registers = tuple(
                    tuple(
                        _ldmatrix_x4(sA, a_base + a_offsets[m_iter][phase])
                        for phase in range(k_phases)
                    )
                    for m_iter in range(m_iters)
                )
                b_registers = tuple(
                    tuple(
                        _ldmatrix_x4(sB, b_base + b_offsets[n_iter][pair])
                        for pair in range(k_phases // 2)
                    )
                    for n_iter in range(n_iters)
                )
                for phase in cutlass.range_constexpr(k_phases):
                    for n_iter in cutlass.range_constexpr(n_iters):
                        packed_b = b_registers[n_iter][phase // 2]
                        b_offset = (phase % 2) * 2
                        for m_iter in cutlass.range_constexpr(m_iters):
                            acc_base = (m_iter * n_iters + n_iter) * 4
                            result = prims.mma_sync(
                                llvm.StructType.get_literal(
                                    [cutlass.Float32.mlir_type] * 4
                                ),
                                shape=_MMA_SHAPE,
                                layout_a=prims.MMALayout.ROW,
                                layout_b=prims.MMALayout.COL,
                                operand_a=[
                                    a_registers[m_iter][phase][i].ir_value()
                                    for i in range(4)
                                ],
                                operand_b=[
                                    packed_b[b_offset + i].ir_value() for i in range(2)
                                ],
                                operand_c=[
                                    acc[acc_base + i].ir_value() for i in range(4)
                                ],
                                multiplicand_a_ptx_type=prims.MMAType.BF16,
                                multiplicand_b_ptx_type=prims.MMAType.BF16,
                            )
                            for i in cutlass.range_constexpr(4):
                                acc[acc_base + i] = cutlass.Float32(
                                    llvm.extractvalue(
                                        cutlass.Float32.mlir_type, result, [i]
                                    )
                                )
                if const_expr(reuse_stages):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive(bar_empty + stage)
                if stage == self.stages - 1:
                    full_phase = full_phase ^ 1
            for value in cutlass.range_constexpr(values_per_lane):
                atom = value % 4
                fragment = value // 4
                m_iter = fragment // n_iters
                n_iter = fragment % n_iters
                feature = lane_idx // 4 + 8 * (atom // 2) + m_iter * _MMA_SHAPE[0]
                token = 8 * n_iter + 2 * (lane_idx % 4) + atom % 2
                partials[
                    compute_warp * partial_stride
                    + _partial_offset(feature, token, self.token_tile)
                ] = acc[value]
            # Load NEXT_STAGE once per CTA (1 thread instead of 128 -> 128x fewer
            # uncached volatile L2 reads) and broadcast through SMEM across the
            # existing compute-warp barrier at zero extra barrier cost.
            if compute_warp == 0 and lane_idx == 0:
                st_val = load_volatile_u32(stage_state.iterator + NEXT_STAGE)
                s_stage[0] = st_val
                if output_tile_idx == 0 and token_tile_idx == 0:
                    store_global_u32(stage_state.iterator + ACTIVE_STAGE, st_val)
            prims.barrier_cta_sync(1, thread_count=_COMPUTE_WARPS * 32)

            # Zero-copy Lamport NVLS multicast publish epilogue across all 4 warps.
            # At this point bar_full is done, so B-loaders already passed PDL wait.
            # token_tile in {8, 16, 32} => rounds = token_tile // 2 in {4, 8, 16},
            # always divisible by _COMPUTE_WARPS = 4 (1, 2, or 4 parallel rounds/warp).
            lamport_stage = s_stage[0]

            q = lane_idx % 4
            lead = Int32(lane_idx - q)
            token_base = token_tile_idx * self.token_tile
            m_total = cute.size(activation, mode=[0])
            rounds_per_warp = (self.token_tile // 2) // _COMPUTE_WARPS
            for r in cutlass.range_constexpr(rounds_per_warp):
                rnd = compute_warp + r * _COMPUTE_WARPS
                # Warp-uniform guard: all 32 lanes share (token_base, rnd, m_total),
                # so out-of-bounds token pairs skip SMEM reduction and shuffles cleanly.
                if token_base + rnd * 2 < m_total:
                    token = rnd * 2 + (lane_idx // 16)
                    j = lane_idx % 16
                    lo = cutlass.Float32(0.0)
                    hi = cutlass.Float32(0.0)
                    for peer in cutlass.range_constexpr(_COMPUTE_WARPS):
                        base = peer * partial_stride
                        lo = (
                            lo
                            + partials[
                                base + _partial_offset(j * 2, token, self.token_tile)
                            ]
                        )
                        hi = (
                            hi
                            + partials[
                                base
                                + _partial_offset(j * 2 + 1, token, self.token_tile)
                            ]
                        )
                    word = pack_bf16x2_rn(lo, hi)
                    packed = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
                    for i in cutlass.range_constexpr(4):
                        packed[i] = shuffle_sync_idx_u32(word, lead + Int32(i))
                    global_token = token_base + token
                    if q == 0 and global_token < m_total:
                        col = Int64(output_tile_idx * 32) + Int64((j // 4) * 8)
                        element = (
                            (Int64(lamport_stage) * self.tp + self.rank)
                            * self.capacity_m
                            + Int64(global_token)
                        ) * self.hidden_local + col
                        stmc_bf16x8(
                            mailbox_multicast_address + element * 2,
                            sanitize_negative_zero_u32x4(packed.load()),
                        )


def _lamport_warp_tactic(m: int, n: int, k: int, sms: int) -> WarpSplitKTactic:
    token = 8 if m <= 8 else 16 if m <= 16 else 32
    k_tile = 256 if k % 256 == 0 and k // 256 != 2 else 128
    ctas = (n // 32) * -(-m // token)
    resident = max(1, -(-ctas // sms))
    best = None
    for stages in range(2, min(16, k // k_tile) + 1):
        t = WarpSplitKTactic(32, token, k_tile, stages, 2)
        if resident * (_smem_bytes(t) + 16 + _CTA_RESERVED_SMEM) <= _SM_SMEM_BYTES:
            best = t
    if best is None:
        best = WarpSplitKTactic(32, token, k_tile, 2, 2)
    check_tactic(best, n, k)
    return best


@functools.cache
def compile_warp_splitk_lamport(
    device_index: int,
    n: int,
    k: int,
    tactic: WarpSplitKTactic,
    tp: int,
    rank: int,
    capacity_m: int,
    hidden_local: int,
):
    check_tactic(tactic, n, k)
    with _torch.accelerator.device_index(device_index):
        w = _view(_torch.empty((n, k), device="cuda", dtype=_torch.bfloat16))
        x = _view(
            _torch.empty((_MAX_M, k), device="cuda", dtype=_torch.bfloat16),
            dynamic_m=True,
        )
        st = from_dlpack(
            _torch.empty((2,), device="cuda", dtype=_torch.int32), assumed_align=4
        )
        stream = _cuda.CUstream(_torch.cuda.current_stream().cuda_stream)
        return cute_ext.compile(
            WarpSplitKLamportKernel(
                tactic,
                tp=tp,
                rank=rank,
                capacity_m=capacity_m,
                hidden_local=hidden_local,
                use_pdl=True,
            ),
            w,
            x,
            st,
            Int64(0),
            stream,
        )


class WarpSplitKLamportPublisher:
    """Zero-copy WarpSplitK -> NVLS LamportMailbox publisher (drop-in for
    `Unpooler` `.run(x, out)` with `max_m = mailbox.capacity`)."""

    def __init__(self, weight: _torch.Tensor, mailbox: LamportMailbox) -> None:
        n, k = int(weight.shape[0]), int(weight.shape[1])
        if (
            weight.dtype != _torch.bfloat16
            or weight.stride() != (k, 1)
            or weight.data_ptr() % 32 != 0
            or n % 32 != 0
            or k % 128 != 0
            or k // 128 > 64
            or mailbox.width != n
        ):
            raise ValueError(
                f"WarpSplitKLamport unsupported for weight [{n}, {k}] / "
                f"mailbox {mailbox.width}"
            )
        self.n = n
        self.k = k
        # Cap at 32 by default: M > 32 spawns ceil(M/32) >= 2 token tiles, reading
        # the full 16 MB weight matrix twice from HBM.
        cap_m = int(mailbox.capacity)
        env_max = int(os.environ.get("ERGO_SM90_LAMPORT_WARP_ZC_MAX_M", "32"))
        env_min = int(os.environ.get("ERGO_SM90_LAMPORT_WARP_ZC_MIN_M", "1"))
        self.max_m = max(1, min(cap_m, env_max))
        self.min_m = max(1, min(self.max_m, env_min))
        self.weight_view = _view(weight)
        self.stage_view = from_dlpack(mailbox.stage_state.detach(), assumed_align=4)
        self.address = Int64(mailbox.multicast)
        sms = _torch.cuda.get_device_properties(weight.device).multi_processor_count
        index = weight.device.index
        tactics = {
            m: _lamport_warp_tactic(m, n, k, sms)
            for m in range(self.min_m, self.max_m + 1)
        }
        unique_codes = {
            t: compile_warp_splitk_lamport(
                index,
                n,
                k,
                t,
                mailbox.tp,
                mailbox.rank,
                mailbox.capacity,
                mailbox.width,
            )
            for t in set(tactics.values())
        }
        self.codes = {m: unique_codes[t] for m, t in tactics.items()}

    def run(self, x: _torch.Tensor, out: _torch.Tensor | None = None) -> _torch.Tensor:
        m = int(x.shape[0])
        code = self.codes[m]
        stream = _cuda.CUstream(_torch.cuda.current_stream(x.device).cuda_stream)
        code(
            self.weight_view,
            _view(x, dynamic_m=True),
            self.stage_view,
            self.address,
            stream,
        )
        return out if out is not None else x
