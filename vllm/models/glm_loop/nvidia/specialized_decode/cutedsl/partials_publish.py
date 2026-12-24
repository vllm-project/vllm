# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The small-M MoE engine's finalize (`sm103/moe/finalize.py`) fused with the
Lamport mailbox publish.

Run without its finalize, the engine leaves for M rows the FP32 quarter
partials of every top-k slot `partials[4][M][8][hidden]`, the shared expert's
`shared_partials[4][M][hidden]`, and per slot its expert id (< 0: none), BF16
routing weight (as FP32) and FC2 output scale `[M][8]`. As in the finalize,
one 256-thread CTA covers 256 consecutive outputs of one row, one a thread,
every load issued before the sums, and each output is computed operation for
operation as the finalize does:

    routed = fma(w_k, bf16(g_k * (((p_0 + p_1) + p_2) + p_3)), routed)
             for k = 0..7 with ids[k] >= 0
    shared = (((s_0 + 0) + s_1) + s_2) + s_3
    out    = bf16(bf16(routed) + bf16(shared))

Every eighth lane gathers its lanes' eight BF16 outputs and multicasts them
into this rank's mailbox slot as `_PublishDeviceKernel` publishes a finalized
row, so the mailbox holds exactly the bytes of the finalize + publish pair.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass.utils import SmemAllocator

from vllm.models.common.ops.moe_tail_fusion.primitives import (
    ACTIVE_STAGE,
    NEXT_STAGE,
    VEC_BF16,
    load_volatile_u32,
    sanitize_negative_zero_u32x4,
    stmc_bf16x8,
    store_global_u32,
)

from ..sm103.moe._core_ptx import add_f32, ld_cg_f32, ld_cg_s32, mul_f32, round_bf16
from ..sm103.primitives.ptx_core import cvt_rn_bf16x2_f32, fma_rn

QUARTERS = 4
THREADS = 256


class _PartialsPublishDeviceKernel:
    def __init__(
        self, *, hidden: int, top_k: int, tp: int, rank: int, capacity_m: int
    ) -> None:
        if hidden % THREADS:
            raise ValueError("hidden must be a multiple of 256")
        self.hidden = hidden
        self.top_k = top_k
        self.tp = tp
        self.rank = rank
        self.capacity_m = capacity_m
        self.ctas_per_token = hidden // THREADS

    @cute.jit
    def __call__(
        self,
        partials: Int64,
        shared_partials: Int64,
        ids: Int64,
        weights: Int64,
        scales: Int64,
        stage_state: cute.Tensor,
        multicast: Int64,
        m: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            partials, shared_partials, ids, weights, scales, stage_state, multicast, m
        ).launch(
            grid=(m * self.ctas_per_token, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        partials: Int64,
        shared_partials: Int64,
        ids: Int64,
        weights: Int64,
        scales: Int64,
        stage_state: cute.Tensor,
        multicast: Int64,
        m: Int32,
    ) -> None:
        hidden, top_k = self.hidden, self.top_k
        block, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        token = block // self.ctas_per_token
        column = Int64((block % self.ctas_per_token) * THREADS + tidx)
        smem = SmemAllocator()
        slot_ids = smem.allocate_tensor(Int32, cute.make_layout(top_k), 4)
        slot_w = smem.allocate_tensor(Float32, cute.make_layout(top_k), 4)
        slot_g = smem.allocate_tensor(Float32, cute.make_layout(top_k), 4)
        # As `_PublishDeviceKernel`: triggering after the wait keeps everything
        # before the engine complete when the boundary's prologue runs.
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        rows = Int64(m)
        part = cute.make_rmem_tensor(cute.make_layout(QUARTERS * top_k), Float32)
        source = partials + column * 4
        for q in cutlass.range_constexpr(QUARTERS):
            for k in cutlass.range_constexpr(top_k):
                row = (Int64(q) * rows + Int64(token)) * top_k + k
                part[q * top_k + k] = ld_cg_f32(source + row * (hidden * 4))
        element = shared_partials + (Int64(token) * hidden + column) * 4
        stride = rows * (hidden * 4)
        s0 = ld_cg_f32(element)
        s1 = ld_cg_f32(element + stride)
        s2 = ld_cg_f32(element + 2 * stride)
        s3 = ld_cg_f32(element + 3 * stride)
        if tidx < top_k:
            offset = (Int64(token) * top_k + Int64(tidx)) * 4
            slot_ids[tidx] = ld_cg_s32(ids + offset)
            slot_w[tidx] = ld_cg_f32(weights + offset)
            slot_g[tidx] = ld_cg_f32(scales + offset)
        cute.arch.sync_threads()

        routed = Float32(0.0)
        for k in cutlass.range_constexpr(top_k):
            if slot_ids[k] >= 0:
                acc = add_f32(
                    add_f32(add_f32(part[k], part[top_k + k]), part[2 * top_k + k]),
                    part[3 * top_k + k],
                )
                expert = round_bf16(mul_f32(acc, slot_g[k]))
                routed = fma_rn(slot_w[k], expert, routed)
        shared = add_f32(add_f32(add_f32(add_f32(s0, Float32(0.0)), s1), s2), s3)
        value = add_f32(round_bf16(routed), round_bf16(shared))

        # Lane 8j gathers columns 8j..8j+7 as four BF16x2 words.
        word = cvt_rn_bf16x2_f32(value, cute.arch.shuffle_sync_down(value, offset=1))
        word2 = cute.arch.shuffle_sync_down(word, offset=2)
        words = cute.make_rmem_tensor(cute.make_layout(VEC_BF16 // 2), Uint32)
        words[0] = word
        words[1] = word2
        words[2] = cute.arch.shuffle_sync_down(word, offset=4)
        words[3] = cute.arch.shuffle_sync_down(word2, offset=4)
        stage = load_volatile_u32(stage_state.iterator + NEXT_STAGE)
        if tidx % VEC_BF16 == 0:
            slot = (
                (Int64(stage) * self.tp + self.rank) * self.capacity_m + Int64(token)
            ) * hidden + column
            stmc_bf16x8(
                multicast + slot * 2, sanitize_negative_zero_u32x4(words.load())
            )
        if block == 0 and tidx == 0:
            store_global_u32((stage_state.iterator + ACTIVE_STAGE).toint(), stage)
