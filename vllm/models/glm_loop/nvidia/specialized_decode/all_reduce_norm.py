# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lamport TP all-reduce fused with the residual add, RMSNorm and the next
GEMM's activation quantization, for few-token decode boundaries.

Copied from GLM-5.3's specialized decode
(`vllm/models/glm5next/nvidia/specialized_decode/all_reduce_norm.py` and the
publish kernel of its `all_reduce_mhc.py`). A publish kernel multicasts this
rank's partial sublayer output into an NVLink multicast mailbox, or, for the
MoE, sums its routes and shared output straight into it
(`cutedsl/finalize_publish.py`), or the small-M engine's partials with its
finalize's arithmetic (`cutedsl/partials_publish.py`); then a cluster of CTAs
per token (`_ClusterNormDeviceKernel`; one CTA, `_NormDeviceKernel`) polls
every rank's contribution, sums it in FP32, rounds it to BF16 as the
collective returns it, adds the residual and RMS-normalizes the sum. With
`quant`, the norm kernel also writes the normalized row's FP8 codes and packed
UE8M0 per-128 scales, the stock DeepGEMM activation quantization of that row,
for the next linear.
"""

from __future__ import annotations

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_compact_tensor

from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.moe_output import MoEOutput
from vllm.models.common.ops.moe_tail_fusion.primitives import (
    ACTIVE_STAGE,
    LAMPORT_GENERATIONS,
    NEXT_STAGE,
    VEC_BF16,
    WARP_SIZE,
    bf16x8_to_packed_u32x4,
    current_cu_stream,
    fragment_has_negative_zero,
    load_global_bf16_as_f32,
    load_global_u32x4,
    load_global_u64,
    load_volatile_u32,
    make_fake_dynamic_compact_tensor,
    map_shared_to_peer,
    packed_u32x4_to_bf16x8,
    sanitize_negative_zero_u32x4,
    stmc_bf16x8,
    store_global_u32,
    store_global_u32x4,
    store_lamport_sentinel_u32x4,
    store_shared_cluster_f32,
    to_cute,
    to_cute_dynamic,
)

from ..ops import ll_mxfp8
from ..ops.cutedsl.primitives import (
    asm,
    float_bits,
    mx_exponent,
    mx_rescale,
    pack_fp8,
)
from ..ops.gemv import GROUP, Publish, _round_bf16, _store_bf16_if, _ue8m0_scale
from ..ops.oneshot import _store8, _store_u8
from .cutedsl.finalize_publish import (
    _FinalizePublishReduceDeviceKernel,
    _QuadFinalizePublishDeviceKernel,
)
from .cutedsl.partials_publish import _PartialsPublishDeviceKernel

logger = init_logger(__name__)

# Threads per quantization group: one 8-value fragment each.
_GROUP_THREADS = GROUP // VEC_BF16
_MX_THREADS = 32 // VEC_BF16


@asm((Uint32, Float32), pure=True)
def _nvfp4_block_scale(amax, global_scale):
    """The NVFP4 block scale of vLLM's `cvt_warp_fp16_to_fp4`: E4M3 of
    `global_scale * (amax * rcp(6))` (nearest, saturated) as its byte, and the
    values' multiplier `rcp(scale * rcp(global_scale))` (0 for a zero scale),
    with the approximate reciprocals."""
    code = (
        "{ .reg .f32 s,r,g; .reg .b16 h,z; .reg .b32 w; .reg .pred p; "
        "rcp.approx.ftz.f32 r,0f40C00000; mul.ftz.f32 s,$2,r; mul.ftz.f32 s,$3,s; "
        "mov.f32 r,0f00000000; cvt.rn.satfinite.e4m3x2.f32 h,r,s; "
        "cvt.u32.u16 $0,h; and.b32 $0,$0,255; "
        "cvt.rn.f16x2.e4m3x2 w,h; mov.b32 {h,z},w; cvt.f32.f16 s,h; "
        "rcp.approx.ftz.f32 g,$3; mul.ftz.f32 g,s,g; rcp.approx.ftz.f32 g,g; "
        "setp.eq.f32 p,s,0f00000000; selp.f32 $1,0f00000000,g,p; }"
    )
    return code, "=r,=f,f,f", (amax, global_scale)


@asm(Uint32, pure=True)
def _e2m1x8(x0, x1, x2, x3, x4, x5, x6, x7, inverse):
    """Eight values times `inverse` as E2M1 codes (nearest, saturated), value
    `i` in nibble `i` (`fp32_vec8_to_e2m1`)."""
    code = (
        "{ .reg .f32 a,b,c,d,e,f,g,h; .reg .b8 b0,b1,b2,b3; "
        "mul.ftz.f32 a,$1,$9; mul.ftz.f32 b,$2,$9; mul.ftz.f32 c,$3,$9; "
        "mul.ftz.f32 d,$4,$9; mul.ftz.f32 e,$5,$9; mul.ftz.f32 f,$6,$9; "
        "mul.ftz.f32 g,$7,$9; mul.ftz.f32 h,$8,$9; "
        "cvt.rn.satfinite.e2m1x2.f32 b0,b,a; cvt.rn.satfinite.e2m1x2.f32 b1,d,c; "
        "cvt.rn.satfinite.e2m1x2.f32 b2,f,e; cvt.rn.satfinite.e2m1x2.f32 b3,h,g; "
        "mov.b32 $0,{b0,b1,b2,b3}; }"
    )
    return code, "=r,f,f,f,f,f,f,f,f,f", (x0, x1, x2, x3, x4, x5, x6, x7, inverse)


@asm(Float32)
def _load_f32(address):
    return "ld.global.nc.f32 $0,[$1];", "=f,l", (address,)


@asm()
def _store_u32(address, word):
    return "st.global.b32 [$0],$1;", "l,r", (address, word)


@cute.jit
def _nvfp4_epilogue(
    xs, local_amax, codes, scales, global_scale, token, fragment, hidden
):
    """The MoE's NVFP4 input quantization of the thread's 8 BF16 values (`xs`;
    a 16-value block spans two adjacent threads) as vLLM's `scaled_fp4_quant`
    writes it: codes [M, hidden / 2], E4M3 scales [M, hidden / 16] row-major."""
    amax = cute.arch.fmax(local_amax, cute.arch.shuffle_sync_bfly(local_amax, offset=1))
    code, inverse = _nvfp4_block_scale(amax, _load_f32(global_scale))
    word = _e2m1x8(*[xs[i] for i in range(VEC_BF16)], inverse)
    _store_u32(codes + Int64(token) * (hidden // 2) + Int64(fragment) * 4, word)
    if fragment % 2 == 0:
        _store_u8(scales + Int64(token) * (hidden // 16) + Int64(fragment // 2), code)


@cute.jit
def _gmem_ptr(tensor: cute.Tensor, element: Int64, align: cutlass.Constexpr[int]):
    return cute.make_ptr(
        tensor.element_type,
        (tensor.iterator + element).llvm_ptr,
        cute.AddressSpace.gmem,
        assumed_align=align,
    )


class _PublishDeviceKernel:
    """Multicasts this rank's [M, hidden] partial into the Lamport mailbox.

    The boundary may launch before its stores: it reads the mailbox stage only
    after its own PDL wait."""

    def __init__(self, *, hidden: int, tp: int, rank: int, capacity_m: int):
        self.hidden = hidden
        self.tp = tp
        self.rank = rank
        self.capacity_m = capacity_m
        self.threads = 128
        self.ctas_per_token = hidden // VEC_BF16 // self.threads

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        stage_state: cute.Tensor,
        multicast: Int64,
        m: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(x, stage_state, multicast).launch(
            grid=(m * self.ctas_per_token, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, x: cute.Tensor, stage_state: cute.Tensor, multicast: Int64):
        block, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        token = block // self.ctas_per_token
        column = Int64((block % self.ctas_per_token) * self.threads + tidx) * VEC_BF16
        # Triggering after the wait keeps everything before the producer
        # complete when the boundary's prologue runs.
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        element = Int64(token) * self.hidden + column
        words = sanitize_negative_zero_u32x4(
            load_global_u32x4(_gmem_ptr(x, element, 16))
        )
        stage = load_volatile_u32(stage_state.iterator + NEXT_STAGE)
        slot = (
            (Int64(stage) * self.tp + self.rank) * self.capacity_m + Int64(token)
        ) * self.hidden + column
        stmc_bf16x8(multicast + slot * 2, words)
        if block == 0 and tidx == 0:
            store_global_u32(stage_state.iterator + ACTIVE_STAGE, stage)


class _OwnerReduceDeviceKernel:
    """The two-shot protocol's reduce (FlashInfer's BT owner reduce, as in
    DeepSeek-V4.1's `all_reduce_mhc`), run by the publish kernels' CTAs of 128
    threads after their stores (`reduce`): for the tokens this rank owns (`t %
    tp == rank`), it polls every rank's contribution, sums them in FP32 in
    rank order from zero and rounds the sum to BF16, as the one-shot norm
    kernel does, and multicasts the sums into every rank's reduced mailbox
    `[stage][token]`, which a norm kernel built for one source then reads
    (`0 + sum` is the sum: both protocols give the same bits). It resets its
    contribution slots; the norm kernel advances the stage."""

    def __init__(
        self,
        *,
        hidden: int,
        tp: int,
        rank: int,
        capacity_m: int,
        owner_capacity: int,
        threads: int = 128,
    ) -> None:
        self.hidden = hidden
        self.tp = tp
        self.rank = rank
        self.capacity_m = capacity_m
        self.owner_capacity = owner_capacity
        self.threads = threads
        self.fragments = hidden // VEC_BF16
        if self.fragments % threads:
            raise ValueError("unsupported hidden size")
        self.ctas_per_token = self.fragments // threads

    @cute.jit
    def reduce(self, contributions, reduced_multicast, m, stage, block, tidx):
        """The owned tokens' fragments of CTA `block` of the calling grid: its
        last `ceil(M / tp) * hidden / 1024` CTAs, which start after the others
        (whose stores they wait for) have been dispatched."""
        grid, _, _ = cute.arch.grid_dim()
        owned = (m + Int32(self.tp - 1)) // Int32(self.tp)
        index = Int32(block) - (Int32(grid) - owned * self.ctas_per_token)
        local = index // self.ctas_per_token
        token = local * self.tp + self.rank
        column = Int64((index % self.ctas_per_token) * self.threads + tidx) * VEC_BF16
        if index >= Int32(0) and token < m:
            packed = [
                cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
                for _ in range(self.tp)
            ]
            pending = Uint32((1 << self.tp) - 1)
            while pending != Uint32(0):
                for source in cutlass.range_constexpr(self.tp):
                    if (pending >> Uint32(source)) & Uint32(1):
                        slot = (
                            (Int64(stage) * self.tp + source) * self.owner_capacity
                            + Int64(local)
                        ) * self.hidden + column
                        packed[source].store(
                            load_global_u32x4(
                                _gmem_ptr(contributions, slot, 16), volatile=True
                            )
                        )
                pending = Uint32(0)
                for source in cutlass.range_constexpr(self.tp):
                    if fragment_has_negative_zero(packed[source].load()):
                        pending = pending | Uint32(1 << source)
            reduced = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
            reduced.fill(0.0)
            for source in cutlass.range_constexpr(self.tp):
                reduced.store(
                    reduced.load()
                    + packed_u32x4_to_bf16x8(packed[source].load()).to(Float32)
                )
            # A sum from +0 of nonzero BF16 values is never -0: the sentinel
            # guard changes no value.
            out = (Int64(stage) * self.capacity_m + Int64(token)) * self.hidden
            stmc_bf16x8(
                reduced_multicast + (out + column) * 2,
                sanitize_negative_zero_u32x4(
                    bf16x8_to_packed_u32x4(reduced.load().to(BFloat16))
                ),
            )
            for source in cutlass.range_constexpr(self.tp):
                slot = (
                    (Int64(stage) * self.tp + source) * self.owner_capacity
                    + Int64(local)
                ) * self.hidden + column
                store_lamport_sentinel_u32x4(
                    Int64((contributions.iterator + slot).toint())
                )


class _PublishReduceDeviceKernel(_OwnerReduceDeviceKernel):
    """The two-shot publish and owner reduce of a plain partial in one
    kernel: every CTA stores its fragments of this rank's rows only into
    their owners' contribution mailboxes `[stage][rank][t // tp]` (owner `t %
    tp`, through the int64 table `owners` of every rank's mailbox address),
    then the last CTAs reduce this rank's owned tokens. Every CTA stores
    before it polls, and the grid (`M * hidden / 1024` CTAs of 128 threads)
    is resident at once, so no CTA waits on one that cannot run."""

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        stage_state: cute.Tensor,
        owners: Int64,
        contributions: cute.Tensor,
        reduced_multicast: Int64,
        m: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(x, stage_state, owners, contributions, reduced_multicast, m).launch(
            grid=(m * self.ctas_per_token, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        stage_state: cute.Tensor,
        owners: Int64,
        contributions: cute.Tensor,
        reduced_multicast: Int64,
        m: Int32,
    ) -> None:
        block, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        token = block // self.ctas_per_token
        column = Int64((block % self.ctas_per_token) * self.threads + tidx) * VEC_BF16
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        element = Int64(token) * self.hidden + column
        words = sanitize_negative_zero_u32x4(
            load_global_u32x4(_gmem_ptr(x, element, 16))
        )
        stage = load_volatile_u32(stage_state.iterator + NEXT_STAGE)
        owner = load_global_u64(owners + Int64(token % self.tp) * 8)
        slot = (
            (Int64(stage) * self.tp + self.rank) * self.owner_capacity
            + Int64(token // self.tp)
        ) * self.hidden + column
        store_global_u32x4(owner + slot * 2, words)
        if block == 0 and tidx == 0:
            store_global_u32(stage_state.iterator + ACTIVE_STAGE, stage)
        self.reduce(contributions, reduced_multicast, m, stage, block, tidx)


class _PublishColumnsDeviceKernel:
    """Multicasts this rank's [M, width] column slice (columns
    `rank * width ..`) into the Lamport mailbox, the other columns as zeros: an
    all-gather of disjoint slices through the all-reduce mailbox."""

    def __init__(self, *, hidden: int, tp: int, rank: int, capacity_m: int):
        self.hidden = hidden
        self.tp = tp
        self.rank = rank
        self.capacity_m = capacity_m
        self.width = hidden // tp
        self.threads = 128
        self.ctas_per_token = hidden // VEC_BF16 // self.threads

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        stage_state: cute.Tensor,
        multicast: Int64,
        m: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(x, stage_state, multicast).launch(
            grid=(m * self.ctas_per_token, 1, 1),
            block=(self.threads, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(self, x: cute.Tensor, stage_state: cute.Tensor, multicast: Int64):
        block, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        token = block // self.ctas_per_token
        column = Int64((block % self.ctas_per_token) * self.threads + tidx) * VEC_BF16
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        local = column - Int64(self.rank * self.width)
        words = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        words.fill(0)
        if local >= Int64(0) and local < Int64(self.width):
            element = Int64(token) * self.width + local
            words.store(
                sanitize_negative_zero_u32x4(
                    load_global_u32x4(_gmem_ptr(x, element, 16))
                )
            )
        stage = load_volatile_u32(stage_state.iterator + NEXT_STAGE)
        slot = (
            (Int64(stage) * self.tp + self.rank) * self.capacity_m + Int64(token)
        ) * self.hidden + column
        stmc_bf16x8(multicast + slot * 2, words.load())
        if block == 0 and tidx == 0:
            store_global_u32(stage_state.iterator + ACTIVE_STAGE, stage)


class _NormDeviceKernel:
    """One CTA per token, one 8-element fragment per thread.

    It lets its dependents launch after its poll, or (`trigger_at_entry`) at
    entry: for the attention inputs, whose dependent (`fused_qkv_a` on the
    low-latency GEMM) loads its weights before its own grid wait and reads
    this kernel's outputs only after it, so those loads overlap the poll."""

    def __init__(
        self,
        *,
        hidden: int,
        tp: int,
        capacity_m: int,
        eps: float,
        quant: bool,
        mx: bool,
        commit: bool = False,
        gate: bool = False,
        mx_swizzled: bool = False,
        trigger_at_entry: bool = False,
        nvfp4: bool = False,
    ):
        # `nvfp4`: write the MoE's NVFP4 input quantization (`_nvfp4_epilogue`)
        # to `codes` / `scales`, with the global scale (FP32) at `mx_codes`.
        assert not (nvfp4 and (quant or mx))
        self.nvfp4 = nvfp4
        self.trigger_at_entry = trigger_at_entry
        self.hidden = hidden
        self.tp = tp
        self.capacity_m = capacity_m
        self.eps = eps
        self.quant = quant
        self.mx = mx
        self.mx_swizzled = mx_swizzled
        self.commit = commit
        self.gate = gate
        self.threads = hidden // VEC_BF16
        if self.threads % WARP_SIZE or self.threads > 1024 or hidden % GROUP:
            raise ValueError("unsupported hidden size")
        self.warps = self.threads // WARP_SIZE

    @cute.jit
    def __call__(
        self,
        mailbox: cute.Tensor,
        residual: cute.Tensor,
        gamma: cute.Tensor,
        residual_output: cute.Tensor,
        norm_output: cute.Tensor,
        stage_state: cute.Tensor,
        codes: Int64,
        scales: Int64,
        mn: Int32,
        mx_codes: Int64,
        mx_scales: Int64,
        cycle_input: cute.Tensor,
        cycle_output: cute.Tensor,
        gate_weight: cute.Tensor,
        gate_bias: Int64,
        region: Int64,
        m: Int32,
        stream,
    ) -> None:
        self.kernel(
            mailbox, residual, gamma, residual_output, norm_output, stage_state,
            codes, scales, mn, mx_codes, mx_scales,
            cycle_input, cycle_output, gate_weight, gate_bias, region,
        ).launch(
            grid=(m, 1, 1),
            block=(self.threads, 1, 1),
            smem=self.warps * 8,
            stream=stream,
            use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self,
        mailbox: cute.Tensor,
        residual: cute.Tensor,
        gamma: cute.Tensor,
        residual_output: cute.Tensor,
        norm_output: cute.Tensor,
        stage_state: cute.Tensor,
        codes: Int64,
        scales: Int64,
        mn: Int32,
        mx_codes: Int64,
        mx_scales: Int64,
        cycle_input: cute.Tensor,
        cycle_output: cute.Tensor,
        gate_weight: cute.Tensor,
        gate_bias: Int64,
        region: Int64,
    ) -> None:
        hidden = self.hidden
        tidx, _, _ = cute.arch.thread_idx()
        token, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        column = Int64(tidx) * VEC_BF16
        element = Int64(token) * hidden + column
        if cutlass.const_expr(self.trigger_at_entry):
            cute.arch.griddepcontrol_launch_dependents()

        # The residual was written before the publish kernel's producer started.
        residual_values = packed_u32x4_to_bf16x8(
            load_global_u32x4(_gmem_ptr(residual, element, 16))
        ).to(Float32)
        gamma_values = packed_u32x4_to_bf16x8(
            load_global_u32x4(_gmem_ptr(gamma, column, 16))
        ).to(Float32)

        cute.arch.griddepcontrol_wait()

        active_stage = load_volatile_u32(stage_state.iterator + ACTIVE_STAGE)
        # Every rank's fragment is polled in one round of independent loads,
        # so a round costs one memory latency, not one per rank.
        packed = [
            cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            for _ in range(self.tp)
        ]
        pending = Uint32((1 << self.tp) - 1)
        while pending != Uint32(0):
            for source in cutlass.range_constexpr(self.tp):
                if (pending >> Uint32(source)) & Uint32(1):
                    slot = (
                        (Int64(active_stage) * self.tp + source) * self.capacity_m
                        + Int64(token)
                    ) * hidden + column
                    packed[source].store(
                        load_global_u32x4(_gmem_ptr(mailbox, slot, 16), volatile=True)
                    )
            pending = Uint32(0)
            for source in cutlass.range_constexpr(self.tp):
                if fragment_has_negative_zero(packed[source].load()):
                    pending = pending | Uint32(1 << source)
        reduced = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
        reduced.fill(0.0)
        for source in cutlass.range_constexpr(self.tp):
            reduced.store(
                reduced.load()
                + packed_u32x4_to_bf16x8(packed[source].load()).to(Float32)
            )

        if token == 0 and tidx == 0:
            store_global_u32(
                stage_state.iterator + NEXT_STAGE,
                (active_stage + Uint32(1)) % Uint32(LAMPORT_GENERATIONS),
            )
        if cutlass.const_expr(not self.trigger_at_entry):
            cute.arch.griddepcontrol_launch_dependents()
        for source in cutlass.range_constexpr(self.tp):
            slot = (
                (Int64(active_stage) * self.tp + source) * self.capacity_m
                + Int64(token)
            ) * hidden + column
            store_lamport_sentinel_u32x4(Int64((mailbox.iterator + slot).toint()))

        # The all-reduced sublayer output is BF16, as the collective returns it.
        summed = (reduced.load().to(BFloat16).to(Float32) + residual_values).to(
            BFloat16
        )
        if cutlass.const_expr(self.commit):
            # `cycle_input + beta * (summed - cycle_input)`, each op in BF16.
            start = packed_u32x4_to_bf16x8(
                load_global_u32x4(_gmem_ptr(cycle_input, element, 16))
            ).to(Float32)
            beta = load_global_bf16_as_f32(region + Int64(token) * 2)
            delta = (summed.to(Float32) - start).to(BFloat16).to(Float32)
            summed = (start + (delta * beta).to(BFloat16).to(Float32)).to(BFloat16)
        store_global_u32x4(
            Int64((residual_output.iterator + element).toint()),
            bf16x8_to_packed_u32x4(summed),
        )
        if cutlass.const_expr(self.gate):
            store_global_u32x4(
                Int64((cycle_output.iterator + element).toint()),
                bf16x8_to_packed_u32x4(summed),
            )
        values = summed.to(Float32)
        square = (values * values).reduce(
            cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0
        )
        for offset in cutlass.range_constexpr(5):
            square = square + cute.arch.shuffle_sync_bfly(
                square, offset=1 << offset, mask=-1, mask_and_clamp=31
            )
        smem = cutlass.utils.SmemAllocator()
        warp_sums = smem.allocate_array(Float32, self.warps * 2)
        if lane == 0:
            cute.arch.store((warp_sums + warp).llvm_ptr, square)
        cute.arch.barrier()
        total = Float32(0.0)
        for w in cutlass.range_constexpr(self.warps):
            total = total + cute.arch.load((warp_sums + w).llvm_ptr, Float32)
        inv_rms = cute.math.rsqrt(total / Float32(hidden) + Float32(self.eps))
        if cutlass.const_expr(self.gate):
            # The next cycle's `beta = sigmoid(gate(rms_norm(x)))` as the
            # stock ops round it: a parameter-free RMSNorm (`F.rms_norm` with no
            # eps, which on BF16 input adds FP32's eps, not BF16's), the BF16
            # linear with its bias, then the sigmoid.
            gate_rms = cute.math.rsqrt(total / Float32(hidden) + Float32(GATE_EPS))
            weights = packed_u32x4_to_bf16x8(
                load_global_u32x4(_gmem_ptr(gate_weight, column, 16))
            ).to(Float32)
            gate_in = (values * gate_rms).to(BFloat16).to(Float32)
            dot = (gate_in * weights).reduce(
                cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0
            )
            for offset in cutlass.range_constexpr(5):
                dot = dot + cute.arch.shuffle_sync_bfly(
                    dot, offset=1 << offset, mask=-1, mask_and_clamp=31
                )
            if lane == 0:
                cute.arch.store((warp_sums + self.warps + warp).llvm_ptr, dot)
            cute.arch.barrier()
            if tidx == 0:
                logit = load_global_bf16_as_f32(gate_bias)
                for w in cutlass.range_constexpr(self.warps):
                    logit = logit + cute.arch.load(
                        (warp_sums + self.warps + w).llvm_ptr, Float32
                    )
                logit = _round_bf16(logit)
                gated = Float32(1.0) / (Float32(1.0) + cute.math.exp(-logit))
                _store_bf16_if(
                    region + Int64(self.capacity_m + token) * 2, gated, Uint32(1)
                )
        normed = (values * inv_rms * gamma_values).to(BFloat16)
        store_global_u32x4(
            Int64((norm_output.iterator + element).toint()),
            bf16x8_to_packed_u32x4(normed),
        )
        x = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
        x.store(normed.to(Float32))
        local_amax = Float32(0.0)
        for i in cutlass.range_constexpr(VEC_BF16):
            local_amax = cute.arch.fmax(local_amax, cute.arch.fmax(x[i], -x[i]))
        if cutlass.const_expr(self.nvfp4):
            _nvfp4_epilogue(x, local_amax, codes, scales, mx_codes, token, tidx, hidden)
        if cutlass.const_expr(self.mx):
            # MXFP8 of the BF16 row as `mxfp8_e4m3_quantize` (the MoE's
            # input quantization): per 32 values (4 threads) a UE8M0 scale,
            # non-swizzled [M, hidden / 32], or (`mx_swizzled`, the
            # low-latency GEMM's operand) F8_128x4 for M <= 128.
            amax = local_amax
            for shift in cutlass.range_constexpr(2):
                amax = cute.arch.fmax(
                    amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift)
                )
            mx_scale = mx_exponent(amax)
            inverse = mx_rescale(mx_scale)
            words = [
                pack_fp8(tuple(x[4 * j + v] * inverse for v in range(4)))
                for j in range(VEC_BF16 // 4)
            ]
            _store8(mx_codes + element, words[0], words[1])
            if tidx % _MX_THREADS == 0:
                block = tidx // _MX_THREADS
                index = Int64(token) * (hidden // 32) + block
                if cutlass.const_expr(self.mx_swizzled):
                    index = Int64(
                        block // 4 * 512 + token % 32 * 16 + token // 32 * 4 + block % 4
                    )
                _store_u8(mx_scales + index, Uint32(mx_scale))
        if cutlass.const_expr(self.quant):
            # DeepGEMM's activation quantization of the BF16 row: per 128
            # values (16 threads) a UE8M0 scale from the group's amax.
            amax = local_amax
            for shift in cutlass.range_constexpr(4):
                amax = cute.arch.fmax(
                    amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift)
                )
            group_scale, inverse = _ue8m0_scale(amax)
            words = [
                pack_fp8(tuple(x[4 * j + v] * inverse for v in range(4)))
                for j in range(VEC_BF16 // 4)
            ]
            _store8(codes + element, words[0], words[1])
            if tidx % _GROUP_THREADS == 0:
                group = tidx // _GROUP_THREADS
                exponent = Uint32(float_bits(group_scale)) >> Uint32(23)
                word = Int64(token) + Int64(group // 4) * Int64(mn)
                _store_u8(scales + word * 4 + group % 4, exponent)


class _ClusterNormDeviceKernel:
    """`_NormDeviceKernel` over a cluster of `cluster` CTAs per token: CTA
    `c` of a token's cluster takes the row's fragments `[c * threads, (c + 1)
    * threads)`, one a thread, so the row's polling loads, sentinel resets
    and output stores spread over `cluster` SMs instead of one.

    Every thread computes its fragment exactly as `_NormDeviceKernel`'s
    thread of the same fragment does; the row's warp sums (of squares, and
    of the gate's products) are exchanged through distributed shared memory
    and every CTA adds all of them in warp order from zero, as the one-CTA
    kernel adds its warps' sums, so the outputs are bit-identical to it. A
    warp sum is exchanged before the thread's global stores are issued, so
    the cluster barrier's release does not wait for them.

    `trigger_at_start` lets the dependents launch at entry instead of after
    the poll (they read nothing of this kernel's outputs before their own
    PDL wait), so the next kernel's launch, prologue and weight loads overlap
    the poll's wait.
    """

    def __init__(
        self,
        *,
        hidden: int,
        tp: int,
        capacity_m: int,
        eps: float,
        quant: bool,
        mx: bool,
        commit: bool = False,
        gate: bool = False,
        mx_swizzled: bool = False,
        cluster: int = 8,
        trigger_at_start: bool = False,
        nvfp4: bool = False,
    ):
        # `nvfp4`: as `_NormDeviceKernel`'s.
        assert not (nvfp4 and (quant or mx))
        self.nvfp4 = nvfp4
        self.mx_swizzled = mx_swizzled
        self.hidden = hidden
        self.tp = tp
        self.capacity_m = capacity_m
        self.eps = eps
        self.quant = quant
        self.mx = mx
        self.commit = commit
        self.gate = gate
        self.cluster = cluster
        self.trigger_at_start = trigger_at_start
        fragments = hidden // VEC_BF16
        if hidden % GROUP or fragments % (cluster * WARP_SIZE) or cluster > 8:
            raise ValueError("unsupported hidden size or cluster")
        self.threads = fragments // cluster
        self.warps = self.threads // WARP_SIZE
        # The row's warps, in `_NormDeviceKernel`'s order.
        self.row_warps = fragments // WARP_SIZE

    @cute.jit
    def __call__(
        self,
        mailbox: cute.Tensor,
        residual: cute.Tensor,
        gamma: cute.Tensor,
        residual_output: cute.Tensor,
        norm_output: cute.Tensor,
        stage_state: cute.Tensor,
        codes: Int64,
        scales: Int64,
        mn: Int32,
        mx_codes: Int64,
        mx_scales: Int64,
        cycle_input: cute.Tensor,
        cycle_output: cute.Tensor,
        gate_weight: cute.Tensor,
        gate_bias: Int64,
        region: Int64,
        m: Int32,
        stream,
    ) -> None:
        self.kernel(
            mailbox, residual, gamma, residual_output, norm_output, stage_state,
            codes, scales, mn, mx_codes, mx_scales,
            cycle_input, cycle_output, gate_weight, gate_bias, region,
        ).launch(
            grid=(m * self.cluster, 1, 1),
            block=(self.threads, 1, 1),
            cluster=(self.cluster, 1, 1),
            smem=self.row_warps * 8 + 16,
            stream=stream,
            use_pdl=True,
        )  # fmt: skip

    @cute.jit
    def _send(self, sums, slot, value, lane):
        """Lane 0 stores `value` to `sums[slot]` of every CTA of the cluster,
        then the thread arrives on the cluster barrier (release)."""
        if lane == 0:
            for peer in cutlass.range_constexpr(self.cluster):
                store_shared_cluster_f32(
                    map_shared_to_peer(sums + slot, Int32(peer)), value
                )
        cute.arch.cluster_arrive()

    @cute.kernel
    def kernel(
        self,
        mailbox: cute.Tensor,
        residual: cute.Tensor,
        gamma: cute.Tensor,
        residual_output: cute.Tensor,
        norm_output: cute.Tensor,
        stage_state: cute.Tensor,
        codes: Int64,
        scales: Int64,
        mn: Int32,
        mx_codes: Int64,
        mx_scales: Int64,
        cycle_input: cute.Tensor,
        cycle_output: cute.Tensor,
        gate_weight: cute.Tensor,
        gate_bias: Int64,
        region: Int64,
    ) -> None:
        hidden = self.hidden
        tidx, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        token = block // self.cluster
        crank = block % self.cluster
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        # `_NormDeviceKernel`'s thread and warp of this fragment.
        fragment = crank * self.threads + tidx
        row_warp = crank * self.warps + warp
        column = Int64(fragment) * VEC_BF16
        element = Int64(token) * hidden + column
        smem = cutlass.utils.SmemAllocator()
        warp_sums = smem.allocate_array(Float32, self.row_warps * 2)

        if cutlass.const_expr(self.trigger_at_start):
            cute.arch.griddepcontrol_launch_dependents()
        # The residual was written before the publish kernel's producer started.
        residual_values = packed_u32x4_to_bf16x8(
            load_global_u32x4(_gmem_ptr(residual, element, 16))
        ).to(Float32)
        gamma_values = packed_u32x4_to_bf16x8(
            load_global_u32x4(_gmem_ptr(gamma, column, 16))
        ).to(Float32)
        # Opens the barrier phase that orders every CTA's start before the
        # first distributed shared-memory store.
        cute.arch.cluster_arrive_relaxed()

        cute.arch.griddepcontrol_wait()

        active_stage = load_volatile_u32(stage_state.iterator + ACTIVE_STAGE)
        packed = [
            cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            for _ in range(self.tp)
        ]
        pending = Uint32((1 << self.tp) - 1)
        while pending != Uint32(0):
            for source in cutlass.range_constexpr(self.tp):
                if (pending >> Uint32(source)) & Uint32(1):
                    slot = (
                        (Int64(active_stage) * self.tp + source) * self.capacity_m
                        + Int64(token)
                    ) * hidden + column
                    packed[source].store(
                        load_global_u32x4(_gmem_ptr(mailbox, slot, 16), volatile=True)
                    )
            pending = Uint32(0)
            for source in cutlass.range_constexpr(self.tp):
                if fragment_has_negative_zero(packed[source].load()):
                    pending = pending | Uint32(1 << source)
        reduced = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
        reduced.fill(0.0)
        for source in cutlass.range_constexpr(self.tp):
            reduced.store(
                reduced.load()
                + packed_u32x4_to_bf16x8(packed[source].load()).to(Float32)
            )

        # The all-reduced sublayer output is BF16, as the collective returns it.
        summed = (reduced.load().to(BFloat16).to(Float32) + residual_values).to(
            BFloat16
        )
        if cutlass.const_expr(self.commit):
            # `cycle_input + beta * (summed - cycle_input)`, each op in BF16.
            start = packed_u32x4_to_bf16x8(
                load_global_u32x4(_gmem_ptr(cycle_input, element, 16))
            ).to(Float32)
            beta = load_global_bf16_as_f32(region + Int64(token) * 2)
            delta = (summed.to(Float32) - start).to(BFloat16).to(Float32)
            summed = (start + (delta * beta).to(BFloat16).to(Float32)).to(BFloat16)
        values = summed.to(Float32)
        square = (values * values).reduce(
            cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0
        )
        for offset in cutlass.range_constexpr(5):
            square = square + cute.arch.shuffle_sync_bfly(
                square, offset=1 << offset, mask=-1, mask_and_clamp=31
            )
        # Every CTA of the cluster has started (the phase opened at entry).
        cute.arch.cluster_wait()
        self._send(warp_sums, row_warp, square, lane)

        # The global stores, while the warp sums cross the cluster.
        if block == 0 and tidx == 0:
            store_global_u32(
                stage_state.iterator + NEXT_STAGE,
                (active_stage + Uint32(1)) % Uint32(LAMPORT_GENERATIONS),
            )
        if cutlass.const_expr(not self.trigger_at_start):
            cute.arch.griddepcontrol_launch_dependents()
        for source in cutlass.range_constexpr(self.tp):
            slot = (
                (Int64(active_stage) * self.tp + source) * self.capacity_m
                + Int64(token)
            ) * hidden + column
            store_lamport_sentinel_u32x4(Int64((mailbox.iterator + slot).toint()))
        store_global_u32x4(
            Int64((residual_output.iterator + element).toint()),
            bf16x8_to_packed_u32x4(summed),
        )
        if cutlass.const_expr(self.gate):
            store_global_u32x4(
                Int64((cycle_output.iterator + element).toint()),
                bf16x8_to_packed_u32x4(summed),
            )

        cute.arch.cluster_wait()
        total = Float32(0.0)
        for w in cutlass.range_constexpr(self.row_warps):
            total = total + cute.arch.load((warp_sums + w).llvm_ptr, Float32)
        inv_rms = cute.math.rsqrt(total / Float32(hidden) + Float32(self.eps))
        if cutlass.const_expr(self.gate):
            # The next cycle's `beta = sigmoid(gate(rms_norm(x)))` as the
            # stock ops round it: a parameter-free RMSNorm (`F.rms_norm` with no
            # eps, which on BF16 input adds FP32's eps, not BF16's), the BF16
            # linear with its bias, then the sigmoid.
            gate_rms = cute.math.rsqrt(total / Float32(hidden) + Float32(GATE_EPS))
            weights = packed_u32x4_to_bf16x8(
                load_global_u32x4(_gmem_ptr(gate_weight, column, 16))
            ).to(Float32)
            gate_in = (values * gate_rms).to(BFloat16).to(Float32)
            dot = (gate_in * weights).reduce(
                cute.ReductionOp.ADD, init_val=Float32(0.0), reduction_profile=0
            )
            for offset in cutlass.range_constexpr(5):
                dot = dot + cute.arch.shuffle_sync_bfly(
                    dot, offset=1 << offset, mask=-1, mask_and_clamp=31
                )
            self._send(warp_sums, self.row_warps + row_warp, dot, lane)
            cute.arch.cluster_wait()
            if crank == 0 and tidx == 0:
                logit = load_global_bf16_as_f32(gate_bias)
                for w in cutlass.range_constexpr(self.row_warps):
                    logit = logit + cute.arch.load(
                        (warp_sums + self.row_warps + w).llvm_ptr, Float32
                    )
                logit = _round_bf16(logit)
                gated = Float32(1.0) / (Float32(1.0) + cute.math.exp(-logit))
                _store_bf16_if(
                    region + Int64(self.capacity_m + token) * 2, gated, Uint32(1)
                )
        normed = (values * inv_rms * gamma_values).to(BFloat16)
        store_global_u32x4(
            Int64((norm_output.iterator + element).toint()),
            bf16x8_to_packed_u32x4(normed),
        )
        xs = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
        xs.store(normed.to(Float32))
        local_amax = Float32(0.0)
        for i in cutlass.range_constexpr(VEC_BF16):
            local_amax = cute.arch.fmax(local_amax, cute.arch.fmax(xs[i], -xs[i]))
        if cutlass.const_expr(self.nvfp4):
            _nvfp4_epilogue(
                xs, local_amax, codes, scales, mx_codes, token, fragment, hidden
            )
        if cutlass.const_expr(self.mx):
            # MXFP8 of the BF16 row as `mxfp8_e4m3_quantize`: per 32 values
            # (4 threads) a UE8M0 scale, non-swizzled [M, hidden / 32], or
            # (`mx_swizzled`) F8_128x4 for M <= 128.
            amax = local_amax
            for shift in cutlass.range_constexpr(2):
                amax = cute.arch.fmax(
                    amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift)
                )
            mx_scale = mx_exponent(amax)
            inverse = mx_rescale(mx_scale)
            words = [
                pack_fp8(tuple(xs[4 * j + v] * inverse for v in range(4)))
                for j in range(VEC_BF16 // 4)
            ]
            _store8(mx_codes + element, words[0], words[1])
            if fragment % _MX_THREADS == 0:
                mx_block = fragment // _MX_THREADS
                index = Int64(token) * (hidden // 32) + mx_block
                if cutlass.const_expr(self.mx_swizzled):
                    index = Int64(
                        mx_block // 4 * 512
                        + token % 32 * 16
                        + token // 32 * 4
                        + mx_block % 4
                    )
                _store_u8(mx_scales + index, Uint32(mx_scale))
        if cutlass.const_expr(self.quant):
            # DeepGEMM's activation quantization of the BF16 row: per 128
            # values (16 threads) a UE8M0 scale from the group's amax.
            amax = local_amax
            for shift in cutlass.range_constexpr(4):
                amax = cute.arch.fmax(
                    amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift)
                )
            group_scale, inverse = _ue8m0_scale(amax)
            words = [
                pack_fp8(tuple(xs[4 * j + v] * inverse for v in range(4)))
                for j in range(VEC_BF16 // 4)
            ]
            _store8(codes + element, words[0], words[1])
            if fragment % _GROUP_THREADS == 0:
                group = fragment // _GROUP_THREADS
                exponent = Uint32(float_bits(group_scale)) >> Uint32(23)
                word = Int64(token) + Int64(group // 4) * Int64(mn)
                _store_u8(scales + word * 4 + group % 4, exponent)


# `F.rms_norm(x, shape)` with no eps (the loop damping gate's norm) adds
# `torch.finfo(torch.float32).eps` for BF16 `x`: it normalizes in FP32.
GATE_EPS = 2.0**-23


@dataclass
class Region:
    """A loop-region entry applied to the boundary's sum `x` (the
    residual stream). With `commit` (a cycle input), `x` becomes
    `cycle_input + beta * (x - cycle_input)`, each op rounded to BF16, with
    `beta = betas[:M]`. With `gate`, `x` is also written to `cycle_output`
    and the next cycle's `beta = sigmoid(gate(rms_norm(x)))` (a
    parameter-free RMSNorm at FP32's eps) to `betas[capacity:capacity + M]`.
    `betas` is BF16 and 16-byte aligned."""

    betas: torch.Tensor
    cycle_input: torch.Tensor | None = None
    gate_weight: torch.Tensor | None = None
    gate_bias: torch.Tensor | None = None
    cycle_output: torch.Tensor | None = None


@dataclass
class ColumnPartial:
    """This rank's `[M, hidden / tp]` column slice of a row block whose other
    columns other ranks hold: published as an all-gather, so the boundary's
    sum is the gathered rows, exactly."""

    columns: torch.Tensor


@dataclass
class MoEPartials:
    """The small-M MoE engine's output with its finalize not run
    (`sm103/moe/finalize.py`): every top-k slot's FP32 quarter partials
    `[4, M, top_k, hidden]`, the shared expert's `[4, M, hidden]`, and the
    slots' expert ids (int32, < 0: none), FP32 routing weights and FC2 output
    scales `[M, top_k]`, all contiguous. Published with the finalize's
    arithmetic: the boundary's sum is that of the finalized rows, exactly."""

    partials: torch.Tensor
    shared_partials: torch.Tensor
    ids: torch.Tensor
    weights: torch.Tensor
    scales: torch.Tensor


class AllReduceNorm:
    """`tensor_model_parallel_all_reduce` + `RMSNorm(x, residual)` for up to
    `max_num_tokens` tokens: a publish kernel and a norm kernel (one-shot),
    or from `two_shot_rows` rows on a publish + owner reduce and a norm kernel
    (two-shot).

    Construction is collective over the TP group; one instance serves every
    boundary of its model, which run one after another.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        max_num_tokens: int,
        top_k: int,
        eps: float,
        device: torch.device,
        partials: bool = False,
        mx_trigger_at_entry: bool = False,
        cluster: int = 8,
        nvfp4: bool = False,
        two_shot_rows: int | None = None,
    ) -> None:
        """`partials`: also take `MoEPartials` (the small-M MoE engine).
        `nvfp4`: also the norm writing the MoE's NVFP4 input quantization
        (`__call__`'s `nvfp4`; the low-latency NVFP4 MoE).
        `two_shot_rows`: from this many rows on, a plain partial or a MoE
        output is reduced with the two-shot protocol (`two_shot`); None: the
        one-shot protocol at every row count.
        `mx_trigger_at_entry`: with `cluster` 1 only, the attention inputs'
        norm kernels (the low-latency GEMM's operand) let their dependents
        launch at entry. `cluster`: CTAs per token of the norm kernel
        (`_ClusterNormDeviceKernel`, whose every variant lets its dependents
        launch at entry, so `mx_trigger_at_entry` changes nothing; 1:
        `_NormDeviceKernel`). The boundaries build the default `cluster`, so
        the one-CTA kernel and `mx_trigger_at_entry` are not reached there."""
        group = get_tp_group().device_group
        self.top_k = top_k
        self.hidden_size = hidden = hidden_size
        self.capacity = capacity = max_num_tokens
        self.eps = eps
        tp = dist.get_world_size(group)
        rank = dist.get_rank(group)
        device = torch.device(device)

        def dynamic(dtype, alignment, divisibility):
            return make_fake_dynamic_compact_tensor(
                dtype, alignment=alignment, divisibility=divisibility
            )

        state = make_fake_compact_tensor(Int32, (2,), assumed_align=4)
        with torch.accelerator.device_index(device.index):
            self._publish = cute.compile(
                _PublishDeviceKernel(
                    hidden=hidden, tp=tp, rank=rank, capacity_m=capacity
                ),
                dynamic(BFloat16, 16, hidden),
                state,
                Int64(0),
                Int32(capacity),
                current_cu_stream(),
            )
            self._publish_columns = cute.compile(
                _PublishColumnsDeviceKernel(
                    hidden=hidden, tp=tp, rank=rank, capacity_m=capacity
                ),
                dynamic(BFloat16, 16, hidden // tp),
                state,
                Int64(0),
                Int32(capacity),
                current_cu_stream(),
            )
            self._finalize_publish = {
                (dtype, identity): cute.compile(
                    _QuadFinalizePublishDeviceKernel(
                        hidden=hidden,
                        top_k=top_k,
                        tp=tp,
                        rank=rank,
                        capacity_m=capacity,
                        threads=128,
                        routed_scaling_factor=1.0,
                        include_shared_expert=True,
                        load_shared_expert_before_pdl=False,
                        enable_pdl=True,
                        prefetch_group=top_k,
                        fp32_weights=dtype == torch.float32,
                        identity_rows=identity,
                    ),
                    dynamic(BFloat16, 16, hidden),
                    dynamic(
                        Float32 if dtype == torch.float32 else BFloat16,
                        4 if dtype == torch.float32 else 2,
                        top_k,
                    ),
                    dynamic(Int32, 4, top_k),
                    dynamic(BFloat16, 16, hidden),
                    state,
                    Int64(0),
                    Int32(capacity),
                    current_cu_stream(),
                )
                for dtype in (torch.float32, torch.bfloat16)
                for identity in (False, True)
            }
            self._partials_publish = (
                cute.compile(
                    _PartialsPublishDeviceKernel(
                        hidden=hidden,
                        top_k=top_k,
                        tp=tp,
                        rank=rank,
                        capacity_m=capacity,
                    ),
                    Int64(0),
                    Int64(0),
                    Int64(0),
                    Int64(0),
                    Int64(0),
                    state,
                    Int64(0),
                    Int32(capacity),
                    current_cu_stream(),
                )
                if partials
                else None
            )

            def compile_norm(
                quant, mx, swizzled, commit, gate, nvfp4=False, sources=tp
            ):
                return cute.compile(
                    _ClusterNormDeviceKernel(
                        hidden=hidden,
                        tp=sources,
                        capacity_m=capacity,
                        eps=eps,
                        quant=quant,
                        mx=mx,
                        commit=commit,
                        gate=gate,
                        mx_swizzled=swizzled,
                        cluster=cluster,
                        trigger_at_start=True,
                        nvfp4=nvfp4,
                    )
                    if cluster > 1
                    else _NormDeviceKernel(
                        hidden=hidden,
                        tp=sources,
                        capacity_m=capacity,
                        eps=eps,
                        quant=quant,
                        mx=mx,
                        commit=commit,
                        gate=gate,
                        mx_swizzled=swizzled,
                        trigger_at_entry=swizzled and mx_trigger_at_entry,
                        nvfp4=nvfp4,
                    ),
                    make_fake_compact_tensor(
                        BFloat16,
                        (LAMPORT_GENERATIONS * sources * capacity * hidden,),
                        assumed_align=16,
                    ),
                    dynamic(BFloat16, 16, hidden),
                    make_fake_compact_tensor(BFloat16, (hidden,), assumed_align=16),
                    dynamic(BFloat16, 16, hidden),
                    dynamic(BFloat16, 16, hidden),
                    state,
                    Int64(0),
                    Int64(0),
                    Int32(4),
                    Int64(0),
                    Int64(0),
                    dynamic(BFloat16, 16, hidden),
                    dynamic(BFloat16, 16, hidden),
                    make_fake_compact_tensor(BFloat16, (hidden,), assumed_align=16),
                    Int64(0),
                    Int64(0),
                    Int32(capacity),
                    current_cu_stream(),
                )

            variants = [
                *(
                    (q, x, False, False, False)
                    for q in (False, True)
                    for x in (False, True)
                ),
                # Loop-region entries into an attention: the first cycle,
                # a later one, the coda.
                (True, False, False, False, True),
                (True, False, False, True, True),
                (True, False, False, True, False),
                # Attention inputs as the low-latency GEMM's operand.
                *(
                    (False, True, True, commit, gate)
                    for commit in (False, True)
                    for gate in (False, True)
                    if ll_mxfp8.MX_INPUTS[0]
                ),
            ]

            def compile_norms(sources: int):
                """The norm kernels for `sources` sources, and the NVFP4 one."""
                return {key: compile_norm(*key, sources=sources) for key in variants}, (
                    # Attention outputs into the low-latency NVFP4 MoE.
                    compile_norm(
                        False, False, False, False, False, nvfp4=True, sources=sources
                    )
                    if nvfp4
                    else None
                )

            self._norm, self._norm_nvfp4 = compile_norms(tp)
            self._mailbox = symm_mem.empty(
                (LAMPORT_GENERATIONS, tp, capacity, hidden),
                dtype=torch.bfloat16,
                device=device,
            )
            handle = symm_mem.rendezvous(self._mailbox, group)
            multicast = int(handle.multicast_ptr or 0)
            if not multicast or multicast % 16:
                raise RuntimeError("NVLink multicast mapping is unavailable")
            self._handle = handle
            self._multicast = multicast
            # Every slot starts as the Lamport sentinel, BF16 negative zero.
            self._mailbox.view(torch.int16).fill_(-32768)
            self._stage_state = torch.zeros(2, dtype=torch.int32, device=device)
            self._tp = tp
            self._rank = rank
            self._published: torch.Tensor | None = None
            self.two_shot_rows = None
            if two_shot_rows is not None:
                # Every rank takes the two-shot protocol or none does.
                try:
                    self._build_two_shot(group, top_k, compile_norms, dynamic, state)
                    ok = 1
                except Exception as e:  # noqa: BLE001 - one-shot only
                    logger.warning_once("GLM Loop two-shot boundary unavailable: %s", e)
                    ok = 0
                flag = torch.tensor([ok], dtype=torch.int32, device=device)
                dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
                if flag.item() == 1:
                    self.two_shot_rows = two_shot_rows
            torch.accelerator.synchronize()
        dist.barrier(group=group)

    def _build_two_shot(self, group, top_k, compile_norms, dynamic, state) -> None:
        """The two-shot protocol (FlashInfer's BT, as DeepSeek-V4.1's
        `all_reduce_mhc` runs it): each publish stores a token's row only into
        its owner's contribution mailbox `[stage][source][t // tp]` (owner `t
        % tp`, through a table of the owners' addresses), the owner reduce
        sums its tokens in rank order and multicasts the BF16 sums into every
        rank's reduced mailbox `[stage][token]`, and the norm kernels read that
        one source. Every rank receives about two rows per row instead of `tp`.
        Collective over `group`."""
        hidden, capacity, tp, rank = (
            self.hidden_size,
            self.capacity,
            self._tp,
            self._rank,
        )
        device = self._mailbox.device
        owner_capacity = (capacity + tp - 1) // tp
        contributions = make_fake_compact_tensor(
            BFloat16,
            (LAMPORT_GENERATIONS * tp * owner_capacity * hidden,),
            assumed_align=16,
        )
        reducer = _OwnerReduceDeviceKernel(
            hidden=hidden,
            tp=tp,
            rank=rank,
            capacity_m=capacity,
            owner_capacity=owner_capacity,
        )
        # The finalize publish with the owner reduce in the same kernel.
        self._two_finalize_publish = {
            (dtype, identity): cute.compile(
                _FinalizePublishReduceDeviceKernel(
                    reducer=reducer,
                    hidden=hidden,
                    top_k=top_k,
                    tp=tp,
                    rank=rank,
                    capacity_m=capacity,
                    threads=128,
                    routed_scaling_factor=1.0,
                    include_shared_expert=True,
                    load_shared_expert_before_pdl=False,
                    enable_pdl=True,
                    prefetch_group=top_k,
                    fp32_weights=dtype == torch.float32,
                    identity_rows=identity,
                    owner_capacity=owner_capacity,
                ),
                dynamic(BFloat16, 16, hidden),
                dynamic(
                    Float32 if dtype == torch.float32 else BFloat16,
                    4 if dtype == torch.float32 else 2,
                    top_k,
                ),
                dynamic(Int32, 4, top_k),
                dynamic(BFloat16, 16, hidden),
                state,
                Int64(0),
                contributions,
                Int64(0),
                Int32(capacity),
                current_cu_stream(),
            )
            for dtype in (torch.float32, torch.bfloat16)
            for identity in (False, True)
        }
        self._publish_reduce = cute.compile(
            _PublishReduceDeviceKernel(
                hidden=hidden,
                tp=tp,
                rank=rank,
                capacity_m=capacity,
                owner_capacity=owner_capacity,
            ),
            dynamic(BFloat16, 16, hidden),
            state,
            Int64(0),
            make_fake_compact_tensor(
                BFloat16,
                (LAMPORT_GENERATIONS * tp * owner_capacity * hidden,),
                assumed_align=16,
            ),
            Int64(0),
            Int32(capacity),
            current_cu_stream(),
        )
        self._two_norm, self._two_norm_nvfp4 = compile_norms(1)
        self._contributions = symm_mem.empty(
            (LAMPORT_GENERATIONS, tp, owner_capacity, hidden),
            dtype=torch.bfloat16,
            device=device,
        )
        handle = symm_mem.rendezvous(self._contributions, group)
        owners = [
            handle.get_remote_tensor(
                peer, self._contributions.shape, self._contributions.dtype
            ).data_ptr()
            for peer in range(tp)
        ]
        if not all(owners):
            raise RuntimeError("NVLink peer mapping is unavailable")
        self._owners = torch.tensor(owners, dtype=torch.int64, device=device)
        self._contributions_handle = handle
        self._reduced = symm_mem.empty(
            (LAMPORT_GENERATIONS, 1, capacity, hidden),
            dtype=torch.bfloat16,
            device=device,
        )
        handle = symm_mem.rendezvous(self._reduced, group)
        multicast = int(handle.multicast_ptr or 0)
        if not multicast or multicast % 16:
            raise RuntimeError("NVLink multicast mapping is unavailable")
        self._reduced_handle = handle
        self._reduced_multicast = multicast
        self._contributions.view(torch.int16).fill_(-32768)
        self._reduced.view(torch.int16).fill_(-32768)

    def two_shot(self, tokens: int) -> bool:
        """Whether a `tokens`-row plain partial or MoE output takes the
        two-shot protocol (a producer then should not publish it itself)."""
        return self.two_shot_rows is not None and tokens >= self.two_shot_rows

    def supports(self, tokens: int) -> bool:
        return 1 <= tokens <= self.capacity

    def takes_partials(self, tokens: int) -> bool:
        """Whether a `tokens`-row `MoEPartials` can be published."""
        return self._partials_publish is not None and self.supports(tokens)

    def mailbox(self) -> Publish:
        """The mailbox for a producer kernel to publish into itself; it then
        hands its output to `published` and passes it to the boundary."""
        return Publish(
            self._stage_state, self._multicast, (self._tp, self._rank, self.capacity)
        )

    def published(self, x: torch.Tensor) -> None:
        self._published = x

    def __call__(
        self,
        x: torch.Tensor | MoEOutput | MoEPartials | ColumnPartial,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        quant: bool = False,
        mx: bool = False,
        region: Region | None = None,
        mx_swizzled: bool = False,
        nvfp4: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """`(RMSNorm(sum + residual), sum + residual)` of the TP sum of `x`,
        plus, with `quant`, the normalized rows' FP8 codes and packed UE8M0
        scales (`[M, hidden / 512]` int32 at strides `(1, mn)`, `mn` = M
        rounded up to 4), as `per_token_group_quant_fp8_packed_for_deepgemm`,
        and with `mx`, their MXFP8 codes and UE8M0 scales (`[M, hidden / 32]`
        uint8), as `mxfp8_e4m3_quantize`.

        Args:
            x: [M, hidden] BF16 TP-partial sublayer output, or a MoE output
                whose routed top-k reduction (or the small-M engine's
                finalize) is still open.
            residual: [M, hidden] BF16 residual.
            norm_weight: [hidden] BF16 RMSNorm weight.
            quant: whether to also quantize the normalized rows for DeepGEMM.
            mx: whether to also quantize the normalized rows to MXFP8.
            mx_swizzled: with `mx` (and M <= 128), lay the MXFP8 scales out
                F8_128x4 (`[128 * hidden / 32]` uint8, padding rows
                unwritten): the low-latency GEMM's operand (`ll_mxfp8`).
            region: a loop-region entry applied to the sum before the norm;
                the returned residual is the transformed stream.
            nvfp4: the MoE's static input global scale (FP32 [1]): also
                return the normalized rows' NVFP4 codes [M, hidden / 2] and
                E4M3 block scales [M, hidden / 16] (uint8, row-major), bitwise
                vLLM's `scaled_fp4_quant` of them (the experts' input
                quantization). Not with `quant`, `mx` or `region`.

        """
        hidden = self.hidden_size
        state = to_cute(self._stage_state, 4)
        two_shot = False
        if isinstance(x, MoEOutput):
            routed, shared = x.routed, x.shared_output
            assert shared is not None and not isinstance(routed, torch.Tensor)
            m = shared.shape[0]
            weights = routed.expert_weights
            # Route-major rows (`MegaMx`; no expert parallelism here, so no
            # absent routes): route k of token t is row `top_k * t + k`.
            identity = routed.route_major
            two_shot = self.two_shot(m)
            # Two-shot: the finalize publish also runs the owner reduce.
            (self._two_finalize_publish if two_shot else self._finalize_publish)[
                weights.dtype, identity
            ](
                to_cute_dynamic(
                    routed.gemm2_permuted.flatten(), 16, divisibility=hidden
                ),
                to_cute_dynamic(
                    weights.flatten(), weights.element_size(), divisibility=self.top_k
                ),
                to_cute_dynamic(
                    routed.expanded_idx_to_permuted_idx.flatten(),
                    4,
                    divisibility=self.top_k,
                ),
                to_cute_dynamic(shared.flatten(), 16, divisibility=hidden),
                state,
                *(
                    (
                        Int64(self._owners.data_ptr()),
                        to_cute(self._contributions.flatten(), 16),
                        Int64(self._reduced_multicast),
                    )
                    if two_shot
                    else (Int64(self._multicast),)
                ),
                Int32(m),
                current_cu_stream(),
            )
        elif isinstance(x, MoEPartials):
            m = x.ids.shape[0]
            assert self._partials_publish is not None
            self._partials_publish(
                Int64(x.partials.data_ptr()),
                Int64(x.shared_partials.data_ptr()),
                Int64(x.ids.data_ptr()),
                Int64(x.weights.data_ptr()),
                Int64(x.scales.data_ptr()),
                state,
                Int64(self._multicast),
                Int32(m),
                current_cu_stream(),
            )
        elif isinstance(x, ColumnPartial):
            m = x.columns.shape[0]
            self._publish_columns(
                to_cute_dynamic(
                    x.columns.contiguous().flatten(),
                    16,
                    divisibility=self.hidden_size // self._tp,
                ),
                state,
                Int64(self._multicast),
                Int32(m),
                current_cu_stream(),
            )
        elif self._published is not None:
            # A producer multicast these rows itself (`mailbox`).
            assert x.data_ptr() == self._published.data_ptr()
            m = x.shape[0]
            self._published = None
        else:
            m = x.shape[0]
            two_shot = self.two_shot(m)
            partial = to_cute_dynamic(x.contiguous().flatten(), 16, divisibility=hidden)
            if two_shot:
                # Publish and owner reduce in one kernel.
                self._publish_reduce(
                    partial,
                    state,
                    Int64(self._owners.data_ptr()),
                    to_cute(self._contributions.flatten(), 16),
                    Int64(self._reduced_multicast),
                    Int32(m),
                    current_cu_stream(),
                )
            else:
                self._publish(
                    partial,
                    state,
                    Int64(self._multicast),
                    Int32(m),
                    current_cu_stream(),
                )
        residual = residual.contiguous()
        residual_output = torch.empty_like(residual)
        norm_output = torch.empty_like(residual)
        mn = (m + 3) // 4 * 4
        device = residual.device
        extra: tuple[torch.Tensor, ...] = ()
        if quant:
            codes = torch.empty(m, hidden, dtype=torch.float8_e4m3fn, device=device)
            scales = torch.empty(
                hidden // 512 * mn, dtype=torch.int32, device=device
            ).as_strided((m, hidden // 512), (1, mn))
            extra += (codes, scales)
        if mx:
            mx_codes = torch.empty(m, hidden, dtype=torch.float8_e4m3fn, device=device)
            mx_scales = (
                torch.empty(128 * hidden // 32, dtype=torch.uint8, device=device)
                if mx_swizzled
                else torch.empty(m, hidden // 32, dtype=torch.uint8, device=device)
            )
            extra += (mx_codes, mx_scales)
        rows = to_cute_dynamic(residual.flatten(), 16, divisibility=hidden)
        cycle_input, cycle_output, gate_weight, gate_bias = rows, rows, None, 0
        betas = commit = gate = 0
        if region is not None:
            assert region.betas.dtype == torch.bfloat16
            assert region.betas.data_ptr() % 16 == 0
            betas = region.betas.data_ptr()
            if region.cycle_input is not None:
                commit = 1
                cycle_input = to_cute_dynamic(
                    region.cycle_input.contiguous().flatten(), 16, divisibility=hidden
                )
            if region.gate_weight is not None:
                assert region.cycle_output is not None
                assert region.gate_bias is not None
                gate = 1
                cycle_output = to_cute_dynamic(
                    region.cycle_output.flatten(), 16, divisibility=hidden
                )
                gate_weight = to_cute(region.gate_weight.view(-1), 16)
                gate_bias = region.gate_bias.data_ptr()
        assert not mx_swizzled or (mx and m <= 128)
        norm = (self._two_norm if two_shot else self._norm)[
            quant, mx, mx_swizzled, bool(commit), bool(gate)
        ]
        pointers = (
            codes.data_ptr() if quant else 0,
            scales.data_ptr() if quant else 0,
            mx_codes.data_ptr() if mx else 0,
            mx_scales.data_ptr() if mx else 0,
        )
        if nvfp4 is not None:
            assert self._norm_nvfp4 is not None and region is None
            assert not (quant or mx)
            assert nvfp4.dtype == torch.float32 and nvfp4.numel() == 1
            nv_codes = torch.empty(m, hidden // 2, dtype=torch.uint8, device=device)
            nv_scales = torch.empty(m, hidden // 16, dtype=torch.uint8, device=device)
            extra += (nv_codes, nv_scales)
            norm = self._two_norm_nvfp4 if two_shot else self._norm_nvfp4
            # The variant's outputs ride in the `codes` / `scales` / `mx_codes`
            # pointer arguments (`_nvfp4_epilogue`).
            pointers = (nv_codes.data_ptr(), nv_scales.data_ptr(), nvfp4.data_ptr(), 0)
        norm(
            to_cute((self._reduced if two_shot else self._mailbox).flatten(), 16),
            rows,
            to_cute(norm_weight, 16),
            to_cute_dynamic(residual_output.flatten(), 16, divisibility=hidden),
            to_cute_dynamic(norm_output.flatten(), 16, divisibility=hidden),
            state,
            Int64(pointers[0]),
            Int64(pointers[1]),
            Int32(mn),
            Int64(pointers[2]),
            Int64(pointers[3]),
            cycle_input,
            cycle_output,
            gate_weight if gate_weight is not None else to_cute(norm_weight, 16),
            Int64(gate_bias),
            Int64(betas),
            Int32(m),
            current_cu_stream(),
        )
        return (norm_output, residual_output, *extra)


def create_all_reduce_norm(**kwargs) -> AllReduceNorm | None:
    """An `AllReduceNorm` on every TP rank, or None on every rank when any rank
    cannot build one (each rank must take the same boundary path)."""
    group = get_tp_group()
    instance: AllReduceNorm | None = None
    try:
        instance = AllReduceNorm(**kwargs)
        ok = 1
    except Exception as e:  # noqa: BLE001 - any failure falls back to stock
        logger.warning_once("GLM Loop all-reduce + norm unavailable: %s", e)
        ok = 0
    flag = torch.tensor([ok], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group.cpu_group)
    return instance if flag.item() == 1 else None
