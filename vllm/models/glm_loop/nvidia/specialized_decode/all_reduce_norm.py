# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lamport TP all-reduce fused with the residual add, RMSNorm and the next
GEMM's activation quantization, for few-token decode boundaries.

Copied from GLM-5.3's specialized decode
(`vllm/models/glm5next/nvidia/specialized_decode/all_reduce_norm.py` and the
publish kernel of its `all_reduce_mhc.py`). A publish kernel multicasts this
rank's partial sublayer output into an NVLink multicast mailbox, or, for the
MoE, sums its routes and shared output straight into it
(`cutedsl/finalize_publish.py`); then one CTA per token polls every rank's
contribution, sums it in FP32, rounds it to BF16 as the collective returns it,
adds the residual and RMS-normalizes the sum. With `quant`, the norm kernel also
writes the normalized row's FP8 codes and packed UE8M0 per-128 scales, the
stock DeepGEMM activation quantization of that row, for the next linear.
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
    load_volatile_u32,
    make_fake_dynamic_compact_tensor,
    packed_u32x4_to_bf16x8,
    sanitize_negative_zero_u32x4,
    stmc_bf16x8,
    store_global_u32,
    store_global_u32x4,
    store_lamport_sentinel_u32x4,
    to_cute,
    to_cute_dynamic,
)

from ..ops.cutedsl.primitives import (
    float_bits,
    mx_exponent,
    mx_rescale,
    pack_fp8,
)
from ..ops.gemv import GROUP, Publish, _round_bf16, _store_bf16_if, _ue8m0_scale
from ..ops.oneshot import _store8, _store_u8
from .cutedsl.finalize_publish import _QuadFinalizePublishDeviceKernel

logger = init_logger(__name__)

# Threads per quantization group: one 8-value fragment each.
_GROUP_THREADS = GROUP // VEC_BF16
_MX_THREADS = 32 // VEC_BF16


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
    """One CTA per token, one 8-element fragment per thread."""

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
    ):
        self.hidden = hidden
        self.tp = tp
        self.capacity_m = capacity_m
        self.eps = eps
        self.quant = quant
        self.mx = mx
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
            # stock ops round it: a parameter-free RMSNorm at BF16's eps, the
            # BF16 linear with its bias, then the sigmoid.
            gate_rms = cute.math.rsqrt(total / Float32(hidden) + Float32(2.0**-7))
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
        if cutlass.const_expr(self.mx):
            # MXFP8 of the BF16 row as `mxfp8_e4m3_quantize` (the MoE's
            # input quantization): per 32 values (4 threads) a UE8M0 scale,
            # non-swizzled [M, hidden / 32].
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
                _store_u8(
                    mx_scales + Int64(token) * (hidden // 32) + tidx // _MX_THREADS,
                    Uint32(mx_scale),
                )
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


@dataclass
class Region:
    """A loop-region entry applied to the boundary's sum `x` (the
    residual stream). With `commit` (a cycle input), `x` becomes
    `cycle_input + beta * (x - cycle_input)`, each op rounded to BF16, with
    `beta = betas[:M]`. With `gate`, `x` is also written to `cycle_output`
    and the next cycle's `beta = sigmoid(gate(rms_norm(x)))` (a
    parameter-free RMSNorm at BF16's eps) to `betas[capacity:capacity + M]`.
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


class AllReduceNorm:
    """`tensor_model_parallel_all_reduce` + `RMSNorm(x, residual)` for up to
    `max_num_tokens` tokens: a publish kernel and a norm kernel.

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
    ) -> None:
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
            self._norm = {
                (quant, mx, commit, gate): cute.compile(
                    _NormDeviceKernel(
                        hidden=hidden,
                        tp=tp,
                        capacity_m=capacity,
                        eps=eps,
                        quant=quant,
                        mx=mx,
                        commit=commit,
                        gate=gate,
                    ),
                    make_fake_compact_tensor(
                        BFloat16,
                        (LAMPORT_GENERATIONS * tp * capacity * hidden,),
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
                for quant, mx, commit, gate in [
                    *(
                        (q, x, False, False)
                        for q in (False, True)
                        for x in (False, True)
                    ),
                    # Loop-region entries into an attention: the first cycle,
                    # a later one, the coda.
                    (True, False, False, True),
                    (True, False, True, True),
                    (True, False, True, False),
                ]
            }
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
            torch.accelerator.synchronize()
        dist.barrier(group=group)

    def supports(self, tokens: int) -> bool:
        return 1 <= tokens <= self.capacity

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
        x: torch.Tensor | MoEOutput | ColumnPartial,
        residual: torch.Tensor,
        norm_weight: torch.Tensor,
        quant: bool = False,
        mx: bool = False,
        region: Region | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """`(RMSNorm(sum + residual), sum + residual)` of the TP sum of `x`,
        plus, with `quant`, the normalized rows' FP8 codes and packed UE8M0
        scales (`[M, hidden / 512]` int32 at strides `(1, mn)`, `mn` = M
        rounded up to 4), as `per_token_group_quant_fp8_packed_for_deepgemm`,
        and with `mx`, their MXFP8 codes and UE8M0 scales (`[M, hidden / 32]`
        uint8), as `mxfp8_e4m3_quantize`.

        Args:
            x: [M, hidden] BF16 TP-partial sublayer output, or a MoE output
                whose routed top-k reduction is still open.
            residual: [M, hidden] BF16 residual.
            norm_weight: [hidden] BF16 RMSNorm weight.
            quant: whether to also quantize the normalized rows for DeepGEMM.
            mx: whether to also quantize the normalized rows to MXFP8.
            region: a loop-region entry applied to the sum before the norm;
                the returned residual is the transformed stream.

        """
        hidden = self.hidden_size
        state = to_cute(self._stage_state, 4)
        if isinstance(x, MoEOutput):
            routed, shared = x.routed, x.shared_output
            assert shared is not None and not isinstance(routed, torch.Tensor)
            m = shared.shape[0]
            weights = routed.expert_weights
            # Route-major rows (`MegaMx`; no expert parallelism here, so no
            # absent routes): route k of token t is row `top_k * t + k`.
            identity = routed.route_major
            self._finalize_publish[weights.dtype, identity](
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
            self._publish(
                to_cute_dynamic(x.contiguous().flatten(), 16, divisibility=hidden),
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
            mx_scales = torch.empty(m, hidden // 32, dtype=torch.uint8, device=device)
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
        self._norm[quant, mx, bool(commit), bool(gate)](
            to_cute(self._mailbox.flatten(), 16),
            rows,
            to_cute(norm_weight, 16),
            to_cute_dynamic(residual_output.flatten(), 16, divisibility=hidden),
            to_cute_dynamic(norm_output.flatten(), 16, divisibility=hidden),
            state,
            Int64(codes.data_ptr() if quant else 0),
            Int64(scales.data_ptr() if quant else 0),
            Int32(mn),
            Int64(mx_codes.data_ptr() if mx else 0),
            Int64(mx_scales.data_ptr() if mx else 0),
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
