# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTe DSL MNNVL Lamport all-reduce + Mistral 5 wide-residual + RMSNorm (+ MXFP8).

Adapted from vLLM's `all_reduce_mhc.py` (FlashInfer LL/BT MNNVL CuTe DSL kernels)
for Mistral 5 on Blackwell and Hopper NVLink systems
(e.g. H=5632, num_residual_streams=3).

Key adaptations over `all_reduce_mhc.py`:
- FP32 or BF16 3-stream static wide-residual write/read (diagonal retention, static
  logits), with the loads and stores of `flashinfer.comm.mnnvl_cutedsl`.
- Optional `extra_update` (replicated routed-MoE output on the 36 MoE exits) summed
  in FP32 with the Lamport-reduced shared-expert update inside the consumer.
- Optional dual-read (`read2`) with independent read logits, RMSNorm weights,
  `store_normed` flags, and FlashInfer 128x4-swizzled MXFP8 quantize epilogues,
  sharing a single block/cluster reduction barrier.
- Single-trip (`trips=1`) consumer grid geometries for H=5632 (704 bf16x8 fragments):
  `(1, 704)` (no cluster sync), `(2, 352)`, `(4, 192)`, `(8, 96)`, plus
  exact-divisor BT owner-reduce thread counts (64 and 352).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass.cute.runtime import make_fake_compact_tensor
from flashinfer.comm.mnnvl_cutedsl.cute_dsl_primitives import (
    load_bf16x8_as_f32,
    load_f32x8,
    store_f32x8,
)

from vllm.models.common.ops.moe_tail_fusion.primitives import (
    ACTIVE_STAGE,
    LAMPORT_GENERATIONS,
    NEXT_STAGE,
    VEC_BF16,
    WARP_SIZE,
    bf16x8_to_packed_u32x4,
    current_cu_stream,
    fragment_has_negative_zero,
    load_global_u32x4,
    load_volatile_u32,
    make_fake_dynamic_compact_tensor,
    map_shared_to_peer,
    packed_u32x4_to_bf16x8,
    store_global_u32,
    store_global_u32x4,
    store_lamport_sentinel_u32x4,
    store_shared_cluster_f32,
    to_cute,
    to_cute_dynamic,
)
from vllm.models.deepseek_v41.nvidia.ops.cute_dsl.all_reduce_mhc import (
    FRAGMENTS_PER_MXFP8_BLOCK,
    MXFP8_BLOCK,
    SCALE_TILE_COLS,
    SCALE_TILE_ROWS,
    _OwnerReduceMulticastDeviceKernel,
    _SharedOnlyPublishDeviceKernel,
)
from vllm.models.mistral.mistral5.nvidia.all_reduce_wide_residual import (
    geometries_for_hidden,
)

_PUBLISH_THREADS = 128


class MnnvlUnavailableError(RuntimeError):
    """Raised on all ranks when NVLink multicast/peer mapping is unavailable."""


@dataclass(frozen=True, slots=True)
class WideResidualVariant:
    """Compile-time specialization key for the consumer kernel."""

    bf16_streams: bool = False
    has_extra_update: bool = False
    store_normed1: bool = True
    quantize1: bool = False
    read2: bool = False
    store_normed2: bool = False
    quantize2: bool = False
    reduced_input: bool = False  # False = LL one-shot, True = BT two-shot
    cluster_size: int = 2
    threads: int = 352

    @property
    def stream_alignment(self) -> int:
        return 16 if self.bf16_streams else 32


class _LamportWideResidualDeviceKernel:
    """Single-trip Lamport all-reduce fused with Mistral 5 Flash wide-residual."""

    def __init__(
        self,
        *,
        hidden: int,
        num_streams: int,
        tp: int,
        capacity_m: int,
        variant: WideResidualVariant,
        enable_pdl: bool = True,
    ) -> None:
        if hidden <= 0 or hidden % VEC_BF16 != 0:
            raise ValueError("hidden must be a positive multiple of 8")
        if variant.threads <= 0 or variant.threads % WARP_SIZE != 0:
            raise ValueError("threads must be a positive multiple of 32")
        fragments = hidden // VEC_BF16
        if variant.cluster_size * variant.threads < fragments:
            raise ValueError(
                f"Single-trip geometry {variant.cluster_size}x{variant.threads} "
                f"< {fragments} fragments for hidden={hidden}"
            )
        if (variant.quantize1 or variant.quantize2) and hidden % (
            MXFP8_BLOCK * SCALE_TILE_COLS
        ) != 0:
            raise ValueError("MXFP8 quantize requires hidden % 128 == 0")

        self.hidden = hidden
        self.num_streams = num_streams
        self.tp = tp
        self.capacity_m = capacity_m
        self.variant = variant
        self.cluster_size = variant.cluster_size
        self.threads = variant.threads
        self.warps = variant.threads // WARP_SIZE
        if self.warps > WARP_SIZE:
            raise ValueError(f"warps={self.warps} exceeds warp reduction width 32")
        self.enable_pdl = enable_pdl
        self.fragments = fragments
        self.scale_cols = hidden // MXFP8_BLOCK

        self.fp4_ops: Any = None
        self.mxfp8_ops: Any = None
        if variant.quantize1 or variant.quantize2:
            from flashinfer.cute_dsl import fp4_common
            from flashinfer.quantization import quantization_cute_dsl_utils

            self.fp4_ops = fp4_common
            self.mxfp8_ops = quantization_cute_dsl_utils

    def smem_size_in_bytes(self) -> int:
        n_reads = 2 if self.variant.read2 else 1
        cluster_slots = self.cluster_size if self.cluster_size > 1 else 0
        # Generous 16B-aligned budget so SmemAllocator alignment padding never overflows
        return max(2048, n_reads * (self.warps + cluster_slots) * 16)

    def to_stream_dtype(self, value: Any) -> Any:
        """Round FP32 to what the streams' dtype holds, as `wide_residual.py` does."""
        return value.to(BFloat16).to(Float32) if self.variant.bf16_streams else value

    def source_element(
        self, stage: Any, source_rank: Any, token: Any, fragment: Any
    ) -> Int64:
        if self.variant.reduced_input:
            slot = Int64(stage) * self.capacity_m + Int64(token)
        else:
            slot = (Int64(stage) * self.tp + source_rank) * self.capacity_m + Int64(
                token
            )
        return slot * self.hidden + Int64(fragment) * VEC_BF16

    @cute.jit
    def __call__(
        self,
        mailbox: cute.Tensor,
        streams: cute.Tensor,
        extra_update: cute.Tensor,
        write_logit: cute.Tensor,
        retention_logit: cute.Tensor,
        read_logit1: cute.Tensor,
        gamma1: cute.Tensor,
        read_logit2: cute.Tensor,
        gamma2: cute.Tensor,
        new_streams: cute.Tensor,
        norm_out1: cute.Tensor,
        q_out1: cute.Tensor,
        q_scales1: cute.Tensor,
        norm_out2: cute.Tensor,
        q_out2: cute.Tensor,
        q_scales2: cute.Tensor,
        stage_state: cute.Tensor,
        eps1: Float32,
        eps2: Float32,
        max_forget: Float32,
        m: Int32,
        stream: cuda.CUstream,
    ) -> None:
        if cutlass.const_expr(self.cluster_size > 1):
            self.kernel(
                mailbox,
                streams,
                extra_update,
                write_logit,
                retention_logit,
                read_logit1,
                gamma1,
                read_logit2,
                gamma2,
                new_streams,
                norm_out1,
                q_out1,
                q_scales1,
                norm_out2,
                q_out2,
                q_scales2,
                stage_state,
                eps1,
                eps2,
                max_forget,
            ).launch(
                grid=(m, self.cluster_size, 1),
                block=(self.threads, 1, 1),
                cluster=(1, self.cluster_size, 1),
                smem=self.smem_size_in_bytes(),
                stream=stream,
                use_pdl=self.enable_pdl,
            )
        else:
            self.kernel(
                mailbox,
                streams,
                extra_update,
                write_logit,
                retention_logit,
                read_logit1,
                gamma1,
                read_logit2,
                gamma2,
                new_streams,
                norm_out1,
                q_out1,
                q_scales1,
                norm_out2,
                q_out2,
                q_scales2,
                stage_state,
                eps1,
                eps2,
                max_forget,
            ).launch(
                grid=(m, 1, 1),
                block=(self.threads, 1, 1),
                smem=self.smem_size_in_bytes(),
                stream=stream,
                use_pdl=self.enable_pdl,
            )

    @cute.kernel
    def kernel(
        self,
        mailbox: cute.Tensor,
        streams: cute.Tensor,
        extra_update: cute.Tensor,
        write_logit: cute.Tensor,
        retention_logit: cute.Tensor,
        read_logit1: cute.Tensor,
        gamma1: cute.Tensor,
        read_logit2: cute.Tensor,
        gamma2: cute.Tensor,
        new_streams: cute.Tensor,
        norm_out1: cute.Tensor,
        q_out1: cute.Tensor,
        q_scales1: cute.Tensor,
        norm_out2: cute.Tensor,
        q_out2: cute.Tensor,
        q_scales2: cute.Tensor,
        stage_state: cute.Tensor,
        eps1: Float32,
        eps2: Float32,
        max_forget: Float32,
    ) -> None:
        v = self.variant
        S = self.num_streams
        tidx, _, _ = cute.arch.thread_idx()
        token, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.cluster_size == 1):
            cluster_rank = Int32(0)
        else:
            cluster_rank = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
            cute.arch.cluster_arrive_relaxed()

        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        fragment = cluster_rank * self.threads + tidx
        active = fragment < self.fragments
        col = Int64(fragment) * VEC_BF16
        row_h = Int64(token) * self.hidden + col

        # ------------------------------------------------------------------
        # Prefetch read-only static weights + previous residual streams
        # before griddepcontrol_wait so HBM reads overlap with publish/NVLink.
        # ------------------------------------------------------------------
        write_f = cute.make_rmem_tensor(cute.make_layout((S,)), Float32)
        ret_f = cute.make_rmem_tensor(cute.make_layout((S,)), Float32)
        read1_f = cute.make_rmem_tensor(cute.make_layout((S,)), Float32)
        read2_f = cute.make_rmem_tensor(cute.make_layout((S,)), Float32)
        for s in cutlass.range_constexpr(S):
            wl = cute.arch.load((write_logit.iterator + s).llvm_ptr, Float32)
            write_f[s] = Float32(2.0) / (
                Float32(1.0) + cute.math.exp(-wl, fastmath=False)
            )
            rl = cute.arch.load((retention_logit.iterator + s).llvm_ptr, Float32)
            ret_f[s] = Float32(1.0) - max_forget / (
                Float32(1.0) + cute.math.exp(rl, fastmath=False)
            )
            rd1 = cute.arch.load((read_logit1.iterator + s).llvm_ptr, Float32)
            read1_f[s] = self.to_stream_dtype(
                Float32(1.0) / (Float32(1.0) + cute.math.exp(-rd1, fastmath=False))
            )
            if cutlass.const_expr(v.read2):
                rd2 = cute.arch.load((read_logit2.iterator + s).llvm_ptr, Float32)
                read2_f[s] = self.to_stream_dtype(
                    Float32(1.0) / (Float32(1.0) + cute.math.exp(-rd2, fastmath=False))
                )

        gamma1_reg = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), BFloat16)
        gamma1_reg.fill(BFloat16(0.0))
        if cutlass.const_expr(v.read2):
            gamma2_reg = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), BFloat16)
            gamma2_reg.fill(BFloat16(0.0))
        stream_regs = cute.make_rmem_tensor(
            cute.make_layout((S, VEC_BF16), stride=(VEC_BF16, 1)), Float32
        )
        stream_regs.fill(Float32(0.0))

        if active:
            g1_ptr = cute.make_ptr(
                BFloat16,
                (gamma1.iterator + col).llvm_ptr,
                cute.AddressSpace.gmem,
                assumed_align=16,
            )
            gamma1_reg.store(packed_u32x4_to_bf16x8(load_global_u32x4(g1_ptr)))
            if cutlass.const_expr(v.read2):
                g2_ptr = cute.make_ptr(
                    BFloat16,
                    (gamma2.iterator + col).llvm_ptr,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                gamma2_reg.store(packed_u32x4_to_bf16x8(load_global_u32x4(g2_ptr)))
            for s in cutlass.range_constexpr(S):
                stream_off = (Int64(token) * S + s) * self.hidden + col
                load = load_bf16x8_as_f32 if v.bf16_streams else load_f32x8
                stream_regs[s, None].store(load(streams, stream_off))

        # ------------------------------------------------------------------
        # Wait for producer (publish / owner-reduce) and poll Lamport mailbox
        # ------------------------------------------------------------------
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_wait()

        active_stage = load_volatile_u32(stage_state.iterator + ACTIVE_STAGE)

        if cutlass.const_expr(v.reduced_input):
            packed_one = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
            packed_one.fill(Uint32(0))
            dirty = active
            while dirty:
                dirty = False
                if active:
                    src_off = self.source_element(active_stage, 0, token, fragment)
                    src_ptr = cute.make_ptr(
                        BFloat16,
                        (mailbox.iterator + src_off).llvm_ptr,
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    )
                    val = load_global_u32x4(src_ptr, volatile=True)
                    dirty = fragment_has_negative_zero(val)
                    packed_one.store(val)
            reduced_f32 = packed_u32x4_to_bf16x8(packed_one.load()).to(Float32)
        else:
            packed_all = cute.make_rmem_tensor(cute.make_layout((4, self.tp)), Uint32)
            packed_all.fill(Uint32(0))
            dirty = active
            while dirty:
                dirty = False
                if active:
                    for src_rank in cutlass.range_constexpr(self.tp):
                        src_off = self.source_element(
                            active_stage, src_rank, token, fragment
                        )
                        src_ptr = cute.make_ptr(
                            BFloat16,
                            (mailbox.iterator + src_off).llvm_ptr,
                            cute.AddressSpace.gmem,
                            assumed_align=16,
                        )
                        val = load_global_u32x4(src_ptr, volatile=True)
                        dirty = dirty | fragment_has_negative_zero(val)
                        packed_all[None, src_rank].store(val)
            sum_f32 = packed_u32x4_to_bf16x8(packed_all[None, 0].load()).to(Float32)
            for src_rank in cutlass.range_constexpr(1, self.tp):
                sum_f32 = sum_f32 + packed_u32x4_to_bf16x8(
                    packed_all[None, src_rank].load()
                ).to(Float32)
            # Match unfused BF16 all-reduce output & BT owner-reduce rounding.
            reduced_f32 = sum_f32.to(BFloat16).to(Float32)

        # Advance LL stage_state (BT already advanced it in owner-reduce)
        if cutlass.const_expr(not v.reduced_input):  # noqa: SIM102
            if token == 0 and cluster_rank == 0 and tidx == 0:
                store_global_u32(
                    (stage_state.iterator + NEXT_STAGE).toint(),
                    (active_stage + Uint32(1)) % Uint32(LAMPORT_GENERATIONS),
                )
        if cutlass.const_expr(self.enable_pdl):
            cute.arch.griddepcontrol_launch_dependents()

        # Reset consumed Lamport slots back to sentinel
        if active:
            if cutlass.const_expr(v.reduced_input):
                src_off = self.source_element(active_stage, 0, token, fragment)
                store_lamport_sentinel_u32x4(
                    Int64((mailbox.iterator + src_off).toint())
                )
            else:
                for src_rank in cutlass.range_constexpr(self.tp):
                    src_off = self.source_element(
                        active_stage, src_rank, token, fragment
                    )
                    store_lamport_sentinel_u32x4(
                        Int64((mailbox.iterator + src_off).toint())
                    )

        # ------------------------------------------------------------------
        # Wide residual write (+ optional extra_update) & 1 or 2 reads
        # ------------------------------------------------------------------
        x1_reg = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), BFloat16)
        x1_reg.fill(BFloat16(0.0))
        if cutlass.const_expr(v.read2):
            x2_reg = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), BFloat16)
            x2_reg.fill(BFloat16(0.0))

        thread_sum1 = Float32(0.0)
        thread_sum2 = Float32(0.0)

        if active:
            update = reduced_f32
            if cutlass.const_expr(v.has_extra_update):
                ext_ptr = cute.make_ptr(
                    BFloat16,
                    (extra_update.iterator + row_h).llvm_ptr,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                update = update + packed_u32x4_to_bf16x8(load_global_u32x4(ext_ptr)).to(
                    Float32
                )

            mix1 = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
            mix1.fill(Float32(0.0))
            if cutlass.const_expr(v.read2):
                mix2 = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), Float32)
                mix2.fill(Float32(0.0))

            for s in cutlass.range_constexpr(S):
                x_new = self.to_stream_dtype(
                    update * write_f[s] + stream_regs[s, None].load() * ret_f[s]
                )
                stream_off = (Int64(token) * S + s) * self.hidden + col
                if cutlass.const_expr(v.bf16_streams):
                    store_global_u32x4(
                        Int64((new_streams.iterator + stream_off).toint()),
                        bf16x8_to_packed_u32x4(x_new.to(BFloat16)),
                    )
                else:
                    store_f32x8(new_streams, stream_off, x_new)
                mix1.store(mix1.load() + x_new * read1_f[s])
                if cutlass.const_expr(v.read2):
                    mix2.store(mix2.load() + x_new * read2_f[s])

            # Match wide_residual.py: round mix to norm.weight.dtype (BF16) first.
            x1_bf16 = mix1.load().to(BFloat16)
            x1_reg.store(x1_bf16)
            x1_f32 = x1_bf16.to(Float32)
            thread_sum1 = (x1_f32 * x1_f32).reduce(
                cute.ReductionOp.ADD,
                init_val=Float32(0.0),
                reduction_profile=0,
            )
            if cutlass.const_expr(v.read2):
                x2_bf16 = mix2.load().to(BFloat16)
                x2_reg.store(x2_bf16)
                x2_f32 = x2_bf16.to(Float32)
                thread_sum2 = (x2_f32 * x2_f32).reduce(
                    cute.ReductionOp.ADD,
                    init_val=Float32(0.0),
                    reduction_profile=0,
                )

        # ------------------------------------------------------------------
        # Fused block (+ single cluster) sum-of-squares reduction
        # ------------------------------------------------------------------
        smem = cutlass.utils.SmemAllocator()
        warp_sums1 = smem.allocate_array(Float32, self.warps)
        if cutlass.const_expr(v.read2):
            warp_sums2 = smem.allocate_array(Float32, self.warps)
        if cutlass.const_expr(self.cluster_size > 1):
            cluster_sums1 = smem.allocate_array(Float32, self.cluster_size)
            if cutlass.const_expr(v.read2):
                cluster_sums2 = smem.allocate_array(Float32, self.cluster_size)

        ws1 = cute.arch.warp_reduction_sum(thread_sum1)
        if lane == 0:
            cute.arch.store((warp_sums1 + warp).llvm_ptr, ws1)
        if cutlass.const_expr(v.read2):
            ws2 = cute.arch.warp_reduction_sum(thread_sum2)
            if lane == 0:
                cute.arch.store((warp_sums2 + warp).llvm_ptr, ws2)
        cute.arch.barrier()

        if warp == 0:
            b1 = Float32(0.0)
            if lane < Int32(self.warps):
                b1 = cute.arch.load((warp_sums1 + lane).llvm_ptr, Float32)
            b1 = cute.arch.warp_reduction_sum(b1)
            if lane == 0:
                cute.arch.store(warp_sums1.llvm_ptr, b1)
            if cutlass.const_expr(v.read2):
                b2 = Float32(0.0)
                if lane < Int32(self.warps):
                    b2 = cute.arch.load((warp_sums2 + lane).llvm_ptr, Float32)
                b2 = cute.arch.warp_reduction_sum(b2)
                if lane == 0:
                    cute.arch.store(warp_sums2.llvm_ptr, b2)
        cute.arch.barrier()

        cta_sum1 = cute.arch.load(warp_sums1.llvm_ptr, Float32)
        if cutlass.const_expr(v.read2):
            cta_sum2 = cute.arch.load(warp_sums2.llvm_ptr, Float32)

        if cutlass.const_expr(self.cluster_size == 1):
            full_sum1 = cta_sum1
            if cutlass.const_expr(v.read2):
                full_sum2 = cta_sum2
        else:
            cute.arch.cluster_wait()
            if tidx < self.cluster_size:
                remote1 = map_shared_to_peer(cluster_sums1 + cluster_rank, Int32(tidx))
                store_shared_cluster_f32(remote1, cta_sum1)
                if cutlass.const_expr(v.read2):
                    remote2 = map_shared_to_peer(
                        cluster_sums2 + cluster_rank, Int32(tidx)
                    )
                    store_shared_cluster_f32(remote2, cta_sum2)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            full_sum1 = Float32(0.0)
            for peer in cutlass.range_constexpr(self.cluster_size):
                full_sum1 = full_sum1 + cute.arch.load(
                    (cluster_sums1 + peer).llvm_ptr, Float32
                )
            if cutlass.const_expr(v.read2):
                full_sum2 = Float32(0.0)
                for peer in cutlass.range_constexpr(self.cluster_size):
                    full_sum2 = full_sum2 + cute.arch.load(
                        (cluster_sums2 + peer).llvm_ptr, Float32
                    )

        # ------------------------------------------------------------------
        # Epilogue 1: RMSNorm + optional BF16 store + optional MXFP8 quant
        # ------------------------------------------------------------------
        inv_rms1 = cute.math.rsqrt(
            full_sum1 * Float32(1.0 / self.hidden) + eps1,
            fastmath=True,
        )
        if cutlass.const_expr(v.quantize1):
            norm1_reg = cute.make_rmem_tensor(cute.make_layout((VEC_BF16,)), BFloat16)
            norm1_reg.fill(BFloat16(0.0))
        if active:
            res1 = (
                x1_reg.load().to(Float32) * inv_rms1 * gamma1_reg.load().to(Float32)
            ).to(BFloat16)
            if cutlass.const_expr(v.store_normed1):
                store_global_u32x4(
                    Int64((norm_out1.iterator + row_h).toint()),
                    bf16x8_to_packed_u32x4(res1),
                )
            if cutlass.const_expr(v.quantize1):
                norm1_reg.store(res1)

        if cutlass.const_expr(v.quantize1):
            words1 = bf16x8_to_packed_u32x4(norm1_reg.load())
            bmax1 = self.mxfp8_ops.reduce_max_4threads(
                self.mxfp8_ops.bfloat2_hmax_reduce_to_f32(
                    self.mxfp8_ops.bfloat2_max_abs_4(
                        words1[0], words1[1], words1[2], words1[3]
                    )
                )
            )
            scale1 = self.mxfp8_ops.float_to_ue8m0_fast(
                bmax1 * Float32(self.mxfp8_ops.INV_FLOAT8_E4M3_MAX)
            )
            inv_scale1 = self.mxfp8_ops.ue8m0_to_inv_scale_fast(scale1)
            if active:
                self.fp4_ops.st_global_u64(
                    self.fp4_ops.get_ptr_as_int64(q_out1, row_h),
                    self.mxfp8_ops.bfloat2x4_to_fp8x8_packed(
                        words1[0], words1[1], words1[2], words1[3], inv_scale1
                    ),
                )
                if fragment % FRAGMENTS_PER_MXFP8_BLOCK == 0:
                    q_scales1[
                        self.mxfp8_ops.compute_sf_index_swizzled_128x4_gpu(
                            token,
                            fragment // FRAGMENTS_PER_MXFP8_BLOCK,
                            Int32(self.scale_cols),
                        )
                    ] = scale1.to(Uint8)

            m_grid, _, _ = cute.arch.grid_dim()
            words_per_row = self.scale_cols // SCALE_TILE_COLS
            padded_m = (
                (m_grid + SCALE_TILE_ROWS - 1) // SCALE_TILE_ROWS * SCALE_TILE_ROWS
            )
            pad_words = (padded_m - m_grid) * words_per_row
            word = (token * self.cluster_size + cluster_rank) * self.threads + tidx
            while word < pad_words:
                pad_row = m_grid + word // words_per_row
                offset = self.mxfp8_ops.compute_sf_index_swizzled_128x4_gpu(
                    pad_row,
                    word % words_per_row * SCALE_TILE_COLS,
                    Int32(self.scale_cols),
                )
                store_global_u32((q_scales1.iterator + offset).toint(), Uint32(0))
                word = word + m_grid * self.cluster_size * self.threads

        # ------------------------------------------------------------------
        # Epilogue 2 (optional dual-read): RMSNorm + store + optional MXFP8
        # ------------------------------------------------------------------
        if cutlass.const_expr(v.read2):
            inv_rms2 = cute.math.rsqrt(
                full_sum2 * Float32(1.0 / self.hidden) + eps2,
                fastmath=True,
            )
            if cutlass.const_expr(v.quantize2):
                norm2_reg = cute.make_rmem_tensor(
                    cute.make_layout((VEC_BF16,)), BFloat16
                )
                norm2_reg.fill(BFloat16(0.0))
            if active:
                res2 = (
                    x2_reg.load().to(Float32) * inv_rms2 * gamma2_reg.load().to(Float32)
                ).to(BFloat16)
                if cutlass.const_expr(v.store_normed2):
                    store_global_u32x4(
                        Int64((norm_out2.iterator + row_h).toint()),
                        bf16x8_to_packed_u32x4(res2),
                    )
                if cutlass.const_expr(v.quantize2):
                    norm2_reg.store(res2)

            if cutlass.const_expr(v.quantize2):
                words2 = bf16x8_to_packed_u32x4(norm2_reg.load())
                bmax2 = self.mxfp8_ops.reduce_max_4threads(
                    self.mxfp8_ops.bfloat2_hmax_reduce_to_f32(
                        self.mxfp8_ops.bfloat2_max_abs_4(
                            words2[0], words2[1], words2[2], words2[3]
                        )
                    )
                )
                scale2 = self.mxfp8_ops.float_to_ue8m0_fast(
                    bmax2 * Float32(self.mxfp8_ops.INV_FLOAT8_E4M3_MAX)
                )
                inv_scale2 = self.mxfp8_ops.ue8m0_to_inv_scale_fast(scale2)
                if active:
                    self.fp4_ops.st_global_u64(
                        self.fp4_ops.get_ptr_as_int64(q_out2, row_h),
                        self.mxfp8_ops.bfloat2x4_to_fp8x8_packed(
                            words2[0], words2[1], words2[2], words2[3], inv_scale2
                        ),
                    )
                    if fragment % FRAGMENTS_PER_MXFP8_BLOCK == 0:
                        q_scales2[
                            self.mxfp8_ops.compute_sf_index_swizzled_128x4_gpu(
                                token,
                                fragment // FRAGMENTS_PER_MXFP8_BLOCK,
                                Int32(self.scale_cols),
                            )
                        ] = scale2.to(Uint8)

                m_grid, _, _ = cute.arch.grid_dim()
                words_per_row = self.scale_cols // SCALE_TILE_COLS
                padded_m = (
                    (m_grid + SCALE_TILE_ROWS - 1) // SCALE_TILE_ROWS * SCALE_TILE_ROWS
                )
                pad_words = (padded_m - m_grid) * words_per_row
                word = (token * self.cluster_size + cluster_rank) * self.threads + tidx
                while word < pad_words:
                    pad_row = m_grid + word // words_per_row
                    offset = self.mxfp8_ops.compute_sf_index_swizzled_128x4_gpu(
                        pad_row,
                        word % words_per_row * SCALE_TILE_COLS,
                        Int32(self.scale_cols),
                    )
                    store_global_u32((q_scales2.iterator + offset).toint(), Uint32(0))
                    word = word + m_grid * self.cluster_size * self.threads


class AllReduceWideResidual:
    """MNNVL Lamport TP all-reduce + Mistral 5 wide-residual + RMSNorm (+ MXFP8).

    Supports both one-shot LL and two-shot BT protocols over shared `symm_mem`
    mailboxes, with lazily compiled consumer variants and configurable grid geometries.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_streams: int,
        max_num_tokens: int,
        group: dist.ProcessGroup,
        device: torch.device,
        enable_pdl: bool = True,
    ) -> None:
        self.group = group
        self.hidden_size = hidden_size
        self.num_streams = num_streams
        self.capacity = max_num_tokens
        self.tp = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.device = torch.device(device)
        self.enable_pdl = enable_pdl
        self._owner_capacity = math.ceil(max_num_tokens / self.tp)
        self._consumers: dict[WideResidualVariant, Any] = {}

        with torch.accelerator.device_index(self.device.index):
            # Rendezvous symmetric-memory mailboxes and verify multicast/peer
            # pointers before any CuTe compilation so every rank either passes
            # or raises MnnvlUnavailableError at the exact same point.
            try:
                self._ll_mailbox = symm_mem.empty(
                    (LAMPORT_GENERATIONS, self.tp, max_num_tokens, hidden_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                self._ll_handle = symm_mem.rendezvous(self._ll_mailbox, group)
                ll_mc = int(self._ll_handle.multicast_ptr or 0)
                if not ll_mc or ll_mc % 16:
                    raise MnnvlUnavailableError(
                        "NVLink multicast unavailable for LL mailbox"
                    )

                self._bt_mailbox = symm_mem.empty(
                    (LAMPORT_GENERATIONS, self.tp, self._owner_capacity, hidden_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                self._bt_handle = symm_mem.rendezvous(self._bt_mailbox, group)
                owner_ptrs = [
                    self._bt_handle.get_remote_tensor(
                        peer, self._bt_mailbox.shape, self._bt_mailbox.dtype
                    ).data_ptr()
                    for peer in range(self.tp)
                ]
                if not all(owner_ptrs):
                    raise MnnvlUnavailableError(
                        "NVLink peer mapping unavailable for BT mailbox"
                    )

                self._bt_reduced = symm_mem.empty(
                    (LAMPORT_GENERATIONS, max_num_tokens, hidden_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                self._bt_reduced_handle = symm_mem.rendezvous(self._bt_reduced, group)
                bt_mc = int(self._bt_reduced_handle.multicast_ptr or 0)
                if not bt_mc or bt_mc % 16:
                    raise MnnvlUnavailableError(
                        "NVLink multicast unavailable for BT reduced mailbox"
                    )
            except (MnnvlUnavailableError, torch.OutOfMemoryError):
                raise
            except RuntimeError as exc:
                raise MnnvlUnavailableError(
                    f"Symmetric memory rendezvous unavailable: {exc}"
                ) from exc

            self._ll_multicast = ll_mc
            self._ll_mailbox.view(torch.int16).fill_(-32768)
            self._ll_stage_state = torch.zeros(2, dtype=torch.int32, device=self.device)
            self._ll_mailbox_cute = to_cute(self._ll_mailbox.flatten(), 16)
            self._ll_stage_cute = to_cute(self._ll_stage_state, 4)

            self._bt_owner_ptrs = torch.tensor(
                owner_ptrs, dtype=torch.int64, device=self.device
            )
            self._bt_multicast = bt_mc
            self._bt_mailbox.view(torch.int16).fill_(-32768)
            self._bt_reduced.view(torch.int16).fill_(-32768)
            self._bt_stage_state = torch.zeros(2, dtype=torch.int32, device=self.device)
            self._bt_mailbox_cute = to_cute(self._bt_mailbox.flatten(), 16)
            self._bt_reduced_cute = to_cute(self._bt_reduced.flatten(), 16)
            self._bt_stage_cute = to_cute(self._bt_stage_state, 4)

            # Stand-in dummy buffers for disabled optional args
            self._dummy_bf16 = torch.empty(16, dtype=torch.bfloat16, device=self.device)
            self._dummy_bf16_cute = to_cute(self._dummy_bf16, 16)
            self._dummy_u8 = torch.empty(16, dtype=torch.uint8, device=self.device)
            self._dummy_u8_cute = to_cute(self._dummy_u8, 16)
            self._dummy_f32_s = torch.zeros(
                num_streams, dtype=torch.float32, device=self.device
            )
            self._dummy_f32_s_cute = to_cute(self._dummy_f32_s, 4)

            # LL publish
            self._ll_publish = cute.compile(
                _SharedOnlyPublishDeviceKernel(
                    hidden=hidden_size,
                    tp=self.tp,
                    rank=self.rank,
                    capacity_m=max_num_tokens,
                    elements_per_thread=VEC_BF16,
                    threads=_PUBLISH_THREADS,
                    release_before_store=False,
                    enable_pdl=enable_pdl,
                ),
                make_fake_dynamic_compact_tensor(
                    BFloat16, alignment=16, divisibility=hidden_size
                ),
                make_fake_compact_tensor(Int32, (2,), assumed_align=4),
                Int64(0),
                Int32(max_num_tokens),
                current_cu_stream(),
            )
            # BT publish
            self._bt_publish = cute.compile(
                _SharedOnlyPublishDeviceKernel(
                    hidden=hidden_size,
                    tp=self.tp,
                    rank=self.rank,
                    capacity_m=max_num_tokens,
                    elements_per_thread=VEC_BF16,
                    threads=_PUBLISH_THREADS,
                    release_before_store=False,
                    enable_pdl=enable_pdl,
                    owner_capacity=self._owner_capacity,
                ),
                make_fake_dynamic_compact_tensor(
                    BFloat16, alignment=16, divisibility=hidden_size
                ),
                make_fake_compact_tensor(Int32, (2,), assumed_align=4),
                Int64(0),
                Int32(max_num_tokens),
                current_cu_stream(),
            )
            fragments = hidden_size // VEC_BF16
            bt_owner_threads = 64 if fragments % 64 == 0 else 32
            self._owner_reduce = cute.compile(
                _OwnerReduceMulticastDeviceKernel(
                    hidden=hidden_size,
                    tp=self.tp,
                    rank=self.rank,
                    capacity_m=max_num_tokens,
                    owner_capacity=self._owner_capacity,
                    threads=bt_owner_threads,
                    enable_pdl=enable_pdl,
                ),
                make_fake_compact_tensor(
                    BFloat16,
                    (
                        LAMPORT_GENERATIONS
                        * self.tp
                        * self._owner_capacity
                        * hidden_size,
                    ),
                    assumed_align=16,
                ),
                make_fake_compact_tensor(Int32, (2,), assumed_align=4),
                Int64(0),
                Int32(max_num_tokens),
                current_cu_stream(),
            )

            torch.accelerator.synchronize()
        dist.barrier(group=group)

    def has_variant(self, variant: WideResidualVariant) -> bool:
        return variant in self._consumers

    def warmup_variants(
        self,
        flag_combos: Sequence[tuple[bool, bool, bool, bool, bool, bool]],
        *,
        bf16_streams: bool,
    ) -> None:
        geoms = geometries_for_hidden(self.hidden_size)
        for (
            has_extra,
            store1,
            quant1,
            read2,
            store2,
            quant2,
        ) in flag_combos:
            for reduced_input, cs, th in geoms:
                self.get_consumer(
                    WideResidualVariant(
                        bf16_streams=bf16_streams,
                        has_extra_update=has_extra,
                        store_normed1=store1,
                        quantize1=quant1,
                        read2=read2,
                        store_normed2=store2,
                        quantize2=quant2,
                        reduced_input=reduced_input,
                        cluster_size=cs,
                        threads=th,
                    )
                )

    def get_consumer(self, variant: WideResidualVariant) -> Any:
        compiled = self._consumers.get(variant)
        if compiled is not None:
            return compiled

        H = self.hidden_size
        S = self.num_streams
        with torch.accelerator.device_index(self.device.index):
            dev_kernel = _LamportWideResidualDeviceKernel(
                hidden=H,
                num_streams=S,
                tp=self.tp,
                capacity_m=self.capacity,
                variant=variant,
                enable_pdl=self.enable_pdl,
            )

            mailbox_numel = (
                LAMPORT_GENERATIONS
                * (1 if variant.reduced_input else self.tp)
                * self.capacity
                * H
            )
            fake_streams = make_fake_dynamic_compact_tensor(
                BFloat16 if variant.bf16_streams else Float32,
                alignment=variant.stream_alignment,
                divisibility=S * H,
            )
            fake_extra = (
                make_fake_dynamic_compact_tensor(BFloat16, alignment=16, divisibility=H)
                if variant.has_extra_update
                else make_fake_compact_tensor(BFloat16, (16,), assumed_align=16)
            )
            fake_logit = make_fake_compact_tensor(Float32, (S,), assumed_align=4)
            fake_gamma1 = make_fake_compact_tensor(BFloat16, (H,), assumed_align=16)
            fake_gamma2 = (
                make_fake_compact_tensor(BFloat16, (H,), assumed_align=16)
                if variant.read2
                else make_fake_compact_tensor(BFloat16, (16,), assumed_align=16)
            )
            fake_norm1 = (
                make_fake_dynamic_compact_tensor(BFloat16, alignment=16, divisibility=H)
                if variant.store_normed1
                else make_fake_compact_tensor(BFloat16, (16,), assumed_align=16)
            )
            fake_q1 = (
                (
                    make_fake_dynamic_compact_tensor(
                        Uint8, alignment=16, divisibility=H
                    ),
                    make_fake_dynamic_compact_tensor(
                        Uint8, alignment=16, divisibility=16
                    ),
                )
                if variant.quantize1
                else (make_fake_compact_tensor(Uint8, (16,), assumed_align=16),) * 2
            )
            fake_norm2 = (
                make_fake_dynamic_compact_tensor(BFloat16, alignment=16, divisibility=H)
                if (variant.read2 and variant.store_normed2)
                else make_fake_compact_tensor(BFloat16, (16,), assumed_align=16)
            )
            fake_q2 = (
                (
                    make_fake_dynamic_compact_tensor(
                        Uint8, alignment=16, divisibility=H
                    ),
                    make_fake_dynamic_compact_tensor(
                        Uint8, alignment=16, divisibility=16
                    ),
                )
                if (variant.read2 and variant.quantize2)
                else (make_fake_compact_tensor(Uint8, (16,), assumed_align=16),) * 2
            )

            compiled = cute.compile(
                dev_kernel,
                make_fake_compact_tensor(BFloat16, (mailbox_numel,), assumed_align=16),
                fake_streams,
                fake_extra,
                fake_logit,
                fake_logit,
                fake_logit,
                fake_gamma1,
                fake_logit,
                fake_gamma2,
                fake_streams,
                fake_norm1,
                *fake_q1,
                fake_norm2,
                *fake_q2,
                make_fake_compact_tensor(Int32, (2,), assumed_align=4),
                Float32(0.0),
                Float32(0.0),
                Float32(0.0),
                Int32(self.capacity),
                current_cu_stream(),
            )
            self._consumers[variant] = compiled
        return compiled

    def run_into(
        self,
        *,
        partial: torch.Tensor,
        streams: torch.Tensor,
        extra_update: torch.Tensor | None,
        write_logit: torch.Tensor,
        retention_logit: torch.Tensor,
        max_forget: float,
        read_logit1: torch.Tensor,
        gamma1: torch.Tensor,
        eps1: float,
        read_logit2: torch.Tensor | None,
        gamma2: torch.Tensor | None,
        eps2: float,
        variant: WideResidualVariant,
        outputs: tuple[
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ],
    ) -> None:
        m = partial.shape[0]
        H = self.hidden_size
        S = self.num_streams
        cu_stream = current_cu_stream()
        consumer = self.get_consumer(variant)
        new_streams, out1, q1, s1, out2, q2, s2 = outputs

        if variant.reduced_input:
            self._bt_publish(
                to_cute_dynamic(partial.flatten(), 16, divisibility=H),
                self._bt_stage_cute,
                Int64(self._bt_owner_ptrs.data_ptr()),
                Int32(m),
                cu_stream,
            )
            self._owner_reduce(
                self._bt_mailbox_cute,
                self._bt_stage_cute,
                Int64(self._bt_multicast),
                Int32(m),
                cu_stream,
            )
            mb_cute = self._bt_reduced_cute
            st_cute = self._bt_stage_cute
        else:
            self._ll_publish(
                to_cute_dynamic(partial.flatten(), 16, divisibility=H),
                self._ll_stage_cute,
                Int64(self._ll_multicast),
                Int32(m),
                cu_stream,
            )
            mb_cute = self._ll_mailbox_cute
            st_cute = self._ll_stage_cute

        consumer(
            mb_cute,
            to_cute_dynamic(
                streams.flatten(), variant.stream_alignment, divisibility=S * H
            ),
            (
                to_cute_dynamic(extra_update.flatten(), 16, divisibility=H)
                if variant.has_extra_update and extra_update is not None
                else self._dummy_bf16_cute
            ),
            to_cute(write_logit, 4),
            to_cute(retention_logit, 4),
            to_cute(read_logit1, 4),
            to_cute(gamma1, 16),
            (
                to_cute(read_logit2, 4)
                if variant.read2 and read_logit2 is not None
                else self._dummy_f32_s_cute
            ),
            (
                to_cute(gamma2, 16)
                if variant.read2 and gamma2 is not None
                else self._dummy_bf16_cute
            ),
            to_cute_dynamic(
                new_streams.flatten(), variant.stream_alignment, divisibility=S * H
            ),
            (
                to_cute_dynamic(out1.flatten(), 16, divisibility=H)
                if variant.store_normed1 and out1 is not None
                else self._dummy_bf16_cute
            ),
            (
                to_cute_dynamic(q1.view(torch.uint8).flatten(), 16, divisibility=H)
                if variant.quantize1 and q1 is not None
                else self._dummy_u8_cute
            ),
            (
                to_cute_dynamic(s1.flatten(), 16, divisibility=16)
                if variant.quantize1 and s1 is not None
                else self._dummy_u8_cute
            ),
            (
                to_cute_dynamic(out2.flatten(), 16, divisibility=H)
                if variant.read2 and variant.store_normed2 and out2 is not None
                else self._dummy_bf16_cute
            ),
            (
                to_cute_dynamic(q2.view(torch.uint8).flatten(), 16, divisibility=H)
                if variant.read2 and variant.quantize2 and q2 is not None
                else self._dummy_u8_cute
            ),
            (
                to_cute_dynamic(s2.flatten(), 16, divisibility=16)
                if variant.read2 and variant.quantize2 and s2 is not None
                else self._dummy_u8_cute
            ),
            st_cute,
            Float32(eps1),
            Float32(eps2),
            Float32(max_forget),
            Int32(m),
            cu_stream,
        )
