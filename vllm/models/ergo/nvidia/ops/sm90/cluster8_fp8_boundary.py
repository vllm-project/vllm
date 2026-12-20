# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zero-barrier fused block-128 FP8 E4M3 quantization inside Hopper
`cutedsl_cluster8` Lamport boundary (`ERGO_SM90_LAMPORT_CLUSTER8_FP8_QUANT=1`).

Preserves the exact 8-CTA Hopper Thread Block Cluster DSMEM reduction from
`vllm/models/ergo/nvidia/specialized_decode/boundary.py` (`_ErgoBoundaryKernel`)
and fuses block-128 FP8 E4M3FN quantization directly into the epilogue right
after `result = residual * rsqrt(...) * next_w` is already in registers:

- Each thread owns `VEC_BF16 = 8` contiguous columns (`fragment = cy * 128 + tidx`).
- Every half-warp (`lane 0..15` and `lane 16..31`) owns `16 * 8 = 128`
  contiguous columns = exactly one block-128 FP8 quantization group.
- 4 half-warp `shfl.sync.bfly.b32` instructions (`offset = 8, 4, 2, 1`) compute
  the exact group `absmax` with zero extra barriers and zero SMEM.
- Writes both `out` (BF16, `[m, 8192]`) and `(out_fp8, out_fp8_scale)` (E4M3FN
  `[m, 8192]` + FP32 `[m, 64]`, standard or UE8M0 power-of-two scale) in the
  same single launch, then publishes `(out_fp8, out_fp8_scale)` via
  `tp8_fastpath.set_prequant_fp8` so MoE layers skip `per_token_group_quant_fp8`.
"""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cu_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32, const_expr
from cutlass.cute.runtime import make_fake_compact_tensor
from cutlass.cutlass_dsl import T, dsl_user_op

from vllm.models.ergo.nvidia.specialized_decode.boundary import (
    ROUNDS,
    SMEM_BYTES,
    H,
    tree_row_sum,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.dual_norm import (
    CLUSTER_N,
    INV_H,
    NSLOT,
    THREADS,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.mailbox import (
    SPIN_TIMEOUT_NS,
    spin_deadline,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.policy import (
    FP32_ADDS,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (
    ACTIVE_STAGE,
    LAMPORT_GENERATIONS,
    NEXT_STAGE,
    VEC_BF16,
    _asm,
    _ir,
    bf16x8_to_packed_u32x4,
    current_cu_stream,
    fragment_has_negative_zero,
    load_f32x8,
    load_global_u32x4,
    load_volatile_u32,
    make_fake_dynamic_compact_tensor,
    quant_e4m3x2,
    store_f32x8,
    store_global_f32_address,
    store_global_u32,
    store_global_u32x2,
    store_global_u32x4,
    store_lamport_sentinel_u32x4,
    to_cute_dynamic,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.oproj import (
    all_reduce_dual_norm as _ardn,
)

from .tp8_fastpath import set_prequant_fp8

NUM_FP8_GROUPS = H // 128  # 64


@dsl_user_op
def _abs_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir([Float32(val)], loc=loc, ip=ip),
            "abs.f32 $0, $1;",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _div_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            _ir([Float32(a), Float32(b)], loc=loc, ip=ip),
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_bfly_f32(
    val: Float32, offset: cutlass.Constexpr[int], *, loc=None, ip=None
) -> Float32:
    # All 32 lanes participate uniformly; XOR with {8,4,2,1} never crosses the
    # lane 0..15 / 16..31 half-warp boundary.
    return Float32(
        _asm(
            T.f32(),
            _ir([Float32(val)], loc=loc, ip=ip),
            f"shfl.sync.bfly.b32 $0, $1, {int(offset)}, 31, 0xffffffff;",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ceil_pow2_f32(val: Float32, *, loc=None, ip=None) -> Float32:
    """Exact `exp2f(ceilf(log2f(val)))` for positive normal FP32 `val`."""
    return Float32(
        _asm(
            T.f32(),
            _ir([Float32(val)], loc=loc, ip=ip),
            "{\n\t.reg .u32 u;\n\t"
            "mov.b32 u, $1;\n\t"
            "add.u32 u, u, 0x007FFFFF;\n\t"
            "and.b32 u, u, 0xFF800000;\n\t"
            "mov.b32 $0, u;\n\t}",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


class _ErgoBoundaryCluster8Fp8Kernel:
    """`parts == 1` Hopper 8-CTA cluster Lamport consumer with fused block-128
    FP8 E4M3FN epilogue quantization (zero extra barriers, zero extra SMEM)."""

    def __init__(
        self,
        tp: int,
        rank: int,
        capacity: int,
        eps: float,
        fp8_use_ue8m0: bool,
        timeout_ns: int = SPIN_TIMEOUT_NS,
    ) -> None:
        self.tp = tp
        self.rank = rank
        self.capacity = capacity
        self.eps = eps
        self.fp8_use_ue8m0 = fp8_use_ue8m0
        self.timeout_ns = timeout_ns

    def slot(self, stage: Uint32, r: int, token: Int32, column: Int64) -> Int64:
        return (
            (Int64(stage) * self.tp + Int64(r)) * self.capacity + Int64(token)
        ) * H + column

    @cute.jit
    def consume(
        self,
        mailbox: cute.Tensor,
        stage_state: cute.Tensor,
        stream_rows: cute.Tensor,
        post_weight: cute.Tensor,
        branch_coef: cute.Tensor,
        residual_coef: cute.Tensor,
        next_weight: cute.Tensor,
        out: cute.Tensor,
        out_fp8: cute.Tensor,
        out_fp8_scale: cute.Tensor,
        m: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.consume_kernel(
            mailbox,
            stage_state,
            stream_rows,
            post_weight,
            branch_coef,
            residual_coef,
            next_weight,
            out,
            out_fp8,
            out_fp8_scale,
        ).launch(
            grid=(m, CLUSTER_N, 1),
            block=(THREADS, 1, 1),
            cluster=(1, CLUSTER_N, 1),
            smem=SMEM_BYTES,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def consume_kernel(
        self,
        mailbox: cute.Tensor,
        stage_state: cute.Tensor,
        stream_rows: cute.Tensor,
        post_weight: cute.Tensor,
        branch_coef: cute.Tensor,
        residual_coef: cute.Tensor,
        next_weight: cute.Tensor,
        out: cute.Tensor,
        out_fp8: cute.Tensor,
        out_fp8_scale: cute.Tensor,
    ) -> None:
        tp = self.tp
        tidx, _, _ = cute.arch.thread_idx()
        token, cy, _ = cute.arch.block_idx()
        smem = cu_utils.SmemAllocator()
        mbar = smem.allocate_array(cutlass.Int64, num_elems=ROUNDS)
        buf = smem.allocate_tensor(
            Float32,
            cute.make_layout((4, NSLOT * ROUNDS), stride=(1, 4)),
            byte_alignment=16,
        )
        fragment = cy * THREADS + tidx
        column = Int64(fragment) * VEC_BF16
        row_element = Int64(token) * H + column

        post_w = load_f32x8(post_weight, column)
        branch_c = load_f32x8(branch_coef, column)
        residual_c = load_f32x8(residual_coef, column)
        next_w = load_f32x8(next_weight, column)
        if tidx == 0:
            for i in cutlass.range_constexpr(ROUNDS):
                cute.arch.mbarrier_init(mbar + i, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.cluster_arrive_relaxed()
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        rank = cute.arch.block_idx_in_cluster()

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        residual = load_f32x8(stream_rows, row_element)

        stage = load_volatile_u32(stage_state.iterator + ACTIVE_STAGE)
        packed = cute.make_rmem_tensor(cute.make_layout((tp, 4)), Uint32)
        packed.fill(Uint32(0))
        deadline = Int64(0)
        dirty = fragment >= Int32(0)
        while dirty:
            dirty = False
            for r in cutlass.range_constexpr(tp):
                src = self.slot(stage, r, token, column)
                ptr = cute.make_ptr(
                    BFloat16,
                    (mailbox.iterator + src).llvm_ptr,
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                )
                got = load_global_u32x4(ptr, volatile=True)
                dirty = dirty | fragment_has_negative_zero(got)
                for w in cutlass.range_constexpr(4):
                    packed[r, w] = got[w]
            if dirty:
                deadline = spin_deadline(deadline, self.timeout_ns)
        if token == 0 and fragment == 0:
            store_global_u32(
                stage_state.iterator + NEXT_STAGE,
                (stage + Uint32(1)) % Uint32(LAMPORT_GENERATIONS),
            )

        branch = (
            _ardn.rank_order_sum(packed, tp, FP32_ADDS, self.capacity, False)
            .load()
            .to(BFloat16)
            .to(Float32)
        )
        for r in cutlass.range_constexpr(tp):
            src = self.slot(stage, r, token, column)
            store_lamport_sentinel_u32x4(Int64((mailbox.iterator + src).toint()))

        cute.arch.cluster_wait()
        row_sum = tree_row_sum(buf, mbar, tidx, lane, warp, rank)
        eps = Float32(self.eps)
        post_sum = row_sum((branch * branch).reduce(cute.ReductionOp.ADD, 0.0, 0), 0)
        branch = branch * cute.math.rsqrt(post_sum * INV_H + eps) * post_w
        residual = branch_c * branch + residual_c * residual
        next_sum = row_sum(
            (residual * residual).reduce(cute.ReductionOp.ADD, 0.0, 0), 1
        )
        result = residual * cute.math.rsqrt(next_sum * INV_H + eps) * next_w

        # No CTA may exit while a peer still reads its shared memory.
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

        store_f32x8(stream_rows, row_element, residual)
        bf16_vec = result.to(BFloat16)
        store_global_u32x4(
            Int64((out.iterator + row_element).toint()),
            bf16x8_to_packed_u32x4(bf16_vec),
        )

        # Zero-barrier fused block-128 FP8 E4M3FN quant over the exact BF16
        # values just written to `out`. Half-warp = 16 threads x 8 cols = 128.
        bf_f32 = bf16_vec.to(Float32)
        amax = Float32(1e-10)
        for j in cutlass.range_constexpr(8):
            amax = cute.arch.fmax(amax, _abs_f32(bf_f32[j]))
        amax = cute.arch.fmax(amax, _shfl_bfly_f32(amax, 8))
        amax = cute.arch.fmax(amax, _shfl_bfly_f32(amax, 4))
        amax = cute.arch.fmax(amax, _shfl_bfly_f32(amax, 2))
        amax = cute.arch.fmax(amax, _shfl_bfly_f32(amax, 1))

        y_s = _div_rn_f32(amax, Float32(448.0))
        if const_expr(self.fp8_use_ue8m0):
            y_s = _ceil_pow2_f32(cute.arch.fmax(y_s, Float32(1e-10)))
        inv_y = _div_rn_f32(Float32(1.0), y_s)

        q01 = quant_e4m3x2(bf_f32[0], bf_f32[1], inv_y)
        q23 = quant_e4m3x2(bf_f32[2], bf_f32[3], inv_y)
        q45 = quant_e4m3x2(bf_f32[4], bf_f32[5], inv_y)
        q67 = quant_e4m3x2(bf_f32[6], bf_f32[7], inv_y)
        w0 = q01 | (q23 << Uint32(16))
        w1 = q45 | (q67 << Uint32(16))
        store_global_u32x2(
            Int64((out_fp8.iterator + row_element).toint()),
            (w0, w1),
        )
        if (lane % Int32(16)) == Int32(0):
            group_idx = Int64(token) * Int64(NUM_FP8_GROUPS) + Int64(
                fragment // Int32(16)
            )
            store_global_f32_address(
                Int64((out_fp8_scale.iterator + group_idx).toint()),
                y_s,
                Int32(1),
            )


@functools.cache
def _compile_cluster8_fp8(
    tp: int,
    rank: int,
    capacity: int,
    eps: float,
    fp8_use_ue8m0: bool,
    mailbox_elems: int,
):
    kernel = _ErgoBoundaryCluster8Fp8Kernel(tp, rank, capacity, eps, fp8_use_ue8m0)
    mailbox = make_fake_compact_tensor(BFloat16, (mailbox_elems,), assumed_align=16)
    stage = make_fake_compact_tensor(Int32, (2,), assumed_align=4)
    weight = make_fake_compact_tensor(Float32, (H,), assumed_align=32)
    return cute.compile(
        kernel.consume,
        mailbox,
        stage,
        make_fake_dynamic_compact_tensor(Float32, alignment=32, divisibility=H),
        weight,
        weight,
        weight,
        weight,
        make_fake_dynamic_compact_tensor(BFloat16, alignment=16, divisibility=H),
        make_fake_dynamic_compact_tensor(Uint8, alignment=16, divisibility=H),
        make_fake_dynamic_compact_tensor(
            Float32, alignment=16, divisibility=NUM_FP8_GROUPS
        ),
        Int32(capacity),
        current_cu_stream(),
    )


class Cluster8Fp8BoundBoundary:
    """Drop-in wrapper around a `parts == 1` `BoundBoundary` that runs
    Hopper `cutedsl_cluster8` with fused block-128 FP8 E4M3FN quantization in
    the epilogue and publishes `(out_fp8, out_fp8_scale)` to `tp8_fastpath`."""

    def __init__(self, base_bound, *, eps: float, fp8_use_ue8m0: bool) -> None:
        self._base = base_bound
        self.owner = base_bound.owner
        self.finalize = base_bound.finalize
        assert self.owner.parts == 1, "Cluster8Fp8BoundBoundary requires parts == 1"
        mailbox = self.owner.mailboxes[0]
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        self._mailbox_view = mailbox.view
        self._stage_view = mailbox.stage_view
        # base_bound.views = (post_w, branch_c, residual_c, next_w, shared_scale)
        self._views4 = base_bound.views[:4]
        self._consumer = _compile_cluster8_fp8(
            mailbox.tp,
            mailbox.rank,
            self.owner.capacity,
            float(eps),
            self._fp8_use_ue8m0,
            mailbox.tensor.numel(),
        )
        device = mailbox.tensor.device
        cap = self.owner.capacity
        # Static pre-allocated output buffers (zero per-layer allocator calls,
        # 100% CUDA-graph capture safe).
        self._fp8_buf = torch.empty((cap, H), dtype=torch.float8_e4m3fn, device=device)
        self._scale_buf = torch.empty(
            (cap, NUM_FP8_GROUPS), dtype=torch.float32, device=device
        )

    def run(
        self,
        partial: torch.Tensor | None,
        stream: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        m = int(stream.shape[0])
        if partial is not None:
            self.owner.mailboxes[0].publish(self.owner.publisher, partial)
        out_fp8 = self._fp8_buf[:m]
        out_fp8_scale = self._scale_buf[:m]
        self._consumer(
            self._mailbox_view,
            self._stage_view,
            to_cute_dynamic(stream.flatten(), 32, divisibility=H),
            *self._views4,
            to_cute_dynamic(out.flatten(), 16, divisibility=H),
            to_cute_dynamic(out_fp8.view(torch.uint8).flatten(), 16, divisibility=H),
            to_cute_dynamic(out_fp8_scale.flatten(), 16, divisibility=NUM_FP8_GROUPS),
            Int32(m),
            current_cu_stream(),
        )
        set_prequant_fp8(out, out_fp8, out_fp8_scale, self._fp8_use_ue8m0)
