# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from FlashInfer 0.7.3.dev20261030 (Apache-2.0), with the
# synchronization fixes of flashinfer-ai/flashinfer#8081:
# flashinfer/gemm/kernels/dense_bf16_gemm_warp_splitk.py
"""FlashInfer's cp.async-pipelined BF16 GEMM for M <= 32 whose four compute warps hold
split-K partials (warp split-K); the autotune heuristics are dropped for per-shape
tactics chosen by `decode.py` and compiled before capture.

The weight streams through two cp.async loader warps with an L2 evict_first hint
(one tile is issued before the PDL wait), the activations through one or two loader
warps after it; four mma.sync warps each own a K quarter of every stage and reduce
through shared memory. Small output tiles (16 or 32 weight rows) give many CTAs that
co-reside on an SM, which is what keeps a decode projection's weight stream at HBM
speed."""

from __future__ import annotations

import dataclasses
import functools
import math

import cuda.bindings.driver as _cuda
import cutlass
import cutlass.cute as cute
import torch as _torch
from cutlass import Int32 as _Int32
from cutlass import Uint32 as _Uint32
from cutlass import const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cute import experimental as cute_ext
from cutlass.cute.nvgpu import warp
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.experimental import primitives as prims

from ..common.primitives import asm as _asm
from .warp_splitk import _cp_async_wait_all

_MMA_SHAPE = (16, 8, 16)
_COMPUTE_WARPS = 4
_A_LOADER_WARPS = 2
_A_LOADER_THREADS = _A_LOADER_WARPS * 32
_MAX_M = 32
# Ring depth cap: cold-read bandwidth saturates around 12 stages (96 KB in
# flight), so deeper rings only enlarge the tactic space.
_MAX_STAGES = 16
# The consumer's K loop is fully unrolled; bound the tile count so JIT time and
# code size stay proportionate (64 tiles of 256 elements = K 16384).
_MAX_K_TILES = 64
_SUPPORTED_OUTPUT_TILES = (16, 32)
_SUPPORTED_TOKEN_TILES = (8, 16, 32)
_SUPPORTED_K_TILES = (128, 256, 512)  # 512: the KDA TP32 in-proj (decode.warp_tactic)
_SUPPORTED_B_LOADER_WARPS = (1, 2)
_SMEM_CAPACITY = cutlass.utils.get_smem_capacity_in_bytes("sm_100")
# Per-SM shared memory is the per-CTA maximum plus the 1 KB the driver reserves
# for every resident CTA; residency estimates must include that reservation.
_CTA_RESERVED_SMEM = 1024
_SM_SMEM_BYTES = _SMEM_CAPACITY + _CTA_RESERVED_SMEM
_MAILBOX_GROUP_VALUES = 32
_MAILBOX_PADDED_GROUP_VALUES = 34


# Pad each mailbox group by two FP32 words to reduce bank conflicts.
def _partial_offset(feature, token, token_tile: int):
    group_rows = _MAILBOX_GROUP_VALUES // token_tile
    return (
        (feature % group_rows) * token_tile
        + (feature // group_rows) * _MAILBOX_PADDED_GROUP_VALUES
        + token
    )


def _a_fragment_offset(lane, compute_warp, m_iter, phase, k_tile):
    """Element offset of one lane's A `ldmatrix.x4` address within a stage."""
    linear = lane % 16 + (lane // 16) * 128 + phase * 256
    row = linear % _MMA_SHAPE[0] + m_iter * _MMA_SHAPE[0]
    col = linear // _MMA_SHAPE[0] + compute_warp * (k_tile // _COMPUTE_WARPS)
    return row * k_tile + (col ^ ((row % 8) * 8))


def _b_pair_offset(
    lane, compute_warp, n_iter, pair, token_tile, k_tile, compact12=False
):
    """Element offset of one lane's B `ldmatrix.x4` address within a stage."""
    b_atom = lane % 8 + ((lane % 32) // 8) * (token_tile * 8)
    linear = b_atom + pair * 2 * token_tile * 16 + n_iter * 8
    row = linear % token_tile
    if compact12 and n_iter == 1:
        # The last four MMA outputs are discarded. Reuse in-bounds rows
        # 8..11 for those lanes instead of reading beyond the compact stage.
        row = (row & 3) + 8
    col = linear // token_tile + compute_warp * (k_tile // _COMPUTE_WARPS)
    return row * k_tile + (col ^ ((row % 8) * 8))


@dsl_user_op
def _ldmatrix_x4(smem, offset, *, loc=None, ip=None):
    """`ldmatrix.x4` of the 16-bit fragment `offset` elements into `smem`."""
    return prims.ldmatrix(
        smem.iterator.raw_ptr() + offset,
        num=4,
        layout=prims.MMALayout.ROW,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _send_pair(ptr, value, lane, *, loc=None, ip=None):
    # All 32 lanes of one reduce warp execute the same instruction.
    llvm.inline_asm(
        None,
        [x.ir_value(loc=loc, ip=ip) for x in (ptr, value, lane)],
        r"""
    {
      .reg .pred p;
      .reg .b16 h;
      .reg .b32 lo, hi, tmp;
      cvt.rn.bf16.f32 h, $1;
      cvt.u32.u16 lo, h;
      setp.eq.u32 p, lo, 0x8000;
      selp.b32 lo, 0, lo, p;
      shfl.sync.bfly.b32 hi, lo, 1, 31, 0xffffffff;
      shl.b32 hi, hi, 16;
      or.b32 tmp, hi, lo;
      and.b32 hi, $2, 1;
      setp.eq.u32 p, hi, 0;
      @p multimem.st.relaxed.sys.global.b32 [$0], tmp;
    }
    """,
        "l,f,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _l2_policy_evict_first(*, loc=None, ip=None):
    """64-bit L2 evict_first policy (fraction 1.0).

    Must stay a runtime `createpolicy`: ptxas 13.0 miscompiles the equivalent
    constant.
    """
    return cutlass.Int64(
        llvm.inline_asm(
            cutlass.Int64.mlir_type,
            [],
            "createpolicy.fractional.L2::evict_first.b64 $0, 1.0;",
            "=l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def _cp_async_16_with_policy(dst, src, policy, *, loc=None, ip=None):
    """16-byte cp.async.cg global->shared carrying an L2 cache-policy hint."""
    llvm.inline_asm(
        None,
        [
            dst.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            src.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip),
            policy.ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::cache_hint [$0], [$1], 16, $2;",
        "r,l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )


@dsl_user_op
def _issue_weight_tile(
    smem,
    weight,
    tidx,
    output_tile_idx,
    k_tile,
    stage,
    policy,
    output_tile,
    k_tile_size,
    with_policy,
    *,
    loc=None,
    ip=None,
):
    """Issue one A-loader thread's cp.async copies for weight K tile `k_tile`.

    Plain Python control flow only: this helper is not preprocessed by the DSL.
    `with_policy` selects the `.L2::cache_hint` form; the pre-barrier
    prologue tile must use the plain form because ptxas 13.0 miscompiles the
    hinted copy in that position.
    """
    copy_count = output_tile * k_tile_size // (8 * _A_LOADER_THREADS)
    for copy_idx in range(copy_count):
        linear = tidx * 8 + copy_idx * _A_LOADER_THREADS * 8
        row = linear // k_tile_size
        col = linear % k_tile_size
        dst_offset = (
            stage * output_tile * k_tile_size
            + row * k_tile_size
            + (col ^ ((row % 8) * 8))
        )
        src_offset = weight.layout(
            (
                output_tile_idx + row,  # physical row offset, not a tile number
                k_tile * k_tile_size + col,
            )
        )
        if with_policy:
            # CuTe pointers: ``toint()`` yields the 32-bit shared address for
            # SMEM and the 64-bit global address for GMEM, as the PTX expects.
            _cp_async_16_with_policy(
                smem.iterator + dst_offset,
                weight.iterator + src_offset,
                policy,
                loc=loc,
                ip=ip,
            )
        else:
            prims.cp_async_shared_global(
                smem.iterator.raw_ptr() + dst_offset,
                weight.iterator.raw_ptr() + src_offset,
                16,
                "cg",
                loc=loc,
                ip=ip,
            )


@dsl_user_op
def _issue_packed(
    smem,
    weight,
    tidx,
    source,
    stage,
    policy,
    with_policy,
    start,
    stop,
    *,
    loc=None,
    ip=None,
):
    for pair in range(start, stop):
        linear = tidx * 8 + pair * 512
        dst_offset = stage * 4096 + linear
        src_offset = source + linear
        if with_policy:
            # CuTe pointers: ``toint()`` yields the 32-bit shared address for
            # SMEM and the 64-bit global address for GMEM, as the PTX expects.
            _cp_async_16_with_policy(
                smem.iterator + dst_offset,
                weight.iterator + src_offset,
                policy,
                loc=loc,
                ip=ip,
            )
        else:
            prims.cp_async_shared_global(
                smem.iterator.raw_ptr() + dst_offset,
                weight.iterator.raw_ptr() + src_offset,
                16,
                "cg",
                loc=loc,
                ip=ip,
            )


_UNPACK_PTX = r"""{
.reg .b32 v<16>;
.reg .b32 hi,p,temp,aux,keep,base13,bits,auxmask;
ld.shared.b32 aux, [$17];
ld.shared.v4.b32 {v0, v1, v2, v3}, [$16+0];
ld.shared.v4.b32 {v4, v5, v6, v7}, [$16+2048];
ld.shared.v4.b32 {v8, v9, v10, v11}, [$16+4096];
mov.b32 keep, 0x8f8f8f8f;
mov.b32 base13, 0x30303030;
mov.b32 bits, 0x07070707;
mov.b32 auxmask, 0x88888888;
lop3.b32 hi, v8, keep, base13, 0xea;
prmt.b32 $0, v0, hi, 0x5140;
prmt.b32 $1, v0, hi, 0x7362;
shr.u32 p, v8, 0x4;
lop3.b32 p, p, bits, base13, 0xea;
lop3.b32 p, aux, auxmask, p, 0xea;
prmt.b32 $8, v4, p, 0x5140;
prmt.b32 $9, v4, p, 0x7362;
lop3.b32 hi, v9, keep, base13, 0xea;
prmt.b32 $2, v1, hi, 0x5140;
prmt.b32 $3, v1, hi, 0x7362;
shr.u32 p, v9, 0x4;
lop3.b32 p, p, bits, base13, 0xea;
shl.b32 temp, aux, 0x1;
lop3.b32 p, temp, auxmask, p, 0xea;
prmt.b32 $10, v5, p, 0x5140;
prmt.b32 $11, v5, p, 0x7362;
lop3.b32 hi, v10, keep, base13, 0xea;
prmt.b32 $4, v2, hi, 0x5140;
prmt.b32 $5, v2, hi, 0x7362;
shr.u32 p, v10, 0x4;
lop3.b32 p, p, bits, base13, 0xea;
shl.b32 temp, aux, 0x2;
lop3.b32 p, temp, auxmask, p, 0xea;
prmt.b32 $12, v6, p, 0x5140;
prmt.b32 $13, v6, p, 0x7362;
lop3.b32 hi, v11, keep, base13, 0xea;
prmt.b32 $6, v3, hi, 0x5140;
prmt.b32 $7, v3, hi, 0x7362;
shr.u32 p, v11, 0x4;
lop3.b32 p, p, bits, base13, 0xea;
shl.b32 temp, aux, 0x3;
lop3.b32 p, temp, auxmask, p, 0xea;
prmt.b32 $14, v7, p, 0x5140;
prmt.b32 $15, v7, p, 0x7362;
}"""


@dsl_user_op
def _read_packed(smem, start, warp_id, lane, *, loc=None, ip=None):
    def address(offset):
        return (smem.iterator + offset).toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)

    args = [address(start + warp_id * 256 + lane * 8)]
    args.append(address(start + 3072 + warp_id * 64 + lane * 2))
    dtype = cutlass.Int32.mlir_type
    result = llvm.inline_asm(
        llvm.StructType.get_literal([dtype] * 16),
        args,
        _UNPACK_PTX,
        "=r," * 16 + "r," * len(args) + "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
    )
    return (
        tuple(
            tuple(
                cutlass.Int32(llvm.extractvalue(dtype, result, [4 * q + i]))
                for i in range(4)
            )
            for q in range(4)
        ),
    )


def _stage_mma_sets(
    sA,
    sB,
    a_base,
    b_base,
    a_offsets,
    b_offsets,
    accx,
    acc_regs,
    k_phases,
    m_iters,
    n_iters,
    acc_sets,
):
    """One stage's ldmatrix + mma.sync with phase p accumulating into set p % acc_sets
    (independent dependency chains; plain Python loops, unrolled at trace time)."""
    a_registers = tuple(
        tuple(_ldmatrix_x4(sA, a_base + a_offsets[m][p]) for p in range(k_phases))
        for m in range(m_iters)
    )
    b_registers = tuple(
        tuple(_ldmatrix_x4(sB, b_base + b_offsets[n][q]) for q in range(k_phases // 2))
        for n in range(n_iters)
    )
    for phase in range(k_phases):
        base_set = (phase % acc_sets) * acc_regs
        for n_iter in range(n_iters):
            packed_b = b_registers[n_iter][phase // 2]
            b_offset = (phase % 2) * 2
            for m_iter in range(m_iters):
                acc_base = base_set + (m_iter * n_iters + n_iter) * 4
                result = prims.mma_sync(
                    llvm.StructType.get_literal([cutlass.Float32.mlir_type] * 4),
                    shape=_MMA_SHAPE,
                    layout_a=prims.MMALayout.ROW,
                    layout_b=prims.MMALayout.COL,
                    operand_a=[
                        a_registers[m_iter][phase][i].ir_value() for i in range(4)
                    ],
                    operand_b=[packed_b[b_offset + i].ir_value() for i in range(2)],
                    operand_c=[accx[acc_base + i].ir_value() for i in range(4)],
                    multiplicand_a_ptx_type=prims.MMAType.BF16,
                    multiplicand_b_ptx_type=prims.MMAType.BF16,
                )
                for i in range(4):
                    accx[acc_base + i] = cutlass.Float32(
                        llvm.extractvalue(cutlass.Float32.mlir_type, result, [i])
                    )


@_asm(_Uint32)
def _mapa_shared(pointer, peer):
    """Peer CTA's shared::cluster address of a local shared pointer."""
    return "mapa.shared::cluster.u32 $0, $1, $2;", "=r,r,r", (pointer, _Int32(peer))


@_asm()
def _st_async_f32(dst, value, barrier):
    """Issue one 4-byte st.async to the peer using the mapped barrier."""
    code = "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [$0], $1, [$2];"
    return (
        code,
        "r,f,r,~{memory}",
        (_Uint32(dst), cutlass.Float32(value), _Uint32(barrier)),
    )


@dataclasses.dataclass(frozen=True, slots=True)
class WarpSplitKTactic:
    output_tile: int
    token_tile: int
    k_tile: int
    stages: int
    b_loader_warps: int
    compact12: bool = False


def _align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def _smem_bytes(tactic: WarpSplitKTactic) -> int:
    cursor = tactic.output_tile * tactic.k_tile * 2 * tactic.stages
    cursor = _align_up(cursor, 1024)
    rows = 12 if tactic.compact12 else tactic.token_tile
    cursor += rows * tactic.k_tile * 2 * tactic.stages
    cursor = _align_up(cursor, 16)
    partial_stride = (
        tactic.output_tile * tactic.token_tile // _MAILBOX_GROUP_VALUES
    ) * _MAILBOX_PADDED_GROUP_VALUES
    cursor += _COMPUTE_WARPS * partial_stride * 4
    cursor = _align_up(cursor, 8)
    cursor += tactic.stages * 8
    cursor = _align_up(cursor, 8)
    return cursor + tactic.stages * 8


def _make_smem_layout(dtype, rows: int, cols: int, stages: int):
    copy_elems = 128 // dtype.width
    major_size = min(cols, 128 * 8 // dtype.width)
    outer = cute.tile_to_shape(
        cute.make_layout((8, major_size), stride=(major_size, 1)),
        (rows, cols, stages),
        (0, 1, 2),
    )
    return cute.make_composed_layout(
        cute.make_swizzle(
            min(int(math.log2(major_size // copy_elems)), 3),
            4,
            int(math.log2(copy_elems)),
        ),
        0,
        outer,
    )


class MoonWarpSplitKKernel:
    def __init__(
        self,
        tactic: WarpSplitKTactic,
        use_pdl: bool,
        has_bias: bool,
        variant: int = 0,
        *,
        draft_publish: int = 0,
    ) -> None:
        # Only the exact single-accumulator PDL path is allowed.
        if (
            not use_pdl
            or has_bias
            or variant
            or draft_publish
            or tactic != WarpSplitKTactic(16, 16, 256, 5, 2, True)
        ):
            raise ValueError("Unsupported packed KDA projection tactic")
        self.draft_publish = draft_publish
        if draft_publish and (
            draft_publish not in (10, 15)
            or variant
            or has_bias
            or not use_pdl
            or tactic.output_tile != 32
            or tactic.token_tile != 16
        ):
            raise ValueError("TP8 draft publication requires a 32x16 PDL projection")
        self.variant = variant
        self.acc_sets = 2 if variant == 3 else 4 if variant == 4 else 1
        # The guarded tactic always owns an entire output group.
        self.deal_ctas = {5: 152, 6: 304, 7: 456, 8: 608}.get(variant, 0)
        # There is no cross-CTA reduction on this path.
        self.ksplit = {9: 4, 10: 2, 11: 8}.get(variant, 1)
        assert self.ksplit == 1 or not has_bias
        self.output_tile = tactic.output_tile
        self.token_tile = tactic.token_tile
        self.compact12 = tactic.compact12
        self.activation_rows = 12 if tactic.compact12 else tactic.token_tile
        self.k_tile = tactic.k_tile
        self.stages = tactic.stages
        self.b_loader_warps = tactic.b_loader_warps
        self.compute_warp_base = _A_LOADER_WARPS + self.b_loader_warps
        self.threads = (self.compute_warp_base + _COMPUTE_WARPS) * 32
        self.load_threads = self.compute_warp_base * 32
        self.use_pdl = use_pdl
        self.has_bias = has_bias
        self.smem_bytes = _smem_bytes(tactic)
        if self.ksplit > 1:  # mailbox (FP32 partials of the non-leaders) + its mbarrier
            vals = tactic.output_tile * tactic.token_tile
            self.smem_bytes = (
                _align_up(self.smem_bytes, 16) + (self.ksplit - 1) * vals * 4
            )
            self.smem_bytes = _align_up(self.smem_bytes, 8) + 8

    @cute.experimental.jit
    def __call__(self, weight, activation, bias, output, stream: _cuda.CUstream):
        sA_layout = _make_smem_layout(
            weight.element_type, self.output_tile, self.k_tile, self.stages
        )
        # Only raw pointers are used for B. Three 8x128 allocation units
        # hold a 12x256 stage while retaining the eight-row layout atom.
        if const_expr(self.compact12):
            sB_layout = _make_smem_layout(
                activation.element_type, 8, 128, self.stages * 3
            )
        else:
            sB_layout = _make_smem_layout(
                activation.element_type, self.token_tile, self.k_tile, self.stages
            )
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(weight.element_type, cutlass.Float32, _MMA_SHAPE),
            cute.make_layout((1, 1, _COMPUTE_WARPS)),
            permutation_mnk=(self.output_tile, self.token_tile, self.k_tile),
        )
        self.kernel(
            weight, activation, bias, output, sA_layout, sB_layout, tiled_mma
        ).launch(
            grid=(
                self.deal_ctas
                if const_expr(self.deal_ctas)
                else cute.ceil_div(weight.shape[0], self.output_tile) * self.ksplit,
                cute.ceil_div(activation.shape[0], self.token_tile),
                1,
            ),
            block=(self.threads, 1, 1),
            **({"cluster": (self.ksplit, 1, 1)} if self.ksplit > 1 else {}),
            smem=cute.Int64(self.smem_bytes),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.experimental.kernel
    def kernel(
        self,
        weight: cute.Tensor,
        activation: cute.Tensor,
        bias: cutlass.Int32,  # runtime packed CTA count. Has_bias is disabled.
        output: cute.Tensor,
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
        bar_full = bar_full_arr.iterator
        bar_empty = bar_empty_arr.iterator
        mail_count = (self.ksplit - 1) * values_per_lane * cute.arch.WARP_SIZE
        mail, mail_bar = None, None
        if const_expr(self.ksplit > 1):
            mail = cute_ext.allocate(
                cutlass.Float32,
                cute.AddressSpace.smem,
                cute.make_layout(mail_count),
                alignment=16,
            )
            mail_bar_arr = cute_ext.allocate(
                cutlass.Int64,
                cute.AddressSpace.smem,
                cute.make_layout(1),
                alignment=8,
            )
            mail_bar = mail_bar_arr.iterator

        k_tile_count = cute.size(weight, mode=[1]) // self.k_tile
        k_tiles_full = k_tile_count
        split, k0 = 0, 0  # Python ints: the served kernel (ksplit 1) traces unchanged
        if const_expr(self.ksplit > 1):
            split = output_tile_idx % self.ksplit
            output_tile_idx = output_tile_idx // self.ksplit
            k_tile_count = k_tile_count // self.ksplit
            k0 = split * k_tile_count
        unit0 = cutlass.Int32(0)
        units = 0
        if const_expr(self.deal_ctas):
            units = (cute.size(weight, mode=[0]) // self.output_tile) * k_tiles_full
            k_tile_count = -(-units // self.deal_ctas)
            unit0 = (output_tile_idx * (units - k_tile_count)) // (self.deal_ctas - 1)
            output_tile_idx = (unit0 + k_tile_count - 1) // k_tiles_full

        packed_base = output_tile_idx * (28 * 3328)
        if warp_idx < _A_LOADER_WARPS:
            # Tile 0 has no mbarrier dependency: issue it before the init handshake
            # so its DRAM latency overlaps init and the CTA barrier.
            first_tile, first_k = output_tile_idx, cutlass.Int32(k0)
            if const_expr(self.deal_ctas):
                first_tile = unit0 // k_tiles_full
                first_k = unit0 - first_tile * k_tiles_full
            if output_tile_idx < bias:
                _issue_packed(
                    sA, weight, tidx, packed_base, 0, cutlass.Int64(0), False, 0, 6
                )
                if warp_idx == 0:
                    _issue_packed(
                        sA, weight, tidx, packed_base, 0, cutlass.Int64(0), False, 6, 7
                    )
            else:
                _issue_weight_tile(
                    sA,
                    weight,
                    tidx,
                    first_tile * 16 - 3 * bias,
                    first_k,
                    0,
                    cutlass.Int64(0),
                    self.output_tile,
                    self.k_tile,
                    False,
                )
        bias_value = cutlass.Float32(0.0)
        output_group = cutlass.Int32(0)
        if warp_idx == self.compute_warp_base:  # noqa: SIM102 (DSL: no dynamic and)
            # The first compute warp is idle here; it initializes the mbarriers so
            # the loader warps are never held behind the init.
            if lane_idx < self.stages:
                cute.arch.mbarrier_init(bar_full + lane_idx, self.load_threads)
                if const_expr(reuse_stages):
                    # Every compute lane releases the stage it read (see the K loop).
                    cute.arch.mbarrier_init(
                        bar_empty + lane_idx, _COMPUTE_WARPS * cute.arch.WARP_SIZE
                    )
            if const_expr(self.ksplit > 1):  # noqa: SIM102
                if lane_idx == 0:
                    cute.arch.mbarrier_init(mail_bar, 1)
        cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if const_expr(self.ksplit > 1):
            if tidx == 0:  # noqa: SIM102
                if split == 0:
                    cute.arch.mbarrier_arrive_and_expect_tx(mail_bar, mail_count * 4)
            cute.arch.cluster_arrive_relaxed()

        if warp_idx < _A_LOADER_WARPS:
            # Weights stream through L2 evict_first so the activation rows every
            # CTA re-reads stay resident. Only tile 0's arrive may follow the init.
            weight_policy = _l2_policy_evict_first()
            empty_phase = cutlass.Int32(1)
            prims.cp_async_mbarrier_arrive(bar_full.llvm_ptr, noinc=True)
            if output_tile_idx < bias:
                for k_tile in cutlass.range(1, k_tile_count, unroll=1):
                    stage = k_tile % self.stages
                    if const_expr(reuse_stages):
                        cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                    unit_tile, unit_k = output_tile_idx, k0 + k_tile
                    if const_expr(self.deal_ctas):
                        unit = unit0 + k_tile
                        unit_tile = unit // k_tiles_full
                        unit_k = unit - unit_tile * k_tiles_full
                    if const_expr(self.variant != 1):
                        _issue_packed(
                            sA,
                            weight,
                            tidx,
                            packed_base + unit_k * 3328,
                            stage,
                            weight_policy,
                            True,
                            0,
                            6,
                        )
                        if warp_idx == 0:
                            _issue_packed(
                                sA,
                                weight,
                                tidx,
                                packed_base + unit_k * 3328,
                                stage,
                                weight_policy,
                                True,
                                6,
                                7,
                            )
                    prims.cp_async_mbarrier_arrive(
                        (bar_full + stage).llvm_ptr, noinc=True
                    )
                    if stage == self.stages - 1:
                        empty_phase = empty_phase ^ 1
            else:
                for k_tile in cutlass.range(1, k_tile_count, unroll=1):
                    stage = k_tile % self.stages
                    if const_expr(reuse_stages):
                        cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                    unit_tile, unit_k = output_tile_idx, k0 + k_tile
                    if const_expr(self.deal_ctas):
                        unit = unit0 + k_tile
                        unit_tile = unit // k_tiles_full
                        unit_k = unit - unit_tile * k_tiles_full
                    if const_expr(self.variant != 1):
                        _issue_weight_tile(
                            sA,
                            weight,
                            tidx,
                            unit_tile * 16 - 3 * bias,
                            unit_k,
                            stage,
                            weight_policy,
                            self.output_tile,
                            self.k_tile,
                            True,
                        )
                    prims.cp_async_mbarrier_arrive(
                        (bar_full + stage).llvm_ptr, noinc=True
                    )
                    if stage == self.stages - 1:
                        empty_phase = empty_phase ^ 1
            _cp_async_wait_all()
        elif warp_idx < self.compute_warp_base:
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            b_loader_threads = self.b_loader_warps * 32
            local_tid = tidx - _A_LOADER_WARPS * 32
            copy_count = self.activation_rows * self.k_tile // (8 * b_loader_threads)
            empty_phase = cutlass.Int32(1)
            for k_tile in cutlass.range(k_tile_count, unroll=1):
                stage = k_tile % self.stages
                if const_expr(reuse_stages):
                    cute.arch.mbarrier_wait(bar_empty + stage, empty_phase)
                # For TP8 k5 B2, let the KDA core launch before the last
                # activation loads. The consumer still waits for completion.
                if const_expr(self.use_pdl and self.compact12 and self.variant == 0):  # noqa: SIM102
                    if k_tile == 23:
                        cute.arch.griddepcontrol_launch_dependents()
                x_k = k0 + k_tile
                if const_expr(self.deal_ctas):
                    x_unit = unit0 + k_tile
                    x_k = x_unit - (x_unit // k_tiles_full) * k_tiles_full
                for copy_idx in cutlass.range_constexpr(copy_count):
                    linear = local_tid * 8 + copy_idx * b_loader_threads * 8
                    row = linear // self.k_tile
                    col = linear % self.k_tile
                    global_row = token_tile_idx * self.token_tile + row
                    # Out-of-range token rows are discarded by the output predicate.
                    if const_expr(self.compact12):
                        active = True
                    else:
                        active = global_row < cute.size(activation, mode=[0])
                    if active:
                        dst = (
                            sB.iterator.raw_ptr()
                            + stage * self.activation_rows * self.k_tile
                            + row * self.k_tile
                            + (col ^ ((row % 8) * 8))
                        )
                        src = activation.iterator.raw_ptr() + activation.layout(
                            (
                                global_row,
                                x_k * self.k_tile + col,
                            )
                        )
                        prims.cp_async_shared_global(dst, src, 16, "cg")
                prims.cp_async_mbarrier_arrive((bar_full + stage).llvm_ptr, noinc=True)
                if stage == self.stages - 1:
                    empty_phase = empty_phase ^ 1
            if const_expr(self.use_pdl and not (self.compact12 and self.variant == 0)):
                # This grid-level hint is idempotent across B-loader warps.
                cute.arch.griddepcontrol_launch_dependents()
            _cp_async_wait_all()
        else:
            if const_expr(self.has_bias):
                # Each reduce lane owns one output feature (32 % output_tile == 0).
                # Issue the load here, after the CTA barrier: waiting on the first
                # full stage hides its latency, whereas a load before the barrier
                # would hold the loader warps behind a cold DRAM read.
                bias_value = bias[
                    output_tile_idx * self.output_tile + lane_idx % self.output_tile
                ].to(cutlass.Float32)
            # Integer −196…196 fits BF16 exactly. No change to activation or reduction
            # order.
            if warp_idx == self.compute_warp_base:
                output_group = (
                    weight[6288 - 3 * bias, output_tile_idx]
                    .to(cutlass.Float32)
                    .to(cutlass.Int32)
                    + 196
                )
            mma_tid = tidx - self.compute_warp_base * cute.arch.WARP_SIZE
            compute_warp = warp_idx - self.compute_warp_base
            thr_mma = tiled_mma.get_slice(mma_tid)
            acc = cute.make_rmem_tensor(
                thr_mma.partition_shape_C((self.output_tile, self.token_tile)),
                cutlass.Float32,
            )
            acc.fill(0.0)
            acc_regs = cute.size(acc)
            accx = cute.make_rmem_tensor(
                cute.make_layout(acc_regs * self.acc_sets), cutlass.Float32
            )
            accx.fill(0.0)
            k_phases = self.k_tile // (_COMPUTE_WARPS * _MMA_SHAPE[2])
            m_iters = self.output_tile // _MMA_SHAPE[0]
            n_iters = self.token_tile // _MMA_SHAPE[1]
            # Fragment addresses are loop-invariant per lane apart from the stage
            # base; hoist them so the K loop issues ldmatrix from one add each.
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
                        self.compact12,
                    )
                    for pair in range(k_phases // 2)
                )
                for n_iter in range(n_iters)
            )
            a_stage_elems = self.output_tile * self.k_tile
            b_stage_elems = self.activation_rows * self.k_tile
            if output_tile_idx < bias:
                full_phase = cutlass.Int32(0)
                # The K-tile count is static: unrolling fully folds `stage`, barrier
                # addresses and phases to constants, so every ldmatrix is
                # `[R_lane + imm]` (a rolled loop costs 3-16% on K=7168).
                for k_tile in cutlass.range(k_tile_count, unroll_full=True):
                    stage = k_tile % self.stages
                    cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                    a_base = stage * a_stage_elems
                    b_base = stage * b_stage_elems
                    if const_expr(self.variant == 0):
                        a_registers = _read_packed(sA, a_base, compute_warp, lane_idx)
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
                                            packed_b[b_offset + i].ir_value()
                                            for i in range(2)
                                        ],
                                        operand_c=[
                                            acc[acc_base + i].ir_value()
                                            for i in range(4)
                                        ],
                                        multiplicand_a_ptx_type=prims.MMAType.BF16,
                                        multiplicand_b_ptx_type=prims.MMAType.BF16,
                                    )
                                    for i in cutlass.range_constexpr(4):
                                        acc[acc_base + i] = cutlass.Float32(
                                            llvm.extractvalue(
                                                cutlass.Float32.mlir_type,
                                                result,
                                                [i],
                                            )
                                        )
                    if const_expr(self.variant >= 3):
                        _stage_mma_sets(
                            sA,
                            sB,
                            a_base,
                            b_base,
                            a_offsets,
                            b_offsets,
                            accx,
                            acc_regs,
                            k_phases,
                            m_iters,
                            n_iters,
                            self.acc_sets,
                        )
                    if const_expr(reuse_stages):
                        # Every lane arrives: an arrive orders only its own thread's
                        # ldmatrix reads before the loaders' next cp.async into the
                        # stage.
                        cute.arch.mbarrier_arrive(bar_empty + stage)
                    if stage == self.stages - 1:
                        full_phase = full_phase ^ 1
            else:
                full_phase = cutlass.Int32(0)
                # The K-tile count is static: unrolling fully folds `stage`, barrier
                # addresses and phases to constants, so every ldmatrix is
                # `[R_lane + imm]` (a rolled loop costs 3-16% on K=7168).
                for k_tile in cutlass.range(k_tile_count, unroll_full=True):
                    stage = k_tile % self.stages
                    cute.arch.mbarrier_wait(bar_full + stage, full_phase)
                    a_base = stage * a_stage_elems
                    b_base = stage * b_stage_elems
                    if const_expr(self.variant == 0):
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
                                            packed_b[b_offset + i].ir_value()
                                            for i in range(2)
                                        ],
                                        operand_c=[
                                            acc[acc_base + i].ir_value()
                                            for i in range(4)
                                        ],
                                        multiplicand_a_ptx_type=prims.MMAType.BF16,
                                        multiplicand_b_ptx_type=prims.MMAType.BF16,
                                    )
                                    for i in cutlass.range_constexpr(4):
                                        acc[acc_base + i] = cutlass.Float32(
                                            llvm.extractvalue(
                                                cutlass.Float32.mlir_type,
                                                result,
                                                [i],
                                            )
                                        )
                    if const_expr(self.variant >= 3):
                        _stage_mma_sets(
                            sA,
                            sB,
                            a_base,
                            b_base,
                            a_offsets,
                            b_offsets,
                            accx,
                            acc_regs,
                            k_phases,
                            m_iters,
                            n_iters,
                            self.acc_sets,
                        )
                    if const_expr(reuse_stages):
                        # Every lane arrives: an arrive orders only its own thread's
                        # ldmatrix reads before the loaders' next cp.async into the
                        # stage.
                        cute.arch.mbarrier_arrive(bar_empty + stage)
                    if stage == self.stages - 1:
                        full_phase = full_phase ^ 1
            if const_expr(self.variant >= 3):
                for i in cutlass.range_constexpr(acc_regs):
                    total_i = accx[i]
                    for a_set in cutlass.range_constexpr(1, self.acc_sets):
                        total_i = total_i + accx[a_set * acc_regs + i]
                    acc[i] = total_i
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
            prims.barrier_cta_sync(1, thread_count=_COMPUTE_WARPS * 32)

        if warp_idx == self.compute_warp_base:  # noqa: SIM102 (DSL: no dynamic and)
            final_acc = cute.make_rmem_tensor(
                cute.make_layout(values_per_lane), cutlass.Float32
            )
            for value in cutlass.range_constexpr(values_per_lane):
                linear = value * cute.arch.WARP_SIZE + lane_idx
                feature = linear % self.output_tile
                token = linear // self.output_tile
                total = cutlass.Float32(0)
                for peer in cutlass.range_constexpr(_COMPUTE_WARPS):
                    total = (
                        total
                        + partials[
                            peer * partial_stride
                            + _partial_offset(feature, token, self.token_tile)
                        ]
                    )
                if const_expr(self.has_bias):
                    total = total + bias_value
                final_acc[value] = total

            if const_expr(self.ksplit > 1):
                cute.arch.cluster_wait()  # the leader's mailbox barrier is armed
                if split != 0:
                    dst_bar = _mapa_shared(mail_bar, 0)
                    for value in cutlass.range_constexpr(values_per_lane):
                        linear = value * cute.arch.WARP_SIZE + lane_idx
                        dst = _mapa_shared(
                            mail.iterator
                            + (split - 1) * values_per_lane * cute.arch.WARP_SIZE
                            + linear,
                            0,
                        )
                        _st_async_f32(dst, final_acc[value], dst_bar)
                else:
                    cute.arch.mbarrier_wait(mail_bar, 0)
                    for value in cutlass.range_constexpr(values_per_lane):
                        linear = value * cute.arch.WARP_SIZE + lane_idx
                        total = final_acc[value]
                        for peer in cutlass.range_constexpr(1, self.ksplit):
                            total = (
                                total
                                + mail[
                                    (peer - 1) * values_per_lane * cute.arch.WARP_SIZE
                                    + linear
                                ]
                            )
                        final_acc[value] = total

            if const_expr(self.use_pdl):
                # Only the B loaders waited, and their asynchronous mbarrier arrives do
                # not order this warp's stores after the prerequisite grids.
                cute.arch.griddepcontrol_wait()
            if const_expr(self.draft_publish != 0):
                # One 16-row tile. The unused bias arg holds our source rank's MC
                # address. The paired receiver writes the new residual.
                slot = bias[0]
                for token in cutlass.range_constexpr(self.draft_publish):
                    byte = (token * 8 * 7168 + output_tile_idx * 32 + lane_idx) * 2
                    _send_pair(
                        slot + byte.to(cutlass.Int64), final_acc[token], lane_idx
                    )
            else:
                output_base = output_group * self.output_tile
                token_base = token_tile_idx * self.token_tile
                for value in cutlass.range_constexpr(values_per_lane):
                    linear = value * cute.arch.WARP_SIZE + lane_idx
                    feature = linear % self.output_tile
                    token = linear // self.output_tile
                    store = token_base + token < cute.size(output, mode=[0])
                    if const_expr(self.ksplit > 1):
                        store = store & (split == 0)
                    if store:
                        output[token_base + token, output_base + feature] = final_acc[
                            value
                        ].to(output.element_type)


def _view(tensor, *, dynamic_m=False):
    view = from_dlpack(tensor.detach(), assumed_align=32)
    if dynamic_m:
        # Only M varies; the row stride and N/K extents stay static.
        view = view.mark_compact_shape_dynamic(
            mode=0, stride_order=(0, 1), divisibility=1
        )
    return view


def check_tactic(tactic: WarpSplitKTactic, n: int, k: int) -> None:
    if tactic.compact12 and (
        (n, k) != (6288, 7168) or tactic != WarpSplitKTactic(16, 16, 256, 5, 2, True)
    ):
        raise ValueError("compact activation ring requires the TP8 KDA tactic")
    if tactic.output_tile not in _SUPPORTED_OUTPUT_TILES or n % tactic.output_tile:
        raise ValueError(f"output_tile {tactic.output_tile} for N={n}")
    if tactic.token_tile not in _SUPPORTED_TOKEN_TILES:
        raise ValueError(f"unsupported token_tile={tactic.token_tile}")
    if tactic.k_tile not in _SUPPORTED_K_TILES or k % tactic.k_tile:
        raise ValueError(f"k_tile {tactic.k_tile} for K={k}")
    tiles = k // tactic.k_tile
    if tiles > _MAX_K_TILES or (tactic.k_tile == 256 and tiles == 2):
        raise ValueError(f"K={k} in tiles of {tactic.k_tile}")
    if not (1 if tiles <= 1 else 2) <= tactic.stages <= min(_MAX_STAGES, tiles):
        raise ValueError(f"invalid stages={tactic.stages}")
    if tactic.b_loader_warps not in _SUPPORTED_B_LOADER_WARPS:
        raise ValueError(f"unsupported b_loader_warps={tactic.b_loader_warps}")
    if _smem_bytes(tactic) > _SMEM_CAPACITY:
        raise ValueError(f"{tactic} needs {_smem_bytes(tactic)} B of shared memory")


@functools.cache
def _compile(device):
    t = WarpSplitKTactic(16, 16, 256, 5, 2, compact12=True)
    check_tactic(t, 6288, 7168)
    k = MoonWarpSplitKKernel(t, True, False, 0)
    if k.smem_bytes != 76112 or k.threads != 256 or not k.use_pdl:
        raise ValueError("Unexpected KDA launch geometry")
    with _torch.cuda.device(device):

        def empty(m, n):
            return _torch.empty((m, n), device="cuda", dtype=_torch.bfloat16)

        w, x, y = empty(6288, 7168), empty(12, 7168), empty(12, 6288)
        stream = _cuda.CUstream(_torch.cuda.current_stream().cuda_stream)
        return cute_ext.compile(
            k,
            _view(w),
            _view(x, dynamic_m=True),
            cutlass.Int32(389),
            _view(y, dynamic_m=True),
            stream,
        )


class Projection:
    def __init__(self, weight, count):
        if type(count) is not int or not 331 <= count <= 392:
            raise ValueError("Invalid number of compressed groups")
        if (
            weight.shape != (6288, 7168)
            or weight.dtype != _torch.bfloat16
            or weight.stride() != (7168, 1)
            or weight.data_ptr() % 32
            or not weight.is_cuda
        ):
            raise ValueError("Invalid mixed KDA carrier")
        self.weight = weight
        self.count = count
        self.weight_view = _view(weight)
        self.codes = {12: _compile(weight.device.index)}

    def run(self, x, out):
        if (
            x.device != self.weight.device
            or out.device != x.device
            or x.shape != (12, 7168)
            or out.shape != (12, 6288)
            or x.dtype != _torch.bfloat16
            or out.dtype != x.dtype
            or x.stride() != (7168, 1)
            or out.stride() != (6288, 1)
            or x.data_ptr() % 32
            or out.data_ptr() % 32
        ):
            raise ValueError("invalid packed KDA projection operands")
        code = self.codes[12]
        stream = _cuda.CUstream(_torch.cuda.current_stream(x.device).cuda_stream)
        code(
            self.weight_view,
            _view(x, dynamic_m=True),
            cutlass.Int32(self.count),
            _view(out, dynamic_m=True),
            stream,
        )
        return out
