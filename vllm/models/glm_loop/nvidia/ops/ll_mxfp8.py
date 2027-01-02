# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# _Gemm.dma_b_warp and _Gemm.epilog_warp are modified from
# LowLatencyBlockscaledGemmKernel.dma_b_warp and .epilog_warp in FlashInfer
# (flashinfer/gemm/kernels/cute_dsl/low_latency_blockscaled_gemm.py); FlashInfer
# carries the notice below. Modified by the vLLM contributors: the B-load warp
# moves the activation's scale factors itself from the F8_128x4 layout into
# each N tile's 128-row atom, and the split-K epilogue is unrolled (any split,
# only the CTA's own shard reduced and stored).
#
# _PublishingGemm.epilog_warp is modified from
# LowLatencyBlockscaledGemmKernel.epilog_warp in FlashInfer, as DeepSeek-V4.1's
# specialized decode modifies it
# (vllm/models/deepseek_v41/nvidia/specialized_decode/boundary/publishing_gemm.py).
# Modified by the vLLM contributors: the epilogue also stores every output value
# into the Lamport mailbox of the fused all-reduce + RMSNorm boundary on all
# ranks.

# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:

# 1. Redistributions of source code must retain the above copyright notice, this
# list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
# contributors may be used to endorse or promote products derived from
# this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
# DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
# FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
# DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
# SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
# OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

"""GLM-5.4's DeepGEMM-served MXFP8 linears at 1-32 rows (the attention
projections, `enable_projections`, at 1-128) on FlashInfer's low-latency
block-scaled GEMM, optionally publishing into the boundary's Lamport mailbox.

The stock linear quantizes its BF16 input per 128 values (UE8M0 scales,
DeepGEMM's activation recipe) and runs DeepGEMM's FP8 GEMM against E4M3
weights with UE8M0 scales per 1x32. Here `_ActQuantKernel` writes the same
E4M3 codes (or takes the codes a producer already wrote with DeepGEMM's
packed scales) and gives every 32-wide block its 128-group's scale in the
F8_128x4 layout, and FlashInfer's `LowLatencyBlockscaledGemmKernel` (tcgen05
MXFP8 block-scaled MMA, FP32 accumulate) multiplies them with the weight in
place (only its 1x32 scales are re-laid out, n * k / 32 bytes). Every product
of a code pair times its two power-of-two scales is the one DeepGEMM forms;
only the summation order differs.

The GEMM's weight loads are issued before its programmatic grid wait (only
the activation loads wait), so in a PDL chain they overlap the producer; the
quantize kernel lets its dependents launch at entry. Above 8 rows the kernel
is built with activation tiles of 16 to 64 rows, which FlashInfer's runner (8
rows) does not offer, the rows in up to four N tiles (`_Gemm` reads the
activation's scales in the layout producers write, whatever the tiling), and
with any cluster split-K. The tile and tactic per (N, K) and row range are
pinned (`TACTICS`), swept on GB300 in the decode chain.

With the decode option `glm_loop_ll_mxfp8` (`enable_projections`) the
attention's `fused_qkv_a`, `q_b` and the indexer's `wq_b` run here too
(`PROJECTION_TACTICS`), and their producers write the GEMM's operand
themselves (`MX_INPUTS`): the boundary's all-reduce + RMSNorm and the `q_c`
norm emit MXFP8 codes with F8_128x4 scales of every 32-block (as
`mxfp8_e4m3_quantize(..., is_sf_swizzled_layout=True)`), which `mm` takes
as is, so no quantize kernel runs. Power-of-two scales per 32 values give the
codes DeepGEMM's per-128 scales give, except where a value is subnormal in
its 128-group.

`_PublishingGemm` additionally stores every output value, rounded to BF16
with negative zero cleared, into this rank's slot of the mailbox generation
`stage_state[NEXT_STAGE]` on all ranks (`multimem.st`) and sets
`stage_state[ACTIVE_STAGE]`: the work of `AllReduceNorm`'s publish kernel,
whose consumer it then skips (`AllReduceNorm.published`). It reads the stage
after its MMA completed, hence after its grid wait (the activation loads
follow it); the consumer, launched as its dependent, reads the active stage
only after its own grid wait.
"""

from __future__ import annotations

from typing import Any, Optional

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import PipelineUserType, make_pipeline_state
from flashinfer.gemm.kernels.cute_dsl.low_latency_blockscaled_gemm import (
    LowLatencyBlockscaledGemmKernel,
    WorkTileInfo,
)

from vllm.model_executor.utils import refill_derived
from vllm.models.common.ops.moe_tail_fusion.primitives import (
    ACTIVE_STAGE,
    NEXT_STAGE,
    VEC_BF16,
    _asm,
    current_cu_stream,
    f32_to_bf16_bits,
    fragment_has_negative_zero,
    sanitize_negative_zero_u32,
    sanitize_negative_zero_u32x4,
    shuffle_sync_idx_u32,
    stmc_bf16x8,
    to_cute_dynamic_m,
)

from .cutedsl.host import to_cute
from .cutedsl.primitives import (
    float_bits,
    load_words,
    pack_fp8,
    store_words,
    unpack_bf16,
)
from .gemv import GROUP, Publish, _ue8m0_scale

# Per (N, K), (largest rows, activation tile, (cta_k, ab_stages,
# sfb_tmem_stages, split_k)) in increasing rows, from a GB300 sweep at 4, 8,
# 12, 16 and 32 rows in the decode chain (quantize, publishing GEMM, boundary
# all-reduce + RMSNorm; distinct layers' weights, one CUDA graph, cold L2).
# Tuned alone the GEMM prefers other tactics (split-K 1 at 32 rows), slower
# in the chain. A tile below the rows runs several N tiles (`_Gemm`). The
# output does not depend on `cta_k` or the stages; at split-K 1 or 2 not on the
# tile either (above, the tile decides which CTA adds the partials of an
# output, which may change its last bit).
Tactic = tuple[int, int, int, int]
# TP8 o_proj, us per layer of the chain (next best tactic): 4 rows 6.9 (7.1),
# 8 rows 7.1 (7.3), 12 rows 7.9 (8.2), 16 rows 8.2 (split-K 4: 8.4-9.6), 32
# rows 9.8 (split-K 4: 12.9).
O_PROJ_TACTICS: tuple[tuple[int, int, Tactic], ...] = (
    (8, 8, (128, 4, 1, 4)),
    (12, 16, (128, 4, 1, 4)),
    (16, 16, (128, 8, 1, 2)),
    (32, 32, (128, 8, 1, 2)),
)
TACTICS: dict[tuple[int, int], tuple[tuple[int, int, Tactic], ...]] = {
    (6144, 2048): O_PROJ_TACTICS,
}


# The publishing GEMM's own tactics where they differ (rows above the table
# take `TACTICS`): a single wave of split-K 2 CTAs publishes sooner than the
# second wave of split-K 4. Cross-tray TP8, us per o_proj + boundary,
# publishing GEMM with these / with `TACTICS` / plain GEMM + publish kernel:
# 4 rows 6.74 / 7.64 / 7.47, 8 rows 7.76 / 9.66 / 8.01.
PUBLISH_TACTICS: dict[tuple[int, int], tuple[tuple[int, int, Tactic], ...]] = {
    (6144, 2048): ((8, 8, (128, 8, 1, 2)),),
}
# The most rows `prepare_publish` compiles publishing GEMMs for (the boundary
# publishes up to `glm_loop_o_proj_publish_rows`, 8 by default).
PUBLISH_MAX_ROWS = 32


# The attention projections at TP8 (`enable_projections`), per (N, K):
# (largest rows, activation tile, tactic). Up to 32 rows swept on GB300
# (CUPTI, CUDA graph, cold L2) over every tactic that fits at 1, 2, 4, 8, 12,
# 16, 24 and 32 rows, the best re-ranked in a PDL chain of [quantize -> GEMM]
# on 8 distinct weights; per tile the lowest mean chain time over its rows.
# Chain us per call at 4 / 16 / 32 rows, DeepGEMM's quantize + GEMM -> these:
# fused_qkv_a 11.3 / 11.2 / 11.2 -> 7.7 / 8.0 / 8.9, wq_b 8.1 / 8.3 / 8.5 ->
# 5.9 / 6.3 / 6.8, q_b 7.4 / 7.5 / 7.7 -> 5.1 / 5.4 / 6.2.
# At 17-128 rows re-swept (tiles 8-224 in 1-4 N tiles, cta_k 128 / 256, split-K
# 1-8, the most stages that fit) in a chain of the real producer and the GEMM
# over 16 distinct weights (CUDA graph, L2 evicted by reads), the producer-only
# chain subtracted. Us per call at 32 / 48 / 64 / 96 / 128 rows, before (these
# tables to 32 rows on FlashInfer's epilogue, DeepGEMM above) -> these on
# `_Gemm`: fused_qkv_a (after the boundary's all-reduce + RMSNorm) 6.1 / 7.6 /
# 7.7 / 7.8 / 8.2 -> 5.4 / 5.8 / 6.1 / 6.4 / 6.8; wq_b (the q_c norm) 3.8 / 4.7
# / 4.8 / 5.0 / 5.1 -> 3.6 / 3.7 / 3.8 / 4.2 / 4.5; q_b (the same) 3.3 / 4.2 /
# 4.4 / 4.5 / 4.6 -> 2.9 / 2.9 / 3.1 / 3.4 / 3.8; o_proj (W_UV,
# `head_mma.uv_mx` / `uv_dg`) 4.5 / 5.8 / 6.0 / 6.0 / 6.7 -> 3.5 / 4.2 / 5.3 /
# 4.9 / 5.2. Up to 32 rows only changes giving the same bits were taken
# (wq_b's 16-row tile at split-K 1; q_b's 16-row tile at split-K 4, another
# 0.4 us at 32 rows, reorders sums).
# Past 64 rows a range's tile is the least multiple of 8 that holds its rows in
# as many N tiles as the swept tile: the same CTAs, less padding (DFlash K7
# runs 8 B rows). GB200, [quantize -> GEMM] over weights twice the L2, us per
# call, swept tile -> this: o_proj 72 / 80 rows 6.20 / 6.25 -> 5.97 / 6.01,
# 104 / 112 / 120 rows 6.93 / 6.90 / 6.89 -> 6.36 / 6.34 / 6.33;
# fused_qkv_a 72 / 80 rows 7.03 / 7.05 -> 6.79 / 6.87, 104 / 112 rows 7.71 /
# 7.73 -> 7.35 / 7.38; q_b 72 rows 4.29 -> 4.10; wq_b 72 rows 5.09 -> 4.87.
PROJECTION_TACTICS: dict[tuple[int, int], tuple[tuple[int, int, Tactic], ...]] = {
    # fused_qkv_a: q_lora 2048 + kv_lora 512 + rope 64 over the hidden size.
    (2624, 6144): (
        (8, 8, (128, 12, 1, 4)),
        (16, 16, (256, 5, 1, 4)),
        (24, 24, (128, 8, 1, 4)),
        (32, 32, (128, 8, 1, 4)),
        (48, 48, (128, 8, 1, 4)),
        (64, 32, (128, 10, 1, 2)),
        (80, 40, (128, 8, 1, 3)),
        (96, 48, (128, 8, 1, 3)),
        (112, 56, (128, 8, 1, 3)),
        (128, 64, (128, 8, 1, 3)),
    ),
    # The indexer's wq_b (32 heads of 128).
    (4096, 2048): (
        (8, 8, (128, 4, 1, 4)),
        (16, 16, (128, 6, 1, 4)),
        (24, 24, (128, 11, 1, 1)),
        (32, 16, (128, 11, 1, 1)),
        (48, 16, (128, 9, 1, 1)),
        (64, 24, (128, 11, 1, 1)),
        (72, 24, (128, 10, 1, 1)),
        (128, 32, (128, 10, 1, 1)),
    ),
    # q_b (8 heads of 256).
    (2048, 2048): (
        (8, 8, (128, 5, 1, 4)),
        (16, 16, (256, 4, 1, 4)),
        (24, 24, (128, 8, 1, 4)),
        (32, 32, (256, 4, 1, 4)),
        (72, 24, (128, 8, 1, 2)),
        (128, 32, (128, 8, 1, 2)),
    ),
    # o_proj past 32 rows, where its operand comes from W_UV (`head_mma.uv_mx`).
    (6144, 2048): (
        *O_PROJ_TACTICS,
        (48, 16, (256, 5, 1, 1)),
        (64, 24, (128, 11, 1, 1)),
        (80, 40, (128, 7, 1, 1)),
        (96, 48, (128, 7, 1, 1)),
        (120, 40, (128, 7, 1, 1)),
        (128, 48, (128, 7, 1, 1)),
    ),
    # TP4 (o_proj, the shared expert's gate_up and down; its q_b is the
    # (4096, 2048) above). Swept on GB300 at 1, 4, 8, 16 and 32 rows over tiles
    # 8-32, cta_k 128 / 256, 4-12 stages and split-K 1-8, [quantize -> GEMM]
    # on 16 distinct weights (CUDA graph, cold L2); us at 4 / 16 / 32 rows,
    # DeepGEMM's quantize + GEMM -> these: o_proj 9.1 / 9.1 / 10.0 -> 6.2 /
    # 6.3 / 7.0, gate_up 9.2 / 9.2 / 9.3 -> 3.6 / 4.1 / 4.5, down 4.5 / 4.5 /
    # 4.8 -> 3.1 / 3.2 / 3.5.
    (6144, 4096): (
        (8, 8, (128, 12, 1, 2)),
        (16, 16, (128, 10, 1, 2)),
        (32, 32, (128, 10, 1, 2)),
    ),
    (1024, 6144): (
        (8, 8, (128, 8, 1, 8)),
        (16, 16, (128, 8, 1, 8)),
        (32, 32, (128, 8, 1, 8)),
    ),
    (6144, 512): (
        (8, 8, (128, 8, 1, 2)),
        (16, 8, (128, 12, 1, 1)),
        (32, 16, (128, 10, 1, 1)),
    ),
}
# Whether the projections' producers write their input as MXFP8 with
# F8_128x4 scales (`enable_projections`), up to `MX_INPUT_ROWS` rows (every
# projection's table above reaches them).
MX_INPUTS: list[bool] = [False]
MX_INPUT_ROWS = 128
# Rows the plans are dispatched at (`config.max_rows("ll_mxfp8")`); set by
# `enable_projections`, before the plans are built.
DISPATCH_ROWS: list[int] = [1 << 30]


def enable_projections(vllm_config) -> None:
    """With the decode option `glm_loop_ll_mxfp8`, run the attention
    projections of `PROJECTION_TACTICS`' shapes here and have their producers
    write MXFP8 inputs. Before the weights load (the plans are built then)."""
    from vllm.models.glm_loop.nvidia.specialized_decode.config import (
        decode_opt,
        max_rows,
    )

    DISPATCH_ROWS[0] = max_rows(vllm_config, "ll_mxfp8", 1 << 30)
    if decode_opt(vllm_config, "glm_loop_ll_mxfp8"):
        TACTICS.update(PROJECTION_TACTICS)
        MX_INPUTS[0] = True


def scale_bytes(rows: int, k: int) -> int:
    """Bytes of F8_128x4 scales of `rows` rows of `k` MXFP8 values."""
    return (rows + 127) // 128 * 128 * ((k // 32 + 3) // 4 * 4)


def swizzled_weight_scale(scale: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """F8_128x4 UE8M0 bytes of a DeepGEMM-prepared MXFP8 weight's scales.

    `scale` is DeepGEMM's packed layout: int32 [n, k / 128] (any strides),
    byte b of word (r, g) the scale of row r's 32-block 4g + b. F8_128x4 keeps
    the four blocks of a 128-group of a row as one word, word
    `(r // 128, g, r % 32, r % 128 // 32)` of the padded [n / 128, k / 128,
    32, 4] array, so the words move as they are."""
    groups = k // GROUP
    tiles = (n + 127) // 128
    words = torch.zeros(tiles * 128, groups, dtype=torch.int32, device=scale.device)
    words[:n] = scale
    words = words.view(tiles, 4, 32, groups).permute(0, 3, 2, 1).contiguous()
    return words.view(torch.uint8).flatten()


def _ptr(dtype, address: int, align: int):
    return make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align)


class _ActQuantKernel:
    """The low-latency GEMM's MXFP8 operand of an activation, as the stock
    DeepGEMM linear quantizes it: E4M3 codes [rows, k] and F8_128x4 scales
    with each 128-group's UE8M0 scale in its four 32-blocks.

    `bf16_in`: thread unit u quantizes values [16c, 16c + 16) of row u // (k /
    16) (c = u % (k / 16)) with the stock per-128 UE8M0 rule (`gemv`'s
    `_LinearKernel`); 8 consecutive lanes share a group. Else thread u copies
    the packed scale of group u % (k / 128) of row u // (k / 128) that a
    producer wrote with the codes (DeepGEMM's [rows, k / 512] int32 layout).
    Dependents may launch at entry: the GEMM loads its weights meanwhile.
    """

    THREADS = 128

    def __init__(self, k: int, bf16_in: bool):
        assert k % GROUP == 0
        self.k, self.bf16_in = k, bf16_in
        self.per_row = k // 16 if bf16_in else k // GROUP

    @cute.jit
    def __call__(
        self, x: cute.Tensor, x_scale: cute.Tensor, codes: cute.Tensor,
        scales: cute.Tensor, rows: Int32, st: cuda.CUstream,
    ):  # fmt: skip
        ctas = (rows * self.per_row + self.THREADS - 1) // self.THREADS
        self.kernel(x, x_scale, codes, scales, rows).launch(
            grid=(ctas, 1, 1), block=(self.THREADS, 1, 1), stream=st, use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self, x: cute.Tensor, x_scale: cute.Tensor, codes: cute.Tensor,
        scales: cute.Tensor, rows: Int32,
    ):  # fmt: skip
        k, per_row, groups = self.k, self.per_row, self.k // GROUP
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        raw = cta * self.THREADS + tid
        u = cutlass.min(raw, rows * per_row - 1)
        row, c = u // per_row, u % per_row
        group = c // 8 if self.bf16_in else c
        if cutlass.const_expr(self.bf16_in):
            source = x.iterator + Int64(row) * k + c * 16
            words = [
                *load_words(source, count=4, mutable=True),
                *load_words(source + 8, count=4, mutable=True),
            ]
            values = [v for word in words for v in unpack_bf16(word)]
            amax = Float32(0.0)
            for v in values:
                amax = cute.arch.fmax(amax, cute.arch.fmax(v, -v))
            for shift in cutlass.range_constexpr(3):
                amax = cute.arch.fmax(
                    amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift)
                )
            scale, inverse = _ue8m0_scale(amax)
            exponent = Uint32(float_bits(scale)) >> Uint32(23)
            packed = [
                pack_fp8(tuple(values[4 * j + v] * inverse for v in range(4)))
                for j in range(4)
            ]
        else:
            word = Uint32(x_scale[row, group // 4])
            exponent = (word >> Uint32((group % 4) * 8)) & Uint32(0xFF)
        # The group's scale in its four blocks: F8_128x4 word (row // 128,
        # group, row % 32, row % 128 // 32).
        index = Int64(
            (row // 128) * (groups * 128)
            + group * 128
            + (row % 32) * 4
            + (row % 128) // 32
        )
        word = exponent * Uint32(0x01010101)
        if raw < rows * per_row:
            if cutlass.const_expr(self.bf16_in):
                store_words(codes.iterator + Int64(row) * k + c * 16, tuple(packed))
                if c % 8 == 0:
                    store_words(scales.iterator + index, (word,))
            else:
                store_words(scales.iterator + index, (word,))


@dsl_user_op
def _load_volatile_u32_at(address: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [address.ir_value(loc=loc, ip=ip)],
            "ld.volatile.global.u32 $0, [$1];",
            "=r,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _store_shared_b16(address: Int32, bits: Uint32, *, loc=None, ip=None) -> None:
    """The low 16 bits of `bits` to shared memory."""
    _asm(
        None,
        [address.ir_value(loc=loc, ip=ip), bits.ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.u16.u32 h, $1; st.shared.b16 [$0], h; }",
        "r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_shared_u32x4(address: Int32, packed, *, loc=None, ip=None) -> None:
    words = [packed[index].ir_value(loc=loc, ip=ip) for index in range(4)]
    _asm(
        None,
        [address.ir_value(loc=loc, ip=ip), *words],
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_shared_u32x4(address: Int32, *, loc=None, ip=None):
    loaded = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [address.ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return [
        Uint32(llvm.extractvalue(T.i32(), loaded, [i], loc=loc, ip=ip))
        for i in range(4)
    ]


@dsl_user_op
def _store_u32_at(address: Int64, value: Uint32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [address.ir_value(loc=loc, ip=ip), value.ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _load_u32_at(address: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [address.ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _store_shared_u32(address: Int32, word: Uint32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [address.ir_value(loc=loc, ip=ip), word.ir_value(loc=loc, ip=ip)],
        "st.shared.u32 [$0], $1;",
        "r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_proxy_async_shared(*, loc=None, ip=None) -> None:
    """This thread's shared-memory stores, visible to the async proxy (the
    MMA warp's tensor-memory copy of the scale factors)."""
    _asm(
        None,
        [],
        "fence.proxy.async.shared::cta;",
        "",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _store_async_u32(
    address: Int32, word: Uint32, mbar: Int32, rank: Int32, *, loc=None, ip=None
) -> None:
    """`word` to `address` (a shared address of this CTA, mapped to cluster CTA
    `rank`), completing its four bytes on that CTA's mbarrier `mbar`."""
    _asm(
        None,
        [
            address.ir_value(loc=loc, ip=ip),
            word.ir_value(loc=loc, ip=ip),
            mbar.ir_value(loc=loc, ip=ip),
            rank.ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 ra, rb; mapa.shared::cluster.u32 ra, $0, $3; "
        "mapa.shared::cluster.u32 rb, $2, $3; "
        "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [ra], $1, [rb]; }",
        "r,r,r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


class _Gemm(LowLatencyBlockscaledGemmKernel):
    """FlashInfer's low-latency block-scaled GEMM (A the weight, B the
    activation) with two warps changed; the MMA, its pipelines and the weight
    loads before the programmatic grid wait are FlashInfer's.

    `dma_b_warp` (`k_tiles` > 0): the activation's UE8M0 scales are moved by
    the B-load warp from the F8_128x4 layout producers write (rows below 128)
    into each stage's 128-row atom of the CTA's N tile, so an activation of
    several N tiles needs no per-tile padded layout (FlashInfer's TMA reads
    tile `j`'s scales from atom `j`). Every CTA's K range is `k_tiles` k-tiles
    (the K tiles split evenly), its loop unrolled; the words of all of them
    are loaded right after the grid wait. With `k_tiles` 0 FlashInfer's B warp
    runs (one N tile only).

    `epilog_warp`: split-K by any factor (cluster of `split_k` CTAs); register
    element `i` of the accumulator belongs to rank `i // ceil(E / split_k)`
    (`E` = `cta_n` per thread), as FlashInfer's shards when `split_k` divides
    `E`. Each CTA sends its partials of the others' shards (mailbox slot
    `(sender, element, thread)`, a warp's stores of one element contiguous),
    then adds the senders' partials to its own shard in rank order, as
    FlashInfer's epilogue does, and stores only that shard. All register
    indices are static (FlashInfer's loops over the split rank keep the
    accumulator in local memory). With the same `cta_n` and `split_k` the
    output is bitwise FlashInfer's, for any `cta_k` and stages.
    """

    def __init__(self, *, split_k: int = 1, k_tiles: int = 0, **kwargs) -> None:
        super().__init__(split_k=1, **kwargs)
        if self.cta_n > 128 or self.cta_k % 128 or not 1 <= split_k <= 8:
            raise ValueError("unsupported low-latency GEMM tile or split-K")
        self.split_k = split_k
        self.k_tiles = k_tiles
        elems = self._mailbox_elems_per_thread
        shard = -(-elems // split_k)
        self._shard_elems_per_thread = shard
        self._mailbox_total_elems = (split_k - 1) * 128 * shard
        self._mailbox_tx_total = (split_k - 1) * 128 * shard * 4

    def _shard(self, rank: int) -> tuple[int, int]:
        """Register elements `[lo, hi)` of split rank `rank`'s shard."""
        elems, shard = self._mailbox_elems_per_thread, self._shard_elems_per_thread
        lo = min(rank * shard, elems)
        return lo, min(lo + shard, elems)

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        sfb_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        scale_ptr: Optional[cute.Pointer],  # noqa: UP045 (as the base class)
        bias_ptr: Optional[cute.Pointer],  # noqa: UP045
        problem_mnkl: tuple,
        stream: cuda.CUstream,
    ):
        # `kernel` hands the B-load warp the scales' pointer.
        self._sfb_ptr = sfb_ptr
        LowLatencyBlockscaledGemmKernel.__call__(
            self, a_ptr, sfa_ptr, b_ptr, sfb_ptr, c_ptr, scale_ptr, bias_ptr,
            problem_mnkl, stream,
        )  # fmt: skip

    def kernel(self, *args):
        if self.k_tiles:
            # The B-load warp's tenth argument, FlashInfer's TMA coordinates of
            # the scales, becomes the scales' global tensor (`dma_b_warp`).
            sfb = cute.make_tensor(self._sfb_ptr, cute.make_layout(1))
            args = (*args[:9], sfb, *args[10:])
        return LowLatencyBlockscaledGemmKernel.kernel(self, *args)

    @cute.jit
    def dma_b_warp(  # unref: ignore[unused-method]
        self,
        ab_full_bar,
        ab_empty_bar,
        tma_epilog_full_bar,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        sB: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        sSFB: cute.Tensor,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        block_in_cluster_coord_vmnk: tuple,
        mma_tile_coord_v: cutlass.Int32,
        work_tile_info: WorkTileInfo,
        k_tile_count: cutlass.Int32,
    ):
        """FlashInfer's B warp (`k_tiles` 0) or `_dma_b_scales`."""
        if cutlass.const_expr(self.k_tiles == 0):
            LowLatencyBlockscaledGemmKernel.dma_b_warp(
                self, ab_full_bar, ab_empty_bar, tma_epilog_full_bar, tma_atom_b,
                mB_nkl, sB, tma_atom_sfb, mSFB_nkl, sSFB, tiled_mma, tiled_mma_sfb,
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mma_tile_coord_v,
                work_tile_info, k_tile_count,
            )  # fmt: skip
        else:
            self._dma_b_scales(
                ab_full_bar, ab_empty_bar, tma_epilog_full_bar, tma_atom_b,
                mB_nkl, sB, tma_atom_sfb, mSFB_nkl, sSFB, tiled_mma, tiled_mma_sfb,
                cluster_layout_vmnk, block_in_cluster_coord_vmnk, mma_tile_coord_v,
                work_tile_info, k_tile_count,
            )  # fmt: skip

    @cute.jit
    def _dma_b_scales(
        self,
        ab_full_bar,
        ab_empty_bar,
        tma_epilog_full_bar,
        tma_atom_b: cute.CopyAtom,
        mB_nkl: cute.Tensor,
        sB: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB_nkl: cute.Tensor,
        sSFB: cute.Tensor,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        cluster_layout_vmnk: cute.Layout,
        block_in_cluster_coord_vmnk: tuple,
        mma_tile_coord_v: cutlass.Int32,
        work_tile_info: WorkTileInfo,
        k_tile_count: cutlass.Int32,
    ):
        """`dma_b_warp` with `k_tiles`: B tiles by TMA (FlashInfer's), the
        scales by the warp; `mSFB_nkl` is their global tensor (`kernel`).
        F8_128x4 keeps row `R`'s scales of the 32-blocks `4w .. 4w + 3` of K in
        word `w * 128 + R % 32 * 4 + R // 32` (rows below 128); a stage holds
        its K blocks' 128-row atoms the same way, by local row. Lane `l` moves
        words `u = l, l + 32, ...` of each k-tile: local row `u % cta_n` of its
        K block `u // cta_n`. Local rows past `cta_n`, and rows past the
        activation's, are left as they are: they only scale output columns
        that are not stored."""
        assert not self.use_bias
        stages = self.num_ab_stage
        gB_nkl = cute.local_tile(mB_nkl, (self.cta_n, self.cta_k), (None, None, None))
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        tCgB = thr_mma.partition_B(gB_nkl)
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tBgB = tBgB[(None, work_tile_info.N_idx, None, work_tile_info.L_idx)]

        blocks = self.cta_k // 128
        words = self.cta_n * blocks
        per_lane = -(-words // 32)
        stage_bytes = 128 * (self.cta_k // 32)
        b_bytes = self.tma_bytes_b - stage_bytes  # FlashInfer counts the scales
        lane = cute.arch.lane_idx()
        rows = cute.size(mB_nkl, mode=[0])
        first_row = work_tile_info.N_idx * self.cta_n
        scales = Int64(mSFB_nkl.iterator.toint())
        stage0 = Int32(sSFB.iterator.toint())

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        held = cute.make_rmem_tensor((self.k_tiles * per_lane,), Uint32)
        for k in cutlass.range_constexpr(self.k_tiles):
            for p in cutlass.range_constexpr(per_lane):
                u = lane + 32 * p
                row = first_row + u % self.cta_n
                if u < words and row < rows:
                    block = (work_tile_info.K_idx_start + k) * blocks + u // self.cta_n
                    held[k * per_lane + p] = _load_u32_at(
                        scales + Int64(block * 128 + row % 32 * 4 + row // 32) * 4
                    )
        # The B tiles of the first stages go out before the first scale words
        # are back; a stage's arrival follows its scales.
        issue = make_pipeline_state(PipelineUserType.Producer, stages)
        fill = make_pipeline_state(PipelineUserType.Producer, stages)
        early = min(stages, self.k_tiles)
        for k in cutlass.range_constexpr(self.k_tiles + early):
            if cutlass.const_expr(k < early or k >= 2 * early):
                kb = k if k < early else k - early
                cute.arch.mbarrier_wait(ab_empty_bar + issue.index, issue.phase)
                with cute.arch.elect_one():
                    cute.arch.mbarrier_expect_tx(ab_full_bar + issue.index, b_bytes)
                cute.copy(
                    tma_atom_b,
                    tBgB[(None, work_tile_info.K_idx_start + kb)],
                    tBsB[(None, issue.index)],
                    tma_bar_ptr=ab_full_bar + issue.index,
                )
                issue.advance()
            if cutlass.const_expr(k >= early):
                kf = k - early
                for p in cutlass.range_constexpr(per_lane):
                    u = lane + 32 * p
                    local = u % self.cta_n
                    if u < words:
                        word = (u // self.cta_n) * 128 + local % 32 * 4 + local // 32
                        _store_shared_u32(
                            stage0 + Int32(fill.index) * stage_bytes + word * 4,
                            held[kf * per_lane + p],
                        )
                _fence_proxy_async_shared()
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive(ab_full_bar + fill.index)
                fill.advance()
        ab_state = issue
        # Producer tail: keep shared memory alive until MMA releases every stage
        for _ in cutlass.range(stages, unroll=1):
            cute.arch.mbarrier_wait(ab_empty_bar + ab_state.index, ab_state.phase)
            ab_state.advance()

    @cute.jit
    def epilog_warp(  # unref: ignore[unused-method]
        self,
        tma_epilog_full_bar,
        mma_epilog_full_bar,
        tmem_alloc_result_bar,
        tiled_mma: cute.TiledMma,
        mC_mnl: cute.Tensor,
        mScale: Optional[cute.Tensor],  # noqa: UP045 (as the base class)
        mBias_mnl: Optional[cute.Tensor],  # noqa: UP045
        tmem_base_smem_ptr,
        mailbox_mbar,
        dsmem_mailbox_ptr,
        epi_tid: cutlass.Int32,
        mma_tile_coord_v: cutlass.Int32,
        work_tile_info: WorkTileInfo,
        split_rank: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        """FlashInfer's epilogue (no scale or bias), unrolled: see the class."""
        assert not (self.use_scale or self.use_bias)
        gC_mnl = cute.local_tile(mC_mnl, (self.cta_m, self.cta_n), (None, None, None))
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        tCgC = thr_mma.partition_C(gC_mnl)
        acc_shape = tiled_mma.partition_shape_C((self.cta_m, self.cta_n))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)

        cute.arch.mbarrier_arrive(tmem_alloc_result_bar)
        cute.arch.mbarrier_wait(tmem_alloc_result_bar, 0)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
        tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k),
            self.c_layout,
            self.c_dtype,
            self.acc_dtype,
            (self.cta_m, self.cta_n),
            self.use_2cta_instrs,
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(
            copy_atom_t2r, tCtAcc[((None, None), 0, 0)]
        )
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tid)
        tDtAcc = thr_copy_t2r.partition_S(tCtAcc[((None, None), 0, 0)])
        tDgC = thr_copy_t2r.partition_D(tCgC[((None, None), 0, 0, None, None, None)])
        epi_frag_shape = tDgC[(None, None, None, 0, 0, 0)].shape
        tDrAcc = cute.make_rmem_tensor(epi_frag_shape, self.acc_dtype)
        tDrC = cute.make_rmem_tensor(epi_frag_shape, self.c_dtype)
        tile = (
            None,
            None,
            None,
            work_tile_info.M_idx,
            work_tile_info.N_idx,
            work_tile_info.L_idx,
        )
        tDgC = tDgC[tile]
        coordC = cute.make_identity_tensor(mC_mnl.shape)
        gCcoord = cute.local_tile(coordC, (self.cta_m, self.cta_n), (None, None, None))
        tCcC = thr_mma.partition_C(gCcoord)
        tDcC = thr_copy_t2r.partition_D(tCcC[((None, None), 0, 0, None, None, None)])
        tDcC = tDcC[tile]
        tDpredC = cute.make_rmem_tensor(tDcC.shape, cutlass.Boolean)
        for i in cutlass.range_constexpr(cute.size(tDpredC)):
            tDpredC[i] = cute.elem_less(tDcC[i], mC_mnl.shape)

        mma_epilog_state = make_pipeline_state(PipelineUserType.Consumer, 1)
        cute.arch.mbarrier_wait(
            mma_epilog_full_bar + mma_epilog_state.index, mma_epilog_state.phase
        )
        cute.copy(tiled_copy_t2r, tDtAcc, tDrAcc)
        cute.arch.fence_view_async_tmem_load()
        if cutlass.const_expr(self.split_k > 1):  # noqa: SIM102
            if k_tile_count == 0:
                tDrAcc.fill(0.0)
        cute.arch.mbarrier_arrive(tmem_alloc_result_bar)

        if cutlass.const_expr(self.split_k == 1):
            tDrC.store(tDrAcc.load().to(self.c_dtype))
            for i in cutlass.range_constexpr(cute.size(tDrC)):
                if tDpredC[i]:
                    tDgC[i] = tDrC[i]
        else:
            shard = self._shard_elems_per_thread
            if epi_tid == 0:
                for rank in cutlass.range_constexpr(self.split_k):
                    if split_rank == Int32(rank):
                        lo, hi = self._shard(rank)
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            mailbox_mbar, (self.split_k - 1) * 128 * (hi - lo) * 4
                        )
            cute.arch.barrier(barrier_id=15, number_of_threads=128)
            # Slot (sender s, element j, thread t) at (s * shard + j) * 128 + t;
            # a sender's slot is its rank, the receiver's own skipped.
            mbar = Int32(mailbox_mbar.toint())
            for peer in cutlass.range_constexpr(self.split_k):
                lo, hi = self._shard(peer)
                if cutlass.const_expr(hi > lo):  # noqa: SIM102
                    if split_rank != Int32(peer):
                        sender = split_rank - (1 if split_rank > Int32(peer) else 0)
                        base = sender * shard * 128 + epi_tid
                        for j in cutlass.range_constexpr(hi - lo):
                            _store_async_u32(
                                Int32((dsmem_mailbox_ptr + base + j * 128).toint()),
                                tDrAcc[lo + j].bitcast(Uint32),
                                mbar,
                                Int32(peer),
                            )
            cute.arch.mbarrier_wait(mailbox_mbar, 0)
            for rank in cutlass.range_constexpr(self.split_k):
                lo, hi = self._shard(rank)
                if cutlass.const_expr(hi > lo):  # noqa: SIM102
                    if split_rank == Int32(rank):
                        for s in cutlass.range_constexpr(self.split_k - 1):
                            for j in cutlass.range_constexpr(hi - lo):
                                tDrAcc[lo + j] = (
                                    tDrAcc[lo + j]
                                    + (
                                        dsmem_mailbox_ptr
                                        + (s * shard + j) * 128
                                        + epi_tid
                                    ).load()
                                )
                        for j in cutlass.range_constexpr(lo, hi):
                            tDrC[j] = tDrAcc[j].to(self.c_dtype)
                        for j in cutlass.range_constexpr(lo, hi):
                            if tDpredC[j]:
                                tDgC[j] = tDrC[j]


class _PublishingGemm(_Gemm):
    """FlashInfer's low-latency block-scaled GEMM whose epilogue also
    publishes C into a Lamport mailbox (`AllReduceNorm`'s layout and stage
    protocol: slot `((stage * tp + rank) * capacity + row) * hidden + column`).

    Only `epilog_warp` differs from `_Gemm` (FlashInfer's, the publish
    marked there); the main loop, the split-K reduction and C are unchanged.
    The split-K factor divides `cta_n` (FlashInfer's shards). The mailbox and
    stage-state addresses, rank, TP size, capacity and hidden size are
    compile-time constants.
    """

    def __init__(
        self,
        *,
        mailbox_multicast: int,
        stage_state: int,
        tp: int,
        rank: int,
        capacity_m: int,
        hidden: int,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if hidden % self.cta_m or self.cta_n % self.split_k:
            raise ValueError("hidden must tile into whole 128-column CTAs")
        if mailbox_multicast % 16 or stage_state % 4:
            raise ValueError("misaligned mailbox or stage-state address")
        self.mailbox_multicast = mailbox_multicast
        self.stage_state = stage_state
        self.tp = tp
        self.rank = rank
        self.capacity_m = capacity_m
        self.hidden = hidden
        # The staged publish keeps the tile's BF16 rows in the split-K mailbox.
        self._staged_publish = (
            self.split_k > 1
            and self.cta_n * self.cta_m * 2 <= self._mailbox_total_elems * 4
        )

    @cute.jit
    def publish_value(
        self,
        bits: Uint32,
        column: Int32,
        token: Int32,
        in_bounds,
        stage: Uint32,
        column_lanes: cutlass.Constexpr[int],
    ) -> None:
        """Pack eight lanes' BF16 bits (consecutive output columns of one
        token, `column_lanes` lanes apart) and multicast them from the lane
        holding the 8-aligned column, as one 16-byte mailbox fragment."""
        lane = cute.arch.lane_idx()
        partner = shuffle_sync_idx_u32(bits, lane + Int32(column_lanes))
        word = bits | (partner << Uint32(16))
        pack = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        pack[0] = word
        for index in cutlass.range_constexpr(1, 4):
            pack[index] = shuffle_sync_idx_u32(
                word, lane + Int32(2 * index * column_lanes)
            )
        if in_bounds:  # noqa: SIM102
            if (column & Int32(VEC_BF16 - 1)) == Int32(0):
                clean = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
                clean.store(sanitize_negative_zero_u32x4(pack))
                element = (
                    (Int64(stage) * self.tp + self.rank) * self.capacity_m
                    + Int64(token)
                ) * self.hidden + Int64(column)
                stmc_bf16x8(Int64(self.mailbox_multicast) + element * 2, clean)

    @cute.jit
    def publish_staged(
        self,
        tDrC,
        tDcC,
        staging,
        epi_tid: cutlass.Int32,
        work_tile_info: WorkTileInfo,
        shard_start,
        shard_rows: cutlass.Constexpr[int],
        rows,
        stage: Uint32,
    ) -> None:
        """The split-K epilogue's publish of this CTA's shard of the tile in
        whole 16-byte fragments, row-contiguous. The tile (`cta_n` rows of
        the CTA's 128 columns, BF16) is staged row-major in `staging` (the
        split-K mailbox, drained): filled with BF16 -0 (no published value is
        -0), then every thread writes its shard values (by their coordinates)
        with -0 made +0; a fragment (8 columns of a row) belongs to one shard
        whole, so a fragment without -0 is this CTA's. Fragment `f` is then
        multicast by thread `f % 128`: 16 consecutive threads store a row's
        256 bytes. Same bytes as `publish_value`."""
        base = Int32(staging.toint())
        column0 = work_tile_info.M_idx * self.cta_m
        token0 = work_tile_info.N_idx * self.cta_n
        per_row: cutlass.Constexpr[int] = self.cta_m // VEC_BF16
        fragments: cutlass.Constexpr[int] = self.cta_n * per_row
        empty = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
        empty.fill(Uint32(0x80008000))
        # Every thread has read its split-K mailbox slots.
        cute.arch.barrier(barrier_id=15, number_of_threads=128)
        for f0 in cutlass.range_constexpr(0, fragments, 128):
            if epi_tid + f0 < fragments:
                _store_shared_u32x4(base + (epi_tid + f0) * 16, empty.load())
        cute.arch.barrier(barrier_id=15, number_of_threads=128)
        for i in cutlass.range_constexpr(cute.size(tDrC)):
            # CTA-uniform condition, as the per-element publish's.
            if i >= shard_start and i < shard_start + shard_rows:
                coord = tDcC[i]
                offset = (coord[1] - token0) * self.cta_m + (coord[0] - column0)
                _store_shared_b16(
                    base + offset * 2,
                    sanitize_negative_zero_u32(f32_to_bf16_bits(tDrC[i].to(Float32))),
                )
        cute.arch.barrier(barrier_id=15, number_of_threads=128)
        for f0 in cutlass.range_constexpr(0, fragments, 128):
            f = epi_tid + f0
            token = token0 + f // per_row
            if f < fragments and token < rows:
                words = _load_shared_u32x4(base + f * 16)
                fragment = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
                for q in cutlass.range_constexpr(4):
                    fragment[q] = words[q]
                if not fragment_has_negative_zero(fragment.load()):
                    column = column0 + (f % per_row) * VEC_BF16
                    element = (
                        (Int64(stage) * self.tp + self.rank) * self.capacity_m
                        + Int64(token)
                    ) * self.hidden + Int64(column)
                    stmc_bf16x8(
                        Int64(self.mailbox_multicast) + element * 2, fragment.load()
                    )

    @cute.jit
    def epilog_warp(  # unref: ignore[unused-method]
        self,
        tma_epilog_full_bar,
        mma_epilog_full_bar,
        tmem_alloc_result_bar,
        tiled_mma: cute.TiledMma,
        mC_mnl: cute.Tensor,
        mScale: Optional[cute.Tensor],  # noqa: UP045 (as the base class)
        mBias_mnl: Optional[cute.Tensor],  # noqa: UP045
        tmem_base_smem_ptr,
        mailbox_mbar,
        dsmem_mailbox_ptr,
        epi_tid: cutlass.Int32,
        mma_tile_coord_v: cutlass.Int32,
        work_tile_info: WorkTileInfo,
        split_rank: cutlass.Int32,
        k_tile_count: cutlass.Int32,
    ):
        """FlashInfer's epilogue (see the file header), plus the Lamport
        publish of C."""
        gC_mnl = cute.local_tile(mC_mnl, (self.cta_m, self.cta_n), (None, None, None))
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
        tCgC = thr_mma.partition_C(gC_mnl)

        acc_shape = tiled_mma.partition_shape_C((self.cta_m, self.cta_n))
        tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)

        cute.arch.mbarrier_arrive(tmem_alloc_result_bar)
        cute.arch.mbarrier_wait(tmem_alloc_result_bar, 0)

        tmem_ptr = cute.arch.retrieve_tmem_ptr(
            self.acc_dtype,
            16,
            tmem_base_smem_ptr,
        )
        tCtAcc = cute.make_tensor(tmem_ptr, tCtAcc_fake.layout)

        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k),
            self.c_layout,
            self.c_dtype,
            self.acc_dtype,
            (self.cta_m, self.cta_n),
            self.use_2cta_instrs,
        )

        tiled_copy_t2r = tcgen05.make_tmem_copy(
            copy_atom_t2r, tCtAcc[((None, None), 0, 0)]
        )
        # PUBLISH: lane distance between consecutive output columns (TMEM
        # lanes) in one register element. 32x32b: thread t holds lane t.
        # 16x256b: thread t holds lanes t / 4 and t / 4 + 8, two N columns each.
        if cutlass.const_expr(isinstance(copy_atom_t2r.op, tcgen05.Ld32x32bOp)):
            column_lanes = 1
        elif cutlass.const_expr(isinstance(copy_atom_t2r.op, tcgen05.Ld16x256bOp)):
            column_lanes = 4
        else:
            raise NotImplementedError(f"TMEM load {copy_atom_t2r.op} for publish")
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tid)
        tDtAcc = thr_copy_t2r.partition_S(tCtAcc[((None, None), 0, 0)])
        tDgC = thr_copy_t2r.partition_D(tCgC[((None, None), 0, 0, None, None, None)])
        epi_frag_shape = tDgC[(None, None, None, 0, 0, 0)].shape
        tDrAcc = cute.make_rmem_tensor(epi_frag_shape, self.acc_dtype)
        tDrC = cute.make_rmem_tensor(epi_frag_shape, self.c_dtype)
        tDgC = tDgC[
            (
                None,
                None,
                None,
                work_tile_info.M_idx,
                work_tile_info.N_idx,
                work_tile_info.L_idx,
            )
        ]

        coordC = cute.make_identity_tensor(mC_mnl.shape)
        gCcoord = cute.local_tile(coordC, (self.cta_m, self.cta_n), (None, None, None))
        tCcC = thr_mma.partition_C(gCcoord)
        tDcC = thr_copy_t2r.partition_D(tCcC[((None, None), 0, 0, None, None, None)])
        tDcC = tDcC[
            (
                None,
                None,
                None,
                work_tile_info.M_idx,
                work_tile_info.N_idx,
                work_tile_info.L_idx,
            )
        ]
        tDpredC = cute.make_rmem_tensor(tDcC.shape, cutlass.Boolean)
        for i in range(cute.size(tDpredC)):
            tDpredC[i] = cute.elem_less(tDcC[i], mC_mnl.shape)

        if cutlass.const_expr(self.use_scale):
            scale_value = mScale[0].to(self.acc_dtype)  # ty: ignore[not-subscriptable]

        if cutlass.const_expr(self.use_bias):
            gBias_mnl = cute.local_tile(
                mBias_mnl, (self.cta_m, self.cta_n), (None, None, None)
            )
            tCgBias = thr_mma.partition_C(gBias_mnl)
            tDgBias = thr_copy_t2r.partition_D(
                tCgBias[((None, None), 0, 0, None, None, None)]
            )
            tDgBias = tDgBias[
                (
                    None,
                    None,
                    None,
                    work_tile_info.M_idx,
                    work_tile_info.N_idx,
                    work_tile_info.L_idx,
                )
            ]
            tDrBias = cute.make_rmem_tensor(epi_frag_shape, self.bias_dtype)
            tDrBiasAcc = cute.make_rmem_tensor(epi_frag_shape, self.acc_dtype)
            cute.arch.mbarrier_wait(tma_epilog_full_bar, 0)
            cute.basic_copy_if(tDpredC, tDgBias, tDrBias)
            tDrBiasAcc.store(tDrBias.load().to(self.acc_dtype))

        mma_epilog_state = make_pipeline_state(PipelineUserType.Consumer, 1)
        cute.arch.mbarrier_wait(
            mma_epilog_full_bar + mma_epilog_state.index, mma_epilog_state.phase
        )
        # PUBLISH: the MMA consumed the activation, which the B-load warp
        # fetched only after the programmatic grid wait, so the previous
        # consumer's generation advance is visible.
        stage = _load_volatile_u32_at(Int64(self.stage_state + NEXT_STAGE * 4))

        cute.copy(tiled_copy_t2r, tDtAcc, tDrAcc)
        cute.arch.fence_view_async_tmem_load()

        if cutlass.const_expr(self.split_k > 1):  # noqa: SIM102
            if k_tile_count == 0:
                tDrAcc.fill(0.0)

        cute.arch.mbarrier_arrive(tmem_alloc_result_bar)

        elems_per_thread = self._mailbox_elems_per_thread
        if self.split_k == 1:
            if cutlass.const_expr(self.use_scale):
                tDrAcc.store(tDrAcc.load() * scale_value)
            if cutlass.const_expr(self.use_bias):
                tDrAcc.store(tDrAcc.load() + tDrBiasAcc.load())
            acc_vec = tDrAcc.load().to(self.c_dtype)
            tDrC.store(acc_vec)
            # PUBLISH: every row of the tile.
            for i in cutlass.range_constexpr(elems_per_thread):
                coord = tDcC[i]
                self.publish_value(
                    f32_to_bf16_bits(tDrC[i].to(Float32)),
                    coord[0],
                    coord[1],
                    tDpredC[i],
                    stage,
                    column_lanes,
                )
            cute.basic_copy_if(tDpredC, tDrC, tDgC)
        else:
            shard_ept = self._shard_elems_per_thread

            if epi_tid == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(
                    mailbox_mbar, self._mailbox_tx_total
                )

            cute.arch.barrier(barrier_id=15, number_of_threads=128)

            for peer in range(self.split_k):
                if peer != split_rank:
                    shard_start = peer * shard_ept
                    sender_idx = split_rank - (
                        1 if split_rank > cutlass.Int32(peer) else 0
                    )
                    mailbox_base = sender_idx * 128 * shard_ept
                    for i in range(shard_ept):
                        cute.arch.store_async_dsmem(
                            dsmem_mailbox_ptr + mailbox_base + i * 128 + epi_tid,
                            tDrAcc[shard_start + i].bitcast(cutlass.Int32),
                            mailbox_mbar,
                            cutlass.Int32(peer),
                        )

            cute.arch.mbarrier_wait(mailbox_mbar, 0)

            my_shard_start = split_rank * shard_ept
            for s in range(self.split_k - 1):
                mailbox_base = s * 128 * shard_ept
                for i in range(shard_ept):
                    tDrAcc[my_shard_start + i] = (
                        tDrAcc[my_shard_start + i]
                        + (dsmem_mailbox_ptr + mailbox_base + i * 128 + epi_tid).load()
                    )

            if cutlass.const_expr(self.use_scale):
                tDrAcc.store(tDrAcc.load() * scale_value)
            if cutlass.const_expr(self.use_bias):
                tDrAcc.store(tDrAcc.load() + tDrBiasAcc.load())

            for i in range(elems_per_thread):
                if i < my_shard_start or i >= my_shard_start + shard_ept:
                    tDpredC[i] = cutlass.Boolean(False)

            acc_vec = tDrAcc.load().to(self.c_dtype)
            tDrC.store(acc_vec)
            if cutlass.const_expr(self._staged_publish):
                # PUBLISH: this CTA's shard, staged row-major in the split-K
                # mailbox and multicast as 16-byte fragments that
                # consecutive threads take in row order (two whole 256-byte
                # rows of the CTA's 128 columns a warp).
                self.publish_staged(
                    tDrC,
                    tDcC,
                    dsmem_mailbox_ptr,
                    epi_tid,
                    work_tile_info,
                    my_shard_start,
                    shard_ept,
                    mC_mnl.shape[1],
                    stage,
                )
            else:
                # PUBLISH: this CTA's shard of rows (the condition is
                # CTA-uniform, so whole warps shuffle together).
                for i in cutlass.range_constexpr(elems_per_thread):
                    if i >= my_shard_start and i < my_shard_start + shard_ept:
                        coord = tDcC[i]
                        self.publish_value(
                            f32_to_bf16_bits(tDrC[i].to(Float32)),
                            coord[0],
                            coord[1],
                            tDpredC[i],
                            stage,
                            column_lanes,
                        )
            cute.basic_copy_if(tDpredC, tDrC, tDgC)

        # PUBLISH: hand the generation to the consumer, once per grid.
        bidx, bidy, bidz = cute.arch.block_idx()
        if bidx == 0 and bidy == 0 and bidz == 0 and epi_tid == 0:
            _store_u32_at(Int64(self.stage_state + ACTIVE_STAGE * 4), stage)


_F8, _SF, _BF16 = cutlass.Float8E4M3FN, cutlass.Float8E8M0FNU, cutlass.BFloat16
# Compiled kernels: GEMMs per (tactic, tile, mailbox) and quantizers per
# (k, bf16_in); shared by every plan.
_gemms: dict[tuple, Any] = {}
_quantizers: dict[tuple[int, bool], Any] = {}
_scale_dummies: dict[torch.device, torch.Tensor] = {}


def _key(
    tactic: Tactic, tile: int, publish: Publish | None, k: int, several: bool
) -> tuple:
    target = None
    if publish is not None:
        target = (publish.multicast, publish.stage_state.data_ptr(), publish.config)
    return (tactic, tile, target, k // tactic[0] // tactic[3] if several else 0)


def _gemm(
    tactic: Tactic,
    tile: int,
    publish: Publish | None,
    n: int,
    k: int,
    several: bool,
):
    """The GEMM of `tactic` with an activation tile of `tile` rows over K = `k`,
    publishing into `publish` (an [`n`, k] weight's output) if given. With
    `several` (N tiles; the split-K factor divides `k`'s `cta_k` tiles) the B
    warp moves the activation's scales (`_Gemm`)."""
    key = _key(tactic, tile, publish, k, several)
    compiled = _gemms.get(key)
    if compiled is not None:
        return compiled
    cta_k, ab_stages, sfb_tmem_stages, split_k = tactic
    assert not several or k % (cta_k * split_k) == 0
    options: dict[str, Any] = dict(
        acc_dtype=cutlass.Float32,
        mma_tiler_mnk=(128, tile, cta_k),
        num_ab_stage=ab_stages,
        num_sfb_tmem_stage=sfb_tmem_stages,
        sf_vec_size=32,
        use_pdl=True,
        split_k=split_k,
        k_tiles=k // cta_k // split_k if several else 0,
    )
    if publish is None:
        gemm = _Gemm(**options)
    else:
        tp, rank, capacity = publish.config
        gemm = _PublishingGemm(
            mailbox_multicast=publish.multicast,
            stage_state=publish.stage_state.data_ptr(),
            tp=tp,
            rank=rank,
            capacity_m=capacity,
            hidden=n,
            **options,
        )
    compiled = _gemms[key] = cute.compile(
        gemm,
        _ptr(_F8, 16, 16),
        _ptr(_SF, 32, 32),
        _ptr(_F8, 16, 16),
        _ptr(_SF, 16, 16),
        _ptr(_BF16, 16, 16),
        None,
        None,
        tuple(Int32(v) for v in (128, tile, cta_k, 1)),
        make_fake_stream(),
    )
    return compiled


def quantize(
    x: torch.Tensor, x_scale: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The low-latency GEMM's MXFP8 operand of `x`: E4M3 codes and F8_128x4
    scales as the stock DeepGEMM linear quantizes BF16 `x` (per 128, UE8M0),
    or, with `x_scale` (DeepGEMM's packed scales of FP8 `x`), `x` itself and
    those scales re-laid out. The scale words of rows past `rows` (to 128)
    stay unwritten: they scale only output columns the GEMM does not store."""
    rows, k = x.shape
    bf16_in = x_scale is None
    scales = torch.empty(scale_bytes(rows, k), dtype=torch.uint8, device=x.device)
    if bf16_in:
        codes = torch.empty(rows, k, dtype=torch.float8_e4m3fn, device=x.device)
        if x.device not in _scale_dummies:
            _scale_dummies[x.device] = torch.zeros(
                4 * (k // 512), dtype=torch.int32, device=x.device
            ).as_strided((4, k // 512), (1, 4))
        x_scale = _scale_dummies[x.device]
        source = codes
    else:
        codes = source = x
    assert x_scale is not None
    args = (
        to_cute_dynamic_m(x, mode=0),
        to_cute(x_scale, 4).mark_layout_dynamic(leading_dim=0),
        to_cute_dynamic_m(source, mode=0),
        to_cute(scales.view(torch.int32), 16).mark_compact_shape_dynamic(mode=0),
        Int32(rows),
    )
    st = current_cu_stream()
    key = (k, bf16_in)
    compiled = _quantizers.get(key)
    if compiled is None:
        kernel = _ActQuantKernel(k, bf16_in)
        compiled = _quantizers[key] = cute.compile(kernel, *args, st)
    compiled(*args, st)
    return codes, scales


class LowLatencyMxfp8:
    """One DeepGEMM-prepared MXFP8 linear (weight [N, K] E4M3, DeepGEMM's
    packed UE8M0 1x32 scales) on FlashInfer's low-latency GEMM at 1 to
    `max_rows` rows (`TACTICS`), the weight in place.

    `plan(x)` runs the linear on BF16 `x`, `plan(codes, packed_scales)` on an
    activation a producer quantized with DeepGEMM's recipe; with `publish`
    (an `AllReduceNorm.mailbox()`), the rows go to that mailbox and the
    returned tensor is unwritten. A publishing call is part of the boundary's
    collective: issue it on the boundary's (current) stream, never a side
    stream. Before graph capture call `prepare`, and `prepare_publish` for
    each mailbox; `process_weights_after_loading` after a weight update.
    """

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor):
        n, k = weight.shape
        assert supported(n, k) and weight.stride() == (k, 1)
        self.weight, self.source_scale = weight, scale
        self.tactics = TACTICS[(n, k)]
        self.max_rows = min(self.tactics[-1][0], DISPATCH_ROWS[0])
        self.scale = swizzled_weight_scale(scale, n, k)
        self.addresses = (weight.data_ptr(), scale.data_ptr())  # graphs keep them

    def process_weights_after_loading(self) -> None:
        """Rederive the swizzled scales in place; the weight and its scales
        must not have moved."""
        if (self.weight.data_ptr(), self.source_scale.data_ptr()) != self.addresses:
            raise RuntimeError(
                "GLM Loop low-latency MXFP8 plan: the layer's weight or scale "
                "moved; captured graphs would read the old storage"
            )
        n, k = self.weight.shape
        refill_derived(self, "scale", swizzled_weight_scale(self.source_scale, n, k))

    def handles(self, rows: int) -> bool:
        return 0 < rows <= self.max_rows

    def _entry(self, rows: int, publish: bool) -> tuple[int, int, Tactic]:
        """The (largest rows, tile, tactic) entry of `rows` rows (at most
        `max_rows`); with `publish`, the publishing GEMM's (`PUBLISH_TACTICS`)
        where it has one."""
        tactics = self.tactics
        if publish:
            own = PUBLISH_TACTICS.get(tuple(self.weight.shape), ())
            if own and rows <= own[-1][0]:
                tactics = own
        return next(entry for entry in tactics if rows <= entry[0])

    def publishes(self, rows: int, publish: Publish) -> bool:
        """Whether the GEMM of `rows` rows publishing into `publish` is
        compiled (`prepare_publish`)."""
        most, tile, tactic = self._entry(rows, True)
        return _key(tactic, tile, publish, self.weight.shape[1], most > tile) in _gemms

    def mm(
        self,
        codes: torch.Tensor,
        scales: torch.Tensor,
        publish: Publish | None = None,
    ) -> torch.Tensor:
        """BF16 [rows, N] of the MXFP8 operand `quantize` made."""
        n, k = self.weight.shape
        rows = codes.shape[0]
        assert self.handles(rows) and codes.shape[1] == k
        most, tile, tactic = self._entry(rows, publish is not None)
        out = torch.empty(rows, n, dtype=torch.bfloat16, device=codes.device)
        compiled = _gemm(tactic, tile, publish, n, k, most > tile)
        compiled(
            _ptr(_F8, self.weight.data_ptr(), 16),
            _ptr(_SF, self.scale.data_ptr(), 32),
            _ptr(_F8, codes.data_ptr(), 16),
            _ptr(_SF, scales.data_ptr(), 16),
            _ptr(_BF16, out.data_ptr(), 16),
            None,
            None,
            (Int32(n), Int32(rows), Int32(k), Int32(1)),
            current_cu_stream(),
        )
        return out

    def __call__(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor | None = None,
        publish: Publish | None = None,
    ) -> torch.Tensor:
        return self.mm(*quantize(x.contiguous(), x_scale), publish)

    def prepare(self) -> None:
        """Compile every tile's GEMM and both quantizers and run them once,
        before graph capture (compiling during a capture invalidates it)."""
        k = self.weight.shape[1]
        device = self.weight.device
        for least, most, _, _ in _ranges(self.tactics):
            if least > self.max_rows:
                break  # past the dispatched rows (`DISPATCH_ROWS`)
            rows = min(most, self.max_rows)
            x = torch.zeros(rows, k, dtype=torch.bfloat16, device=device)
            self(x)
            codes = torch.zeros(rows, k, dtype=torch.float8_e4m3fn, device=device)
            mn = (rows + 3) // 4 * 4
            packed = torch.zeros(k // 512 * mn, dtype=torch.int32, device=device)
            self(codes, packed.as_strided((rows, k // 512), (1, mn)))


def prepare_publish(n: int, k: int, publish: Publish) -> None:
    """Compile the GEMMs of an [N, K] weight's tiles that publish into
    `publish`, launching nothing (a publish without its consumer would
    desynchronize the mailbox). Before graph capture: compiling during a
    capture invalidates it."""
    if (n, k) not in PUBLISH_TACTICS:
        return  # of the attention projections only o_proj publishes
    for least, most, tile, tactic in _ranges(PUBLISH_TACTICS[(n, k)]) + _ranges(
        TACTICS[(n, k)]
    ):
        # Only the tiles of up to PUBLISH_MAX_ROWS rows (the boundary publishes
        # few rows; others fall back to the publish kernel), with the split-K
        # FlashInfer's publishing epilogue shards.
        if least <= PUBLISH_MAX_ROWS and tile % tactic[3] == 0:
            _gemm(tactic, tile, publish, n, k, most > tile)


def _ranges(tactics) -> list[tuple[int, int, int, Tactic]]:
    """(least rows, largest rows, tile, tactic) of a tactics table."""
    out, least = [], 1
    for most, tile, tactic in tactics:
        out.append((least, most, tile, tactic))
        least = most + 1
    return out


def supported(n: int, k: int) -> bool:
    """Whether an [N, K] DeepGEMM MXFP8 weight has pinned tactics."""
    return (n, k) in TACTICS and k % 512 == 0
