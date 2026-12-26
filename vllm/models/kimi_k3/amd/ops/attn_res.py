# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang, Zhiyuan Li
#
# This file contains code adapted from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li


import torch

from vllm import envs
from vllm.model_executor.layers.quantization.utils.quant_utils import get_fp8_min_max
from vllm.platforms import current_platform
from vllm.triton_utils import gl, gluon, tl, triton


def _on_gfx950() -> bool:
    # This module is also used on XPU, where vllm.platforms.rocm must not be
    # imported.
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


# The tuned launch options and the Gluon decode kernels are only used on
# gfx950. Elsewhere the Triton kernel runs with the default launch options.
_ON_GFX950 = _on_gfx950()
_USE_GLUON = (
    _ON_GFX950
    and hasattr(gl, "amd")
    and hasattr(gl.amd, "cdna4")
    and hasattr(gl.amd.cdna4, "buffer_load")
    and hasattr(gl.amd.cdna4, "buffer_store")
    and hasattr(getattr(gl, "PaddedSharedLayout", None), "with_identity_for")
)

# Decode rows of the BLOCK_L=4 source tile whose exp(logit - max) argument the
# compiler contracts into fma(dot, rstd, -max) in the plain tile loop, per
# num_blocks. The peeled decode tail and the Gluon decode kernels reproduce it
# so that their results match the plain loop bit for bit.
_CMASK = {2: 3, 3: 15, 4: 0, 5: 3, 6: 3, 7: 15, 8: 0}
# num_blocks -> number of trailing sources (prefix last) peeled out of the
# decode source loop.
_DECODE_TAIL_REM = {4: 1, 5: 2, 6: 3, 7: 4, 8: 1}
# Prefill cache policy: the prefix is read, rewritten and read again by the
# next launch, so it keeps a cacheable load and a write-through store; the
# single-use streams (delta, block sources, output) are non-temporal.
_PREFILL_CACHE_HINTS = {
    "CM_D": ".cg",
    "CM_B": ".cg",
    "SM_P": ".wt",
    "SM_O": ".cs",
}


def _prefill_knobs(num_blocks: int) -> dict:
    # Source-loop pipeline depth and occupancy per num_blocks.
    if num_blocks == 1:
        return {"LOOP_NS": 2}
    if num_blocks == 2:
        return {"LOOP_NS": 3, "waves_per_eu": 3}
    return {"LOOP_NS": 2, "waves_per_eu": 3}


def _decode_knobs(num_blocks: int) -> dict:
    # Load/store issue order and scheduler choice per num_blocks; none of them
    # changes the arithmetic.
    # EARLY_W: issue the weight loads before the prefix store (1: norm/qk,
    #   2: also the output-norm weight).
    # LATE_ST: defer the prefix/block-row stores past the source mix.
    if num_blocks == 0:
        return {"EARLY_W": 2}
    if num_blocks == 1:
        return {"EARLY_W": 1}
    if num_blocks == 2:
        return {"EARLY_W": 2, "LATE_ST": 1}
    if num_blocks == 3:
        return {
            "EARLY_W": 2,
            "LATE_ST": 1,
            "llvm_fn_attrs": "amdgpu-sched-strategy=max-ilp",
        }
    if num_blocks in (4, 6, 7):
        return {"LATE_ST": 1, "llvm_fn_attrs": "amdgpu-sched-strategy=max-ilp"}
    if num_blocks == 5:
        return {"LATE_ST": 1}
    if num_blocks == 8:
        return {"llvm_fn_attrs": "amdgpu-sched-strategy=max-ilp"}
    return {}


def _gfx950_launch_options(
    num_tokens: int, num_blocks: int, block_l: int, quantized: bool
) -> dict:
    if num_tokens >= 256:
        return {
            **_prefill_knobs(num_blocks),
            **_PREFILL_CACHE_HINTS,
            "OUT_W_AT_EXIT": 1,
        }
    return {
        "PREFETCH": int(block_l == 1),
        "RECIP": not quantized,
        "TAIL_REM": _DECODE_TAIL_REM.get(num_blocks, 0) if block_l == 4 else 0,
        "CMASK": _CMASK.get(num_blocks, 0),
        **_decode_knobs(num_blocks),
    }


@triton.jit
def _opaque(x):
    # Value-preserving move that keeps the compiler from contracting the
    # product into a following add.
    return tl.inline_asm_elementwise(
        "v_mov_b32 $0, $1", "=v,v", [x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _pin_exp_arg(dots, rstd, new_max, valid, rows, CMASK: tl.constexpr):
    # exp(logit - max) argument with the plain tile loop's per-row contraction:
    # rows with their CMASK bit set use fma(dots, rstd, -max), the others round
    # the logit first.
    cbit = ((CMASK >> (rows % 4)) & 1) != 0
    arg = tl.where(cbit, tl.fma(dots, rstd, -new_max), _opaque(dots * rstd) - new_max)
    return tl.where(valid, arg, -float("inf"))


@triton.jit
def _attn_res_kernel(
    prefix_ptr,
    delta_ptr,
    blocks_ptr,
    norm_weight_ptr,
    qk_weight_ptr,
    output_norm_weight_ptr,
    output_ptr,
    output_scale_ptr,
    stride_prefix_m: tl.constexpr,
    stride_delta_m: tl.constexpr,
    stride_block_m: tl.constexpr,
    stride_block_r: tl.constexpr,
    stride_output_m: tl.constexpr,
    num_blocks: tl.constexpr,
    hidden_size: tl.constexpr,
    block_write_idx: tl.constexpr,
    eps: tl.constexpr,
    output_norm_eps: tl.constexpr,
    HAS_DELTA: tl.constexpr,
    WRITE_BLOCK: tl.constexpr,
    APPLY_OUTPUT_NORM: tl.constexpr,
    QUANT_MAX: tl.constexpr,
    BLOCK_L: tl.constexpr,
    BLOCK_D: tl.constexpr,
    PREFETCH: tl.constexpr = 0,
    RECIP: tl.constexpr = False,
    CM_P: tl.constexpr = "",
    CM_D: tl.constexpr = "",
    CM_B: tl.constexpr = "",
    SM_P: tl.constexpr = "",
    SM_B: tl.constexpr = "",
    SM_O: tl.constexpr = "",
    LOOP_NS: tl.constexpr = None,
    TAIL_REM: tl.constexpr = 0,
    CMASK: tl.constexpr = 0,
    EARLY_W: tl.constexpr = 0,
    LATE_ST: tl.constexpr = 0,
    OUT_W_AT_EXIT: tl.constexpr = 0,
):
    """AttnRes for one token row per program.

    prefix [T, H], the optional delta [T, H] and blocks [T, C, H] (C >=
    num_blocks saved block outputs) are bf16 in the model; rows are
    contiguous in H and BLOCK_D = next_power_of_2(H). The prefix row is updated in place
    to bf16(prefix + delta) and, with WRITE_BLOCK, copied to
    blocks[:, block_write_idx]. The sources are blocks[:, :num_blocks] and
    then the updated prefix; the output is softmax_s(rmsnorm(x_s) . qk) @ x,
    followed by an RMSNorm with output_norm_weight when APPLY_OUTPUT_NORM,
    and per-row fp8 quantization (scale to output_scale_ptr) when
    QUANT_MAX > 0.

    The arguments after BLOCK_D are gfx950 tuning set by
    _gfx950_launch_options(); with their defaults the kernel computes what
    the untuned kernel computes.
    """
    row_idx = tl.program_id(0).to(tl.int64)
    d_offsets = tl.max_contiguous(tl.arange(0, BLOCK_D), BLOCK_D)
    d_mask = d_offsets < hidden_size
    # PREFETCH: issue the first block-source load together with the prefix and
    # delta loads, unless that source is the block row this launch rewrites.
    EARLY_FIRST: tl.constexpr = (
        (PREFETCH > 0)
        and (num_blocks > 0)
        and not (
            WRITE_BLOCK
            and (block_write_idx < BLOCK_L)
            and (block_write_idx < num_blocks)
        )
    )
    if EARLY_FIRST:
        first_offsets = tl.arange(0, BLOCK_L)
        next_tile = tl.load(
            blocks_ptr
            + row_idx * stride_block_m
            + first_offsets[:, None] * stride_block_r
            + d_offsets[None, :],
            mask=(first_offsets < num_blocks)[:, None] & d_mask[None, :],
            other=0.0,
            eviction_policy="evict_first",
        )

    # Issue the row-invariant weight loads before the prefix store so they are
    # not ordered behind it.
    if EARLY_W > 0 and num_blocks > 0:
        early_norm_w = tl.load(norm_weight_ptr + d_offsets, mask=d_mask, other=0.0)
        early_qk_w = tl.load(qk_weight_ptr + d_offsets, mask=d_mask, other=0.0)
    if EARLY_W > 1 and APPLY_OUTPUT_NORM:
        early_out_w = tl.load(
            output_norm_weight_ptr + d_offsets, mask=d_mask, other=0.0
        )
    updated_prefix = tl.load(
        prefix_ptr + row_idx * stride_prefix_m + d_offsets,
        mask=d_mask,
        other=0.0,
        cache_modifier=CM_P,
    ).to(tl.float32)
    if HAS_DELTA:
        delta = tl.load(
            delta_ptr + row_idx * stride_delta_m + d_offsets,
            mask=d_mask,
            other=0.0,
            cache_modifier=CM_D,
        ).to(tl.float32)
        updated_prefix += delta
        # Match the BF16 prefix-add result before using it as a residual source.
        updated_prefix = updated_prefix.to(prefix_ptr.dtype.element_ty).to(tl.float32)
    # LATE_ST: store the prefix / block row after the source mix, unless the
    # rewritten block row is itself one of the mixed sources.
    LATE: tl.constexpr = (LATE_ST > 0) and not (
        WRITE_BLOCK and block_write_idx < num_blocks
    )
    if HAS_DELTA and not LATE:
        tl.store(
            prefix_ptr + row_idx * stride_prefix_m + d_offsets,
            updated_prefix,
            mask=d_mask,
            cache_modifier=SM_P,
        )
    if WRITE_BLOCK and not LATE:
        tl.store(
            blocks_ptr
            + row_idx * stride_block_m
            + block_write_idx * stride_block_r
            + d_offsets,
            updated_prefix,
            mask=d_mask,
            cache_modifier=SM_B,
        )
    # With only the prefix source, the AttnRes softmax is exactly one.
    if num_blocks == 0:
        mixed = updated_prefix
    else:
        # Reloading avoids keeping the full prefix vector live across the loop.
        # Decode (RECIP) only needs the barrier when the rewritten block row is
        # one of the mixed sources.
        if HAS_DELTA and (not RECIP or (WRITE_BLOCK and block_write_idx < num_blocks)):
            tl.debug_barrier()
        if EARLY_W > 0:
            input_qk_weight = early_norm_w.to(tl.float32) * early_qk_w.to(tl.float32)
        else:
            input_qk_weight = tl.load(
                norm_weight_ptr + d_offsets, mask=d_mask, other=0.0
            ).to(tl.float32) * tl.load(
                qk_weight_ptr + d_offsets, mask=d_mask, other=0.0
            ).to(tl.float32)
        max_logit = tl.full((), -float("inf"), tl.float32)
        denominator = tl.zeros((), tl.float32)
        mixed = tl.zeros((BLOCK_D,), tl.float32)

        num_sources = num_blocks + 1
        row_ptrs = blocks_ptr + row_idx * stride_block_m + d_offsets[None, :]
        if PREFETCH > 0:
            # Keep the next source tile in flight (in registers) while the
            # current one is reduced.
            first_offsets = tl.arange(0, BLOCK_L)
            if not EARLY_FIRST:
                next_tile = tl.load(
                    row_ptrs + first_offsets[:, None] * stride_block_r,
                    mask=(first_offsets < num_blocks)[:, None] & d_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
        # TAIL_REM > 0 peels the last, partial source tile (the prefix last)
        # out of the loop.
        NUM_LOOP_TILES: tl.constexpr = (
            num_blocks + 1 - TAIL_REM + BLOCK_L - 1
        ) // BLOCK_L
        for source_tile in tl.range(0, NUM_LOOP_TILES, num_stages=LOOP_NS):
            source_offsets = source_tile * BLOCK_L + tl.arange(0, BLOCK_L)
            source_mask = source_offsets < num_sources
            is_prefix = source_offsets == num_blocks
            if PREFETCH > 0:
                current_tile = next_tile
                ahead_offsets = source_offsets + BLOCK_L
                next_tile = tl.load(
                    row_ptrs + ahead_offsets[:, None] * stride_block_r,
                    mask=(ahead_offsets < num_blocks)[:, None] & d_mask[None, :],
                    other=0.0,
                    eviction_policy="evict_first",
                )
                block_values = current_tile.to(tl.float32)
            else:
                block_ptrs = (
                    blocks_ptr
                    + row_idx * stride_block_m
                    + source_offsets[:, None] * stride_block_r
                    + d_offsets[None, :]
                )
                block_values = tl.load(
                    block_ptrs,
                    mask=(source_mask[:, None] & ~is_prefix[:, None] & d_mask[None, :]),
                    other=0.0,
                    eviction_policy="evict_first",
                    cache_modifier=CM_B,
                ).to(tl.float32)
            values = tl.where(is_prefix[:, None], updated_prefix[None, :], block_values)
            reciprocal_std = tl.rsqrt(
                tl.sum(values * values, axis=1) * (1.0 / hidden_size) + eps
            )
            dots = tl.sum(values * input_qk_weight[None, :], axis=1)
            logits = dots * reciprocal_std
            scores = tl.where(source_mask, logits, -float("inf"))

            new_max_logit = tl.maximum(max_logit, tl.max(scores, axis=0))
            old_scale = tl.exp(max_logit - new_max_logit)
            if TAIL_REM > 0:
                block_scales = tl.exp(
                    _pin_exp_arg(
                        dots,
                        reciprocal_std,
                        new_max_logit,
                        source_mask,
                        tl.arange(0, BLOCK_L),
                        CMASK,
                    )
                )
            else:
                block_scales = tl.exp(scores - new_max_logit)
            denominator = denominator * old_scale + tl.sum(block_scales, axis=0)
            mixed = mixed * old_scale + tl.sum(block_scales[:, None] * values, axis=0)
            max_logit = new_max_logit

        # Issue the output-norm weight load at the loop exit so it overlaps the
        # division and the sum of squares.
        if OUT_W_AT_EXIT > 0 and APPLY_OUTPUT_NORM:
            exit_out_w = tl.load(
                output_norm_weight_ptr + d_offsets, mask=d_mask, other=0.0
            )
        if TAIL_REM > 0:
            TAIL_R: tl.constexpr = 2 if TAIL_REM <= 2 else 4
            TAIL_START: tl.constexpr = num_blocks + 1 - TAIL_REM
            tail_offsets = TAIL_START + tl.arange(0, TAIL_R)
            tail_is_prefix = tail_offsets == num_blocks
            tail_blocks = tl.load(
                row_ptrs + tail_offsets[:, None] * stride_block_r,
                mask=((tail_offsets < num_blocks)[:, None] & d_mask[None, :]),
                other=0.0,
                eviction_policy="evict_first",
            ).to(tl.float32)
            tail_values = tl.where(
                tail_is_prefix[:, None], updated_prefix[None, :], tail_blocks
            )
            tail_rstd = tl.rsqrt(
                tl.sum(tail_values * tail_values, axis=1) * (1.0 / hidden_size) + eps
            )
            tail_dots = tl.sum(tail_values * input_qk_weight[None, :], axis=1)
            tail_logits = tail_dots * tail_rstd
            if TAIL_R > TAIL_REM:
                tail_scores = tl.where(
                    tail_offsets < num_sources, tail_logits, -float("inf")
                )
            else:
                tail_scores = tail_logits
            tail_max = tl.maximum(max_logit, tl.max(tail_scores, axis=0))
            tail_old_scale = tl.exp(max_logit - tail_max)
            tail_scales = tl.exp(
                _pin_exp_arg(
                    tail_dots,
                    tail_rstd,
                    tail_max,
                    tail_offsets < num_sources,
                    tl.arange(0, TAIL_R),
                    CMASK,
                )
            )
            tail_mix = tl.sum(tail_scales[:, None] * tail_values, axis=0)
            denominator = tl.fma(
                denominator, tail_old_scale, tl.sum(tail_scales, axis=0)
            )
            mixed = tl.fma(mixed, tail_old_scale, tail_mix)
            max_logit = tail_max

        if RECIP:
            # One reciprocal per row instead of a division per element.
            mixed *= 1.0 / denominator
        else:
            mixed /= denominator
    output = mixed
    if LATE:
        if HAS_DELTA:
            tl.store(
                prefix_ptr + row_idx * stride_prefix_m + d_offsets,
                updated_prefix,
                mask=d_mask,
                cache_modifier=SM_P,
            )
        if WRITE_BLOCK:
            tl.store(
                blocks_ptr
                + row_idx * stride_block_m
                + block_write_idx * stride_block_r
                + d_offsets,
                updated_prefix,
                mask=d_mask,
                cache_modifier=SM_B,
            )

    if APPLY_OUTPUT_NORM:
        if TAIL_REM > 2:
            # Masked lanes of mixed are exactly 0, so no select is needed.
            output_reciprocal_std = tl.rsqrt(
                tl.sum(mixed * mixed, axis=0) * (1.0 / hidden_size) + output_norm_eps
            )
        else:
            output_reciprocal_std = tl.rsqrt(
                tl.sum(tl.where(d_mask, mixed * mixed, 0.0), axis=0)
                * (1.0 / hidden_size)
                + output_norm_eps
            )
        if EARLY_W > 1:
            output_norm_weight = early_out_w.to(tl.float32)
        elif OUT_W_AT_EXIT > 0 and num_blocks > 0:
            output_norm_weight = exit_out_w.to(tl.float32)
        else:
            output_norm_weight = tl.load(
                output_norm_weight_ptr + d_offsets, mask=d_mask, other=0.0
            ).to(tl.float32)
        output = mixed * output_reciprocal_std * output_norm_weight
    if QUANT_MAX > 0:
        # Preserve the rounding of the original BF16 output before quantizing.
        output = output.to(prefix_ptr.dtype.element_ty).to(tl.float32)
        amax = tl.max(tl.where(d_mask, tl.abs(output), 0.0), axis=0)
        scale = tl.maximum(amax, 1e-10) * (1.0 / QUANT_MAX)
        inv_scale = 1.0 / scale
        output = tl.minimum(tl.maximum(output * inv_scale, -QUANT_MAX), QUANT_MAX)
        tl.store(output_scale_ptr + row_idx, scale, cache_modifier=SM_O)
    tl.store(
        output_ptr + row_idx * stride_output_m + d_offsets,
        output,
        mask=d_mask,
        cache_modifier=SM_O,
    )


# Gluon decode kernels. They compute the same per-source reductions in the
# same association as the Triton kernel (in-thread, then in-warp, then
# cross-warp), but issue every global load at entry and move all cross-warp
# partials through one LDS buffer and one barrier, instead of one block-wide
# reduction (and barrier) per source quantity.


@gluon.jit
def _gl_opaque(x):
    return gl.inline_asm_elementwise(
        "v_mov_b32 $0, $1", "=v,v", [x], dtype=gl.float32, is_pure=True, pack=1
    )


@gluon.jit
def _gl_thread_partial(x, R: gl.constexpr):
    # [R, 8192] -> in-thread partials [R, 8 warps, 64 lanes], in the same
    # in-thread order as tl.sum(axis=1).
    x = gl.reshape(x, [R, 2, 8, 64, 8])
    x = gl.permute(x, [0, 2, 3, 1, 4])
    x = gl.reshape(x, [R, 8, 64, 16])
    return gl.sum(x, axis=3)


@gluon.jit
def _gl_xwarp_tree(x, QP: gl.constexpr):
    # [QP, 8 warps, 64 lanes] -> [QP] totals in tl.sum's association: the
    # in-warp reduce (lane bits b3, b2, b1, b0, b4, b5), then the cross-warp
    # butterfly (warp bits w2, w1, w0).
    x = gl.reshape(x, [QP, 8, 2, 2, 2, 2, 2, 2])
    x = gl.sum(x, axis=4)
    x = gl.sum(x, axis=4)
    x = gl.sum(x, axis=4)
    x = gl.sum(x, axis=4)
    x = gl.sum(x, axis=3)
    x = gl.sum(x, axis=2)
    x = gl.reshape(x, [QP, 2, 2, 2])
    x = gl.sum(x, axis=1)
    x = gl.sum(x, axis=1)
    return gl.sum(x, axis=1)


@gluon.jit
def _gl_exp_rows(x, rows, FZR: gl.constexpr):
    # exp(x) written out as the backend lowers tl.exp (exp2 of x * log2(e),
    # with the +64 / 2^-64 rescue below -126), one row per lane. The row whose
    # bit is set in FZR fuses the rescue offset into the product.
    l2e = gl.full(x.shape, 1.4426950216293335, gl.float32, x.type.layout)
    t = x * l2e
    need = t < -126.0
    adj = gl.where(
        need,
        gl.full(x.shape, 64.0, gl.float32, x.type.layout),
        gl.full(x.shape, 0.0, gl.float32, x.type.layout),
    )
    k = gl.where(
        need,
        gl.full(x.shape, -64, gl.int32, x.type.layout),
        gl.full(x.shape, 0, gl.int32, x.type.layout),
    )
    a = gl.inline_asm_elementwise(
        "v_add_f32 $0, $1, $2",
        "=v,v,v",
        [t, adj],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )
    if FZR != 0:
        a = gl.where(((FZR >> rows) & 1) != 0, gl.fma(x, l2e, adj), a)
    y = gl.inline_asm_elementwise(
        "v_exp_f32 $0, $1", "=v,v", [a], dtype=gl.float32, is_pure=True, pack=1
    )
    return gl.inline_asm_elementwise(
        "v_ldexp_f32 $0, $1, $2",
        "=v,v,v",
        [y, k],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _attn_res_decode_gluon_kernel(
    prefix_ptr,
    delta_ptr,
    blocks_ptr,
    norm_weight_ptr,
    qk_weight_ptr,
    output_norm_weight_ptr,
    output_ptr,
    stride_prefix_m: gl.constexpr,
    stride_delta_m: gl.constexpr,
    stride_block_m: gl.constexpr,
    stride_block_r: gl.constexpr,
    stride_output_m: gl.constexpr,
    NB: gl.constexpr,
    hidden_size: gl.constexpr,
    block_write_idx: gl.constexpr,
    eps: gl.constexpr,
    output_norm_eps: gl.constexpr,
    HAS_DELTA: gl.constexpr,
    WRITE_BLOCK: gl.constexpr,
    APPLY_OUTPUT_NORM: gl.constexpr,
    CM: gl.constexpr,
):
    """Decode AttnRes for 4 <= NB <= 8 blocks, 8 warps, one row per program.

    Same contract as _attn_res_kernel for the inputs _use_gluon_decode()
    admits: bf16 prefix, delta and blocks, no fp8 output, fewer than 256
    rows, 4096 < hidden_size <= 8192 (BLOCK_D is fixed at 8192), and a
    rewritten block row that is not a mixed source (block_write_idx >= NB).
    Masked buffer loads read 0 through the hardware bounds check. Sources and
    tiling follow the Triton BLOCK_L=4 loop with the peeled tail: one or two
    full 4-source tiles, then REM sources with the prefix last. CM is
    _CMASK[NB].
    """
    BLOCK_D: gl.constexpr = 8192
    NFULL: gl.constexpr = 2 if NB == 8 else 1  # full 4-source tiles
    TS: gl.constexpr = 4 * NFULL  # first tail source
    REM: gl.constexpr = NB + 1 - TS  # tail sources, prefix last
    # A 3-source tail (nb6) is carried as a 2-row block tile plus the prefix.
    S3: gl.constexpr = REM == 3
    TR: gl.constexpr = 1 if REM == 1 else (2 if (REM <= 2 or S3) else 4)
    TB: gl.constexpr = NB - TS  # tail block rows
    L2: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [1, 8], [1, 0])
    SD: gl.constexpr = gl.SliceLayout(0, L2)
    SL: gl.constexpr = gl.SliceLayout(1, L2)
    row_idx = gl.program_id(0).to(gl.int64)
    d_offsets = gl.max_contiguous(gl.arange(0, BLOCK_D, layout=SD), BLOCK_D)
    d_mask = d_offsets < hidden_size
    row_ptr = blocks_ptr + row_idx * stride_block_m
    pre_base = prefix_ptr + row_idx * stride_prefix_m
    lane4 = gl.arange(0, 4, layout=SL)
    lanet = gl.arange(0, TR, layout=SL)
    # Every global load up front, buffer-addressed. Masked lanes are dropped
    # by the buffer bounds check and read as 0.
    raw0 = gl.amd.cdna4.buffer_load(
        row_ptr,
        lane4[:, None] * stride_block_r + d_offsets[None, :],
        mask=d_mask[None, :] & (lane4 < 4)[:, None],
    )
    if NFULL == 2:
        raw1 = gl.amd.cdna4.buffer_load(
            row_ptr,
            (lane4 + 4)[:, None] * stride_block_r + d_offsets[None, :],
            mask=d_mask[None, :] & (lane4 < 4)[:, None],
        )
    if TB > 0:
        rawt = gl.amd.cdna4.buffer_load(
            row_ptr,
            (lanet + TS)[:, None] * stride_block_r + d_offsets[None, :],
            mask=d_mask[None, :] & (lanet < TB)[:, None],
        )
    src = gl.amd.cdna4.buffer_load(pre_base, d_offsets, mask=d_mask).to(gl.float32)
    if HAS_DELTA:
        dlt = gl.amd.cdna4.buffer_load(
            delta_ptr + row_idx * stride_delta_m, d_offsets, mask=d_mask
        ).to(gl.float32)
        src = (src + dlt).to(prefix_ptr.dtype.element_ty).to(gl.float32)
    qkw = gl.amd.cdna4.buffer_load(norm_weight_ptr, d_offsets, mask=d_mask).to(
        gl.float32
    ) * gl.amd.cdna4.buffer_load(qk_weight_ptr, d_offsets, mask=d_mask).to(gl.float32)
    if APPLY_OUTPUT_NORM:
        out_norm_w = gl.amd.cdna4.buffer_load(
            output_norm_weight_ptr, d_offsets, mask=d_mask
        ).to(gl.float32)
    # The rewritten block row is never a mixed source (_use_gluon_decode).
    if HAS_DELTA:
        gl.amd.cdna4.buffer_store(
            src.to(prefix_ptr.dtype.element_ty), pre_base, d_offsets, mask=d_mask
        )
    if WRITE_BLOCK:
        gl.amd.cdna4.buffer_store(
            src.to(blocks_ptr.dtype.element_ty),
            row_ptr,
            block_write_idx * stride_block_r + d_offsets,
            mask=d_mask,
        )
    v0 = raw0.to(gl.float32)
    if S3:
        vt = rawt.to(gl.float32)
        vp = src[None, :]
    elif TB > 0:
        vt = gl.where((lanet == TB)[:, None], src[None, :], rawt.to(gl.float32))
    else:
        vt = src[None, :]
    # LDS slots: sum(v^2) of source r at slot r, <v, w> at slot H2 + r.
    QP: gl.constexpr = 16 if NB + 1 <= 8 else 32
    H2: gl.constexpr = QP // 2
    # The in-warp stage goes through an LDS transpose: each lane writes its
    # in-thread partial of every source quantity once; each thread then
    # reduces one (quantity, warp) row of 64 lane partials.
    tr = gl.allocate_shared_memory(
        gl.float32,
        [QP, 8, 64],
        gl.PaddedSharedLayout.with_identity_for([[64, 4]], [QP, 8, 64], [2, 1, 0]),
    )
    tr.slice(0, 4).store(_gl_thread_partial(v0 * v0, 4))
    tr.slice(H2, 4).store(_gl_thread_partial(v0 * qkw[None, :], 4))
    if NFULL == 2:
        v1 = raw1.to(gl.float32)
        tr.slice(4, 4).store(_gl_thread_partial(v1 * v1, 4))
        tr.slice(H2 + 4, 4).store(_gl_thread_partial(v1 * qkw[None, :], 4))
    tr.slice(TS, TR).store(_gl_thread_partial(vt * vt, TR))
    tr.slice(H2 + TS, TR).store(_gl_thread_partial(vt * qkw[None, :], TR))
    if S3:
        tr.slice(TS + TR, 1).store(_gl_thread_partial(vp * vp, 1))
        tr.slice(H2 + TS + TR, 1).store(_gl_thread_partial(vp * qkw[None, :], 1))
    gl.barrier()
    LT: gl.constexpr = gl.BlockedLayout(
        [1, 1, QP], [QP // 8, 8, 64 // QP], [8, 1, 1], [2, 1, 0]
    )
    tot = gl.allocate_shared_memory(
        gl.float32, [2 * QP], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    # Allocated while `tot` is live so the two never share LDS.
    eb = gl.allocate_shared_memory(
        gl.float32, [H2], gl.SwizzledSharedLayout(1, 1, 1, [0])
    )
    tsum = _gl_xwarp_tree(tr.load(LT), QP)
    # Per-source reciprocal std, taken once by the owning warp before the
    # broadcast (the <v, w> slots hold don't-cares).
    tot.slice(0, QP).store(tsum)
    tot.slice(QP, QP).store(
        gl.rsqrt(
            gl.fma(
                tsum,
                gl.full(tsum.shape, 1.0 / hidden_size, gl.float32, tsum.type.layout),
                gl.full(tsum.shape, eps, gl.float32, tsum.type.layout),
            )
        )
    )
    gl.barrier()
    dd0 = tot.slice(H2, 4).load(SL)
    if NFULL == 2:
        dd1 = tot.slice(H2 + 4, 4).load(SL)
    ddt = tot.slice(H2 + TS, TR).load(SL)
    r0 = tot.slice(QP, 4).load(SL)
    if NFULL == 2:
        r1 = tot.slice(QP + 4, 4).load(SL)
    rt = tot.slice(QP + TS, TR).load(SL)
    # Running maxima of the online softmax (tile 0, tile 1, tail).
    m0 = gl.max(dd0 * r0, axis=0)
    mprev = m0
    if NFULL == 2:
        m1 = gl.maximum(m0, gl.max(dd1 * r1, axis=0))
        mprev = m1
    if S3:
        ddp = tot.slice(H2 + TS + TR, 1).load(SL)
        rp = tot.slice(QP + TS + TR, 1).load(SL)
        mt = gl.maximum(
            mprev, gl.maximum(gl.max(ddt * rt, axis=0), gl.max(ddp * rp, axis=0))
        )
    else:
        mt = gl.maximum(mprev, gl.max(ddt * rt, axis=0))
    oldt = gl.exp(mprev - mt)
    # Softmax scales one source row per lane (with the row's CMASK contraction
    # and tile maximum), then back to every thread through LDS.
    LR: gl.constexpr = gl.BlockedLayout([1], [64], [8], [0])
    rows = gl.arange(0, H2, layout=LR)
    ddl = tot.slice(H2, H2).load(LR)
    rl = tot.slice(QP, H2).load(LR)
    if NFULL == 2:
        mrow = gl.where(rows < 4, m0, gl.where(rows < 8, m1, mt))
        CMR: gl.constexpr = CM | (CM << 4) | ((CM & ((1 << REM) - 1)) << 8)
    else:
        mrow = gl.where(rows < 4, m0, mt)
        CMR: gl.constexpr = CM | ((CM & ((1 << REM) - 1)) << 4)  # type: ignore
    ALLR: gl.constexpr = (1 << (NB + 1)) - 1
    nmx = gl.full(ddl.shape, 0.0, gl.float32, ddl.type.layout) - mrow
    if (CMR & ALLR) == 0:
        argl = _gl_opaque(ddl * rl) - mrow
    elif (CMR & ALLR) == ALLR:
        argl = gl.fma(ddl, rl, nmx)
    else:
        argl = gl.where(
            ((CMR >> rows) & 1) != 0,
            gl.fma(ddl, rl, nmx),
            _gl_opaque(ddl * rl) - mrow,
        )
    eb.store(_gl_exp_rows(argl, rows, (1 << NB) if (REM == 1 or REM == 3) else 0))
    gl.barrier()
    e0 = eb.slice(0, 4).load(SL)
    if NFULL == 2:
        e1 = eb.slice(4, 4).load(SL)
    et = eb.slice(TS, TR).load(SL)
    if S3:
        ep = eb.slice(TS + TR, 1).load(SL)

    # Tile 0 (sources 0..3). The first-tile "0 * old_scale" terms are exactly
    # +0 and are dropped.
    den = gl.sum(e0, axis=0)
    if TR == 1 or S3:
        mixed = gl.sum(e0[:, None] * v0, axis=0)
    else:
        mixed = gl.sum(e0[:, None] * v0, axis=0) + 0.0
    if NFULL == 2:
        # Tile 1 (sources 4..7).
        old1 = gl.exp(m0 - m1)
        den = den * old1 + gl.sum(e1, axis=0)
        mixed = mixed * old1 + gl.sum(e1[:, None] * v1, axis=0)
    # Tail (blocks TS.., then the prefix).
    if S3:
        # Same pairwise association as the 4-row tile with its all-zero pad
        # row: scales (e0 + e2) + e1, mix (rows 0, 1) + (row 2 + 0).
        eps_ = gl.sum(ep, axis=0)
        tmix = gl.sum(et[:, None] * vt, axis=0) + (
            gl.sum(ep[:, None] * vp, axis=0) + 0.0
        )
        den = gl.fma(den, oldt, gl.sum(gl.where(lanet == 0, et + eps_, et), axis=0))
    elif TR == 1:
        # The dropped pad row contributed exp(-inf) * 0 = +0.
        tmix = gl.sum(et[:, None] * vt, axis=0) + 0.0
    else:
        tmix = gl.sum(et[:, None] * vt, axis=0)
    if not S3:
        den = gl.fma(den, oldt, gl.sum(et, axis=0))
    mixed = gl.fma(mixed, oldt, tmix)
    mixed *= 1.0 / den
    res = mixed
    if APPLY_OUTPUT_NORM:
        # Masked lanes of mixed are exactly 0, so no select is needed.
        orstd = gl.rsqrt(
            gl.sum(mixed * mixed, axis=0) * (1.0 / hidden_size) + output_norm_eps
        )
        res = mixed * orstd * out_norm_w
    gl.amd.cdna4.buffer_store(
        res.to(output_ptr.dtype.element_ty),
        output_ptr + row_idx * stride_output_m,
        d_offsets,
        mask=d_mask,
    )


@gluon.jit
def _gl_warp_partials(x):
    # [1, 8192] in BlockedLayout([1, 8], [1, 64], [1, 4]) -> [1, 4 warps]:
    # in-thread then in-warp partials, same tree as tl.sum(axis=1).
    x = gl.reshape(x, [1, 4, 4, 64, 8])
    x = gl.permute(x, [0, 2, 3, 1, 4])
    x = gl.reshape(x, [1, 4, 64, 32])
    return gl.sum(gl.sum(x, axis=3), axis=2)


@gluon.jit
def _gl_warp_fold(buf, q: gl.constexpr, LW: gl.constexpr):
    # One quantity's [1, 4] warp partials -> scalar, in tl.sum's cross-warp
    # order (w0 + w2) + (w1 + w3).
    v = gl.reshape(buf.slice(q, 1).load(LW), [1, 2, 2])
    v = gl.sum(gl.sum(v, axis=1), axis=1)
    return gl.sum(v, axis=0)


@gluon.jit
def _attn_res_nb1_gluon_kernel(
    prefix_ptr,
    delta_ptr,
    blocks_ptr,
    norm_weight_ptr,
    qk_weight_ptr,
    output_norm_weight_ptr,
    output_ptr,
    stride_prefix_m: gl.constexpr,
    stride_delta_m: gl.constexpr,
    stride_block_m: gl.constexpr,
    stride_block_r: gl.constexpr,
    stride_output_m: gl.constexpr,
    hidden_size: gl.constexpr,
    block_write_idx: gl.constexpr,
    eps: gl.constexpr,
    output_norm_eps: gl.constexpr,
    HAS_DELTA: gl.constexpr,
    WRITE_BLOCK: gl.constexpr,
    APPLY_OUTPUT_NORM: gl.constexpr,
):
    """Decode AttnRes for 1 block, 4 warps, one row per program.

    The Triton two-source loop, unrolled. Admitted by _use_gluon_decode()
    under the same conditions as the 4-8 block kernel, except
    6144 < hidden_size <= 8192 and block_write_idx != 0.
    """
    BLOCK_D: gl.constexpr = 8192
    L: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [1, 4], [1, 0])
    SD: gl.constexpr = gl.SliceLayout(0, L)
    LW: gl.constexpr = gl.BlockedLayout([1, 4], [64, 1], [4, 1], [1, 0])
    row_idx = gl.program_id(0).to(gl.int64)
    d_offsets = gl.max_contiguous(gl.arange(0, BLOCK_D, layout=SD), BLOCK_D)
    d_mask = d_offsets < hidden_size
    row_ptr = blocks_ptr + row_idx * stride_block_m
    pre_base = prefix_ptr + row_idx * stride_prefix_m
    # Every global load up front (block row first).
    raw0 = gl.amd.cdna4.buffer_load(
        row_ptr, d_offsets[None, :], mask=d_mask[None, :], other=0.0
    )
    nw = gl.amd.cdna4.buffer_load(norm_weight_ptr, d_offsets, mask=d_mask, other=0.0)
    qw = gl.amd.cdna4.buffer_load(qk_weight_ptr, d_offsets, mask=d_mask, other=0.0)
    src = gl.amd.cdna4.buffer_load(pre_base, d_offsets, mask=d_mask, other=0.0).to(
        gl.float32
    )
    if HAS_DELTA:
        dlt = gl.amd.cdna4.buffer_load(
            delta_ptr + row_idx * stride_delta_m, d_offsets, mask=d_mask, other=0.0
        ).to(gl.float32)
    if APPLY_OUTPUT_NORM:
        out_norm_w = gl.amd.cdna4.buffer_load(
            output_norm_weight_ptr, d_offsets, mask=d_mask, other=0.0
        )
    if HAS_DELTA:
        src = src + dlt
        src_bf = src.to(prefix_ptr.dtype.element_ty)
        src = src_bf.to(gl.float32)
    qkw = (nw.to(gl.float32) * qw.to(gl.float32))[None, :]
    v0 = raw0.to(gl.float32)
    v1 = src[None, :]
    # The four source quantities (and later the output sum of squares) cross
    # warps through one small LDS buffer.
    buf = gl.allocate_shared_memory(
        gl.float32, [8, 4], gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
    )
    buf.slice(0, 1).store(_gl_warp_partials(v0 * v0))
    buf.slice(1, 1).store(_gl_warp_partials(v0 * qkw))
    buf.slice(2, 1).store(_gl_warp_partials(v1 * v1))
    buf.slice(3, 1).store(_gl_warp_partials(v1 * qkw))
    gl.barrier()
    ss0 = _gl_warp_fold(buf, 0, LW)
    dd0 = _gl_warp_fold(buf, 1, LW)
    ss1 = _gl_warp_fold(buf, 2, LW)
    dd1 = _gl_warp_fold(buf, 3, LW)
    # Source 0 (block row 0), then source 1 (the prefix).
    max_logit = -float("inf")
    denominator = 0.0
    r0 = gl.rsqrt(ss0 * (1.0 / hidden_size) + eps)
    l0 = dd0 * r0
    m0 = gl.maximum(max_logit, l0)
    old0 = gl.exp(max_logit - m0)
    e0 = gl.exp(l0 - m0)
    denominator = denominator * old0 + e0
    mixed = gl.zeros((BLOCK_D,), gl.float32, SD) * old0 + gl.sum(e0 * v0, axis=0)
    r1 = gl.rsqrt(ss1 * (1.0 / hidden_size) + eps)
    l1 = dd1 * r1
    m1 = gl.maximum(m0, l1)
    old1 = gl.exp(m0 - m1)
    e1 = gl.exp(l1 - m1)
    denominator = denominator * old1 + e1
    mixed = mixed * old1 + gl.sum(e1 * v1, axis=0)
    mixed *= 1.0 / denominator
    res = mixed
    if APPLY_OUTPUT_NORM:
        # Masked lanes of mixed are exactly 0, so no select is needed.
        buf.slice(4, 1).store(_gl_warp_partials((mixed * mixed)[None, :]))
        gl.barrier()
        osum = _gl_warp_fold(buf, 4, LW)
        output_reciprocal_std = gl.rsqrt(osum * (1.0 / hidden_size) + output_norm_eps)
        res = mixed * output_reciprocal_std * out_norm_w.to(gl.float32)
    # The prefix / block-row stores come after the mix (the rewritten block
    # row is never source 0, see _use_gluon_decode).
    if HAS_DELTA:
        gl.store(
            prefix_ptr + row_idx * stride_prefix_m + d_offsets, src_bf, mask=d_mask
        )
    if WRITE_BLOCK:
        gl.store(
            row_ptr + block_write_idx * stride_block_r + d_offsets, src, mask=d_mask
        )
    gl.store(output_ptr + row_idx * stride_output_m + d_offsets, res, mask=d_mask)


def _use_gluon_decode(
    num_tokens: int,
    hidden_size: int,
    num_blocks: int,
    block_write_idx: int,
    quant_dtype: torch.dtype | None,
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
) -> bool:
    # Batch invariance needs one kernel for every batch size.
    if not (
        _USE_GLUON
        and not envs.VLLM_BATCH_INVARIANT
        and num_tokens < 256
        and quant_dtype is None
        and prefix.dtype == torch.bfloat16
        and blocks.dtype == torch.bfloat16
        and (delta is None or delta.dtype == torch.bfloat16)
    ):
        return False
    # The rewritten block row must not be one of the mixed sources.
    if num_blocks == 1:
        return 6144 < hidden_size <= 8192 and (
            block_write_idx < 0 or 1 <= block_write_idx < blocks.shape[1]
        )
    return (
        4 <= num_blocks <= 8
        and 4096 < hidden_size <= 8192
        and blocks.shape[1] >= num_blocks
        and (block_write_idx < 0 or num_blocks <= block_write_idx < blocks.shape[1])
    )


def attn_res(
    prefix: torch.Tensor,
    delta: torch.Tensor | None,
    blocks: torch.Tensor,
    norm_weight: torch.Tensor,
    qk_weight: torch.Tensor,
    output_norm_weight: torch.Tensor | None,
    num_blocks: int,
    block_write_idx: int,
    eps: float,
    output_norm_eps: float,
    *,
    quant_dtype: torch.dtype | None = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    num_tokens, hidden_size = prefix.shape
    assert prefix.stride(-1) == 1
    assert delta is None or delta.stride(-1) == 1
    assert blocks.stride(-1) == 1
    assert norm_weight.stride(-1) == 1
    assert qk_weight.stride(-1) == 1
    assert output_norm_weight is None or output_norm_weight.stride(-1) == 1
    if quant_dtype is not None:
        assert quant_dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
    output = torch.empty_like(
        prefix, dtype=quant_dtype or prefix.dtype, memory_format=torch.contiguous_format
    )
    scale = (
        torch.empty((num_tokens, 1), device=prefix.device, dtype=torch.float32)
        if quant_dtype is not None
        else None
    )
    if num_tokens == 0:
        return output if scale is None else (output, scale)

    if _use_gluon_decode(
        num_tokens,
        hidden_size,
        num_blocks,
        block_write_idx,
        quant_dtype,
        prefix,
        delta,
        blocks,
    ):
        args = (
            prefix,
            delta,
            blocks,
            norm_weight,
            qk_weight,
            output_norm_weight,
            output,
            prefix.stride(0),
            0 if delta is None else delta.stride(0),
            blocks.stride(0),
            blocks.stride(1),
            output.stride(0),
        )
        flags = dict(
            HAS_DELTA=delta is not None,
            WRITE_BLOCK=block_write_idx >= 0,
            APPLY_OUTPUT_NORM=output_norm_weight is not None,
        )
        if num_blocks == 1:
            _attn_res_nb1_gluon_kernel[(num_tokens,)](
                *args,
                hidden_size,
                block_write_idx,
                eps,
                output_norm_eps,
                **flags,
                num_warps=4,
            )
        else:
            _attn_res_decode_gluon_kernel[(num_tokens,)](
                *args,
                num_blocks,
                hidden_size,
                block_write_idx,
                eps,
                output_norm_eps,
                **flags,
                CM=_CMASK[num_blocks],
                num_warps=8,
            )
        return output

    # Source tiling helps decode, while one-source tiles scale better for prefill.
    if num_tokens >= 256 or num_blocks <= 1:
        block_l, num_warps = 1, 4
    else:
        block_l, num_warps = 4, 8
    options = (
        _gfx950_launch_options(num_tokens, num_blocks, block_l, quant_dtype is not None)
        if _ON_GFX950 and not envs.VLLM_BATCH_INVARIANT
        else {}
    )
    _attn_res_kernel[(num_tokens,)](
        prefix,
        delta,
        blocks,
        norm_weight,
        qk_weight,
        output_norm_weight,
        output,
        scale,
        prefix.stride(0),
        0 if delta is None else delta.stride(0),
        blocks.stride(0),
        blocks.stride(1),
        output.stride(0),
        num_blocks,
        hidden_size,
        block_write_idx,
        eps,
        output_norm_eps,
        HAS_DELTA=delta is not None,
        WRITE_BLOCK=block_write_idx >= 0,
        APPLY_OUTPUT_NORM=output_norm_weight is not None,
        QUANT_MAX=0.0 if quant_dtype is None else get_fp8_min_max()[1],
        BLOCK_L=block_l,
        BLOCK_D=triton.next_power_of_2(hidden_size),
        num_warps=num_warps,
        num_stages=2,
        **options,
    )
    return output if scale is None else (output, scale)
