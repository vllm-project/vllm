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
from vllm.triton_utils import tl, triton


def _on_gfx950() -> bool:
    # This module is also used on XPU, where vllm.platforms.rocm must not be
    # imported.
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


# The tuned launch options are only used on gfx950. Elsewhere the Triton
# kernel runs with the default launch options.
_ON_GFX950 = _on_gfx950()

# Decode rows of the BLOCK_L=4 source tile whose exp(logit - max) argument the
# compiler contracts into fma(dot, rstd, -max) in the plain tile loop, per
# num_blocks. The peeled decode tail reproduces it so that its results match
# the plain loop bit for bit.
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
