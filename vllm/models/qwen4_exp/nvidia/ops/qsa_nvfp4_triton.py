# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton QSA attention with the NVFP4 KV cache, used on SM11x-12x. The cache
layout is from `qsa_nvfp4._store_qat_row`: packed E2M1, then one E4M3 scale per
16 values."""

import functools

import torch

from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.models.qwen4_exp.nvidia.ops.qsa import (
    _qsa_merge_splitk_kernel,
    alloc_qsa_splitk_partials,
)
from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
    qsa_selected_tokens,
    qsa_selection_count,
    qsa_selection_width,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv


@triton.jit
def _e2m1_to_fp16(packed):
    """fp16 of the low (even-dim) and high (odd-dim) E2M1 nibble of each byte."""
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b8 b0, b1, b2, b3;
        .reg .b32 p0, p1, p2, p3;
        mov.b32 {b0, b1, b2, b3}, $4;
        cvt.rn.f16x2.e2m1x2 p0, b0;
        cvt.rn.f16x2.e2m1x2 p1, b1;
        cvt.rn.f16x2.e2m1x2 p2, b2;
        cvt.rn.f16x2.e2m1x2 p3, b3;
        prmt.b32 $0, p0, p1, 0x5410;
        prmt.b32 $1, p2, p3, 0x5410;
        prmt.b32 $2, p0, p1, 0x7632;
        prmt.b32 $3, p2, p3, 0x7632;
        }
        """,
        constraints="=r,=r,=r,=r,r",
        args=[packed],
        dtype=(tl.float16, tl.float16),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _e2m1_nibble_to_fp16(nibble):
    exponent = (nibble >> 1) & 3
    half_mantissa = (nibble & 1).to(tl.float16) * 0.5
    magnitude = tl.where(
        exponent == 0,
        half_mantissa,
        (1 << tl.maximum(exponent - 1, 0)).to(tl.float16) * (1.0 + half_mantissa),
    )
    return tl.where((nibble & 8) != 0, -magnitude, magnitude)


@triton.jit
def _load_qat_rows(rows, valid, HEAD_DIM: tl.constexpr, NATIVE_E2M1: tl.constexpr):
    """Even- and odd-dim FP16 halves of the `_store_qat_row` rows at `rows`,
    zeros where not `valid`. E2M1 times E4M3 is exact in FP16."""
    pairs = tl.arange(0, HEAD_DIM // 2)
    packed = tl.load(rows[:, None] + pairs[None, :], mask=valid[:, None], other=0)
    # One 16-byte load of the row's scales, broadcast to the 8 pairs each covers.
    scales = tl.load(
        rows[:, None] + HEAD_DIM // 2 + tl.arange(0, HEAD_DIM // 16)[None, :],
        mask=valid[:, None],
        other=0,
    ).to(tl.float8e4nv, bitcast=True)
    scales = tl.reshape(
        tl.broadcast_to(
            scales.to(tl.float16)[:, :, None], (rows.shape[0], HEAD_DIM // 16, 8)
        ),
        (rows.shape[0], HEAD_DIM // 2),
    )
    if NATIVE_E2M1:
        even, odd = _e2m1_to_fp16(packed)
    else:
        even = _e2m1_nibble_to_fp16(packed & 0xF)
        odd = _e2m1_nibble_to_fp16(packed >> 4)
    return even * scales, odd * scales


# positions/token_to_req are one scalar load per row and arrive as row slices
# at any offset (e.g. prefill rows after decode): no alignment specialization.
@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_ptr", "token_to_req_ptr"],
)
def _qsa_nvfp4_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    positions_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    output_gate_ptr,
    softmax_scale,
    stride_q_row,
    stride_q_head,
    stride_kv_block,
    stride_kv_token,
    stride_kv_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NATIVE_E2M1: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    """Split-K sparse GQA over an NVFP4 cache in even/odd-dim halves: scores =
    Q_even K_even + Q_odd K_odd, O = [P V_even, P V_odd]. Joining the halves
    before tl.dot(P, V) miscompiles in Triton 3.8 at BLOCK_N 16."""
    HALF: tl.constexpr = HEAD_DIM // 2
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    position = tl.load(positions_ptr + row)
    valid_count = qsa_selection_count(position, BLOCK_TOPK, COMPRESS_RATIO)

    head_offsets = tl.arange(0, BLOCK_M)
    pair_offsets = tl.arange(0, HALF)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    head_mask = head_offsets[:, None] < GROUP_SIZE
    # FP16 holds BF16 Q exactly in its normal range.
    q_even_ptrs = (
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + 2 * pair_offsets[None, :]
    )
    query_even = tl.load(q_even_ptrs, mask=head_mask, other=0.0).to(tl.float16)
    query_odd = tl.load(q_even_ptrs + 1, mask=head_mask, other=0.0).to(tl.float16)
    score_scale = softmax_scale * 1.4426950408889634

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_even = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)
    acc_odd = tl.zeros((BLOCK_M, HALF), dtype=tl.float32)

    k_head_ptr = k_cache_ptr + kv_head * stride_kv_head
    v_head_ptr = v_cache_ptr + kv_head * stride_kv_head
    for tile in range(split_id, tl.cdiv(valid_count, BLOCK_N), NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        selected_token = qsa_selected_tokens(
            indices_ptr + row * stride_indices_row,
            position,
            columns,
            BLOCK_TOPK,
            COMPRESS_RATIO,
        )
        safe_token = tl.maximum(selected_token, 0)
        valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)
        selected_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid &= selected_page < PAGE_TABLE_WIDTH
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # int64: the block stride spans every layer of the KV pool.
        token_offset = (
            tl.maximum(physical_page, 0).to(tl.int64) * stride_kv_block
            + page_offset * stride_kv_token
        )
        key_even, key_odd = _load_qat_rows(
            k_head_ptr + token_offset, valid, HEAD_DIM, NATIVE_E2M1
        )
        value_even, value_odd = _load_qat_rows(
            v_head_ptr + token_offset, valid, HEAD_DIM, NATIVE_E2M1
        )
        scores = tl.dot(query_even, key_even.T) + tl.dot(query_odd, key_odd.T)
        scores = tl.where(valid[None, :], scores * score_scale, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        probabilities_fp16 = probabilities.to(tl.float16)
        acc_even = tl.dot(probabilities_fp16, value_even, acc=acc_even * alpha[:, None])
        acc_odd = tl.dot(probabilities_fp16, value_odd, acc=acc_odd * alpha[:, None])
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = 1.0 / tl.maximum(normalizer, 1.0e-20)
    output_even = tl.where(has_values[:, None], acc_even * inv_normalizer[:, None], 0.0)
    output_odd = tl.where(has_values[:, None], acc_odd * inv_normalizer[:, None], 0.0)
    dim_offsets = tl.arange(0, HEAD_DIM)
    if NUM_SPLITS == 1:
        # BF16 attention-output rounding before the FP32 gate, as the merge.
        normalized_output = tl.reshape(
            tl.join(
                output_even.to(output_ptr.dtype.element_ty),
                output_odd.to(output_ptr.dtype.element_ty),
            ),
            (BLOCK_M, HEAD_DIM),
        )
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=head_mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output.to(tl.float32) * tl.sigmoid(output_gate),
            mask=head_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = split_id.to(tl.int64) * num_rows + row
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            tl.reshape(tl.join(output_even, output_odd), (BLOCK_M, HEAD_DIM)),
            mask=head_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_ptr", "token_to_req_ptr"],
)
def _qsa_nvfp4_kv_major_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    positions_ptr,
    block_table_ptr,
    token_to_req_ptr,
    output_ptr,
    output_gate_ptr,
    softmax_scale,
    stride_q_row,
    stride_q_head,
    stride_kv_block,
    stride_kv_token,
    stride_kv_head,
    stride_indices_row,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_cache_blocks,
    num_requests,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    NATIVE_E2M1: tl.constexpr,
) -> None:
    """Single-split `_qsa_nvfp4_splitk_kernel` with keys on the MMA M axis:
    S^T = K Q^T and O^T = V^T P^T. In the split-K kernel the 8-head GQA group
    is the M of m16n8k16 and is padded to 16, so half of its MMAs are wasted;
    here the group is the native N = 8. Same tiles, dequant, and online softmax;
    only the FP32 summation order of the softmax normalizer differs."""
    HALF: tl.constexpr = HEAD_DIM // 2
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    position = tl.load(positions_ptr + row)
    valid_count = qsa_selection_count(position, BLOCK_TOPK, COMPRESS_RATIO)

    head_offsets = tl.arange(0, BLOCK_M)
    pair_offsets = tl.arange(0, HALF)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    head_mask = head_offsets[None, :] < GROUP_SIZE
    # Q^T halves, [HALF, BLOCK_M]; FP16 holds BF16 Q exactly in its normal range.
    q_even_ptrs = (
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[None, :]) * stride_q_head
        + 2 * pair_offsets[:, None]
    )
    query_even = tl.load(q_even_ptrs, mask=head_mask, other=0.0).to(tl.float16)
    query_odd = tl.load(q_even_ptrs + 1, mask=head_mask, other=0.0).to(tl.float16)
    score_scale = softmax_scale * 1.4426950408889634

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_even = tl.zeros((HALF, BLOCK_M), dtype=tl.float32)
    acc_odd = tl.zeros((HALF, BLOCK_M), dtype=tl.float32)

    k_head_ptr = k_cache_ptr + kv_head * stride_kv_head
    v_head_ptr = v_cache_ptr + kv_head * stride_kv_head
    for tile in range(0, tl.cdiv(valid_count, BLOCK_N)):
        columns = tile * BLOCK_N + column_offsets
        selected_token = qsa_selected_tokens(
            indices_ptr + row * stride_indices_row,
            position,
            columns,
            BLOCK_TOPK,
            COMPRESS_RATIO,
        )
        safe_token = tl.maximum(selected_token, 0)
        valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)
        selected_page = safe_token // PAGE_SIZE
        page_offset = safe_token % PAGE_SIZE
        valid &= selected_page < PAGE_TABLE_WIDTH
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # int64: the block stride spans every layer of the KV pool.
        token_offset = (
            tl.maximum(physical_page, 0).to(tl.int64) * stride_kv_block
            + page_offset * stride_kv_token
        )
        key_even, key_odd = _load_qat_rows(
            k_head_ptr + token_offset, valid, HEAD_DIM, NATIVE_E2M1
        )
        value_even, value_odd = _load_qat_rows(
            v_head_ptr + token_offset, valid, HEAD_DIM, NATIVE_E2M1
        )
        # [BLOCK_N, BLOCK_M]: keys on axis 0, so the softmax reduces over it.
        scores = tl.dot(key_even, query_even) + tl.dot(key_odd, query_odd)
        scores = tl.where(valid[:, None], scores * score_scale, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=0))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[:, None], tl.math.exp2(scores - next_max[None, :]), 0.0
        )
        probabilities_fp16 = probabilities.to(tl.float16)
        acc_even = tl.dot(
            value_even.T, probabilities_fp16, acc=acc_even * alpha[None, :]
        )
        acc_odd = tl.dot(value_odd.T, probabilities_fp16, acc=acc_odd * alpha[None, :])
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=0)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = 1.0 / tl.maximum(normalizer, 1.0e-20)
    output_even = tl.where(
        has_values[:, None], tl.trans(acc_even) * inv_normalizer[:, None], 0.0
    )
    output_odd = tl.where(
        has_values[:, None], tl.trans(acc_odd) * inv_normalizer[:, None], 0.0
    )
    # BF16 attention-output rounding before the FP32 gate, as the split-K kernel.
    normalized_output = tl.reshape(
        tl.join(
            output_even.to(output_ptr.dtype.element_ty),
            output_odd.to(output_ptr.dtype.element_ty),
        ),
        (BLOCK_M, HEAD_DIM),
    )
    out_heads = first_head + head_offsets[:, None]
    out_mask = head_offsets[:, None] < GROUP_SIZE
    dim_offsets = tl.arange(0, HEAD_DIM)
    output_gate = tl.load(
        output_gate_ptr
        + row * stride_output_gate_row
        + out_heads * stride_output_gate_head
        + dim_offsets[None, :],
        mask=out_mask,
        other=0.0,
    ).to(tl.float32)
    tl.store(
        output_ptr
        + row * stride_output_row
        + out_heads * stride_output_head
        + dim_offsets[None, :],
        normalized_output.to(tl.float32) * tl.sigmoid(output_gate),
        mask=out_mask,
    )


_NUM_WARPS = 4
_CTAS_PER_SM = 3
# Keeps split launches at 3 CTAs per SM; the single-split kernel is faster
# uncapped.
_SPLIT_MAX_REGISTERS = 168
# Tuned on SM120. With 4 warps each takes 8 of the 32 keys on M, padded to 16 again.
_KV_MAJOR_NUM_WARPS = 2
_KV_MAJOR_NUM_STAGES = 4


@functools.cache
def _use_kv_major_kernel(group_size: int) -> bool:
    """Single-split launches use `_qsa_nvfp4_kv_major_kernel` where the 8-head
    group would be padded to MMA M = 16; tuned on SM120 only."""
    return group_size == 8 and current_platform.is_device_capability(120)


def _launch_config(
    num_rows: int, num_kv_heads: int, selection_width: int
) -> tuple[int, int]:
    """(BLOCK_N, NUM_SPLITS): power-of-two splits, up to 64 and one per tile,
    until the grid fills one wave."""
    # SM120 (GDDR7) is faster with 32-token tiles, GB10 (LPDDR5X) with 16. SM11x
    # (LPDDR5X) is untuned; 32-token tiles spill there.
    BLOCK_N = 32 if current_platform.is_device_capability(120) else 16
    num_sms = current_platform.num_compute_units()
    target = max(_CTAS_PER_SM * num_sms // (num_rows * num_kv_heads), 1)
    return BLOCK_N, min(
        1 << (target.bit_length() - 1), 64, cdiv(selection_width, BLOCK_N)
    )


def max_nvfp4_splitk_partial_rows(
    max_rows: int, *, num_kv_heads: int, block_topk: int, compress_ratio: int
) -> int:
    """Largest num_splits * num_rows that qsa_nvfp4_triton allocates partials
    for, over batches of 1..max_rows rows."""
    selection_width = qsa_selection_width(block_topk, compress_ratio)
    max_partial_rows = 0
    for num_rows in range(1, max_rows + 1):
        num_splits = _launch_config(num_rows, num_kv_heads, selection_width)[1]
        # A single split writes the output directly, without partials.
        if num_splits > 1:
            max_partial_rows = max(max_partial_rows, num_rows * num_splits)
    return max_partial_rows


def _launch(
    q,
    k,
    v,
    indices,
    table,
    token_to_req,
    positions,
    compress_ratio,
    out,
    gate,
    config: tuple[int, int],
    warmup: bool = False,
) -> None:
    """Run (or, with TritonWarmupTensor inputs and `warmup`, only compile) the
    split-K kernel and its merge, or the key-major kernel where it applies."""
    BLOCK_N, NUM_SPLITS = config
    num_rows, NUM_QUERY_HEADS, HEAD_DIM = q.shape
    num_kv_heads = k.shape[2]
    GROUP_SIZE = NUM_QUERY_HEADS // num_kv_heads
    partial_output = partial_lse = out
    if NUM_SPLITS > 1:
        if warmup:
            partial_output = TritonWarmupTensor(
                torch.float32, shape=(NUM_SPLITS, *q.shape)
            )
            partial_lse = TritonWarmupTensor(
                torch.float32, shape=(NUM_SPLITS, num_rows, NUM_QUERY_HEADS)
            )
        else:
            partial_output, partial_lse = alloc_qsa_splitk_partials(NUM_SPLITS, q)

    def launcher(kernel, grid):
        return functools.partial(kernel.warmup, grid=grid) if warmup else kernel[grid]

    if NUM_SPLITS == 1 and _use_kv_major_kernel(GROUP_SIZE):
        launcher(_qsa_nvfp4_kv_major_kernel, (num_rows, num_kv_heads))(
            q,
            k,
            v,
            indices,
            positions,
            table,
            token_to_req,
            out,
            gate,
            HEAD_DIM**-0.5,
            q.stride(0),
            q.stride(1),
            *k.stride()[:3],
            indices.stride(0),
            table.stride(0),
            out.stride(0),
            out.stride(1),
            gate.stride(0),
            gate.stride(1),
            k.shape[0],
            table.shape[0],
            BLOCK_TOPK=indices.shape[1],
            COMPRESS_RATIO=compress_ratio,
            PAGE_SIZE=k.shape[1],
            PAGE_TABLE_WIDTH=table.shape[1],
            GROUP_SIZE=GROUP_SIZE,
            HEAD_DIM=HEAD_DIM,
            BLOCK_M=triton.next_power_of_2(GROUP_SIZE),
            BLOCK_N=BLOCK_N,
            NATIVE_E2M1=current_platform.has_device_capability(100),
            num_warps=_KV_MAJOR_NUM_WARPS,
            num_stages=_KV_MAJOR_NUM_STAGES,
        )
        return

    use_pdl = NUM_SPLITS > 1 and current_platform.is_arch_support_pdl()
    launcher(_qsa_nvfp4_splitk_kernel, (num_rows, num_kv_heads, NUM_SPLITS))(
        q,
        k,
        v,
        indices,
        positions,
        table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        gate,
        HEAD_DIM**-0.5,
        q.stride(0),
        q.stride(1),
        *k.stride()[:3],
        indices.stride(0),
        table.stride(0),
        out.stride(0),
        out.stride(1),
        gate.stride(0),
        gate.stride(1),
        num_rows,
        k.shape[0],
        table.shape[0],
        BLOCK_TOPK=indices.shape[1],
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=k.shape[1],
        PAGE_TABLE_WIDTH=table.shape[1],
        GROUP_SIZE=GROUP_SIZE,
        HEAD_DIM=HEAD_DIM,
        NUM_QUERY_HEADS=NUM_QUERY_HEADS,
        NUM_SPLITS=NUM_SPLITS,
        BLOCK_M=triton.next_power_of_2(GROUP_SIZE),
        BLOCK_N=BLOCK_N,
        NATIVE_E2M1=current_platform.has_device_capability(100),
        num_warps=_NUM_WARPS,
        num_stages=2,
        maxnreg=_SPLIT_MAX_REGISTERS if NUM_SPLITS > 1 else None,
        launch_pdl=use_pdl,
    )
    if NUM_SPLITS > 1:
        launcher(_qsa_merge_splitk_kernel, (num_rows, NUM_QUERY_HEADS))(
            partial_output,
            partial_lse,
            out,
            gate,
            out.stride(0),
            out.stride(1),
            gate.stride(0),
            gate.stride(1),
            num_rows,
            HEAD_DIM=HEAD_DIM,
            NUM_QUERY_HEADS=NUM_QUERY_HEADS,
            NUM_SPLITS=NUM_SPLITS,
            BLOCK_SPLITS=triton.next_power_of_2(NUM_SPLITS),
            num_warps=2,
            num_stages=1,
            launch_pdl=use_pdl,
        )


def qsa_nvfp4_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    out: torch.Tensor,
    gate: torch.Tensor,
) -> None:
    """NVFP4 QSA paged attention with the Triton split-K kernel.

    `indices` holds `[rows, block_topk]` compressed block IDs, resolved
    through `table` at `positions`."""
    assert k.stride() == v.stride() and k.stride(3) == 1
    if not q.shape[0]:
        return
    assert positions.dtype == torch.int64
    selection_width = qsa_selection_width(indices.shape[1], compress_ratio)
    config = _launch_config(q.shape[0], k.shape[2], selection_width)
    gate = gate.view_as(q)
    _launch(
        q,
        k,
        v,
        indices,
        table,
        token_to_req,
        positions,
        compress_ratio,
        out,
        gate,
        config,
    )


def warmup_qsa_nvfp4_triton(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_query_heads: int,
    block_topk: int,
    compress_ratio: int,
) -> tuple[int, ...]:
    """Compile every split count qsa_nvfp4_triton can pick."""
    cache_head_size = kv_cache.shape[-1] // 2
    head_dim = cache_head_size * 16 // 9  # inverts nvfp4_kv_cache_full_dim
    key_cache = kv_cache.transpose(1, 2)[..., :cache_head_size]
    selection_width = qsa_selection_width(block_topk, compress_ratio)
    configs = sorted(
        {
            _launch_config(num_rows, key_cache.shape[2], selection_width)
            for num_rows in range(1, 8193)
        }
    )
    # Batch and pool sizes are runtime bounds (do_not_specialize); strides and
    # dtypes match serving.
    num_rows = 16
    q = TritonWarmupTensor(torch.bfloat16, shape=(num_rows, num_query_heads, head_dim))
    cache = TritonWarmupTensor(
        torch.uint8, shape=tuple(key_cache.shape), strides=tuple(key_cache.stride())
    )
    table = TritonWarmupTensor(
        block_table.dtype,
        shape=tuple(block_table.shape),
        strides=tuple(block_table.stride()),
    )
    for config in configs:
        _launch(
            q,
            cache,
            cache,
            TritonWarmupTensor(torch.int32, shape=(num_rows, block_topk)),
            table,
            TritonWarmupTensor(torch.int32, shape=(num_rows,)),
            TritonWarmupTensor(torch.int64, shape=(num_rows,)),
            compress_ratio,
            q,
            q,
            config,
            warmup=True,
        )
    return tuple(NUM_SPLITS for _, NUM_SPLITS in configs)


__all__ = [
    "max_nvfp4_splitk_partial_rows",
    "qsa_nvfp4_triton",
    "warmup_qsa_nvfp4_triton",
]
