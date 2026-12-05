# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton NVFP4 QSA reader for SM12x, where FlashInfer's release wheels have
none. Reads the cache rows `qsa_nvfp4._store_qat_row` writes: packed E2M1,
then one E4M3 scale per 16 values."""

import torch

from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.models.qwen4_exp.nvidia.ops.qsa import _is_sm120, _qsa_merge_splitk_kernel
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
def _load_qat_rows(rows, valid, HEAD_DIM: tl.constexpr):
    """Even- and odd-dim FP16 halves, `[len(rows), HEAD_DIM // 2]` each, of the
    `_store_qat_row` rows at `rows`; invalid rows read as zeros. E2M1 times
    E4M3 is exact in FP16."""
    pairs = tl.arange(0, HEAD_DIM // 2)
    packed = tl.load(rows[:, None] + pairs[None, :], mask=valid[:, None], other=0)
    # Dims 2j and 2j + 1 share the scale of their 16-dim block.
    scales = tl.load(
        rows[:, None] + HEAD_DIM // 2 + pairs[None, :] // 8,
        mask=valid[:, None],
        other=0,
    ).to(tl.float8e4nv, bitcast=True)
    scales = scales.to(tl.float16)
    even, odd = _e2m1_to_fp16(packed)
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
    block_ids_ptr,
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
    stride_block_ids_row,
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
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    """Split-K sparse GQA over an NVFP4 cache, in even/odd-dim halves:
    scores = Q_even K_even + Q_odd K_odd and O = [P V_even, P V_odd]. The
    halves never go through a join/reshape before tl.dot, which Triton 3.8
    lowers wrongly for P V with BLOCK_N = 16."""
    HALF: tl.constexpr = HEAD_DIM // 2
    TOPK: tl.constexpr = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1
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
    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))
    for tile in range(split_id, tile_end, NUM_SPLITS):
        selected_token = qsa_selected_tokens(
            block_ids_ptr + row * stride_block_ids_row,
            position,
            tile * BLOCK_N + column_offsets,
            BLOCK_TOPK,
            COMPRESS_RATIO,
        )
        safe_token = tl.maximum(selected_token, 0)
        selected_page = safe_token // PAGE_SIZE
        valid = (
            (request >= 0)
            & (request < num_requests)
            & (selected_token >= 0)
            & (selected_page < PAGE_TABLE_WIDTH)
        )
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
            + (safe_token % PAGE_SIZE) * stride_kv_token
        )
        key_even, key_odd = _load_qat_rows(k_head_ptr + token_offset, valid, HEAD_DIM)
        value_even, value_odd = _load_qat_rows(
            v_head_ptr + token_offset, valid, HEAD_DIM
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


def _select_triton_config(base_programs: int) -> tuple[int, int, int]:
    """(block_n, target_splits, num_warps), tuned with cold L2. SM120 (RTX PRO
    6000, 188 SMs) wants many more CTAs in flight than GB10 (48 SMs)."""
    if _is_sm120():
        if base_programs <= 2:
            return 32, 64, 4
        if base_programs <= 8:
            return 32, 48, 8
        if base_programs <= 16:
            return 16, 32, 4
        if base_programs <= 32:
            return 16, 16, 4
        if base_programs <= 64:
            return 16, 8, 4
        if base_programs <= 128:
            return 16, 16, 2
        if base_programs <= 256:
            return 16, 8, 2
        if base_programs <= 512:
            return 16, 4, 2
        if base_programs <= 1024:
            return 16, 2, 2
        return 16, 1, 4
    if base_programs <= 4:
        return 16, 48, 2
    if base_programs <= 8:
        return 32, 12, 8
    if base_programs <= 16:
        return 16, 8, 4
    if base_programs <= 48:
        return 16, 4, 4
    if base_programs <= 64:
        return 16, 2, 4
    return 16, 1, 4


def _triton_launch_config(
    num_rows: int, num_kv_heads: int, selection_width: int
) -> tuple[int, int, int, int]:
    """(block_n, num_warps, num_tiles, num_splits) for a batch."""
    block_n, target_splits, num_warps = _select_triton_config(num_rows * num_kv_heads)
    num_tiles = cdiv(selection_width, block_n)
    return block_n, num_warps, num_tiles, min(target_splits, num_tiles)


def qsa_nvfp4_triton_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_ids: torch.Tensor,
    table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    compress_ratio: int,
    out: torch.Tensor,
    gate: torch.Tensor,
) -> None:
    """NVFP4 QSA paged attention with the Triton split-K kernel (SM100+; the
    reader for SM12x, where FlashInfer's release wheels have none)."""
    num_rows, num_heads, head_dim = q.shape
    num_kv_heads = k.shape[2]
    assert k.stride() == v.stride() and k.stride(3) == 1
    assert positions.dtype == torch.int64
    gate = gate.view_as(q)
    if not num_rows:
        return
    block_topk = block_ids.shape[1]
    block_n, num_warps, num_tiles, num_splits = _triton_launch_config(
        num_rows, num_kv_heads, qsa_selection_width(block_topk, compress_ratio)
    )
    if num_splits == 1:
        partial_output = partial_lse = out
    else:
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, num_rows, num_heads), dtype=torch.float32, device=q.device
        )
    use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()
    group_size = num_heads // num_kv_heads
    _qsa_nvfp4_splitk_kernel[(num_rows, num_kv_heads, num_splits)](
        q,
        k,
        v,
        block_ids,
        positions,
        table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        gate,
        head_dim**-0.5,
        q.stride(0),
        q.stride(1),
        *k.stride()[:3],
        block_ids.stride(0),
        table.stride(0),
        out.stride(0),
        out.stride(1),
        gate.stride(0),
        gate.stride(1),
        num_rows,
        k.shape[0],
        table.shape[0],
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=k.shape[1],
        PAGE_TABLE_WIDTH=table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=num_heads,
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=triton.next_power_of_2(group_size),
        BLOCK_N=block_n,
        num_warps=num_warps,
        num_stages=2,
        launch_pdl=use_pdl,
    )
    if num_splits > 1:
        _qsa_merge_splitk_kernel[(num_rows, num_heads)](
            partial_output,
            partial_lse,
            out,
            gate,
            out.stride(0),
            out.stride(1),
            gate.stride(0),
            gate.stride(1),
            num_rows,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=num_heads,
            NUM_SPLITS=num_splits,
            BLOCK_SPLITS=triton.next_power_of_2(num_splits),
            num_warps=2,
            num_stages=1,
            launch_pdl=use_pdl,
        )


def warmup_qsa_nvfp4_triton_attention(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_query_heads: int,
    block_topk: int,
    compress_ratio: int,
) -> tuple[tuple[int, ...], ...]:
    """Warm every split-K/merge config qsa_nvfp4_triton_attention can pick."""
    cache_head_size = kv_cache.shape[-1] // 2
    head_dim = cache_head_size * 16 // 9  # inverts nvfp4_kv_cache_full_dim
    key_cache = kv_cache.transpose(1, 2)[..., :cache_head_size]
    num_kv_heads = key_cache.shape[2]
    group_size = num_query_heads // num_kv_heads
    selection_width = qsa_selection_width(block_topk, compress_ratio)
    profiles = {
        _triton_launch_config(num_rows, num_kv_heads, selection_width)
        for num_rows in range(1, 8193)
    }
    # Batch and pool sizes are runtime bounds (do_not_specialize); strides and
    # dtypes match serving.
    num_rows = 16
    q_shape = (num_rows, num_query_heads, head_dim)
    q = TritonWarmupTensor(torch.bfloat16, shape=q_shape)
    cache = TritonWarmupTensor(
        torch.uint8, shape=tuple(key_cache.shape), strides=tuple(key_cache.stride())
    )
    table = TritonWarmupTensor(
        block_table.dtype,
        shape=tuple(block_table.shape),
        strides=tuple(block_table.stride()),
    )
    out = TritonWarmupTensor(torch.bfloat16, shape=q_shape)
    gate = TritonWarmupTensor(torch.bfloat16, shape=q_shape)
    row_stride = num_query_heads * head_dim
    warmed = []
    for block_n, num_warps, num_tiles, num_splits in sorted(profiles):
        if num_splits == 1:
            partial_output = partial_lse = out
        else:
            partial_output = TritonWarmupTensor(
                torch.float32, shape=(num_splits, *q_shape)
            )
            partial_lse = TritonWarmupTensor(
                torch.float32, shape=(num_splits, num_rows, num_query_heads)
            )
        use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()
        _qsa_nvfp4_splitk_kernel.warmup(
            q,
            cache,
            cache,
            TritonWarmupTensor(torch.int32, shape=(num_rows, block_topk)),
            TritonWarmupTensor(torch.int64, shape=(num_rows,)),
            table,
            TritonWarmupTensor(torch.int32, shape=(num_rows,)),
            partial_output,
            partial_lse,
            out,
            gate,
            head_dim**-0.5,
            row_stride,
            head_dim,
            *key_cache.stride()[:3],
            block_topk,
            block_table.stride(0),
            row_stride,
            head_dim,
            row_stride,
            head_dim,
            num_rows,
            kv_cache.shape[0],
            num_rows,
            BLOCK_TOPK=block_topk,
            COMPRESS_RATIO=compress_ratio,
            PAGE_SIZE=key_cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=group_size,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=num_query_heads,
            NUM_SPLITS=num_splits,
            NUM_TILES=num_tiles,
            BLOCK_M=triton.next_power_of_2(group_size),
            BLOCK_N=block_n,
            num_warps=num_warps,
            num_stages=2,
            launch_pdl=use_pdl,
            grid=(num_rows, num_kv_heads, num_splits),
        )
        if num_splits > 1:
            _qsa_merge_splitk_kernel.warmup(
                partial_output,
                partial_lse,
                out,
                gate,
                row_stride,
                head_dim,
                row_stride,
                head_dim,
                num_rows,
                HEAD_DIM=head_dim,
                NUM_QUERY_HEADS=num_query_heads,
                NUM_SPLITS=num_splits,
                BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                num_warps=2,
                num_stages=1,
                launch_pdl=use_pdl,
                grid=(num_rows, num_query_heads),
            )
        warmed.append((block_n, num_splits, num_warps))
    return tuple(warmed)


__all__ = [
    "qsa_nvfp4_triton_attention",
    "warmup_qsa_nvfp4_triton_attention",
]
