# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernels for Qwen4Exp QSA index selection."""

import torch

import vllm.envs as envs
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import has_flashinfer_topk_varlen_gvr2
from vllm.utils.math_utils import round_up

_TOPK_WORKSPACE_BYTES = 1024 * 1024
_DECODE_BLOCK_N = 64


@triton.jit
def _qsa_mqa_paged_uniform_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DECODE_QUERY_LEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    NUM_COLUMNS: tl.constexpr = PAGE_TABLE_WIDTH * PAGE_SIZE
    DECODE_QUERY_LEN_PADDED: tl.constexpr = triton.next_power_of_2(DECODE_QUERY_LEN)
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    # tl.dot requires a reduction dimension of at least 16.
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    tile_start = tl.program_id(1) * TILES_PER_PROG
    query_offsets = tl.arange(0, DECODE_QUERY_LEN_PADDED)
    valid_query_offsets = query_offsets < DECODE_QUERY_LEN
    rows = request * DECODE_QUERY_LEN + query_offsets
    visible = tl.load(
        visible_blocks_ptr + rows,
        mask=valid_query_offsets,
        other=0,
    )
    max_visible = tl.max(visible, axis=0)
    if tile_start * BLOCK_N >= max_visible:
        return
    tile_end = tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(max_visible, BLOCK_N))
    tile_end = tl.minimum(tile_end, tl.cdiv(NUM_COLUMNS, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    n = tl.arange(0, DECODE_QUERY_LEN_PADDED * NUM_HEADS_PADDED)
    query_offset = n // NUM_HEADS_PADDED
    head = n % NUM_HEADS_PADDED
    valid_query = (query_offset < DECODE_QUERY_LEN) & (head < NUM_HEADS)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    query = tl.load(
        q_ptr
        + (request * DECODE_QUERY_LEN + query_offset)[None, :] * stride_q_row
        + head[None, :] * stride_q_head
        + dims[:, None],
        mask=valid_query[None, :] & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + request * stride_table_req + logical_page,
            mask=live,
            other=0,
        )
        keys = tl.load(
            k_cache_ptr
            + physical_page[:, None].to(tl.int64) * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.where(valid_query[None, :], tl.maximum(scores, 0.0), 0.0)
        scores = tl.reshape(
            scores,
            (BLOCK_N, DECODE_QUERY_LEN_PADDED, NUM_HEADS_PADDED),
        )
        score = tl.sum(scores, axis=2)
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            score,
            mask=valid_query_offsets[None, :]
            & (columns[:, None] < NUM_COLUMNS)
            & (columns[:, None] < visible[None, :]),
        )


@triton.jit
def _qsa_mqa_paged_varlen_decode_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    query_start_loc_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    MAX_DECODE_QUERY_LEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TILES_PER_PROG: tl.constexpr,
    STAGES: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    NUM_COLUMNS: tl.constexpr = PAGE_TABLE_WIDTH * PAGE_SIZE
    DECODE_QUERY_LEN_PADDED: tl.constexpr = triton.next_power_of_2(MAX_DECODE_QUERY_LEN)
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    HEAD_DIM_PADDED: tl.constexpr = triton.next_power_of_2(HEAD_DIM)
    BLOCK_D: tl.constexpr = 16 if HEAD_DIM_PADDED < 16 else HEAD_DIM_PADDED
    request = tl.program_id(0)
    tile_start = tl.program_id(1) * TILES_PER_PROG

    row_start = tl.load(query_start_loc_ptr + request).to(tl.int64)
    row_end = tl.load(query_start_loc_ptr + request + 1).to(tl.int64)
    query_len = row_end - row_start
    if query_len <= 0:
        return

    query_offsets = tl.arange(0, DECODE_QUERY_LEN_PADDED)
    valid_query_offsets = query_offsets < query_len
    rows = row_start + query_offsets
    visible = tl.load(
        visible_blocks_ptr + rows,
        mask=valid_query_offsets,
        other=0,
    )
    max_visible = tl.max(visible, axis=0)
    if tile_start * BLOCK_N >= max_visible:
        return
    tile_end = tl.minimum(tile_start + TILES_PER_PROG, tl.cdiv(max_visible, BLOCK_N))
    tile_end = tl.minimum(tile_end, tl.cdiv(NUM_COLUMNS, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    n = tl.arange(0, DECODE_QUERY_LEN_PADDED * NUM_HEADS_PADDED)
    query_offset = n // NUM_HEADS_PADDED
    head = n % NUM_HEADS_PADDED
    valid_query = (query_offset < query_len) & (head < NUM_HEADS)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    query = tl.load(
        q_ptr
        + (row_start + query_offset)[None, :] * stride_q_row
        + head[None, :] * stride_q_head
        + dims[:, None],
        mask=valid_query[None, :] & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(tile_start, tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + request * stride_table_req + logical_page,
            mask=live,
            other=0,
        )
        keys = tl.load(
            k_cache_ptr
            + physical_page[:, None].to(tl.int64) * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.where(valid_query[None, :], tl.maximum(scores, 0.0), 0.0)
        scores = tl.reshape(
            scores,
            (BLOCK_N, DECODE_QUERY_LEN_PADDED, NUM_HEADS_PADDED),
        )
        score = tl.sum(scores, axis=2)
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            score,
            mask=valid_query_offsets[None, :]
            & (columns[:, None] < NUM_COLUMNS)
            & (columns[:, None] < visible[None, :]),
        )


@triton.jit(
    do_not_specialize=["num_rows", "query_offset"],
    do_not_specialize_on_alignment=[
        "page_table_ptr",
        "query_start_loc_ptr",
        "visible_blocks_ptr",
    ],
)
def _qsa_mqa_paged_prefill_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    query_start_loc_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    num_rows,
    query_offset,
    page_table_width,
    PAGE_SIZE: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TILE_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
    K_TILES: tl.constexpr,
    STAGES: tl.constexpr,
) -> None:
    num_columns = page_table_width * PAGE_SIZE
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    # tl.dot requires a reduction dimension of at least 16.
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    query_base = tl.load(query_start_loc_ptr)
    query_end = query_offset + num_rows
    request_start = tl.maximum(
        tl.load(query_start_loc_ptr + request) - query_base, query_offset
    )
    request_end = tl.minimum(
        tl.load(query_start_loc_ptr + request + 1) - query_base, query_end
    )
    absolute_row_start = request_start + tl.program_id(1) * TILE_R
    if absolute_row_start >= request_end:
        return

    lanes = tl.arange(0, TILE_R)
    absolute_rows = absolute_row_start + lanes
    rows = absolute_rows - query_offset
    valid_rows = absolute_rows < request_end
    visible = tl.load(
        visible_blocks_ptr + absolute_rows,
        mask=valid_rows,
        other=0,
    )
    max_visible = tl.max(visible, axis=0)
    k_tile_start = tl.program_id(2) * K_TILES
    if k_tile_start * BLOCK_N >= max_visible:
        return
    k_tile_end = tl.minimum(k_tile_start + K_TILES, tl.cdiv(max_visible, BLOCK_N))
    k_tile_end = tl.minimum(k_tile_end, tl.cdiv(num_columns, BLOCK_N))

    dims = tl.arange(0, BLOCK_D)
    m = tl.arange(0, TILE_R * NUM_HEADS_PADDED)
    q_row_offsets = m // NUM_HEADS_PADDED
    q_rows = absolute_row_start + q_row_offsets
    heads = m % NUM_HEADS_PADDED
    query = tl.load(
        q_ptr
        + q_rows[None, :] * stride_q_row
        + heads[None, :] * stride_q_head
        + dims[:, None],
        mask=(heads[None, :] < NUM_HEADS)
        & (absolute_row_start + q_row_offsets[None, :] < request_end)
        & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(k_tile_start, k_tile_end, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, page_table_width - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + request * stride_table_req + logical_page,
            mask=live,
            other=0,
        )
        keys = tl.load(
            k_cache_ptr
            + physical_page[:, None].to(tl.int64) * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        # With an fp8 cache, SM90 lowers this dot to reduced-precision wgmma
        # accumulation; SM100 tcgen05 accumulates in fp32. The SM90 error
        # (~1e-4 relative) is far below the e4m3 quantization noise floor.
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.reshape(scores, (BLOCK_N, TILE_R, NUM_HEADS_PADDED))
        score = tl.sum(tl.maximum(scores, 0.0), axis=2)
        store_mask = (
            valid_rows[None, :]
            & (columns[:, None] < visible[None, :])
            & (columns[:, None] < num_columns)
        )
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            score,
            mask=store_mask,
        )


@triton.jit
def qsa_selection_count(
    position, BLOCK_TOPK: tl.constexpr, COMPRESS_RATIO: tl.constexpr
):
    """Valid tokens of a row: its selected complete blocks plus the open group's
    causal tail. `position` is the row's query position (-1 for padding)."""
    seq_len = tl.maximum(position.to(tl.int32) + 1, 0)
    complete_blocks = tl.minimum(seq_len // COMPRESS_RATIO, BLOCK_TOPK)
    tail_count = seq_len % COMPRESS_RATIO
    return complete_blocks * COMPRESS_RATIO + tail_count


@triton.jit
def qsa_selected_tokens(
    block_ids_row_ptr,
    position,
    columns,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
):
    """Logical token of each selection column, -1 where none.

    A row selects up to BLOCK_TOPK compressed blocks (block IDs, -1 padded,
    valid entries first) plus the open group's causal tail. Column c is token
    c % COMPRESS_RATIO of the (c // COMPRESS_RATIO)-th selected block; the tail
    follows the last selected block. Width: BLOCK_TOPK * COMPRESS_RATIO +
    COMPRESS_RATIO - 1.
    """
    seq_len = tl.maximum(position.to(tl.int32) + 1, 0)
    visible = seq_len // COMPRESS_RATIO
    expanded_count = tl.minimum(visible, BLOCK_TOPK) * COMPRESS_RATIO
    tail_start = visible * COMPRESS_RATIO
    tail_count = seq_len - tail_start
    is_expanded = columns < expanded_count
    block = tl.load(
        block_ids_row_ptr + tl.minimum(columns // COMPRESS_RATIO, BLOCK_TOPK - 1),
        mask=is_expanded,
        other=-1,
    )
    tail_offset = columns - expanded_count
    is_tail = (columns >= expanded_count) & (tail_offset < tail_count)
    token = tl.where(
        is_expanded,
        block * COMPRESS_RATIO + columns % COMPRESS_RATIO,
        tail_start + tail_offset,
    )
    return tl.where((is_expanded | is_tail) & (token >= 0), token, -1)


def qsa_selection_width(block_topk: int, compress_ratio: int) -> int:
    """Selection columns per row: the selected blocks' tokens plus the tail."""
    return block_topk * compress_ratio + compress_ratio - 1


def _decode_tiles_per_program(num_requests: int, columns: int) -> int:
    programs = num_requests * triton.cdiv(columns, _DECODE_BLOCK_N)
    if programs < 16384:
        return 1
    if programs < 32768:
        return 2
    if programs < 131072:
        return 4
    return 8


def _use_decode_pdl(num_requests: int, columns: int, tiles_per_program: int) -> bool:
    if not current_platform.is_arch_support_pdl():
        return False
    programs = num_requests * triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program)
    return programs <= 8192


def _qsa_decode_warmup_profiles(
    max_dql: int,
    max_num_reqs: int,
    max_num_batched_tokens: int,
    columns: int,
) -> tuple[tuple[int, int], ...]:
    profiles: list[tuple[int, int]] = []
    for dql in range(1, max_dql + 1):
        max_reqs = min(max_num_reqs, max_num_batched_tokens // dql)
        requests_by_key: dict[tuple[int, bool], int] = {}
        for num_requests in range(1, max_reqs + 1):
            tiles_per_program = _decode_tiles_per_program(num_requests, columns)
            use_pdl = _use_decode_pdl(num_requests, columns, tiles_per_program)
            requests_by_key.setdefault((tiles_per_program, use_pdl), num_requests)
        profiles.extend(
            (dql, num_requests) for num_requests in requests_by_key.values()
        )
    return tuple(profiles)


def warmup_qsa_mqa_paged_decode(
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    max_decode_query_len: int,
    max_num_reqs: int,
    max_num_batched_tokens: int,
) -> tuple[tuple[int, int], ...]:
    """Compile every reachable decode specialization without launching it."""
    page_size = k_cache.shape[1]
    page_table_width = page_table.shape[1]
    columns = page_table_width * page_size
    profiles = _qsa_decode_warmup_profiles(
        max_decode_query_len,
        max_num_reqs,
        max_num_batched_tokens,
        columns,
    )
    if not profiles:
        return ()

    k_cache_ptr = TritonWarmupTensor(k_cache.dtype, shape=tuple(k_cache.shape))
    page_table_ptr = TritonWarmupTensor(
        page_table.dtype,
        shape=(max_num_reqs, page_table_width),
    )
    visible_blocks_ptr = TritonWarmupTensor(torch.int32)

    for decode_query_len, num_requests in profiles:
        num_rows = decode_query_len * num_requests
        q_ptr = TritonWarmupTensor(
            k_cache.dtype,
            shape=(num_rows, num_heads, head_dim),
        )
        logits_ptr = TritonWarmupTensor(
            torch.float32,
            shape=(num_rows, columns),
        )
        tiles_per_program = _decode_tiles_per_program(num_requests, columns)
        use_pdl = _use_decode_pdl(num_requests, columns, tiles_per_program)
        _qsa_mqa_paged_uniform_kernel.warmup(
            q_ptr,
            k_cache_ptr,
            page_table_ptr,
            visible_blocks_ptr,
            logits_ptr,
            num_heads * head_dim,
            head_dim,
            k_cache.stride(0),
            k_cache.stride(1),
            page_table.stride(0),
            columns,
            PAGE_SIZE=page_size,
            PAGE_TABLE_WIDTH=page_table_width,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            DECODE_QUERY_LEN=decode_query_len,
            BLOCK_N=_DECODE_BLOCK_N,
            TILES_PER_PROG=tiles_per_program,
            STAGES=2,
            launch_pdl=use_pdl,
            # tuned on GB300
            num_warps=1 if k_cache.dtype == torch.float8_e4m3fn else 2,
            grid=(
                num_requests,
                triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),
            ),
        )
    if max_decode_query_len > 1:
        query_start_loc_ptr = TritonWarmupTensor(torch.int32)
        seen_num_reqs: set[int] = set()
        for _, num_requests in profiles:
            if num_requests in seen_num_reqs:
                continue
            seen_num_reqs.add(num_requests)
            num_rows = min(max_num_batched_tokens, max_decode_query_len * num_requests)
            q_ptr = TritonWarmupTensor(
                k_cache.dtype,
                shape=(num_rows, num_heads, head_dim),
            )
            logits_ptr = TritonWarmupTensor(
                torch.float32,
                shape=(num_rows, columns),
            )
            tiles_per_program = _decode_tiles_per_program(num_requests, columns)
            use_pdl = _use_decode_pdl(num_requests, columns, tiles_per_program)
            _qsa_mqa_paged_varlen_decode_kernel.warmup(
                q_ptr,
                k_cache_ptr,
                page_table_ptr,
                query_start_loc_ptr,
                visible_blocks_ptr,
                logits_ptr,
                num_heads * head_dim,
                head_dim,
                k_cache.stride(0),
                k_cache.stride(1),
                page_table.stride(0),
                columns,
                PAGE_SIZE=page_size,
                PAGE_TABLE_WIDTH=page_table_width,
                NUM_HEADS=num_heads,
                HEAD_DIM=head_dim,
                MAX_DECODE_QUERY_LEN=max_decode_query_len,
                BLOCK_N=_DECODE_BLOCK_N,
                TILES_PER_PROG=tiles_per_program,
                STAGES=2,
                launch_pdl=use_pdl,
                num_warps=1 if k_cache.dtype == torch.float8_e4m3fn else 2,
                grid=(
                    num_requests,
                    triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),
                ),
            )
    return profiles


def _prefill_logits(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    logits_workspace: torch.Tensor,
    max_query_len: int,
    logits_width: int,
    query_offset: int,
    num_queries: int,
) -> torch.Tensor:
    assert query_start_loc.shape == (page_table.shape[0] + 1,)
    assert visible_blocks.shape == (q.shape[0],)
    assert 0 <= query_offset <= query_offset + num_queries <= q.shape[0]
    assert 0 < logits_width <= page_table.shape[1] * k_cache.shape[1]
    assert logits_workspace.is_contiguous()
    assert logits_workspace.numel() >= num_queries * logits_width

    # slice from pre-allocated workspace
    logits = logits_workspace[: num_queries * logits_width].view(
        num_queries, logits_width
    )

    if current_platform.is_device_capability_family(100):
        # tuned on GB300
        if k_cache.dtype == torch.float8_e4m3fn:
            TILE_R, STAGES, num_warps = 32, 2, 8
        else:
            TILE_R, STAGES, num_warps = 64, 2, 4
    else:
        # safe default for non-SM100 GPUs (fits in 99 KiB smem without spills)
        TILE_R, STAGES, num_warps = 32, 2, 8
    BLOCK_N = 64
    K_TILES = 16
    grid = (
        page_table.shape[0],
        triton.cdiv(min(num_queries, max_query_len), TILE_R),
        triton.cdiv(logits_width, BLOCK_N * K_TILES),
    )
    _qsa_mqa_paged_prefill_kernel[grid](
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        num_queries,
        query_offset,
        page_table.shape[1],
        PAGE_SIZE=k_cache.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        TILE_R=TILE_R,
        BLOCK_N=BLOCK_N,
        K_TILES=K_TILES,
        STAGES=STAGES,
        num_warps=num_warps,
    )
    return logits


def qsa_prefill_logits_width(
    max_seq_len: int, compress_ratio: int, max_columns: int
) -> int:
    """Compressed columns any prefill row can score, rounded up to 64 for
    the top-k kernels' row alignment."""
    width = round_up(triton.cdiv(max_seq_len, compress_ratio), 64)
    return min(max(64, width), max_columns)


# sparse_indexer_topk_backend values QSA supports; "auto" prefers gvr_2.
QSA_TOPK_BACKENDS = ("auto", "flashinfer_gvr2", "cooperative", "persistent")


def use_gvr2_topk(topk_backend: str, block_topk: int, width: int) -> bool:
    """Whether _topk uses gvr_2. QSA logits are contiguous fp32, so only k
    and the width can rule it out."""
    if topk_backend not in ("auto", "flashinfer_gvr2"):
        return False
    supported = (
        current_platform.is_device_capability_family(100)
        and block_topk in (512, 1024, 2048)
        and width % 4 == 0
        and has_flashinfer_topk_varlen_gvr2()
    )
    if topk_backend == "flashinfer_gvr2" and not supported:
        raise RuntimeError(
            "sparse_indexer_topk_backend='flashinfer_gvr2' needs SM100, "
            "FlashInfer gvr_2, k in (512, 1024, 2048) and a width divisible "
            f"by 4; got k={block_topk}, width={width}"
        )
    return supported


def warmup_gvr2_topk(
    topk_backend: str,
    block_topk: int,
    decode_width: int,
    max_decode_rows: int,
    prefill_width: int,
) -> None:
    """Pre-compile gvr_2 for every serving geometry. Decode compiles per
    exact width, prefill per pow2 width bucket, so prefill_width covers
    every narrower chunk."""
    from flashinfer.topk_varlen.kernels.gvr2_topk_host import (
        warmup_prefill,
        warmup_varlen,
    )

    if use_gvr2_topk(topk_backend, block_topk, decode_width):
        warmup_varlen(
            top_k=block_topk,
            max_seq_len=decode_width,
            num_rows_list=range(1, max_decode_rows + 1),
            row_stride=decode_width,
        )
    if use_gvr2_topk(topk_backend, block_topk, prefill_width):
        warmup_prefill(top_k=block_topk, max_cols=prefill_width)


# Zero row_starts for the prefill kernel (QSA windows start at column 0).
# Allocated at model init so serving only slices it.
_gvr2_prefill_zero_starts: torch.Tensor | None = None


def init_gvr2(max_num_tokens: int) -> None:
    global _gvr2_prefill_zero_starts
    if (
        _gvr2_prefill_zero_starts is None
        or _gvr2_prefill_zero_starts.numel() < max_num_tokens
    ):
        _gvr2_prefill_zero_starts = torch.zeros(
            max_num_tokens, dtype=torch.int32, device="cuda"
        )


def _gvr2_topk(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_topk: int,
    block_indices: torch.Tensor,
    prefill: bool,
) -> None:
    from flashinfer.topk_varlen.kernels.gvr2_topk_host import run_varlen

    # One request per token (next_n=1); visible blocks are already in
    # compressed units. max_seq_len=width avoids a host sync.
    row_starts = None
    if prefill:
        # The windowed kernel compiles per pow2 width bucket, not per exact
        # width, which suits varying chunk widths.
        num_tokens = logits.shape[0]
        assert (
            _gvr2_prefill_zero_starts is not None
            and _gvr2_prefill_zero_starts.numel() >= num_tokens
        ), "call init_gvr2(max_num_batched_tokens) first"
        row_starts = _gvr2_prefill_zero_starts[:num_tokens]
    # -1-fills tokens shorter than block_topk itself.
    run_varlen(
        logits,
        None,
        visible_blocks,
        block_indices,
        next_n=1,
        compress_ratio=1,
        max_seq_len=logits.shape[1],
        top_k=block_topk,
        row_starts=row_starts,
    )


def _topk(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    block_indices: torch.Tensor,
    topk_workspace: torch.Tensor,
    topk_backend: str,
    prefill: bool,
) -> None:
    # gvr_2 where it can run, else the cooperative/persistent chain.
    block_topk = token_topk // compress_ratio
    if use_gvr2_topk(topk_backend, block_topk, logits.shape[1]):
        _gvr2_topk(logits, visible_blocks, block_topk, block_indices, prefill)
        return
    cooperative_supported = (
        logits.shape[0] <= 64
        and logits.stride(0) % 4 == 0
        and current_platform.has_device_capability(90)
        and not current_platform.is_device_capability_family(110)
        and not current_platform.is_device_capability_family(120)
    )
    # Explicit persistent forces it for decode; prefill keeps the chain.
    use_cooperative_topk = cooperative_supported and (
        prefill or topk_backend != "persistent"
    )
    topk_op = (
        torch.ops._C.cooperative_topk
        if use_cooperative_topk
        else torch.ops._C.persistent_topk
    )
    topk_op(
        logits,
        visible_blocks,
        block_indices,
        topk_workspace,
        block_topk,
        logits.shape[1],
    )


def qsa_select_paged_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    decode_query_len: int,
    block_indices: torch.Tensor,
    topk_backend: str = "auto",
) -> None:
    """Score and select compressed blocks for a request-major decode batch.

    When PDL is active, `visible_blocks` is read before `gdc_wait()`, so the
    preceding kernel must not modify `visible_blocks`.

    Args:
        q: Query tensor shaped `[num_requests * decode_query_len, heads,
            head_dim]`.
        k_cache: Compressed key cache shaped `[blocks, page_size, 1,
            head_dim]`.
        page_table: Request block table shaped `[num_requests, max_pages]`.
        visible_blocks: Number of visible compressed blocks per query.
        token_topk: Number of logical tokens selected per query.
        compress_ratio: Number of logical tokens represented by a cache row.
        decode_query_len: Number of query tokens per request.
        block_indices: Compressed-index output buffer.
        topk_backend: One of QSA_TOPK_BACKENDS.

    """
    assert token_topk % compress_ratio == 0
    assert block_indices.shape == (q.shape[0], token_topk // compress_ratio)
    assert decode_query_len > 0 and q.shape[0] % decode_query_len == 0
    assert q.dtype == k_cache.dtype, "Q and the compressed K cache must match"
    num_requests = q.shape[0] // decode_query_len
    assert page_table.shape[0] == num_requests
    assert visible_blocks.shape == (q.shape[0],)

    columns = page_table.shape[1] * k_cache.shape[1]
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    tiles_per_program = _decode_tiles_per_program(num_requests, columns)
    use_pdl = _use_decode_pdl(num_requests, columns, tiles_per_program)
    grid = (
        num_requests,
        triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),
    )
    _qsa_mqa_paged_uniform_kernel[grid](
        q,
        k_cache,
        page_table,
        visible_blocks,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        DECODE_QUERY_LEN=decode_query_len,
        BLOCK_N=_DECODE_BLOCK_N,
        TILES_PER_PROG=tiles_per_program,
        STAGES=2,
        launch_pdl=use_pdl,
        # tuned on GB300
        num_warps=1 if k_cache.dtype == torch.float8_e4m3fn else 2,
    )
    _topk(
        logits,
        visible_blocks,
        token_topk,
        compress_ratio,
        block_indices,
        torch.empty((_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device),
        topk_backend,
        prefill=False,
    )


def qsa_select_paged_varlen_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    max_decode_query_len: int,
    block_indices: torch.Tensor,
    topk_backend: str = "auto",
) -> None:
    """Score and select compressed decode blocks for variable-length decode rows."""
    assert q.is_cuda and k_cache.is_cuda and page_table.is_cuda
    assert q.ndim == 3 and k_cache.ndim == 4 and page_table.ndim == 2
    assert k_cache.shape[2] == 1 and q.shape[2] == k_cache.shape[3]
    assert k_cache.stride(3) == 1 and q.stride(2) == 1
    assert page_table.stride(1) == 1
    assert query_start_loc.is_contiguous() and visible_blocks.is_contiguous()
    assert query_start_loc.shape == (page_table.shape[0] + 1,)
    assert visible_blocks.shape == (q.shape[0],)
    assert max_decode_query_len > 0

    if q.shape[0] == 0:
        return
    num_requests = page_table.shape[0]
    columns = page_table.shape[1] * k_cache.shape[1]
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    tiles_per_program = _decode_tiles_per_program(num_requests, columns)
    use_pdl = _use_decode_pdl(num_requests, columns, tiles_per_program)
    grid = (
        num_requests,
        triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),
    )
    _qsa_mqa_paged_varlen_decode_kernel[grid](
        q,
        k_cache,
        page_table,
        query_start_loc,
        visible_blocks,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        MAX_DECODE_QUERY_LEN=max_decode_query_len,
        BLOCK_N=_DECODE_BLOCK_N,
        TILES_PER_PROG=tiles_per_program,
        STAGES=2,
        launch_pdl=use_pdl,
        num_warps=1 if k_cache.dtype == torch.float8_e4m3fn else 2,
    )
    _topk(
        logits,
        visible_blocks,
        token_topk,
        compress_ratio,
        block_indices,
        torch.empty((_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device),
        topk_backend,
        prefill=False,
    )


def qsa_select_paged_prefill(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    max_query_len: int,
    block_indices: torch.Tensor,
    max_seq_len: int,
    topk_backend: str = "auto",
) -> None:
    """Score and select compressed prefill blocks in bounded chunks.

    Args:
        q: Packed prefill query tensor shaped `[num_tokens, heads, head_dim]`.
        k_cache: Compressed key cache shaped `[blocks, page_size, 1,
            head_dim]`.
        page_table: Block table shaped `[num_requests, max_pages]`.
        query_start_loc: Packed prefill query offsets with a terminal offset.
            Offsets may share the base of a larger backing tensor.
        visible_blocks: Number of visible compressed blocks per query.
        token_topk: Number of logical tokens selected per query.
        compress_ratio: Number of logical tokens represented by a cache row.
        max_query_len: Maximum number of query tokens in one request.
        block_indices: Compressed-index output buffer.
        max_seq_len: Longest context length in the batch this step.
        topk_backend: One of QSA_TOPK_BACKENDS.

    """
    assert token_topk % compress_ratio == 0
    assert block_indices.shape == (q.shape[0], token_topk // compress_ratio)
    assert q.dtype == k_cache.dtype, "Q and the compressed K cache must match"
    rows = q.shape[0]
    logits_width = qsa_prefill_logits_width(
        max_seq_len, compress_ratio, page_table.shape[1] * k_cache.shape[1]
    )

    # chunk the inputs to keep temp logits below VLLM_SPARSE_INDEXER_MAX_LOGITS_MB
    # always allocate the worst case to avoid memory fragmentation.
    max_logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
    rows_per_chunk = max(1, max_logits_bytes // (logits_width * 4))

    budget_bytes = max(max_logits_bytes, page_table.shape[1] * k_cache.shape[1] * 4)
    logits_workspace = q.new_empty(budget_bytes // 4, dtype=torch.float32)

    topk_workspace = torch.empty(
        (_TOPK_WORKSPACE_BYTES,), dtype=torch.uint8, device=q.device
    )

    for query_start in range(0, rows, rows_per_chunk):
        query_end = min(query_start + rows_per_chunk, rows)
        query_slice = slice(query_start, query_end)
        logits = _prefill_logits(
            q,
            k_cache,
            page_table,
            query_start_loc,
            visible_blocks,
            logits_workspace,
            max_query_len,
            logits_width,
            query_offset=query_start,
            num_queries=query_end - query_start,
        )
        _topk(
            logits,
            visible_blocks[query_slice],
            token_topk,
            compress_ratio,
            block_indices[query_slice],
            topk_workspace,
            topk_backend,
            prefill=True,
        )


__all__ = [
    "qsa_selected_tokens",
    "qsa_selection_count",
    "qsa_selection_width",
    "qsa_select_paged_decode",
    "qsa_select_paged_prefill",
    "qsa_select_paged_varlen_decode",
    "warmup_qsa_mqa_paged_decode",
]
