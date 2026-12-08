# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA in tree speculative-decoding verify steps (q38 round 19, TREE_INTERFACE.md).

Tree verify batch: every decode request has V consecutive rows = tree nodes 0..V-1
(depth-first pre-order, node 0 = root = last sampled token). ctx = seq_len - V. Node i
writes its main K/V, its raw indexer key (ring row) and its metadata position at the
FLATTENED position ctx + i; its RoPE / logical position is ctx + depth(i). Selection per
row follows the node's root path:

- visible compressed blocks = (ctx + depth + 1) // R (written per row by the tree work
of ``qsa_prepare``);
- columns < ctx // R are committed groups, scored from the compressed cache by the
unchanged decode scoring kernel;
- a group closed inside the step at node m (ctx + depth(m) + 1 divisible by R) has a
path-dependent pooled key, kept in
  the per-layer tree scratch row of m (``qsa_prepare`` tree work). Top-1 chain nodes
  (node == depth) also store it in the canonical compressed slot, so the scoring kernel
  already reads the right key for their descendants; with TREE_FIXUP the scoring kernel
  then re-scores, per program, the columns of off-chain closing nodes for the rows that
  descend from them (``_qsa_tree_fixup_tiles``: the same dot / ReLU / head-sum code, so
  the logits equal the chain's);
- top-k as in the chain; ``_qsa_tree_expand_kernel`` expands like
``_expand_qsa_indices_kernel`` from the logical
  position and maps every logical position p >= ctx to the flattened slot ctx +
  ancestor_at_depth[node, p - ctx].

The physical expansion resolves each flattened slot through the request's main block
table. The sparse attention kernel consumes these physical rows and per-query counts.

Dynamic trees (``speculative_token_tree = "dynamic:N:D[:W]"``, verify_tree() a
``DynamicTreeSpec``): every request has its own topology, read at run time from the
verify batch's ``TreeTopology`` (``batch_topology()``, row b = the b-th request of the
batch): the same three kernels index ``depth`` [R, V] / ``anc`` [R, V, D + 1] with the
batch row (TREE_DYNAMIC) instead of the node, and the fix-up tests "row n descends from
closing node m" as anc[b, n, depth(m)] == m. Every topology is a parent < child tree, so
the nodes with node == depth are exactly its top-1 chain (they keep writing the
canonical compressed slots). V, D (constexprs, buffer sizes, grids) come from the spec,
so one CUDA graph serves every topology.

After acceptance (root -> n_1 -> .. -> n_a, n_j at depth j) ``qsa_tree_compact`` moves,
for n_j != j, the main K/V slot, the ring row (raw key + RoPE-position tail) and, for
closing nodes, the scratch key to the canonical position ctx + j / canonical compressed
slot, for all QSA layers in one launch. It only reads the accepted path of each request
(and V, D), so static and dynamic trees share it.
"""

import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch

from vllm.triton_utils import tl, triton

from .qsa_indexer import (
    _DECODE_BLOCK_N,
    _TOPK_WORKSPACE_BYTES,
    _decode_num_warps,
    _decode_tiles_per_program,
    _qsa_mqa_paged_uniform_kernel,
    _topk,
)

# q38 r20: warps of the tree verify's indexer scoring launch (0 = the GB300-tuned
# default: 1 for fp8 keys, 2 for bf16). One program holds every row's query columns
# (rows x 4 heads) and a [64, rows x 4] score tile, so 64-node trees spill.
_IDX_WARPS = int(os.environ.get("Q38_QSA_TREE_IDX_WARPS", "0"))
# q38 r20: rows of the tree per scoring program (a power of two; 0 = all rows in one
# program), a third grid axis
_IDX_ROWS = int(os.environ.get("Q38_QSA_TREE_IDX_ROWS", "0"))


@triton.jit(do_not_specialize=["num_tree_rows"])
def _qsa_tree_expand_kernel(
    block_indices_ptr,
    query_positions_ptr,
    visible_blocks_ptr,
    tree_visible_ptr,
    depth_ptr,
    ancestor_ptr,
    output_ptr,
    stride_blocks_row,
    stride_blocks_column,
    stride_output_row,
    stride_output_column,
    num_tree_rows,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    COLUMN_BLOCK: tl.constexpr,
    TREE_V: tl.constexpr,
    TREE_D1: tl.constexpr,
    TREE_DYNAMIC: tl.constexpr = False,
    main_table=None,
    token_to_req=None,
    table_stride: tl.constexpr = 0,
    TABLE_COLS: tl.constexpr = 0,
    TABLE_ROWS: tl.constexpr = 0,
    PAGE_SIZE: tl.constexpr = 0,
    PHYSICAL_STRIDE: tl.constexpr = 0,
) -> None:
    """``_expand_qsa_indices_kernel`` for a batch whose leading ``num_tree_rows`` rows
    are tree rows: those expand from the logical position ctx + depth and map positions
    >= ctx to the flattened slot of the path node; the other rows (prefill rows of a
    mixed batch) are expanded as in the chain. TREE_DYNAMIC: depth / ancestor tables per
    verify request ([R, V] / [R, V, TREE_D1], row b * V + node reads its own request's
    topology).
    """
    OUTPUT_WIDTH: tl.constexpr = BLOCK_TOPK * COMPRESS_RATIO + COMPRESS_RATIO - 1
    row = tl.program_id(0)
    columns = tl.program_id(1) * COLUMN_BLOCK + tl.arange(0, COLUMN_BLOCK)
    flat_position = tl.load(query_positions_ptr + row)
    is_tree = row < num_tree_rows
    node = row % TREE_V
    topo = row if TREE_DYNAMIC else node
    ctx = flat_position - node
    node_depth = tl.load(depth_ptr + topo, mask=is_tree, other=0)
    if TREE_DYNAMIC:
        node_depth = tl.minimum(tl.maximum(node_depth, 0), TREE_D1 - 1)
    query_position = tl.where(
        is_tree & (flat_position >= 0), ctx + node_depth, flat_position
    )
    tree_visible = tl.load(tree_visible_ptr + row, mask=is_tree, other=0)
    chain_visible = tl.load(visible_blocks_ptr + row, mask=~is_tree, other=0)
    visible_blocks = tl.where(is_tree, tree_visible, chain_visible)
    complete_blocks = tl.minimum(visible_blocks, BLOCK_TOPK)
    expanded_count = complete_blocks * COMPRESS_RATIO
    tail_start = ((query_position + 1) // COMPRESS_RATIO) * COMPRESS_RATIO
    tail_count = (query_position + 1) - tail_start

    is_expanded = columns < expanded_count
    block_rank = columns // COMPRESS_RATIO
    offset = columns % COMPRESS_RATIO
    safe_rank = tl.minimum(block_rank, BLOCK_TOPK - 1)
    block = tl.load(
        block_indices_ptr + row * stride_blocks_row + safe_rank * stride_blocks_column,
        mask=is_expanded,
        other=-1,
    )
    expanded = block * COMPRESS_RATIO + offset
    tail_offset = columns - expanded_count
    is_tail = (
        (columns >= expanded_count)
        & (tail_offset < tail_count)
        & (tail_offset < COMPRESS_RATIO - 1)
    )
    token = tl.where(is_expanded, expanded, tail_start + tail_offset)
    valid = (columns < OUTPUT_WIDTH) & (is_expanded | is_tail) & (token >= 0)
    # Logical position p >= ctx on this node's root path -> flattened slot ctx +
    # ancestor_at_depth[node, p - ctx].
    remap = valid & is_tree & (token >= ctx) & (token - ctx < TREE_D1)
    path_node = tl.load(
        ancestor_ptr + topo * TREE_D1 + tl.maximum(token - ctx, 0),
        mask=remap,
        other=0,
    )
    if TREE_DYNAMIC:
        # run-time table: the slot stays inside the request's V rows whatever a padded
        # request's row holds
        path_node = tl.minimum(tl.maximum(path_node, 0), TREE_V - 1)
    token = tl.where(remap, ctx + path_node, token)
    if PHYSICAL_STRIDE:
        req = tl.load(token_to_req + row)
        logical_page = tl.maximum(token, 0) // PAGE_SIZE
        valid &= (req >= 0) & (req < TABLE_ROWS) & (logical_page < TABLE_COLS)
        physical_page = tl.load(
            main_table + req.to(tl.int64) * table_stride + logical_page,
            mask=valid,
            other=-1,
        )
        valid &= physical_page >= 0
        token = physical_page * PHYSICAL_STRIDE + tl.maximum(token, 0) % PAGE_SIZE
    tl.store(
        output_ptr + row * stride_output_row + columns * stride_output_column,
        tl.where(valid, token, -1),
        mask=columns < OUTPUT_WIDTH,
    )
    # Trailing count column, as in the chain kernel.
    if tl.program_id(1) == 0:
        tl.store(
            output_ptr + row * stride_output_row + OUTPUT_WIDTH * stride_output_column,
            expanded_count + tail_count,
        )


def qsa_tree_select_paged_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    logical_positions: torch.Tensor,
    tree_scratch: torch.Tensor,
    tree_depth: torch.Tensor,
    tree_ancestor_mask: torch.Tensor | None,
    token_topk: int,
    compress_ratio: int,
    tree_num_nodes: int,
    block_indices: torch.Tensor,
    fix_up: bool = True,
    tree_ancestor_at_depth: torch.Tensor | None = None,
    topk_backend: str = "auto",
) -> None:
    """``qsa_select_paged_decode`` for tree rows (``visible_blocks`` = per-row tree
    visible counts, ``logical_positions`` = flattened metadata positions): the same
    scoring launch, which with ``fix_up`` (off for chain-shaped trees) also re-scores
    the off-chain in-step columns from the tree scratch keys, then the same top-k.

    Static tree: ``tree_depth`` int32 [V], ``tree_ancestor_mask`` int64 [V]. Dynamic
    trees (one topology per request of the batch, in batch order): ``tree_depth`` int32
    [R, V] and ``tree_ancestor_at_depth`` int32 [R, V, D + 1] (contiguous, R >= number
    of requests); ``tree_ancestor_mask`` is unused.
    """
    assert token_topk % compress_ratio == 0
    assert block_indices.shape == (q.shape[0], token_topk // compress_ratio)
    assert q.dtype == k_cache.dtype == tree_scratch.dtype
    decode_query_len = tree_num_nodes
    assert q.shape[0] % decode_query_len == 0
    num_requests = q.shape[0] // decode_query_len
    assert page_table.shape[0] == num_requests
    assert visible_blocks.shape == (q.shape[0],)
    assert logical_positions.shape[0] >= q.shape[0]
    assert tree_scratch.shape[0] >= q.shape[0] and tree_scratch.stride(-1) == 1
    assert decode_query_len <= _DECODE_BLOCK_N
    dynamic = tree_depth.dim() == 2
    if dynamic and fix_up:
        assert tree_ancestor_at_depth is not None and tree_ancestor_at_depth.dim() == 3
        assert tree_depth.dtype == tree_ancestor_at_depth.dtype == torch.int32
        assert tree_depth.is_contiguous() and tree_ancestor_at_depth.is_contiguous()
        assert (
            tree_depth.shape[1] == decode_query_len
            and tree_depth.shape[0] >= num_requests
        )
        assert tree_ancestor_at_depth.shape[:2] == tree_depth.shape

    columns = page_table.shape[1] * k_cache.shape[1]
    logits = torch.empty((q.shape[0], columns), dtype=torch.float32, device=q.device)
    tiles_per_program = _decode_tiles_per_program(num_requests, columns)
    row_chunk = _IDX_ROWS if 0 < _IDX_ROWS < decode_query_len else 0
    grid = (
        num_requests,
        triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),
        triton.cdiv(decode_query_len, row_chunk) if row_chunk else 1,
    )
    tree_kwargs = {}
    if fix_up:
        tree_kwargs = dict(
            tree_scratch_ptr=tree_scratch,
            tree_positions_ptr=logical_positions,
            tree_depth_ptr=tree_depth,
            tree_mask_ptr=tree_ancestor_mask,
            stride_tree_scratch_row=tree_scratch.stride(0),
            TREE_FIXUP=True,
            TREE_COMPRESS_RATIO=compress_ratio,
        )
        if dynamic:
            tree_kwargs.update(
                tree_mask_ptr=None,
                tree_anc_ptr=tree_ancestor_at_depth,
                TREE_DYNAMIC=True,
                TREE_D1=tree_ancestor_at_depth.shape[2],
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
        # Tree visible counts are written by prepare. The regular PDL score
        # reads them before gdc_wait, so this launch needs normal stream ordering.
        launch_pdl=False,
        num_warps=_IDX_WARPS or _decode_num_warps(k_cache.dtype, decode_query_len),
        **tree_kwargs,
        **({"ROW_CHUNK": row_chunk} if row_chunk else {}),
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


def qsa_tree_expand_block_indices(
    block_indices: torch.Tensor,
    query_positions: torch.Tensor,
    visible_blocks: torch.Tensor,
    tree_visible_blocks: torch.Tensor,
    num_tree_rows: int,
    tree_depth: torch.Tensor,
    tree_ancestor_at_depth: torch.Tensor,
    compress_ratio: int,
    token_topk: int,
    out: torch.Tensor,
    *,
    main_table: torch.Tensor | None = None,
    token_to_req: torch.Tensor | None = None,
    page_size: int = 0,
    physical_stride: int = 0,
) -> None:
    """``expand_qsa_block_indices`` with the tree remap for the leading
    ``num_tree_rows`` rows (``query_positions`` = flattened metadata positions,
    ``tree_visible_blocks`` their tree visible counts; ``visible_blocks`` serves the
    remaining rows). Static tree: ``tree_depth`` [V], ``tree_ancestor_at_depth`` [V, D +
    1]; dynamic trees: one topology per tree request in batch order, ``tree_depth`` [R,
    V], ``tree_ancestor_at_depth`` [R, V, D + 1] (int32, contiguous, R * V >=
    num_tree_rows).
    """
    assert token_topk % compress_ratio == 0
    block_topk = token_topk // compress_ratio
    output_width = token_topk + compress_ratio - 1
    dynamic = tree_ancestor_at_depth.dim() == 3
    num_nodes = tree_ancestor_at_depth.shape[-2]
    assert block_indices.shape == (query_positions.numel(), block_topk)
    assert visible_blocks.shape == query_positions.shape
    assert (
        0 <= num_tree_rows <= query_positions.numel() and num_tree_rows % num_nodes == 0
    )
    assert tree_visible_blocks.dtype == torch.int32
    assert tree_visible_blocks.shape[0] >= num_tree_rows
    assert tree_ancestor_at_depth.is_contiguous()
    if dynamic:
        assert tree_depth.dim() == 2 and tree_depth.is_contiguous()
        assert tree_ancestor_at_depth.shape[:2] == tree_depth.shape
        assert tree_depth.shape[0] * num_nodes >= num_tree_rows
    assert out.shape == (block_indices.shape[0], output_width + 1)
    if block_indices.shape[0] == 0:
        return
    column_block = 256
    grid = (block_indices.shape[0], triton.cdiv(output_width, column_block))
    physical = {}
    if main_table is not None:
        assert token_to_req is not None and token_to_req.shape == query_positions.shape
        assert token_to_req.stride(0) == main_table.stride(1) == 1
        assert main_table.shape[1] > 0 and physical_stride >= page_size > 0
        physical = dict(
            main_table=main_table,
            token_to_req=token_to_req,
            table_stride=main_table.stride(0),
            TABLE_COLS=main_table.shape[1],
            TABLE_ROWS=main_table.shape[0],
            PAGE_SIZE=page_size,
            PHYSICAL_STRIDE=physical_stride,
        )
    _qsa_tree_expand_kernel[grid](
        block_indices,
        query_positions,
        visible_blocks,
        tree_visible_blocks,
        tree_depth,
        tree_ancestor_at_depth,
        out,
        *block_indices.stride(),
        *out.stride(),
        num_tree_rows,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        COLUMN_BLOCK=column_block,
        TREE_V=num_nodes,
        TREE_D1=tree_ancestor_at_depth.shape[-1],
        num_warps=4,
        **physical,
        **({"TREE_DYNAMIC": True} if dynamic else {}),
    )


# Post-acceptance compaction

# Per-layer row of the compaction table (int64 [layers, 10]): element offsets of the
# layer's main K/V, ring, compressed and scratch tensors from the first layer's (columns
# 0-3), then the main / ring / compressed block tables as (element offset, row stride)
# pairs (columns 4-9).


@triton.jit
def _copy_rows(src, dst, ok, WIDTH: tl.constexpr, BLOCK_W: tl.constexpr):
    """Copy the rows src[i] -> dst[i] (i with ok[i]); every row is read before any is
    written.
    """
    width = tl.arange(0, BLOCK_W)
    mask = ok[:, None] & (width[None, :] < WIDTH)
    rows = tl.load(src[:, None] + width[None, :], mask=mask)
    tl.debug_barrier()
    tl.store(dst[:, None] + width[None, :], rows, mask=mask)


@triton.jit
def _compact_main_head(
    main_ptr,
    main_bt_ptr,
    table_ptr,
    layer,
    request,
    head,
    src_pos,
    dst_pos,
    move,
    main_stride_block,
    main_stride_token,
    main_stride_head,
    num_main_blocks,
    MAIN_PAGE: tl.constexpr,
    MAIN_WIDTH: tl.constexpr,
    MAIN_BT_WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    main_off = tl.load(table_ptr + layer * 10 + 0)
    bt_off = tl.load(table_ptr + layer * 10 + 4)
    bt_stride = tl.load(table_ptr + layer * 10 + 5)
    bt = main_bt_ptr + bt_off + request * bt_stride
    src_page = src_pos // MAIN_PAGE
    dst_page = dst_pos // MAIN_PAGE
    page_ok = move & (src_page < MAIN_BT_WIDTH) & (dst_page < MAIN_BT_WIDTH)
    src_block = tl.load(bt + src_page, mask=page_ok, other=-1).to(tl.int64)
    dst_block = tl.load(bt + dst_page, mask=page_ok, other=-1).to(tl.int64)
    ok = (
        page_ok
        & (src_block >= 0)
        & (src_block < num_main_blocks)
        & (dst_block >= 0)
        & (dst_block < num_main_blocks)
    )
    base = main_ptr + main_off + head * main_stride_head
    src = (
        base + src_block * main_stride_block + (src_pos % MAIN_PAGE) * main_stride_token
    )
    dst = (
        base + dst_block * main_stride_block + (dst_pos % MAIN_PAGE) * main_stride_token
    )
    _copy_rows(src, dst, ok, MAIN_WIDTH, BLOCK_W)


@triton.jit
def _compact_ring(
    ring_ptr,
    ring_bt_ptr,
    table_ptr,
    layer,
    request,
    src_pos,
    dst_pos,
    move,
    ring_stride_block,
    ring_stride_token,
    num_ring_blocks,
    RING_SIZE: tl.constexpr,
    RING_WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    ring_off = tl.load(table_ptr + layer * 10 + 1)
    bt_off = tl.load(table_ptr + layer * 10 + 6)
    bt_stride = tl.load(table_ptr + layer * 10 + 7)
    ring_block = tl.load(ring_bt_ptr + bt_off + request * bt_stride).to(tl.int64)
    # The null block 0 (dummy / padding requests) owns no ring and is never written.
    ok = move & (ring_block > 0) & (ring_block < num_ring_blocks)
    base = ring_ptr + ring_off + ring_block * ring_stride_block
    src = base + (src_pos % RING_SIZE) * ring_stride_token
    dst = base + (dst_pos % RING_SIZE) * ring_stride_token
    _copy_rows(src, dst, ok, RING_WIDTH, BLOCK_W)


@triton.jit
def _compact_compressed(
    comp_ptr,
    scratch_ptr,
    comp_bt_ptr,
    table_ptr,
    layer,
    request,
    path_nodes,
    dst_pos,
    move,
    comp_stride_block,
    comp_stride_token,
    scratch_stride_row,
    num_comp_blocks,
    COMP_PAGE: tl.constexpr,
    COMP_WIDTH: tl.constexpr,
    COMP_BT_WIDTH: tl.constexpr,
    TREE_V: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    comp_off = tl.load(table_ptr + layer * 10 + 2)
    scr_off = tl.load(table_ptr + layer * 10 + 3)
    bt_off = tl.load(table_ptr + layer * 10 + 8)
    bt_stride = tl.load(table_ptr + layer * 10 + 9)
    # A path node at depth j closes the group of logical position ctx + j; its key sits
    # in the scratch row of its verify row (request * V + node). Top-1 chain nodes (node
    # == depth) already wrote the canonical slot.
    closes = move & ((dst_pos + 1) % COMPRESS_RATIO == 0)
    group = (dst_pos + 1) // COMPRESS_RATIO - 1
    page = group // COMP_PAGE
    page_ok = closes & (page < COMP_BT_WIDTH)
    block = tl.load(
        comp_bt_ptr + bt_off + request * bt_stride + page, mask=page_ok, other=-1
    ).to(tl.int64)
    ok = page_ok & (block >= 0) & (block < num_comp_blocks)
    src = (
        scratch_ptr
        + scr_off
        + (request * TREE_V + tl.maximum(path_nodes, 0)).to(tl.int64)
        * scratch_stride_row
    )
    dst = (
        comp_ptr
        + comp_off
        + block * comp_stride_block
        + (group % COMP_PAGE) * comp_stride_token
    )
    _copy_rows(src, dst, ok, COMP_WIDTH, BLOCK_W)


@triton.jit
def _qsa_tree_compact_kernel(
    main_ptr,
    ring_ptr,
    comp_ptr,
    scratch_ptr,
    main_bt_ptr,
    ring_bt_ptr,
    comp_bt_ptr,
    table_ptr,
    seq_lens_ptr,
    accepted_ptr,
    stride_accepted_req,
    main_stride_block,
    main_stride_token,
    main_stride_head,
    ring_stride_block,
    ring_stride_token,
    comp_stride_block,
    comp_stride_token,
    scratch_stride_row,
    num_main_blocks,
    num_ring_blocks,
    num_comp_blocks,
    MAIN_PAGE: tl.constexpr,
    MAIN_WIDTH: tl.constexpr,
    MAIN_HEADS: tl.constexpr,
    MAIN_BT_WIDTH: tl.constexpr,
    RING_SIZE: tl.constexpr,
    RING_WIDTH: tl.constexpr,
    COMP_PAGE: tl.constexpr,
    COMP_WIDTH: tl.constexpr,
    COMP_BT_WIDTH: tl.constexpr,
    TREE_V: tl.constexpr,
    TREE_D: tl.constexpr,
    D_PAD: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    BLOCK_W: tl.constexpr,
) -> None:
    """Program (request, layer, part): part < MAIN_HEADS moves the main K|V rows of that
    KV head, part MAIN_HEADS the ring rows (raw key + RoPE-position tail), part
    MAIN_HEADS + 1 the compressed keys of closing path nodes. A program gathers all its
    rows before writing any (a destination ctx + j may be the source ctx + n_i of a
    shallower depth i).
    """
    request = tl.program_id(0)
    layer = tl.program_id(1)
    part = tl.program_id(2)
    ctx = tl.load(seq_lens_ptr + request).to(tl.int64) - TREE_V
    if ctx < 0:
        return
    depths = 1 + tl.arange(0, D_PAD)
    in_tree = depths <= TREE_D
    path_nodes = tl.load(
        accepted_ptr + request * stride_accepted_req + depths - 1,
        mask=in_tree,
        other=-1,
    )
    # The accepted path is the prefix of valid entries (the first -1 ends it).
    on_path = tl.cumsum((path_nodes < 0).to(tl.int32), axis=0) == 0
    on_path = on_path & in_tree & (path_nodes < TREE_V)
    move = on_path & (path_nodes != depths)
    src_pos = ctx + tl.maximum(path_nodes, 0)
    dst_pos = ctx + depths
    if part < MAIN_HEADS:
        _compact_main_head(
            main_ptr,
            main_bt_ptr,
            table_ptr,
            layer,
            request,
            part,
            src_pos,
            dst_pos,
            move,
            main_stride_block,
            main_stride_token,
            main_stride_head,
            num_main_blocks,
            MAIN_PAGE,
            MAIN_WIDTH,
            MAIN_BT_WIDTH,
            BLOCK_W,
        )
    elif part == MAIN_HEADS:
        _compact_ring(
            ring_ptr,
            ring_bt_ptr,
            table_ptr,
            layer,
            request,
            src_pos,
            dst_pos,
            move,
            ring_stride_block,
            ring_stride_token,
            num_ring_blocks,
            RING_SIZE,
            RING_WIDTH,
            BLOCK_W,
        )
    else:
        _compact_compressed(
            comp_ptr,
            scratch_ptr,
            comp_bt_ptr,
            table_ptr,
            layer,
            request,
            path_nodes,
            dst_pos,
            move,
            comp_stride_block,
            comp_stride_token,
            scratch_stride_row,
            num_comp_blocks,
            COMP_PAGE,
            COMP_WIDTH,
            COMP_BT_WIDTH,
            TREE_V,
            COMPRESS_RATIO,
            BLOCK_W,
        )


def _raw_view(t: torch.Tensor) -> torch.Tensor:
    """Bit-preserving integer view (2-byte -> int16, 1-byte -> uint8, 4-byte ->
    int32).
    """
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32}[t.element_size()])


def _offsets(tensors: Sequence[torch.Tensor]) -> tuple[torch.Tensor, list[int]]:
    base = tensors[0]
    size = base.element_size()
    offs = []
    for t in tensors:
        assert t.dtype == base.dtype and t.device == base.device
        delta = t.data_ptr() - base.data_ptr()
        assert delta % size == 0
        offs.append(delta // size)
    return base, offs


# Prepared compaction launches (layer table, strides, constexprs), keyed by the layers'
# tensors: the caches and block tables are persistent buffers, so the steady state only
# computes the key and launches. Plans hold no cache tensor.
_COMPACT_PLANS: dict[tuple, tuple] = {}
_MAX_COMPACT_PLANS = 64


def _compact_plan(
    main_kv_caches,
    ring_caches,
    compressed_caches,
    tree_scratches,
    main_block_tables,
    ring_block_tables,
    compressed_block_tables,
    tree_num_nodes,
    tree_max_depth,
    compress_ratio,
    device,
):
    num_layers = len(main_kv_caches)
    assert num_layers > 0
    lists = (
        ring_caches,
        compressed_caches,
        tree_scratches,
        main_block_tables,
        ring_block_tables,
        compressed_block_tables,
    )
    assert all(len(x) == num_layers for x in lists)
    mains = [_raw_view(t) for t in main_kv_caches]
    rings = [_raw_view(t) for t in ring_caches]
    comps = [_raw_view(t) for t in compressed_caches]
    scrs = [_raw_view(t) for t in tree_scratches]
    # One specialization serves every layer: identical cache / scratch layouts,
    # identical block-table widths.
    for kind in (mains, rings, comps, scrs):
        assert all(
            t.shape == kind[0].shape and t.stride() == kind[0].stride() for t in kind
        )
    assert (
        mains[0].dim() == rings[0].dim() == comps[0].dim() == 4 and scrs[0].dim() == 2
    )
    assert rings[0].shape[2] == comps[0].shape[2] == 1
    assert (
        mains[0].stride(-1)
        == rings[0].stride(-1)
        == comps[0].stride(-1)
        == scrs[0].stride(-1)
        == 1
    )
    assert comps[0].dtype == scrs[0].dtype and comps[0].shape[-1] == scrs[0].shape[-1]
    for bts in (main_block_tables, ring_block_tables, compressed_block_tables):
        assert all(t.dim() == 2 and t.shape[1] == bts[0].shape[1] for t in bts)
        assert all(t.dtype == torch.int32 and t.stride(1) == 1 for t in bts)
    _, main_offs = _offsets(mains)
    _, ring_offs = _offsets(rings)
    _, comp_offs = _offsets(comps)
    _, scr_offs = _offsets(scrs)
    _, mbt_offs = _offsets(main_block_tables)
    _, rbt_offs = _offsets(ring_block_tables)
    _, cbt_offs = _offsets(compressed_block_tables)
    rows = [
        [
            main_offs[layer],
            ring_offs[layer],
            comp_offs[layer],
            scr_offs[layer],
            mbt_offs[layer],
            main_block_tables[layer].stride(0),
            rbt_offs[layer],
            ring_block_tables[layer].stride(0),
            cbt_offs[layer],
            compressed_block_tables[layer].stride(0),
        ]
        for layer in range(num_layers)
    ]
    table = torch.tensor(rows, dtype=torch.int64, device=device)
    main_heads, main_width = mains[0].shape[2], mains[0].shape[3]
    ring_width, comp_width = rings[0].shape[3], comps[0].shape[3]
    tail = (
        mains[0].stride(0),
        mains[0].stride(1),
        mains[0].stride(2),
        rings[0].stride(0),
        rings[0].stride(1),
        comps[0].stride(0),
        comps[0].stride(1),
        scrs[0].stride(0),
        mains[0].shape[0],
        rings[0].shape[0],
        comps[0].shape[0],
    )
    constexprs = dict(
        MAIN_PAGE=mains[0].shape[1],
        MAIN_WIDTH=main_width,
        MAIN_HEADS=main_heads,
        MAIN_BT_WIDTH=main_block_tables[0].shape[1],
        RING_SIZE=rings[0].shape[1],
        RING_WIDTH=ring_width,
        COMP_PAGE=comps[0].shape[1],
        COMP_WIDTH=comp_width,
        COMP_BT_WIDTH=compressed_block_tables[0].shape[1],
        TREE_V=tree_num_nodes,
        TREE_D=tree_max_depth,
        D_PAD=triton.next_power_of_2(max(tree_max_depth, 1)),
        COMPRESS_RATIO=compress_ratio,
        BLOCK_W=triton.next_power_of_2(max(main_width, ring_width, comp_width)),
        num_warps=4,
    )
    return table, tail, constexprs, (num_layers, main_heads + 2), scrs[0].shape[0]


def qsa_tree_compact_caches(
    main_kv_caches: Sequence[torch.Tensor],
    ring_caches: Sequence[torch.Tensor],
    compressed_caches: Sequence[torch.Tensor],
    tree_scratches: Sequence[torch.Tensor],
    main_block_tables: Sequence[torch.Tensor],
    ring_block_tables: Sequence[torch.Tensor],
    compressed_block_tables: Sequence[torch.Tensor],
    seq_lens: torch.Tensor,
    accepted_nodes: torch.Tensor,
    tree_num_nodes: int,
    tree_max_depth: int,
    compress_ratio: int,
) -> None:
    """Move the accepted path's cache rows of every QSA layer to their canonical
    positions, in one launch.

    Per layer l (all lists have one entry per layer, the same layouts across layers):
      main_kv_caches[l]   [blocks, page, kv_heads, 2 * head_dim]
      (``attn.kv_cache.transpose(1, 2)``; bf16 or fp8 bytes) ring_caches[l]
      [blocks, S, 1, width] (``indexer.raw_key_cache.kv_cache``, raw key + RoPE-position
      tail) compressed_caches[l] [blocks, page, 1, head_dim]
      (``indexer.compressed_key_cache.kv_cache``) tree_scratches[l]   [rows, head_dim]
      (``indexer.tree_scratch``, written by the tree verify forward) *_block_tables[l]
      [>= num_reqs, width] int32 of the layer's three cache groups (verify-step
      metadata)
    seq_lens            [>= num_reqs] int32: the verify step's seq_lens (ctx = seq_len -
    V); a request with
                        seq_len < V is skipped.
    accepted_nodes      [num_reqs, >= D] int32: node index accepted at depth j + 1
    (column j), -1 after the last
                        accepted node. Request i = the i-th (decode) request of the
                        verify batch.

    For every accepted node n_j != j (depth j >= 1): main K|V slot ctx + n_j -> ctx + j
    (all KV heads, raw bytes; K is already RoPE'd at ctx + j), ring row (ctx + n_j) % S
    -> (ctx + j) % S (with the tail), and if ctx + j + 1 is a multiple of R the scratch
    key of n_j -> the canonical compressed slot of group (ctx + j + 1) // R - 1. Nodes
    with n_j == j (top-1 chain prefix, incl. the root) already wrote canonical rows.
    Must run after every tree verify forward, before the next forward touches these
    caches. CUDA-graph capturable (after one eager call).
    """
    num_reqs = accepted_nodes.shape[0]
    if num_reqs == 0:
        return
    key = (tree_num_nodes, tree_max_depth, compress_ratio, len(main_kv_caches))
    for kind in (main_kv_caches, ring_caches, compressed_caches, tree_scratches):
        first = kind[0]
        key += (first.dtype, tuple(first.shape), first.stride()) + tuple(
            t.data_ptr() for t in kind
        )
    for kind in (main_block_tables, ring_block_tables, compressed_block_tables):
        key += tuple((t.data_ptr(), t.stride(0), t.shape[1]) for t in kind)
    plan = _COMPACT_PLANS.get(key)
    if plan is None:
        plan = _compact_plan(
            main_kv_caches,
            ring_caches,
            compressed_caches,
            tree_scratches,
            main_block_tables,
            ring_block_tables,
            compressed_block_tables,
            tree_num_nodes,
            tree_max_depth,
            compress_ratio,
            accepted_nodes.device,
        )
        if len(_COMPACT_PLANS) >= _MAX_COMPACT_PLANS:
            _COMPACT_PLANS.clear()
        _COMPACT_PLANS[key] = plan
    table, tail, constexprs, (num_layers, num_parts), scratch_rows = plan
    assert accepted_nodes.dtype == torch.int32 and accepted_nodes.stride(-1) == 1
    assert accepted_nodes.shape[1] >= tree_max_depth and seq_lens.shape[0] >= num_reqs
    assert scratch_rows >= num_reqs * tree_num_nodes
    # Base tensors = layer 0's; the table holds every layer's element offsets from them.
    _qsa_tree_compact_kernel[(num_reqs, num_layers, num_parts)](
        _raw_view(main_kv_caches[0]),
        _raw_view(ring_caches[0]),
        _raw_view(compressed_caches[0]),
        _raw_view(tree_scratches[0]),
        main_block_tables[0],
        ring_block_tables[0],
        compressed_block_tables[0],
        table,
        seq_lens,
        accepted_nodes,
        accepted_nodes.stride(0),
        *tail,
        **constexprs,
    )


class QSATreeCompaction:
    """``qsa_tree_compact_caches`` prepared once for fixed layers / caches / block-table
    buffers (the engine's persistent buffers): a call only launches the kernel.
    ``compaction(seq_lens, accepted_nodes)``.
    """

    def __init__(
        self,
        main_kv_caches,
        ring_caches,
        compressed_caches,
        tree_scratches,
        main_block_tables,
        ring_block_tables,
        compressed_block_tables,
        tree_num_nodes: int,
        tree_max_depth: int,
        compress_ratio: int,
    ):
        table, tail, constexprs, dims, scratch_rows = _compact_plan(
            main_kv_caches,
            ring_caches,
            compressed_caches,
            tree_scratches,
            main_block_tables,
            ring_block_tables,
            compressed_block_tables,
            tree_num_nodes,
            tree_max_depth,
            compress_ratio,
            main_kv_caches[0].device,
        )
        self._head = (
            _raw_view(main_kv_caches[0]),
            _raw_view(ring_caches[0]),
            _raw_view(compressed_caches[0]),
            _raw_view(tree_scratches[0]),
            main_block_tables[0],
            ring_block_tables[0],
            compressed_block_tables[0],
            table,
        )
        self._tail, self._constexprs, self._dims, self._scratch_rows = (
            tail,
            constexprs,
            dims,
            scratch_rows,
        )
        self.tree_num_nodes, self.tree_max_depth = tree_num_nodes, tree_max_depth

    def __call__(self, seq_lens: torch.Tensor, accepted_nodes: torch.Tensor) -> None:
        num_reqs = accepted_nodes.shape[0]
        if num_reqs == 0:
            return
        assert accepted_nodes.dtype == torch.int32 and accepted_nodes.stride(-1) == 1
        assert (
            accepted_nodes.shape[1] >= self.tree_max_depth
            and seq_lens.shape[0] >= num_reqs
        )
        assert self._scratch_rows >= num_reqs * self.tree_num_nodes
        _qsa_tree_compact_kernel[(num_reqs, *self._dims)](
            *self._head,
            seq_lens,
            accepted_nodes,
            accepted_nodes.stride(0),
            *self._tail,
            **self._constexprs,
        )


def _active_layer_rows(layers, attn_metadata):
    if isinstance(attn_metadata, Sequence) and not isinstance(attn_metadata, Mapping):
        attn_metadata = attn_metadata[0]
    for layer in layers:
        main = attn_metadata.get(layer.layer_name)
        indexer = layer.indexer
        if main is None or getattr(indexer, "tree_scratch", None) is None:
            continue
        raw = attn_metadata[indexer.raw_key_cache.prefix]
        compressed = attn_metadata[indexer.compressed_key_cache.prefix]
        caches = (
            layer.kv_cache.transpose(1, 2),
            indexer.raw_key_cache.kv_cache,
            indexer.compressed_key_cache.kv_cache,
            indexer.tree_scratch,
        )
        tables = (main.block_table, raw.block_table, compressed.block_table)
        yield caches, tables, raw.seq_lens, indexer.compress_ratio


def _layer_tensors(layers, attn_metadata):
    """Bound caches and tables of the target layers participating in this forward."""
    items = ([], [], [], [], [], [], [])
    seq_lens = ratio = None
    for row in _active_layer_rows(layers, attn_metadata):
        caches, tables, seq_lens, ratio = row
        for column, tensor in zip(items, (*caches, *tables)):
            column.append(tensor)
    return items, seq_lens, ratio


def _layer_groups(layers, attn_metadata):
    """A launch shares cache layout and dtype. KV dtype skip-lists can split them."""
    groups = {}
    for caches, tables, seq_lens, ratio in _active_layer_rows(layers, attn_metadata):
        layout = (
            ratio,
            tuple((t.dtype, t.shape, t.stride()) for t in caches),
            tuple(t.shape[1] for t in tables),
        )
        if layout not in groups:
            groups[layout] = (([], [], [], [], [], [], []), seq_lens, ratio)
        for column, tensor in zip(groups[layout][0], (*caches, *tables)):
            column.append(tensor)
    return groups.values()


def qsa_tree_compaction_for(
    layers: Sequence[Any],
    attn_metadata: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    tree: Any,
) -> Callable[[torch.Tensor, torch.Tensor], None] | None:
    """Prepared compaction for the target model's QSA layers (``Qwen4ExpQSAAttention``
    modules), with the caches, tree scratches and block-table buffers of a tree verify
    step's attention-metadata dict. Valid while those buffers stay the same tensors
    (vLLM's persistent block-table buffers); call it with each verify step's seq_lens
    (ctx = seq_len - V) and accepted nodes. ``tree``: ``SpecTree`` or
    ``DynamicTreeSpec`` (V and D).
    """
    plans = [
        QSATreeCompaction(*items, tree.num_nodes, tree.max_depth, ratio)
        for items, _, ratio in _layer_groups(layers, attn_metadata)
    ]
    if not plans:
        return None
    if len(plans) == 1:
        return plans[0]

    def compact(seq_lens: torch.Tensor, accepted_nodes: torch.Tensor) -> None:
        for plan in plans:
            plan(seq_lens, accepted_nodes)

    return compact


def qsa_tree_compact(
    layers: Sequence[Any],
    attn_metadata: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    tree: Any,
    accepted_nodes: torch.Tensor,
) -> None:
    """Engine entry point (one call per tree verify step, after acceptance, before the
    next forward that touches these caches): ``qsa_tree_compact_caches`` for the target
    model's QSA layers (``Qwen4ExpQSAAttention`` modules), with caches, tree scratches,
    block tables and seq_lens taken from the layers and from the verify step's
    attention-metadata dict (the one the tree verify forward ran with). ``tree`` is the
    ``SpecTree`` or the ``DynamicTreeSpec`` (only V and D are read: the accepted path
    carries the topology); ``accepted_nodes`` [num_decode_reqs, >= D] int32 as in
    ``qsa_tree_compact_caches``. One launch per cache layout.
    """
    for items, seq_lens, ratio in _layer_groups(layers, attn_metadata):
        qsa_tree_compact_caches(
            *items,
            seq_lens,
            accepted_nodes,
            tree.num_nodes,
            tree.max_depth,
            ratio,
        )


__all__ = [
    "QSATreeCompaction",
    "qsa_tree_compact",
    "qsa_tree_compact_caches",
    "qsa_tree_compaction_for",
    "qsa_tree_expand_block_indices",
    "qsa_tree_select_paged_decode",
]
