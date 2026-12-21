# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged BF16 indexer with native RoPE and sparse scoring."""

from bisect import bisect_right
from typing import cast

import torch
from torch import nn

from vllm import _custom_ops as ops
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.indexer_topk import RADIX_TOPK_WORKSPACE_SIZE
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.models.deepseek_v4.attention import DeepseekV4IndexerCache
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import AttentionBackend

from .compressor import NexN3Compressor
from .sparse_mla import (
    NexN3BF16FlashMLAMetadata,
    NexN3BF16SparseMLABackend,
)

logger = init_logger(__name__)


def native_topk_indices(scores, topk):
    """CUDA top-k membership sorted into ascending logical ID order."""
    keys = scores.shape[-1]
    selected = min(topk, keys)
    output = torch.full(
        (*scores.shape[:-1], topk), -1, dtype=torch.int32, device=scores.device
    )
    if selected == 0:
        return output
    values, ids = scores.topk(selected, dim=-1, sorted=False)
    ids = ids.to(torch.int32).masked_fill(torch.isneginf(values), keys)
    ids = ids.sort(dim=-1).values
    output[..., :selected] = ids.masked_fill(ids == keys, -1)
    return output


@torch.no_grad()
def indexer_topk(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    weights: torch.Tensor,
    positions: torch.Tensor,
    token_to_request: torch.Tensor,
    block_table: torch.Tensor,
    topk: int,
    compress_ratio: int = 4,
    *,
    max_keys: int,
    out: torch.Tensor,
    is_decode: bool = False,
    query_bounds: tuple[list[int], list[int]] | None = None,
) -> torch.Tensor:
    """Select native BF16 indexer keys in ascending per-request logical order."""
    assert q.is_cuda and q.dtype == k_cache.dtype == weights.dtype == torch.bfloat16
    assert topk >= 0 and compress_ratio >= 1 and max_keys >= 0
    assert q.ndim == 3 and k_cache.ndim == 3 and out.ndim == 2 and out.shape[1] == topk
    max_keys = min(max_keys, block_table.shape[1] * k_cache.shape[1])
    if (
        q.shape[0] == 0
        or topk == 0
        or max_keys == 0
        or k_cache.shape[0] == 0
        or block_table.shape[0] == 0
    ):
        out.fill_(-1)
        return out
    if query_bounds is not None or max_keys < topk or out.shape[0] > q.shape[0]:
        out.fill_(-1)
    return _indexer_topk_cuda(
        q,
        k_cache,
        weights,
        positions,
        token_to_request,
        block_table,
        topk,
        compress_ratio,
        max_keys=max_keys,
        out=out,
        is_decode=is_decode,
        query_bounds=query_bounds,
    )


@triton.jit(
    do_not_specialize=[
        "query_start",
        "key_start",
        "max_keys",
        "score_stride",
        "rows",
        "T_S0",
        "NUM_REQUESTS",
        "TABLE_PAGES",
    ],
)
def _paged_score_kernel(
    Q,
    Cache,
    Weights,
    Positions,
    Requests,
    Table,
    Scores,
    query_start,
    key_start,
    max_keys,
    score_stride,
    Q_S0: tl.constexpr,
    Q_S1: tl.constexpr,
    Q_S2: tl.constexpr,
    K_S0: tl.constexpr,
    K_S1: tl.constexpr,
    K_S2: tl.constexpr,
    W_S0: tl.constexpr,
    W_S1: tl.constexpr,
    P_STRIDE: tl.constexpr,
    R_STRIDE: tl.constexpr,
    T_S0,
    T_S1: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    STORAGE_BLOCK: tl.constexpr,
    PAGES: tl.constexpr,
    NUM_REQUESTS,
    TABLE_PAGES,
    COMPRESS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TileEnds=None,
    rows=0,
    ROW_BLOCK: tl.constexpr = 1,
):
    if TileEnds is not None:
        worker = tl.program_id(0)
        lane = tl.arange(0, ROW_BLOCK)
        prefix = tl.load(TileEnds + query_start + lane, lane < rows, other=0x7FFFFFFF)
        total = tl.load(TileEnds + query_start + rows - 1)
        count = tl.cdiv(tl.maximum(total - worker, 0), tl.num_programs(0))
    else:
        count = 1
    for i in range(count):
        if TileEnds is not None:
            tile = worker + i * tl.num_programs(0)
            row_id = tl.sum((tile >= prefix).to(tl.int32), axis=0)
            first = tl.max(tl.where(lane == row_id - 1, prefix, 0), axis=0)
            row = row_id.to(tl.int64)
            start = (tile - first) * BLOCK_N
        else:
            row = tl.program_id(0).to(tl.int64)
            start = tl.program_id(1) * BLOCK_N
        query = query_start + row
        request = tl.load(Requests + query * R_STRIDE).to(tl.int64)
        position = tl.load(Positions + query * P_STRIDE)
        available = tl.minimum(max_keys, (position + 1) // COMPRESS)
        block_start = key_start + start
        columns = start + tl.arange(0, BLOCK_N)
        key_ids = key_start + columns
        values = tl.full((BLOCK_N,), -float("inf"), tl.float32)
        if block_start < available and request >= 0 and request < NUM_REQUESTS:
            logical_pages = key_ids // STORAGE_BLOCK
            valid = (
                (key_ids < max_keys)
                & (key_ids < (position + 1) // COMPRESS)
                & (request >= 0)
                & (request < NUM_REQUESTS)
                & (logical_pages < TABLE_PAGES)
            )
            pages = tl.load(
                Table + request * T_S0 + logical_pages.to(tl.int64) * T_S1,
                valid,
                other=-1,
            ).to(tl.int64)
            valid = valid & (pages >= 0) & (pages < PAGES)
            heads = tl.arange(0, BLOCK_H)
            dims = tl.arange(0, BLOCK_D)
            query_values = tl.load(
                Q + query * Q_S0 + heads[:, None] * Q_S1 + dims[None, :] * Q_S2,
                (heads[:, None] < HEADS) & (dims[None, :] < DIM),
                other=0,
            )
            # Cast pages BEFORE stride multiplication: large, padded caches can exceed
            # 2**31 elements even though their logical key IDs still fit in int32.
            key_values = tl.load(
                Cache
                + pages[None, :] * K_S0
                + (key_ids[None, :] % STORAGE_BLOCK).to(tl.int64) * K_S1
                + dims[:, None] * K_S2,
                valid[None, :] & (dims[:, None] < DIM),
                other=0,
            )
            weights = tl.load(
                Weights + query * W_S0 + heads * W_S1, heads < HEADS, other=0
            ).to(tl.float32)
            weights = (weights * (HEADS**-0.5)) * (DIM**-0.5)
            dots = tl.dot(query_values, key_values, out_dtype=tl.float32)
            values = tl.sum(tl.maximum(dots, 0) * weights[:, None], axis=0)
            values = tl.where(valid, values, -float("inf"))
        tl.store(Scores + row * score_stride + columns, values, key_ids < max_keys)


@triton.jit(do_not_specialize=["query_start", "max_keys", "T_S0", "NUM_REQUESTS"])
def _fill_visible_indices(
    Positions,
    Requests,
    Table,
    Out,
    query_start,
    max_keys,
    P_STRIDE: tl.constexpr,
    R_STRIDE: tl.constexpr,
    T_S0,
    T_S1: tl.constexpr,
    O_S0: tl.constexpr,
    O_S1: tl.constexpr,
    NUM_REQUESTS,
    TABLE_PAGES,
    PAGES: tl.constexpr,
    STORAGE_BLOCK: tl.constexpr,
    COMPRESS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = query_start + tl.program_id(0)
    ids = tl.arange(0, BLOCK)
    position = tl.load(Positions + row * P_STRIDE)
    request = tl.load(Requests + row * R_STRIDE).to(tl.int64)
    visible = (
        (ids < tl.minimum(max_keys, (position + 1) // COMPRESS))
        & (request >= 0)
        & (request < NUM_REQUESTS)
        & (ids // STORAGE_BLOCK < TABLE_PAGES)
    )
    pages = tl.load(
        Table + request * T_S0 + (ids // STORAGE_BLOCK) * T_S1, visible, other=-1
    )
    valid = visible & (pages >= 0) & (pages < PAGES)
    offsets = tl.cumsum(valid.to(tl.int32)) - 1
    tl.store(Out + row * O_S0 + offsets * O_S1, ids, valid)


@triton.jit(do_not_specialize=["max_keys", "SCORE_S0"])
def _fused_topk_indices_kernel(
    scores_ptr,
    out_ptr,
    max_keys,
    SCORE_S0,
    OUT_S0,
    OUT_S1,
    BLOCK: tl.constexpr,
    KEEP: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < max_keys
    scores = tl.load(
        scores_ptr + row * SCORE_S0 + offsets,
        mask=mask,
        other=-float("inf"),
    )

    # Monotonic float32 -> uint32 (stored in int64), then pack a descending
    # index tie-break into the low 16 bits. max_keys is capped well below
    # 2**16 for the fused path.
    bits = scores.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    sign = bits & 0x80000000
    keys = tl.where(sign != 0, bits ^ 0xFFFFFFFF, bits | 0x80000000)
    packed = (keys << 16) | (0xFFFF - offsets.to(tl.int64))

    top = tl.topk(packed, KEEP, dim=0)
    ids = 0xFFFF - (top & 0xFFFF)
    selected_keys = top >> 16
    # -inf is the invalid/unavailable-key sentinel. It maps to 0x007FFFFF
    # after the monotonic transform.
    ids = tl.where(selected_keys == 0x007FFFFF, max_keys, ids)
    ids = tl.sort(ids, dim=0, descending=False)
    ids = tl.where(ids == max_keys, -1, ids)

    columns = tl.arange(0, KEEP)
    tl.store(
        out_ptr + row * OUT_S0 + columns * OUT_S1,
        ids.to(tl.int32),
    )


def _fused_topk_indices(scores: torch.Tensor, out: torch.Tensor, keep: int):
    rows, max_keys = scores.shape
    block = triton.next_power_of_2(max_keys)
    _fused_topk_indices_kernel[(rows,)](
        scores,
        out,
        max_keys,
        scores.stride(0),
        out.stride(0),
        out.stride(1),
        BLOCK=block,
        KEEP=keep,
        num_warps=8,
    )


@triton.jit
def _decode_row_ends(
    Positions,
    Ends,
    stride,
    rows,
    width,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
    TileEnds=None,
    CHUNK: tl.constexpr = 0,
):
    lane = tl.arange(0, BLOCK)
    i = tl.program_id(0) * (CHUNK if CHUNK else BLOCK) + lane
    mask = (i < rows) & ((lane < CHUNK) if CHUNK else True)
    pos = tl.load(Positions + i * stride, mask, other=-1)
    ends = tl.minimum(tl.maximum((pos + 1) // RATIO, 0), width)
    tl.store(Ends + i, ends, mask)
    if TileEnds is not None:
        # Prefix ends are local to each score chunk, in units of 128 keys.
        tiles = tl.where(mask, tl.cdiv(ends, 128), 0)
        tl.store(TileEnds + i, tl.cumsum(tiles, axis=0), mask)


@triton.jit(do_not_specialize=["width", "score_stride"])
def _sort_cooperative_ids(Scores, Out, width, score_stride, KEEP: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, KEEP)
    ids = tl.load(Out + row * KEEP + col)
    valid = (ids >= 0) & (ids < width)
    score = tl.load(Scores + row * score_stride + ids, valid, other=-float("inf"))
    ordered = tl.sort(tl.where(valid & (score != -float("inf")), ids, width), dim=0)
    tl.store(Out + row * KEEP + col, tl.where(ordered == width, -1, ordered))


@triton.jit(do_not_specialize=["query_start", "rows", "width"])
def _prefill_row_ends(
    Positions,
    Ends,
    stride,
    query_start,
    rows,
    width,
    RATIO: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.arange(0, BLOCK)
    pos = tl.load(Positions + (query_start + i) * stride, i < rows, other=-1)
    ends = tl.minimum(tl.maximum((pos + 1) // RATIO, 0), width)
    tl.store(Ends + i, ends, i < rows)


def _indexer_topk_cuda(
    q,
    k_cache,
    weights,
    positions,
    token_to_request,
    block_table,
    topk,
    compress_ratio=4,
    *,
    max_keys,
    out,
    is_decode,
    query_bounds,
):
    """Select logical IDs from validated nonempty inputs."""
    queries, heads, dim = q.shape
    query_chunk_size = 64 if is_decode else 1024
    score_stride = triton.cdiv(max_keys, 4) * 4
    chunk_queries = min(
        query_chunk_size, queries, max(1, (8 << 20) // (4 * score_stride))
    )
    use_cooperative = (
        is_decode
        and query_bounds is None
        and topk == 512
        and max_keys >= topk
        and chunk_queries <= 64
        and out.is_contiguous()
        and current_platform.is_device_capability(90)
        and hasattr(torch.ops._C, "cooperative_topk")
    )
    use_persistent = (
        query_bounds is not None
        and topk == 512
        and max_keys >= topk
        and out.is_contiguous()
        and current_platform.is_device_capability(90)
        and hasattr(torch.ops._C, "persistent_topk")
    )

    # The selector reads only the per-row GPU length. Keep its captured row
    # stride fixed and let the scorer skip untouched columns on every replay.
    active_only = use_cooperative and max_keys > 8192
    if active_only:
        chunk_queries = min(64, queries, max(1, (64 << 20) // (4 * score_stride)))

    tile_ends = None
    if use_cooperative:
        ends = torch.empty((queries,), device=q.device, dtype=torch.int32)
        workspace = torch.empty(
            RADIX_TOPK_WORKSPACE_SIZE, device=q.device, dtype=torch.uint8
        )
        if active_only:
            tile_ends = torch.empty_like(ends)
        group = chunk_queries if active_only else 128
        _decode_row_ends[(triton.cdiv(queries, group),)](
            positions,
            ends,
            positions.stride(0),
            queries,
            max_keys,
            compress_ratio,
            max(16, triton.next_power_of_2(group)),
            TileEnds=tile_ends,
            CHUNK=group,
            num_warps=4,
        )
    if use_persistent:
        ends = torch.empty((chunk_queries,), dtype=torch.int32, device=q.device)
        workspace = torch.empty(
            (RADIX_TOPK_WORKSPACE_SIZE,), dtype=torch.uint8, device=q.device
        )
    scores = torch.empty(
        (chunk_queries, score_stride), device=q.device, dtype=torch.float32
    )
    for query_start in range(0, queries, chunk_queries):
        rows = min(chunk_queries, queries - query_start)
        chunk_keys = max_keys
        if query_bounds is not None:
            offsets, seq_lens = query_bounds
            query_end = query_start + rows
            first = bisect_right(offsets, query_start) - 1
            visible_end = max(
                (
                    seq_lens[i] - max(0, offsets[i + 1] - query_end)
                    for i in range(first, bisect_right(offsets, query_end - 1))
                    if offsets[i + 1] > offsets[i]
                ),
                default=0,
            )
            chunk_keys = min(max_keys, max(0, visible_end // compress_ratio))
            if chunk_keys == 0:
                continue
            if chunk_keys <= topk:
                _fill_visible_indices[(rows,)](
                    positions,
                    token_to_request,
                    block_table,
                    out,
                    query_start,
                    chunk_keys,
                    positions.stride(0),
                    token_to_request.stride(0),
                    *block_table.stride(),
                    *out.stride(),
                    block_table.shape[0],
                    block_table.shape[1],
                    k_cache.shape[0],
                    k_cache.shape[1],
                    compress_ratio,
                    triton.next_power_of_2(chunk_keys),
                    num_warps=4,
                )
                continue
        score_tiles = triton.cdiv(chunk_keys, 128)
        grid = (min(1024, rows * score_tiles),) if active_only else (rows, score_tiles)
        _paged_score_kernel[grid](
            q,
            k_cache,
            weights,
            positions,
            token_to_request,
            block_table,
            scores,
            query_start,
            0,
            chunk_keys,
            scores.stride(0),
            *q.stride(),
            *k_cache.stride(),
            *weights.stride(),
            positions.stride(0),
            token_to_request.stride(0),
            *block_table.stride(),
            heads,
            dim,
            k_cache.shape[1],
            k_cache.shape[0],
            block_table.shape[0],
            block_table.shape[1],
            compress_ratio,
            max(16, triton.next_power_of_2(heads)),
            max(32, triton.next_power_of_2(dim)),
            128,
            num_warps=4,
            enable_fp_fusion=False,
            TileEnds=tile_ends,
            rows=rows if active_only else 0,
            ROW_BLOCK=max(16, triton.next_power_of_2(rows)) if active_only else 1,
        )
        keep = min(topk, chunk_keys)
        out_slice = out[query_start : query_start + rows, :keep]
        selected_scores = scores[:rows, :chunk_keys]
        if use_cooperative:
            torch.ops._C.cooperative_topk(
                selected_scores,
                ends[query_start : query_start + rows],
                out_slice,
                workspace,
                keep,
                chunk_keys,
            )
            _sort_cooperative_ids[(rows,)](
                selected_scores, out_slice, chunk_keys, scores.stride(0), keep
            )
        elif use_persistent:
            _prefill_row_ends[(1,)](
                positions,
                ends,
                positions.stride(0),
                query_start,
                rows,
                chunk_keys,
                compress_ratio,
                triton.next_power_of_2(chunk_queries),
                num_warps=4,
            )
            torch.ops._C.persistent_topk(
                selected_scores, ends[:rows], out_slice, workspace, keep, chunk_keys
            )
            _sort_cooperative_ids[(rows,)](
                selected_scores, out_slice, chunk_keys, scores.stride(0), keep
            )
        elif not is_decode and keep == 512 and max_keys <= 4096:
            _fused_topk_indices(selected_scores, out_slice, keep)
        else:
            out_slice.copy_(native_topk_indices(selected_scores, keep))
    return out


class NexN3BF16IndexerCache(DeepseekV4IndexerCache):
    """BF16 paged indexer K-cache backed by Nex-N3's BF16 sparse MLA metadata."""

    def get_attn_backend(self) -> type[AttentionBackend]:
        return NexN3BF16SparseMLABackend


class NexN3Indexer(nn.Module):
    def __init__(
        self,
        vllm_config,
        config,
        hidden_size: int,
        q_lora_rank: int,
        cache_config,
        topk_indices_buffer: torch.Tensor | None,
        compress_ratio: int = 1,
        prefix: str = "",
    ):
        super().__init__()
        self.vllm_config = vllm_config
        self.config = config
        self.topk_tokens = config.index_topk
        self.n_head = config.index_n_heads
        self.head_dim = config.index_head_dim
        self.rope_dim = config.qk_rope_head_dim
        self.q_lora_rank = q_lora_rank
        self.compress_ratio = compress_ratio
        logger.info_once("Using BF16 indexer cache for Nex-N3 Lightning Indexer.")

        self.wq_b = ReplicatedLinear(
            self.q_lora_rank,
            self.head_dim * self.n_head,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.wq_b",
        )
        self.weights_proj = ReplicatedLinear(
            hidden_size,
            self.n_head,
            bias=False,
            quant_config=None,
            prefix=f"{prefix}.weights_proj",
        )
        self.softmax_scale = self.head_dim**-0.5
        self.topk_indices_buffer = topk_indices_buffer
        self.max_model_len = (
            vllm_config.model_config.max_model_len // self.compress_ratio
        )
        self.prefix = prefix
        assert cache_config is not None, "Nex-N3 indexer requires cache_config"
        self.k_cache = NexN3BF16IndexerCache(
            head_dim=self.head_dim,
            dtype=torch.bfloat16,
            prefix=f"{prefix}.k_cache",
            cache_config=cache_config,
            compress_ratio=self.compress_ratio,
        )
        self.compressor = NexN3Compressor(
            vllm_config=vllm_config,
            compress_ratio=self.compress_ratio,
            hidden_size=hidden_size,
            head_dim=self.head_dim,
            rotate=False,
            prefix=f"{prefix}.compressor",
            k_cache_prefix=self.k_cache.prefix,
            use_fp4_cache=False,
        )

    def prepare_q_and_cache(
        self,
        qr: torch.Tensor,
        compressed_kv_score: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb,
    ) -> torch.Tensor:
        q, _ = self.wq_b(qr)
        q = q.view(-1, self.n_head, self.head_dim).contiguous()
        if q.numel():
            ops.rotary_embedding(
                positions,
                q,
                None,
                self.head_dim,
                rotary_emb.cos_sin_cache,
                False,
                rope_dim_offset=self.head_dim - rotary_emb.cos_sin_cache.shape[-1],
            )
        self.compressor(compressed_kv_score, positions, rotary_emb)
        return q

    def select_topk(
        self,
        q: torch.Tensor,
        indexer_weights: torch.Tensor,
        positions: torch.Tensor,
    ) -> None:
        forward_context = get_forward_context()
        metadata = forward_context.attn_metadata
        if not isinstance(metadata, dict):
            return
        index_meta = cast(NexN3BF16FlashMLAMetadata, metadata[self.k_cache.prefix])
        assert self.topk_indices_buffer is not None
        count = index_meta.slot_mapping.numel()
        max_keys = index_meta.max_seq_len // self.compress_ratio
        in_full_cg = forward_context.cudagraph_runtime_mode.has_full_cudagraphs()
        if index_meta.max_query_len == 1 and in_full_cg:
            max_keys = self.max_model_len
        bounds = index_meta.indexer_bounds
        if bounds is not None and (
            bounds[0][0] != 0 or bounds[0][-1] != count or in_full_cg
        ):
            bounds = None
        indexer_topk(
            q[:count],
            self.k_cache.kv_cache,
            indexer_weights[:count],
            positions[:count],
            index_meta.req_id_per_token[:count],
            index_meta.block_table,
            topk=self.topk_tokens,
            compress_ratio=self.compress_ratio,
            max_keys=min(max_keys, self.max_model_len),
            out=self.topk_indices_buffer[:count],
            is_decode=index_meta.max_query_len == 1,
            query_bounds=bounds,
        )

    def forward(
        self,
        qr: torch.Tensor,
        compressed_kv_score: torch.Tensor,
        indexer_weights: torch.Tensor,
        positions: torch.Tensor,
        rotary_emb,
    ) -> None:
        assert compressed_kv_score is not None
        q = self.prepare_q_and_cache(qr, compressed_kv_score, positions, rotary_emb)
        self.select_topk(q, indexer_weights, positions)
