# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
from functools import cache

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import has_flashinfer


@cache
def has_sm120_candidate_topk() -> bool:
    if not has_flashinfer():
        return False
    try:
        from flashinfer.dsa_indexer import dsa_indexer_det_topk
    except ImportError:
        return False
    return "candidate_blocks" in inspect.signature(dsa_indexer_det_topk).parameters


@triton.jit
def _restore_short_prefix(context_lens, indices, TOP_K: tl.constexpr):
    row = tl.program_id(0)
    length = tl.load(context_lens + row)
    if length <= TOP_K:
        cols = tl.arange(0, TOP_K)
        tl.store(indices + row * TOP_K + cols, tl.where(cols < length, cols, -1))


def try_sm120_candidate_topk(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    candidate_blocks: torch.Tensor,
    candidate_block_size: int,
    indices: torch.Tensor,
) -> bool:
    """Rank published FP8 candidate pages for a single-token decode batch."""
    rows, top_k = indices.shape
    page_rows = kv_cache.shape[1]
    page_bytes = page_rows * 132  # E4M3 keys followed by FP32 scales.
    page_stride = kv_cache.stride(0) * kv_cache.element_size()
    if (
        q.dtype != torch.float8_e4m3fn
        or q.shape[:2] != (rows, 1)
        or q.shape[2:] not in ((32, 128), (64, 128))
        or weights.dtype != torch.float32
        or context_lens.shape != (rows, 1)
        or context_lens.dtype != torch.int32
        or block_table.dtype != torch.int32
        or block_table.shape[0] != rows
        or block_table.stride(1) != 1
        or block_table.shape[1] == 0
        or top_k not in (512, 1024, 2048)
        or not indices.is_contiguous()
        or page_rows not in (32, 64, 128, 256)
        or kv_cache.shape[0] == 0
        or not kv_cache[0].is_contiguous()
        or kv_cache[0].numel() * kv_cache.element_size() < page_bytes
        or page_stride < page_bytes
        or page_stride % 16
        or kv_cache.data_ptr() % 16
        or candidate_blocks.shape[0] != rows
        or candidate_block_size not in (8, 16)
        or not (
            top_k + candidate_block_size - 1
            <= candidate_blocks.shape[1] * candidate_block_size
            <= 16384
        )
    ):
        return False

    from flashinfer.dsa_indexer import dsa_indexer_det_topk

    context_lens = context_lens.contiguous()
    dsa_indexer_det_topk(
        q,
        kv_cache,
        weights,
        None,
        None,
        top_k=top_k,
        backend="sm120",
        block_table=block_table,
        context_lens=context_lens,
        indices=indices,
        return_scores=False,
        candidate_blocks=candidate_blocks,
        candidate_block_size=candidate_block_size,
        enable_pdl=False,
    )
    # vLLM represents rows that fit in top-k as an ordered prefix.
    _restore_short_prefix[(rows,)](context_lens, indices, top_k)
    return True
