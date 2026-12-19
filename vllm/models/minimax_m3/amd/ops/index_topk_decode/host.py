# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launch wrappers of the FlyDSL index top-k: the block ids AITER's
`pa_sparse_block_topk` selects, in its order."""

import functools

import torch

import vllm.envs as envs
from vllm.models.minimax_m3.amd.ops.flydsl_utils import (
    run_compiled,
)

from . import prefill_kernel as _kernel

MAX_SLOTS = 128  # AITER's TOPK_MAX_SLOTS: 8192 blocks


def _pow2_ceil(n: int) -> int:
    return 1 << (n - 1).bit_length() if n >= 1 else 1


@functools.lru_cache(maxsize=len(_kernel.PREFILL_STRIPS))
def _get_prefill_kernel(strips: int):
    return _kernel.compile_topk_prefill(strips)


@functools.lru_cache(maxsize=2)
def _get_decode_kernel(mapped: bool):
    return _kernel.compile_topk_prefill(16, decode=True, mapped=mapped)


def supports_index_topk(topk_blocks: int, block_size: int) -> bool:
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950() and topk_blocks == _kernel.TOPK and block_size == _kernel.BLK


def _check(
    score: torch.Tensor, topk_idx: torch.Tensor, max_seq_len: int, mapped: bool = False
) -> int:
    """Validate the layouts; returns the score columns the kernel walks."""
    heads, rows, width = score.shape
    assert score.dtype == torch.float32 and score.stride(2) == 1
    assert topk_idx.dtype == torch.int32 and topk_idx.stride(2) == 1
    assert topk_idx.shape == (heads, rows, _kernel.TOPK)
    slots = _pow2_ceil((max_seq_len + _kernel.BLK * 64 - 1) // (_kernel.BLK * 64))
    assert slots <= MAX_SLOTS and (mapped or width >= slots * 64)
    return width if mapped else slots * 64


def minimax_m3_index_topk_prefill_indices(
    score: torch.Tensor,  # [H, rows, S] fp32
    topk_idx: torch.Tensor,  # [H, rows, 16] int32
    *,
    max_seq_len: int,
    num_valid_pages: torch.Tensor,  # [>= rows] int32: row n's visible blocks
) -> None:
    """Top-16 blocks of ragged prefill rows."""
    heads, rows, _ = score.shape
    cols = _check(score, topk_idx, max_seq_len)
    assert num_valid_pages.dtype == torch.int32
    assert num_valid_pages.is_contiguous() and num_valid_pages.numel() >= rows
    if rows == 0:
        return
    tiles = _kernel.PREFILL_STRIPS
    strips = next((s for s in tiles if max_seq_len <= s * _kernel.BLK * 64), tiles[-1])
    run_compiled(
        _get_prefill_kernel(strips),
        score.data_ptr(),
        score.stride(0),
        score.stride(1),
        cols,
        num_valid_pages.data_ptr(),
        1,
        topk_idx.data_ptr(),
        topk_idx.stride(0),
        topk_idx.stride(1),
        0,
        0,
        0,
        rows,
        heads,
        torch.cuda.current_stream(),
    )


def minimax_m3_index_topk_decode_indices(
    score: torch.Tensor,  # [H, num_reqs * query_len, S] fp32
    topk_idx: torch.Tensor,  # [H, num_reqs * query_len, 16] int32
    seq_lens: torch.Tensor,  # [>= num_reqs] int32
    *,
    max_seq_len: int,
    query_len: int,
    mapped: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Top-16 blocks of decode rows, `query_len` rows per request. `mapped`
    ([num_reqs, >= ncols] int32 map, [num_reqs] int32 ncols): column c of
    request q's rows scores block map[q, c] for c < ncols[q] (blocks past the
    row's length are skipped); the rows may be of any width."""
    heads, rows, _ = score.shape
    cols = _check(score, topk_idx, max_seq_len, mapped is not None)
    assert query_len > 0 and rows % query_len == 0
    assert seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
    assert seq_lens.numel() >= rows // query_len
    map_args = (0, 0, 0)
    if mapped is not None:
        cmap, ncols = mapped
        assert cmap.dtype == ncols.dtype == torch.int32 and cmap.stride(1) == 1
        assert min(cmap.shape[0], ncols.numel()) >= rows // query_len
        map_args = (cmap.data_ptr(), int(cmap.stride(0)), ncols.data_ptr())
    if rows == 0:
        return
    if mapped is None and envs.VLLM_ROCM_PARALLEL_INDEX_TOPK:
        from .parallel_kernel import parallel_decode_topk

        parallel_decode_topk(score, topk_idx, seq_lens, query_len, cols)
        return
    run_compiled(
        _get_decode_kernel(mapped is not None),
        score.data_ptr(),
        score.stride(0),
        score.stride(1),
        cols,
        seq_lens.data_ptr(),
        query_len,
        topk_idx.data_ptr(),
        topk_idx.stride(0),
        topk_idx.stride(1),
        *map_args,
        rows,
        heads,
        torch.cuda.current_stream(),
    )
