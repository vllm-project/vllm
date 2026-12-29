# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hazard-free KV and hidden-state tap compaction after tree verification.

Every kernel reads accepted path lengths and row indices on device, avoiding
any CPU/GPU synchronization during steady-state inference.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from vllm.triton_utils import tl, triton

_COPY_DTYPES = {1: tl.int8, 2: tl.int16, 4: tl.int32}
_TL_FLOAT = {
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
    torch.float32: tl.float32,
}


@triton.jit
def _kv_commit_kernel(
    cache_ptrs,
    slot_ptrs,
    tokens_per_block,
    stride_block,
    stride_head,
    stride_tok,
    path_ptr,
    stride_path,
    path_len_ptr,
    query_start_loc_ptr,
    NUM_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    DIM_P: tl.constexpr,
    C: tl.constexpr,
    ELEM: tl.constexpr,
):
    """Move accepted row `path[j]` KV into slot `j` in ascending depth order.

    Topological ordering guarantees `path[j] >= j`, so copying in ascending
    depth order never overwrites an unread source row.
    """
    cache = tl.load(cache_ptrs + tl.program_id(0)).to(tl.pointer_type(ELEM))
    slots = tl.load(slot_ptrs + tl.program_id(0)).to(tl.pointer_type(tl.int64))
    req = tl.program_id(1)
    depth = tl.load(path_len_ptr + req) - 1
    last = tl.load(path_ptr + req * stride_path + tl.maximum(depth, 0))
    if (depth < 1) | (last == depth):
        return
    start = tl.load(query_start_loc_ptr + req)
    dims = tl.arange(0, DIM_P)
    in_dim = dims < DIM
    for j in range(1, C):
        src_row = tl.load(path_ptr + req * stride_path + j)
        if (j <= depth) & (src_row != j):
            src = tl.load(slots + start + src_row)
            dst = tl.load(slots + start + j)
            src_base = (src // tokens_per_block) * stride_block + (
                src % tokens_per_block
            ) * stride_tok
            dst_base = (dst // tokens_per_block) * stride_block + (
                dst % tokens_per_block
            ) * stride_tok
            for h in range(NUM_HEADS):
                x = tl.load(cache + src_base + h * stride_head + dims, mask=in_dim)
                tl.store(cache + dst_base + h * stride_head + dims, x, mask=in_dim)


class PagedKVCommit:
    """Compacts accepted tree KV rows into chain slots per cache layout."""

    def __init__(
        self,
        caches: Sequence[torch.Tensor],
        slot_mappings: Sequence[torch.Tensor],
        max_rows: int,
    ) -> None:
        if not caches:
            self.groups: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            self.max_rows = max_rows
            return
        device = caches[0].device
        by_layout: dict[tuple, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        for cache, slots in zip(caches, slot_mappings):
            if cache.dim() != 4 or cache.stride(-1) != 1:
                raise ValueError(
                    f"Expected 4D contiguous-tail KV cache, got shape {cache.shape}"
                )
            if slots.dtype != torch.int64:
                raise ValueError(f"Expected int64 slot mappings, got {slots.dtype}")
            if cache.element_size() not in _COPY_DTYPES:
                raise ValueError(f"No tree KV commit support for {cache.dtype} caches")
            key = (cache.shape[1:], cache.stride(), cache.element_size())
            by_layout.setdefault(key, []).append((cache, slots))
        self.groups = []
        for pairs in by_layout.values():
            first = pairs[0][0]
            cache_ptrs, slot_ptrs = (
                torch.tensor(
                    [t.data_ptr() for t in ts], dtype=torch.int64, device=device
                )
                for ts in zip(*pairs)
            )
            self.groups.append((first, cache_ptrs, slot_ptrs))
        self.max_rows = max_rows

    def __call__(
        self,
        path: torch.Tensor,
        path_len: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_reqs: int,
    ) -> None:
        if num_reqs == 0:
            return
        for first, cache_ptrs, slot_ptrs in self.groups:
            _, num_heads, tokens_per_block, dim = first.shape
            _kv_commit_kernel[(cache_ptrs.shape[0], num_reqs)](
                cache_ptrs,
                slot_ptrs,
                tokens_per_block,
                first.stride(0),
                first.stride(1),
                first.stride(2),
                path,
                path.stride(0),
                path_len,
                query_start_loc,
                NUM_HEADS=num_heads,
                DIM=dim,
                DIM_P=triton.next_power_of_2(dim),
                C=self.max_rows,
                ELEM=_COPY_DTYPES[first.element_size()],
                num_warps=4,
            )


@triton.jit
def _restore_chain_positions_kernel(
    positions_ptr,
    query_start_loc_ptr,
    cu_num_logits_ptr,
    C: tl.constexpr,
):
    req = tl.program_id(0)
    n = tl.load(cu_num_logits_ptr + req + 1) - tl.load(cu_num_logits_ptr + req)
    first = tl.load(query_start_loc_ptr + req + 1) - n
    root = tl.load(positions_ptr + first)
    rows = tl.arange(0, C)
    tl.store(positions_ptr + first + rows, root + rows, mask=(rows > 0) & (rows < n))


@triton.jit
def _compact_hidden_rows_kernel(
    x_ptr,
    stride_x,
    path_ptr,
    stride_path,
    path_len_ptr,
    query_start_loc_ptr,
    hidden,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """In-place ascending-depth compaction for one `[num_tokens, hidden]` view."""
    req = tl.program_id(0)
    depth = tl.load(path_len_ptr + req) - 1
    last = tl.load(path_ptr + req * stride_path + tl.maximum(depth, 0))
    if (depth < 1) | (last == depth):
        return
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = cols < hidden
    start = tl.load(query_start_loc_ptr + req).to(tl.int64)
    for j in range(1, C):
        src_row = tl.load(path_ptr + req * stride_path + j)
        if (j <= depth) & (src_row != j):
            x = tl.load(x_ptr + (start + src_row) * stride_x + cols, mask=mask)
            tl.store(x_ptr + (start + j) * stride_x + cols, x, mask=mask)


def restore_chain_positions(
    positions: torch.Tensor,
    query_start_loc: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_reqs: int,
    max_rows: int,
) -> None:
    """Restore tree verify row positions back to `root_pos + row_index`."""
    if num_reqs == 0:
        return
    _restore_chain_positions_kernel[(num_reqs,)](
        positions,
        query_start_loc,
        cu_num_logits,
        C=triton.next_power_of_2(max_rows),
        num_warps=1,
    )


def _view_as_contiguous_columns(tensors: Sequence[torch.Tensor]) -> torch.Tensor | None:
    if not tensors:
        return None
    first = tensors[0]
    if first.dim() != 2 or first.stride(1) != 1:
        return None
    width = first.shape[1]
    if (
        all(
            t.shape == first.shape
            and t.stride() == first.stride()
            and t.dtype == first.dtype
            and t.untyped_storage().data_ptr() == first.untyped_storage().data_ptr()
            and t.storage_offset() == first.storage_offset() + i * width
            for i, t in enumerate(tensors)
        )
        and first.stride(0) >= len(tensors) * width
    ):
        return first.as_strided(
            (first.shape[0], len(tensors) * width),
            (first.stride(0), 1),
            first.storage_offset(),
        )
    return None


def compact_tree_taps_and_positions(
    tensors: Sequence[torch.Tensor],
    positions: torch.Tensor,
    path: torch.Tensor,
    path_len: torch.Tensor,
    query_start_loc: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_reqs: int,
) -> None:
    """Compact accepted target hidden-state taps and restore chain positions.

    When `tensors` are adjacent column slices of a single row-major buffer
    (the common MRV2 `aux_hidden_states` layout), all slices are compacted
    in one Triton launch with no host-to-device pointer table copy.
    """
    if num_reqs == 0:
        return
    restore_chain_positions(
        positions, query_start_loc, cu_num_logits, num_reqs, path.shape[1]
    )
    if not tensors:
        return
    combined = _view_as_contiguous_columns(tensors)
    targets = [combined] if combined is not None else list(tensors)
    rows = path.shape[1]
    for tensor in targets:
        if tensor.stride(1) != 1 or tensor.dtype not in _TL_FLOAT:
            raise ValueError(
                f"Unsupported tap tensor layout: shape={tensor.shape}, "
                f"stride={tensor.stride()}, dtype={tensor.dtype}"
            )
        hidden = tensor.shape[1]
        block = min(1024, max(16, triton.next_power_of_2(hidden)))
        _compact_hidden_rows_kernel[(num_reqs, triton.cdiv(hidden, block))](
            tensor,
            tensor.stride(0),
            path,
            path.stride(0),
            path_len,
            query_start_loc,
            hidden,
            C=rows,
            BLOCK=block,
            num_warps=4,
        )
