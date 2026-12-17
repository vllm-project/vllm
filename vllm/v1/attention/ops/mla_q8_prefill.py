# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 Q8KV8 prefill preparation, after TP8 Shard-Q's BF16 exchange.

Adapted from SGLang PRs 30514, 31888 and 48399. The decode cache retains
its original 656-byte format. Only the temporary prefill view is requantized
to scalar-scale FP8 (identity scale), including RoPE, for the Q8KV8 kernel.
"""

from dataclasses import dataclass
from importlib import import_module

import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import split_prefill_chunks


@dataclass
class Q8PrefillChunk:
    tokens_slice: slice
    req_start: int
    block_table: torch.Tensor
    # Chunk-local KV offsets, including the final total, one per request.
    workspace_starts: torch.Tensor
    num_kv_tokens: int


def build_q8_prefill_plan(
    query_start_loc: np.ndarray,
    seq_lens: np.ndarray,
    num_decode_tokens: int,
    local_token_ids: np.ndarray,
    capacity: int,
) -> list[tuple[int, int, int, int, tuple[int, ...]]]:
    """Map request chunks to contiguous rows of the actual Shard-Q exchange.

    Each result gives the request range, local query range and chunk-local KV
    offsets. Shard-Q sorts each rank's token IDs relative to the prefill suffix.
    Its decode boundary can differ from the FlashMLA uniform-decode boundary.
    """
    if len(query_start_loc) != len(seq_lens) + 1:
        raise ValueError("Invalid Q8 prefill request geometry")
    first = int(np.searchsorted(query_start_loc, num_decode_tokens))
    if first >= len(query_start_loc) or query_start_loc[first] != num_decode_tokens:
        raise ValueError("Shard-Q decode prefix must end on a request boundary")
    lengths = seq_lens[first:]
    if np.any(lengths > capacity) or np.any(lengths < np.diff(query_start_loc[first:])):
        raise ValueError("Q8 prefill context does not fit the reserved workspace")

    local_starts = np.searchsorted(local_token_ids, query_start_loc - num_decode_tokens)
    plans = []
    for start, end in split_prefill_chunks(torch.from_numpy(lengths), capacity, first):
        q_start, q_end = int(local_starts[start]), int(local_starts[end])
        if q_start == q_end:
            continue
        offsets = (0, *np.cumsum(seq_lens[start:end]).tolist())
        plans.append((start, end, q_start, q_end, offsets))
    return plans


def q8_workspace_specs(
    num_queries: int, num_kv_tokens: int, topk: int
) -> list[tuple[tuple[int, ...], torch.dtype]]:
    """All live tensors are disjoint views of one shared per-lane workspace."""
    return [
        ((num_queries, 64, 576), torch.float8_e4m3fn),
        ((num_kv_tokens + topk, 1, 576), torch.float8_e4m3fn),
        ((num_queries, 1, topk), torch.int32),
        ((num_queries,), torch.int32),
        ((num_queries, 64, 512), torch.bfloat16),
        ((num_queries, 64), torch.float32),
        ((num_queries, 64), torch.float32),
        ((1,), torch.float32),
    ]


def load_q8_sparse_kernel() -> None:
    """Register the SM90 operator only when Q8KV8 is requested."""
    try:
        import_module("vllm._q8_sparse_mla")
    except ImportError as exc:
        raise RuntimeError(
            "flashmla_sparse_q8 requires the vllm._q8_sparse_mla extension. "
            "Build vLLM from source with SM90 enabled."
        ) from exc


@triton.jit
def _cast_q_after_exchange(Q, Out, Identity, numel, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(Q + offsets, mask=offsets < numel, other=0.0)
    tl.store(Out + offsets, values.to(tl.float8e4nv), mask=offsets < numel)
    if tl.program_id(0) == 0:
        tl.store(Identity, 1.0)


def cast_q_after_exchange(
    q: torch.Tensor, out: torch.Tensor, identity_scale: torch.Tensor
) -> None:
    """Cast full heads without padding, using upstream's FP8 store-cast."""
    _cast_q_after_exchange[(triton.cdiv(q.numel(), 4096),)](
        q, out, identity_scale, q.numel(), BLOCK=4096
    )


@triton.jit
def _gather_requant_kv(
    Cache,
    BlockTable,
    Starts,
    Out,
    num_kv_tokens,
    CACHE_BLOCK_STRIDE: tl.constexpr,
    CACHE_ROW_STRIDE: tl.constexpr,
    TABLE_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    num_reqs,
    REQ_BLOCK: tl.constexpr,
    TOPK: tl.constexpr,
    TOKENS: tl.constexpr,
):
    """Four rows/program: fused block-table gather, scale conversion and pad."""
    rows = tl.program_id(0) * TOKENS + tl.arange(0, TOKENS)
    if REQ_BLOCK == 1:
        request = tl.full((TOKENS,), 0, tl.int32)
    else:
        # Flatten by real KV rows, rather than launching max_seq_len * batch
        # work for batches with unequal contexts.
        req_offsets = tl.arange(0, REQ_BLOCK)
        req_starts = tl.load(
            Starts + req_offsets, mask=req_offsets < num_reqs, other=2147483647
        )
        request = (
            tl.sum((rows[:, None] >= req_starts[None, :]).to(tl.int32), axis=1) - 1
        )
        request = tl.minimum(request, num_reqs - 1)
    start = tl.load(Starts + request)
    logical = rows - start
    real = rows < num_kv_tokens
    # Every call rewrites its entire pad band; an earlier larger step may have
    # left real KV data there. Distinct pad rows avoid gather serialization.
    write = rows < num_kv_tokens + TOPK
    block = tl.load(
        BlockTable + request * TABLE_STRIDE + logical // BLOCK_SIZE, mask=real, other=0
    ).to(tl.int64)
    source = block * CACHE_BLOCK_STRIDE + (logical % BLOCK_SIZE) * CACHE_ROW_STRIDE
    groups = tl.arange(0, 4)
    dims = tl.arange(0, 128)
    raw = (
        tl.load(
            Cache
            + source[:, None, None]
            + groups[None, :, None] * 128
            + dims[None, None, :],
            mask=real[:, None, None],
            other=0,
        )
        .to(tl.float8e4nv, bitcast=True)
        .to(tl.float32)
    )
    scales_ptr = (Cache + source[:, None] + 512 + groups[None, :] * 4).to(
        tl.pointer_type(tl.float32)
    )
    scales = tl.load(scales_ptr, mask=real[:, None], other=0.0)
    value = (raw * scales[:, :, None]).to(tl.float8e4nv)
    output_row = rows.to(tl.int64) * 576
    tl.store(
        Out
        + output_row[:, None, None]
        + groups[None, :, None] * 128
        + dims[None, None, :],
        value,
        mask=write[:, None, None],
    )
    rope = tl.arange(0, 64)
    rope_ptr = (Cache + source[:, None] + 528 + rope[None, :] * 2).to(
        tl.pointer_type(tl.bfloat16)
    )
    rope_value = tl.load(rope_ptr, mask=real[:, None], other=0.0)
    tl.store(
        Out + output_row[:, None] + 512 + rope[None, :],
        rope_value.to(tl.float8e4nv),
        mask=write[:, None],
    )


@triton.jit(do_not_specialize=["req_start"])
def _remap_topk_and_length(
    Logical,
    ReqIds,
    Starts,
    Indices,
    Length,
    LOGICAL_STRIDE: tl.constexpr,
    TOPK: tl.constexpr,
    req_start,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offsets = tl.arange(0, BLOCK)
    req = tl.load(ReqIds + row) - req_start
    start = tl.load(Starts + req)
    end = tl.load(Starts + req + 1)
    index = tl.load(
        Logical + row * LOGICAL_STRIDE + offsets, mask=offsets < TOPK, other=-1
    )
    valid = (offsets < TOPK) & (index >= 0) & (index < end - start)
    tl.store(
        Indices + row * TOPK + offsets,
        tl.where(valid, start + index, -1),
        mask=offsets < TOPK,
    )
    # A count is incorrect for holes: [7, -1, 3, -1] needs length 3, not 2.
    # Upstream's all-pad convention is 1, keeping the pad-only tile path.
    length = tl.maximum(tl.max(tl.where(valid, offsets + 1, 0), axis=0), 1)
    tl.store(Length + row, length)


def prepare_q8_chunk(
    kv_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    req_ids: torch.Tensor,
    chunk: Q8PrefillChunk,
    block_size: int,
    kv_out: torch.Tensor,
    indices_out: torch.Tensor,
    lengths_out: torch.Tensor,
) -> None:
    """Prepare all native inputs without synchronizing or allocating tensors."""
    if kv_cache.ndim != 3 or kv_cache.shape[-1] != 656:
        raise ValueError("Q8 prefill requires the original 656-byte fp8_ds_mla cache")
    if kv_cache.element_size() != 1 or kv_cache.stride(-1) != 1:
        raise ValueError("Q8 prefill requires byte-addressable contiguous KV rows")
    topk = logical_indices.shape[1]
    if topk <= 0 or topk % 128 or logical_indices.dtype != torch.int32:
        raise ValueError("Q8 prefill top-k must be int32 with width divisible by 128")
    if logical_indices.stride(1) != 1 or req_ids.stride(0) != 1:
        raise ValueError("Q8 prefill requires contiguous top-k columns/request IDs")
    _gather_requant_kv[(triton.cdiv(chunk.num_kv_tokens + topk, 4),)](
        kv_cache.view(torch.uint8),
        chunk.block_table,
        chunk.workspace_starts,
        kv_out,
        chunk.num_kv_tokens,
        CACHE_BLOCK_STRIDE=kv_cache.stride(0),
        CACHE_ROW_STRIDE=kv_cache.stride(1),
        TABLE_STRIDE=chunk.block_table.stride(0),
        BLOCK_SIZE=block_size,
        num_reqs=chunk.block_table.shape[0],
        REQ_BLOCK=triton.next_power_of_2(chunk.block_table.shape[0]),
        TOPK=topk,
        TOKENS=4,
        num_warps=4,
    )
    _remap_topk_and_length[(logical_indices.shape[0],)](
        logical_indices,
        req_ids,
        chunk.workspace_starts,
        indices_out,
        lengths_out,
        LOGICAL_STRIDE=logical_indices.stride(0),
        TOPK=topk,
        req_start=chunk.req_start,
        BLOCK=triton.next_power_of_2(topk),
        num_warps=4,
    )
