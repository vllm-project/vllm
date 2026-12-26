# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash2 candidates and their scores with one all-gather.

A shard's top-k travels as integer keys: the value's bits, made order-preserving,
above the inverted column. The largest key is thus the largest value and, among equal
values, the lowest column. Each rank adds its slice of the selector's projection, so
all ranks score the same numbers and draft the same tokens even where their hidden
states differ in rounding.
"""

from typing import TYPE_CHECKING

import torch

from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.model_executor.models.qwen3_dflash2 import CandidateSelector


@triton.jit
def _flip_negative(bits, INT: tl.constexpr):
    """Between a float's bits and an integer of the same order; its own inverse."""
    return bits ^ ((bits >> 31) & (0x7FFF if tl.int16 == INT else 0x7FFFFFFF))


@triton.jit
def _top_keys(keys, k, TOP_K: tl.constexpr, LOWEST: tl.constexpr):
    """The TOP_K largest of distinct keys, in descending order."""
    top = tl.full(k.shape, LOWEST, keys.dtype)
    for i in tl.static_range(TOP_K):
        best = tl.max(keys)
        top = tl.where(k == i, best, top)
        keys = tl.where(keys == best, LOWEST, keys)
    return top


@triton.jit
def _block_top_k_kernel(
    logits_ptr,
    logits_stride,
    keys_ptr,
    num_columns,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
    KEY: tl.constexpr,
    LOWEST: tl.constexpr,
    SHIFT: tl.constexpr,
    INT: tl.constexpr,
):
    row, block = tl.program_id(0), tl.program_id(1)
    column = block * BLOCK + tl.arange(0, BLOCK)
    k = tl.arange(0, TOP_K)
    mask = column < num_columns
    logits_row = logits_ptr.to(tl.pointer_type(INT)) + row.to(tl.int64) * logits_stride
    bits = tl.load(logits_row + column, mask=mask, other=0).to(tl.int32)
    order = _flip_negative(bits, INT).to(KEY) << SHIFT
    keys = tl.where(mask, order | ((1 << SHIFT) - 1 - column).to(KEY), LOWEST)
    out = keys_ptr + (row * NUM_BLOCKS + block) * TOP_K + k
    tl.store(out, _top_keys(keys, k, TOP_K, LOWEST))


@triton.jit
def _pack_kernel(
    keys_ptr,
    projection_ptr,
    projection_stride,
    packed_ptr,
    TOP_K: tl.constexpr,
    NUM_KEYS: tl.constexpr,
    BLOCK: tl.constexpr,
    WIDTH: tl.constexpr,
    LOWEST: tl.constexpr,
):
    row = tl.program_id(0)
    n, k = tl.arange(0, BLOCK), tl.arange(0, TOP_K)
    keys = tl.load(keys_ptr + row * NUM_KEYS + n, mask=n < NUM_KEYS, other=LOWEST)
    packed = packed_ptr + row * (TOP_K + WIDTH)
    tl.store(packed + k, _top_keys(keys, k, TOP_K, LOWEST))
    w = tl.arange(0, WIDTH)
    tl.store(packed + TOP_K + w, tl.load(projection_ptr + row * projection_stride + w))


@triton.jit
def _merge_kernel(
    packed_ptr,
    ids_ptr,
    values_ptr,
    hidden_ptr,
    num_rows,
    vocab_per_rank,
    scale,
    soft_cap,
    WORLD: tl.constexpr,
    TOP_K: tl.constexpr,
    RANK: tl.constexpr,
    ROW: tl.constexpr,
    SHIFT: tl.constexpr,
    INT: tl.constexpr,
    FLOAT: tl.constexpr,
):
    """The candidates of all ranks and the projection they share, a row each."""
    row = tl.program_id(0)
    n, k, r = tl.arange(0, WORLD * TOP_K), tl.arange(0, TOP_K), tl.arange(0, RANK)
    rank = n // TOP_K
    keys = tl.load(packed_ptr + (rank * num_rows + row) * ROW + n % TOP_K).to(tl.int64)
    # Ranks can hold equal keys: the lower rank goes first.
    keys = _top_keys(keys * WORLD + (WORLD - 1 - rank), k, TOP_K, -(1 << 63))
    rank = WORLD - 1 - (keys & (WORLD - 1))
    keys = (keys - (keys & (WORLD - 1))) // WORLD
    column = (1 << SHIFT) - 1 - (keys & ((1 << SHIFT) - 1))
    tl.store(ids_ptr + row * TOP_K + k, rank * vocab_per_rank + column)

    bits = _flip_negative((keys >> SHIFT).to(tl.int32), INT).to(INT)
    values = bits.to(FLOAT, bitcast=True).to(tl.float32) * scale
    if soft_cap > 0.0:
        decay = tl.exp(-2.0 * tl.abs(values) / soft_cap)
        capped = (1.0 - decay) / (1.0 + decay) * soft_cap
        values = tl.where(values < 0.0, -capped, capped)
    tl.store(values_ptr + row * TOP_K + k, values)

    part = RANK // WORLD
    slices = packed_ptr + (r // part * num_rows + row) * ROW + TOP_K
    hidden = tl.load(slices.to(hidden_ptr.dtype) + r % part)
    tl.store(hidden_ptr + row * RANK + r, hidden)


def packed_candidates(
    lm_head: ParallelLMHead,
    processor: LogitsProcessor,
    selector: "CandidateSelector",
    head_hidden_states: torch.Tensor,
    hidden_states: torch.Tensor,
    anchor_token_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`LogitsProcessor.get_top_k_tokens` and `CandidateSelector` in one.

    `hidden_states` is [num_reqs, num_steps, hidden_size], `head_hidden_states` the
    same positions flattened, in the dtype of the LM head. The top-k and the width of
    the selector are powers of two. Returns the candidate ids
    [num_reqs, num_steps, top_k] and the scores [num_reqs, num_steps, top_k, top_k].
    """
    num_reqs, num_steps, _ = hidden_states.shape
    num_rows, top_k = num_reqs * num_steps, selector.top_k
    rank = selector.predecessor_codebook.shape[1]
    group = get_tp_group()
    world = group.world_size
    logits = processor._apply_head(lm_head, head_hidden_states, None)
    shard = lm_head.shard_indices
    vocab_end = min(shard.org_vocab_end_index, processor.org_vocab_size)
    num_columns = vocab_end - shard.org_vocab_start_index

    # Every rank must pick the same key, so this looks at the padded shard.
    short = logits.dtype != torch.float32 and logits.shape[1] <= 1 << 16
    key_dtype = torch.int32 if short else torch.int64
    projection = selector.hidden_projection(hidden_states.flatten(0, 1))
    hidden = torch.empty_like(projection)
    projection = projection.view(key_dtype).tensor_split(world, dim=-1)[
        group.rank_in_group
    ]
    width = projection.shape[1]
    block = 4096
    num_blocks = triton.cdiv(logits.shape[1], block)
    keys = logits.new_empty(num_rows, num_blocks * top_k, dtype=key_dtype)
    packed = logits.new_empty(num_rows, top_k + width, dtype=key_dtype)
    lowest = -(1 << 31) if short else -(1 << 56)
    key_args = dict(
        SHIFT=16 if short else 24,
        INT=tl.int32 if logits.dtype == torch.float32 else tl.int16,
    )
    _block_top_k_kernel[(num_rows, num_blocks)](
        logits,
        logits.stride(0),
        keys,
        num_columns,
        BLOCK=block,
        TOP_K=top_k,
        LOWEST=lowest,
        NUM_BLOCKS=num_blocks,
        KEY=tl.int32 if short else tl.int64,
        num_warps=4,
        **key_args,
    )
    _pack_kernel[(num_rows,)](
        keys,
        projection,
        projection.stride(0),
        packed,
        NUM_KEYS=num_blocks * top_k,
        BLOCK=triton.next_power_of_2(num_blocks * top_k),
        TOP_K=top_k,
        LOWEST=lowest,
        WIDTH=width,
        num_warps=1,
    )
    # As fp32, which the custom all-gathers take; the bits are not touched.
    gathered = tensor_model_parallel_all_gather(packed.view(torch.float32), dim=0)
    candidate_ids = packed.new_empty(num_reqs, num_steps, top_k, dtype=torch.int64)
    values = torch.empty_like(candidate_ids, dtype=torch.float32)
    floats = {
        torch.bfloat16: tl.bfloat16,
        torch.float16: tl.float16,
        torch.float32: tl.float32,
    }
    _merge_kernel[(num_rows,)](
        gathered.view(key_dtype),
        candidate_ids,
        values,
        hidden,
        num_rows,
        lm_head.num_embeddings_per_partition,
        processor.scale,
        processor.soft_cap or 0.0,
        WORLD=world,
        TOP_K=top_k,
        RANK=rank,
        ROW=top_k + width,
        FLOAT=floats[logits.dtype],
        num_warps=1,
        **key_args,
    )
    scores = torch.ops.vllm.dflash2_score_edges(
        selector.predecessor_codebook,
        selector.successor_codebook,
        candidate_ids,
        values,
        hidden,
        anchor_token_ids,
    )
    return candidate_ids, scores
