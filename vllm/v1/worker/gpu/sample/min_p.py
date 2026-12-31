# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from vllm.triton_utils import tl, triton

_SPLIT_BLOCK_SIZE = 4096
_SPLIT_MAX_SPLITS = 256
_SPLIT_MIN_VOCAB = 16384
_SPLIT_MAX_TOKENS = 32


@triton.jit
def _min_p_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    min_p_ptr,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    if min_p == 0.0:
        return

    row_ptr = logits_ptr + token_idx * logits_stride
    max_val = tl.full((BLOCK_SIZE,), float("-inf"), tl.float32)
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        logits = tl.load(row_ptr + block, mask=mask, other=float("-inf"))
        max_val = tl.maximum(logits, max_val)
    max_val = tl.max(max_val, 0)

    threshold = max_val + tl.log(min_p)
    for i in range(0, vocab_size, BLOCK_SIZE):
        block = i + tl.arange(0, BLOCK_SIZE)
        mask = block < vocab_size
        logits = tl.load(row_ptr + block, mask=mask, other=float("-inf"))
        logits = tl.where(logits < threshold, float("-inf"), logits)
        tl.store(row_ptr + block, logits, mask=mask)


@triton.jit
def _min_p_split_max_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    min_p_ptr,
    partial_max_ptr,
    vocab_size,
    num_splits,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    split_idx = tl.program_id(1)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    if min_p == 0.0:
        return

    row_ptr = logits_ptr + token_idx * logits_stride
    block = split_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    logits = tl.load(row_ptr + block, mask=mask, other=float("-inf"))
    local_max = tl.max(logits.to(tl.float32), 0)
    tl.store(partial_max_ptr + token_idx * num_splits + split_idx, local_max)


@triton.jit
def _min_p_split_mask_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    min_p_ptr,
    partial_max_ptr,
    vocab_size,
    num_splits,
    SPLITS_BLOCK: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    split_idx = tl.program_id(1)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx)
    min_p = tl.load(min_p_ptr + req_state_idx).to(tl.float32)
    if min_p == 0.0:
        return

    s_offs = tl.arange(0, SPLITS_BLOCK)
    pmax = tl.load(
        partial_max_ptr + token_idx * num_splits + s_offs,
        mask=s_offs < num_splits,
        other=float("-inf"),
    )
    max_val = tl.max(pmax, 0)
    threshold = max_val + tl.log(min_p)

    row_ptr = logits_ptr + token_idx * logits_stride
    block = split_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    logits = tl.load(row_ptr + block, mask=mask, other=float("-inf"))
    logits = tl.where(logits < threshold, float("-inf"), logits)
    tl.store(row_ptr + block, logits, mask=mask)


def apply_min_p(
    logits: torch.Tensor, expanded_idx_mapping: torch.Tensor, min_p: torch.Tensor
) -> None:
    num_tokens, vocab_size = logits.shape
    if num_tokens == 0 or vocab_size == 0:
        return

    num_splits = triton.cdiv(vocab_size, _SPLIT_BLOCK_SIZE)
    if (
        num_tokens <= _SPLIT_MAX_TOKENS
        and vocab_size > _SPLIT_MIN_VOCAB
        and num_splits <= _SPLIT_MAX_SPLITS
    ):
        splits_block = triton.next_power_of_2(num_splits)
        partial_max = torch.empty(
            (num_tokens, num_splits), dtype=torch.float32, device=logits.device
        )
        grid = (num_tokens, num_splits)
        _min_p_split_max_kernel[grid](
            logits,
            logits.stride(0),
            expanded_idx_mapping,
            min_p,
            partial_max,
            vocab_size,
            num_splits,
            BLOCK_SIZE=_SPLIT_BLOCK_SIZE,
            num_warps=8,
        )
        _min_p_split_mask_kernel[grid](
            logits,
            logits.stride(0),
            expanded_idx_mapping,
            min_p,
            partial_max,
            vocab_size,
            num_splits,
            SPLITS_BLOCK=splits_block,
            BLOCK_SIZE=_SPLIT_BLOCK_SIZE,
            num_warps=8,
        )
        return

    if vocab_size > _SPLIT_MIN_VOCAB:
        block_size, num_warps = 16384, 16
    else:
        block_size, num_warps = 1024, 4
    _min_p_kernel[(num_tokens,)](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        min_p,
        vocab_size,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
