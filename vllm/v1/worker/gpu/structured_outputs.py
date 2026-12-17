# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool
from vllm.v1.worker.gpu.input_batch import InputBatch


class StructuredOutputsWorker:
    def __init__(self, vocab_size: int, mask_stride: int):
        # The kernel reads each bitmask word once, so it reads them over UVA.
        # Start at one row: the pools grow to the largest batch actually seen.
        self.logits_indices = UvaBufferPool(1, torch.int32)
        self.grammar_bitmask = UvaBufferPool((1, cdiv(vocab_size, 32)), torch.int32)
        self.mask_stride = mask_stride

    def apply_grammar_bitmask(
        self,
        logits: torch.Tensor,
        input_batch: InputBatch,
        grammar_req_ids: list[str],
        grammar_bitmask: np.ndarray,
    ) -> None:
        if not grammar_req_ids:
            return

        # Each grammar request owns `mask_stride` bitmask rows. Key them by
        # (request, position); the kernel skips positions beyond the device
        # cu_num_logits, which adaptive verification may trim.
        req_id_to_idx = {req_id: i for i, req_id in enumerate(input_batch.req_ids)}
        mapping = [
            req_id_to_idx[req_id] * self.mask_stride + position
            for req_id in grammar_req_ids
            for position in range(self.mask_stride)
        ]
        num_masks = grammar_bitmask.shape[0]
        assert num_masks == len(mapping)
        logits_indices = self.logits_indices.copy_to_uva(mapping)
        bitmask = self.grammar_bitmask.copy_to_uva(grammar_bitmask)

        vocab_size = logits.shape[-1]
        grid = lambda meta: (num_masks, triton.cdiv(vocab_size, meta["BLOCK_SIZE"]))
        _apply_grammar_bitmask_kernel[grid](
            logits,
            logits.stride(0),
            logits_indices,
            input_batch.cu_num_logits,
            bitmask,
            bitmask.stride(0),
            vocab_size,
            MASK_STRIDE=self.mask_stride,
        )


# Adapted from
# https://github.com/mlc-ai/xgrammar/blob/main/python/xgrammar/kernels/apply_token_bitmask_inplace_triton.py
@triton.heuristics({"BLOCK_SIZE": lambda args: 8192})
@triton.jit
def _apply_grammar_bitmask_kernel(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    vocab_size,
    MASK_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    bitmask_idx = tl.program_id(0)
    mapping_idx = tl.load(logits_indices_ptr + bitmask_idx)
    req_idx = mapping_idx // MASK_STRIDE
    position_idx = mapping_idx % MASK_STRIDE
    logits_idx = tl.load(cu_num_logits_ptr + req_idx)
    num_req_logits = tl.load(cu_num_logits_ptr + req_idx + 1) - logits_idx
    if position_idx >= num_req_logits:
        return

    block_id = tl.program_id(1)
    vocab_words = tl.cdiv(vocab_size, 32)
    bitmask_offset = (block_id * BLOCK_SIZE) // 32 + tl.arange(0, BLOCK_SIZE // 32)
    packed_bitmask = tl.load(
        bitmask_ptr + bitmask_idx.to(tl.int64) * bitmask_stride + bitmask_offset,
        mask=bitmask_offset < tl.minimum(bitmask_stride, vocab_words),
        other=-1,
    )
    if tl.max(packed_bitmask != -1, axis=0) == 0:
        return

    logits_idx += position_idx
    row_ptr = logits_ptr + logits_idx.to(tl.int64) * logits_stride
    block_offset = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    in_bounds = block_offset < vocab_size
    if tl.max((packed_bitmask != 0) & (bitmask_offset < vocab_words), axis=0) == 0:
        # Bounds-only mask allows vectorized stores on aligned rows.
        neg_inf = tl.full((BLOCK_SIZE,), -float("inf"), logits_ptr.dtype.element_ty)
        tl.store(row_ptr + block_offset, neg_inf, mask=in_bounds)
        return

    bitmask = ((packed_bitmask[:, None] >> (tl.arange(0, 32)[None, :])) & 1) == 0
    bitmask = bitmask.reshape(BLOCK_SIZE)
    tl.store(row_ptr + block_offset, -float("inf"), mask=bitmask & in_bounds)
