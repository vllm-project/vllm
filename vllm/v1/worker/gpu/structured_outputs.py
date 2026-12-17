# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import NamedTuple

import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool
from vllm.v1.worker.gpu.input_batch import InputBatch


class PremaskGrammarStats(NamedTuple):
    """Per-logit-row premask log-softmax statistics captured before grammar
    masking mutates `logits` in place."""

    # [num_logits] float32: max premask raw logit per row
    raw_max: torch.Tensor
    # [num_logits] float32: log(sum_v exp(raw_v - raw_max)) per row
    raw_log_se: torch.Tensor
    # [num_logits] float32: log P(allowed | raw) <= 0.0 (0.0 for unmasked rows)
    grammar_log_z: torch.Tensor
    grammar_allowed_count: torch.Tensor
    # [num_logits] uint8: 1 for rows where a grammar bitmask was applied
    masked_rows: torch.Tensor

    def slice(self, lo: int, hi: int) -> "PremaskGrammarStats":
        return PremaskGrammarStats(
            raw_max=self.raw_max[lo:hi],
            raw_log_se=self.raw_log_se[lo:hi],
            grammar_log_z=self.grammar_log_z[lo:hi],
            grammar_allowed_count=self.grammar_allowed_count[lo:hi],
            masked_rows=self.masked_rows[lo:hi],
        )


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
        compute_premask_stats: bool = False,
    ) -> PremaskGrammarStats | None:
        if not grammar_req_ids:
            return None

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
        if not compute_premask_stats:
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
            return None

        num_logits = logits.shape[0]
        device = logits.device
        raw_max = torch.zeros(num_logits, dtype=torch.float32, device=device)
        raw_log_se = torch.zeros(num_logits, dtype=torch.float32, device=device)
        grammar_log_z = torch.zeros(num_logits, dtype=torch.float32, device=device)
        grammar_allowed_count = torch.zeros(
            num_logits, dtype=torch.int32, device=device
        )
        masked_rows = torch.zeros(num_logits, dtype=torch.uint8, device=device)

        _apply_grammar_bitmask_with_premask_stats_kernel[(num_masks,)](
            logits,
            logits.stride(0),
            logits_indices,
            input_batch.cu_num_logits,
            bitmask,
            bitmask.stride(0),
            raw_max,
            raw_log_se,
            grammar_log_z,
            grammar_allowed_count,
            masked_rows,
            vocab_size,
            MASK_STRIDE=self.mask_stride,
            BLOCK_SIZE=4096,
        )
        return PremaskGrammarStats(
            raw_max=raw_max,
            raw_log_se=raw_log_se,
            grammar_log_z=grammar_log_z,
            grammar_allowed_count=grammar_allowed_count,
            masked_rows=masked_rows,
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
    logits_idx += position_idx
    position_is_active = position_idx < num_req_logits

    # Load the bitmask.
    block_id = tl.program_id(1)
    bitmask_offset = (block_id * BLOCK_SIZE) // 32 + tl.arange(0, BLOCK_SIZE // 32)
    packed_bitmask = tl.load(
        bitmask_ptr + bitmask_idx * bitmask_stride + bitmask_offset,
        mask=bitmask_offset < bitmask_stride,
    )
    # Unpack the bitmask.
    bitmask = ((packed_bitmask[:, None] >> (tl.arange(0, 32)[None, :])) & 1) == 0
    bitmask = bitmask.reshape(BLOCK_SIZE)

    # Apply the bitmask to the logits.
    block_offset = block_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(
        logits_ptr + logits_idx * logits_stride + block_offset,
        -float("inf"),
        mask=position_is_active & bitmask & (block_offset < vocab_size),
    )


@triton.jit
def _apply_grammar_bitmask_with_premask_stats_kernel(
    logits_ptr,
    logits_stride,
    logits_indices_ptr,
    cu_num_logits_ptr,
    bitmask_ptr,
    bitmask_stride,
    raw_max_ptr,
    raw_log_se_ptr,
    grammar_log_z_ptr,
    grammar_allowed_count_ptr,
    masked_rows_ptr,
    vocab_size,
    MASK_STRIDE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Fused two-pass kernel that computes shifted FP32/FP64 premask log-softmax
    statistics and per-token `grammar_log_z = log P(allowed | raw)` while
    applying the grammar bitmask in-place.

    Using shifted `raw - raw_max` with FP64 scalar sum-exp accumulation prevents
    FP32 cancellation (`raw - logsumexp(raw) == 0.0`) when `|raw_max|` is large.
    """
    bitmask_idx = tl.program_id(0).to(tl.int64)
    mapping_idx = tl.load(logits_indices_ptr + bitmask_idx)
    req_idx = mapping_idx // MASK_STRIDE
    position_idx = mapping_idx % MASK_STRIDE
    logits_idx = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64)
    num_req_logits = tl.load(cu_num_logits_ptr + req_idx + 1).to(tl.int64) - logits_idx
    if position_idx >= num_req_logits:
        return
    logits_idx += position_idx

    row_ptr = logits_ptr + logits_idx * logits_stride
    bm_row_ptr = bitmask_ptr + bitmask_idx * bitmask_stride

    max_raw = tl.full((), float("-inf"), dtype=tl.float32)
    max_allowed = tl.full((), float("-inf"), dtype=tl.float32)
    allowed_cnt = tl.zeros((), dtype=tl.int32)

    # Pass 1: find row-wise max_raw and max_allowed.
    for start in range(0, vocab_size, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        in_bounds = offs < vocab_size
        x = tl.load(row_ptr + offs, mask=in_bounds, other=float("-inf")).to(tl.float32)

        bm_offs = (start // 32) + tl.arange(0, BLOCK_SIZE // 32)
        packed = tl.load(bm_row_ptr + bm_offs, mask=bm_offs < bitmask_stride, other=0)
        allowed = (((packed[:, None] >> tl.arange(0, 32)[None, :]) & 1) != 0).reshape(
            BLOCK_SIZE
        )

        max_raw = tl.maximum(max_raw, tl.max(x))
        x_allowed = tl.where(in_bounds & allowed, x, float("-inf"))
        max_allowed = tl.maximum(max_allowed, tl.max(x_allowed))
        allowed_cnt += tl.sum(tl.where(in_bounds & allowed, 1, 0)).to(tl.int32)

    # Pass 2: shifted FP64-accumulated sum-exp + in-place -inf masking.
    se_raw = tl.zeros((), dtype=tl.float64)
    se_allowed = tl.zeros((), dtype=tl.float64)
    for start in range(0, vocab_size, BLOCK_SIZE):
        offs = start + tl.arange(0, BLOCK_SIZE)
        in_bounds = offs < vocab_size
        x = tl.load(row_ptr + offs, mask=in_bounds, other=float("-inf")).to(tl.float32)

        bm_offs = (start // 32) + tl.arange(0, BLOCK_SIZE // 32)
        packed = tl.load(bm_row_ptr + bm_offs, mask=bm_offs < bitmask_stride, other=0)
        allowed = (((packed[:, None] >> tl.arange(0, 32)[None, :]) & 1) != 0).reshape(
            BLOCK_SIZE
        )

        e_raw = tl.where(in_bounds, tl.exp(x - max_raw), 0.0)
        se_raw += tl.sum(e_raw).to(tl.float64)

        e_allowed = tl.where(in_bounds & allowed, tl.exp(x - max_allowed), 0.0)
        se_allowed += tl.sum(e_allowed).to(tl.float64)

        # Mask disallowed tokens in-place (allowed/sampled tokens remain untouched!).
        tl.store(
            row_ptr + offs,
            -float("inf"),
            mask=in_bounds & (~allowed),
        )

    log_se_raw = tl.log(se_raw)
    has_allowed = se_allowed > 0.0
    log_z = tl.where(
        has_allowed,
        (max_allowed - max_raw).to(tl.float64) + tl.log(se_allowed) - log_se_raw,
        float("-inf"),
    )
    log_z = tl.minimum(log_z, 0.0)

    tl.store(raw_max_ptr + logits_idx, max_raw)
    tl.store(raw_log_se_ptr + logits_idx, log_se_raw.to(tl.float32))
    tl.store(grammar_log_z_ptr + logits_idx, log_z.to(tl.float32))
    tl.store(grammar_allowed_count_ptr + logits_idx, allowed_cnt)
    tl.store(masked_rows_ptr + logits_idx, tl.full((), 1, dtype=tl.uint8))
