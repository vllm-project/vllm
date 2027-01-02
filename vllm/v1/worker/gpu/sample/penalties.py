# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.sampling_params import SamplingParams
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool
from vllm.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class PenaltiesState(LogitsProcessor):
    def __init__(self, vllm_config: "VllmConfig", req_states: LogitsProcRequestState):
        self.req_states = req_states
        self.device = req_states.device
        max_num_reqs = req_states.max_num_reqs
        vocab_size = req_states.vocab_size

        # Each vocabulary tile reads these values. Stage them on device once.
        self.penalties = np.zeros((max_num_reqs, 3), dtype=np.float32)
        self.repetition_penalty, self.frequency_penalty, self.presence_penalty = (
            self.penalties.T
        )
        self.repetition_penalty.fill(1.0)
        self.penalty_pool = UvaBufferPool(self.penalties.shape, torch.float32)
        self.penalties_gpu = torch.empty(
            self.penalties.shape, dtype=torch.float32, device=self.device
        )
        self._penalties_dirty = False
        self.use_penalty = np.zeros(max_num_reqs, dtype=bool)

        # Statistics for penalties.
        self.prompt_bin_mask = torch.zeros(
            max_num_reqs, cdiv(vocab_size, 32), dtype=torch.int32, device=self.device
        )
        # A full history must fit in one counter without carrying into its
        # neighbor. Pack three 21-bit counters per word for long contexts.
        capacity = req_states.all_token_ids.gpu.shape[1]
        if capacity < 2**16:
            width, dtype = cdiv(vocab_size, 2) * 2, torch.uint16
        elif capacity < 2**21:
            width, dtype = cdiv(vocab_size, 3), torch.int64
        else:
            width, dtype = vocab_size, torch.int32
        self.output_bin_counts = torch.zeros(
            max_num_reqs, width, dtype=dtype, device=self.device
        )

        self.idx_pool = UvaBufferPool(max_num_reqs, torch.int64)
        self._new_penalties_reqs: list[int] = []

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        do_penalty = use_penalty(sampling_params)
        if not do_penalty and not self.use_penalty[req_idx]:
            return False

        self.repetition_penalty[req_idx] = sampling_params.repetition_penalty
        self.frequency_penalty[req_idx] = sampling_params.frequency_penalty
        self.presence_penalty[req_idx] = sampling_params.presence_penalty
        self._penalties_dirty = True
        self.use_penalty[req_idx] = do_penalty
        if do_penalty:
            self._new_penalties_reqs.append(req_idx)
        return do_penalty

    def apply_staged_writes(self) -> None:
        if not self._penalties_dirty:
            return
        self._penalties_dirty = False
        self.penalty_pool.copy_to_gpu(self.penalties, out=self.penalties_gpu)
        if self._new_penalties_reqs:
            indices = np.asarray(self._new_penalties_reqs, dtype=np.int64)
            idx_mapping = self.idx_pool.copy_to_gpu(indices)

            prefill_lens = self.req_states.prefill_len.np[indices]
            max_prefill_len = int(prefill_lens.max())
            bincount(
                idx_mapping,
                self.req_states.all_token_ids.gpu,
                self.req_states.prompt_len.gpu,
                self.req_states.prefill_len.gpu,
                self.prompt_bin_mask,
                self.output_bin_counts,
                max_prefill_len,
                self.penalties_gpu,
            )
            self._new_penalties_reqs.clear()

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        if not np.any(self.use_penalty[ctx.idx_mapping_np]):
            # No request uses penalties. Skip the kernel launch.
            return logits

        apply_penalties(
            logits,
            ctx.expanded_idx_mapping,
            ctx.input_ids,
            ctx.expanded_local_pos,
            self.penalties_gpu,
            self.prompt_bin_mask,
            self.output_bin_counts,
        )
        return logits


@triton.jit(
    do_not_specialize_on_alignment=[
        "expanded_idx_mapping_ptr",
        "token_ids_ptr",
        "expanded_local_pos_ptr",
    ],
)
def _penalties_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    token_ids_ptr,
    expanded_local_pos_ptr,
    penalties_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
    penalties = penalties_ptr + req_state_idx * 3
    rep_penalty = tl.load(penalties)
    freq_penalty = tl.load(penalties + 1)
    pres_penalty = tl.load(penalties + 2)

    use_rep_penalty = rep_penalty != 1.0
    use_freq_penalty = freq_penalty != 0.0
    use_pres_penalty = pres_penalty != 0.0
    # Parenthesize for Triton backends that reject chained `A or B or C`.
    use_penalty = (use_rep_penalty or use_freq_penalty) or use_pres_penalty
    if not use_penalty:
        # Early return to avoid loading logits.
        return

    block_idx = tl.program_id(1)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < vocab_size
    logits = tl.load(logits_ptr + token_idx * logits_stride + block, mask=mask)
    logits = logits.to(tl.float32)

    counts = output_bin_counts_ptr + req_state_idx * output_bin_counts_stride
    if counts.dtype.element_ty == tl.int64:
        word = tl.load(counts + block // 3, mask=mask, other=0)
        base_output_counts = ((word >> ((block % 3) * 21)) & (2**21 - 1)).to(tl.int32)
    else:
        base_output_counts = tl.load(counts + block, mask=mask, other=0).to(tl.int32)

    # Accumulate draft token counts from previous positions directly into
    # output_bin_counts (preserves its native tensor layout, avoiding an
    # expensive shared-memory layout conversion after the loop).
    pos = tl.load(expanded_local_pos_ptr + token_idx)
    start_idx = token_idx - pos
    output_bin_counts = base_output_counts
    for prev_pos in tl.range(pos):
        prev_token = tl.load(token_ids_ptr + start_idx + prev_pos + 1)
        token_match = block == prev_token
        output_bin_counts = output_bin_counts + token_match.to(tl.int32)
    output_bin_mask = output_bin_counts > 0

    # Apply repetition penalties.
    if use_rep_penalty:
        packed_block = block_idx * BLOCK_SIZE // 32 + tl.arange(0, BLOCK_SIZE // 32)
        packed_mask = tl.load(
            prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + packed_block,
            mask=packed_block < tl.cdiv(vocab_size, 32),
            other=0,
        )
        prompt_bin_mask = (packed_mask[:, None] >> (tl.arange(0, 32)[None, :])) & 1
        prompt_bin_mask = prompt_bin_mask.to(tl.int1)
        prompt_bin_mask = prompt_bin_mask.reshape(BLOCK_SIZE)

        # If token appears in prompt or output, apply, otherwise use 1.0 for no-op.
        scale = tl.where(prompt_bin_mask | output_bin_mask, rep_penalty, 1.0)
        # If logits are positive, divide by penalty, otherwise multiply by penalty.
        logits *= tl.where(logits > 0, 1.0 / scale, scale)

    # Apply frequency penalties.
    logits -= freq_penalty * output_bin_counts
    # Apply presence penalties.
    logits -= pres_penalty * output_bin_mask
    # Store back to logits.
    tl.store(logits_ptr + token_idx * logits_stride + block, logits, mask=mask)


def apply_penalties(
    logits: torch.Tensor,
    expanded_idx_mapping: torch.Tensor,
    token_ids: torch.Tensor,
    expanded_local_pos: torch.Tensor,
    penalties: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
) -> None:
    num_tokens, vocab_size = logits.shape
    block_size = 2048 if output_bin_counts.dtype == torch.int64 else 4096
    grid = (num_tokens, triton.cdiv(vocab_size, block_size))
    _penalties_kernel[grid](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        token_ids,
        expanded_local_pos,
        penalties,
        prompt_bin_mask,
        prompt_bin_mask.stride(0),
        output_bin_counts,
        output_bin_counts.stride(0),
        vocab_size,
        BLOCK_SIZE=block_size,
    )


@triton.jit
def increment_output_count(counts, token, mask=None, PACKED_16: tl.constexpr = False):
    if counts.dtype.element_ty == tl.int64:
        token = token.to(tl.int32)
        increment = tl.full((), 1, tl.int64) << ((token % 3) * 21)
        token = token // 3
    elif PACKED_16:
        increment = 1 << ((token & 1) * 16)
        token = token // 2
    else:
        increment = 1
    ptr = counts + token
    if mask is None:
        # One program owns the row during decode.
        tl.store(ptr, tl.load(ptr) + increment)
    else:
        tl.atomic_add(ptr, increment, mask=mask)


@triton.jit
def _bincount_kernel(
    expanded_idx_mapping_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prompt_len_ptr,
    prefill_len_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    penalties_ptr,
    PACKED: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(1)
    block_idx = tl.program_id(0)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)

    prefill_len = tl.load(prefill_len_ptr + req_state_idx)
    if block_idx * BLOCK_SIZE >= prefill_len:
        return

    prompt_len = tl.load(prompt_len_ptr + req_state_idx)
    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    use_prompt = tl.load(penalties_ptr + req_state_idx * 3) != 1.0
    if use_prompt and block_idx * BLOCK_SIZE < prompt_len:
        mask = block < prompt_len
        prompt_tokens = tl.load(
            all_token_ids_ptr + req_state_idx * all_token_ids_stride + block, mask=mask
        )
        idx = prompt_tokens // 32
        bit_idx = prompt_tokens % 32
        bit = tl.full((BLOCK_SIZE,), 1, tl.int32) << bit_idx
        tl.atomic_or(
            prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + idx,
            bit,
            mask=mask,
        )

    if (block_idx + 1) * BLOCK_SIZE >= prompt_len:
        mask = block < prefill_len
        mask &= block >= prompt_len
        output_tokens = tl.load(
            all_token_ids_ptr + req_state_idx * all_token_ids_stride + block, mask=mask
        )
        counts = output_bin_counts_ptr + req_state_idx * output_bin_counts_stride
        increment_output_count(counts, output_tokens, mask, PACKED)


def bincount(
    expanded_idx_mapping: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    prefill_len: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor,
    max_prefill_len: int,
    penalties: torch.Tensor,
) -> None:
    # Use index_fill_ instead of `tensor[idx] = 0` to avoid sync.
    idx_long = expanded_idx_mapping.long()
    prompt_bin_mask.index_fill_(0, idx_long, 0)
    packed = output_bin_counts.dtype == torch.uint16
    if packed:
        output_bin_counts = output_bin_counts.view(torch.int32)
    output_bin_counts.index_fill_(0, idx_long, 0)
    num_tokens = expanded_idx_mapping.shape[0]
    BLOCK_SIZE = 512
    num_blocks = triton.cdiv(max_prefill_len, BLOCK_SIZE)
    _bincount_kernel[(num_blocks, num_tokens)](
        expanded_idx_mapping,
        all_token_ids,
        all_token_ids.stride(0),
        prompt_len,
        prefill_len,
        prompt_bin_mask,
        prompt_bin_mask.stride(0),
        output_bin_counts,
        output_bin_counts.stride(0),
        penalties,
        PACKED=packed,
        BLOCK_SIZE=BLOCK_SIZE,
    )


def use_penalty(sampling_params: SamplingParams) -> bool:
    return (
        sampling_params.repetition_penalty != 1.0
        or sampling_params.frequency_penalty != 0.0
        or sampling_params.presence_penalty != 0.0
    )
