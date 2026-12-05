# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.sampling_params import SamplingParams
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.worker.gpu.buffer_utils import UvaBackedTensor
from vllm.v1.worker.gpu.sample.logits_processor.interface import (
    LogitsContext,
    LogitsProcessor,
    LogitsProcRequestState,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Cap peak per-step scratch memory for output token counts so each chunk stays
# L2-resident and bounded even when all max_num_reqs requests enable penalties.
_MAX_CHUNK_REQS = 16
_MAX_SCRATCH_BYTES = 16 * 1024 * 1024


class PenaltiesState(LogitsProcessor):
    def __init__(self, vllm_config: "VllmConfig", req_states: LogitsProcRequestState):
        self.req_states = req_states
        self.device = req_states.device
        max_num_reqs = req_states.max_num_reqs
        vocab_size = req_states.vocab_size

        self.repetition_penalty = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.frequency_penalty = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.presence_penalty = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.use_penalty = np.zeros(max_num_reqs, dtype=bool)
        self._req_to_slot_np = np.full(max_num_reqs, -1, dtype=np.int32)

        # Initialize repetition penalty manually because 0 is an invalid value for it.
        self.repetition_penalty.np.fill(1.0)
        self.repetition_penalty.copy_to_uva()

        # Statistics for penalties (output counts are computed on the fly in apply()).
        self.prompt_bin_mask = torch.zeros(
            max_num_reqs, cdiv(vocab_size, 32), dtype=torch.int32, device=self.device
        )

        self._new_penalties_reqs: list[int] = []

    def add_request(self, req_idx: int, sampling_params: SamplingParams) -> bool:
        self.repetition_penalty.np[req_idx] = sampling_params.repetition_penalty
        self.frequency_penalty.np[req_idx] = sampling_params.frequency_penalty
        self.presence_penalty.np[req_idx] = sampling_params.presence_penalty

        do_penalty = use_penalty(sampling_params)
        self.use_penalty[req_idx] = do_penalty
        if do_penalty:
            self._new_penalties_reqs.append(req_idx)
        return do_penalty

    def apply_staged_writes(self) -> None:
        if self._new_penalties_reqs:
            idx_mapping = async_tensor_h2d(
                self._new_penalties_reqs, dtype=torch.int64, device=self.device
            )

            prompt_lens = self.req_states.prompt_len.np[self._new_penalties_reqs]
            max_prompt_len = int(prompt_lens.max())
            bincount(
                idx_mapping,
                self.req_states.all_token_ids.gpu,
                self.req_states.prompt_len.gpu,
                self.prompt_bin_mask,
                max_prompt_len,
            )
            self._new_penalties_reqs.clear()

        self.repetition_penalty.copy_to_uva()
        self.frequency_penalty.copy_to_uva()
        self.presence_penalty.copy_to_uva()

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        active_mask = self.use_penalty[ctx.idx_mapping_np]
        if not np.any(active_mask):
            # No request uses penalties. Skip the kernel launch.
            return logits

        active_req_indices = ctx.idx_mapping_np[active_mask]
        num_active = len(active_req_indices)

        # CPU upper bound on committed output length (total_len - prompt_len)
        # to avoid GPU->CPU sync. Slice to num_reqs because
        # seq_lens_upper_bound_np may include trailing padding entries; taking
        # max with prefill_len covers chunked prefill after preemption.
        max_total_len_np = np.maximum(
            ctx.seq_lens_upper_bound_np[: len(active_mask)][active_mask],
            self.req_states.prefill_len.np[active_req_indices],
        )
        max_output_len = int(
            np.max(max_total_len_np - self.req_states.prompt_len.np[active_req_indices])
        )
        if max_output_len <= 0:
            apply_penalties(
                logits,
                ctx.expanded_idx_mapping,
                ctx.input_ids,
                ctx.expanded_local_pos,
                self.repetition_penalty.gpu,
                self.frequency_penalty.gpu,
                self.presence_penalty.gpu,
                self.prompt_bin_mask,
            )
            return logits

        vocab_size = logits.shape[1]
        chunk_size = max(
            1,
            min(num_active, _MAX_CHUNK_REQS, _MAX_SCRATCH_BYTES // (vocab_size * 4)),
        )
        scratch = torch.zeros(
            (chunk_size, vocab_size), dtype=torch.int32, device=self.device
        )

        # Fast path when every request uses penalties and owns 1 logit row:
        # slice logits/idx_mapping directly to skip H2D copies and extra blocks.
        direct_slice = (
            num_active == len(ctx.idx_mapping_np) and logits.shape[0] == num_active
        )
        if direct_slice:
            active_reqs = ctx.idx_mapping
            req_to_slot = None
        else:
            self._req_to_slot_np.fill(-1)
            self._req_to_slot_np[active_req_indices] = np.arange(
                num_active, dtype=np.int32
            )
            req_to_slot = async_tensor_h2d(
                self._req_to_slot_np, dtype=torch.int32, device=self.device
            )
            active_reqs = async_tensor_h2d(
                active_req_indices, dtype=torch.int64, device=self.device
            )

        for start in range(0, num_active, chunk_size):
            end = min(start + chunk_size, num_active)
            n = end - start
            if start > 0:
                scratch[:n].zero_()
            bincount_output(
                active_reqs[start:end],
                self.req_states.all_token_ids.gpu,
                self.req_states.prompt_len.gpu,
                self.req_states.total_len.gpu,
                scratch,
                max_output_len,
                vocab_size,
            )
            if direct_slice:
                apply_penalties(
                    logits[start:end],
                    ctx.expanded_idx_mapping[start:end],
                    ctx.input_ids[start:end],
                    ctx.expanded_local_pos[start:end],
                    self.repetition_penalty.gpu,
                    self.frequency_penalty.gpu,
                    self.presence_penalty.gpu,
                    self.prompt_bin_mask,
                    output_bin_counts=scratch,
                    output_by_token_idx=True,
                )
            else:
                apply_penalties(
                    logits,
                    ctx.expanded_idx_mapping,
                    ctx.input_ids,
                    ctx.expanded_local_pos,
                    self.repetition_penalty.gpu,
                    self.frequency_penalty.gpu,
                    self.presence_penalty.gpu,
                    self.prompt_bin_mask,
                    output_bin_counts=scratch,
                    req_to_slot=req_to_slot,
                    chunk_start=start,
                    chunk_end=end,
                )
        return logits


@triton.heuristics({"BLOCK_SIZE": lambda args: 8192})
@triton.jit
def _penalties_kernel(
    logits_ptr,
    logits_stride,
    expanded_idx_mapping_ptr,
    token_ids_ptr,
    expanded_local_pos_ptr,
    repetition_penalty_ptr,
    frequency_penalty_ptr,
    presence_penalty_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    req_to_slot_ptr,
    chunk_start,
    chunk_end,
    vocab_size,
    OUTPUT_BY_TOKEN_IDX: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
    if OUTPUT_BY_TOKEN_IDX:
        output_row_idx = token_idx
    elif req_to_slot_ptr is not None:
        slot = tl.load(req_to_slot_ptr + req_state_idx)
        if (slot < chunk_start) or (slot >= chunk_end):
            return
        output_row_idx = (slot - chunk_start).to(tl.int64)
    else:
        output_row_idx = req_state_idx

    rep_penalty = tl.load(repetition_penalty_ptr + req_state_idx)
    freq_penalty = tl.load(frequency_penalty_ptr + req_state_idx)
    pres_penalty = tl.load(presence_penalty_ptr + req_state_idx)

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

    if output_bin_counts_ptr is not None:
        base_output_counts = tl.load(
            output_bin_counts_ptr + output_row_idx * output_bin_counts_stride + block,
            mask=mask,
            other=0,
        )
    else:
        base_output_counts = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)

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
    repetition_penalty: torch.Tensor,
    frequency_penalty: torch.Tensor,
    presence_penalty: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    output_bin_counts: torch.Tensor | None = None,
    req_to_slot: torch.Tensor | None = None,
    chunk_start: int = 0,
    chunk_end: int = 0,
    output_by_token_idx: bool = False,
) -> None:
    num_tokens, vocab_size = logits.shape
    grid = lambda meta: (num_tokens, triton.cdiv(vocab_size, meta["BLOCK_SIZE"]))
    _penalties_kernel[grid](
        logits,
        logits.stride(0),
        expanded_idx_mapping,
        token_ids,
        expanded_local_pos,
        repetition_penalty,
        frequency_penalty,
        presence_penalty,
        prompt_bin_mask,
        prompt_bin_mask.stride(0),
        output_bin_counts,
        output_bin_counts.stride(0) if output_bin_counts is not None else 0,
        req_to_slot,
        chunk_start,
        chunk_end,
        vocab_size,
        OUTPUT_BY_TOKEN_IDX=output_by_token_idx,
    )


@triton.jit
def _bincount_kernel(
    expanded_idx_mapping_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prompt_len_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    BLOCK_SIZE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    block_idx = tl.program_id(1)
    req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)

    prompt_len = tl.load(prompt_len_ptr + req_state_idx)
    if block_idx * BLOCK_SIZE >= prompt_len:
        return

    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < prompt_len
    prompt_tokens = tl.load(
        all_token_ids_ptr + req_state_idx * all_token_ids_stride + block,
        mask=mask,
        other=0,
    )
    idx = prompt_tokens // 32
    bit_idx = prompt_tokens % 32
    bit = tl.full((BLOCK_SIZE,), 1, tl.int32) << bit_idx
    tok_mask = mask & (prompt_tokens >= 0) & (idx < prompt_bin_mask_stride)
    tl.atomic_or(
        prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + idx,
        bit,
        mask=tok_mask,
    )


def bincount(
    expanded_idx_mapping: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    prompt_bin_mask: torch.Tensor,
    max_prompt_len: int,
) -> None:
    # Use index_fill_ instead of `tensor[idx] = 0` to avoid sync.
    idx_long = expanded_idx_mapping.long()
    prompt_bin_mask.index_fill_(0, idx_long, 0)
    if max_prompt_len <= 0:
        return
    num_tokens = expanded_idx_mapping.shape[0]
    BLOCK_SIZE = 1024
    num_blocks = triton.cdiv(max_prompt_len, BLOCK_SIZE)
    _bincount_kernel[(num_tokens, num_blocks)](
        expanded_idx_mapping,
        all_token_ids,
        all_token_ids.stride(0),
        prompt_len,
        prompt_bin_mask,
        prompt_bin_mask.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
    )


@triton.jit
def _output_bincount_kernel(
    req_indices_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    prompt_len_ptr,
    total_len_ptr,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    req_state_idx = tl.load(req_indices_ptr + row).to(tl.int64)

    prompt_len = tl.load(prompt_len_ptr + req_state_idx)
    total_len = tl.load(total_len_ptr + req_state_idx)
    output_len = total_len - prompt_len
    if block_idx * BLOCK_SIZE >= output_len:
        return

    block = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = block < output_len
    output_tokens = tl.load(
        all_token_ids_ptr + req_state_idx * all_token_ids_stride + prompt_len + block,
        mask=mask,
        other=0,
    )
    tok_mask = mask & (output_tokens >= 0) & (output_tokens < vocab_size)
    tl.atomic_add(
        output_bin_counts_ptr + row * output_bin_counts_stride + output_tokens,
        1,
        mask=tok_mask,
    )


def bincount_output(
    req_indices: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    total_len: torch.Tensor,
    output_bin_counts: torch.Tensor,
    max_output_len: int,
    vocab_size: int,
) -> None:
    if max_output_len <= 0:
        return
    num_reqs = req_indices.shape[0]
    BLOCK_SIZE = 1024
    num_blocks = triton.cdiv(max_output_len, BLOCK_SIZE)
    _output_bincount_kernel[(num_reqs, num_blocks)](
        req_indices,
        all_token_ids,
        all_token_ids.stride(0),
        prompt_len,
        total_len,
        output_bin_counts,
        output_bin_counts.stride(0),
        vocab_size,
        BLOCK_SIZE=BLOCK_SIZE,
    )


def use_penalty(sampling_params: SamplingParams) -> bool:
    return (
        sampling_params.repetition_penalty != 1.0
        or sampling_params.frequency_penalty != 0.0
        or sampling_params.presence_penalty != 0.0
    )
