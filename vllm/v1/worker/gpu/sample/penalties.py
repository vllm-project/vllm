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

# Target 16 MiB scratch budget for per-chunk output histograms (>= 1 row).
_MAX_SCRATCH_BYTES = 16 * 1024 * 1024


class PenaltiesState(LogitsProcessor):
    # Recomputed on the fly in apply(); None disables post_update bin writes.
    output_bin_counts: torch.Tensor | None = None

    def __init__(self, vllm_config: "VllmConfig", req_states: LogitsProcRequestState):
        self.req_states = req_states
        self.device = req_states.device
        max_num_reqs = req_states.max_num_reqs
        vocab_size = req_states.vocab_size

        self.repetition_penalty = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.frequency_penalty = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        self.presence_penalty = UvaBackedTensor(max_num_reqs, dtype=torch.float32)
        # Shared CPU/GPU active-request mask (self.use_penalty is the ndarray view).
        self._use_penalty = UvaBackedTensor(max_num_reqs, dtype=torch.bool)
        self.use_penalty = self._use_penalty.np
        # Stream-ordered compaction buffers (safe across multiple apply() calls/step).
        self._active_reqs_gpu = torch.empty(
            max_num_reqs, dtype=torch.int64, device=self.device
        )
        self._active_rows_gpu = torch.empty(
            max_num_reqs, dtype=torch.int32, device=self.device
        )
        self._req_to_slot_gpu = torch.empty(
            max_num_reqs, dtype=torch.int32, device=self.device
        )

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

        # Compare stored float32 values so flags match _penalties_kernel.
        rep_active = bool(self.repetition_penalty.np[req_idx] != 1.0)
        do_penalty = (
            rep_active
            or bool(self.frequency_penalty.np[req_idx] != 0.0)
            or bool(self.presence_penalty.np[req_idx] != 0.0)
        )
        self.use_penalty[req_idx] = do_penalty
        if rep_active:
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
        self._use_penalty.copy_to_uva()

    def apply(self, logits: torch.Tensor, ctx: LogitsContext) -> torch.Tensor:
        num_reqs = len(ctx.idx_mapping_np)
        active_mask = self.use_penalty[ctx.idx_mapping_np]
        num_active = int(active_mask.sum())
        if num_active == 0:
            # No request uses penalties. Skip the kernel launch.
            return logits

        if num_active == num_reqs:
            active_req_indices = ctx.idx_mapping_np
            seq_ub = ctx.seq_lens_upper_bound_np[:num_reqs]
        else:
            active_req_indices = ctx.idx_mapping_np[active_mask]
            seq_ub = ctx.seq_lens_upper_bound_np[:num_reqs][active_mask]

        # CPU upper bound on total_len - prompt_len; max with prefill_len covers
        # chunked prefill after preemption (prefill_len > prompt_len).
        output_lens_np = (
            np.maximum(seq_ub, self.req_states.prefill_len.np[active_req_indices])
            - self.req_states.prompt_len.np[active_req_indices]
        )
        max_output_len = int(output_lens_np.max())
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

        return self._apply_chunked(logits, ctx, output_lens_np, max_output_len)

    def _apply_chunked(
        self,
        logits: torch.Tensor,
        ctx: LogitsContext,
        output_lens_np: np.ndarray,
        max_output_len: int,
    ) -> torch.Tensor:
        num_active = len(output_lens_np)
        vocab_size = logits.shape[1]
        chunk_size = max(1, min(num_active, _MAX_SCRATCH_BYTES // (vocab_size * 4)))
        scratch = torch.zeros(
            (chunk_size, vocab_size), dtype=torch.int32, device=self.device
        )

        # MRV2 invariant: every request has >= 1 logit row in idx_mapping order
        # (matching sampler.py).
        one_row_per_req = logits.shape[0] == len(ctx.idx_mapping_np)
        # Compact active requests on GPU in batch order so chunks match output_lens_np.
        compact_active_reqs(
            ctx.idx_mapping,
            self._use_penalty.gpu,
            self._active_reqs_gpu,
            self._active_rows_gpu,
            self._req_to_slot_gpu,
            write_rows=one_row_per_req,
        )
        active_token_indices = self._active_rows_gpu if one_row_per_req else None
        req_to_slot = None if one_row_per_req else self._req_to_slot_gpu

        # Precompute per-chunk max output upper bounds once.
        if num_active <= chunk_size:
            chunk_maxes = [max_output_len]
        else:
            n_full = (num_active // chunk_size) * chunk_size
            chunk_maxes = (
                output_lens_np[:n_full].reshape(-1, chunk_size).max(axis=1).tolist()
            )
            if n_full < num_active:
                chunk_maxes.append(int(output_lens_np[n_full:].max()))

        scratch_dirty = False
        for chunk_idx, start in enumerate(range(0, num_active, chunk_size)):
            end = min(start + chunk_size, num_active)
            n = end - start
            chunk_max_output_len = chunk_maxes[chunk_idx]
            if chunk_max_output_len > 0:
                if scratch_dirty:
                    scratch[:n].zero_()
                bincount_output(
                    self._active_reqs_gpu,
                    self.req_states.all_token_ids.gpu,
                    self.req_states.prompt_len.gpu,
                    self.req_states.total_len.gpu,
                    scratch,
                    chunk_max_output_len,
                    req_offset=start,
                    num_reqs=n,
                )
                scratch_dirty = True
            elif scratch_dirty:
                # Zero reused scratch instead of passing output_bin_counts=None
                # to avoid an extra Triton specialization for mixed batches.
                scratch[:n].zero_()
                scratch_dirty = False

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
                active_token_indices=active_token_indices,
                req_to_slot=req_to_slot,
                chunk_start=start,
                chunk_end=end,
            )
        return logits


@triton.jit(
    do_not_specialize=["num_reqs"],
    do_not_specialize_on_alignment=["idx_mapping_ptr"],
)
def _compact_active_reqs_kernel(
    idx_mapping_ptr,
    use_penalty_ptr,
    active_reqs_ptr,
    active_rows_ptr,
    req_to_slot_ptr,
    num_reqs,
    WRITE_ROWS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    # Preserve batch order across BLOCK_SIZE tiles; mark inactive slots -1 in spec mode.
    running = tl.zeros((), dtype=tl.int32)
    for start in range(0, num_reqs, BLOCK_SIZE):
        row = start + tl.arange(0, BLOCK_SIZE)
        mask = row < num_reqs
        req_idx = tl.load(idx_mapping_ptr + row, mask=mask, other=0).to(tl.int64)
        active = mask & (tl.load(use_penalty_ptr + req_idx, mask=mask, other=0) != 0)
        active_i32 = active.to(tl.int32)
        slot = running + tl.cumsum(active_i32, axis=0) - 1
        tl.store(active_reqs_ptr + slot.to(tl.int64), req_idx, mask=active)
        if WRITE_ROWS:
            tl.store(active_rows_ptr + slot.to(tl.int64), row, mask=active)
        else:
            tl.store(
                req_to_slot_ptr + req_idx,
                tl.where(active, slot, -1),
                mask=mask,
            )
        running += tl.sum(active_i32, axis=0)


def compact_active_reqs(
    idx_mapping: torch.Tensor,
    use_penalty_gpu: torch.Tensor,
    active_reqs: torch.Tensor,
    active_rows: torch.Tensor,
    req_to_slot: torch.Tensor,
    *,
    write_rows: bool,
) -> None:
    _compact_active_reqs_kernel[(1,)](
        idx_mapping,
        use_penalty_gpu,
        active_reqs,
        active_rows,
        req_to_slot,
        idx_mapping.shape[0],
        WRITE_ROWS=write_rows,
        BLOCK_SIZE=1024,
    )


@triton.heuristics({"BLOCK_SIZE": lambda args: 8192})
@triton.jit(
    do_not_specialize=["chunk_start", "chunk_end"],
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
    repetition_penalty_ptr,
    frequency_penalty_ptr,
    presence_penalty_ptr,
    prompt_bin_mask_ptr,
    prompt_bin_mask_stride,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    active_token_indices_ptr,
    req_to_slot_ptr,
    chunk_start,
    chunk_end,
    vocab_size,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    if active_token_indices_ptr is not None:
        token_idx = tl.load(active_token_indices_ptr + chunk_start + row).to(tl.int64)
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
        output_row_idx = row
    else:
        token_idx = row
        req_state_idx = tl.load(expanded_idx_mapping_ptr + token_idx).to(tl.int64)
        if req_to_slot_ptr is not None:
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
    active_token_indices: torch.Tensor | None = None,
    req_to_slot: torch.Tensor | None = None,
    chunk_start: int = 0,
    chunk_end: int = 0,
) -> None:
    num_tokens, vocab_size = logits.shape
    num_rows = (
        chunk_end - chunk_start if active_token_indices is not None else num_tokens
    )
    grid = lambda meta: (num_rows, triton.cdiv(vocab_size, meta["BLOCK_SIZE"]))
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
        active_token_indices,
        req_to_slot,
        chunk_start,
        chunk_end,
        vocab_size,
    )


# Invariant: all_token_ids[req, :total_len] holds valid token IDs in [0, vocab_size).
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
    tl.atomic_or(
        prompt_bin_mask_ptr + req_state_idx * prompt_bin_mask_stride + idx,
        bit,
        mask=mask,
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


# Counts committed outputs only; in-flight drafts are added in _penalties_kernel.
@triton.jit(
    do_not_specialize=["req_offset"],
    do_not_specialize_on_alignment=["req_indices_ptr"],
)
def _output_bincount_kernel(
    req_indices_ptr,
    req_offset,
    all_token_ids_ptr,
    all_token_ids_stride,
    prompt_len_ptr,
    total_len_ptr,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    BLOCK_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    req_state_idx = tl.load(req_indices_ptr + req_offset + row).to(tl.int64)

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
    tl.atomic_add(
        output_bin_counts_ptr + row * output_bin_counts_stride + output_tokens,
        1,
        mask=mask,
    )


def bincount_output(
    req_indices: torch.Tensor,
    all_token_ids: torch.Tensor,
    prompt_len: torch.Tensor,
    total_len: torch.Tensor,
    output_bin_counts: torch.Tensor,
    max_output_len: int,
    req_offset: int = 0,
    num_reqs: int | None = None,
) -> None:
    if max_output_len <= 0:
        return
    if num_reqs is None:
        num_reqs = req_indices.shape[0]
    BLOCK_SIZE = 1024
    num_blocks = triton.cdiv(max_output_len, BLOCK_SIZE)
    _output_bincount_kernel[(num_reqs, num_blocks)](
        req_indices,
        req_offset,
        all_token_ids,
        all_token_ids.stride(0),
        prompt_len,
        total_len,
        output_bin_counts,
        output_bin_counts.stride(0),
        BLOCK_SIZE=BLOCK_SIZE,
    )


def use_penalty(sampling_params: SamplingParams) -> bool:
    return (
        sampling_params.repetition_penalty != 1.0
        or sampling_params.frequency_penalty != 0.0
        or sampling_params.presence_penalty != 0.0
    )
