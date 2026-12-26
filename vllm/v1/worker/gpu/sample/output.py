# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.outputs import LogprobsTensors, SamplingMaskLists


@dataclass(slots=True)
class SamplerOutput:
    sampled_token_ids: torch.Tensor
    logprobs_tensors: LogprobsTensors | None
    num_nans: torch.Tensor | None
    num_sampled: torch.Tensor
    num_rejected: torch.Tensor
    sampling_mask_tensors: SamplingMaskTensors | None = None


@triton.jit
def _compact_sampling_mask_kernel(
    logits_ptr,
    logits_row_stride,
    logits_col_stride,
    cu_num_logits_ptr,
    num_sampled_tokens_ptr,
    token_ids_ptr,
    token_ids_row_stride,
    packed_mask_ptr,
    packed_mask_row_stride,
    counts_ptr,
    vocab_size,
    max_num_kept,
    ROWS_PER_REQUEST: tl.constexpr,
    SPLITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Per row: compact first `max_num_kept` finite-logit ids (when `SPLITS==1`),
    pack the finite bitmask, and write total or per-split counts."""
    output_row = tl.program_id(0).to(tl.int64)
    split_idx = tl.program_id(1) if SPLITS > 1 else 0
    req_idx = output_row // ROWS_PER_REQUEST
    slot_idx = output_row % ROWS_PER_REQUEST
    if slot_idx >= tl.load(num_sampled_tokens_ptr + req_idx):
        if SPLITS == 1:
            tl.store(counts_ptr + output_row, 0)
        return
    source_row = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64) + slot_idx
    count = tl.zeros((), dtype=tl.int32)
    chunk = (
        tl.cdiv(tl.cdiv(vocab_size, SPLITS), BLOCK_SIZE) * BLOCK_SIZE
        if SPLITS > 1
        else vocab_size
    )
    start = split_idx * chunk if SPLITS > 1 else 0
    end = tl.minimum(start + chunk, vocab_size) if SPLITS > 1 else vocab_size

    for start_idx in range(start, end, BLOCK_SIZE):
        offsets = start_idx + tl.arange(0, BLOCK_SIZE)
        logits = tl.load(
            logits_ptr + source_row * logits_row_stride + offsets * logits_col_stride,
            mask=offsets < vocab_size,
            other=-float("inf"),
        )
        keep = (logits > -float("inf")) & (logits < float("inf"))
        keep_i32 = keep.to(tl.int32)
        if SPLITS == 1 and count < max_num_kept:
            pos = count + tl.cumsum(keep_i32, axis=0) - keep_i32
            tl.store(
                token_ids_ptr + output_row * token_ids_row_stride + pos,
                offsets.to(tl.int32),
                mask=keep & (pos < max_num_kept),
            )
        count += tl.sum(keep_i32)

        bits = tl.reshape(keep_i32, (BLOCK_SIZE // 8, 8)) << tl.arange(0, 8)[None, :]
        byte_offsets = start_idx // 8 + tl.arange(0, BLOCK_SIZE // 8)
        tl.store(
            packed_mask_ptr + output_row * packed_mask_row_stride + byte_offsets,
            tl.sum(bits, axis=1).to(tl.uint8),
            mask=byte_offsets < tl.cdiv(vocab_size, 8),
        )

    out_idx = output_row * SPLITS + split_idx if SPLITS > 1 else output_row
    tl.store(counts_ptr + out_idx, count)


@triton.jit
def _compact_token_ids_parallel_kernel(
    packed_mask_ptr,
    packed_mask_row_stride,
    part_counts_ptr,
    num_sampled_tokens_ptr,
    token_ids_ptr,
    token_ids_row_stride,
    counts_ptr,
    vocab_size,
    max_num_kept,
    ROWS_PER_REQUEST: tl.constexpr,
    SPLITS: tl.constexpr,
    SPLITS_POW2: tl.constexpr,
    UNPACK_BYTES: tl.constexpr,
):
    """Stage 2: write total counts and compact first `max_num_kept` ids in parallel."""
    output_row = tl.program_id(0).to(tl.int64)
    split_idx = tl.program_id(1)
    req_idx = output_row // ROWS_PER_REQUEST
    if output_row % ROWS_PER_REQUEST >= tl.load(num_sampled_tokens_ptr + req_idx):
        if split_idx == 0:
            tl.store(counts_ptr + output_row, 0)
        return
    s_offs = tl.arange(0, SPLITS_POW2)
    pc = tl.load(
        part_counts_ptr + output_row * SPLITS + s_offs, mask=s_offs < SPLITS, other=0
    )
    if split_idx == 0:
        tl.store(counts_ptr + output_row, tl.sum(pc, axis=0))
    my_cnt = tl.sum(tl.where(s_offs == split_idx, pc, 0), axis=0)
    emitted = tl.sum(tl.where(s_offs < split_idx, pc, 0), axis=0)
    if my_cnt == 0 or emitted >= max_num_kept:
        return
    chunk = tl.cdiv(tl.cdiv(vocab_size, SPLITS), UNPACK_BYTES * 8) * (UNPACK_BYTES * 8)
    b0 = (split_idx * chunk) // 8
    b1 = tl.cdiv(tl.minimum((split_idx + 1) * chunk, vocab_size), 8)
    shifts = tl.arange(0, 8)[None, :]
    for b in range(b0, b1, UNPACK_BYTES):
        if emitted < max_num_kept:
            bo = b + tl.arange(0, UNPACK_BYTES)
            raw = tl.load(
                packed_mask_ptr + output_row * packed_mask_row_stride + bo,
                mask=bo < b1,
                other=0,
            ).to(tl.int32)
            bits = ((raw[:, None] >> shifts) & 1).reshape(UNPACK_BYTES * 8)
            tc = tl.sum(bits, axis=0)
            if tc > 0:
                pos = emitted + tl.cumsum(bits, axis=0) - bits
                tids = (b * 8 + tl.arange(0, UNPACK_BYTES * 8)).to(tl.int32)
                tl.store(
                    token_ids_ptr + output_row * token_ids_row_stride + pos,
                    tids,
                    mask=(bits != 0) & (pos < max_num_kept),
                )
                emitted += tc


# Bounds the [num_reqs, width] int32 buffer; wider rows use the bitmask instead.
MAX_COMPACT_SUPPORT = 2048


def _compact_sampling_mask_triton(
    logits: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_sampled_tokens: torch.Tensor,
    max_num_kept: int,
    rows_per_request: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    num_reqs = num_sampled_tokens.shape[0]
    vocab_size = logits.shape[1]
    max_num_kept = min(max_num_kept, vocab_size, MAX_COMPACT_SUPPORT)
    num_output_rows = num_reqs * rows_per_request
    device = logits.device

    token_ids = torch.empty(
        (num_output_rows, max_num_kept), dtype=torch.int32, device=device
    )
    packed_mask = torch.empty(
        (num_output_rows, (vocab_size + 7) // 8),
        dtype=torch.uint8,
        device=device,
    )
    counts = torch.empty(num_output_rows, dtype=torch.int32, device=device)
    if num_output_rows == 0:
        return token_ids, packed_mask, counts
    splits = (
        (32 if num_output_rows <= 4 else (16 if num_output_rows <= 16 else 8))
        if num_output_rows <= 64 and vocab_size >= 32768
        else 1
    )
    part_counts = (
        torch.empty((num_output_rows, splits), dtype=torch.int32, device=device)
        if splits > 1
        else counts
    )
    _compact_sampling_mask_kernel[(num_output_rows, splits)](
        logits,
        logits.stride(0),
        logits.stride(1),
        cu_num_logits,
        num_sampled_tokens,
        token_ids,
        token_ids.stride(0),
        packed_mask,
        packed_mask.stride(0),
        part_counts,
        vocab_size,
        max_num_kept,
        ROWS_PER_REQUEST=rows_per_request,
        SPLITS=splits,
        BLOCK_SIZE=4096 if splits > 1 else 8192,
    )
    if splits > 1:
        _compact_token_ids_parallel_kernel[(num_output_rows, splits)](
            packed_mask,
            packed_mask.stride(0),
            part_counts,
            num_sampled_tokens,
            token_ids,
            token_ids.stride(0),
            counts,
            vocab_size,
            max_num_kept,
            ROWS_PER_REQUEST=rows_per_request,
            SPLITS=splits,
            SPLITS_POW2=triton.next_power_of_2(splits),
            UNPACK_BYTES=512,
        )
    return token_ids, packed_mask, counts


def _compact_sampling_mask_xpu(
    logits: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_sampled_tokens: torch.Tensor,
    max_num_kept: int,
    rows_per_request: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if logits.dtype != torch.float32:
        logits = logits.to(torch.float32)
    return torch.ops._xpu_C.compact_sampling_mask(
        logits,
        cu_num_logits,
        num_sampled_tokens,
        max_num_kept,
        MAX_COMPACT_SUPPORT,
        rows_per_request,
    )


class SamplingMaskTensors(NamedTuple):
    """Device-side masks pending async D2H: compact ids, plus the bitmask as
    the exact fallback for rows wider than `max_num_kept`."""

    # [num_requests * rows_per_request, max_num_kept]
    token_ids: torch.Tensor
    # [num_requests * rows_per_request, ceil(vocab_size / 8)]
    packed_mask: torch.Tensor
    # [num_requests * rows_per_request]
    counts: torch.Tensor
    vocab_size: int
    # Fixed request-major output slots. Ordinary sampling has one slot.
    rows_per_request: int = 1

    @classmethod
    def from_logits(
        cls,
        logits: torch.Tensor,
        cu_num_logits: torch.Tensor,
        num_sampled_tokens: torch.Tensor,
        max_num_kept: int,
        rows_per_request: int = 1,
    ) -> SamplingMaskTensors:
        """Capture the finite-logit support of every row with a sampled token."""
        if current_platform.is_xpu():
            compact_sampling_mask = _compact_sampling_mask_xpu
        else:
            compact_sampling_mask = _compact_sampling_mask_triton
        token_ids, packed_mask, counts = compact_sampling_mask(
            logits, cu_num_logits, num_sampled_tokens, max_num_kept, rows_per_request
        )
        return cls(token_ids, packed_mask, counts, logits.shape[1], rows_per_request)

    @classmethod
    def cat(cls, chunks: Sequence[SamplingMaskTensors]) -> SamplingMaskTensors:
        """Join request-contiguous chunks that share one output layout."""
        first = chunks[0]
        assert len({(c.vocab_size, c.rows_per_request) for c in chunks}) == 1
        return cls(
            torch.cat([chunk.token_ids for chunk in chunks]),
            torch.cat([chunk.packed_mask for chunk in chunks]),
            torch.cat([chunk.counts for chunk in chunks]),
            first.vocab_size,
            first.rows_per_request,
        )

    def to_cpu_nonblocking(self) -> SamplingMaskTensors:
        if self.token_ids.device.type == "cpu":
            return self
        return SamplingMaskTensors(
            self.token_ids.to("cpu", non_blocking=True),
            self.packed_mask.to("cpu", non_blocking=True),
            self.counts.to("cpu", non_blocking=True),
            self.vocab_size,
            self.rows_per_request,
        )

    def tolists(
        self, num_sampled_tokens: np.ndarray | None = None
    ) -> SamplingMaskLists:
        """Convert fixed output rows to the scheduler's CSR representation."""
        counts = self.counts.cpu().numpy()
        token_ids = self.token_ids.cpu().numpy()
        packed_mask = self.packed_mask.cpu().numpy()
        width = token_ids.shape[1]

        cu_num_generated_tokens = None
        if self.rows_per_request == 1:
            sampled_rows = np.arange(len(counts))
        else:
            assert num_sampled_tokens is not None
            active_slots = (
                np.arange(self.rows_per_request)[None, :] < num_sampled_tokens[:, None]
            )
            sampled_rows = np.flatnonzero(active_slots)
            cu_num_generated_tokens = np.cumsum(
                np.concatenate(([0], num_sampled_tokens))
            ).tolist()

        def support(row: int) -> np.ndarray:
            if counts[row] <= width:
                return token_ids[row, : counts[row]]
            # Wider than the compact row (ties or a huge top_k): use the bitmask.
            bits = np.unpackbits(
                packed_mask[row], count=self.vocab_size, bitorder="little"
            )
            return np.flatnonzero(bits).astype(np.int32, copy=False)

        supports = [support(row) for row in sampled_rows]
        offsets = np.zeros(len(supports) + 1, dtype=np.int64)
        np.cumsum([len(s) for s in supports], out=offsets[1:])
        flat = np.concatenate([np.empty(0, dtype=np.int32), *supports])
        return SamplingMaskLists(flat, offsets, cu_num_generated_tokens)
