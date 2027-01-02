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
def _get_sampling_mask_split_bounds(total_blocks, num_splits, split_id):
    """Return balanced half-open block range `[b_start, b_end)` for `split_id`."""
    base_blocks = total_blocks // num_splits
    rem_blocks = total_blocks % num_splits
    b_start = split_id * base_blocks + tl.minimum(split_id, rem_blocks)
    b_end = b_start + base_blocks + tl.where(split_id < rem_blocks, 1, 0)
    return b_start, b_end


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
    num_bytes,
    total_blocks,
    max_num_kept,
    ROWS_PER_REQUEST: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Per row: first `max_num_kept` finite-logit ids, the full count, the bitmask."""
    output_row = tl.program_id(0).to(tl.int64)
    req_idx = output_row // ROWS_PER_REQUEST
    slot_idx = output_row % ROWS_PER_REQUEST
    if slot_idx >= tl.load(num_sampled_tokens_ptr + req_idx):
        tl.store(counts_ptr + output_row, 0)
        return
    source_row = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64) + slot_idx

    count = tl.zeros((), dtype=tl.int32)
    zero_i64 = tl.zeros((), dtype=tl.int64)
    vocab_i64 = zero_i64 + vocab_size
    num_bytes_i64 = zero_i64 + num_bytes
    row_base = logits_ptr + source_row * logits_row_stride
    tid_base = token_ids_ptr + output_row * token_ids_row_stride
    pack_base = packed_mask_ptr + output_row * packed_mask_row_stride

    for b in tl.range(0, total_blocks):
        start_idx = (zero_i64 + b) * BLOCK_SIZE
        offsets = start_idx + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        logits = tl.load(
            row_base + offsets * logits_col_stride,
            mask=offsets < vocab_i64,
            other=-float("inf"),
        )
        keep = (logits > -float("inf")) & (logits < float("inf"))
        keep_i32 = keep.to(tl.int32)
        tile_cnt = tl.sum(keep_i32)
        if count < max_num_kept and tile_cnt > 0:
            pos = count + tl.cumsum(keep_i32, axis=0) - keep_i32
            tl.store(
                tid_base + pos.to(tl.int64),
                offsets.to(tl.int32),
                mask=keep & (pos < max_num_kept),
            )
        count += tile_cnt

        bits = tl.reshape(keep_i32, (BLOCK_SIZE // 8, 8)) << tl.arange(0, 8)[None, :]
        byte_offsets = (start_idx >> 3) + tl.arange(0, BLOCK_SIZE // 8).to(tl.int64)
        tl.store(
            pack_base + byte_offsets,
            tl.sum(bits, axis=1).to(tl.uint8),
            mask=byte_offsets < num_bytes_i64,
        )

    tl.store(counts_ptr + output_row, count)


@triton.jit
def _compact_sampling_mask_pack_kernel(
    logits_ptr,
    logits_row_stride,
    logits_col_stride,
    cu_num_logits_ptr,
    num_sampled_tokens_ptr,
    packed_mask_ptr,
    packed_mask_row_stride,
    split_counts_ptr,
    split_counts_stride,
    vocab_size,
    num_bytes,
    total_blocks,
    num_splits,
    ROWS_PER_REQUEST: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Stage 1 (split-vocab): pack bitmask slices and count finite logits per split."""
    output_row = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1)
    req_idx = output_row // ROWS_PER_REQUEST
    slot_idx = output_row % ROWS_PER_REQUEST
    if slot_idx >= tl.load(num_sampled_tokens_ptr + req_idx):
        tl.store(split_counts_ptr + output_row * split_counts_stride + split_id, 0)
        return
    source_row = tl.load(cu_num_logits_ptr + req_idx).to(tl.int64) + slot_idx

    b_start, b_end = _get_sampling_mask_split_bounds(total_blocks, num_splits, split_id)

    count = tl.zeros((), dtype=tl.int32)
    zero_i64 = tl.zeros((), dtype=tl.int64)
    vocab_i64 = zero_i64 + vocab_size
    num_bytes_i64 = zero_i64 + num_bytes
    row_base = logits_ptr + source_row * logits_row_stride
    pack_base = packed_mask_ptr + output_row * packed_mask_row_stride

    for b in tl.range(b_start, b_end):
        start_idx = (zero_i64 + b) * BLOCK_SIZE
        offsets = start_idx + tl.arange(0, BLOCK_SIZE).to(tl.int64)
        logits = tl.load(
            row_base + offsets * logits_col_stride,
            mask=offsets < vocab_i64,
            other=-float("inf"),
        )
        keep_i32 = ((logits > -float("inf")) & (logits < float("inf"))).to(tl.int32)
        count += tl.sum(keep_i32)

        bits = tl.reshape(keep_i32, (BLOCK_SIZE // 8, 8)) << tl.arange(0, 8)[None, :]
        byte_offsets = (start_idx >> 3) + tl.arange(0, BLOCK_SIZE // 8).to(tl.int64)
        tl.store(
            pack_base + byte_offsets,
            tl.sum(bits, axis=1).to(tl.uint8),
            mask=byte_offsets < num_bytes_i64,
        )

    tl.store(split_counts_ptr + output_row * split_counts_stride + split_id, count)


@triton.jit
def _compact_sampling_mask_gather_kernel(
    packed_mask_ptr,
    packed_mask_row_stride,
    split_counts_ptr,
    split_counts_stride,
    token_ids_ptr,
    token_ids_row_stride,
    counts_ptr,
    vocab_size,
    num_bytes,
    total_blocks,
    max_num_kept,
    num_splits,
    MAX_SPLITS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Stage 2 (split-vocab): sum row counts and compact ids from `packed_mask`."""
    output_row = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1)
    sc_base = split_counts_ptr + output_row * split_counts_stride
    my_cnt = tl.load(sc_base + split_id)
    if split_id > 0 and my_cnt == 0:
        return

    s_offs = tl.arange(0, MAX_SPLITS)
    s_counts = tl.load(sc_base + s_offs, mask=s_offs < num_splits, other=0)
    if split_id == 0:
        tl.store(counts_ptr + output_row, tl.sum(s_counts))
    if my_cnt == 0:
        return

    prefix = tl.sum(tl.where(s_offs < split_id, s_counts, 0))
    if prefix >= max_num_kept:
        return

    b_start, b_end = _get_sampling_mask_split_bounds(total_blocks, num_splits, split_id)

    zero_i64 = tl.zeros((), dtype=tl.int64)
    vocab_i64 = zero_i64 + vocab_size
    num_bytes_i64 = zero_i64 + num_bytes
    pack_base = packed_mask_ptr + output_row * packed_mask_row_stride
    tid_base = token_ids_ptr + output_row * token_ids_row_stride
    count = prefix

    for b in tl.range(b_start, b_end):
        if count < max_num_kept:
            start_idx = (zero_i64 + b) * BLOCK_SIZE
            byte_offsets = (start_idx >> 3) + tl.arange(0, BLOCK_SIZE // 8).to(tl.int64)
            packed = tl.load(
                pack_base + byte_offsets,
                mask=byte_offsets < num_bytes_i64,
                other=0,
            ).to(tl.int32)
            bits = ((packed[:, None] >> tl.arange(0, 8)[None, :]) & 1).reshape(
                BLOCK_SIZE
            )
            offsets = start_idx + tl.arange(0, BLOCK_SIZE).to(tl.int64)
            keep = (bits != 0) & (offsets < vocab_i64)
            keep_i32 = keep.to(tl.int32)
            tile_cnt = tl.sum(keep_i32)
            if tile_cnt > 0:
                pos = count + tl.cumsum(keep_i32, axis=0) - keep_i32
                tl.store(
                    tid_base + pos.to(tl.int64),
                    offsets.to(tl.int32),
                    mask=keep & (pos < max_num_kept),
                )
                count += tile_cnt


# Bounds the [num_reqs, width] int32 buffer; wider rows use the bitmask instead.
MAX_COMPACT_SUPPORT = 2048
_SINGLE_BLOCK_SIZE = 8192
_SPLIT_BLOCK_SIZE = 4096
_MAX_SPLITS = 32
_TARGET_PROGRAMS = 128
_INT32_MAX = (1 << 31) - 1


def _compact_sampling_mask_triton(
    logits: torch.Tensor,
    cu_num_logits: torch.Tensor,
    num_sampled_tokens: torch.Tensor,
    max_num_kept: int,
    rows_per_request: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract per-row finite-logit bitmasks, counts, and compact token IDs.

    Buffer validity & input invariants (matching XPU and CPU implementations):
    - `cu_num_logits` and `num_sampled_tokens` must be contiguous 1D tensors on
      `logits.device`.
    - `counts[row]` is always written (`0` for inactive slots where
      `slot_idx >= num_sampled_tokens[req]`).
    - For active slots (`slot_idx < num_sampled_tokens[req]`):
      - `packed_mask[row]` holds the exact little-endian bitmask for all
        `ceil(vocab_size / 8)` bytes, with unused trailing bits zeroed (all
        zeros if an active row has no finite logits).
      - `token_ids[row, :min(counts[row], max_num_kept)]` holds ascending IDs.
    - For inactive slots (`slot_idx >= num_sampled_tokens[req]`), `counts[row]`
      is zero and `token_ids[row]` / `packed_mask[row]` are left unspecified
      (never read by `tolists()`).
    - Caller must uphold `0 <= num_sampled_tokens[req] <= rows_per_request`
      (not validated on host to avoid GPU-CPU syncs and stay CUDA-graph safe).
    """
    assert logits.ndim == 2, f"Expected 2D logits, got shape {logits.shape}"
    assert num_sampled_tokens.ndim == 1, (
        f"Expected 1D num_sampled_tokens, got shape {num_sampled_tokens.shape}"
    )
    assert num_sampled_tokens.is_contiguous(), (
        "Expected contiguous num_sampled_tokens tensor"
    )
    assert rows_per_request >= 1, (
        f"Expected rows_per_request >= 1, got {rows_per_request}"
    )
    assert max_num_kept >= 0, f"Expected max_num_kept >= 0, got {max_num_kept}"
    num_reqs = num_sampled_tokens.shape[0]
    assert cu_num_logits.ndim == 1 and cu_num_logits.shape[0] >= num_reqs, (
        f"Expected 1D cu_num_logits with at least {num_reqs} entries, "
        f"got shape {cu_num_logits.shape}"
    )
    assert cu_num_logits.is_contiguous(), "Expected contiguous cu_num_logits tensor"
    vocab_size = logits.shape[1]
    assert vocab_size <= _INT32_MAX, (
        f"vocab_size={vocab_size} exceeds int32 token ID / count range"
    )
    device = logits.device
    assert cu_num_logits.device == device and num_sampled_tokens.device == device, (
        "logits, cu_num_logits, and num_sampled_tokens must be on the same device"
    )

    max_num_kept = min(max_num_kept, vocab_size, MAX_COMPACT_SUPPORT)
    num_output_rows = num_reqs * rows_per_request
    num_bytes = (vocab_size + 7) // 8

    token_ids = torch.empty(
        (num_output_rows, max_num_kept), dtype=torch.int32, device=device
    )
    packed_mask = torch.empty(
        (num_output_rows, num_bytes),
        dtype=torch.uint8,
        device=device,
    )
    counts = torch.empty(num_output_rows, dtype=torch.int32, device=device)
    if num_output_rows == 0:
        return token_ids, packed_mask, counts
    if vocab_size == 0:
        counts.zero_()
        return token_ids, packed_mask, counts

    split_total_blocks = (vocab_size + _SPLIT_BLOCK_SIZE - 1) // _SPLIT_BLOCK_SIZE
    num_splits = min(
        _MAX_SPLITS,
        split_total_blocks,
        max(1, triton.cdiv(_TARGET_PROGRAMS, num_output_rows)),
    )
    if num_splits <= 1:
        single_total_blocks = (
            vocab_size + _SINGLE_BLOCK_SIZE - 1
        ) // _SINGLE_BLOCK_SIZE
        _compact_sampling_mask_kernel[(num_output_rows,)](
            logits,
            logits.stride(0),
            logits.stride(1),
            cu_num_logits,
            num_sampled_tokens,
            token_ids,
            token_ids.stride(0),
            packed_mask,
            packed_mask.stride(0),
            counts,
            vocab_size,
            num_bytes,
            single_total_blocks,
            max_num_kept,
            ROWS_PER_REQUEST=rows_per_request,
            BLOCK_SIZE=_SINGLE_BLOCK_SIZE,
        )
    else:
        split_counts = torch.empty(
            (num_output_rows, num_splits), dtype=torch.int32, device=device
        )
        _compact_sampling_mask_pack_kernel[(num_output_rows, num_splits)](
            logits,
            logits.stride(0),
            logits.stride(1),
            cu_num_logits,
            num_sampled_tokens,
            packed_mask,
            packed_mask.stride(0),
            split_counts,
            split_counts.stride(0),
            vocab_size,
            num_bytes,
            split_total_blocks,
            num_splits,
            ROWS_PER_REQUEST=rows_per_request,
            BLOCK_SIZE=_SPLIT_BLOCK_SIZE,
        )
        _compact_sampling_mask_gather_kernel[(num_output_rows, num_splits)](
            packed_mask,
            packed_mask.stride(0),
            split_counts,
            split_counts.stride(0),
            token_ids,
            token_ids.stride(0),
            counts,
            vocab_size,
            num_bytes,
            split_total_blocks,
            max_num_kept,
            num_splits,
            MAX_SPLITS=_MAX_SPLITS,
            BLOCK_SIZE=_SPLIT_BLOCK_SIZE,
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
