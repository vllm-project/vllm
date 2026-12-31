# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU planning for standard Mamba2 and GDN ReplaySSM decode."""

import torch

from vllm.model_executor.layers.mamba.ops.replayssm import ReplayDecodePlan
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


@triton.jit(
    do_not_specialize=[
        "n_rows",
        "num_states",
        "num_rings",
        "num_slots",
        "state_batch_indices_stride",
        "ring_pos_stride",
    ],
    do_not_specialize_on_alignment=["state_batch_indices", "seq_lens"],
)
def _plan_replayssm_decode_kernel(
    ring_pos,
    state_batch_indices,
    seq_lens,
    write_pos,
    is_flush,
    state_batch_indices_stride,
    ring_pos_stride,
    n_rows,
    num_states,
    request_indices,
    ring_block_indices,
    num_rings,
    num_slots,
    buffer_len: tl.constexpr,
    align_block_size: tl.constexpr,
    pad_slot_id: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < n_rows
    slots = tl.load(
        state_batch_indices + rows * state_batch_indices_stride,
        mask=mask,
        other=pad_slot_id,
    )
    valid = mask & (slots != pad_slot_id) & (slots >= 0) & (slots < num_states)
    if request_indices is not None:
        valid &= slots > 0
        ring = tl.load(ring_block_indices + rows, mask=mask, other=0)
        slots = tl.load(request_indices + rows, mask=mask, other=-1)
        valid &= (ring > 0) & (ring < num_rings) & (slots >= 0) & (slots < num_slots)
    # In-page trackers have page-sized strides: index in 64 bits.
    ring_pos_rows = ring_pos + slots.to(tl.int64) * ring_pos_stride
    pos = tl.load(ring_pos_rows, mask=valid, other=0)
    pos = tl.maximum(tl.minimum(pos, buffer_len - 1), 0)
    flush = pos == buffer_len - 1
    if align_block_size > 0:
        # Standard decode rows carry one token: num_computed = seq_len - 1.
        seq_len = tl.load(seq_lens + rows, mask=valid, other=1)
        # The first step of a block restarts that block's empty ring, and the
        # step completing a block flushes its exact state for prefix caching.
        pos = tl.where((seq_len - 1) % align_block_size == 0, 0, pos)
        flush = (pos == buffer_len - 1) | (seq_len % align_block_size == 0)
    pos = tl.where(valid, pos, -1 if request_indices is not None else 0)
    flush = valid & flush
    tl.store(write_pos + rows, pos, mask=mask)
    tl.store(is_flush + rows, flush.to(tl.int8), mask=mask)
    tl.store(ring_pos_rows, tl.where(flush, 0, pos + 1), mask=valid)


def plan_replayssm_decode(
    ring_pos: torch.Tensor,
    state_batch_indices: torch.Tensor,
    write_pos: torch.Tensor,
    is_flush: torch.Tensor,
    buffer_len: int,
    seq_lens: torch.Tensor | None = None,
    align_block_size: int = 0,
    pad_slot_id: int = NULL_BLOCK_ID,
    *,
    request_indices: torch.Tensor | None = None,
    ring_block_indices: torch.Tensor | None = None,
    num_states: int | None = None,
    num_rings: int | None = None,
) -> None:
    """Plan one Triton ReplaySSM standard-decode step on the GPU.

    `ring_pos[slot]` counts the tokens buffered since the slot's last
    full-state write; it may be a strided view (the in-page ring trackers).
    For each decode row this writes the step's
    `write_pos`/`is_flush` (read by every layer of the cache group) and
    advances the slot's counter, so the runner supplies no ring metadata.
    With separate ring blocks the counter belongs to the request slot.
    A negative write position suppresses the update for an invalid request.
    Prefill resets the counters in the same layer.

    With `align_block_size` > 0 (prefix caching, see
    `get_replayssm_align_block_size`), the ring restarts at the first step of
    every `align_block_size` tokens and flushes on the step completing them;
    `seq_lens` must then hold each row's sequence length.
    """
    if state_batch_indices.dim() > 1:
        state_batch_indices = state_batch_indices[:, 0]
    n_rows = state_batch_indices.numel()
    if n_rows == 0:
        return
    assert write_pos.numel() >= n_rows and is_flush.numel() >= n_rows
    if request_indices is not None:
        assert ring_block_indices is not None
        assert num_states is not None and num_rings is not None
        assert request_indices.is_contiguous() and request_indices.numel() >= n_rows
        assert (
            ring_block_indices.is_contiguous() and ring_block_indices.numel() >= n_rows
        )
    if align_block_size > 0:
        assert seq_lens is not None and seq_lens.numel() >= n_rows
    block = 128
    _plan_replayssm_decode_kernel[(triton.cdiv(n_rows, block),)](
        ring_pos,
        state_batch_indices,
        seq_lens if align_block_size > 0 else state_batch_indices,
        write_pos,
        is_flush,
        state_batch_indices.stride(0),
        ring_pos.stride(0),
        n_rows,
        num_states if request_indices is not None else ring_pos.numel(),
        request_indices,
        ring_block_indices,
        num_rings,
        ring_pos.numel(),
        buffer_len,
        align_block_size,
        pad_slot_id,
        BLOCK=block,
    )


@triton.jit(do_not_specialize=["n_rows", "num_slots"])
def _reset_replayssm_requests(
    ring_pos, requests, stride, n_rows, num_slots, BLOCK: tl.constexpr
):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    slots = tl.load(requests + rows, mask=rows < n_rows, other=-1)
    tl.store(ring_pos + slots * stride, 0, mask=(slots >= 0) & (slots < num_slots))


def reset_replayssm_requests(ring_pos: torch.Tensor, requests: torch.Tensor) -> None:
    """Clear prefilled requests, ignoring padding and missing ring blocks."""
    block = 128
    _reset_replayssm_requests[(triton.cdiv(len(requests), block),)](
        ring_pos, requests, ring_pos.stride(0), len(requests), len(ring_pos), block
    )


def maybe_plan_replay_decode(
    plan: ReplayDecodePlan,
    ring_pos: torch.Tensor | None,
    state_indices: torch.Tensor,
    *,
    logical_window: int,
    request_indices: torch.Tensor | None = None,
    ring_block_indices: torch.Tensor | None = None,
    num_states: int | None = None,
    num_rings: int | None = None,
) -> None:
    """Only the first executed layer in each cache group advances its cursor."""
    if ring_pos is None:
        return
    plan_replayssm_decode(
        ring_pos,
        state_indices,
        plan.write_pos,
        plan.is_flush,
        buffer_len=logical_window,
        seq_lens=plan.seq_lens,
        align_block_size=plan.align_block_size,
        request_indices=request_indices,
        ring_block_indices=ring_block_indices,
        num_states=num_states,
        num_rings=num_rings,
    )
