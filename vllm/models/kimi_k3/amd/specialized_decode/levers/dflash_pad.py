# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Distribute DFlash's large query padding loop across additional programs."""

import functools
import os

import torch

from vllm.models.kimi_k3.amd.specialized_decode.levers import is_active
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    PAD_SLOT_ID,
    _prepare_dflash_inputs_kernel,
)


@triton.jit
def _prepare_c1_kernel(
    inputs, positions, padding, starts, lens, slots, ctx_pos, ctx_slots,
    idx, sample_pos, idx_map, temp, seeds, target_pos, target_starts, req_idx,
    last, prefill, sampled, rejected, input_temp, input_seeds, table, stride,
    mask_token, block_size, max_tokens, max_len,
    INTERLEAVE: tl.constexpr, PAD: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(1)
    if pid == 0:
        # All active rows fit in program 0. Pass the exact query length
        # as the capacity so the original kernel skips only query padding.
        _prepare_dflash_inputs_kernel(
            inputs, positions, padding, starts, lens, slots, ctx_pos, ctx_slots,
            idx, sample_pos, idx_map, temp, seeds, target_pos, target_starts, req_idx,
            last, prefill, sampled, rejected, input_temp, input_seeds, table, stride,
            mask_token, block_size, 7, 7, 1, 7, max_len, 0,
            SAMPLE_FROM_ANCHOR=True, PAD_SLOT_ID=PAD, CP_SIZE=1,
            CP_INTERLEAVE=INTERLEAVE, BLOCK_SIZE=BLOCK,
        )  # fmt: skip
    else:
        j = 7 + (pid - 1) * BLOCK + tl.arange(0, BLOCK)
        mask = j < max_tokens
        tl.store(inputs + j, 0, mask=mask)
        tl.store(positions + j, 0, mask=mask)
        tl.store(padding + j, True, mask=mask)
        tl.store(slots + j, PAD, mask=mask)


def _query_buffers(ib, batch):
    # These two containers, unlike their tensor views, can retain their
    # identity across replacement of a field.
    return (
        ib.input_ids, ib.positions, ib.is_padding, ib.query_start_loc, ib.seq_lens,
        batch.positions, batch.query_start_loc, batch.idx_mapping,
    )  # fmt: skip


def _take_query(args, kwargs):
    # Consume before any fallback, including a change to keyword arguments.
    # The fresh rejected-count tensor cannot carry a mark across steps.
    rejected = args[11] if len(args) > 11 else kwargs.get("num_rejected")
    mark = getattr(rejected, "_sd_query_done", None)
    if mark is None:
        return False
    del rejected._sd_query_done
    expected, buffers, stream = mark
    current_stream = torch.cuda.current_stream()
    if current_stream != stream:
        # The standard proposal never changes stream. Order any replacement
        # writes after the prepared buffers even in a custom caller.
        current_stream.wait_stream(stream)
        return False
    if kwargs or len(args) != 29 or not _same_prepare(expected, args):
        return False
    current = _query_buffers(args[0], args[9])
    return all(a is b for a, b in zip(buffers, current))


def _same_prepare(expected, args):
    # The two row views are sliced again in propose. Every other input or
    # output must be the same object, including the batch and its count.
    current = args[:11] + args[12:]
    for i, (x, y) in enumerate(zip(expected[:16], current[:16])):
        if x is y:
            continue
        if i not in (1, 3) or not isinstance(y, torch.Tensor) or not x.is_set_to(y):
            return False
    return expected[16:] == current[16:]


def wrap_prepare(stock):
    @functools.wraps(stock)
    def prepare(*args, **kwargs):
        rejected = args[11] if len(args) > 11 else kwargs.get("num_rejected")
        event = getattr(rejected, "_draft_output_recorded", None)
        if rejected is not None and event is not None:
            del rejected._draft_output_recorded
        # Invalidate even a previous success if this row is prepared again.
        if rejected is not None and hasattr(rejected, "_sd_query_release"):
            del rejected._sd_query_release
        ready = _take_query(args, kwargs)
        if (
            not is_active()
            or os.getenv("K31_DFLASH_PAD", "0") != "1"
            or kwargs
            or len(args) != 29
        ):
            return stock(*args, **kwargs)
        # Only the positional calls in DFlashSpeculator.propose and sidectx.
        (
            ib, slots, ctx_pos, ctx_slots, idx, pos, idx_map, temp, seeds, batch,
            sampled, rejected, last, prefill, input_temp, input_seeds, table,
            block_size, cp_rank, cp_size, interleave, mask_token, nq, k, max_reqs,
            max_tokens, max_len, anchor, num_reqs,
        ) = args  # fmt: skip
        if (
            num_reqs != 1
            or batch.num_reqs != 1
            or not 0 < batch.num_tokens <= 8
            or not anchor
            or nq != 7
            or k != 7
            or max_reqs != 1
            or max_tokens < 1024
            or cp_rank != 0
            or cp_size != 1
        ):
            return stock(*args)
        if ready:
            if event is not None:
                # No reads from the target input buffers were queued here.
                rejected._sd_query_release = event
            return
        block = 256
        _prepare_c1_kernel[(1, 1 + triton.cdiv(max_tokens - 7, block))](
            ib.input_ids, ib.positions, ib.is_padding, ib.query_start_loc, ib.seq_lens,
            slots, ctx_pos, ctx_slots, idx, pos, idx_map, temp, seeds,
            batch.positions, batch.query_start_loc, batch.idx_mapping,
            last, prefill, sampled, rejected, input_temp, input_seeds, table,
            table.stride(0), mask_token, block_size, max_tokens, max_len,
            INTERLEAVE=interleave, PAD=PAD_SLOT_ID, BLOCK=block,
        )  # fmt: skip

    return prepare
