# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`prepare_dflash_inputs` for all draft KV cache groups in one launch (gfx950).

The DSpark draft has three KV cache groups, and `DFlashSpeculator.propose`
launches `_prepare_dflash_inputs_kernel` once for each. The launches write the
same shared outputs (input ids, positions, sampling rows, query start, sequence
lengths, padding) and differ in the group's query and context slot mappings,
which depend on its block table and block sizes. Grid z is the group here. It
reads those from an int64 table and calls the stock kernel, so the arithmetic is
the same; every program of the grid writes the shared outputs with the same
values, as the sequential launches did.
"""

from typing import Any

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    _NUM_PAD_PROGRAMS,
    _prepare_dflash_inputs_kernel,
    resolve_query_kv_layout,
)

_tables: dict[tuple, torch.Tensor] = {}

# Fields of a group's row in the table of `_prepare_dflash_inputs_groups_kernel`.
FIELDS = tl.constexpr(6)

BLOCK_SIZE = 128


@triton.jit(do_not_specialize=["num_reqs"])
def _prepare_dflash_inputs_groups_kernel(
    table_ptr,
    out_input_ids_ptr,
    out_query_positions_ptr,
    out_is_padding_ptr,
    out_query_start_loc_ptr,
    out_seq_lens_ptr,
    out_context_positions_ptr,
    out_sample_indices_ptr,
    out_sample_pos_ptr,
    out_sample_idx_mapping_ptr,
    out_temperature_ptr,
    out_seeds_ptr,
    target_positions_ptr,
    target_query_start_loc_ptr,
    idx_mapping_ptr,
    last_sampled_ptr,
    next_prefill_tokens_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    temperature_ptr,
    seeds_ptr,
    parallel_drafting_token_id,
    num_query_per_req,
    num_query_kv_per_req,
    num_speculative_steps,
    max_num_reqs,
    max_num_tokens,
    max_model_len,
    cp_rank,
    num_reqs,
    SAMPLE_FROM_ANCHOR: tl.constexpr,
    REJECTION_MEMORY: tl.constexpr,
    PAD_SLOT_ID: tl.constexpr,
    CP_SIZE: tl.constexpr,
    CP_INTERLEAVE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NUM_PAD_PROGRAMS: tl.constexpr,
):
    """Program z of the grid runs the stock kernel for the group of table row z
    (int64 fields: query slot mapping, context slot mapping, block table, its
    row stride, block size, block stride)."""
    row = table_ptr + tl.program_id(2) * FIELDS
    _prepare_dflash_inputs_kernel(
        out_input_ids_ptr,
        out_query_positions_ptr,
        out_is_padding_ptr,
        out_query_start_loc_ptr,
        out_seq_lens_ptr,
        tl.load(row).to(tl.pointer_type(tl.int64)),
        out_context_positions_ptr,
        tl.load(row + 1).to(tl.pointer_type(tl.int64)),
        out_sample_indices_ptr,
        out_sample_pos_ptr,
        out_sample_idx_mapping_ptr,
        out_temperature_ptr,
        out_seeds_ptr,
        target_positions_ptr,
        target_query_start_loc_ptr,
        idx_mapping_ptr,
        last_sampled_ptr,
        next_prefill_tokens_ptr,
        num_sampled_ptr,
        num_rejected_ptr,
        temperature_ptr,
        seeds_ptr,
        tl.load(row + 2).to(tl.pointer_type(tl.int32)),
        tl.load(row + 3),
        parallel_drafting_token_id,
        tl.load(row + 4),
        tl.load(row + 5),
        num_query_per_req,
        num_query_kv_per_req,
        num_speculative_steps,
        max_num_reqs,
        max_num_tokens,
        max_model_len,
        cp_rank,
        num_reqs,
        SAMPLE_FROM_ANCHOR=SAMPLE_FROM_ANCHOR,
        REJECTION_MEMORY=REJECTION_MEMORY,
        PAD_SLOT_ID=PAD_SLOT_ID,
        CP_SIZE=CP_SIZE,
        CP_INTERLEAVE=CP_INTERLEAVE,
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_PAD_PROGRAMS=NUM_PAD_PROGRAMS,
    )


def prepare_groups(shared: dict[str, Any], groups: list[dict[str, Any]]) -> bool:
    """`prepare_dflash_inputs(**shared, **group)` for each group in one launch.

    `shared` holds the arguments that the groups have in common and `groups`
    the query_slot_mapping, context_slot_mapping, block_table, block_size and
    block_stride of each. False, with nothing launched, when a group's tensors
    are not the layout that the kernel table reads."""
    if len(groups) < 2 or any(
        g["block_table"].dtype != torch.int32
        or g["block_table"].stride(1) != 1
        or g["query_slot_mapping"].dtype != torch.int64
        or not g["query_slot_mapping"].is_contiguous()
        or g["context_slot_mapping"].dtype != torch.int64
        or not g["context_slot_mapping"].is_contiguous()
        for g in groups
    ):
        return False
    buffers = shared["input_buffers"]
    batch = shared["input_batch"]
    num_reqs = shared["num_reqs_override"]
    if num_reqs is None:
        num_reqs = batch.num_reqs
    assert 0 < num_reqs <= batch.num_reqs
    rejection_memory = bool(shared.get("rejection_memory", False))
    num_query_kv_per_req = resolve_query_kv_layout(
        shared["num_query_per_req"],
        shared.get("num_query_kv_per_req"),
        rejection_memory,
    )
    # Cover the longest possible per-request span (context + query).
    max_target_query_len = int(batch.num_scheduled_tokens[:num_reqs].max())
    num_blocks = triton.cdiv(
        max_target_query_len + shared["num_query_per_req"], BLOCK_SIZE
    )
    rows = tuple(
        (
            g["query_slot_mapping"].data_ptr(),
            g["context_slot_mapping"].data_ptr(),
            g["block_table"].data_ptr(),
            g["block_table"].stride(0),
            int(g["block_size"]),
            int(g["block_stride"]),
        )
        for g in groups
    )
    table = _tables.get(rows)
    if table is None:
        table = torch.tensor(rows, dtype=torch.int64, device=buffers.input_ids.device)
        _tables[rows] = table
    _prepare_dflash_inputs_groups_kernel[
        (num_reqs + _NUM_PAD_PROGRAMS, num_blocks, len(groups))
    ](
        table,
        buffers.input_ids,
        buffers.positions,
        buffers.is_padding,
        buffers.query_start_loc,
        buffers.seq_lens,
        shared["context_positions"],
        shared["sample_indices"],
        shared["sample_pos"],
        shared["sample_idx_mapping"],
        shared["temperature"],
        shared["seeds"],
        batch.positions,
        batch.query_start_loc,
        batch.idx_mapping,
        shared["last_sampled"],
        shared["next_prefill_tokens"],
        shared["num_sampled"],
        shared["num_rejected"],
        shared["input_temperature"],
        shared["input_seeds"],
        shared["parallel_drafting_token_id"],
        shared["num_query_per_req"],
        num_query_kv_per_req,
        shared["num_speculative_steps"],
        shared["max_num_reqs"],
        shared["max_num_tokens"],
        shared["max_model_len"],
        shared["cp_rank"],
        num_reqs,
        SAMPLE_FROM_ANCHOR=shared["sample_from_anchor"],
        REJECTION_MEMORY=rejection_memory,
        PAD_SLOT_ID=PAD_SLOT_ID,
        CP_SIZE=shared["cp_size"],
        CP_INTERLEAVE=shared["cp_interleave"],
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_PAD_PROGRAMS=_NUM_PAD_PROGRAMS,
    )
    return True
