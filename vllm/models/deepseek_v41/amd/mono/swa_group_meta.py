# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The decode SWA metadata of every SWA group of a --monokernel decode step in
one launch (gfx950).

`DeepseekV41ROCMAiterSparseSWAMetadataBuilder.build` writes the decode metadata
of one SWA KV cache group at a time (4 groups a step, 3 more for the DSpark
draft's block). `prelaunch_swa` writes the metadata of all the target's groups
with one launch ahead of the builders, from `DeepseekV41RocmModelState`'s
`_build_attn_metadata`; while the builders then run, `skip_builders_launch`
makes their own `swa_decode_meta.launch` of an already written group return, so
`ops/swa_decode_meta.py` is used as it is. Every output is that of the builders'
launch: the engine cases of `tests/models/test_dsv41_mono_layers.py` run it on
the --monokernel side and compare every decoder layer's outputs with the
builders' metadata on the other side.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.metadata import _token_request

# One program holds all rows of the batch in registers, as a ROWS x WIDTH tile
# of int32. 32 rows of a 128 wide window are 16 values per thread.
GROUPS_MAX_ROWS = 32
TAIL_BLOCK = 1024


@triton.jit
def _decode_swa_meta_body(
    slot_mapping_ptr,
    is_valid_ptr,
    indices_ptr,
    indices_stride,
    lens_ptr,
    lens_size,
    ragged_ptr,
    indptr_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_ptr,
    num_reqs,
    block_table_ptr,
    block_table_stride,
    replay_start_ptr,
    num_tokens,
    window_size,
    block_size,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    TAIL: tl.constexpr,
    NONCAUSAL: tl.constexpr,
    SEARCH_REQ: tl.constexpr,
):
    rows = tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    in_batch = rows < num_tokens
    # A token is valid when it has a KV slot. Padded tokens have slot -1.
    # The request index is loaded at the same time, and only the loads below
    # that use it wait for the slot.
    slot = tl.load(slot_mapping_ptr + rows, mask=in_batch, other=-1)
    if SEARCH_REQ:
        # The request of each token, as `compute_token_to_req_indices` finds it.
        req = tl.where(in_batch, _token_request(query_start_loc_ptr, rows, num_reqs), 0)
    else:
        req = tl.load(token_to_req_ptr + rows, mask=in_batch, other=0)
    valid = in_batch & (slot >= 0)
    tl.store(is_valid_ptr + rows, valid, mask=in_batch)

    q_start = tl.load(query_start_loc_ptr + req, mask=valid, other=0)
    q_end = tl.load(query_start_loc_ptr + req + 1, mask=valid, other=0)
    seq_len = tl.load(seq_lens_ptr + req, mask=valid, other=0)
    prefix_len = seq_len - (q_end - q_start)
    if NONCAUSAL:
        # The DSpark draft block, as ComputeDSparkNoncausalSWAIndicesKernel
        # builds it: every token of the block sees the window_size positions
        # before the block and the whole block, including later tokens.
        start = tl.maximum(prefix_len - window_size, 0)
        swa_len = tl.where(valid, seq_len - start, 0)
    else:
        # The same window as _compute_swa_indices_and_lens_kernel without
        # images: the last window_size positions up to the token, but not
        # below the request's replay start.
        pos = prefix_len + rows - q_start
        start = tl.maximum(pos - (window_size - 1), 0)
        start = tl.maximum(start, tl.load(replay_start_ptr + req, mask=valid, other=0))
        swa_len = tl.where(valid, pos + 1 - start, 0)
    tl.store(lens_ptr + rows, swa_len, mask=in_batch)

    p = start[:, None] + cols[None, :]
    inside = (cols[None, :] < swa_len[:, None]) & (cols[None, :] < WIDTH)
    # inside is false in every row that is not valid, so the request index of
    # a padded token is never used for an address.
    block = tl.load(
        block_table_ptr + req[:, None] * block_table_stride + p // block_size,
        mask=inside,
        other=0,
    )
    slots = tl.where(inside, block * block_size + p % block_size, -1)
    tl.store(
        indices_ptr + rows[:, None] * indices_stride + cols[None, :],
        slots,
        mask=in_batch[:, None] & (cols[None, :] < WIDTH),
    )

    # The ragged form keeps, in order, the entries of each row that are inside
    # its length and not negative, as build_ragged_indices_from_dense does.
    # indptr[r + 1] is the number of entries kept in rows 0 to r.
    keep = inside & (slots >= 0)
    counts = tl.sum(keep.to(tl.int32), axis=1)
    ends = tl.cumsum(counts, axis=0)
    tl.store(indptr_ptr, 0)
    tl.store(indptr_ptr + 1 + rows, ends, mask=in_batch)
    rank = tl.cumsum(keep.to(tl.int32), axis=1) - 1
    tl.store(ragged_ptr + (ends - counts)[:, None] + rank, slots, mask=keep)

    # Set the lengths of all rows after the batch to 0, as
    # DeepseekSparseSWAMetadataBuilder.build does.
    for i in range(num_tokens, lens_size, TAIL):
        offs = i + tl.arange(0, TAIL)
        tl.store(lens_ptr + offs, 0, mask=offs < lens_size)


_tables: dict[tuple, torch.Tensor] = {}

# Fields of a group's row in the table of `_decode_swa_meta_groups_kernel`.
FIELDS = 13


@triton.jit(do_not_specialize=["num_tokens", "num_reqs"])
def _decode_swa_meta_groups_kernel(
    table_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    num_reqs,
    num_tokens,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    TAIL: tl.constexpr,
    FIELDS: tl.constexpr,
):
    """The decode metadata of the SWA groups of a step, program g for
    the row g of the table of int64 fields: slot_mapping, is_valid, indices,
    indices_stride, lens, lens_size, ragged, indptr, block_table,
    block_table_stride, replay_start, window_size, block_size."""
    row = table_ptr + tl.program_id(0) * FIELDS
    _decode_swa_meta_body(
        tl.load(row).to(tl.pointer_type(tl.int64)),
        tl.load(row + 1).to(tl.pointer_type(tl.int1)),
        tl.load(row + 2).to(tl.pointer_type(tl.int32)),
        tl.load(row + 3),
        tl.load(row + 4).to(tl.pointer_type(tl.int32)),
        tl.load(row + 5),
        tl.load(row + 6).to(tl.pointer_type(tl.int32)),
        tl.load(row + 7).to(tl.pointer_type(tl.int32)),
        query_start_loc_ptr,
        seq_lens_ptr,
        query_start_loc_ptr,
        num_reqs,
        tl.load(row + 8).to(tl.pointer_type(tl.int32)),
        tl.load(row + 9),
        tl.load(row + 10).to(tl.pointer_type(tl.int32)),
        num_tokens,
        tl.load(row + 11),
        tl.load(row + 12),
        WIDTH,
        BLOCK,
        ROWS,
        TAIL,
        False,
        True,
    )


@dataclass
class SwaGroup:
    """The tensors of one SWA group's decode metadata."""

    slot_mapping: torch.Tensor
    block_table: torch.Tensor
    replay_start: torch.Tensor
    is_valid: torch.Tensor
    indices: torch.Tensor
    lens: torch.Tensor
    ragged: torch.Tensor
    indptr: torch.Tensor
    window_size: int
    block_size: int


def launch_groups(groups, query_start_loc, seq_lens, num_tokens):
    """Write the decode metadata of several SWA groups in one launch, as
    `launch` does for each of them. All groups have the same index width. The
    request of each token is found from query_start_loc, as
    `compute_token_to_req_indices` does."""
    width = groups[0].indices.shape[-1]
    rows = tuple(
        (
            g.slot_mapping.data_ptr(),
            g.is_valid.data_ptr(),
            g.indices.data_ptr(),
            g.indices.stride(0),
            g.lens.data_ptr(),
            g.lens.shape[0],
            g.ragged.data_ptr(),
            g.indptr.data_ptr(),
            g.block_table.data_ptr(),
            g.block_table.stride(0),
            g.replay_start.data_ptr(),
            g.window_size,
            g.block_size,
        )
        for g in groups
    )
    table = _tables.get(rows)
    if table is None:
        table = torch.tensor(rows, dtype=torch.int64, device=query_start_loc.device)
        _tables[rows] = table
    _decode_swa_meta_groups_kernel[(len(groups),)](
        table,
        query_start_loc,
        seq_lens,
        query_start_loc.shape[0] - 1,
        num_tokens,
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
        ROWS=triton.next_power_of_2(num_tokens),
        TAIL=TAIL_BLOCK,
        FIELDS=FIELDS,
        num_warps=4,
    )


def prelaunch_swa(
    input_batch: Any,
    cudagraph_mode: Any,
    block_tables: tuple[torch.Tensor, ...],
    slot_mappings: torch.Tensor,
    attn_groups: list[list[Any]],
    ubatch_idx: int,
    model_specific_attn_metadata: Any | None,
) -> set[int]:
    """Write the decode SWA metadata of every group of a decode batch in one
    launch ahead of the builders; the index buffers (`data_ptr`) of the groups
    written, for `skip_builders_launch` (empty when the batch is not taken)."""
    from vllm.config.compilation import CUDAGraphMode
    from vllm.models.deepseek_v41.amd.rocm import (
        DeepseekV41ROCMAiterSparseSWAMetadataBuilder,
    )
    from vllm.v1.worker.gpu.attn_utils import groups_with_metadata_builders

    num_tokens = input_batch.num_tokens
    if (
        input_batch.has_prefill
        or num_tokens != input_batch.num_tokens_after_padding
        or not 0 < num_tokens <= GROUPS_MAX_ROWS
    ):
        return set()
    full = cudagraph_mode == CUDAGraphMode.FULL
    num_reqs = input_batch.num_reqs_after_padding if full else input_batch.num_reqs
    max_query_len = int(input_batch.num_scheduled_tokens.max())
    groups = []
    for i, kv_groups in enumerate(attn_groups):
        for group in groups_with_metadata_builders(kv_groups):
            builder = group.get_metadata_builder(ubatch_idx)
            if (
                type(builder) is not DeepseekV41ROCMAiterSparseSWAMetadataBuilder
                or max_query_len > builder.decode_threshold
                or builder.decode_swa_indices.shape[-1] != builder.window_size
            ):
                continue
            extra = (
                model_specific_attn_metadata.get_extra_attn_kwargs(builder, num_reqs)
                if model_specific_attn_metadata is not None
                else {}
            )
            groups.append(
                SwaGroup(
                    slot_mapping=slot_mappings[i],
                    block_table=block_tables[i],
                    replay_start=extra.get("replay_start", builder.no_replay_start),
                    is_valid=builder.is_valid_token,
                    indices=builder.decode_swa_indices,
                    lens=builder.decode_swa_lens,
                    ragged=builder.decode_swa_ragged_indices_buffer,
                    indptr=builder.decode_swa_ragged_indptr_buffer,
                    window_size=builder.window_size,
                    block_size=builder.block_size,
                )
            )
    if len(groups) > 1 and all(
        g.window_size == groups[0].window_size
        and g.indices.shape == groups[0].indices.shape
        for g in groups
    ):
        launch_groups(
            groups,
            input_batch.query_start_loc[: num_reqs + 1],
            input_batch.seq_lens,
            num_tokens,
        )
        return {g.indices.data_ptr() for g in groups}
    return set()


@contextmanager
def skip_builders_launch(written: set[int]):
    """While the builders run: `swa_decode_meta.launch` returns at once for a
    group whose index buffer (`data_ptr`) is in `written`."""
    from vllm.models.deepseek_v41.amd.ops import swa_decode_meta

    original = swa_decode_meta.launch

    def launch(slot_mapping, is_valid, indices, *args, **kwargs):
        if indices.data_ptr() in written:
            return None
        return original(slot_mapping, is_valid, indices, *args, **kwargs)

    swa_decode_meta.launch = launch
    try:
        yield
    finally:
        swa_decode_meta.launch = original
