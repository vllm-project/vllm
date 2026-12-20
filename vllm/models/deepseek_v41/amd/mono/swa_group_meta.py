# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The decode SWA metadata of every SWA group of a --monokernel decode step in
one launch (gfx942, gfx950).

`prelaunch_swa` writes all target groups ahead of the metadata builders, with the
same outputs as their `swa_decode_meta.launch`, and returns those builders; while
their `decode_meta_prelaunched` is set, `swa_decode_meta.build` skips that launch.
"""

from dataclasses import dataclass
from typing import Any

import torch

from vllm.model_executor.warmup.jit_warmup import WarmupChoices
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.metadata import _token_request

# One program holds the batch as a ROWS x WIDTH int32 tile in registers.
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
    # A token is valid when it has a KV slot; padded tokens have slot -1.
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
        # DSpark draft block, as ComputeDSparkNoncausalSWAIndicesKernel: the
        # window before the block plus the whole block.
        start = tl.maximum(prefix_len - window_size, 0)
        swa_len = tl.where(valid, seq_len - start, 0)
    else:
        # As _compute_swa_indices_and_lens_kernel without images, clamped to
        # the request's replay start.
        pos = prefix_len + rows - q_start
        start = tl.maximum(pos - (window_size - 1), 0)
        start = tl.maximum(start, tl.load(replay_start_ptr + req, mask=valid, other=0))
        swa_len = tl.where(valid, pos + 1 - start, 0)
    tl.store(lens_ptr + rows, swa_len, mask=in_batch)

    p = start[:, None] + cols[None, :]
    inside = (cols[None, :] < swa_len[:, None]) & (cols[None, :] < WIDTH)
    # inside is false for invalid rows, so a padded token's req is unused.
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

    # Ragged form as build_ragged_indices_from_dense: the non-negative entries
    # inside each row's length, in order.
    keep = inside & (slots >= 0)
    counts = tl.sum(keep.to(tl.int32), axis=1)
    ends = tl.cumsum(counts, axis=0)
    tl.store(indptr_ptr, 0)
    tl.store(indptr_ptr + 1 + rows, ends, mask=in_batch)
    rank = tl.cumsum(keep.to(tl.int32), axis=1) - 1
    tl.store(ragged_ptr + (ends - counts)[:, None] + rank, slots, mask=keep)

    # Zero the lengths past the batch, as DeepseekSparseSWAMetadataBuilder.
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
    """Program g writes the group of table row g (int64 fields: slot_mapping,
    is_valid, indices, indices_stride, lens, lens_size, ragged, indptr,
    block_table, block_table_stride, replay_start, window_size, block_size)."""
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
    """Write the decode metadata of several SWA groups (same index width) in
    one launch, as `launch` does for each."""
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
        **_launch_opts(width, num_tokens),
    )


def _launch_opts(width: int, num_tokens: int) -> dict[str, int]:
    return dict(
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
        ROWS=triton.next_power_of_2(num_tokens),
        TAIL=TAIL_BLOCK,
        FIELDS=FIELDS,
        num_warps=4,
    )


def _warmup_inputs(*, width: int) -> dict[str, Any]:
    # one step per ROWS that `prelaunch_swa` takes
    num_tokens: Any = WarmupChoices(1, 2, 4, 8, 16, GROUPS_MAX_ROWS)
    return dict(
        table=TritonWarmupTensor(torch.int64, shape=(2, FIELDS)),
        query_start_loc=TritonWarmupTensor(torch.int32),
        seq_lens=TritonWarmupTensor(torch.int32),
        num_reqs=1,
        num_tokens=num_tokens,
        width=width,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_decode_swa_meta_groups_kernel, warmup_inputs=_warmup_inputs
)
def launch_groups_warmup(
    table: Any,
    query_start_loc: Any,
    seq_lens: Any,
    num_reqs: int,
    num_tokens: int,
    width: int,
) -> DispatchSpec:
    """The kernel variants of `launch_groups`, for startup to compile: the
    capture does not make this launch, so a decode step would."""
    return (table.shape[0],), _launch_opts(width, num_tokens)


def prelaunch_swa(
    input_batch: Any,
    cudagraph_mode: Any,
    block_tables: tuple[torch.Tensor, ...],
    slot_mappings: torch.Tensor,
    attn_groups: list[list[Any]],
    ubatch_idx: int,
    model_specific_attn_metadata: Any | None,
) -> list[Any]:
    """Write every group's decode SWA metadata in one launch; return the
    groups' metadata builders (empty when the batch is not taken)."""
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
        return []
    full = cudagraph_mode == CUDAGraphMode.FULL
    num_reqs = input_batch.num_reqs_after_padding if full else input_batch.num_reqs
    max_query_len = int(input_batch.num_scheduled_tokens.max())
    groups, builders = [], []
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
            builders.append(builder)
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
        return builders
    return []
