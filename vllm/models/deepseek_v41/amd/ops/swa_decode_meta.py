# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode build of the DeepSeek V4.1 SWA metadata on ROCm in one or two launches.

DeepseekV41ROCMAiterSparseSWAMetadataBuilder.build runs once per SWA KV cache
group: 8 times a step for DeepSeek-V4.1-Flash at TP 4, plus 3 for the DSpark
draft's non-causal block after every target step. For a decode batch that
this file does not take, each build launches 8 small kernels: torch.ge for
is_valid_token, the zero fill of the unused decode_swa_lens,
_compute_swa_indices_and_lens_kernel (ComputeDSparkNoncausalSWAIndicesKernel
for the draft block), the ragged row count, torch.cumsum, the ragged
compaction and 2 copies into the CUDA graph buffers.

_decode_swa_meta_kernel writes the dense window indices and lengths,
is_valid_token, the zero lengths after the batch and each row's ragged entry
count; _decode_swa_ragged_kernel then writes the ragged indices and indptr
directly into the graph buffers, each program summing the counts of the rows
before its own. A batch of up to ONE_PROGRAM_ROWS rows takes one program that
does both. Neither writes the ragged entries past indptr[-1]:
_copy_ragged_to_graph_buffers copies them from an uninitialized tensor, and
the attention kernels read only up to indptr.

On gfx950, decode batches, causal or the draft block, use it; on gfx942 with
--monokernel (`ops.monokernel_cdna3_or_4()`), those of up to GFX942_MAX_ROWS
rows, in one program. Other batches take the rest of
DeepseekV41ROCMAiterSparseSWAMetadataBuilder.build.
tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py compares it with the
vLLM ops that it replaces.

`update` is the refresh that a draft records in its FULL graph. There it takes
a decode batch of any size on both: on gfx942 one program up to
GFX942_MAX_ROWS rows, and the two launches past them.
"""

import sys
from typing import Any

import torch

from vllm.model_executor.warmup.jit_warmup import WarmupChoices
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.models.deepseek_v41.amd.ops import monokernel_cdna3_or_4
from vllm.platforms.rocm import _ON_GFX950
from vllm.triton_utils import tl, triton

# One program per batch up to ONE_PROGRAM_ROWS rows, then TILE_ROWS rows per
# program and a second launch. MI355X, graph replay: one program 4.0-4.3 us at
# 5-6 rows, 5.0-5.7 us at 10-12, 6.6-8.1 us at 18-30; two launches 5.1-6.2 us
# at 6-1024 rows; the 8 launches 15.3-18.9 us.
ONE_PROGRAM_ROWS = 8
GFX942_MAX_ROWS = 32
TILE_ROWS = 2
NUM_WARPS = 2
TAIL_BLOCK = 1024
SCAN_BLOCK = 1024


def _max_rows() -> int:
    """Rows of the largest decode batch that this file builds (0: none)."""
    if _ON_GFX950:
        return sys.maxsize
    return GFX942_MAX_ROWS if monokernel_cdna3_or_4() else 0


@triton.jit(do_not_specialize=["num_tokens", "lens_size"])
def _decode_swa_meta_kernel(
    slot_mapping_ptr,
    is_valid_ptr,
    indices_ptr,
    indices_stride,
    lens_ptr,
    lens_size,
    counts_ptr,
    ragged_ptr,
    indptr_ptr,
    query_start_loc_ptr,
    seq_lens_ptr,
    token_to_req_ptr,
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
    ONE_PROGRAM: tl.constexpr,
):
    """Rows [ROWS * pid, ROWS * (pid + 1)): is_valid, the dense indices and
    lengths, and the number of ragged entries of each row in counts. With
    ONE_PROGRAM, the only program holds the whole batch and also writes the
    ragged form, as _decode_swa_ragged_kernel does."""
    pid = tl.program_id(0)
    rows = pid * ROWS + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    in_batch = rows < num_tokens
    # A token is valid when it has a KV slot. Padded tokens have slot -1.
    # The request index is loaded at the same time, and only the loads below
    # that use it wait for the slot.
    slot = tl.load(slot_mapping_ptr + rows, mask=in_batch, other=-1)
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
    keep = inside & (slots >= 0)
    counts = tl.sum(keep.to(tl.int32), axis=1)
    if ONE_PROGRAM:
        ends = tl.cumsum(counts, axis=0)
        tl.store(indptr_ptr, 0)
        tl.store(indptr_ptr + 1 + rows, ends, mask=in_batch)
        rank = tl.cumsum(keep.to(tl.int32), axis=1) - 1
        tl.store(ragged_ptr + (ends - counts)[:, None] + rank, slots, mask=keep)
    else:
        tl.store(counts_ptr + rows, counts, mask=in_batch)

    # Set the lengths of all rows after the batch to 0, as
    # DeepseekSparseSWAMetadataBuilder.build does.
    for i in range(num_tokens + pid * TAIL, lens_size, tl.num_programs(0) * TAIL):
        offs = i + tl.arange(0, TAIL)
        tl.store(lens_ptr + offs, 0, mask=offs < lens_size)


@triton.jit(do_not_specialize=["num_tokens"])
def _decode_swa_ragged_kernel(
    indices_ptr,
    indices_stride,
    lens_ptr,
    counts_ptr,
    ragged_ptr,
    indptr_ptr,
    num_tokens,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    SCAN: tl.constexpr,
):
    """The ragged form of rows [ROWS * pid, ROWS * (pid + 1)): in order, the
    entries of each row that are inside its length and not negative, as
    build_ragged_indices_from_dense keeps them. indptr[r + 1] is the number of
    entries kept in rows 0 to r."""
    pid = tl.program_id(0)
    row0 = pid * ROWS
    offset = 0
    for i in range(0, row0, SCAN):
        offs = i + tl.arange(0, SCAN)
        offset += tl.sum(tl.load(counts_ptr + offs, mask=offs < row0, other=0))
    rows = row0 + tl.arange(0, ROWS)
    cols = tl.arange(0, BLOCK)
    in_batch = rows < num_tokens
    counts = tl.load(counts_ptr + rows, mask=in_batch, other=0)
    ends = offset + tl.cumsum(counts, axis=0)
    if pid == 0:
        tl.store(indptr_ptr, 0)
    tl.store(indptr_ptr + 1 + rows, ends, mask=in_batch)

    lens = tl.load(lens_ptr + rows, mask=in_batch, other=0)
    inside = (cols[None, :] < lens[:, None]) & (cols[None, :] < WIDTH)
    slots = tl.load(
        indices_ptr + rows[:, None] * indices_stride + cols[None, :],
        mask=inside,
        other=-1,
    )
    keep = inside & (slots >= 0)
    rank = tl.cumsum(keep.to(tl.int32), axis=1) - 1
    tl.store(ragged_ptr + (ends - counts)[:, None] + rank, slots, mask=keep)


def launch(
    slot_mapping,
    is_valid,
    indices,
    lens,
    ragged,
    indptr,
    counts,
    query_start_loc,
    seq_lens,
    token_to_req,
    block_table,
    replay_start,
    num_tokens,
    window_size,
    block_size,
    noncausal=False,
):
    """Write is_valid[:num_tokens], indices[:num_tokens], all of lens, and
    the ragged form into ragged and indptr, in one launch up to
    ONE_PROGRAM_ROWS rows and two after them, with each row's ragged entry
    count in counts between the two. noncausal builds the DSpark draft
    block's rows, whose width is the index tensor's."""
    width = indices.shape[-1]
    grid, spec = _meta_spec(width, num_tokens, noncausal)
    _decode_swa_meta_kernel[grid](
        slot_mapping,
        is_valid,
        indices,
        indices.stride(0),
        lens,
        lens.shape[0],
        counts,
        ragged,
        indptr,
        query_start_loc,
        seq_lens,
        token_to_req,
        block_table,
        block_table.stride(0),
        replay_start,
        num_tokens,
        window_size,
        block_size,
        **spec,
    )
    if spec["ONE_PROGRAM"]:
        return
    _decode_swa_ragged_kernel[grid](
        indices,
        indices.stride(0),
        lens,
        counts,
        ragged,
        indptr,
        num_tokens,
        WIDTH=width,
        BLOCK=spec["BLOCK"],
        ROWS=TILE_ROWS,
        SCAN=SCAN_BLOCK,
        num_warps=NUM_WARPS,
    )


def _meta_spec(
    width: int, num_tokens: int, noncausal: bool
) -> tuple[tuple[int], dict[str, Any]]:
    """The grid of `_decode_swa_meta_kernel` for a batch and the kernel that
    the batch compiles."""
    one_program = num_tokens <= (ONE_PROGRAM_ROWS if _ON_GFX950 else GFX942_MAX_ROWS)
    rows = triton.next_power_of_2(num_tokens) if one_program else TILE_ROWS
    return (triton.cdiv(num_tokens, rows),), dict(
        WIDTH=width,
        BLOCK=triton.next_power_of_2(width),
        ROWS=rows,
        TAIL=TAIL_BLOCK,
        NONCAUSAL=noncausal,
        ONE_PROGRAM=one_program,
        num_warps=4 if one_program else NUM_WARPS,
    )


def _warmup_inputs(*, width: int, block_size: int) -> dict[str, Any]:
    num_tokens: Any = WarmupChoices(1, 2, 4, 8, 16, GFX942_MAX_ROWS)
    # a block table with rows a multiple of 16 blocks long compiles apart
    block_table_cols: Any = WarmupChoices(16, 17)
    int32 = TritonWarmupTensor(torch.int32)
    return dict(
        slot_mapping=TritonWarmupTensor(torch.int64),
        is_valid=TritonWarmupTensor(torch.bool),
        indices=TritonWarmupTensor(torch.int32, shape=(1, 1, width)),
        lens=int32,
        counts=int32,
        ragged=int32,
        indptr=int32,
        query_start_loc=int32,
        seq_lens=int32,
        token_to_req=int32,
        block_table=TritonWarmupTensor(torch.int32, shape=(1, block_table_cols)),
        replay_start=int32,
        num_tokens=num_tokens,
        window_size=width,
        block_size=block_size,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_decode_swa_meta_kernel, warmup_inputs=_warmup_inputs
)
def launch_warmup(
    slot_mapping: Any,
    is_valid: Any,
    indices: Any,
    lens: Any,
    counts: Any,
    ragged: Any,
    indptr: Any,
    query_start_loc: Any,
    seq_lens: Any,
    token_to_req: Any,
    block_table: Any,
    replay_start: Any,
    num_tokens: int,
    window_size: int,
    block_size: int,
) -> DispatchSpec:
    """The causal kernels of `launch`, for startup to compile: with the mono
    step glue no startup step makes `launch` for every row count, and the
    decoder replay batch of a prefill step still does."""
    grid, spec = _meta_spec(indices.shape[-1], num_tokens, False)
    return grid, dict(lens_size=lens.shape[0], **spec)


def build(builder, common_prefix_len, cam, fast_build, replay_start, metadata_cls):
    """Return the ROCm SWA metadata of a decode batch, causal or the DSpark
    draft block, built by launch, or None when the batch needs the rest of
    DeepseekV41ROCMAiterSparseSWAMetadataBuilder.build."""
    max_rows = _max_rows()
    if max_rows == 0:
        return None
    from vllm.v1.attention.backends.mla import sparse_swa
    from vllm.v1.attention.backends.utils import split_decodes_and_prefills

    noncausal = not cam.causal
    if noncausal and not builder.is_dspark:
        return None
    num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
        split_decodes_and_prefills(cam, decode_threshold=builder.decode_threshold)
    )
    slot_mapping = cam.slot_mapping
    if (
        num_prefill_tokens > 0
        or not 0 < num_decode_tokens <= max_rows
        or slot_mapping.shape[0] != num_decode_tokens
    ):
        return None
    if noncausal:
        # The DSpark draft block's rows have their own wider buffer, which
        # DeepseekSparseSWAMetadataBuilder.build creates the same way on its
        # first non-causal batch.
        width = builder.noncausal_index_width
        if builder.decode_swa_indices_noncausal is None:
            builder.decode_swa_indices_noncausal = torch.zeros(
                builder._max_tokens,
                1,
                width,
                dtype=torch.int32,
                device=builder.device,
            )
        indices = builder.decode_swa_indices_noncausal
    else:
        width = builder.window_size
        indices = builder.decode_swa_indices
    if indices.shape[-1] != width:
        return None

    token_to_req = cam.token_to_req_indices(builder.token_to_req_indices)
    is_valid_token = builder.is_valid_token[:num_decode_tokens]
    if replay_start is None:
        replay_start = builder.no_replay_start
    if noncausal or not builder.decode_meta_prelaunched:
        launch(
            slot_mapping,
            is_valid_token,
            indices,
            builder.decode_swa_lens,
            builder.decode_swa_ragged_indices_buffer,
            builder.decode_swa_ragged_indptr_buffer,
            builder.decode_swa_ragged_counts_buffer,
            cam.query_start_loc,
            cam.seq_lens,
            token_to_req,
            cam.block_table_tensor,
            replay_start,
            num_decode_tokens,
            builder.window_size,
            builder.block_size,
            noncausal=noncausal,
        )

    # These are the fields DeepseekSparseSWAMetadataBuilder.build returns for
    # a batch without prefill tokens, and the ragged views
    # _copy_ragged_to_graph_buffers returns.
    tile_sched = builder.build_tile_scheduler(num_decode_tokens)
    base = sparse_swa.DeepseekSparseSWAMetadata(
        seq_lens=cam.seq_lens,
        query_start_loc=cam.query_start_loc,
        query_start_loc_cpu=cam.query_start_loc_cpu,
        block_table=cam.block_table_tensor,
        slot_mapping=slot_mapping,
        is_valid_token=is_valid_token,
        token_to_req_indices=token_to_req,
        decode_swa_indices=indices[:num_decode_tokens],
        decode_swa_lens=builder.decode_swa_lens[:num_decode_tokens],
        decode_swa_width=width,
        prefill_swa_indices=None,
        prefill_swa_lens=None,
        prefill_left_visible=None,
        prefill_right_visible=None,
        replay_start=replay_start,
        block_size=builder.block_size,
        num_decodes=num_decodes,
        num_prefills=num_prefills,
        num_decode_tokens=num_decode_tokens,
        num_prefill_tokens=num_prefill_tokens,
        max_decode_query_len=min(cam.max_query_len, builder.decode_threshold),
        tile_sched_swaonly=tile_sched[sparse_swa._LAYER_TYPE_SWAONLY],
        tile_sched_c4a=tile_sched[sparse_swa._LAYER_TYPE_C4A],
        tile_sched_c128a=tile_sched[sparse_swa._LAYER_TYPE_C128A],
        tile_sched_c1a=tile_sched[sparse_swa._LAYER_TYPE_C1A],
        tile_sched_c2a=tile_sched[sparse_swa._LAYER_TYPE_C2A],
        **builder._build_deepseek_v4_metadata(
            num_decodes,
            num_prefills,
            cam.seq_lens,
            cam.seq_lens_cpu_upper_bound,
            cam.query_start_loc,
            cam.query_start_loc_cpu,
            replay_start,
        ),
    )
    out = metadata_cls(
        **vars(base),
        decode_swa_ragged_indices=builder.decode_swa_ragged_indices_buffer[
            : max(num_decode_tokens * width, 1)
        ],
        decode_swa_ragged_indptr=builder.decode_swa_ragged_indptr_buffer[
            : num_decode_tokens + 1
        ],
        prefill_swa_ragged_indices=None,
        prefill_swa_ragged_indptr=None,
    )
    return out


def update(builder, metadata) -> None:
    """Refresh in place the decode metadata that build made, as
    DeepseekSparseSWAMetadataBuilder.update_draft_decode_metadata does, and
    its ragged form."""
    num_tokens = metadata.num_decode_tokens
    if num_tokens == 0:
        return
    from vllm.v1.attention.backends.mla import sparse_swa
    from vllm.v1.attention.ops.metadata import compute_token_to_req_indices

    noncausal = builder.decode_swa_indices_noncausal
    compute_token_to_req_indices(
        metadata.query_start_loc, metadata.token_to_req_indices, num_tokens, num_tokens
    )
    launch(
        metadata.slot_mapping,
        metadata.is_valid_token,
        metadata.decode_swa_indices,
        builder.decode_swa_lens,
        builder.decode_swa_ragged_indices_buffer,
        builder.decode_swa_ragged_indptr_buffer,
        builder.decode_swa_ragged_counts_buffer,
        metadata.query_start_loc,
        metadata.seq_lens,
        metadata.token_to_req_indices,
        metadata.block_table,
        metadata.replay_start,
        num_tokens,
        builder.window_size,
        builder.block_size,
        noncausal=noncausal is not None
        and metadata.decode_swa_indices.data_ptr() == noncausal.data_ptr(),
    )
    tile_sched = builder.build_tile_scheduler(num_tokens)
    metadata.tile_sched_swaonly = tile_sched[sparse_swa._LAYER_TYPE_SWAONLY]
    metadata.tile_sched_c4a = tile_sched[sparse_swa._LAYER_TYPE_C4A]
    metadata.tile_sched_c128a = tile_sched[sparse_swa._LAYER_TYPE_C128A]
    metadata.tile_sched_c1a = tile_sched[sparse_swa._LAYER_TYPE_C1A]
    metadata.tile_sched_c2a = tile_sched[sparse_swa._LAYER_TYPE_C2A]
    metadata.flashinfer_sparse_index_cache.clear()
