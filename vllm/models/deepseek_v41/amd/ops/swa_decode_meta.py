# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode prepare of the DeepSeek V4.1 SWA state on ROCm in one or two launches.

DeepseekV41ROCMAiterSparseSWABackend.prepare runs once per SWA KV cache
group: 8 times a step for DeepSeek-V4.1-Flash at TP 4, plus 3 for the DSpark
draft's non-causal block after every target step. For a decode batch that
this file does not take, each prepare launches 8 small kernels: torch.ge for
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
DeepseekV41ROCMAiterSparseSWABackend.prepare.
tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py compares it with the
vLLM ops that it replaces.
"""

import sys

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
    # DeepseekSparseSWABackend.prepare does.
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
    block = triton.next_power_of_2(width)
    one_program = num_tokens <= (ONE_PROGRAM_ROWS if _ON_GFX950 else GFX942_MAX_ROWS)
    rows = triton.next_power_of_2(num_tokens) if one_program else TILE_ROWS
    grid = (triton.cdiv(num_tokens, rows),)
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
        WIDTH=width,
        BLOCK=block,
        ROWS=rows,
        TAIL=TAIL_BLOCK,
        NONCAUSAL=noncausal,
        ONE_PROGRAM=one_program,
        num_warps=4 if one_program else NUM_WARPS,
    )
    if one_program:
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
        BLOCK=block,
        ROWS=TILE_ROWS,
        SCAN=SCAN_BLOCK,
        num_warps=NUM_WARPS,
    )


def prepare(backend, cam, replay_start) -> bool:
    """Prepare the ROCm SWA state of a decode batch, causal or the DSpark
    draft block, by launch; False when the batch needs the rest of
    DeepseekV41ROCMAiterSparseSWABackend.prepare."""
    max_rows = _max_rows()
    if max_rows == 0:
        return False
    from vllm.v1.attention.backends.utils import split_decodes_and_prefills

    noncausal = not cam.causal
    if noncausal and not backend.is_dspark:
        return False
    num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
        split_decodes_and_prefills(cam, decode_threshold=backend.decode_threshold)
    )
    slot_mapping = cam.slot_mapping
    if (
        num_prefill_tokens > 0
        or not 0 < num_decode_tokens <= max_rows
        or slot_mapping.shape[0] != num_decode_tokens
    ):
        return False
    if noncausal:
        # The DSpark draft block's rows have their own wider buffer.
        width = backend.noncausal_index_width
        indices = backend._decode_swa_indices_noncausal_buf
    else:
        width = backend.window_size
        indices = backend._decode_swa_indices_buf
    if indices.shape[-1] != width:
        return False

    token_to_req = cam.token_to_req_indices(backend._token_to_req_indices_buf)
    is_valid_token = backend._is_valid_token_buf[:num_decode_tokens]
    if replay_start is None:
        replay_start = backend.no_replay_start
    if noncausal or not backend.decode_meta_prelaunched:
        launch(
            slot_mapping,
            is_valid_token,
            indices,
            backend._decode_swa_lens_buf,
            backend.decode_swa_ragged_indices_buffer,
            backend.decode_swa_ragged_indptr_buffer,
            backend.decode_swa_ragged_counts_buffer,
            cam.query_start_loc,
            cam.seq_lens,
            token_to_req,
            cam.block_table_tensor,
            replay_start,
            num_decode_tokens,
            backend.window_size,
            backend.block_size,
            noncausal=noncausal,
        )

    # The state DeepseekSparseSWABackend.prepare sets for a batch without
    # prefill tokens, and the ragged views _copy_ragged_to_graph_buffers
    # returns.
    backend.seq_lens = cam.seq_lens
    backend.query_start_loc = cam.query_start_loc
    backend.query_start_loc_cpu = cam.query_start_loc_cpu
    backend.block_table = cam.block_table_tensor
    backend.slot_mapping = slot_mapping
    backend.cache_slot_mapping = None
    backend.cache_positions = None
    backend.is_valid_token = is_valid_token
    backend.token_to_req_indices = token_to_req
    backend.decode_swa_indices = indices[:num_decode_tokens]
    backend.decode_swa_lens = backend._decode_swa_lens_buf[:num_decode_tokens]
    backend.decode_swa_width = width
    backend.prefill_swa_indices = None
    backend.prefill_swa_lens = None
    backend.prefill_left_visible = None
    backend.prefill_right_visible = None
    backend.replay_start = replay_start
    backend.num_decodes = num_decodes
    backend.num_prefills = num_prefills
    backend.num_decode_tokens = num_decode_tokens
    backend.num_prefill_tokens = num_prefill_tokens
    backend.max_decode_query_len = min(cam.max_query_len, backend.decode_threshold)
    backend.flashinfer_decode_topk_lens = None
    backend.flashinfer_decode_seq_lens = None
    backend.flashinfer_sparse_index_cache = {}
    backend._prepare_prefill(cam, num_decodes, num_prefills, replay_start)
    backend._set_tile_schedulers(num_decode_tokens)
    backend.decode_swa_ragged_indices = backend.decode_swa_ragged_indices_buffer[
        : max(num_decode_tokens * width, 1)
    ]
    backend.decode_swa_ragged_indptr = backend.decode_swa_ragged_indptr_buffer[
        : num_decode_tokens + 1
    ]
    backend.prefill_swa_ragged_indices = None
    backend.prefill_swa_ragged_indptr = None
    return True


def update(backend) -> None:
    """Refresh in place, on gfx950, the decode state that prepare made, as
    DeepseekSparseSWABackend.update_draft_decode does, and its ragged form."""
    num_tokens = backend.num_decode_tokens
    if num_tokens == 0:
        return
    from vllm.v1.attention.ops.metadata import compute_token_to_req_indices

    noncausal = backend._decode_swa_indices_noncausal_buf
    compute_token_to_req_indices(
        backend.query_start_loc, backend.token_to_req_indices, num_tokens, num_tokens
    )
    launch(
        backend.slot_mapping,
        backend.is_valid_token,
        backend.decode_swa_indices,
        backend._decode_swa_lens_buf,
        backend.decode_swa_ragged_indices_buffer,
        backend.decode_swa_ragged_indptr_buffer,
        backend.decode_swa_ragged_counts_buffer,
        backend.query_start_loc,
        backend.seq_lens,
        backend.token_to_req_indices,
        backend.block_table,
        backend.replay_start,
        num_tokens,
        backend.window_size,
        backend.block_size,
        noncausal=noncausal is not None
        and backend.decode_swa_indices.data_ptr() == noncausal.data_ptr(),
    )
    backend._set_tile_schedulers(num_tokens)
    backend.flashinfer_sparse_index_cache.clear()
