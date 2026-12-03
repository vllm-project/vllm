# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-launch decode prepare of the DeepSeek V4.1 SWA state on ROCm.

DeepseekV41ROCMAiterSparseSWABackend.prepare runs once per SWA KV cache
group, which is 8 times a step for DeepSeek-V4.1-Flash at TP 4. For a decode
batch that this file does not take, each prepare launches 8 small kernels:
torch.ge for is_valid_token, the zero fill of the unused decode_swa_lens,
_compute_swa_indices_and_lens_kernel, the ragged row count, torch.cumsum, the
ragged compaction and 2 copies into the CUDA graph buffers. On MI325X each
took about 4.2 us, so at 128k context the 8 prepares held the GPU for 281 us of
every step before the decode graph could start.

_decode_swa_meta_kernel writes the same tensors with one program: the dense
window indices and lengths, is_valid_token, the zero lengths after the batch,
and the ragged indices and indptr directly into the graph buffers. It does not
write the ragged entries past indptr[-1]. _copy_ragged_to_graph_buffers copies
them from an uninitialized tensor, and the attention kernels read only up to
indptr.

The DSpark draft's 3 layers build their non-causal block the same way, with
ComputeDSparkNoncausalSWAIndicesKernel in place of the window kernel. That
is 3 more prepares of 8 launches after every target step.

On gfx942 and gfx950 with --monokernel
(`ops.monokernel_cdna3_or_4()`), decode batches of up to MAX_ROWS rows,
causal or the draft block, use it. Other batches take the rest of
DeepseekV41ROCMAiterSparseSWABackend.prepare.
tests/kernels/models/amd/test_dsv41_gfx942_decode_meta.py compares it with the vLLM ops
that it replaces.
"""

from vllm.models.deepseek_v41.amd.ops import monokernel_cdna3_or_4
from vllm.triton_utils import tl, triton

# One program holds all rows of the batch in registers, as a ROWS x WIDTH
# tile of int32. 32 rows of a 128 wide window are 16 values per thread.
MAX_ROWS = 32
TAIL_BLOCK = 1024


@triton.jit(do_not_specialize=["num_tokens", "lens_size"])
def _decode_swa_meta_kernel(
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
):
    rows = tl.arange(0, ROWS)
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
    # DeepseekSparseSWABackend.prepare does.
    for i in range(num_tokens, lens_size, TAIL):
        offs = i + tl.arange(0, TAIL)
        tl.store(lens_ptr + offs, 0, mask=offs < lens_size)


def launch(
    slot_mapping,
    is_valid,
    indices,
    lens,
    ragged,
    indptr,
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
    the ragged form into ragged and indptr, in one launch. noncausal builds
    the DSpark draft block's rows, whose width is the index tensor's."""
    width = indices.shape[-1]
    _decode_swa_meta_kernel[(1,)](
        slot_mapping,
        is_valid,
        indices,
        indices.stride(0),
        lens,
        lens.shape[0],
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
        BLOCK=triton.next_power_of_2(width),
        ROWS=triton.next_power_of_2(num_tokens),
        TAIL=TAIL_BLOCK,
        NONCAUSAL=noncausal,
        num_warps=4,
    )


def prepare(backend, cam, replay_start) -> bool:
    """Prepare the ROCm SWA state of a decode batch, causal or the DSpark
    draft block, with one launch; False when the batch needs the rest of
    DeepseekV41ROCMAiterSparseSWABackend.prepare."""
    if not monokernel_cdna3_or_4():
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
        or not 0 < num_decode_tokens <= MAX_ROWS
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
    launch(
        slot_mapping,
        is_valid_token,
        indices,
        backend._decode_swa_lens_buf,
        backend.decode_swa_ragged_indices_buffer,
        backend.decode_swa_ragged_indptr_buffer,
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
