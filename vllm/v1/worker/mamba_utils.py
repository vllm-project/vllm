# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import dataclasses
from typing import Any, cast

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFuncs,
    MambaStateCopyFuncsByType,
    get_conv_copy_spec,
    get_temporal_copy_spec,
    is_conv_state_dim_first,
)
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_utils import is_mamba_group, is_mamba_prefix_caching_group
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
)
from vllm.v1.worker.replayssm_utils import (
    ReplaySSMModelContext,
    _reinterpret_u64_as_i64,
    mamba_state_copy_boundary,
)

logger = init_logger(__name__)

# 16 saturates HBM on H100/GB200 across the reqs=8..128 range in
# microbenchmarks
_TEMPORAL_TILES = 16
# With `MambaSpecDecodeGPUContext.fast_launch`: the V2 align kernels run every
# step, and on most steps no request crosses a block boundary, so every CTA
# checks its request and exits and the launch costs about one wave per ~1024
# CTAs (~1.5 us vs ~9.4 us for 17664 CTAs on Rubin). The tiles only split the
# copy, so every tile count copies the same bytes.
_MAX_ALIGN_CTAS = 1024


def _align_temporal_tiles(num_reqs: int, num_states: int) -> int:
    """Temporal tiles for the V2 align kernels: _TEMPORAL_TILES, halved until
    the grid has at most _MAX_ALIGN_CTAS CTAs."""
    tiles = _TEMPORAL_TILES
    while tiles > 1 and num_reqs * num_states * tiles > _MAX_ALIGN_CTAS:
        tiles //= 2
    return tiles


# (kernel, num_states, constexpr flags) whose TEMPORAL_TILES variants are compiled.
_ALIGN_TILE_VARIANTS: set[tuple] = set()


def _launch_align_kernel(
    kernel, num_reqs: int, num_states: int, args: tuple, kwargs: dict
) -> None:
    """Launch a V2 align kernel on a (num_reqs, num_states, tiles) grid with the
    tiles of `_align_temporal_tiles`.

    TEMPORAL_TILES then depends on num_reqs, so warmup steps with large batches
    would leave the few-request variants to the first serving step (a JIT
    warmup gap). The first launch of each specialization therefore compiles
    every variant a batch of 1..N requests can pick (Triton warmup, no launch).
    """
    flags = tuple(
        sorted(
            (k, v)
            for k, v in kwargs.items()
            if isinstance(v, (bool, int, str)) or v is None
        )
    )
    key = (id(kernel), num_states, flags)
    if key not in _ALIGN_TILE_VARIANTS:
        _ALIGN_TILE_VARIANTS.add(key)
        tiles = _align_temporal_tiles(1, num_states)
        while tiles >= 1:
            kernel.warmup(
                *args, grid=(1, num_states, tiles), TEMPORAL_TILES=tiles, **kwargs
            )
            tiles //= 2
    tiles = _align_temporal_tiles(num_reqs, num_states)
    kernel[(num_reqs, num_states, tiles)](*args, TEMPORAL_TILES=tiles, **kwargs)


@triton.jit(do_not_specialize=["num_requests"])
def get_aligned_state_indices_multi_group_kernel(
    block_table_ptrs_ptr,
    seq_lens_ptr,
    state_indices_ptr,
    block_table_stride_req: tl.int64,
    seq_lens_stride: tl.constexpr,
    state_indices_stride_0: tl.constexpr,
    state_indices_stride_1: tl.constexpr,
    state_indices_stride_2: tl.constexpr,
    num_requests,
    CACHE_BLOCK_SIZE: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_GROUPS: tl.constexpr,
    NUM_STATE_SLOTS: tl.constexpr,
    BLOCK_STATE_SLOTS: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    launch_pdl: tl.constexpr = False,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    rows = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    valid_row = rows < num_requests

    seq_lens = tl.load(
        seq_lens_ptr + rows * seq_lens_stride,
        mask=valid_row,
        other=1,
    )
    first_state_slot = tl.maximum((seq_lens - 1) // CACHE_BLOCK_SIZE, 0)

    # load multiple block table for each group
    groups = tl.arange(0, BLOCK_GROUPS)
    valid_group = groups < NUM_GROUPS
    group_base_addrs = tl.load(
        block_table_ptrs_ptr + groups,
        mask=valid_group,
        other=0,
    )
    block_tables = group_base_addrs.to(tl.pointer_type(tl.int32))
    state_slots = tl.arange(0, BLOCK_STATE_SLOTS)
    valid_state_slot = state_slots < NUM_STATE_SLOTS
    state_indices = tl.load(
        block_tables[:, None, None]
        + rows[None, :, None] * block_table_stride_req
        + first_state_slot[None, :, None]
        + state_slots[None, None, :],
        mask=(
            valid_group[:, None, None]
            & valid_row[None, :, None]
            & valid_state_slot[None, None, :]
        ),
    )
    tl.store(
        state_indices_ptr
        + groups[:, None, None] * state_indices_stride_0
        + rows[None, :, None] * state_indices_stride_1
        + state_slots[None, None, :] * state_indices_stride_2,
        state_indices,
        mask=(
            valid_group[:, None, None]
            & valid_row[None, :, None]
            & valid_state_slot[None, None, :]
        ),
    )


@triton.jit
def _memcpy_u64_tiled(
    src_addr,
    dst_addr,
    copy_size,
    tile_idx,
    COPY_BLOCK_SIZE: tl.constexpr,
    NUM_TILES: tl.constexpr,
):
    """Head/body/tail memcpy with the u64 body split across `NUM_TILES` CTAs.

    Fast path (`src` and `dst` share sub-8B alignment): tile 0 owns the
    byte head that lifts dst to 8B and the 0-7 byte tail; body tiles vectorize
    as u64 over the aligned interior. `NUM_TILES=1` collapses to a single-
    CTA memcpy. Production callers derive both addresses from the same
    `state_base_addr + block_id * stride` and always take this path.

    Slow path (mismatched sub-8B alignment): byte-wide tiled copy. Some
    NVIDIA parts (e.g. GB200) reject misaligned u64 loads with
    `cudaErrorMisalignedAddress` instead of accepting the misaligned-sector
    cost, so we can't just let the fast path run with a misaligned src.
    """
    src_addr_i = src_addr.to(tl.int64)
    dst_addr_i = dst_addr.to(tl.int64)

    if ((src_addr_i ^ dst_addr_i) & 7) == 0:
        head_bytes = tl.minimum(((-dst_addr_i) & 7).to(tl.int64), copy_size)
        if tile_idx == 0:
            head_off = tl.arange(0, 8)
            head_mask = head_off < head_bytes
            head_src = src_addr.to(tl.pointer_type(tl.uint8))
            head_dst = dst_addr.to(tl.pointer_type(tl.uint8))
            tl.store(
                head_dst + head_off,
                tl.load(head_src + head_off, mask=head_mask),
                mask=head_mask,
            )

        # Body: u64 tiled. Rounding per_tile up to COPY_BLOCK_SIZE keeps every
        # inner-loop iteration full-width vectorized; only the last non-empty
        # tile can be masked. Late tiles fall off the end and iterate zero
        # times.
        body_bytes = copy_size - head_bytes
        body_u64 = body_bytes // 8
        per_tile_u64_raw = tl.cdiv(body_u64, NUM_TILES)
        per_tile_u64 = tl.cdiv(per_tile_u64_raw, COPY_BLOCK_SIZE) * COPY_BLOCK_SIZE
        tile_start = tile_idx.to(tl.int64) * per_tile_u64
        tile_end = tl.minimum(tile_start + per_tile_u64, body_u64)

        src_body_u64 = (src_addr + head_bytes).to(tl.pointer_type(tl.uint64))
        dst_body_u64 = (dst_addr + head_bytes).to(tl.pointer_type(tl.uint64))
        offsets = tl.arange(0, COPY_BLOCK_SIZE)
        for i in range(tile_start, tile_end, COPY_BLOCK_SIZE):
            mask = (i + offsets) < tile_end
            data = tl.load(src_body_u64 + i + offsets, mask=mask)
            tl.store(dst_body_u64 + i + offsets, data, mask=mask)

        if tile_idx == 0:
            tail_start = head_bytes + body_u64 * 8
            tail_bytes = copy_size - tail_start
            tail_off = tl.arange(0, 8)
            tail_src = (src_addr + tail_start).to(tl.pointer_type(tl.uint8))
            tail_dst = (dst_addr + tail_start).to(tl.pointer_type(tl.uint8))
            tail_mask = tail_off < tail_bytes
            tl.store(
                tail_dst + tail_off,
                tl.load(tail_src + tail_off, mask=tail_mask),
                mask=tail_mask,
            )
    else:
        src_u8 = src_addr.to(tl.pointer_type(tl.uint8))
        dst_u8 = dst_addr.to(tl.pointer_type(tl.uint8))
        per_tile_bytes_raw = tl.cdiv(copy_size, NUM_TILES)
        per_tile_bytes = tl.cdiv(per_tile_bytes_raw, COPY_BLOCK_SIZE) * COPY_BLOCK_SIZE
        tile_start = tile_idx.to(tl.int64) * per_tile_bytes
        tile_end = tl.minimum(tile_start + per_tile_bytes, copy_size)
        offsets = tl.arange(0, COPY_BLOCK_SIZE)
        for i in range(tile_start, tile_end, COPY_BLOCK_SIZE):
            mask = (i + offsets) < tile_end
            data = tl.load(src_u8 + i + offsets, mask=mask)
            tl.store(dst_u8 + i + offsets, data, mask=mask)


# Record-format temporal states (Kimi K3's FP32 KDA state under the deferred-verify
# protocol: `specialized_decode/cutedsl/kda/verify_defer.py`). A request's slot 0
# holds the state after token 0 of the previous verify and, per head, slot 1's page
# holds that verify's records of tokens 1 .. q - 1: rows `t - 1` the keys k_t, rows
# `RECORD_DECAY_ROW + t - 1` the decays exp(g_t), rows `RECORD_V_ROW + t - 1` the
# corrections v_new_t (one per state row), and word 0 of row `RECORD_TAG_ROW` the
# format tag (a NaN payload no finite state holds). Slots 2 .. q - 1 are not written.
# An untagged slot 1 is the stock format: every token's state at its slot.
RECORD_DECAY_ROW = 8
RECORD_V_ROW = 16
RECORD_TAG_ROW = 23
RECORD_TAG_BITS = 0x7FCDEF01
RECORD_HEAD_BYTES = 128 * 128 * 4
# (the jit functions' copies)
_DECAY_ROW = tl.constexpr(RECORD_DECAY_ROW)
_V_ROW = tl.constexpr(RECORD_V_ROW)
_TAG_ROW = tl.constexpr(RECORD_TAG_ROW)
_TAG_BITS = tl.constexpr(RECORD_TAG_BITS)
_HEAD_BYTES = tl.constexpr(RECORD_HEAD_BYTES)
_CHUNK = tl.constexpr(32)


@triton.jit
def record_fold_head(state0, records, dst, pending):
    """One head's [128, 128] FP32 state (rows: value dim, columns: key dim) after the
    `pending` recorded tokens 1 .. pending, from the state after token 0
    (`state0`) and the records (`records`: the head's rows of slot 1), stored to
    `dst` (fp32 pointers to each head's page). The token loop's two instructions per
    element in its order: S = S * decay_t, then S = fma(k_t, v_new_t, S); bit for bit
    the stock checkpoint. In 32-row chunks (few registers: the align copies' early
    exits keep their occupancy), the record rows' chunk (rows 0 .. 31) last, so
    `dst` may alias `state0` or `records`: every load of a chunk precedes the
    barrier before its store, and no later chunk reads what it stores."""
    rows = tl.arange(0, _CHUNK)
    cols = tl.arange(0, 128)
    for cc in tl.static_range(128 // _CHUNK):
        r = (128 // _CHUNK - 1 - cc) * _CHUNK + rows
        offsets = r[:, None] * 128 + cols[None, :]
        state = tl.load(state0 + offsets)
        for i in range(0, pending):
            k = tl.load(records + i * 128 + cols)
            decay = tl.load(records + (_DECAY_ROW + i) * 128 + cols)
            v_new = tl.load(records + (_V_ROW + i) * 128 + r)
            state = state * decay[None, :]
            state = tl.fma(k[None, :], v_new[:, None], state)
        tl.debug_barrier()
        tl.store(dst + offsets, state)


@triton.jit
def record_copy_head(source, dst):
    """One head's [128, 128] FP32 page, in record_fold_head's chunks."""
    rows = tl.arange(0, _CHUNK)
    cols = tl.arange(0, 128)
    for c in tl.static_range(128 // _CHUNK):
        offsets = (c * _CHUNK + rows)[:, None] * 128 + cols[None, :]
        tl.store(dst + offsets, tl.load(source + offsets))


@triton.jit
def record_tagged(records):
    """Whether a head's slot-1 rows (`records`, fp32 pointer) hold records."""
    tag = (records + _TAG_ROW * 128).to(tl.pointer_type(tl.uint32))
    word = tl.load(tag)
    return word == _TAG_BITS


@triton.jit
def _copy_record_state_block(
    heads,
    block_table_base,
    src_col,
    dst_col,
    token_bias,
    state_base_addr,
    state_block_stride,
    tile_idx,
    TEMPORAL_TILES: tl.constexpr,
):
    """The state after token `token_bias` of the request's slots at `src_col`
    (slot t = column src_col + t) into column `dst_col`: per head, folded from slot 0
    and slot 1's records when slot 1 is tagged, else slot `token_bias`'s page (stock).
    The destination may be slot 0 or slot 1 itself (the fold stores after its loads)."""
    dst_block = tl.load(block_table_base + dst_col).to(tl.int64)
    slot0 = tl.load(block_table_base + src_col).to(tl.int64)
    slot1 = tl.load(block_table_base + src_col + 1).to(tl.int64)
    stock = tl.load(block_table_base + src_col + token_bias).to(tl.int64)
    for h in range(tile_idx, heads, TEMPORAL_TILES):
        head = h.to(tl.int64) * _HEAD_BYTES
        dst = (state_base_addr + dst_block * state_block_stride + head).to(
            tl.pointer_type(tl.float32)
        )
        state0 = (state_base_addr + slot0 * state_block_stride + head).to(
            tl.pointer_type(tl.float32)
        )
        records = (state_base_addr + slot1 * state_block_stride + head).to(
            tl.pointer_type(tl.float32)
        )
        if record_tagged(records):
            record_fold_head(state0, records, dst, token_bias)
        elif stock != dst_block:
            source = (state_base_addr + stock * state_block_stride + head).to(
                tl.pointer_type(tl.float32)
            )
            record_copy_head(source, dst)


@triton.jit
def _copy_mamba_state_block(
    state_idx,
    bt_row_idx,
    src_col,
    dst_col,
    token_bias,
    block_table_ptrs_ptr,
    block_table_stride_req,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    # DS conv row metadata. Zero keeps the single-region copy path.
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    tile_idx,
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
    TEMPORAL_TILES: tl.constexpr,
    state_record_heads_ptr=None,
    HAS_RECORDS: tl.constexpr = False,
):
    """Copy one (layer, state-type) mamba state block between block columns.

    Shared copy body of `postprocess_mamba_fused_kernel` and
    `precopy_mamba_align_fused_kernel`:
    - conv state (conv_width > 0): shift the window by `token_bias` tokens,
      `state[bt[src_col], token_bias:] ->
      state[bt[dst_col], :conv_width - token_bias]`
    - temporal state: `token_bias` selects the accepted speculative column,
      `state[bt[src_col + token_bias]] -> state[bt[dst_col]]`

    The caller owns the decision logic (which columns, whether to copy); this
    device function only performs the byte copy for the given metadata slot.

    `tile_idx` in `[0, TEMPORAL_TILES)` partitions the temporal state's
    u64 range into `TEMPORAL_TILES` contiguous, COPY_BLOCK_SIZE-aligned
    slices, giving more CTAs to fill the SMs at small batch (multi-MiB
    temporal copies otherwise leave the GPU under-filled). Conv states are
    small; only `tile_idx == 0` copies them. `TEMPORAL_TILES == 1` and
    `tile_idx == 0` reproduces the untiled behavior.
    """
    state_base_addr = tl.load(state_base_addrs_ptr + state_idx)
    state_block_stride = tl.load(state_block_strides_ptr + state_idx)
    state_elem_size = tl.load(state_elem_sizes_ptr + state_idx)
    state_inner_size = tl.load(state_inner_sizes_ptr + state_idx)
    conv_width = tl.load(state_conv_widths_ptr + state_idx)

    # Load the group index for this state, then index into the correct
    # group's block table. Each mamba group has independently allocated
    # physical blocks. Reinterpret as int32* since block ids are int32.
    group_idx = tl.load(state_group_indices_ptr + state_idx).to(tl.int64)
    group_base_addr = tl.load(block_table_ptrs_ptr + group_idx)
    block_table_typed = group_base_addr.to(tl.pointer_type(tl.int32))
    block_table_base = block_table_typed + bt_row_idx * block_table_stride_req

    # Widen block ids to int64 before they reach `block_id * state_block_stride`
    # below: state_block_stride can exceed 2**31 bytes for large mamba caches,
    # and Triton would otherwise do the multiply in int32 and wrap.
    dest_block_id = tl.load(block_table_base + dst_col).to(tl.int64)
    dst_addr = state_base_addr + dest_block_id * state_block_stride

    is_conv_state = conv_width > 0

    # Record-format temporal state (RECORD_TAG_ROW): the state after the accepted
    # token `token_bias` may only exist as slot 0 + slot 1's records.
    if HAS_RECORDS:
        if (conv_width == 0) & (token_bias > 0):
            record_heads = tl.load(state_record_heads_ptr + state_idx)
            if record_heads > 0:
                _copy_record_state_block(
                    record_heads,
                    block_table_base,
                    src_col,
                    dst_col,
                    token_bias,
                    state_base_addr,
                    state_block_stride,
                    tile_idx,
                    TEMPORAL_TILES,
                )
                return

    if CONV_STATE_DIM_FIRST and is_conv_state:
        # Conv states are small; only tile 0 does the copy. Higher tiles
        # early-return so they contribute nothing beyond a bounds check.
        if tile_idx > 0:
            return
        # DS conv layout: state_len is the slide axis; copy per dim row.
        src_block_id = tl.load(block_table_base + src_col).to(tl.int64)
        dim_rows = tl.load(state_dim_row_count_ptr + state_idx)
        row_stride = tl.load(state_dim_row_stride_ptr + state_idx)
        src_block_addr = state_base_addr + src_block_id * state_block_stride
        offsets = tl.arange(0, COPY_BLOCK_SIZE)

        # Stable row-to-lane ownership makes left shifts memmove-safe while
        # exposing the dimension rows in parallel. All addresses retain
        # state_elem_size alignment: tensor strides and token offsets are
        # measured in whole elements before conversion to bytes.
        num_dst_tokens = conv_width - token_bias
        for token_idx in range(0, num_dst_tokens):
            for row_base in range(0, dim_rows, COPY_BLOCK_SIZE):
                rows = row_base + offsets
                mask = rows < dim_rows
                src_byte_addr = (
                    src_block_addr
                    + rows * row_stride
                    + (token_idx + token_bias) * state_elem_size
                )
                dst_byte_addr = (
                    dst_addr + rows * row_stride + token_idx * state_elem_size
                )
                if state_elem_size == 2:
                    src_u16 = src_byte_addr.to(tl.pointer_type(tl.uint16))
                    dst_u16 = dst_byte_addr.to(tl.pointer_type(tl.uint16))
                    data_u16 = tl.load(src_u16, mask=mask)
                    tl.store(dst_u16, data_u16, mask=mask)
                elif state_elem_size == 4:
                    src_u32 = src_byte_addr.to(tl.pointer_type(tl.uint32))
                    dst_u32 = dst_byte_addr.to(tl.pointer_type(tl.uint32))
                    data_u32 = tl.load(src_u32, mask=mask)
                    tl.store(dst_u32, data_u32, mask=mask)
                else:
                    for byte_idx in range(0, state_elem_size):
                        src_u8 = (src_byte_addr + byte_idx).to(
                            tl.pointer_type(tl.uint8)
                        )
                        dst_u8 = (dst_byte_addr + byte_idx).to(
                            tl.pointer_type(tl.uint8)
                        )
                        data_u8 = tl.load(src_u8, mask=mask)
                        tl.store(dst_u8, data_u8, mask=mask)
        return

    if is_conv_state:
        if tile_idx > 0:
            return
        # SD conv: copy
        #   state[bt[src_col], token_bias:] ->
        #   state[bt[dst_col], :conv_width - token_bias]
        src_block_id = tl.load(block_table_base + src_col).to(tl.int64)
        src_block_addr = state_base_addr + src_block_id * state_block_stride
        token_bytes = state_inner_size * state_elem_size
        num_dst_tokens = conv_width - token_bias

        # Distinct blocks and exact self-copies cannot have a destructive
        # overlap, so retain the u64-vectorized single-CTA copy.
        if src_block_id != dest_block_id or token_bias == 0:
            src_addr = src_block_addr + token_bias.to(tl.int64) * token_bytes
            copy_size = num_dst_tokens.to(tl.int64) * token_bytes
            _memcpy_u64_tiled(
                src_addr,
                dst_addr,
                copy_size,
                tile_idx,
                COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,
                NUM_TILES=1,
            )
            return

        # Copy tokens from low to high. Each token-sized source and destination
        # region is disjoint, so same-block left shifts are memmove-safe
        # without a barrier.
        for token_idx in range(0, num_dst_tokens):
            src_token = src_block_addr + (token_idx + token_bias) * token_bytes
            dst_token = dst_addr + token_idx * token_bytes
            _memcpy_u64_tiled(
                src_token,
                dst_token,
                token_bytes,
                tile_idx,
                COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,
                NUM_TILES=1,
            )
        return

    # Temporal state: copy state[bt[src_col + token_bias]] -> state[bt[dst_col]]
    # Body u64 range is partitioned across TEMPORAL_TILES CTAs to keep the
    # SMs filled at small batch.
    actual_src_block_id = tl.load(block_table_base + src_col + token_bias).to(tl.int64)
    src_addr = state_base_addr + actual_src_block_id * state_block_stride
    # Use natural block data size (inner_size * elem_size), NOT
    # state_block_stride which is the page stride and can exceed the
    # actual data when the state tensor uses as_strided page padding.
    copy_size = state_inner_size * state_elem_size
    _memcpy_u64_tiled(
        src_addr,
        dst_addr,
        copy_size,
        tile_idx,
        COPY_BLOCK_SIZE=COPY_BLOCK_SIZE,
        NUM_TILES=TEMPORAL_TILES,
    )


@triton.jit(do_not_specialize=["num_reqs"])
def postprocess_mamba_fused_kernel(
    # Decision inputs (per-request)
    num_accepted_tokens_ptr,
    mamba_state_idx_ptr,
    num_scheduled_tokens_ptr,
    num_computed_tokens_ptr,
    num_draft_tokens_ptr,
    # Per-group block table base addresses: int64[num_groups]. Each entry is
    # the data_ptr of that group's persistent [max_reqs, max_blocks] int32
    # block table.
    block_table_ptrs_ptr,
    block_table_stride_req: tl.int64,  # stride between requests (in elements)
    # Mamba state metadata, flattened across all layer/state tensors. Different
    # Mamba groups may contribute different numbers of state tensors.
    state_base_addrs_ptr,  # base address of each state tensor
    state_block_strides_ptr,  # bytes per block for each state
    state_elem_sizes_ptr,  # element size for each state
    state_inner_sizes_ptr,  # number of elements in inner dimensions
    state_conv_widths_ptr,  # conv width for conv states (0 for temporal)
    state_group_indices_ptr,  # maps state_idx to group index in block table
    # DS conv row metadata. Zero keeps the single-region copy path.
    state_dim_row_count_ptr,  # int32: per-block dim row count for DS conv
    state_dim_row_stride_ptr,  # int64: bytes between rows for DS conv
    # Output: num_accepted_tokens update (for src==dst case)
    num_accepted_tokens_out_ptr,
    # Optional: batch_idx -> req_idx mapping (V2 model runner / PP). The
    # per-request decision arrays and the block tables are both in
    # req-state-slot order.
    idx_mapping_ptr,
    # Runtime parameter (varies per batch - NOT constexpr to avoid recompilation)
    num_reqs,
    # Compile-time constants (fixed after model initialization)
    # block_size: determined by model config, constant for all invocations
    block_size: tl.constexpr,
    # COPY_BLOCK_SIZE: fixed tuning parameter for memory copy loop
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
    # HAS_IDX_MAPPING: when True, program_id(0) is a batch index resolved to a
    # req-state slot via idx_mapping_ptr (V2). When False, it is the req index.
    HAS_IDX_MAPPING: tl.constexpr = False,
    # PRECOMPUTED_NEW_COMPUTED: when True, num_computed_tokens_ptr already holds
    # the post-step new_num_computed value (V2 supplies the advanced count).
    PRECOMPUTED_NEW_COMPUTED: tl.constexpr = False,
    # ReplaySSM trackers migrate temporal state through their ring materializer.
    # Skip the generic temporal copy in that case so it cannot overwrite the
    # ReplaySSM-owned transition; canonical convolution state still needs the
    # generic snapshot at the same block boundary.
    SKIP_TEMPORAL_STATE_COPY: tl.constexpr = False,
    # TEMPORAL_TILES: when > 1, the temporal copy body is partitioned across
    # TEMPORAL_TILES CTAs along the u64 inner range. Callers must launch a
    # 3D grid (num_reqs, total_states, TEMPORAL_TILES). Default 1 preserves
    # the existing 2D-grid contract.
    TEMPORAL_TILES: tl.constexpr = 1,
    # HAS_RECORDS: per-state head counts of record-format temporal states
    # (_copy_record_state_block); 0 = a plain state.
    state_record_heads_ptr=None,
    HAS_RECORDS: tl.constexpr = False,
    # FROM_NUM_SAMPLED: the accepted count is max(num_sampled[batch_idx], 1), and
    # this kernel writes it (or the reset 1) to num_accepted_tokens_out itself, so
    # the caller neither scatters it nor snapshots the buffer (needs idx_mapping).
    num_sampled_ptr=None,
    FROM_NUM_SAMPLED: tl.constexpr = False,
    launch_pdl: tl.constexpr = False,
):
    """Fused GPU kernel for postprocess_mamba that computes decisions AND performs
    mamba state copies without any CPU-GPU synchronization.

    Grid: (num_reqs, num_states [, TEMPORAL_TILES])
    - program_id(0) = request/batch index
    - program_id(1) = state_idx (flattened index into layer/state_type metadata)
    - program_id(2) = temporal-copy tile index (0 when TEMPORAL_TILES == 1)

    The kernel indexes directly into pre-flattened metadata arrays using
    program_id(1). The grid dimensions encode the total state count.
    """
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    batch_idx = tl.program_id(0)
    state_idx = tl.program_id(1)
    tile_idx = tl.program_id(2)

    # Bounds check
    if batch_idx >= num_reqs:
        return

    if HAS_IDX_MAPPING:
        req_idx = tl.load(idx_mapping_ptr + batch_idx)
        if req_idx < 0:
            return
    else:
        req_idx = batch_idx

    # Compute decision logic (mirrors postprocess_mamba Python reference)
    if FROM_NUM_SAMPLED:
        num_accepted = tl.maximum(tl.load(num_sampled_ptr + batch_idx), 1)
    else:
        num_accepted = tl.load(num_accepted_tokens_ptr + req_idx)
    src_block_idx = tl.load(mamba_state_idx_ptr + req_idx)

    if PRECOMPUTED_NEW_COMPUTED:
        new_num_computed = tl.load(num_computed_tokens_ptr + req_idx)
        num_tokens_running_state = new_num_computed - num_accepted + 1
    else:
        num_scheduled = tl.load(num_scheduled_tokens_ptr + req_idx)
        num_computed = tl.load(num_computed_tokens_ptr + req_idx)
        num_draft = tl.load(num_draft_tokens_ptr + req_idx)
        num_tokens_running_state = num_computed + num_scheduled - num_draft
        new_num_computed = num_tokens_running_state + num_accepted - 1

    needs_copy, accept_token_bias, dest_block_idx = mamba_state_copy_boundary(
        num_tokens_running_state,
        new_num_computed,
        block_size,
    )

    if FROM_NUM_SAMPLED and state_idx == 0 and tile_idx == 0:
        # The scatter of the accepted count and its reset, in one store.
        reset = needs_copy & (src_block_idx == dest_block_idx)
        tl.store(
            num_accepted_tokens_out_ptr + req_idx, tl.where(reset, 1, num_accepted)
        )

    if not needs_copy:
        return

    # Update accepted-token count before early exits (per-request, so only
    # state_idx == 0 writes). Also guard on tile_idx == 0 so tiles > 0
    # (when TEMPORAL_TILES > 1) do not duplicate the store.
    if (
        not FROM_NUM_SAMPLED
        and src_block_idx == dest_block_idx
        and state_idx == 0
        and tile_idx == 0
    ):
        tl.store(num_accepted_tokens_out_ptr + req_idx, 1)

    # Skip no-op self-copy.
    if src_block_idx == dest_block_idx and accept_token_bias == 0:
        return

    if SKIP_TEMPORAL_STATE_COPY:
        # The flattened metadata interleaves convolution and temporal states.
        # state_conv_widths doubles as the state-kind tag: a positive width is
        # canonical convolution state, while zero marks ReplaySSM-owned temporal
        # state and must bypass _copy_mamba_state_block.
        conv_width = tl.load(state_conv_widths_ptr + state_idx)
        if conv_width == 0:
            return

    _copy_mamba_state_block(
        state_idx,
        req_idx,
        src_block_idx,
        dest_block_idx,
        accept_token_bias,
        block_table_ptrs_ptr,
        block_table_stride_req,
        state_base_addrs_ptr,
        state_block_strides_ptr,
        state_elem_sizes_ptr,
        state_inner_sizes_ptr,
        state_conv_widths_ptr,
        state_group_indices_ptr,
        state_dim_row_count_ptr,
        state_dim_row_stride_ptr,
        tile_idx,
        COPY_BLOCK_SIZE,
        CONV_STATE_DIM_FIRST,
        TEMPORAL_TILES,
        state_record_heads_ptr,
        HAS_RECORDS,
    )


@triton.jit(do_not_specialize=["num_reqs"])
def preprocess_mamba_align_fused_kernel(
    idx_mapping_ptr,
    state_idx_ptr,
    num_computed_tokens_ptr,
    query_start_loc_ptr,
    num_accepted_tokens_ptr,
    src_col_ptr,
    src_off_ptr,
    num_reqs,
    BLOCK_SIZE: tl.constexpr,
    MAMBA_BLOCK_SIZE: tl.constexpr,
    HAS_IDX_MAPPING: tl.constexpr = True,
    launch_pdl: tl.constexpr = False,
):
    """Fused align preprocess: emit the pre-copy src column/offset AND advance
    state_idx in a single launch (V2 align).

    Per batch_idx (0..num_reqs-1), resolving req slot via idx_mapping:
      1. Read pre-advance state_idx and num_accepted (last step's values).
      2. Store the pre-copy src columns for `precopy_mamba_align_fused_kernel`:
         - src_col = state_idx (the previous running block column)
         - src_off = max(num_accepted - 1, 0) (the accepted-token bias)
      3. Advance state_idx to the new running block. Reset num_accepted to 1
         when the block changes: the migrated convolution state
         now sits at the start of the new block and must be read with the neutral
         accepted-token bias. The pre-copy moves the ReplaySSM ring trackers
         with the rest of the page.
    """
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_reqs
    if HAS_IDX_MAPPING:
        req_indices = tl.load(idx_mapping_ptr + offsets, mask=mask, other=-1)
        mask = mask & (req_indices >= 0)
    else:
        req_indices = offsets

    state_idx = tl.load(state_idx_ptr + req_indices, mask=mask, other=-1)
    num_accepted = tl.load(num_accepted_tokens_ptr + req_indices, mask=mask, other=1)

    src_off = tl.maximum(num_accepted - 1, 0)
    tl.store(src_col_ptr + req_indices, state_idx, mask=mask)
    tl.store(src_off_ptr + req_indices, src_off, mask=mask)

    num_computed = tl.load(num_computed_tokens_ptr + req_indices, mask=mask, other=0)
    query_start = tl.load(query_start_loc_ptr + offsets, mask=mask, other=0)
    query_end = tl.load(query_start_loc_ptr + offsets + 1, mask=mask, other=0)
    computed_after = num_computed + query_end - query_start
    new_state_idx = (computed_after + MAMBA_BLOCK_SIZE - 1) // MAMBA_BLOCK_SIZE - 1
    tl.store(state_idx_ptr + req_indices, new_state_idx, mask=mask)
    should_reset = (state_idx >= 0) & (state_idx != new_state_idx)
    tl.store(num_accepted_tokens_ptr + req_indices, 1, mask=mask & should_reset)


@triton.jit(do_not_specialize=["num_reqs"])
def precopy_mamba_align_fused_kernel(
    # Per-request-slot inputs (indexed by req_idx via idx_mapping), produced by
    # the V2 fused align preprocess kernel for the current step:
    mamba_state_idx_ptr,  # post-advance dst block column
    src_col_ptr,  # pre-advance src block column (-1 = fresh)
    token_bias_ptr,  # accepted-token bias = num_accepted - 1 (pre-reset)
    # Same flattened state-layout metadata as postprocess_mamba_fused_kernel
    block_table_ptrs_ptr,
    block_table_stride_req: tl.int64,
    state_base_addrs_ptr,
    state_block_strides_ptr,
    state_elem_sizes_ptr,
    state_inner_sizes_ptr,
    state_conv_widths_ptr,
    state_group_indices_ptr,
    state_dim_row_count_ptr,
    state_dim_row_stride_ptr,
    idx_mapping_ptr,  # [num_reqs] batch_idx -> req_state_idx (-1 to skip)
    num_reqs,
    COPY_BLOCK_SIZE: tl.constexpr,
    CONV_STATE_DIM_FIRST: tl.constexpr,
    HAS_IDX_MAPPING: tl.constexpr = True,
    ZERO_TEMPORAL_TOKEN_BIAS: tl.constexpr = False,
    # TEMPORAL_TILES: see postprocess_mamba_fused_kernel. Default 1 preserves
    # the 2D-grid contract; > 1 requires a 3D grid.
    TEMPORAL_TILES: tl.constexpr = 1,
    # HAS_RECORDS: see postprocess_mamba_fused_kernel.
    state_record_heads_ptr=None,
    HAS_RECORDS: tl.constexpr = False,
    launch_pdl: tl.constexpr = False,
):
    """Pre-copy mamba state across block boundaries.

    Before the forward pass, copy each request's last SSM/conv state from its
    previous block column into the new window block column, so the kernels read
    the initial state from the write-side block as usual.
    Same per-(layer, state) copy semantics as `postprocess_mamba_fused_kernel`
    (shared `_copy_mamba_state_block` body), but driven by the GPU-resident src
    columns so it needs no CPU-GPU sync (async-scheduling safe).

    Grid: (num_reqs, num_states [, TEMPORAL_TILES]). The runner passes
    a batch-to-state idx_mapping; HAS_IDX_MAPPING=False is for arrays already
    staged in batch order.
    """
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    batch_idx = tl.program_id(0)
    state_idx = tl.program_id(1)
    tile_idx = tl.program_id(2)
    if batch_idx >= num_reqs:
        return
    if HAS_IDX_MAPPING:
        req_idx = tl.load(idx_mapping_ptr + batch_idx)
        if req_idx < 0:
            return
    else:
        req_idx = batch_idx

    src_col = tl.load(src_col_ptr + req_idx)
    dst_col = tl.load(mamba_state_idx_ptr + req_idx)
    # Fresh state, or still writing the same block: kernels locate the initial
    # state in-block via num_accepted (preserved when no boundary is crossed),
    # so there is nothing to copy.
    if src_col < 0 or src_col == dst_col:
        return

    token_bias = tl.load(token_bias_ptr + req_idx)
    if ZERO_TEMPORAL_TOKEN_BIAS:
        conv_width = tl.load(state_conv_widths_ptr + state_idx)
        token_bias = tl.where(conv_width > 0, token_bias, 0)
    _copy_mamba_state_block(
        state_idx,
        req_idx,
        src_col,
        dst_col,
        token_bias,
        block_table_ptrs_ptr,
        block_table_stride_req,
        state_base_addrs_ptr,
        state_block_strides_ptr,
        state_elem_sizes_ptr,
        state_inner_sizes_ptr,
        state_conv_widths_ptr,
        state_group_indices_ptr,
        state_dim_row_count_ptr,
        state_dim_row_stride_ptr,
        tile_idx,
        COPY_BLOCK_SIZE,
        CONV_STATE_DIM_FIRST,
        TEMPORAL_TILES,
        state_record_heads_ptr,
        HAS_RECORDS,
    )


def _get_mamba_spec_for_layer(
    kv_cache_group: KVCacheGroup, layer_name: str
) -> MambaSpec:
    kv_cache_spec = kv_cache_group.kv_cache_specs[layer_name]
    assert isinstance(kv_cache_spec, MambaSpec)
    return kv_cache_spec


def get_mamba_group_ids(mamba_groups: dict[MambaSpec, list[int]]) -> list[int]:
    """Return the sorted group ids of all mamba groups, without duplicates.

    A group whose layers use different `MambaSpec`s is listed under one key
    per spec, so the same group id can appear more than once.
    """
    return sorted(
        {group_id for group_ids in mamba_groups.values() for group_id in group_ids}
    )


def get_mamba_group_params(
    kv_cache_config: KVCacheConfig, mamba_group_ids: list[int]
) -> tuple[int, int]:
    """Return the block size and speculative block count shared by the mamba
    groups."""
    groups = [kv_cache_config.kv_cache_groups[i] for i in mamba_group_ids]
    params = [cast(MambaManager.Params, g.manager_config.params) for g in groups]
    scheduling = {(p.num_speculative_blocks, p.enable_prefix_caching) for p in params}
    assert len({g.block_size for g in groups}) == 1 and len(scheduling) == 1, (
        "all mamba groups must share cache scheduling parameters"
    )
    return groups[0].block_size, params[0].num_speculative_blocks


def get_mamba_groups(kv_cache_config: KVCacheConfig) -> dict[MambaSpec, list[int]]:
    """Return a mapping from each distinct MambaSpec to its sorted group_ids."""
    mamba_groups: dict[MambaSpec, set[int]] = {}
    for i, kv_cache_group in enumerate(kv_cache_config.kv_cache_groups):
        if not is_mamba_group(kv_cache_group):
            continue
        for layer_name in kv_cache_group.layer_names:
            mamba_spec = _get_mamba_spec_for_layer(kv_cache_group, layer_name)
            mamba_groups.setdefault(mamba_spec, set()).add(i)
    assert len(mamba_groups) > 0, "no mamba layers in the model"
    return {spec: sorted(ids) for spec, ids in mamba_groups.items()}


def validate_mamba_state_copy_funcs(
    mamba_groups: dict[MambaSpec, list[int]],
    copy_funcs: MambaStateCopyFuncsByType,
) -> None:
    for mamba_spec in mamba_groups:
        assert mamba_spec.mamba_type in copy_funcs, (
            f"missing state copy funcs for {mamba_spec.mamba_type}"
        )
        state_copy_funcs = copy_funcs[mamba_spec.mamba_type]
        assert 0 < len(state_copy_funcs) <= len(mamba_spec.shapes), (
            f"{mamba_spec.mamba_type} declares {len(mamba_spec.shapes)} states, "
            f"but provides {len(state_copy_funcs)} state copy funcs; expected "
            "a non-empty copyable prefix"
        )


def _mamba2_ssm_scale_pages(spec: MambaSpec) -> int:
    """Return 1 when a Mamba2 spec stores 8-bit SSM state with its scale page.

    The FP32 `(heads, head_dim)` scale page directly follows the SSM state and
    must move with it.
    """
    return int(
        spec.mamba_type == MambaAttentionBackendEnum.MAMBA2
        and spec.dtypes[1] in (torch.int8, torch.float8_e4m3fn)
    )


def _get_mamba_gpu_state_copy_funcs(
    spec: MambaSpec,
    layer: Any,
    copy_funcs: MambaStateCopyFuncsByType,
) -> MambaStateCopyFuncs:
    state_copy_funcs = copy_funcs[spec.mamba_type]
    scale_pages = _mamba2_ssm_scale_pages(spec)
    if isinstance(layer, MambaBase) and layer.use_replayssm_trackers:
        if (
            len(spec.shapes) != 6 + scale_pages
            or len(spec.dtypes) != len(spec.shapes)
            or state_copy_funcs != (get_conv_copy_spec, get_temporal_copy_spec)
        ):
            raise ValueError(
                "ReplaySSM trackers require two canonical states, an optional "
                "SSM scale page, three ring states and the ring trackers"
            )
        # The scale page, the rings and their trackers move with the state
        # between block columns.
        return state_copy_funcs + (get_temporal_copy_spec,) * (4 + scale_pages)
    return state_copy_funcs + (get_temporal_copy_spec,) * scale_pages


def record_state_heads(layer: Any, state: torch.Tensor) -> int:
    """Head count of a record-format temporal state (`RECORD_TAG_ROW`): a layer
    whose `state_records` is set, an FP32 [blocks, heads, 128, 128] state, dense
    within the block. 0: a plain state."""
    if getattr(layer, "state_records", False) is not True:
        return 0
    if (
        state.dtype != torch.float32
        or state.dim() != 4
        or tuple(state.shape[2:]) != (128, 128)
        or tuple(state.stride()[1:]) != (128 * 128, 128, 1)
    ):
        raise ValueError(
            "record-format state needs an FP32 [blocks, heads, 128, 128] layout "
            f"dense within the block, got {tuple(state.shape)} / {state.stride()} "
            f"{state.dtype}"
        )
    return state.size(1)


@dataclasses.dataclass(slots=True)
class MambaSpecDecodeGPUContext:
    """Context for GPU-side Mamba state copy operations during the
    fused postprocess path.

    Used for hybrid speculative state maintenance and for model-owned
    ReplaySSM tracker prefix-cache lifecycle maintenance.

    Precomputes memory layout metadata (base addresses, strides, element sizes)
    so the GPU kernel can perform state copies without CPU-GPU sync.

    State types are distinguished by conv_width: >0 for conv states (sliding
    window with offset-based copies), 0 for temporal states (full block copies).
    """

    # Per-state metadata tensors (shape: [num_states]). Mamba groups may have
    # different numbers of state types (for example, GDN has two while PLE
    # short-conv has one).
    # These are populated from forward_context during the first forward pass
    state_base_addrs: torch.Tensor  # int64: base address of each state tensor
    state_block_strides: torch.Tensor  # int64: bytes per block
    state_elem_sizes: torch.Tensor  # int32: element size in bytes
    state_inner_sizes: torch.Tensor  # int64: elements in inner dimensions
    state_conv_widths: torch.Tensor  # int32: conv width (0 for temporal states)
    state_group_indices: torch.Tensor  # int32: maps state_idx to group index
    # DS conv row metadata. Zero keeps the single-region copy path.
    state_dim_row_count: torch.Tensor  # int32: per-block dim row count
    state_dim_row_stride: torch.Tensor  # int64: bytes between rows

    # Configuration
    block_size: int
    num_states: int
    mamba_group_ids: list[int]
    num_groups: int

    # Snapshot retained while the live accepted-token buffer is normalized.
    num_accepted_tokens_snapshot: torch.Tensor

    # Per-group block-table base addresses: int64[num_groups]. Populated in
    # initialize_from_forward_context from the persistent per-group block
    # table tensors (whose data_ptr is stable across steps). Rows are request
    # state slots for the state copies and batch rows for the aligned indices.
    block_table_ptrs: torch.Tensor
    aligned_index_block_table_ptrs: torch.Tensor
    block_table_stride_req: int = 0

    # persistent output for the once-per-step, all-group aligned-index launch.
    # shape: [num_groups, max_num_reqs, 1 + num_speculative_blocks].
    aligned_state_indices: torch.Tensor | None = None

    # int32 [num_states]: head count of each record-format temporal state
    # (_copy_record_state_block), 0 elsewhere; None: no record-format state.
    state_record_heads: torch.Tensor | None = None

    # Flag to track if metadata has been populated
    is_initialized: bool = False
    # Set by the model state (`ModelState.fast_step_prep`): the align copy
    # kernels size their temporal tiles to the batch (`_launch_align_kernel`),
    # and `launch_pdl` launches the per-step kernels with programmatic dependent
    # launch. Both keep every value; off is the stock launch.
    fast_launch: bool = False
    launch_pdl: bool = False
    # Persistent all-layer ReplaySSM descriptors, populated with the cache
    # addresses on first real forward. None without ReplaySSM trackers.
    replayssm: ReplaySSMModelContext | None = None

    @classmethod
    def create(
        cls,
        max_num_reqs: int,
        kv_cache_config: KVCacheConfig,
        copy_funcs: MambaStateCopyFuncsByType,
        forward_context: dict[str, Any],
        device: torch.device,
    ) -> "MambaSpecDecodeGPUContext":
        """Create context with allocated buffers (metadata populated later)."""
        mamba_groups = get_mamba_groups(kv_cache_config)
        mamba_group_ids = get_mamba_group_ids(mamba_groups)
        block_size, num_speculative_blocks = get_mamba_group_params(
            kv_cache_config, mamba_group_ids
        )
        # Count physical state tensors across all Mamba groups. Different
        # groups may expose different state specs.
        total_states = sum(
            len(
                _get_mamba_gpu_state_copy_funcs(
                    _get_mamba_spec_for_layer(
                        kv_cache_config.kv_cache_groups[gid], layer_name
                    ),
                    forward_context[layer_name],
                    copy_funcs,
                )
            )
            for gid in mamba_group_ids
            for layer_name in kv_cache_config.kv_cache_groups[gid].layer_names
        )

        return cls(
            state_base_addrs=torch.zeros(
                total_states, dtype=torch.int64, device=device
            ),
            state_block_strides=torch.zeros(
                total_states, dtype=torch.int64, device=device
            ),
            state_elem_sizes=torch.zeros(
                total_states, dtype=torch.int32, device=device
            ),
            state_inner_sizes=torch.zeros(
                total_states, dtype=torch.int64, device=device
            ),
            state_conv_widths=torch.zeros(
                total_states, dtype=torch.int32, device=device
            ),
            state_group_indices=torch.zeros(
                total_states, dtype=torch.int32, device=device
            ),
            state_dim_row_count=torch.zeros(
                total_states, dtype=torch.int32, device=device
            ),
            state_dim_row_stride=torch.zeros(
                total_states, dtype=torch.int64, device=device
            ),
            block_size=block_size,
            num_states=total_states,
            mamba_group_ids=mamba_group_ids,
            num_groups=len(mamba_group_ids),
            num_accepted_tokens_snapshot=torch.zeros(
                max_num_reqs, dtype=torch.int32, device=device
            ),
            block_table_ptrs=torch.zeros(
                len(mamba_group_ids), dtype=torch.int64, device=device
            ),
            aligned_index_block_table_ptrs=torch.zeros(
                len(mamba_group_ids), dtype=torch.int64, device=device
            ),
            aligned_state_indices=torch.empty(
                (
                    len(mamba_group_ids),
                    max_num_reqs,
                    1 + num_speculative_blocks,
                ),
                dtype=torch.int32,
                device=device,
            ),
            is_initialized=False,
            replayssm=None,
        )

    def initialize_from_forward_context(
        self,
        kv_cache_config: KVCacheConfig,
        forward_context: dict[str, Any],
        mamba_state_copy_funcs: MambaStateCopyFuncsByType,
        block_tables: list[torch.Tensor],
        aligned_index_block_tables: list[torch.Tensor] | None = None,
    ) -> None:
        """Extract and cache memory layout metadata from Mamba state tensors.

        This method populates the pre-allocated metadata tensors with information
        needed by `postprocess_mamba_fused_kernel` to perform state copies entirely
        on the GPU without CPU-GPU synchronization.

        For each Mamba layer and state type, the following metadata is extracted:
        - state_base_addrs: GPU memory address (data_ptr) of the state tensor
        - state_block_strides: Bytes between consecutive blocks (stride * elem_size)
        - state_elem_sizes: Element size in bytes (e.g., 2 for float16)
        - state_inner_sizes: For conv states, elements per conv position (stride(1)),
          used to compute offset when slicing state[block, offset:]. For temporal
          states, this field is unused (set to 1).
        - state_conv_widths: Conv dimension size for conv states, 0 for temporal states

        The conv vs temporal state type is detected by inspecting the copy function
        name: functions containing "conv" are treated as conv states.

        This method is idempotent - it only executes once (guarded by is_initialized
        flag) since the metadata is static after model loading.

        Args:
            kv_cache_config: Configuration containing KV cache group info and
                layer name mappings.
            forward_context: Dictionary mapping layer names to attention objects,
                populated after the model is loaded. Each attention object must
                have a `kv_cache` attribute containing the list of state tensors.
            mamba_state_copy_funcs: Mapping from MambaAttentionBackendEnum to
                copy functions.
            block_tables: per-mamba-group persistent block-table tensors, in
                the same order as `mamba_group_ids`, with one row per request
                state slot. Their `data_ptr()` / `stride(0)` are captured once
                for the state-copy kernels to index into.
            aligned_index_block_tables: per-mamba-group persistent tables
                read by `compute_aligned_state_indices`, with one row per
                batch row. Defaults to `block_tables`.

        """
        if self.is_initialized:
            return
        # This only runs once per worker.
        with gpu_sync_allowed():
            self._populate_metadata(
                kv_cache_config,
                forward_context,
                mamba_state_copy_funcs,
                block_tables,
                aligned_index_block_tables or block_tables,
            )

    def _populate_metadata(
        self,
        kv_cache_config: KVCacheConfig,
        forward_context: dict[str, Any],
        mamba_state_copy_funcs: MambaStateCopyFuncsByType,
        block_tables: list[torch.Tensor],
        aligned_index_block_tables: list[torch.Tensor],
    ) -> None:
        idx = 0
        assert len(block_tables) == self.num_groups, (
            f"expected {self.num_groups} block tables, got {len(block_tables)}"
        )
        replayssm_groups: list[tuple[list[Any], MambaSpec, torch.Tensor]] = []
        has_baseline_temporal_state = False
        for group_local_idx, mamba_group_id in enumerate(self.mamba_group_ids):
            kv_cache_group = kv_cache_config.kv_cache_groups[mamba_group_id]
            mixers: list[Any] = []
            layer_names = kv_cache_group.layer_names
            for layer_name in layer_names:
                mamba_spec = _get_mamba_spec_for_layer(kv_cache_group, layer_name)
                attention = forward_context[layer_name]
                state_copy_funcs = _get_mamba_gpu_state_copy_funcs(
                    mamba_spec, attention, mamba_state_copy_funcs
                )
                kv_caches: list[torch.Tensor] = attention.kv_cache
                uses_replayssm_trackers = (
                    isinstance(attention, MambaBase)
                    and attention.use_replayssm_trackers
                )
                # Tracker groups skip every layer's temporal-state copies, so the
                # other Mamba layers may only hold conv states (e.g. a short conv
                # that rolls back inside its widened conv window).
                has_baseline_temporal_state |= (
                    not uses_replayssm_trackers
                    and get_temporal_copy_spec in state_copy_funcs
                )
                if uses_replayssm_trackers:
                    if len(kv_caches) != len(state_copy_funcs):
                        raise ValueError(
                            "ReplaySSM trackers require all bound cache states"
                        )
                    mixers.append(attention)
                if len(kv_caches) < len(state_copy_funcs):
                    raise ValueError(
                        f"Expected at least {len(state_copy_funcs)} Mamba state "
                        f"tensors, got {len(kv_caches)}"
                    )
                for state_type_idx, copy_func in enumerate(state_copy_funcs):
                    state = kv_caches[state_type_idx]
                    # Base address
                    self.state_base_addrs[idx] = _reinterpret_u64_as_i64(
                        state.data_ptr()
                    )

                    # Block stride (bytes between consecutive blocks)
                    # state shape: [num_blocks, ...], stride(0) = elements per block
                    if state.dim() > 1:
                        block_stride_elems = state.stride(0)
                    else:
                        block_stride_elems = state.numel()
                    self.state_block_strides[idx] = (
                        block_stride_elems * state.element_size()
                    )

                    # Element size
                    self.state_elem_sizes[idx] = state.element_size()

                    assert (
                        copy_func is get_conv_copy_spec
                        or copy_func is get_temporal_copy_spec
                    ), f"unexpected copy func: {copy_func}"
                    if copy_func is get_conv_copy_spec:
                        if state.dim() != 3:
                            raise ValueError(
                                "Expected 3D conv state cache, got "
                                f"shape {tuple(state.shape)}"
                            )
                        if is_conv_state_dim_first():
                            # DS layout: state_len is the slide axis.
                            self.state_conv_widths[idx] = state.size(2)
                            self.state_inner_sizes[idx] = 1
                            self.state_dim_row_count[idx] = state.size(1)
                            self.state_dim_row_stride[idx] = (
                                state.stride(1) * state.element_size()
                            )
                        else:
                            # SD layout: dim is contiguous.
                            self.state_conv_widths[idx] = state.size(1)
                            self.state_inner_sizes[idx] = state.stride(1)
                    else:
                        # Temporal state: inner_size = natural elements per
                        # block (prod of inner dims).  The kernel uses this
                        # to compute copy_size = inner_size * elem_size,
                        # which gives the correct byte count even when the
                        # state tensor is as_strided with padded page strides
                        # (state_block_stride would be the page size, too big).
                        self.state_conv_widths[idx] = 0
                        self.state_inner_sizes[idx] = (
                            state[0].numel() if state.dim() > 1 else 1
                        )
                        heads = record_state_heads(attention, state)
                        if heads:
                            if self.state_record_heads is None:
                                self.state_record_heads = torch.zeros_like(
                                    self.state_conv_widths
                                )
                            self.state_record_heads[idx] = heads
                        # Temporal copies vectorize with uint64 loads/stores.
                        # The kernel's head/tail handles misalignment for
                        # correctness, but unaligned base/stride costs in
                        # throughput.
                        base_addr = state.data_ptr()
                        block_stride_bytes = block_stride_elems * state.element_size()
                        if base_addr % 8 != 0:
                            logger.warning_once(
                                "layer %s: state.data_ptr() = %#x is not "
                                "8B-aligned; _memcpy_u64_tiled uint64 "
                                "vectorization will pay misaligned load cost",
                                layer_name,
                                base_addr,
                            )
                        if block_stride_bytes % 8 != 0:
                            logger.warning_once(
                                "layer %s: block stride = %dB is not "
                                "8B-aligned; _memcpy_u64_tiled uint64 "
                                "vectorization will pay misaligned load cost",
                                layer_name,
                                block_stride_bytes,
                            )

                    self.state_group_indices[idx] = group_local_idx
                    idx += 1

            if mixers:
                replayssm_groups.append(
                    (
                        mixers,
                        _get_mamba_spec_for_layer(kv_cache_group, layer_names[0]),
                        aligned_index_block_tables[group_local_idx],
                    )
                )

        assert idx == self.num_states
        if replayssm_groups and has_baseline_temporal_state:
            raise ValueError(
                "ReplaySSM trackers cannot mix with Mamba layers that keep a "
                "temporal state without trackers"
            )

        # Cache per-group block-table base addresses and per-request stride.
        # `block_tables[i]` is the persistent 2D int32 block-table tensor for
        # `mamba_group_ids[i]`; `data_ptr()` / `stride(0)` are stable for the
        # engine's lifetime, so we capture them once here.
        assert len(block_tables) == len(aligned_index_block_tables) == self.num_groups
        strides = {bt.stride(0) for bt in (*block_tables, *aligned_index_block_tables)}
        assert len(strides) == 1, (
            f"all mamba block tables must share stride(0), got {strides}"
        )
        self.block_table_stride_req = int(next(iter(strides)))
        for i, (bt, aligned_bt) in enumerate(
            zip(block_tables, aligned_index_block_tables)
        ):
            self.block_table_ptrs[i] = _reinterpret_u64_as_i64(bt.data_ptr())
            self.aligned_index_block_table_ptrs[i] = _reinterpret_u64_as_i64(
                aligned_bt.data_ptr()
            )

        if replayssm_groups:
            self.replayssm = ReplaySSMModelContext.create(
                replayssm_groups,
                self.num_accepted_tokens_snapshot.numel(),
                materialize_prefixes=is_mamba_prefix_caching_group(
                    kv_cache_config.kv_cache_groups[self.mamba_group_ids[0]]
                ),
            )

        self.is_initialized = True

    def compute_aligned_state_indices(
        self,
        seq_lens: torch.Tensor,
        num_reqs: int,
    ) -> torch.Tensor:
        """Compute every Mamba group's aligned physical state IDs in one launch."""
        assert self.is_initialized
        assert seq_lens.is_cuda or seq_lens.is_xpu
        assert 0 <= num_reqs <= seq_lens.shape[0]
        assert self.aligned_state_indices is not None
        assert num_reqs <= self.aligned_state_indices.shape[1]
        if num_reqs == 0:
            return self.aligned_state_indices[:, :0]

        num_state_slots = self.aligned_state_indices.shape[2]
        block_rows = 32
        grid = (triton.cdiv(num_reqs, block_rows),)
        get_aligned_state_indices_multi_group_kernel[grid](
            self.aligned_index_block_table_ptrs,
            seq_lens,
            self.aligned_state_indices,
            self.block_table_stride_req,
            seq_lens.stride(0),
            self.aligned_state_indices.stride(0),
            self.aligned_state_indices.stride(1),
            self.aligned_state_indices.stride(2),
            num_reqs,
            CACHE_BLOCK_SIZE=self.block_size,
            NUM_GROUPS=self.num_groups,
            BLOCK_GROUPS=triton.next_power_of_2(self.num_groups),
            NUM_STATE_SLOTS=num_state_slots,
            BLOCK_STATE_SLOTS=triton.next_power_of_2(num_state_slots),
            BLOCK_ROWS=block_rows,
            launch_pdl=self.launch_pdl,
            num_warps=1,
        )
        return self.aligned_state_indices[:, :num_reqs]

    def run_fused_precopy(
        self,
        num_reqs: int,
        state_idx_gpu: torch.Tensor,
        src_col_gpu: torch.Tensor,
        token_bias_gpu: torch.Tensor,
        idx_mapping: torch.Tensor | None,
    ) -> None:
        """Pre-copy each request's previous running block into its new window
        block before the forward pass (align boundary migration).

        Args:
            num_reqs: Number of active requests (batch order).
            state_idx_gpu: [max_reqs] post-advance dst block column per req slot.
            src_col_gpu: [max_reqs] pre-advance src block column (-1 = fresh).
            token_bias_gpu: [max_reqs] accepted-token bias (num_accepted - 1).
            idx_mapping: optional [num_reqs] batch_idx -> req_state_idx.
                None means batch order already equals request state order.

        """
        if num_reqs == 0 or not self.is_initialized:
            return
        total_states = self.num_states
        args = (
            state_idx_gpu,
            src_col_gpu,
            token_bias_gpu,
            self.block_table_ptrs,
            self.block_table_stride_req,
            self.state_base_addrs,
            self.state_block_strides,
            self.state_elem_sizes,
            self.state_inner_sizes,
            self.state_conv_widths,
            self.state_group_indices,
            self.state_dim_row_count,
            self.state_dim_row_stride,
            idx_mapping,
            num_reqs,
        )
        kwargs = dict(
            COPY_BLOCK_SIZE=1024,
            CONV_STATE_DIM_FIRST=is_conv_state_dim_first(),
            HAS_IDX_MAPPING=idx_mapping is not None,
            ZERO_TEMPORAL_TOKEN_BIAS=self.replayssm is not None,
            **self.record_kwargs(),
        )
        if self.fast_launch:
            kwargs["launch_pdl"] = self.launch_pdl
            _launch_align_kernel(
                precopy_mamba_align_fused_kernel, num_reqs, total_states, args, kwargs
            )
            return
        grid = (num_reqs, total_states, _TEMPORAL_TILES)
        precopy_mamba_align_fused_kernel[grid](
            *args, TEMPORAL_TILES=_TEMPORAL_TILES, **kwargs
        )

    def run_fused_postprocess_align(
        self,
        num_reqs: int,
        num_accepted_tokens_gpu: torch.Tensor,
        state_idx_gpu: torch.Tensor,
        new_num_computed_tokens_gpu: torch.Tensor,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor | None = None,
    ) -> None:
        """V2 align postprocess: save the running state to the block-aligned
        position after spec-decode acceptance leaves the sequence non-aligned.

        `num_accepted_tokens_gpu` is updated in place while the kernel reads
        from a snapshot to avoid cross-program races when the accepted position
        stays in the running block and the count is reset to 1.
        `new_num_computed_tokens` already holds the post-step computed count
        (PRECOMPUTED_NEW_COMPUTED).
        `idx_mapping` maps batch row -> req-state slot (HAS_IDX_MAPPING).
        `num_sampled` (per batch row; `fast_launch` only): the kernel derives each
        accepted count from it and writes `num_accepted_tokens_gpu` itself (no
        scatter before it, no snapshot; the snapshot is not refreshed).
        """
        if num_reqs == 0 or not self.is_initialized:
            return
        assert num_sampled is None or self.fast_launch

        accepted_snapshot = num_accepted_tokens_gpu
        if num_sampled is None:
            # V2 reads non-contiguous idx_mapping positions, so snapshot the
            # whole decision buffer rather than only [:num_reqs].
            accepted_snapshot = self.num_accepted_tokens_snapshot
            accepted_snapshot.copy_(num_accepted_tokens_gpu)

        total_states = self.num_states
        args = (
            accepted_snapshot,
            state_idx_gpu,
            None,  # num_scheduled: unused under PRECOMPUTED_NEW_COMPUTED
            new_num_computed_tokens_gpu,
            None,  # num_draft: unused under PRECOMPUTED_NEW_COMPUTED
            self.block_table_ptrs,
            self.block_table_stride_req,
            self.state_base_addrs,
            self.state_block_strides,
            self.state_elem_sizes,
            self.state_inner_sizes,
            self.state_conv_widths,
            self.state_group_indices,
            self.state_dim_row_count,
            self.state_dim_row_stride,
            num_accepted_tokens_gpu,
            idx_mapping,
            num_reqs,
        )
        kwargs = dict(
            block_size=self.block_size,
            COPY_BLOCK_SIZE=1024,
            CONV_STATE_DIM_FIRST=is_conv_state_dim_first(),
            HAS_IDX_MAPPING=True,
            PRECOMPUTED_NEW_COMPUTED=True,
            SKIP_TEMPORAL_STATE_COPY=self.replayssm is not None,
            **self.record_kwargs(),
        )
        if self.fast_launch:
            kwargs.update(
                num_sampled_ptr=num_sampled,
                FROM_NUM_SAMPLED=num_sampled is not None,
                launch_pdl=self.launch_pdl,
            )
            _launch_align_kernel(
                postprocess_mamba_fused_kernel, num_reqs, total_states, args, kwargs
            )
            return
        grid = (num_reqs, total_states, _TEMPORAL_TILES)
        postprocess_mamba_fused_kernel[grid](
            *args, TEMPORAL_TILES=_TEMPORAL_TILES, **kwargs
        )

    def record_kwargs(self) -> dict:
        """The align kernels' record-format arguments (the per-state head counts), or
        none."""
        if self.state_record_heads is None:
            return {}
        return dict(state_record_heads_ptr=self.state_record_heads, HAS_RECORDS=True)
