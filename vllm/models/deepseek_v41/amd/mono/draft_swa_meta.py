# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The DSpark draft's non-causal SWA metadata update of all its SWA groups in
one launch (gfx950).

`DraftModelSpeculator._update_draft_decode_metadata` runs, for each SWA group,
`compute_token_to_req_indices` and `swa_decode_meta.launch` (2 launches, so 6
for the 3 draft layers) inside the draft FULL graph. Here program g writes group
g: the token-to-request map and the body of `swa_group_meta` with the
non-causal window, the same arithmetic as `swa_decode_meta._decode_swa_meta_kernel`
on one program. The python tail of `swa_decode_meta.update` (tile scheduler,
index cache) runs as before. A batch that this file does not take is left to the
per-group update.
"""

from typing import Any

import torch

from vllm.models.deepseek_v41.amd.mono.swa_group_meta import (
    GROUPS_MAX_ROWS,
    TAIL_BLOCK,
    _decode_swa_meta_body,
)
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.metadata import _token_request

_tables: dict[tuple, torch.Tensor] = {}

# Fields of a group's row in the table of `_draft_swa_groups_kernel`.
FIELDS = 14


@triton.jit(do_not_specialize=["num_tokens", "num_reqs"])
def _draft_swa_groups_kernel(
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
    block_table, block_table_stride, replay_start, window_size, block_size,
    token_to_req)."""
    row = table_ptr + tl.program_id(0) * FIELDS
    token_to_req_ptr = tl.load(row + 13).to(tl.pointer_type(tl.int32))
    rows = tl.arange(0, ROWS)
    in_batch = rows < num_tokens
    req = tl.where(in_batch, _token_request(query_start_loc_ptr, rows, num_reqs), 0)
    tl.store(token_to_req_ptr + rows, req, mask=in_batch)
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
        True,
        True,
    )


def _launch(items, query_start_loc, seq_lens, num_tokens) -> None:
    """items: (builder, metadata) of each group, with one index width."""
    width = items[0][1].decode_swa_indices.shape[-1]
    rows = tuple(
        (
            m.slot_mapping.data_ptr(),
            m.is_valid_token.data_ptr(),
            m.decode_swa_indices.data_ptr(),
            m.decode_swa_indices.stride(0),
            b.decode_swa_lens.data_ptr(),
            b.decode_swa_lens.shape[0],
            b.decode_swa_ragged_indices_buffer.data_ptr(),
            b.decode_swa_ragged_indptr_buffer.data_ptr(),
            m.block_table.data_ptr(),
            m.block_table.stride(0),
            m.replay_start.data_ptr(),
            b.window_size,
            b.block_size,
            m.token_to_req_indices.data_ptr(),
        )
        for b, m in items
    )
    # Built on the first call, which the capture's warmup run makes.
    table = _tables.get(rows)
    if table is None:
        table = torch.tensor(rows, dtype=torch.int64, device=query_start_loc.device)
        _tables[rows] = table
    _draft_swa_groups_kernel[(len(items),)](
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


def _takes(builder: Any, metadata: Any) -> bool:
    """Whether a group's metadata is the plain non-causal decode block that
    `swa_decode_meta.update` refreshes on gfx950."""
    from vllm.models.deepseek_v41.amd.rocm import (
        DeepseekV41ROCMAiterSparseSWAMetadataBuilder,
    )

    noncausal = getattr(builder, "decode_swa_indices_noncausal", None)
    return (
        type(builder) is DeepseekV41ROCMAiterSparseSWAMetadataBuilder
        and metadata.num_decode_tokens > 0
        and noncausal is not None
        and metadata.replay_start is not None
        and metadata.decode_swa_indices.data_ptr() == noncausal.data_ptr()
        and metadata.token_to_req_indices.dtype == torch.int32
        and metadata.is_valid_token.dtype == torch.bool
        and metadata.slot_mapping.dtype == torch.int64
        and all(
            t.dtype == torch.int32
            for t in (
                metadata.block_table,
                metadata.replay_start,
                metadata.decode_swa_indices,
                builder.decode_swa_lens,
                builder.decode_swa_ragged_indices_buffer,
                builder.decode_swa_ragged_indptr_buffer,
            )
        )
        and metadata.is_valid_token.is_contiguous()
        and metadata.slot_mapping.is_contiguous()
        and metadata.token_to_req_indices.is_contiguous()
    )


def _tail(builder: Any, metadata: Any, num_tokens: int) -> None:
    """What `swa_decode_meta.update` does after its launch."""
    from vllm.v1.attention.backends.mla import sparse_swa

    tile_sched = builder.build_tile_scheduler(num_tokens)
    metadata.tile_sched_swaonly = tile_sched[sparse_swa._LAYER_TYPE_SWAONLY]
    metadata.tile_sched_c4a = tile_sched[sparse_swa._LAYER_TYPE_C4A]
    metadata.tile_sched_c128a = tile_sched[sparse_swa._LAYER_TYPE_C128A]
    metadata.tile_sched_c1a = tile_sched[sparse_swa._LAYER_TYPE_C1A]
    metadata.tile_sched_c2a = tile_sched[sparse_swa._LAYER_TYPE_C2A]
    metadata.flashinfer_sparse_index_cache.clear()


def update_groups(attn_groups: list[list[Any]], attn_metadata: dict[str, Any]) -> bool:
    """Refresh the draft's decode metadata of every group, the non-causal SWA
    groups in one launch. False, with nothing done, when fewer than two groups
    or a batch that these launches do not take."""
    taken, other = [], []
    for groups in attn_groups:
        for group in groups:
            builder = group.get_metadata_builder()
            metadata = attn_metadata[group.layer_names[0]]
            if _takes(builder, metadata):
                taken.append((group, builder, metadata))
            else:
                other.append(group)
    if len(taken) < 2:
        return False
    metadata0 = taken[0][2]
    num_tokens = metadata0.num_decode_tokens
    if not 0 < num_tokens <= GROUPS_MAX_ROWS or not all(
        m.num_decode_tokens == num_tokens
        and m.query_start_loc.data_ptr() == metadata0.query_start_loc.data_ptr()
        and m.seq_lens.data_ptr() == metadata0.seq_lens.data_ptr()
        and m.decode_swa_indices.shape[-1] == metadata0.decode_swa_indices.shape[-1]
        and b.window_size == taken[0][1].window_size
        and b.block_size == taken[0][1].block_size
        for _, b, m in taken
    ):
        return False
    for group in other:
        group.update_draft_decode_metadata(attn_metadata)
    _launch(
        [(b, m) for _, b, m in taken],
        metadata0.query_start_loc,
        metadata0.seq_lens,
        num_tokens,
    )
    for _, builder, metadata in taken:
        _tail(builder, metadata, num_tokens)
    return True
