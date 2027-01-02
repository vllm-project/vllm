# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.triton_utils import tl, triton

_BLOCK_S = 128


@triton.jit(do_not_specialize=["num_seqs", "lse_stride_row"])
def _mask_dcp_empty_shards_kernel(
    lse_ptr,  # [num_rows, num_heads]
    seq_lens_ptr,  # [num_seqs]
    query_start_loc_ptr,  # [num_seqs + 1], non-decreasing
    num_seqs,
    num_heads,
    lse_stride_row,
    lse_stride_head,
    seq_lens_stride,
    query_start_loc_stride,
    BLOCK_S: tl.constexpr,
    NUM_HEADS_PADDED: tl.constexpr,
):
    row = tl.program_id(0)

    s_offsets = tl.arange(0, BLOCK_S)
    seq_idx = 0
    for s_start in range(0, num_seqs, BLOCK_S):
        seqs = s_start + s_offsets
        in_range = seqs < num_seqs
        boundaries = tl.load(
            query_start_loc_ptr + (seqs + 1) * query_start_loc_stride,
            mask=in_range,
            other=0,
        )
        seq_idx += tl.sum(((boundaries <= row) & in_range).to(tl.int32), axis=0)
    seq_idx = tl.minimum(seq_idx, num_seqs - 1)

    num_valid_rows = tl.load(query_start_loc_ptr + num_seqs * query_start_loc_stride)
    seq_len = tl.load(seq_lens_ptr + seq_idx * seq_lens_stride)
    row_is_empty = (row >= num_valid_rows) | (seq_len == 0)

    head_offsets = tl.arange(0, NUM_HEADS_PADDED)
    tl.store(
        lse_ptr + row.to(tl.int64) * lse_stride_row + head_offsets * lse_stride_head,
        tl.full([NUM_HEADS_PADDED], float("-inf"), lse_ptr.dtype.element_ty),
        mask=row_is_empty & (head_offsets < num_heads),
    )


def mask_dcp_empty_shards_triton_(
    lse: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
) -> None:
    """Set `lse[row, :] = -inf` for every row past `query_start_loc[-1]` or owned
    by a sequence with `seq_lens == 0` on this DCP rank.
    """
    assert lse.ndim == 2, (
        f"Expected a [num_rows, num_heads] LSE, got shape {tuple(lse.shape)}"
    )
    assert seq_lens.device == lse.device and query_start_loc.device == lse.device, (
        f"Expected seq_lens ({seq_lens.device}) and query_start_loc "
        f"({query_start_loc.device}) on the LSE device ({lse.device})"
    )
    num_seqs = seq_lens.shape[0]
    if num_seqs == 0:
        lse.fill_(float("-inf"))
        return
    num_rows, num_heads = lse.shape
    if num_rows == 0 or num_heads == 0:
        return
    _mask_dcp_empty_shards_kernel[(num_rows,)](
        lse,
        seq_lens,
        query_start_loc,
        num_seqs,
        num_heads,
        lse.stride(0),
        lse.stride(1),
        seq_lens.stride(0),
        query_start_loc.stride(0),
        BLOCK_S=_BLOCK_S,
        NUM_HEADS_PADDED=triton.next_power_of_2(num_heads),
        num_warps=1,
    )
