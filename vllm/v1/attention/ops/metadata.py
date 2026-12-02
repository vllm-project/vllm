# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-side request mapping and sparse indexer metadata."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _token_request(query_start_loc, token, num_reqs):
    lo = tl.full(token.shape, 0, tl.int32)
    hi = tl.full(token.shape, num_reqs, tl.int32)
    while tl.sum((lo < hi).to(tl.int32), 0) > 0:
        mid = (lo + hi) // 2
        end = tl.load(query_start_loc + mid + 1, mid < num_reqs, other=0x7FFFFFFF)
        right = (lo < hi) & (end <= token)
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where((lo < hi) & ~right, mid, hi)
    return tl.minimum(lo, num_reqs - 1)


@triton.jit(do_not_specialize=["num_reqs", "num_mapped", "num_tokens"])
def _token_request_mapping_kernel(
    query_start_loc, output, num_reqs, num_mapped, num_tokens
):
    token = tl.program_id(0) * 256 + tl.arange(0, 256)
    req = _token_request(query_start_loc, token, num_reqs)
    tl.store(output + token, tl.where(token < num_mapped, req, 0), token < num_tokens)


def compute_token_to_req_indices(
    query_start_loc: torch.Tensor,
    out: torch.Tensor,
    num_mapped_tokens: int,
    num_tokens: int,
) -> torch.Tensor:
    """Map each of the first `num_tokens` tokens to its request index.

    Reads only the device `query_start_loc`, so it is safe to record in a
    CUDA graph. Tokens at or past `num_mapped_tokens` are mapped to 0.
    """
    _token_request_mapping_kernel[((num_tokens + 255) // 256,)](
        query_start_loc,
        out,
        query_start_loc.shape[0] - 1,
        num_mapped_tokens,
        num_tokens,
        num_warps=4,
    )
    return out[:num_tokens]


@triton.jit
def _floor_div(a, b):
    """Python (and torch) floor division by a positive `b`."""
    q = a // b
    return tl.where((q * b != a) & (a < 0), q - 1, q)


@triton.jit
def _dcp_local_seq_len(length, dcp_size, dcp_rank, interleave):
    """`get_dcp_local_seq_lens` of one length, op for op."""
    base = _floor_div(_floor_div(length, interleave), dcp_size) * interleave
    rem = length - base * dcp_size - dcp_rank * interleave
    return base + tl.minimum(tl.maximum(rem, 0), interleave)


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "num_tokens",
        "capacity",
        "input_stride",
        "output_stride",
        "dcp_size",
        "dcp_rank",
        "interleave",
    ]
)
def _indexer_decode_metadata_kernel(
    query_start_loc,
    seq_lens,
    block_table,
    output_seq_lens,
    output_block_table,
    decode_lens,
    indices,
    per_req_lens,
    num_reqs,
    num_tokens,
    capacity,
    input_stride,
    output_stride,
    BLOCK_COLS: tl.constexpr,
    global_seq_lens=None,
    dcp_size=1,
    dcp_rank=0,
    interleave=1,
    DCP_LOCALIZE: tl.constexpr = False,
    WRITE_GLOBAL: tl.constexpr = False,
):
    """With `DCP_LOCALIZE`, `output_seq_lens` holds each token's causal length
    localized to DCP rank `dcp_rank` of `dcp_size` (`get_dcp_local_seq_lens`)
    and, with `WRITE_GLOBAL`, `global_seq_lens` the global one."""
    token = tl.program_id(0)
    cols = tl.arange(0, triton.next_power_of_2(BLOCK_COLS))
    actual_tokens = tl.load(query_start_loc + num_reqs)
    if token < num_tokens:
        req = _token_request(query_start_loc, tl.full((1,), token, tl.int32), num_reqs)
        req = tl.sum(req, 0)
        valid = token < actual_tokens
        start = tl.load(query_start_loc + req)
        end = tl.load(query_start_loc + req + 1)
        seq = tl.load(seq_lens + req)
        length = tl.where(valid, seq - (end - start) + token - start + 1, 0)
        if WRITE_GLOBAL:
            tl.store(global_seq_lens + token, length)
        if DCP_LOCALIZE:
            length = _dcp_local_seq_len(length, dcp_size, dcp_rank, interleave)
        tl.store(output_seq_lens + token, length)
        tl.store(decode_lens + token, 1)
        tl.store(
            indices + token, tl.where(valid, req, num_reqs + token - actual_tokens)
        )
        blocks = tl.load(
            block_table + req.to(tl.int64) * input_stride + cols,
            valid & (cols < BLOCK_COLS),
            other=0,
        )
        tl.store(
            output_block_table + token.to(tl.int64) * output_stride + cols,
            blocks,
            cols < BLOCK_COLS,
        )
    else:
        tail = num_tokens + (token - num_tokens) * 256 + tl.arange(0, 256)
        tl.store(output_seq_lens + tail, 0, tail < capacity)
    if token < num_reqs:
        start = tl.load(query_start_loc + token)
        end = tl.load(query_start_loc + token + 1)
        tl.store(per_req_lens + token, end - start)
