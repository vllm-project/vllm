# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton `torch.ops._C.direct_dcp_a2a_lse_reduce` for ROCm.

Same symmetric buffers, epoch and signal protocol as the CUDA op, in two
launches:

`push`: one single-wave program per (token, block of heads) writes the token's
    head rows and FP32 LSEs to every rank's receive slot (tokens with an empty
    KV shard send LSE `-inf`). The last program advances the epoch and releases
    one signal per rank.
`combine`: one program per (token, block of local heads) waits for every
    source, then combines with the math of `_dcp_a2a_unpack_combine_kernel`,
    so the output equals `dcp_a2a_lse_reduce`'s bit for bit.
"""

from typing import Any

import torch

from vllm.model_executor.warmup.jit_warmup import WarmupChoices
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.triton_utils import tl, triton

# Below this many tokens, `dcp_a2a_lse_reduce` (pack, RCCL all-to-all, unpack)
# is faster (measured on MI455X, DCP4, 16 heads of 512 per rank).
MIN_NUM_TOKENS = 12
_PUSH_BLOCK_H = 16
# Heads x head_dim that one combine program reduces (8 heads of 512).
_COMBINE_ELEMS_PER_PROGRAM = 4096
# As the CUDA op's kSpinLimit: a missing signal then aborts the kernel.
_SPIN_LIMIT = 100_000_000


@triton.jit(
    do_not_specialize=[
        "num_seqs",
        "lse_stride_B",
        "lse_stride_H",
        "num_programs",
        "rank",
    ],
    # Scalar accesses only; their ubatch slices need not be 16-byte aligned.
    do_not_specialize_on_alignment=[
        "seq_lens_ptr",
        "query_start_loc_ptr",
        "signal_ptr",
        "peer_out_ptrs",
        "peer_lse_ptrs",
        "peer_signal_ptrs",
        "epoch_ptr",
        "counter_ptr",
    ],
)
def _push_kernel(
    out_ptr,
    lse_ptr,
    seq_lens_ptr,
    query_start_loc_ptr,
    num_seqs,
    out_stride_B,
    out_stride_H,
    out_stride_D,
    lse_stride_B,
    lse_stride_H,
    recv_ptr,
    recv_lse_ptr,
    signal_ptr,
    peer_out_ptrs,
    peer_lse_ptrs,
    peer_signal_ptrs,
    epoch_ptr,
    counter_ptr,
    num_programs,
    rank,
    MAX_TOKENS: tl.constexpr,
    N: tl.constexpr,
    N_POW2: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    H_PER_RANK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_MASK: tl.constexpr,
):
    # Launched with one wave per program, so the release below orders all of
    # the program's stores.
    token = tl.program_id(0).to(tl.int64)
    local_heads = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    head_mask = local_heads < H_PER_RANK
    dims = tl.arange(0, HEAD_DIM)

    row_is_empty = False
    if HAS_MASK:
        # The token's sequence: the last one that starts at or before it.
        lo = 0
        hi = num_seqs
        while lo < hi:
            mid = (lo + hi) // 2
            if tl.load(query_start_loc_ptr + mid) <= token:
                lo = mid + 1
            else:
                hi = mid
        seq_len = tl.load(seq_lens_ptr + tl.maximum(lo - 1, 0))
        num_rows = tl.load(query_start_loc_ptr + num_seqs)
        row_is_empty = (token >= num_rows) | (seq_len == 0)

    epoch = tl.load(epoch_ptr) + 1
    parity = epoch & 1
    # (slot, source = this rank, token, heads) in every destination's buffers.
    item = ((parity * N + rank) * MAX_TOKENS + token) * H_PER_RANK + local_heads
    # Peers are reached as offsets from this rank's buffers, which keeps the
    # stores typed and 16-byte aligned (the symmetric buffers are page-aligned).
    out_base = tl.load(peer_out_ptrs + rank)
    lse_base = tl.load(peer_lse_ptrs + rank)
    for dst in tl.static_range(N):
        dst_out = recv_ptr + tl.multiple_of(
            (tl.load(peer_out_ptrs + dst) - out_base) // 2, 64
        )
        dst_lse = recv_lse_ptr + tl.multiple_of(
            (tl.load(peer_lse_ptrs + dst) - lse_base) // 4, 64
        )
        src_heads = dst * H_PER_RANK + local_heads
        rows = tl.load(
            out_ptr
            + token * out_stride_B
            + src_heads[:, None] * out_stride_H
            + dims[None, :] * out_stride_D,
            mask=head_mask[:, None],
        )
        tl.store(
            dst_out + item[:, None] * HEAD_DIM + dims[None, :],
            rows,
            mask=head_mask[:, None],
        )
        lse = tl.load(
            lse_ptr + token * lse_stride_B + src_heads * lse_stride_H,
            mask=head_mask,
        ).to(tl.float32)
        if HAS_MASK:
            lse = tl.where(row_is_empty, -float("inf"), lse)
        tl.store(dst_lse + item, lse, mask=head_mask)

    # Each program releases its stores with its count; the last one acquires
    # them all, advances the epoch and signals every rank, one lane per rank.
    done = tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="sys")
    if done == num_programs - 1:
        tl.atomic_xchg(counter_ptr, 0, sem="relaxed", scope="gpu")
        tl.store(epoch_ptr, epoch)
        dsts = tl.arange(0, N_POW2)
        dst_mask = dsts < N
        signal_offsets = (
            tl.load(peer_signal_ptrs + dsts, mask=dst_mask, other=0)
            - tl.load(peer_signal_ptrs + rank)
        ) // 4
        tl.atomic_xchg(
            signal_ptr + signal_offsets + parity * N + rank,
            tl.full([N_POW2], 0, tl.int32) + epoch.to(tl.int32),
            mask=dst_mask,
            sem="release",
            scope="sys",
        )


@triton.jit(do_not_specialize_on_alignment=["signal_ptr", "epoch_ptr"])
def _combine_kernel(
    recv_ptr,
    recv_lse_ptr,
    signal_ptr,
    epoch_ptr,
    out_ptr,
    out_stride_B,
    out_stride_H,
    out_stride_D,
    MAX_TOKENS: tl.constexpr,
    N: tl.constexpr,
    N_POW2: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    H_PER_RANK: tl.constexpr,
    BLOCK_H: tl.constexpr,
    IS_BASE_E: tl.constexpr,
    SPIN_LIMIT: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    heads = tl.program_id(1).to(tl.int64) * BLOCK_H + tl.arange(0, BLOCK_H)
    head_mask = heads < H_PER_RANK
    dims = tl.arange(0, HEAD_DIM)

    epoch = tl.load(epoch_ptr)
    parity = epoch & 1
    # One lane per source: each poll reads the N signals at once.
    srcs = tl.arange(0, N_POW2)
    src_mask = srcs < N
    signals = signal_ptr + parity * N + srcs
    seen = tl.atomic_add(signals, 0, mask=src_mask, sem="acquire", scope="sys")
    arrived = tl.sum(((seen == epoch.to(tl.int32)) & src_mask).to(tl.int32), axis=0)
    spins = tl.cast(0, tl.int32)
    while (arrived < N) & (spins < SPIN_LIMIT):
        seen = tl.atomic_add(signals, 0, mask=src_mask, sem="acquire", scope="sys")
        arrived = tl.sum(((seen == epoch.to(tl.int32)) & src_mask).to(tl.int32), axis=0)
        spins += 1
    if arrived < N:
        tl.inline_asm_elementwise(
            "s_trap 2", "=v,v", [arrived], dtype=tl.int32, is_pure=False, pack=1
        )

    # `_dcp_a2a_unpack_combine_kernel`'s math, with the LSEs sent as FP32.
    items = (parity * N * MAX_TOKENS + token) * H_PER_RANK + heads
    lse_max = tl.full([BLOCK_H], -float("inf"), tl.float32)
    for src in tl.static_range(N):
        lse = tl.load(
            recv_lse_ptr + items + src * MAX_TOKENS * H_PER_RANK, mask=head_mask
        )
        lse = tl.where((lse != lse) | (lse == float("inf")), -float("inf"), lse)
        lse_max = tl.maximum(lse_max, lse)
    lse_max = tl.where(lse_max == -float("inf"), 0.0, lse_max)

    lse_sum = tl.zeros([BLOCK_H], tl.float32)
    for src in tl.static_range(N):
        lse = tl.load(
            recv_lse_ptr + items + src * MAX_TOKENS * H_PER_RANK, mask=head_mask
        )
        lse = tl.where((lse != lse) | (lse == float("inf")), -float("inf"), lse)
        if IS_BASE_E:
            lse_sum += tl.exp(lse - lse_max)
        else:
            lse_sum += tl.exp2(lse - lse_max)
    global_lse = (tl.log(lse_sum) if IS_BASE_E else tl.log2(lse_sum)) + lse_max

    acc = tl.zeros([BLOCK_H, HEAD_DIM], dtype=tl.float32)
    for src in tl.static_range(N):
        src_items = items + src * MAX_TOKENS * H_PER_RANK
        lse = tl.load(recv_lse_ptr + src_items, mask=head_mask)
        lse = tl.where((lse != lse) | (lse == float("inf")), -float("inf"), lse)
        weight = tl.exp(lse - global_lse) if IS_BASE_E else tl.exp2(lse - global_lse)
        weight = tl.where(weight != weight, 0.0, weight)
        rows = tl.load(
            recv_ptr + src_items[:, None] * HEAD_DIM + dims[None, :],
            mask=head_mask[:, None],
        ).to(tl.float32)
        rows = tl.where(weight[:, None] == 0.0, 0.0, rows)
        acc += rows * weight[:, None]

    tl.store(
        out_ptr
        + token * out_stride_B
        + heads[:, None] * out_stride_H
        + dims[None, :] * out_stride_D,
        acc,
        mask=head_mask[:, None],
    )


class _RawPtr:
    """A buffer's address as a typed Triton pointer argument. Triton's ROCm
    backend gives a tensor 32-bit buffer offsets sized by its storage; a
    non-tensor argument keeps 64-bit addressing, which the peer offsets need."""

    def __init__(self, tensor: Any) -> None:
        self.ptr = tensor.data_ptr()
        self.dtype = tensor.dtype

    def data_ptr(self) -> int:
        return self.ptr


def _push_warmup_inputs(
    *,
    dtype: torch.dtype,
    heads_per_rank: int,
    head_dim: int,
    world_size: int,
    max_num_tokens: int,
) -> dict[str, Any]:
    # The receive buffers and pointer tables only key by dtype and alignment.
    num_heads = world_size * heads_per_rank
    return dict(
        partial_output=TritonWarmupTensor(dtype, shape=(1, num_heads, head_dim)),
        partial_lse=TritonWarmupTensor(
            WarmupChoices(torch.float32, dtype), shape=(1, num_heads)
        ),
        seq_lens=TritonWarmupTensor(torch.int32),
        query_start_loc=TritonWarmupTensor(torch.int32),
        peer_output_ptrs=TritonWarmupTensor(torch.int64),
        peer_lse_ptrs=TritonWarmupTensor(torch.int64),
        peer_signal_ptrs=TritonWarmupTensor(torch.int64),
        received_output=TritonWarmupTensor(dtype),
        received_lse=TritonWarmupTensor(torch.float32),
        received_signal=TritonWarmupTensor(torch.int32),
        epoch=TritonWarmupTensor(torch.int64),
        counter=TritonWarmupTensor(torch.int32),
        has_mask=WarmupChoices(False, True),
        world_size=world_size,
        rank=0,
        max_num_tokens=max_num_tokens,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_push_kernel, warmup_inputs=_push_warmup_inputs
)
def _push(
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    seq_lens: torch.Tensor,
    query_start_loc: torch.Tensor,
    peer_output_ptrs: torch.Tensor,
    peer_lse_ptrs: torch.Tensor,
    peer_signal_ptrs: torch.Tensor,
    received_output: torch.Tensor,
    received_lse: torch.Tensor,
    received_signal: torch.Tensor,
    epoch: torch.Tensor,
    counter: torch.Tensor,
    *,
    has_mask: bool,
    world_size: int,
    rank: int,
    max_num_tokens: int,
) -> DispatchSpec:
    num_tokens, num_heads, head_dim = partial_output.shape
    heads_per_rank = num_heads // world_size
    grid = (num_tokens, triton.cdiv(heads_per_rank, _PUSH_BLOCK_H))
    return grid, dict(
        out_ptr=partial_output,
        lse_ptr=partial_lse,
        seq_lens_ptr=seq_lens,
        query_start_loc_ptr=query_start_loc,
        num_seqs=seq_lens.shape[0] if has_mask else 0,
        out_stride_B=partial_output.stride(0),
        out_stride_H=partial_output.stride(1),
        out_stride_D=partial_output.stride(2),
        lse_stride_B=partial_lse.stride(0),
        lse_stride_H=partial_lse.stride(1),
        recv_ptr=_RawPtr(received_output),
        recv_lse_ptr=_RawPtr(received_lse),
        signal_ptr=_RawPtr(received_signal),
        peer_out_ptrs=peer_output_ptrs,
        peer_lse_ptrs=peer_lse_ptrs,
        peer_signal_ptrs=peer_signal_ptrs,
        epoch_ptr=epoch,
        counter_ptr=counter,
        num_programs=grid[0] * grid[1],
        rank=rank,
        MAX_TOKENS=max_num_tokens,
        N=world_size,
        N_POW2=triton.next_power_of_2(world_size),
        HEAD_DIM=head_dim,
        H_PER_RANK=heads_per_rank,
        BLOCK_H=_PUSH_BLOCK_H,
        HAS_MASK=has_mask,
        num_warps=1,
    )


def _combine_warmup_inputs(
    *,
    dtype: torch.dtype,
    heads_per_rank: int,
    head_dim: int,
    world_size: int,
    max_num_tokens: int,
    is_lse_base_on_e: bool,
) -> dict[str, Any]:
    return dict(
        received_output=TritonWarmupTensor(dtype),
        received_lse=TritonWarmupTensor(torch.float32),
        received_signal=TritonWarmupTensor(torch.int32),
        epoch=TritonWarmupTensor(torch.int64),
        combined_output=TritonWarmupTensor(dtype, shape=(1, heads_per_rank, head_dim)),
        world_size=world_size,
        max_num_tokens=max_num_tokens,
        is_lse_base_on_e=is_lse_base_on_e,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_combine_kernel, warmup_inputs=_combine_warmup_inputs
)
def _combine(
    received_output: torch.Tensor,
    received_lse: torch.Tensor,
    received_signal: torch.Tensor,
    epoch: torch.Tensor,
    combined_output: torch.Tensor,
    *,
    world_size: int,
    max_num_tokens: int,
    is_lse_base_on_e: bool,
) -> DispatchSpec:
    num_tokens, heads_per_rank, head_dim = combined_output.shape
    block_h = min(
        triton.next_power_of_2(heads_per_rank),
        max(1, _COMBINE_ELEMS_PER_PROGRAM // head_dim),
    )
    grid = (num_tokens, triton.cdiv(heads_per_rank, block_h))
    return grid, dict(
        recv_ptr=_RawPtr(received_output),
        recv_lse_ptr=_RawPtr(received_lse),
        signal_ptr=_RawPtr(received_signal),
        epoch_ptr=epoch,
        out_ptr=combined_output,
        out_stride_B=combined_output.stride(0),
        out_stride_H=combined_output.stride(1),
        out_stride_D=combined_output.stride(2),
        MAX_TOKENS=max_num_tokens,
        N=world_size,
        N_POW2=triton.next_power_of_2(world_size),
        HEAD_DIM=head_dim,
        H_PER_RANK=heads_per_rank,
        BLOCK_H=block_h,
        IS_BASE_E=is_lse_base_on_e,
        SPIN_LIMIT=_SPIN_LIMIT,
    )


def register_warmup(
    dtype: torch.dtype,
    heads_per_rank: int,
    head_dim: int,
    world_size: int,
    max_num_tokens: int,
    is_lse_base_on_e: bool,
) -> None:
    shape = dict(
        dtype=dtype,
        heads_per_rank=heads_per_rank,
        head_dim=head_dim,
        world_size=world_size,
        max_num_tokens=max_num_tokens,
    )
    _push.register_warmup(**shape)
    _combine.register_warmup(**shape, is_lse_base_on_e=is_lse_base_on_e)


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(f"Triton direct DCP A2A: {message}")


def _is_int32_vector(tensor: torch.Tensor) -> bool:
    return tensor.dim() == 1 and tensor.stride(0) == 1 and tensor.dtype == torch.int32


def direct_dcp_a2a_lse_reduce_triton(
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    seq_lens: torch.Tensor | None,
    query_start_loc: torch.Tensor | None,
    peer_output_ptrs: torch.Tensor,
    peer_lse_ptrs: torch.Tensor,
    peer_signal_ptrs: torch.Tensor,
    received_output: torch.Tensor,
    received_lse: torch.Tensor,
    received_signal: torch.Tensor,
    epoch: torch.Tensor,
    combined_output: torch.Tensor,
    world_size: int,
    rank: int,
    max_num_tokens: int,
    is_lse_base_on_e: bool,
    *,
    counter: torch.Tensor,
) -> None:
    """`torch.ops._C.direct_dcp_a2a_lse_reduce` with the same arguments.

    `counter` is a zero-initialized int32 `[1]` tensor that the push leaves at
    zero. The peer tables must hold page-aligned addresses, as symmetric memory
    gives them. The caller's inputs are checked (metadata only), as a bad shape
    would write into peer memory.
    """
    num_tokens, heads_per_rank, head_dim = combined_output.shape
    _check(
        0 < num_tokens <= max_num_tokens
        and partial_output.dtype in (torch.float16, torch.bfloat16)
        and partial_output.shape == (num_tokens, world_size * heads_per_rank, head_dim),
        "partial output must be FP16 or BF16 [T, H, D] with 0 < T <= the "
        "workspace's tokens",
    )
    _check(
        head_dim == triton.next_power_of_2(head_dim),
        "head_dim must be a power of two",
    )
    _check(
        partial_lse.shape == partial_output.shape[:2],
        "LSE must be [T, H]",
    )
    _check(
        combined_output.dtype == received_output.dtype == partial_output.dtype
        and combined_output.is_contiguous(),
        "combined output and receive buffer must match the partial output's "
        "dtype, and the combined output must be contiguous",
    )
    _check(
        (seq_lens is None) == (query_start_loc is None),
        "seq_lens and query_start_loc must be provided together",
    )
    has_mask = seq_lens is not None and query_start_loc is not None
    if has_mask:
        _check(
            _is_int32_vector(seq_lens)
            and _is_int32_vector(query_start_loc)
            and seq_lens.shape[0] > 0
            and query_start_loc.shape[0] == seq_lens.shape[0] + 1,
            "seq_lens [S > 0] and query_start_loc [S + 1] must be contiguous int32",
        )
    else:
        seq_lens = query_start_loc = counter
    _push(
        partial_output,
        partial_lse,
        seq_lens,
        query_start_loc,
        peer_output_ptrs,
        peer_lse_ptrs,
        peer_signal_ptrs,
        received_output,
        received_lse,
        received_signal,
        epoch,
        counter,
        has_mask=has_mask,
        world_size=world_size,
        rank=rank,
        max_num_tokens=max_num_tokens,
    )
    _combine(
        received_output,
        received_lse,
        received_signal,
        epoch,
        combined_output,
        world_size=world_size,
        max_num_tokens=max_num_tokens,
        is_lse_base_on_e=is_lse_base_on_e,
    )
