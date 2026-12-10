# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ShardQ: Ulysses-style sequence sharding of sparse-MLA prefill under TP.

TP shards Q by heads, so every rank runs the indexer for all tokens and the
sparse-MLA kernel pads its few local heads. ShardQ gives each TP rank a slice of
the query tokens instead: the indexer scores only the rank's tokens, an
all-to-all moves Q from [T, H / tp, D] to [T_rank, H, D], attention runs with
all heads over the replicated KV cache, and a second all-to-all restores
[T, H / tp, D_v]. Each request's tokens fold into ``2 * tp`` pieces; rank ``r``
owns pieces ``r`` and ``2 * tp - 1 - r``, which balances the causal indexer.

Both exchanges push rows straight into peers' symmetric-memory buffers with
one Triton kernel, or fall back to NCCL when the TP group has no symmetric
memory.
"""

import functools
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.distributed as dist

from vllm.distributed.parallel_state import get_tp_group
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
    triton_scalar_specialization_rep,
)
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.cp_common import direct_cp_enabled, symm_mem


@dataclass
class ShardQSplit:
    """This step's token split over the TP group."""

    world: int
    rank: int
    # Tokens per rank.
    counts: list[int]
    # Every rank's tokens, concatenated in rank order: [num_tokens].
    rank_order: torch.Tensor
    # This rank's tokens (a view of ``rank_order``), ascending.
    local_idx: torch.Tensor
    # This rank's tokens on the host, for per-chunk bounds.
    local_idx_cpu: np.ndarray
    # Destination rank and position there of each ``rank_order`` row.
    row_peer: torch.Tensor
    row_pos: torch.Tensor
    # Symmetric-memory (source offsets, destination addresses) per exchange,
    # built once per step and shape.
    sm_rows: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict, repr=False
    )

    @property
    def num_local(self) -> int:
        return self.counts[self.rank]


def fold_split(query_start_loc: np.ndarray, world: int) -> list[np.ndarray]:
    """Each rank's token ids under the per-request two-piece fold."""
    pieces = 2 * world
    starts, lens = query_start_loc[:-1], np.diff(query_start_loc)
    bounds = starts[:, None] + (np.arange(pieces + 1) * lens[:, None]) // pieces
    out = []
    for rank in range(world):
        mirror = pieces - 1 - rank
        ranges = [np.empty(0, np.int64)]
        for b in bounds:
            ranges.append(np.arange(b[rank], b[rank + 1]))
            ranges.append(np.arange(b[mirror], b[mirror + 1]))
        # Ascending: a request's mirror piece follows its front piece.
        out.append(np.concatenate(ranges).astype(np.int64))
    return out


def make_shardq_split(
    query_start_loc: np.ndarray, world: int, rank: int, device: torch.device
) -> ShardQSplit:
    per_rank = fold_split(query_start_loc, world)
    counts = [len(x) for x in per_rank]
    host = torch.from_numpy(
        np.stack(
            (
                np.concatenate(per_rank),
                np.repeat(np.arange(world), counts),
                np.concatenate([np.arange(n) for n in counts]),
            )
        )
    )
    if device.type == "cuda":
        host = host.pin_memory()
    rank_order, row_peer, row_pos = host.to(device, non_blocking=True)
    start = sum(counts[:rank])
    return ShardQSplit(
        world=world,
        rank=rank,
        counts=counts,
        rank_order=rank_order,
        local_idx=rank_order[start : start + counts[rank]],
        local_idx_cpu=per_rank[rank],
        row_peer=row_peer,
        row_pos=row_pos,
    )


def maybe_build_shardq_split(
    query_start_loc_cpu: torch.Tensor,
    num_reqs: int,
    num_tokens: int,
    min_tokens: int,
    device: torch.device,
) -> ShardQSplit | None:
    """The split of a prefill-only step, or None when it is too small.

    Every TP rank derives the same answer from the same batch.
    """
    if num_tokens < min_tokens:
        return None
    qsl = query_start_loc_cpu[: num_reqs + 1].numpy().astype(np.int64)
    if qsl[-1] != num_tokens:
        return None
    tp = get_tp_group()
    return make_shardq_split(qsl, tp.world_size, tp.rank_in_group, device)


def indexer_rows(
    split: ShardQSplit, num_decode_tokens: int
) -> tuple[np.ndarray, torch.Tensor]:
    """Rows the indexer scores for a step whose prefill tokens follow
    ``num_decode_tokens`` head-sharded decode tokens, ascending on the host and
    on ``split``'s device.

    Every rank scores every decode row and its own prefill rows, and writes
    the top-k of the p-th row to buffer row p: decode rows stay in place, and
    this rank's prefill rows follow them compactly.
    """
    host = np.concatenate(
        (np.arange(num_decode_tokens), split.local_idx_cpu + num_decode_tokens)
    )
    device = split.local_idx.device
    rows = torch.cat(
        (
            torch.arange(num_decode_tokens, device=device),
            split.local_idx + num_decode_tokens,
        )
    )
    return host, rows


def max_rank_tokens(max_tokens: int, max_reqs: int, world: int) -> int:
    """The most tokens a rank owns in a step of ``max_tokens`` tokens over
    ``max_reqs`` requests: two pieces of ceil(n / (2 * world)) per request."""
    return min(max_tokens, -(-max_tokens // world) + 2 * max_reqs)


def reserve_shardq_buffers(
    max_tokens: int,
    max_reqs: int,
    num_local_heads: int,
    qk_dim: int,
    v_dim: int,
    q_dtype: torch.dtype,
    out_dtype: torch.dtype,
    device: torch.device,
    padded_heads: int | None = None,
) -> None:
    """Allocate the exchange buffers of a worst-case step in the memory profile.

    Profile runs never build a ``ShardQSplit``. Symmetric-memory buffers live
    outside the torch caching allocator for good, so they are allocated here at
    their largest size and counted as non-torch memory; NCCL buffers are
    per-call transients, reserved inside the profiled peak instead.

    ``qk_dim`` and ``v_dim`` are the MQA query and output widths;
    ``padded_heads`` is that of ``shard_q``.
    """
    world = get_tp_group().world_size
    q_heads = _q_heads(world * num_local_heads, padded_heads)
    q_rows = max_rank_tokens(max_tokens, max_reqs, world)
    q_numel = q_rows * q_heads * qk_dim
    out_numel = max_tokens * num_local_heads * v_dim
    if _use_sm(None):
        group = get_tp_group().device_group
        _symm_buffer(
            group, _q_role(world * num_local_heads, q_heads), q_numel, q_dtype, device
        )
        _symm_buffer(group, "out", out_numel, out_dtype, device)
    else:
        # Send and receive buffers of both exchanges.
        nbytes = q_numel * q_dtype.itemsize + out_numel * out_dtype.itemsize
        _ = torch.empty(2 * nbytes, dtype=torch.uint8, device=device)


class PushRowsKernel(VllmTritonJitKernel["PushRowsKernel.CompileKey"]):
    """Copy ``width`` elements per row from ``src`` to absolute peer addresses."""

    BLOCK = 1024

    @dataclass(frozen=True)
    class CompileKey:
        dtype: torch.dtype
        # Triton specializes the row width (1, multiples of 16, others) and
        # the source address (16-byte aligned or not).
        width: int
        src_aligned: bool

    @staticmethod
    @triton.jit
    def kernel(src, src_offsets, dst_addresses, width, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mask = col < width
        source = tl.load(src_offsets + row)
        dst = tl.load(dst_addresses + row).to(tl.pointer_type(src.dtype.element_ty))
        tl.store(dst + col, tl.load(src + source + col, mask=mask), mask=mask)

    def dispatch(  # type: ignore[override]
        self, *, dtype: torch.dtype, width: int, src_aligned: bool
    ) -> CompileKey:
        return self.CompileKey(
            dtype=dtype,
            width=triton_scalar_specialization_rep(width),
            src_aligned=src_aligned,
        )

    def get_warmup_keys(  # type: ignore[override]
        self, *, rows: tuple[tuple[torch.dtype, int], ...]
    ) -> list[CompileKey]:
        """Keys of exchanges of rows of ``width`` elements of ``dtype``, for
        each ``(dtype, width)`` of ``rows``. A source of whole 16-byte rows
        starts aligned, at any row."""
        keys = []
        for dtype, width in rows:
            aligned = width * dtype.itemsize % 16 == 0
            for src_aligned in dict.fromkeys((True, aligned)):
                keys.append(
                    self.dispatch(dtype=dtype, width=width, src_aligned=src_aligned)
                )
        return keys

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        return dict(
            src=TritonWarmupTensor(compile_key.dtype, aligned=compile_key.src_aligned),
            src_offsets=TritonWarmupTensor(torch.int64),
            dst_addresses=TritonWarmupTensor(torch.int64),
            width=compile_key.width,
        )

    @kernel_launcher
    def __call__(
        self,
        src: torch.Tensor,
        src_offsets: torch.Tensor,
        dst_addresses: torch.Tensor,
        width: int,
    ) -> LaunchSpec:
        return (src_offsets.shape[0], triton.cdiv(width, self.BLOCK)), dict(
            BLOCK=self.BLOCK
        )


PUSH_ROWS_KERNEL = PushRowsKernel()


@triton.jit
def _peer_shard_q_kernel(
    q,
    stride,
    token_ids,
    owners,
    positions,
    peers,
    dst_stride,
    dst_col,
    width,
    num_rows,
    row_offset,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) + row_offset
    row = tl.where(row < num_rows, row, row - num_rows)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(token_ids + row).to(tl.int64)
    owner = tl.load(owners + row)
    pos = tl.load(positions + row).to(tl.int64)
    dst = tl.load(peers + owner).to(tl.pointer_type(q.dtype.element_ty))
    values = tl.load(q + token * stride + col, col < width, other=0)
    tl.store(dst + pos * dst_stride + dst_col + col, values, col < width)


@triton.jit(do_not_specialize=["leading"])
def _peer_unshard_out_kernel(
    out,
    stride,
    token_ids,
    peers,
    leading,
    world,
    width,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    token = (row // world).to(tl.int64)
    peer = row % world
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    dst_token = tl.load(token_ids + token).to(tl.int64) + leading
    dst = tl.load(peers + peer).to(tl.pointer_type(out.dtype.element_ty))
    values = tl.load(out + token * stride + peer * width + col, col < width, other=0)
    tl.store(dst + dst_token * width + col, values, col < width)


@dataclass
class _SymmBuffer:
    storage: torch.Tensor
    handle: object
    # Every rank's buffer address, [world].
    peer_ptrs: torch.Tensor


# Grown geometrically; outgrown buffers stay alive for queued kernels.
_buffers: dict[tuple, _SymmBuffer] = {}
_retired: list[_SymmBuffer] = []


def _q_heads(num_heads: int, padded_heads: int | None) -> int:
    assert padded_heads is None or padded_heads >= num_heads
    return num_heads if padded_heads is None else padded_heads


def _q_role(num_heads: int, q_heads: int) -> str:
    # Padded query rows have their own buffer, zeroed once: no exchange writes
    # the padding heads, so they stay zero.
    return "q" if q_heads == num_heads else f"q_pad{q_heads}"


def _symm_buffer(
    group: dist.ProcessGroup, role: str, numel: int, dtype: torch.dtype, device
) -> _SymmBuffer:
    # Sizes depend only on the split, so every rank grows (and rendezvouses)
    # in lockstep.
    key = (group.group_name, role, dtype)
    buf = _buffers.get(key)
    if buf is not None and buf.storage.numel() >= numel:
        return buf
    if buf is not None:
        _retired.append(buf)
    capacity = max(numel, 2 * buf.storage.numel() if buf is not None else 0)
    storage = symm_mem.empty(capacity, dtype=dtype, device=device)
    if role.startswith("q_pad"):
        storage.view(torch.uint8).zero_()
    handle = symm_mem.rendezvous(storage, group.group_name)
    peer_ptrs = torch.tensor(
        [
            handle.get_buffer(peer, [capacity], dtype, 0).data_ptr()
            for peer in range(group.size())
        ],
        dtype=torch.int64,
        device=device,
    )
    buf = _buffers[key] = _SymmBuffer(storage, handle, peer_ptrs)
    return buf


def _push_rows(
    src: torch.Tensor,
    src_offsets: torch.Tensor,
    dst_addresses: torch.Tensor,
    width: int,
    handle,
) -> None:
    # Peers may still read the previous exchange from their buffers.
    handle.barrier()
    if src_offsets.numel():
        PUSH_ROWS_KERNEL(src, src_offsets, dst_addresses, width)
    handle.barrier()


@functools.cache
def _tp_has_symm_mem() -> bool:
    # A collective probe; every TP rank reaches the first exchange together.
    return direct_cp_enabled(get_tp_group(), torch.bfloat16, None)


def _use_sm(group: dist.ProcessGroup | None) -> bool:
    if symm_mem is None:
        return False
    return group is not None or _tp_has_symm_mem()


def shard_q(
    q: torch.Tensor,
    split: ShardQSplit,
    group: dist.ProcessGroup | None = None,
    use_sm: bool | None = None,
    padded_heads: int | None = None,
    peer_buffer: _SymmBuffer | None = None,
) -> torch.Tensor:
    """[T, H_local, D] head shards -> [T_rank, world * H_local, D] token shard,
    zero-padded to ``padded_heads`` heads when given.

    The symmetric-memory result views a buffer that the next call reuses.
    """
    _, heads, dim = q.shape
    assert q.stride(2) == 1 and q.stride(1) == dim
    if use_sm is None:
        use_sm = _use_sm(group)
    group = group or get_tp_group().device_group
    all_heads = split.world * heads
    q_heads = _q_heads(all_heads, padded_heads)
    if not use_sm:
        out = _shard_q_nccl(q, split, group)
        if q_heads != all_heads:
            out = torch.nn.functional.pad(out, (0, 0, 0, q_heads - all_heads))
        return out
    buf = peer_buffer or _symm_buffer(
        group,
        _q_role(all_heads, q_heads),
        max(split.counts) * q_heads * dim,
        q.dtype,
        q.device,
    )
    key = ("q", q.stride(0), heads, dim, q_heads, buf.storage.data_ptr())
    if peer_buffer is not None:
        assert buf.storage.dtype == q.dtype
        assert buf.storage.numel() >= max(split.counts) * q_heads * dim
        # Compute destination addresses inside the push, as in the B300
        # specialized exchange. Keep the existing packed token order so
        # empty/ragged rank slices do not require padded launch slots.
        buf.handle.barrier()
        if q.shape[0]:
            # Transport FP8 as raw bytes: no numerical conversion, including
            # masked lanes (Triton cannot cast integer other=0 to E4M3FN).
            wire_q = q.view(torch.uint8) if q.element_size() == 1 else q
            _peer_shard_q_kernel[(q.shape[0], triton.cdiv(heads * dim, 1024))](
                wire_q,
                q.stride(0),
                split.rank_order,
                split.row_peer,
                split.row_pos,
                buf.peer_ptrs,
                q_heads * dim,
                split.rank * heads * dim,
                heads * dim,
                q.shape[0],
                sum(split.counts[:split.rank]),
                BLOCK=1024,
                num_warps=1,
            )
        buf.handle.barrier()
        return buf.storage[: split.num_local * q_heads * dim].view(
            split.num_local, q_heads, dim
        )
    rows = split.sm_rows.get(key)
    if rows is None:
        # Row t goes to its owner, at its position there and this rank's heads.
        dst = (split.row_pos * q_heads + split.rank * heads) * dim
        rows = split.sm_rows[key] = (
            split.rank_order * q.stride(0),
            buf.peer_ptrs[split.row_peer] + dst * q.element_size(),
        )
    _push_rows(q, *rows, heads * dim, buf.handle)
    return buf.storage[: split.num_local * q_heads * dim].view(
        split.num_local, q_heads, dim
    )


def _shard_q_nccl(
    q: torch.Tensor, split: ShardQSplit, group: dist.ProcessGroup
) -> torch.Tensor:
    _, heads, dim = q.shape
    all_heads = split.world * heads
    # Exchange bytes: NCCL may lack the dtype (e.g. fp8).
    send = q.index_select(0, split.rank_order).view(torch.uint8)
    recv = send.new_empty((split.world * split.num_local, *send.shape[1:]))
    dist.all_to_all_single(
        recv,
        send,
        output_split_sizes=[split.num_local] * split.world,
        input_split_sizes=split.counts,
        group=group,
    )
    return (
        recv.view(q.dtype)
        .view(split.world, split.num_local, heads, dim)
        .transpose(0, 1)
        .reshape(split.num_local, all_heads, dim)
    )


def unshard_out(
    out: torch.Tensor,
    split: ShardQSplit,
    group: dist.ProcessGroup | None = None,
    use_sm: bool | None = None,
    num_leading_rows: int = 0,
    peer_buffer: _SymmBuffer | None = None,
) -> torch.Tensor:
    """[T_rank, world * H_local, D] token shard -> [T, H_local, D] head shards.

    The result has ``num_leading_rows`` uninitialized rows before the T
    restored ones, for a mixed step's decode output to fill without copying
    the prefill rows again. The symmetric-memory result views a buffer that
    the next call reuses.
    """
    _, all_heads, dim = out.shape
    heads = all_heads // split.world
    assert not out.numel() or (out.stride(2) == 1 and out.stride(1) == dim)
    if use_sm is None:
        use_sm = _use_sm(group)
    group = group or get_tp_group().device_group
    num_tokens = sum(split.counts)
    if not use_sm:
        send = (
            out.view(split.num_local, split.world, heads, dim)
            .transpose(0, 1)
            .reshape(split.world * split.num_local, heads, dim)
        )
        recv = out.new_empty((num_tokens, heads, dim))
        dist.all_to_all_single(
            recv,
            send,
            output_split_sizes=split.counts,
            input_split_sizes=[split.num_local] * split.world,
            group=group,
        )
        restored = recv.new_empty((num_leading_rows + num_tokens, heads, dim))
        restored[num_leading_rows + split.rank_order] = recv
        return restored
    num_rows = num_leading_rows + num_tokens
    buf = peer_buffer or _symm_buffer(
        group, "out", num_rows * heads * dim, out.dtype, out.device
    )
    key = ("out", out.stride(0), heads, dim, num_leading_rows, buf.storage.data_ptr())
    if peer_buffer is not None:
        assert buf.storage.dtype == out.dtype
        assert buf.storage.numel() >= num_rows * heads * dim
        buf.handle.barrier()
        if split.num_local:
            _peer_unshard_out_kernel[
                (split.num_local * split.world, triton.cdiv(heads * dim, 1024))
            ](
                out,
                out.stride(0),
                split.local_idx,
                buf.peer_ptrs,
                num_leading_rows,
                split.world,
                heads * dim,
                BLOCK=1024,
            )
        buf.handle.barrier()
        return buf.storage[: num_rows * heads * dim].view(num_rows, heads, dim)
    rows = split.sm_rows.get(key)
    if rows is None:
        # Local token p's head block j goes to rank j, at the token's row.
        peers = torch.arange(split.world, device=out.device)
        src = (
            torch.arange(split.num_local, device=out.device)[:, None] * out.stride(0)
            + peers[None, :] * heads * dim
        )
        dst = buf.peer_ptrs[None, :] + (
            (split.local_idx[:, None] + num_leading_rows)
            * heads
            * dim
            * out.element_size()
        )
        rows = split.sm_rows[key] = (src.reshape(-1), dst.reshape(-1))
    _push_rows(out, *rows, heads * dim, buf.handle)
    return buf.storage[: num_rows * heads * dim].view(num_rows, heads, dim)
