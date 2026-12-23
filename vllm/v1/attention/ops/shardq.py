# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ShardQ splits sparse MLA prefill tokens across TP ranks with `-pcp.attention`.

TP shards Q by heads, so every rank runs the indexer for all tokens and the
sparse-MLA kernel pads its few local heads. ShardQ gives each rank of
the attention layers' PCP group, `qp` adjacent ranks of their TP group, a
rank-local batch of the query tokens instead, as PCP does for a whole model:
the indexer scores only the rank's tokens, an all-to-all moves Q from
[T, H / tp, D] to [T_rank, qp * H / tp, D], attention runs over the replicated
KV cache, and a second all-to-all restores [T, H / tp, D_v]. Tokens split
zigzag: each request cuts into `2 * qp` chunks and rank `r` owns chunks `r`
and `2 * qp - 1 - r`, which balances the causal work. With `-pcp.q_proj`,
Q is already projected on contiguous token shards and only the output moves.

Both exchanges push tokens straight into peers' symmetric-memory buffers with
one Triton kernel, or fall back to NCCL when that group has no symmetric
memory.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist

from vllm.config.parallel import ParallelGroup
from vllm.distributed.parallel_state import get_dcp_group, get_pcp_group
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import CommonAttentionMetadata, max_decode_query_len
from vllm.v1.attention.backends.utils import (
    get_dcp_local_seq_lens,
    split_decodes_and_prefills,
)
from vllm.v1.attention.ops.cp_common import DirectCPWorkspace, direct_cp_enabled
from vllm.v1.attention.ops.pcp import contiguous_partition, zigzag_partition
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

if TYPE_CHECKING:
    from vllm.config import CompilationConfig, VllmConfig
    from vllm.v1.attention.backend import AttentionMetadataBuilder

ATTENTION_ONLY = frozenset({ParallelGroup.ATTENTION})


@dataclass(slots=True)
class AttentionPCPBatch:
    """This rank's queries, one row per contiguous segment of a request.

    Zigzag keeps leading decodes head-sharded. Contiguous shards include
    decodes in the token split to match the query projection.
    """

    token_sharded_groups: frozenset[ParallelGroup]
    num_decodes: int
    num_decode_tokens: int
    num_tokens_per_rank: list[int]
    # Every rank's tokens after the decodes, grouped by rank, where each
    # group starts, and this rank's group. Only needed for exchanges.
    token_ids: torch.Tensor | None
    rank_offsets: torch.Tensor | None
    local_token_ids: torch.Tensor | None
    local_token_ids_cpu: np.ndarray
    # The decode rows, then this rank's: the KV writes keep the whole step's
    # slot mapping.
    common_attn_metadata: CommonAttentionMetadata
    # The step's request of each row, and the step's tokens the rows query
    # (None when the query arrives split, under sequence parallelism).
    row_requests: torch.Tensor
    query_rows: torch.Tensor | None


def can_use_sequence_parallel(
    common_attn_metadata: CommonAttentionMetadata,
    compilation_config: "CompilationConfig",
    world_size: int,
) -> bool:
    """Whether local SP projections match this step's attention layout."""
    num_tokens = common_attn_metadata.num_actual_tokens
    capture_limit = (
        compilation_config.max_prefill_cudagraph_capture_tokens
        or compilation_config.max_cudagraph_capture_size
        or 0
    )
    if (
        compilation_config.cudagraph_mode
        and compilation_config.cudagraph_mode.mixed_mode()
        and num_tokens <= capture_limit
    ):
        # Captured projections use the full-token layout selected during warmup.
        return False
    # Slot mappings retain model-input padding, including eager DBO's DP
    # padding. sp_shard and attention must agree on the per-rank chunk size.
    input_tokens = common_attn_metadata.slot_mapping.numel()
    return -(-input_tokens // world_size) == -(-num_tokens // world_size)


def _attention_pcp_split(
    cam: CommonAttentionMetadata, vllm_config: "VllmConfig"
) -> tuple[int, int, np.ndarray] | None:
    """Return the decode counts and query lengths if this step can shard prefill."""
    attention = vllm_config.attention_config
    decode_threshold = max_decode_query_len(vllm_config)
    if cam.max_query_len <= decode_threshold:
        return None
    num_decodes, _, num_decode_tokens, num_prefill_tokens = split_decodes_and_prefills(
        cam,
        decode_threshold=decode_threshold,
        require_uniform=attention.hisparse_config is not None,
    )
    if num_prefill_tokens < attention.sparse_mla_shard_q_min_tokens:
        return None
    seq_lens = cam.seq_lens_cpu_upper_bound
    assert seq_lens is not None
    prefill_seq_lens = seq_lens[num_decodes : cam.num_reqs].numpy()
    if prefill_seq_lens.max() <= vllm_config.model_config.hf_text_config.index_topk:
        return None
    query_lens = np.diff(cam.query_start_loc_cpu.numpy()[: cam.num_reqs + 1])
    prefill_lens = query_lens[num_decodes:]
    # HiSparse can split at a change in decode length before the first prefill.
    if prefill_lens[0] <= decode_threshold or prefill_lens.sum() != num_prefill_tokens:
        return None
    min_avg_context = attention.sparse_mla_shard_q_min_avg_context
    if min_avg_context is not None:
        context = (prefill_lens.astype(np.int64) * prefill_seq_lens).sum()
        if context <= min_avg_context * num_prefill_tokens:
            return None
    return num_decodes, num_decode_tokens, query_lens


def build_attention_pcp_batch(
    common_attn_metadata: CommonAttentionMetadata,
    vllm_config: "VllmConfig",
    token_sharded_groups: frozenset[ParallelGroup] = ATTENTION_ONLY,
    *,
    exchange_tokens: bool = True,
) -> AttentionPCPBatch | None:
    """Build this rank's query rows and optional token exchange indices."""
    cam = common_attn_metadata
    split = _attention_pcp_split(cam, vllm_config)
    if split is None:
        return None
    num_decodes, num_decode_tokens, query_lens = split
    qsl = cam.query_start_loc_cpu.numpy()
    group = get_pcp_group(ParallelGroup.ATTENTION)
    world, rank = group.world_size, group.rank_in_group
    shard_q_proj = (
        ParallelGroup.Q_PROJ in token_sharded_groups
        and can_use_sequence_parallel(cam, vllm_config.compilation_config, world)
    )
    if shard_q_proj:
        # Local projections include the decode tokens in the contiguous split.
        if qsl[-1] - qsl[0] != cam.num_actual_tokens:
            return None
        num_decodes = num_decode_tokens = 0
        partition = contiguous_partition(query_lens, world)
    else:
        token_sharded_groups = ATTENTION_ONLY
        partition = zigzag_partition(query_lens[num_decodes:], world)

    # FlashMLA rejects empty batches.
    num_tokens_per_rank = partition.token_counts
    if num_tokens_per_rank.min() == 0:
        return None
    query_starts = qsl[num_decodes : cam.num_reqs] - qsl[num_decodes]
    token_ids = partition.token_ids(query_starts)
    rank_offsets = np.r_[0, np.cumsum(num_tokens_per_rank)]
    local_slice = slice(rank_offsets[rank], rank_offsets[rank + 1])
    device = cam.query_start_loc.device
    ids = async_tensor_h2d(token_ids, device=device) if exchange_tokens else None
    local_ids = ids[local_slice] if ids is not None else None
    if local_ids is not None and not num_decode_tokens:
        query_rows = local_ids
    else:
        query_rows = async_tensor_h2d(
            np.r_[
                np.arange(num_decode_tokens), token_ids[local_slice] + num_decode_tokens
            ],
            device=device,
        )

    segments = partition.rank_segments(rank, merge_adjacent=True)
    if num_decodes:
        segments = segments.prepend_requests(query_lens[:num_decodes])
    row_requests = segments.request_indices
    row_requests_gpu = async_tensor_h2d(row_requests, device=device)

    # Each segment attends up to its last query token.
    tail = query_lens[row_requests] - segments.offsets - segments.lengths
    assert cam.seq_lens_cpu_upper_bound is not None
    seq_lens_cpu = cam.seq_lens_cpu_upper_bound.numpy()[row_requests]
    seq_lens_cpu -= tail
    seq_lens = cam.seq_lens[row_requests_gpu] - async_tensor_h2d(
        tail, device=device, dtype=cam.seq_lens.dtype
    )

    local_qsl = np.empty(row_requests.size + 1, dtype=qsl.dtype)
    segments.fill_query_start_loc(local_qsl)
    query_start_loc = cam.query_start_loc.new_empty(local_qsl.shape)
    prefix = 0
    if num_decodes:
        # Speculative decode offsets can differ on device.
        prefix = num_decodes + 1
        query_start_loc[:prefix].copy_(cam.query_start_loc[:prefix])
    async_tensor_h2d(local_qsl[prefix:], out=query_start_loc[prefix:])

    dcp_local_seq_lens = None
    if cam.dcp_local_seq_lens is not None:
        dcp = get_dcp_group()
        dcp_local_seq_lens = get_dcp_local_seq_lens(
            seq_lens,
            dcp.world_size,
            dcp.rank_in_group,
            vllm_config.parallel_config.cp_kv_cache_interleave_size,
        )

    # Every row after the decodes is a prefill's.
    is_prefilling = torch.ones(row_requests.size, dtype=torch.bool)
    if cam.is_prefilling is not None:
        is_prefilling[:num_decodes] = cam.is_prefilling[:num_decodes]
    else:
        is_prefilling[:num_decodes] = False

    local = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=torch.from_numpy(local_qsl),
        seq_lens=seq_lens,
        num_reqs=row_requests.size,
        num_actual_tokens=query_rows.numel(),
        max_query_len=int(segments.lengths.max()),
        max_seq_len=int(seq_lens_cpu.max()),
        block_table_tensor=cam.block_table_tensor[row_requests_gpu],
        slot_mapping=cam.slot_mapping,
        dcp_local_seq_lens=dcp_local_seq_lens,
        positions=None if cam.positions is None else cam.positions[query_rows],
        is_prefilling=is_prefilling,
        seq_lens_cpu_upper_bound=torch.from_numpy(seq_lens_cpu),
        req_idx=row_requests if cam.req_idx is None else cam.req_idx[row_requests],
        rswa_prefix_lens=None
        if cam.rswa_prefix_lens is None
        else cam.rswa_prefix_lens[row_requests_gpu],
    )
    return AttentionPCPBatch(
        token_sharded_groups=token_sharded_groups,
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        num_tokens_per_rank=num_tokens_per_rank.tolist(),
        token_ids=ids,
        rank_offsets=async_tensor_h2d(rank_offsets, device=device)
        if exchange_tokens
        else None,
        local_token_ids=local_ids,
        local_token_ids_cpu=token_ids[local_slice],
        common_attn_metadata=local,
        row_requests=row_requests_gpu,
        query_rows=None if shard_q_proj else query_rows,
    )


def shared_pcp_groups(builder: "AttentionMetadataBuilder") -> frozenset[ParallelGroup]:
    """Any layer can enable attention PCP, but all must project Q locally."""
    layers = builder.vllm_config.compilation_config.static_forward_context
    groups = []
    for name in builder.layer_names:
        layer = layers.get(name)
        # Drafts reuse each token slot's top-k across their steps.
        draft = getattr(layer, "is_draft_layer", False)
        groups.append(() if draft else getattr(layer, "token_sharded_groups", ()))
    if not any(groups):
        return frozenset()
    if all(ParallelGroup.Q_PROJ in group for group in groups):
        return ATTENTION_ONLY | {ParallelGroup.Q_PROJ}
    return ATTENTION_ONLY


@triton.jit
def _shard_q_kernel(
    q,
    q_stride,
    token_ids,
    rank_offsets,
    peer_ptrs,
    dst_stride,
    dst_col,
    width,
    BLOCK: tl.constexpr,
):
    """Push the q of token `token_ids[rank_offsets[peer] + i]` to token
    `i` of rank `peer`, at column `dst_col`."""
    i = tl.program_id(0).to(tl.int64)
    peer = tl.program_id(1)
    start = tl.load(rank_offsets + peer)
    valid = start + i < tl.load(rank_offsets + peer + 1)
    col = tl.program_id(2) * BLOCK + tl.arange(0, BLOCK)
    mask = valid & (col < width)
    src_token = tl.load(token_ids + start + i, mask=valid, other=0)
    dst = tl.load(peer_ptrs + peer).to(tl.pointer_type(q.dtype.element_ty))
    vals = tl.load(q + src_token * q_stride + col, mask=mask)
    tl.store(dst + i * dst_stride + dst_col + col, vals, mask=mask)


@triton.jit(do_not_specialize=["num_decode_tokens"])
def _unshard_out_kernel(
    out,
    out_stride,
    local_token_ids,
    peer_ptrs,
    num_decode_tokens,
    world,
    width,
    BLOCK: tl.constexpr,
):
    """Push head block `j` of local token `p` to rank `j`, at the
    token's index after the `num_decode_tokens` decode tokens."""
    pid = tl.program_id(0)
    p = (pid // world).to(tl.int64)
    j = pid % world
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < width
    dst_token = tl.load(local_token_ids + p) + num_decode_tokens
    dst = tl.load(peer_ptrs + j).to(tl.pointer_type(out.dtype.element_ty))
    vals = tl.load(out + p * out_stride + j * width + col, mask=mask)
    tl.store(dst + dst_token * width + col, vals, mask=mask)


_PUSH_BLOCK = 1024


class ShardQWorkspace(DirectCPWorkspace):
    """The exchange buffers in symmetric memory, with one slot per ubatch."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        device: torch.device,
        num_ubatches: int,
        q: tuple[tuple[int, ...], torch.dtype],
        out: tuple[tuple[int, ...], torch.dtype],
    ) -> None:
        super().__init__(group, device, num_ubatches)
        # Each is its storage and every rank's address of each ubatch slot.
        self.q = self._allocate((num_ubatches, *q[0]), q[1])
        self.out = self._allocate((num_ubatches, *out[0]), out[1])
        # Any allocation's handle synchronizes the whole group.
        self.handle = self._allocations[0][1]


# Shared by every ShardQ layer; without it the exchanges use NCCL.
_workspace: ShardQWorkspace | None = None


def shardq_rank_tokens(vllm_config: "VllmConfig", num_tokens: int, world: int) -> int:
    """A rank owns at most two chunks of ceil(n / (2 * world)) per request."""
    max_reqs = vllm_config.scheduler_config.max_num_seqs
    return min(num_tokens, -(-num_tokens // world) + 2 * max_reqs)


def allocate_shardq_buffers(
    vllm_config: "VllmConfig",
    num_heads: int,
    query_head_dim: int,
    output_head_dim: int,
    query_dtype: torch.dtype,
    output_dtype: torch.dtype,
) -> None:
    """Allocate the worst-case exchange buffers, if the attention layers' PCP
    group has symmetric memory. `num_heads` are a TP rank's."""
    global _workspace
    group = get_pcp_group(ParallelGroup.ATTENTION)
    if _workspace is not None or not direct_cp_enabled(group, torch.bfloat16, None):
        return
    max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    max_local_tokens = shardq_rank_tokens(vllm_config, max_num_tokens, group.world_size)
    num_ubatches = max(vllm_config.parallel_config.num_ubatches, 1)
    device = torch.device(
        current_platform.device_type, torch.accelerator.current_device_index()
    )
    _workspace = ShardQWorkspace(
        group.device_group,
        device,
        num_ubatches,
        q=(
            (max_local_tokens, group.world_size * num_heads, query_head_dim),
            query_dtype,
        ),
        out=((max_num_tokens, num_heads, output_head_dim), output_dtype),
    )


def _all_to_all(
    send: torch.Tensor,
    recv: torch.Tensor,
    send_counts: list[int] | None,
    recv_counts: list[int] | None,
) -> None:
    # Exchange bytes: NCCL may lack the dtype (e.g. fp8).
    dist.all_to_all_single(
        recv.view(torch.uint8),
        send.view(torch.uint8),
        output_split_sizes=recv_counts,
        input_split_sizes=send_counts,
        group=get_pcp_group(ParallelGroup.ATTENTION).device_group,
    )


def remap_parallelism(
    x: torch.Tensor,
    src: ParallelGroup | None,
    dst: ParallelGroup | None,
    split: AttentionPCPBatch | None,
) -> torch.Tensor:
    """Remap prefill rows between groups. None denotes the model layout.
    Returning to head shards leaves space for the decode prefix."""
    if split is None:
        return x
    src_local = src in split.token_sharded_groups
    dst_local = dst in split.token_sharded_groups
    if src_local == dst_local:
        return x
    if dst_local:
        return _split_by_token(x, split)
    return _split_by_head(x, split)


def _split_by_token(q: torch.Tensor, metadata: AttentionPCPBatch) -> torch.Tensor:
    """[T, H, D] head shards -> this rank's tokens with every rank's heads,
    [T_rank, world * H, D]."""
    _, heads, dim = q.shape
    assert q[0].is_contiguous()
    assert metadata.token_ids is not None and metadata.rank_offsets is not None
    group = get_pcp_group(ParallelGroup.ATTENTION)
    world = group.world_size
    num_local = metadata.num_tokens_per_rank[group.rank_in_group]
    if _workspace is None:
        # Every rank sends this rank its num_local tokens, in rank order.
        recv = q.new_empty((world, num_local, heads, dim))
        _all_to_all(
            q.index_select(0, metadata.token_ids),
            recv,
            metadata.num_tokens_per_rank,
            None,
        )
        return torch.cat(list(recv), dim=1)
    storage, peer_ptrs = _workspace.q
    assert storage.shape[2:] == (world * heads, dim)
    ubatch = dbo_current_ubatch_id()
    width = heads * dim
    # Peers may still read the previous exchange from their buffers.
    _workspace.handle.barrier(channel=ubatch)
    grid = (max(metadata.num_tokens_per_rank), world, triton.cdiv(width, _PUSH_BLOCK))
    _shard_q_kernel[grid](
        q,
        q.stride(0),
        metadata.token_ids,
        metadata.rank_offsets,
        peer_ptrs[ubatch],
        world * width,
        group.rank_in_group * width,
        width,
        BLOCK=_PUSH_BLOCK,
    )
    _workspace.handle.barrier(channel=ubatch)
    # Views the buffer, which the next exchange reuses.
    return storage[ubatch, :num_local]


def _split_by_head(out: torch.Tensor, metadata: AttentionPCPBatch) -> torch.Tensor:
    """This rank's tokens [T_rank, world * H, D] -> [T, H, D] head shards,
    after `num_decode_tokens` unwritten ones."""
    assert out[0].is_contiguous()
    assert metadata.token_ids is not None and metadata.local_token_ids is not None
    world = get_pcp_group(ParallelGroup.ATTENTION).world_size
    num_local, heads, dim = out.shape[0], out.shape[1] // world, out.shape[2]
    num_split_tokens = sum(metadata.num_tokens_per_rank)
    num_tokens = metadata.num_decode_tokens + num_split_tokens
    if _workspace is None:
        # One block of heads per destination rank.
        send = torch.stack(out.chunk(world, dim=1))
        recv = out.new_empty((num_split_tokens, heads, dim))
        _all_to_all(send, recv, None, metadata.num_tokens_per_rank)
        restored = out.new_empty((num_tokens, heads, dim))
        restored[metadata.num_decode_tokens :].index_copy_(0, metadata.token_ids, recv)
    else:
        storage, peer_ptrs = _workspace.out
        assert storage.shape[2:] == (heads, dim)
        ubatch = dbo_current_ubatch_id()
        width = heads * dim
        _workspace.handle.barrier(channel=ubatch)
        _unshard_out_kernel[(num_local * world, triton.cdiv(width, _PUSH_BLOCK))](
            out,
            out.stride(0),
            metadata.local_token_ids,
            peer_ptrs[ubatch],
            metadata.num_decode_tokens,
            world,
            width,
            BLOCK=_PUSH_BLOCK,
        )
        _workspace.handle.barrier(channel=ubatch)
        # Views the buffer, which the next exchange reuses.
        restored = storage[ubatch, :num_tokens]
    return restored


def gather_full_sinks_(sinks: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
    """All-gather this rank's attention sinks into `out` across the attention PCP group.

    `out` is filled in place, so captured graphs read reloaded sinks. It is
    allocated on the first call, when `out` is None.
    """
    group = get_pcp_group(ParallelGroup.ATTENTION)
    full = group.all_gather(sinks.to(group.device), dim=0)
    if out is None:
        out = torch.empty_like(full)
    out.copy_(full)
    return out
