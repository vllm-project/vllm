# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention PCP: token-sharded sparse-MLA prefill under TP
(`-pcp.attention <qp>`).

TP shards Q by heads, so every rank runs the indexer for all tokens and the
sparse-MLA kernel pads its few local heads. Attention PCP gives each rank of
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

from collections.abc import Callable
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
from vllm.v1.attention.ops.pcp import zigzag_layout
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

if TYPE_CHECKING:
    from vllm.config import CompilationConfig, VllmConfig
    from vllm.v1.attention.backend import AttentionMetadataBuilder
    from vllm.v1.attention.ops.gathered_context.context import GatheredContextPlanner

ATTENTION_ONLY = frozenset({ParallelGroup.ATTENTION})


@dataclass(slots=True)
class AttentionPCPBatch:
    """This rank's batch of a step whose attention core splits by token: the
    step's leading `num_decodes` requests (`num_decode_tokens` tokens) stay
    whole and head-sharded, and this rank attends its zigzag segments of the
    rest, one row per contiguous run of a request's tokens.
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
    row_requests: np.ndarray
    query_rows: torch.Tensor | None


def sequence_parallel_split(
    num_tokens: int, world: int
) -> tuple[np.ndarray, np.ndarray]:
    """Match the contiguous, equally padded shards produced by `sp_shard`."""
    chunk = -(-num_tokens // world)
    return np.arange(num_tokens), np.clip(
        num_tokens - np.arange(world) * chunk, 0, chunk
    )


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


def _rank_local_metadata(
    cam: CommonAttentionMetadata,
    num_decodes: int,
    num_decode_tokens: int,
    rows: tuple[np.ndarray, np.ndarray, np.ndarray],
    query_rows: torch.Tensor,
    cp_interleave: int,
) -> tuple[CommonAttentionMetadata, np.ndarray]:
    """Keep the decode rows and end each local row at its last query token."""
    device = cam.query_start_loc.device
    qsl = cam.query_start_loc_cpu[: cam.num_reqs + 1].numpy()
    requests, offsets, seg_lens = rows
    seg_reqs = requests + num_decodes
    row_requests = np.r_[np.arange(num_decodes), seg_reqs]
    row_requests_gpu = async_tensor_h2d(row_requests, device=device)

    # Decode rows keep their full length. Each prefill row omits the query
    # tokens after its segment, both on device and in the CPU upper bound.
    assert cam.seq_lens_cpu_upper_bound is not None
    full_seq_lens = cam.seq_lens_cpu_upper_bound.numpy()[row_requests]
    tail = np.zeros_like(full_seq_lens)
    tail[num_decodes:] = qsl[seg_reqs + 1] - qsl[seg_reqs] - offsets - seg_lens
    seq_lens = cam.seq_lens[row_requests_gpu] - async_tensor_h2d(
        tail, device=device, dtype=cam.seq_lens.dtype
    )
    seq_lens_cpu = torch.from_numpy(full_seq_lens - tail)

    seg_qsl = num_decode_tokens + np.cumsum(seg_lens, dtype=qsl.dtype)
    query_start_loc_cpu = torch.from_numpy(
        np.concatenate((qsl[: num_decodes + 1], seg_qsl))
    )
    query_start_loc = torch.cat(
        (
            cam.query_start_loc[: num_decodes + 1],
            async_tensor_h2d(seg_qsl, device=device, dtype=cam.query_start_loc.dtype),
        )
    )
    dcp_local_seq_lens = None
    if cam.dcp_local_seq_lens is not None:
        dcp = get_dcp_group()
        dcp_local_seq_lens = get_dcp_local_seq_lens(
            seq_lens, dcp.world_size, dcp.rank_in_group, cp_interleave
        )

    # Every row after the decodes is a prefill's.
    is_prefilling = torch.ones(row_requests.size, dtype=torch.bool)
    if cam.is_prefilling is not None:
        is_prefilling[:num_decodes] = cam.is_prefilling[:num_decodes]
    else:
        is_prefilling[:num_decodes] = False

    def select_rows(x):
        return None if x is None else x[row_requests_gpu]

    local = CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc_cpu,
        seq_lens=seq_lens,
        num_reqs=row_requests.size,
        num_actual_tokens=query_rows.numel(),
        max_query_len=int(
            max(seg_lens.max(), np.diff(qsl[: num_decodes + 1]).max(initial=0))
        ),
        max_seq_len=int(seq_lens_cpu.max()),
        block_table_tensor=cam.block_table_tensor[row_requests_gpu],
        slot_mapping=cam.slot_mapping,
        dcp_local_seq_lens=dcp_local_seq_lens,
        request_seq_lens_cpu=full_seq_lens,
        positions=None if cam.positions is None else cam.positions[query_rows],
        is_prefilling=is_prefilling,
        seq_lens_cpu_upper_bound=seq_lens_cpu,
        req_idx=row_requests if cam.req_idx is None else cam.req_idx[row_requests],
        rswa_prefix_lens=select_rows(cam.rswa_prefix_lens),
    )
    return local, row_requests


def build_attention_pcp_batch(
    common_attn_metadata: CommonAttentionMetadata,
    vllm_config: "VllmConfig",
    token_sharded_groups: frozenset[ParallelGroup] = ATTENTION_ONLY,
    max_context_pages: int | None = None,
    *,
    exchange_tokens: bool = True,
) -> AttentionPCPBatch | None:
    """This step's rank-local batch over the attention PCP group, splitting
    the tokens after the decodes (requests of at most `max_decode_query_len`
    tokens) zigzag. None when too few tokens follow the decodes, none of
    their requests is longer than the top-k, a rank would own no tokens, or
    their requests take more than `max_context_pages` 64-token pages (the DCP
    gathered context's workspace).
    """
    from vllm.v1.attention.ops.gathered_context import PAGE_TOKENS

    cam = common_attn_metadata
    decode_threshold = max_decode_query_len(vllm_config)
    num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
        split_decodes_and_prefills(cam, decode_threshold=decode_threshold)
    )
    if vllm_config.attention_config.hisparse_config is not None:
        hs_num_decodes, _, hs_num_decode_tokens, _ = split_decodes_and_prefills(
            cam,
            decode_threshold=decode_threshold,
            require_uniform=True,
        )
        if (hs_num_decodes, hs_num_decode_tokens) != (
            num_decodes,
            num_decode_tokens,
        ):
            return None
    min_tokens = vllm_config.attention_config.sparse_mla_attention_pcp_min_tokens
    if num_prefills == 0 or num_prefill_tokens < min_tokens:
        return None
    num_reqs = cam.num_reqs
    seq_lens = cam.seq_lens_cpu_upper_bound
    assert seq_lens is not None
    prefill_seq_lens = seq_lens[num_decodes:num_reqs].numpy()
    topk_tokens = vllm_config.model_config.hf_text_config.index_topk
    if int(prefill_seq_lens.max()) <= topk_tokens:
        return None
    if (
        max_context_pages is not None
        and (-(-prefill_seq_lens // PAGE_TOKENS)).sum() > max_context_pages
    ):
        return None
    qsl = cam.query_start_loc_cpu.numpy()
    prefill_starts = qsl[num_decodes : num_reqs + 1]
    prefill_lens = np.diff(prefill_starts)
    if prefill_lens.sum() != num_prefill_tokens:
        return None
    min_avg_context = (
        vllm_config.attention_config.sparse_mla_attention_pcp_min_avg_context
    )
    if min_avg_context is not None:
        context = int((prefill_lens.astype(np.int64) * prefill_seq_lens).sum())
        if context <= min_avg_context * num_prefill_tokens:
            return None
    group = get_pcp_group(ParallelGroup.ATTENTION)
    world, rank = group.world_size, group.rank_in_group
    sequence_parallel = (
        ParallelGroup.Q_PROJ in token_sharded_groups
        and can_use_sequence_parallel(cam, vllm_config.compilation_config, world)
    )
    if sequence_parallel:
        # Match sp_shard's contiguous, equally padded input shards. Include
        # decode rows so the local projections never need remote hidden states.
        if qsl[-1] - qsl[0] != cam.num_actual_tokens:
            return None
        num_decodes = num_decode_tokens = 0
        token_ids, num_tokens_per_rank = sequence_parallel_split(
            cam.num_actual_tokens, world
        )
    else:
        token_sharded_groups = ATTENTION_ONLY
        layout = zigzag_layout(prefill_lens, world)
        token_ids = layout.token_ids(prefill_starts[:-1] - prefill_starts[0])
        num_tokens_per_rank = layout.token_counts
    # A rank without tokens would run FlashMLA's kernel on an empty batch,
    # which it rejects. That takes every request here being shorter than
    # 2 * world tokens; steps large enough for the minimum token count
    # virtually never look like that.
    if num_tokens_per_rank.min() == 0:
        return None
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
    if sequence_parallel:
        # Intersect this contiguous shard with the step's request boundaries.
        qsl = qsl[: num_reqs + 1]
        starts = np.maximum(qsl[:-1], rank_offsets[rank])
        ends = np.minimum(qsl[1:], rank_offsets[rank + 1])
        requests = np.flatnonzero(ends > starts)
        rows = requests, (starts - qsl[:-1])[requests], (ends - starts)[requests]
    else:
        rows = layout.rows(rank, merge_adjacent=True)
    local, row_requests = _rank_local_metadata(
        cam,
        num_decodes,
        num_decode_tokens,
        rows,
        query_rows,
        vllm_config.parallel_config.cp_kv_cache_interleave_size,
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
        row_requests=row_requests,
        query_rows=None if sequence_parallel else query_rows,
    )


def token_sharded_groups(layer: object) -> frozenset[ParallelGroup]:
    # Drafts reuse each token slot's top-k across their steps.
    if getattr(layer, "is_draft_layer", False):
        return frozenset()
    if getattr(layer, "gather_attention_pcp_topk", False):
        return ATTENTION_ONLY
    return getattr(layer, "token_sharded_groups", frozenset())


def make_prefill_planners(
    builder: "AttentionMetadataBuilder", dcp_world_size: int
) -> tuple[
    Callable[[CommonAttentionMetadata], AttentionPCPBatch | None] | None,
    "GatheredContextPlanner | None",
]:
    """Plan this builder's prefill rows and the KV they attend."""
    from vllm.v1.attention.ops.gathered_context import context

    vllm_config = builder.vllm_config
    layers = vllm_config.compilation_config.static_forward_context
    own = [layers.get(name) for name in builder.layer_names]
    groups = (
        frozenset.intersection(*map(token_sharded_groups, own)) if own else frozenset()
    )

    # Model-wide PCP already split the rows. Both kinds of PCP need the
    # complete context when this cache is sharded.
    plan_context = None
    if (
        dcp_world_size > 1
        and (groups or vllm_config.parallel_config.prefill_context_parallel_size > 1)
        and current_platform.is_cuda()
    ):
        plan_context = context.make_gathered_context_planner(
            builder.kv_cache_spec, vllm_config, builder.device
        )
    if not groups:
        return None, plan_context

    # Indexers normally score local rows in place, but some gather the top-k
    # back into token order.
    exchange_tokens = any(
        getattr(layer, "parallel_group", None) is ParallelGroup.ATTENTION
        or getattr(layer, "gather_attention_pcp_topk", False)
        for layer in own
    )

    def plan(cam: CommonAttentionMetadata) -> AttentionPCPBatch | None:
        pages = context.workspace_pages(vllm_config) if plan_context else None
        return build_attention_pcp_batch(
            cam, vllm_config, groups, pages, exchange_tokens=exchange_tokens
        )

    return plan, plan_context


@triton.jit
def _push_tokens_kernel(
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
def _push_heads_kernel(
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


class _ExchangeWorkspace(DirectCPWorkspace):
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


# Shared by every attention PCP layer; without it the exchanges use NCCL.
_workspace: _ExchangeWorkspace | None = None


def attention_pcp_rank_tokens(vllm_config: "VllmConfig", num_tokens: int) -> int:
    """Most of `num_tokens` a TP rank owns under attention PCP: at most two chunks of
    ceil(n / (2 * tp)) per request."""
    tp_size = get_pcp_group(ParallelGroup.ATTENTION).world_size
    max_reqs = vllm_config.scheduler_config.max_num_seqs
    return min(num_tokens, -(-num_tokens // tp_size) + 2 * max_reqs)


def allocate_attention_pcp_buffers(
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
    max_local_tokens = attention_pcp_rank_tokens(vllm_config, max_num_tokens)
    num_ubatches = max(vllm_config.parallel_config.num_ubatches, 1)
    device = torch.device(
        current_platform.device_type, torch.accelerator.current_device_index()
    )
    _workspace = _ExchangeWorkspace(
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
    _push_tokens_kernel[grid](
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
        _push_heads_kernel[(num_local * world, triton.cdiv(width, _PUSH_BLOCK))](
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
