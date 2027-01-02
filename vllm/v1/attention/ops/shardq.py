# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ShardQ splits sparse MLA prefill tokens across TP ranks with `-pcp.attention`.

TP shards Q by heads, so every rank runs the indexer for all tokens and the
sparse-MLA kernel pads its few local heads. ShardQ gives each rank of
the attention layers' PCP group, `pcp` adjacent ranks of their TP group, a
slice of the query tokens instead: the indexer scores only the rank's tokens,
an all-to-all moves Q from [T, H / tp, D] to [T_rank, pcp * H / tp, D], attention
runs over the replicated KV cache, and a second all-to-all restores
[T, H / tp, D_v]. Tokens split zigzag: each request cuts into `2 * pcp` chunks
and rank `r` owns chunks `r` and `2 * pcp - 1 - r`, which balances the causal
work. With `-pcp.q_proj`, Q is already projected on contiguous token shards and
only the output moves.

Both exchanges push tokens straight into peers' symmetric-memory buffers with
one Triton kernel, or fall back to NCCL when that group has no symmetric
memory.
"""

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist

from vllm.config.parallel import ParallelGroup
from vllm.distributed.parallel_state import get_pcp_group
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import CommonAttentionMetadata, max_decode_query_len
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.cp_common import DirectCPWorkspace, direct_cp_enabled
from vllm.v1.attention.ops.pcp import segment_token_ids, zigzag_partition
from vllm.v1.worker.ubatching import dbo_current_ubatch_id

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.config import CompilationConfig, VllmConfig
    from vllm.model_executor.layers.attention.sparse_mla_attention import (
        SparseMLACommonMetadata,
    )
    from vllm.v1.attention.ops.dcp_shardq.context import DcpShardQContext


@dataclass(slots=True)
class ShardQMetadata:
    """This step's ShardQ: which rank attends which of the tokens after
    `num_decode_tokens` head-sharded decode tokens (ids relative to the first
    of them), and the forward_mqa metadata of this rank's tokens.

    With `q_proj_pcp`, hidden states and Q are split by `sp_shard`, so
    the shards are its contiguous ones and include the decodes.
    """

    q_proj_pcp: bool
    num_decode_tokens: int
    num_tokens_per_rank: list[int]
    # Every rank's tokens grouped by rank, where each group starts, and this
    # rank's group.
    token_ids: torch.Tensor
    rank_offsets: torch.Tensor
    local_token_ids: torch.Tensor
    local_token_ids_cpu: np.ndarray
    # Number of the step's leading decode tokens that `token_ids` shards by
    # token instead of leaving head-sharded. The indexer still writes their
    # top-k at their batch rows, so `attn_metadata.topk_gather` selects them.
    decode_prefix: int = 0
    # forward_mqa metadata of this rank's tokens, which run with all heads.
    attn_metadata: "SparseMLACommonMetadata" = field(init=False)
    # Under DCP, the gathered context this rank's tokens attend instead of the
    # DCP-local caches (vllm.v1.attention.ops.dcp_shardq).
    gathered_context: "DcpShardQContext | None" = None


def get_shardq_settings(layers: list[object]) -> tuple[bool, bool, bool]:
    """Any layer can enable ShardQ, but all must agree on local Q projection
    and on token-sharding the decodes."""
    use_shardq = any(getattr(layer, "use_shardq", False) for layer in layers)
    use_q_proj_pcp = all(getattr(layer, "use_q_proj_pcp", False) for layer in layers)
    use_decode_pcp = all(getattr(layer, "use_decode_pcp", False) for layer in layers)
    return use_shardq, use_q_proj_pcp, use_decode_pcp


def can_use_q_proj_pcp(
    q_proj_pcp: bool,
    common_attn_metadata: CommonAttentionMetadata,
    compilation_config: "CompilationConfig",
    tp_size: int,
) -> bool:
    """Whether local SP projections match this step's attention layout."""
    if not q_proj_pcp:
        return False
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
    return -(-input_tokens // tp_size) == -(-num_tokens // tp_size)


def _contiguous_counts(num_tokens: int, world: int) -> np.ndarray:
    """Per-rank token counts of a contiguous, balanced deal of `num_tokens`.

    Decode tokens attend independent contexts, so dealing them out in order
    balances the ranks without the zigzag that causal prefill work needs.
    """
    return np.diff(np.arange(world + 1) * num_tokens // world)


# A pure-decode step's exchange metadata is replayed inside FULL CUDA graphs,
# so its tensors must stay alive at fixed addresses instead of being copied up
# per step. Its token ids are the identity, so the prefixes of one buffer serve
# every shape; only the rank offsets depend on the token count.
_decode_token_ids: dict[torch.device, torch.Tensor] = {}
_decode_rank_offsets: dict[tuple[torch.device, int], torch.Tensor] = {}


def _decode_split_tensors(
    offsets: np.ndarray, max_tokens: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """This decode shape's persistent token ids and rank offsets."""
    num_tokens = int(offsets[-1])
    assert num_tokens <= max_tokens
    token_ids = _decode_token_ids.get(device)
    if token_ids is None:
        token_ids = _decode_token_ids[device] = torch.arange(
            max_tokens, dtype=torch.int64, device=device
        )
    key = (device, num_tokens)
    rank_offsets = _decode_rank_offsets.get(key)
    if rank_offsets is None:
        rank_offsets = _decode_rank_offsets[key] = torch.tensor(
            offsets, dtype=torch.int64, device=device
        )
    return token_ids[:num_tokens], rank_offsets


def _below_min_avg_context(
    common_attn_metadata: CommonAttentionMetadata,
    reqs: slice,
    min_avg_context: int | None,
) -> bool:
    """Whether these requests' mean context (sequence length, weighted by their
    query tokens) is too short for the split's exchanges to pay for themselves,
    as on a batch of many small prefills."""
    if min_avg_context is None:
        return False
    seq_lens = common_attn_metadata.seq_lens_cpu_upper_bound
    assert seq_lens is not None
    query_lens = common_attn_metadata.query_start_loc_cpu.diff()[reqs].numpy()
    query_lens = query_lens.astype(np.int64)
    context = int((query_lens * seq_lens[reqs].numpy().astype(np.int64)).sum())
    return context <= min_avg_context * int(query_lens.sum())


def build_shardq_split(
    common_attn_metadata: CommonAttentionMetadata,
    vllm_config: "VllmConfig",
    q_proj_pcp: bool = False,
    decode_pcp: bool = False,
) -> ShardQMetadata | None:
    """This step's split over the attention PCP ranks of the tokens after the
    decodes (requests of at most `max_decode_query_len` tokens), and with
    `decode_pcp` of the decode tokens too. None when
    too few tokens follow the decodes, none of their requests is longer than
    the top-k, their mean context is too short, a rank would own no tokens, or
    the decode boundary does not match the sparse-MLA metadata's.
    """
    decode_threshold = max_decode_query_len(vllm_config)
    num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
        split_decodes_and_prefills(
            common_attn_metadata, decode_threshold=decode_threshold
        )
    )
    if vllm_config.attention_config.hisparse_config is not None:
        hs_num_decodes, _, hs_num_decode_tokens, _ = split_decodes_and_prefills(
            common_attn_metadata,
            decode_threshold=decode_threshold,
            require_uniform=True,
        )
        if (hs_num_decodes, hs_num_decode_tokens) != (
            num_decodes,
            num_decode_tokens,
        ):
            return None
    attention_config = vllm_config.attention_config
    group = get_pcp_group(ParallelGroup.ATTENTION)
    world, rank = group.world_size, group.rank_in_group
    device = common_attn_metadata.query_start_loc.device
    # Below its threshold a decode step's exchanges cost more than the heads
    # they save, and a rank without tokens has no kernel to run.
    decode_pcp = decode_pcp and num_decode_tokens >= max(
        attention_config.sparse_mla_shard_q_decode_min_tokens, world
    )
    min_avg_context = attention_config.sparse_mla_shard_q_min_avg_context
    if num_prefills == 0:
        if not decode_pcp or _below_min_avg_context(
            common_attn_metadata, slice(0, num_decodes), min_avg_context
        ):
            return None
        counts = _contiguous_counts(num_decode_tokens, world)
        offsets = np.r_[0, np.cumsum(counts)]
        token_ids, rank_offsets = _decode_split_tensors(
            offsets, vllm_config.scheduler_config.max_num_batched_tokens, device
        )
        local = slice(offsets[rank], offsets[rank + 1])
        return ShardQMetadata(
            q_proj_pcp=False,
            num_decode_tokens=0,
            num_tokens_per_rank=counts.tolist(),
            token_ids=token_ids,
            rank_offsets=rank_offsets,
            local_token_ids=token_ids[local],
            local_token_ids_cpu=np.arange(local.start, local.stop),
            decode_prefix=num_decode_tokens,
        )
    if num_prefill_tokens < attention_config.sparse_mla_shard_q_min_tokens:
        return None
    num_reqs = common_attn_metadata.num_reqs
    seq_lens = common_attn_metadata.seq_lens_cpu_upper_bound
    assert seq_lens is not None
    topk_tokens = vllm_config.model_config.hf_text_config.index_topk
    if int(seq_lens[num_decodes:num_reqs].max()) <= topk_tokens:
        return None
    query_lens = common_attn_metadata.query_start_loc_cpu.diff()
    prefill_lens = query_lens[num_decodes:num_reqs].numpy()
    if prefill_lens.sum() != num_prefill_tokens:
        return None
    if _below_min_avg_context(
        common_attn_metadata, slice(num_decodes, num_reqs), min_avg_context
    ):
        return None
    q_proj_pcp = can_use_q_proj_pcp(
        q_proj_pcp,
        common_attn_metadata,
        vllm_config.compilation_config,
        world,
    )
    decode_prefix = 0
    if q_proj_pcp:
        # Match sp_shard's contiguous, equally padded input shards. Include
        # decode rows so the local projections never need remote hidden states.
        num_tokens = int(query_lens.sum())
        if num_tokens != common_attn_metadata.num_actual_tokens:
            return None
        num_decode_tokens = 0
        chunk = -(-num_tokens // world)
        rank_token_ids = np.split(np.arange(num_tokens), chunk * np.arange(1, world))
    else:
        starts = np.cumsum(prefill_lens) - prefill_lens
        rank_token_ids = [
            segment_token_ids(segments, starts)
            for segments in zigzag_partition(prefill_lens, world)
        ]
        if decode_pcp:
            # The decode rows join this rank's shard at their batch positions,
            # ahead of the prefill ids that shift past them.
            bounds = np.r_[0, np.cumsum(_contiguous_counts(num_decode_tokens, world))]
            rank_token_ids = [
                np.concatenate(
                    (np.arange(bounds[r], bounds[r + 1]), ids + num_decode_tokens)
                )
                for r, ids in enumerate(rank_token_ids)
            ]
            decode_prefix, num_decode_tokens = num_decode_tokens, 0
    num_tokens_per_rank = [len(ids) for ids in rank_token_ids]
    # A rank without tokens would run FlashMLA's kernel on an empty batch,
    # which it rejects. That takes every request here being shorter than
    # 2 * world tokens; steps large enough for sparse_mla_shard_q_min_tokens
    # virtually never look like that.
    if min(num_tokens_per_rank) == 0:
        return None
    rank_offsets = np.r_[0, np.cumsum(num_tokens_per_rank)]
    local = slice(rank_offsets[rank], rank_offsets[rank + 1])
    token_ids = async_tensor_h2d(np.concatenate(rank_token_ids), device=device)
    return ShardQMetadata(
        q_proj_pcp=q_proj_pcp,
        num_decode_tokens=num_decode_tokens,
        num_tokens_per_rank=num_tokens_per_rank,
        token_ids=token_ids,
        rank_offsets=async_tensor_h2d(rank_offsets, device=device),
        local_token_ids=token_ids[local],
        local_token_ids_cpu=rank_token_ids[rank],
        decode_prefix=decode_prefix,
    )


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
    logger.info_once(
        "Sharding sparse MLA prefill steps of >= %d tokens across TP ranks by "
        "token (-pcp.attention).",
        vllm_config.attention_config.sparse_mla_shard_q_min_tokens,
    )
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


def shard_q(
    q: torch.Tensor | tuple[torch.Tensor, torch.Tensor], metadata: ShardQMetadata
) -> tuple[torch.Tensor, torch.Tensor]:
    """[T, H, D] head shards -> the decode tokens, still head-sharded, and
    this rank's token shard with every rank's heads, [T_rank, world * H, D]."""
    if isinstance(q, tuple):
        q = torch.cat(q, dim=-1)
    decode_q, q = q[: metadata.num_decode_tokens], q[metadata.num_decode_tokens :]
    if metadata.q_proj_pcp:
        # Q was projected on this rank's token shard.
        return decode_q, q
    _, heads, dim = q.shape
    assert q[0].is_contiguous()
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
        return decode_q, torch.cat(list(recv), dim=1)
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
    return decode_q, storage[ubatch, :num_local]


def unshard_out(
    out: torch.Tensor, metadata: ShardQMetadata, decode_out: torch.Tensor | None
) -> torch.Tensor:
    """This rank's token shard of the attention output [T_rank, world * H, D]
    -> [T, H, D] head shards, after the head-sharded `decode_out`."""
    assert out[0].is_contiguous()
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
    if decode_out is not None:
        restored[: metadata.num_decode_tokens] = decode_out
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
