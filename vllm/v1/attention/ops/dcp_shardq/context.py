# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ShardQ prefill steps under DCP: attention over a gathered context.

A DCP prefill step runs every query token with all heads against each rank's
1/W of the keys, then merges the indexer top-k and combines the attention
partials across ranks. When the DCP group is the TP group, it can instead run
as a TP ShardQ step (vllm.v1.attention.ops.shardq): per layer, the indexer
pushes every rank's KV shard of the step's prefill requests (MLA and indexer
pages) into every rank's symmetric-memory workspace, then each rank scores and
attends its slice of the query tokens with all heads over that context. The
MLA layer writes the new tokens' MLA KV, which every rank computes, into its
own workspace.

The step's leading decodes keep the DCP path. A step whose prefill requests do
not fit the workspace (`max_model_len` tokens plus a page per request) takes
the DCP path whole.

ShardQ v2 (`AttentionConfig.dcp_prefill_layout="shardq_v2"`) changes how the
context moves, not what any token attends:

- The workspace holds `WORKSPACE_TOKENS_V2` context tokens (at least
  `max_model_len`), and a step whose prefill context exceeds it runs in
  consecutive request groups that each fit (one request always fits). Each
  group's pages start at the workspace's first page, so one block table, slot
  mapping and token split serve every group; the indexer gathers each group
  right before its chunks, and the attention re-gathers the groups the indexer
  did not leave resident. Every rank visits the groups in the same order.
- The indexer chunks are planned so every rank packs the same requests and
  cuts an oversize request into the same number of equal parts of its own
  rows; a rank without rows in a chunk skips it.
- A step of one group whose rows fit lays the workspace's MLA pages out
  rank-major (`rank_major`): the indexer pushes only the indexer rows, and the
  context's MLA rows move on the copy engine while the indexer runs.
- Optional: a request-local token split (`shard_q_split`), the copies on a
  stream of their own (`shard_q_own_stream`), and next-layer prefetch into
  alternating workspace halves (`shard_q_prefetch`).
"""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config.kernel import sparse_indexer_max_logits_bytes
from vllm.distributed import get_dcp_group
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadataBuilder,
    DeepseekV32IndexerPrefillChunkMetadata,
    build_prefill_chunk_metadata,
    get_max_prefill_buffer_size,
)
from vllm.v1.attention.ops.cp_common import symm_mem
from vllm.v1.attention.ops.dcp_shardq import PAGE_TOKENS, TABLE_PAGES_ALIGN
from vllm.v1.attention.ops.shardq import ShardQSplit
from vllm.v1.kv_cache_interface import KVCacheSpec, MLAAttentionSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention
    from vllm.v1.attention.ops.dcp import MLADCPManager
    from vllm.v1.attention.ops.dcp_shardq.rank_major import InFlight, RankMajorPlan

logger = init_logger(__name__)

# Indexer key formats (fp8 or MXFP4): 16-byte aligned values, one 4-byte scale.
INDEX_SCALE_BYTES = 4

DcpShardQPlanner = Callable[
    [CommonAttentionMetadata, ShardQSplit], "DcpShardQContext | None"
]


def _token_bytes(spec: KVCacheSpec, mla_layer: "MLAAttention") -> tuple[int, int]:
    """(MLA, indexer) cache bytes per token of a layer DCP ShardQ can gather,
    or (0, 0): one-byte MLA entries in blocks of whole pages, and an indexer."""
    index_bytes = mla_layer.shardq_index_entry_bytes
    if (
        not isinstance(spec, MLAAttentionSpec)
        or get_dtype_size(spec.dtype) != 1
        or spec.block_size % PAGE_TOKENS
        or index_bytes % 16 != INDEX_SCALE_BYTES
    ):
        return 0, 0
    return spec.state_content_size_bytes, index_bytes


# ShardQ v2: context tokens the workspace holds (at least max_model_len: it
# always holds one whole request). A step whose prefill rows' context exceeds
# it runs in request groups that each fit, so this only sets how many rows share
# one gather. Measured on VR200 (DCP4 Kimi K3.1 DSA layer, fp8 KV): steps that
# fit take the same time at 1M, 2.2M or 4.4M tokens; a 16-row step of 2.1M
# context takes 8.66 ms per layer in one group vs 9.45 ms in two. 2M tokens
# (~1.4 GiB per GPU with fp8 KV) holds a full 32K-token step of ~130K-context
# rows in one group.
WORKSPACE_TOKENS_V2 = 2 << 20
# shard_q_split="request_local": the keys one token's sparse attention weighs
# in the split, and how far from an even share a rank's work may be to keep a
# single run of tokens.
REQUEST_LOCAL_ATTN_KEYS = 65536
REQUEST_LOCAL_TOL = 0.02


def shardq_v2_enabled(vllm_config: "VllmConfig") -> bool:
    return vllm_config.attention_config.dcp_prefill_layout == "shardq_v2"


def workspace_max_tokens(vllm_config: "VllmConfig") -> int:
    """Context tokens the workspace holds: `max_model_len` (stock layout), or
    `WORKSPACE_TOKENS_V2` and at least `max_model_len` (ShardQ v2). It costs
    about the MLA plus indexer row bytes per token on each rank (~0.7 GB per 1M
    tokens with a per-tensor fp8 cache)."""
    max_model_len = vllm_config.model_config.max_model_len
    if shardq_v2_enabled(vllm_config):
        return max(max_model_len, WORKSPACE_TOKENS_V2)
    return max_model_len


def workspace_pages(vllm_config: "VllmConfig") -> int:
    """Workspace pages: `workspace_max_tokens` tokens, each request rounded
    up."""
    return (
        cdiv(workspace_max_tokens(vllm_config), PAGE_TOKENS)
        + vllm_config.scheduler_config.max_num_seqs
    )


def decode_query_len_threshold(vllm_config: "VllmConfig") -> int:
    """Rows of at most this many query tokens are a ShardQ step's decode rows
    (`build_shardq_split`)."""
    spec_config = vllm_config.speculative_config
    return 1 + (spec_config.num_speculative_tokens if spec_config else 0)


def dcp_fallback_max_tokens(vllm_config: "VllmConfig") -> int:
    """Most tokens of a step that keeps the DCP path under ShardQ v2 (whose
    steps never fall back for a full workspace): its leading decode rows plus
    fewer than `sparse_mla_shard_q_min_tokens` prefill tokens, or a padded step
    of at most the DCP workspace's tokens."""
    from vllm.v1.attention.ops.dcp import get_dcp_workspace_max_num_tokens

    scheduler_config = vllm_config.scheduler_config
    few_tokens = (
        scheduler_config.max_num_seqs * decode_query_len_threshold(vllm_config)
        + vllm_config.attention_config.sparse_mla_shard_q_min_tokens
        - 1
    )
    return min(
        scheduler_config.max_num_batched_tokens,
        max(few_tokens, get_dcp_workspace_max_num_tokens(vllm_config)),
    )


@dataclass
class _Workspace:
    storage: torch.Tensor
    handle: Any
    # Every rank's workspace address, [world].
    peer_ptrs: torch.Tensor
    # The same addresses on the host (rank-major copies).
    peer_ptrs_host: list[int] | None = None

    def host_peer_ptrs(self) -> list[int]:
        if self.peer_ptrs_host is None:
            self.peer_ptrs_host = self.peer_ptrs.tolist()
        return self.peer_ptrs_host


# Shared by every layer; sizes come from the configuration.
_workspace_buffer: _Workspace | None = None


def _workspace(nbytes: int, device: torch.device) -> _Workspace:
    """The symmetric-memory workspace; every rank allocates it together."""
    global _workspace_buffer
    if _workspace_buffer is None:
        group = get_tp_group().device_group
        storage = symm_mem.empty(nbytes, dtype=torch.uint8, device=device)
        handle = symm_mem.rendezvous(storage, group.group_name)
        peer_ptrs = torch.tensor(
            [
                handle.get_buffer(peer, [nbytes], torch.uint8, 0).data_ptr()
                for peer in range(group.size())
            ],
            dtype=torch.int64,
            device=storage.device,
        )
        _workspace_buffer = _Workspace(storage, handle, peer_ptrs)
    assert _workspace_buffer.storage.numel() >= nbytes
    return _workspace_buffer


_dcp_path_warmed_up = False


def reserve_dcp_shardq(mla_layer: "MLAAttention", device: torch.device) -> None:
    """In the memory profile run: allocate the workspace (symmetric memory is
    non-torch memory), and run one full step of the DCP path's query gather
    and combine. DCP ShardQ takes most prefill steps off that path, so its
    first step may come late, after the KV cache took the memory its NCCL
    collectives allocate on first use."""
    global _dcp_path_warmed_up
    vllm_config = mla_layer._vllm_config
    mla_bytes, index_bytes = _token_bytes(
        mla_layer.get_kv_cache_config(vllm_config).spec, mla_layer
    )
    if not mla_bytes:
        return
    _workspace(
        workspace_pages(vllm_config) * PAGE_TOKENS * (mla_bytes + index_bytes), device
    )
    dcp = mla_layer.dcp_manager
    assert dcp is not None
    if shardq_v2_enabled(vllm_config) and getattr(
        mla_layer.impl, "supports_dcp_shardq_v2", False
    ):
        # The rank-major copies' flag words (a collective), and the DCP path
        # of the steps the v2 planner leaves on it (bounded: no step falls
        # back for a full workspace).
        from vllm.v1.attention.ops.dcp_shardq.rank_major import reserve_flags

        tp = get_tp_group()
        reserve_flags(tp.device_group, tp.world_size, tp.rank_in_group, device)
        warm_up_dcp_fallback(dcp, dcp_fallback_max_tokens(vllm_config))
        return
    if _dcp_path_warmed_up:
        return
    _dcp_path_warmed_up = True
    num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    # The gathered query stays alive through the combine, as in a real step.
    query = None
    if dcp.query_gather is not None:
        query = dcp.query_gather(
            torch.zeros(
                (num_tokens, dcp.num_heads, dcp.query_head_dim),
                dtype=dcp.query_dtype,
                device=dcp.device,
            )
        )
    world = dcp.group.world_size
    output = torch.zeros(
        (num_tokens, world * dcp.num_heads, dcp.output_head_dim),
        dtype=dcp.output_dtype,
        device=dcp.device,
    )
    lse = torch.zeros(output.shape[:2], dtype=torch.float32, device=dcp.device)
    query_start_loc = torch.tensor(
        [0, num_tokens], dtype=torch.int32, device=dcp.device
    )
    seq_lens = torch.ones(1, dtype=torch.int32, device=dcp.device)
    dcp.combine(output, lse, seq_lens=seq_lens, query_start_loc=query_start_loc)
    del query


# The (group, step shape) keys warm_up_dcp_fallback ran.
_WARMED_UP_DCP_FALLBACK: set[tuple[Any, ...]] = set()


def warm_up_dcp_fallback(dcp_manager: "MLADCPManager", num_tokens: int) -> None:
    """Run `dcp_manager`'s query gather and output combine of a step of
    `num_tokens` tokens, and the NCCL A2A combine's Triton kernels for every
    batch-size bucket, on dummy inputs (once per process and shape), in the
    memory profile run.

    The steps that keep the DCP path may come only late, after the KV cache
    and the caching allocator took the memory. Beyond the direct workspaces
    the DCP path falls back to NCCL collectives, which connect their peers and
    allocate their buffers on first use, and its Triton kernels compile on
    first use; calling this in the memory profile run makes both happen there
    and accounts for them. Every rank of the group must call it.
    """
    from vllm.v1.attention.ops.dcp import dcp_a2a_lse_reduce

    world = dcp_manager.group.world_size
    key = (
        dcp_manager.group.unique_name,
        num_tokens,
        dcp_manager.num_heads,
        dcp_manager.query_head_dim,
        dcp_manager.output_head_dim,
        dcp_manager.query_dtype,
        dcp_manager.output_dtype,
        dcp_manager.is_lse_base_on_e,
    )
    if world == 1 or num_tokens <= 0 or key in _WARMED_UP_DCP_FALLBACK:
        return
    _WARMED_UP_DCP_FALLBACK.add(key)
    device = dcp_manager.device
    # The gathered query stays alive while the attention writes its partial
    # output and the combine runs, as in a real step.
    gathered_query = None
    if dcp_manager.query_gather is not None:
        gathered_query = dcp_manager.query_gather(
            torch.zeros(
                (num_tokens, dcp_manager.num_heads, dcp_manager.query_head_dim),
                dtype=dcp_manager.query_dtype,
                device=device,
            )
        )
    partial_output = torch.zeros(
        (num_tokens, world * dcp_manager.num_heads, dcp_manager.output_head_dim),
        dtype=dcp_manager.output_dtype,
        device=device,
    )
    partial_lse = torch.zeros(
        partial_output.shape[:2], dtype=torch.float32, device=device
    )

    def batch(num_tokens: int, num_seqs: int) -> dict[str, torch.Tensor]:
        # num_seqs requests of one token each, the last one taking the rest.
        query_start_loc = torch.arange(num_seqs + 1, dtype=torch.int32, device=device)
        query_start_loc[-1] = num_tokens
        seq_lens = torch.ones(num_seqs, dtype=torch.int32, device=device)
        return dict(seq_lens=seq_lens, query_start_loc=query_start_loc)

    dcp_manager.combine(partial_output, partial_lse, **batch(num_tokens, 1))
    direct_a2a = getattr(dcp_manager, "direct_a2a", None)
    if dcp_manager.use_a2a and (
        direct_a2a is None or num_tokens > direct_a2a.max_num_tokens
    ):
        # The NCCL A2A's pack kernel compiles once per power-of-two bucket of
        # the batch's requests, and both its kernels once per alignment of the
        # per-rank stride of their buffers (a multiple of 16 tokens takes one,
        # an odd count the other).
        num_seqs = 1
        while num_seqs < 2 * dcp_manager.max_num_seqs and num_seqs <= num_tokens:
            for rows in (cdiv(num_seqs, 16) * 16, num_seqs | 1):
                if rows > num_tokens:
                    continue
                dcp_a2a_lse_reduce(
                    partial_output[:rows],
                    partial_lse[:rows],
                    cp_group=dcp_manager.group,
                    is_lse_base_on_e=dcp_manager.is_lse_base_on_e,
                    **batch(rows, num_seqs),
                )
            num_seqs *= 2
    del gathered_query
    logger.info_once("Warmed up the MLA DCP collectives of %d-token steps.", num_tokens)


# ShardQ v2 prefetch: a DSA layer's MLA cache (by data_ptr) -> the next DSA
# layer's, learned from the consecutive gathers of one step (every step runs the
# same layers in order).
_NEXT_MLA_CACHE: dict[int, torch.Tensor] = {}
# The prefetched copies no layer has taken yet (drained before a later gather).
_UNTAKEN: list[Any] = []


@dataclass
class DcpShardQContext:
    """One step's gathered-context plan. The workspace holds `pages` MLA pages,
    then as many indexer pages. The fields after `gather_indices` stay at their
    defaults in the stock layout (one group, token-ordered MLA pages)."""

    mla_token_bytes: int
    index_token_bytes: int
    rank: int
    pages: int
    # The step's leading decodes, which keep the DCP path.
    num_decodes: int
    num_decode_tokens: int
    # The prefill requests' int32 sequence lengths and query start locations.
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    # Most local 64-token pages of any prefill request on any rank.
    max_local_pages: int
    # int32 [num_reqs, width]: workspace page of each request's 64-token
    # block (width a multiple of TABLE_PAGES_ALIGN; decode rows unused).
    block_table: torch.Tensor
    # int64 [num_prefill_tokens]: workspace slot of each new prefill token.
    slot_mapping: torch.Tensor
    # Indexer prefill chunks over the workspace, in the non-DCP form, over
    # the tokens of gather_indices.
    indexer_chunks: list[DeepseekV32IndexerPrefillChunkMetadata]
    # The tokens the indexer scores, in top-k order: every decode token in
    # place, then this rank's ShardQ tokens.
    gather_indices: torch.Tensor

    # The KV cache's DCP interleave (the local shards the pushes read).
    interleave: int = 1

    # ShardQ v2 --------------------------------------------------------------
    world: int = 1
    # The token split the step runs with, when the planner chose it (e.g.
    # request-local); None: the split it was given.
    split: ShardQSplit | None = None
    # Request groups of the prefill requests (relative to the first one), each
    # fitting the workspace: [lo, hi). Each group's pages start at the
    # workspace's first page. Empty: one group (the stock layout).
    groups: list[tuple[int, int]] = field(default_factory=list)
    # Each group's indexer chunks (indexer_chunks: all of them, in order).
    group_chunks: list[list[DeepseekV32IndexerPrefillChunkMetadata]] = field(
        default_factory=list
    )
    # Each group's prefill tokens, relative to the first one: G + 1 bounds.
    group_token_bounds: np.ndarray | None = None
    # This rank's ShardQ slice rows of each group: G + 1 bounds (the slice is
    # in request order).
    group_local_bounds: np.ndarray | None = None
    # Per layer: the group the workspace holds, and the caches it was gathered
    # from (the indexer gathers; the attention re-gathers other groups).
    resident_group: int = -1
    gather_args: tuple | None = None
    # Per layer, for a step of several groups: writes the prefill tokens
    # [lo, hi)'s MLA rows into the workspace (set by the MLA layer).
    write_new_tokens: Any = None
    # A step of one group whose rows fit the rank-major layout (rank_major.py):
    # the workspace's MLA pages hold rank-major rows, moved by the copy engine;
    # `mla_slot_mapping` gives the new tokens' rank-major rows.
    rank_major: "RankMajorPlan | None" = None
    # Per layer, under rank_major: the copies into the peers in flight.
    mla_in_flight: "InFlight | None" = None
    # shard_q_prefetch, a rank-major step whose rows fit half the MLA pages:
    # the step's i-th gathered layer uses half i % 2 of `half_pages` pages, and
    # `prefetched` holds the copies started for the next layer.
    prefetch: bool = False
    half_pages: int = 0
    mla_half: int = 0
    num_layers_gathered: int = 0
    first_mla_cache: Any = None
    prev_mla_cache: Any = None
    prefetched: Any = None

    block_size = PAGE_TOKENS

    @property
    def _index_offset(self) -> int:
        return self.pages * PAGE_TOKENS * self.mla_token_bytes

    @property
    def _nbytes(self) -> int:
        return self._index_offset + self.pages * PAGE_TOKENS * self.index_token_bytes

    def _view(self, dtype: torch.dtype, offset: int, token_bytes: int, device):
        return torch.as_strided(
            _workspace(self._nbytes, device).storage.view(dtype),
            (self.pages, PAGE_TOKENS, token_bytes),
            (PAGE_TOKENS * token_bytes, token_bytes, 1),
            offset,
        )

    @property
    def num_groups(self) -> int:
        return max(len(self.groups), 1)

    def mla_view(self, mla_cache: torch.Tensor) -> torch.Tensor:
        if self.half_pages:
            # The half the current layer uses.
            row_bytes = self.mla_token_bytes
            return torch.as_strided(
                _workspace(self._nbytes, mla_cache.device).storage.view(
                    mla_cache.dtype
                ),
                (self.half_pages, PAGE_TOKENS, row_bytes),
                (PAGE_TOKENS * row_bytes, row_bytes, 1),
                self.mla_half * self.half_pages * PAGE_TOKENS * row_bytes,
            )
        return self._view(mla_cache.dtype, 0, self.mla_token_bytes, mla_cache.device)

    @property
    def mla_slot_mapping(self) -> torch.Tensor:
        """int64 [num_prefill_tokens]: the workspace MLA row of each new
        prefill token (rank-major under `rank_major`)."""
        if self.rank_major is not None:
            assert self.rank_major.slot_mapping is not None
            return self.rank_major.slot_mapping
        return self.slot_mapping

    def wait_mla(self) -> None:
        """Order the current stream after every rank's context MLA rows landed
        in this rank's workspace (a no-op without `rank_major`)."""
        if self.mla_in_flight is not None:
            self.mla_in_flight.wait()

    def index_view(self, index_cache: torch.Tensor) -> torch.Tensor:
        return self._view(
            index_cache.dtype,
            self._index_offset,
            self.index_token_bytes,
            index_cache.device,
        )

    def push(
        self,
        mla_cache: torch.Tensor,
        mla_block_table: torch.Tensor,
        index_cache: torch.Tensor,
        index_block_table: torch.Tensor,
        dst_addrs: torch.Tensor,
        group: int = 0,
        push_mla: bool = True,
    ) -> None:
        """Copy this rank's KV shard of the prefill requests of `group` (all
        of them in a step of one group) from one layer's DCP-local caches into
        the workspaces at `dst_addrs` (the indexer rows only without
        `push_mla`)."""
        if self.max_local_pages:
            # gather imports cutlass, so import it only on the SM100 path.
            from vllm.v1.attention.ops.dcp_shardq.gather import (
                DCP_CONTEXT_PUSH_KERNEL,
            )

            lo, hi = self.groups[group] if self.groups else (0, len(self.seq_lens))
            first = self.num_decodes + lo
            last = self.num_decodes + hi
            kwargs = {} if push_mla else {"push_mla": False}
            DCP_CONTEXT_PUSH_KERNEL(
                mla_cache=mla_cache,
                mla_block_table=mla_block_table[first:last],
                index_cache=index_cache,
                index_block_table=index_block_table[first:last],
                seq_lens=self.seq_lens[lo:hi],
                query_start_loc=self.query_start_loc[lo : hi + 1],
                dst_block_table=self.block_table[first:last],
                max_local_pages=self.max_local_pages,
                dst_addrs=dst_addrs,
                dst_index_offset=self._index_offset,
                rank=self.rank,
                interleave=self.interleave,
                **kwargs,
            )

    def gather(
        self,
        mla_cache: torch.Tensor,
        mla_block_table: torch.Tensor,
        index_cache: torch.Tensor,
        index_block_table: torch.Tensor,
        group: int = 0,
    ) -> torch.Tensor:
        """Push this rank's KV shard of `group` of one layer into every rank's
        workspace and return the workspace's indexer view once every shard
        landed (under `rank_major`, once every indexer row landed: the MLA rows
        land by `wait_mla`)."""
        index_view = self.index_view(index_cache)
        buffer = _workspace_buffer
        assert buffer is not None
        taken_next = self.prefetched[0] if self.prefetched is not None else None
        if _UNTAKEN and _UNTAKEN[0] is not taken_next:
            # Copies prefetched for a layer that never ran: land them before
            # anyone reuses the workspace.
            _UNTAKEN.pop().wait()
        # Peers may still read the previous layer (or group) from their
        # workspaces.
        buffer.handle.barrier()
        if self.rank_major is not None:
            self._gather_rank_major(
                mla_cache, mla_block_table, index_cache, index_block_table, buffer
            )
        else:
            self.push(
                mla_cache,
                mla_block_table,
                index_cache,
                index_block_table,
                buffer.peer_ptrs,
                group,
            )
        buffer.handle.barrier()
        self.resident_group = group
        self.gather_args = (mla_cache, mla_block_table, index_cache, index_block_table)
        return index_view

    def gathered_indexer_chunks(
        self,
        mla_cache: torch.Tensor,
        mla_block_table: torch.Tensor,
        index_cache: torch.Tensor,
        index_block_table: torch.Tensor,
    ) -> Iterator[tuple[DeepseekV32IndexerPrefillChunkMetadata, torch.Tensor]]:
        """The indexer's prefill chunks with the workspace view each runs on.
        Every group is gathered right before its chunks, also when this rank
        has none (every rank runs the same gathers in the same order), so the
        last group stays resident. Exhaust it."""
        for group in range(self.num_groups):
            view = self.gather(
                mla_cache, mla_block_table, index_cache, index_block_table, group
            )
            chunks = (
                self.group_chunks[group] if self.group_chunks else self.indexer_chunks
            )
            for chunk in chunks:
                yield chunk, view

    def ensure_resident(self, group: int) -> None:
        """Re-gather `group` (from the caches this layer's indexer gathered
        from) unless the workspace holds it."""
        if self.resident_group != group:
            assert self.gather_args is not None
            self.gather(*self.gather_args, group)

    def group_tokens(self, group: int) -> tuple[int, int]:
        """The prefill tokens of `group`, relative to the first one."""
        if self.group_token_bounds is None:
            return 0, int(self.slot_mapping.shape[0])
        return int(self.group_token_bounds[group]), int(
            self.group_token_bounds[group + 1]
        )

    def group_local(self, group: int, num_local: int) -> tuple[int, int]:
        """This rank's ShardQ slice rows of `group`."""
        if self.group_local_bounds is None:
            return 0, num_local
        return int(self.group_local_bounds[group]), int(
            self.group_local_bounds[group + 1]
        )

    def _gather_rank_major(
        self,
        mla_cache: torch.Tensor,
        mla_block_table: torch.Tensor,
        index_cache: torch.Tensor,
        index_block_table: torch.Tensor,
        buffer: _Workspace,
    ) -> None:
        """Pack this rank's context MLA rows into its region, push the indexer
        rows, then start the MLA rows' copies into the peers on the copy engine
        (the barrier after this call waits for the indexer rows only)."""
        from vllm.v1.attention.ops.dcp_shardq import rank_major

        plan = self.rank_major
        assert plan is not None
        peer_ptrs = buffer.host_peer_ptrs()
        mla_page_bytes = PAGE_TOKENS * self.mla_token_bytes
        prefetched = None
        if self.prefetch:
            self._start_layer(mla_cache)
        if self.half_pages:
            prefetched = self._take_prefetched(mla_cache, mla_block_table)
            half_bytes = self.half_pages * mla_page_bytes
            self.mla_half = self.num_layers_gathered % 2
            base = self.mla_half * half_bytes
            mla_rows = buffer.storage[base : base + half_bytes]
            peer_ptrs = [ptr + base for ptr in peer_ptrs]
        else:
            mla_rows = buffer.storage[: self.pages * mla_page_bytes]
        if prefetched is None:
            rank_major.pack(
                plan, mla_cache, mla_block_table, self.num_decodes, mla_rows
            )
        self.push(
            mla_cache,
            mla_block_table,
            index_cache,
            index_block_table,
            buffer.peer_ptrs,
            push_mla=False,
        )
        # The copies start once the indexer rows went out: they would slow that
        # push (on the critical path) by sharing NVLink with it.
        packed = torch.cuda.Event()
        packed.record()
        if prefetched is not None:
            self.mla_in_flight = prefetched
        else:
            self.mla_in_flight = rank_major.copy_to_peers(
                plan,
                get_tp_group().device_group,
                peer_ptrs,
                self.mla_token_bytes,
                packed,
                index_cache.device,
            )
        if self.prefetch:
            self._prefetch_next(mla_cache, mla_block_table, buffer, packed)

    def _start_layer(self, mla_cache: torch.Tensor) -> None:
        """A gather of the step's first layer again (a repeated forward of the
        same metadata) starts the layer order over."""
        if self.first_mla_cache is None:
            self.first_mla_cache = mla_cache
        elif mla_cache.data_ptr() == self.first_mla_cache.data_ptr():
            self.num_layers_gathered = 0
            self.prev_mla_cache = None

    def _take_prefetched(
        self, mla_cache: torch.Tensor, mla_block_table: torch.Tensor
    ) -> "InFlight | None":
        """The copies the previous layer started for this one, or None (after
        waiting for them) when they were of another cache or block table."""
        prefetched, self.prefetched = self.prefetched, None
        if prefetched is None:
            return None
        _UNTAKEN.clear()
        in_flight, cache_ptr, table_ptr = prefetched
        if (
            cache_ptr == mla_cache.data_ptr()
            and table_ptr == mla_block_table.data_ptr()
        ):
            return in_flight
        logger.warning_once(
            "DCP ShardQ prefetch: another MLA cache or block table than the "
            "prefetched one; copying its context rows again."
        )
        in_flight.wait()
        return None

    def _prefetch_next(
        self,
        mla_cache: torch.Tensor,
        mla_block_table: torch.Tensor,
        buffer: _Workspace,
        packed: torch.cuda.Event,
    ) -> None:
        """Learn the layer order; under `half_pages`, pack the next layer's
        context rows into the other half and copy them into the peers on the
        side stream, after this layer's copies (`packed`: after the barrier
        that opened this layer's gather, so every peer is done with the layer
        before this one, which used that half)."""
        from vllm.v1.attention.ops.dcp_shardq import rank_major

        if self.prev_mla_cache is not None:
            _NEXT_MLA_CACHE[self.prev_mla_cache.data_ptr()] = mla_cache
        self.prev_mla_cache = mla_cache
        self.num_layers_gathered += 1
        next_cache = _NEXT_MLA_CACHE.get(mla_cache.data_ptr())
        if not self.half_pages or next_cache is None:
            return
        plan = self.rank_major
        assert plan is not None
        half_bytes = self.half_pages * PAGE_TOKENS * self.mla_token_bytes
        base = (self.num_layers_gathered % 2) * half_bytes
        device = mla_cache.device
        side = rank_major._side_stream(device)
        side.wait_event(packed)
        with torch.cuda.stream(side):
            rank_major.pack(
                plan,
                next_cache,
                mla_block_table,
                self.num_decodes,
                buffer.storage[base : base + half_bytes],
            )
            next_packed = torch.cuda.Event()
            next_packed.record()
        in_flight = rank_major.copy_to_peers(
            plan,
            get_tp_group().device_group,
            [ptr + base for ptr in buffer.host_peer_ptrs()],
            self.mla_token_bytes,
            next_packed,
            device,
        )
        self.prefetched = (in_flight, next_cache.data_ptr(), mla_block_table.data_ptr())
        _UNTAKEN[:] = [in_flight]


def build_dcp_shardq_context(
    common_attn_metadata: CommonAttentionMetadata,
    split: ShardQSplit,
    *,
    mla_token_bytes: int,
    index_token_bytes: int,
    max_pages: int,
    max_indexer_keys: int,
    max_logits_bytes: int,
    world: int,
    rank: int,
    device: torch.device,
    interleave: int = 1,
) -> DcpShardQContext | None:
    """The context plan of `split`'s step on DCP rank `rank` of `world`
    (KV interleave `interleave`), or
    None when its prefill requests do not fit `max_pages` workspace pages.
    Every rank derives the same plan."""
    num_reqs = common_attn_metadata.num_reqs
    query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1]
    all_qsl = query_start_loc_cpu.numpy().astype(np.int64)
    num_decode_tokens = split.num_decode_tokens
    num_decodes = int(np.searchsorted(all_qsl, num_decode_tokens))
    if all_qsl[num_decodes] != num_decode_tokens:
        return None
    seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
    assert seq_lens_cpu is not None
    # Exact for prefill requests.
    seq_lens_cpu = seq_lens_cpu[:num_reqs]
    all_seq_lens = seq_lens_cpu.numpy().astype(np.int64)
    qsl = all_qsl[num_decodes:]
    query_lens = np.diff(qsl)
    seq_lens = all_seq_lens[num_decodes:]
    pages = -(-seq_lens // PAGE_TOKENS)
    if pages.sum() > max_pages:
        return None
    page_start = np.cumsum(pages) - pages

    # Rank 0 holds the most tokens: cdiv(seq_len, W * I) * I (ceil(seq_len / W)
    # at interleave 1).
    span = world * interleave
    longest_local = -(-int(seq_lens.max()) // span) * interleave
    max_local_pages = -(-longest_local // PAGE_TOKENS)
    # Columns past a request's pages are never addressed.
    width = -(-int(pages.max()) // TABLE_PAGES_ALIGN) * TABLE_PAGES_ALIGN
    block_table = np.zeros((num_reqs, width), dtype=np.int64)
    block_table[num_decodes:] = page_start[:, None] + np.arange(width)
    slot_mapping = np.repeat(
        page_start * PAGE_TOKENS + seq_lens - query_lens - (qsl[:-1] - qsl[0]),
        query_lens,
    ) + np.arange(int(qsl[-1] - qsl[0]))

    # The indexer scores every decode token in place, then this rank's tokens
    # compactly, each at its position; the query ranges are renumbered over
    # those tokens.
    local_start = int(split.num_tokens_per_rank[:rank].sum())
    local_token_ids = split.token_ids[
        local_start : local_start + int(split.num_tokens_per_rank[rank])
    ]
    gather_indices = np.concatenate(
        (np.arange(num_decode_tokens), local_token_ids + num_decode_tokens)
    )
    token_to_req = np.searchsorted(all_qsl[1:], gather_indices, side="right")
    positions = gather_indices + all_seq_lens[token_to_req] - all_qsl[token_to_req + 1]
    compact_qsl = np.searchsorted(gather_indices, all_qsl)

    def to_device(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        host = torch.from_numpy(np.ascontiguousarray(array)).to(dtype)
        if device.type == "cuda":
            host = host.pin_memory()
        return host.to(device, non_blocking=True)

    block_table_gpu = to_device(block_table, torch.int32)
    compact_qsl_cpu = torch.from_numpy(compact_qsl).to(torch.int32)
    compact_qsl_gpu = to_device(compact_qsl, torch.int32)
    positions_gpu = to_device(positions, torch.int32)
    seq_lens_gpu = common_attn_metadata.seq_lens[:num_reqs]
    chunk_specs = DeepseekV32IndexerMetadataBuilder._split_indexer_prefill_chunks(
        seq_lens_cpu[num_decodes:],
        torch.diff(compact_qsl_cpu[num_decodes:]),
        max_indexer_keys,
        max_logits_bytes,
        request_offset=num_decodes,
    )
    indexer_chunks = [
        build_prefill_chunk_metadata(
            req_slice.start,
            req_slice.stop,
            compact_qsl_gpu,
            compact_qsl_cpu,
            seq_lens_gpu,
            seq_lens_gpu,
            seq_lens_cpu,
            block_table_gpu,
            1,
            query_slice=query_slice,
            skip_kv_gather=query_slice.start > 0,
            positions=positions_gpu,
        )
        for req_slice, query_slice in chunk_specs
    ]
    return DcpShardQContext(
        mla_token_bytes=mla_token_bytes,
        index_token_bytes=index_token_bytes,
        rank=rank,
        pages=max_pages,
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        seq_lens=seq_lens_gpu[num_decodes:],
        query_start_loc=common_attn_metadata.query_start_loc[
            num_decodes : num_reqs + 1
        ],
        max_local_pages=max_local_pages,
        block_table=block_table_gpu,
        slot_mapping=to_device(slot_mapping, torch.int64),
        indexer_chunks=[
            _with_logits_budget(chunk, max_logits_bytes)
            for chunk in indexer_chunks
            if chunk is not None
        ],
        gather_indices=to_device(gather_indices, torch.int64),
        interleave=interleave,
    )


def _with_logits_budget(
    chunk: DeepseekV32IndexerPrefillChunkMetadata, max_logits_bytes: int
) -> DeepseekV32IndexerPrefillChunkMetadata:
    """Record the logits budget the chunk was planned with; the indexer
    row-splits its dense logits by the same value."""
    chunk.max_logits_bytes = max_logits_bytes
    return chunk


# ShardQ v2 planning -----------------------------------------------------------


def _local_split(
    query_lens: np.ndarray,
    context_lens: np.ndarray,
    world: int,
    attn_keys: int = REQUEST_LOCAL_ATTN_KEYS,
    tol: float = REQUEST_LOCAL_TOL,
) -> list[np.ndarray] | None:
    """Every rank's tokens (relative to the first prefill token, ascending)
    under shard_q_split="request_local", or None (the fold) for one request:
    n // world tokens each, as the fold, with even work (a token at query
    position i of a request of context c weighs `attn_keys + c + i + 1` keys)
    in few runs of few requests. The requests are laid out by context, lightest
    first; each rank takes a run from the light end and one from the heavy end,
    a single run while its work stays within `tol` of an even share of the work
    left."""
    if len(query_lens) < 2:
        return None
    n = int(query_lens.sum())
    first = np.cumsum(query_lens) - query_lens
    order = np.argsort(context_lens, kind="stable")
    seq = np.concatenate([first[q] + np.arange(query_lens[q]) for q in order.tolist()])
    req = np.repeat(order, query_lens[order])
    weight = attn_keys + context_lens[req] + (seq - first[req]) + 1
    total = np.concatenate(([0.0], np.cumsum(weight, dtype=np.float64)))
    lo, hi, left = 0, n, float(total[-1])
    out = []
    for r in range(world):
        count = n // world + (1 if r < n % world else 0)
        target = left / (world - r)
        front = np.arange(count + 1)
        work = (total[lo + front] - total[lo]) + (total[hi] - total[hi - count + front])
        err = np.abs(work - target)
        if err[count] <= tol * target:
            h = count
        elif err[0] <= tol * target:
            h = 0
        else:
            h = int(err.argmin())
        out.append(
            np.sort(np.concatenate((seq[lo : lo + h], seq[hi - count + h : hi])))
        )
        left -= float(work[h])
        lo += h
        hi -= count - h
    return out


def _rank_rows_per_request(
    per_rank: list[np.ndarray], prefill_qsl: np.ndarray
) -> np.ndarray:
    """int64 [R, W]: each rank's tokens of each prefill request (`per_rank`:
    every rank's tokens relative to the first prefill token; `prefill_qsl`:
    the requests' bounds, from 0)."""
    return np.stack(
        [np.diff(np.searchsorted(tokens, prefill_qsl)) for tokens in per_rank], axis=1
    ).astype(np.int64)


def _rank_chunk_specs(
    seq_lens: np.ndarray,
    rows: np.ndarray,
    rank: int,
    max_keys: int,
    max_logits_bytes: int,
) -> list[tuple[slice, slice]]:
    """This rank's indexer chunks of prefill requests `seq_lens` (keys) whose
    ranks score `rows` [R, W] query rows each: (request slice, slice of this
    rank's rows of those requests), in the convention of
    `DeepseekV32IndexerMetadataBuilder._split_indexer_prefill_chunks` over
    this rank's compact rows.

    Requests pack while their keys fit `max_keys` and the most rows any rank
    scores in the chunk times its keys fit the logits budget, so every rank
    packs the same requests. A request that does not fit alone is cut into the
    fewest parts whose rows fit on every rank, and each rank cuts its own rows
    into that many equal parts: every rank then scores about equal row counts
    in the same number of calls. A rank without rows in a chunk (or part)
    skips it. The rows scored, hence the top-k, are those of the stock plan."""
    from vllm.v1.attention.backends.mla.indexer import dense_logits_rows

    max_logits_elems = max_logits_bytes // 4
    n = len(seq_lens)
    out: list[tuple[slice, slice]] = []
    i = 0
    while i < n:
        start = i
        chunk_rows = np.zeros(rows.shape[1], np.int64)
        keys = 0
        while i < n:
            new_rows = chunk_rows + rows[i]
            new_keys = keys + int(seq_lens[i])
            if new_keys > max_keys or int(new_rows.max()) * new_keys > max_logits_elems:
                break
            chunk_rows, keys = new_rows, new_keys
            i += 1
        if i > start:
            own = int(chunk_rows[rank])
            if own:
                out.append((slice(start, i), slice(0, own)))
            continue
        # One request over the budget: the fewest equal parts of every rank's
        # rows that fit.
        max_rows = dense_logits_rows(int(seq_lens[i]), max_logits_bytes)
        parts = max(1, -(-int(rows[i].max()) // max_rows))
        own = int(rows[i, rank])
        cuts = [(j * own) // parts for j in range(parts + 1)]
        out.extend(
            (slice(i, i + 1), slice(cuts[j], cuts[j + 1]))
            for j in range(parts)
            if cuts[j] < cuts[j + 1]
        )
        i += 1
    return out


def build_dcp_shardq_context_v2(
    common_attn_metadata: CommonAttentionMetadata,
    split: ShardQSplit,
    *,
    mla_token_bytes: int,
    index_token_bytes: int,
    max_pages: int,
    max_indexer_keys: int,
    max_logits_bytes: int,
    world: int,
    rank: int,
    device: torch.device,
    request_local: bool = False,
    prefetch: bool = False,
    interleave: int = 1,
) -> DcpShardQContext | None:
    """The ShardQ v2 context plan of `split`'s step on DCP rank `rank` of
    `world` (see the module docstring), or None when its decode rows do not
    end at a request boundary. Every rank derives the same groups, workspace
    layout and copies; only the indexer chunks are per rank."""
    num_reqs = common_attn_metadata.num_reqs
    query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1]
    all_qsl = query_start_loc_cpu.numpy().astype(np.int64)
    num_decode_tokens = split.num_decode_tokens
    num_decodes = int(np.searchsorted(all_qsl, num_decode_tokens))
    if all_qsl[num_decodes] != num_decode_tokens:
        return None
    seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
    assert seq_lens_cpu is not None
    # Exact for prefill requests.
    seq_lens_cpu = seq_lens_cpu[:num_reqs]
    all_seq_lens = seq_lens_cpu.numpy().astype(np.int64)
    qsl = all_qsl[num_decodes:]
    query_lens = np.diff(qsl)
    seq_lens = all_seq_lens[num_decodes:]
    context_lens = seq_lens - query_lens
    pages = -(-seq_lens // PAGE_TOKENS)
    if pages.max() > max_pages:
        return None  # cannot happen: one request fits the workspace
    # Greedy consecutive request groups of at most max_pages pages; each
    # group's pages start at page 0.
    groups: list[tuple[int, int]] = []
    page_start = np.empty_like(pages)
    lo, used = 0, 0
    for i, p in enumerate(pages.tolist()):
        if used + p > max_pages:
            groups.append((lo, i))
            lo, used = i, 0
        page_start[i] = used
        used += p
    groups.append((lo, len(pages)))

    # The token split: the one given (the fold), or request-local.
    per_rank = None
    if request_local and world > 1:
        per_rank = _local_split(query_lens, context_lens, world)
    if per_rank is not None:
        counts = np.array([len(t) for t in per_rank], dtype=np.int64)
        if counts.min() == 0:
            per_rank = None
        else:
            split = ShardQSplit(
                num_decode_tokens, np.concatenate(per_rank).astype(np.int64), counts
            )
    if per_rank is None:
        offsets = np.concatenate(([0], np.cumsum(split.num_tokens_per_rank)))
        per_rank = [
            np.asarray(split.token_ids[offsets[r] : offsets[r + 1]], dtype=np.int64)
            for r in range(world)
        ]
    rel_qsl = qsl - qsl[0]
    rows = _rank_rows_per_request(per_rank, rel_qsl)
    local_token_ids = per_rank[rank]

    # Rank 0 holds the most tokens: cdiv(seq_len, W * I) * I (ceil(seq_len / W)
    # at interleave 1).
    span = world * interleave
    longest_local = -(-int(seq_lens.max()) // span) * interleave
    max_local_pages = -(-longest_local // PAGE_TOKENS)
    # Columns past a request's pages are never addressed.
    width = -(-int(pages.max()) // TABLE_PAGES_ALIGN) * TABLE_PAGES_ALIGN
    block_table = np.zeros((num_reqs, width), dtype=np.int64)
    block_table[num_decodes:] = page_start[:, None] + np.arange(width)
    slot_mapping = np.repeat(
        page_start * PAGE_TOKENS + context_lens - rel_qsl[:-1], query_lens
    ) + np.arange(int(rel_qsl[-1]))

    gather_indices = np.concatenate(
        (np.arange(num_decode_tokens), local_token_ids + num_decode_tokens)
    )
    token_to_req = np.searchsorted(all_qsl[1:], gather_indices, side="right")
    positions = gather_indices + all_seq_lens[token_to_req] - all_qsl[token_to_req + 1]
    compact_qsl = np.searchsorted(gather_indices, all_qsl)

    def to_device(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        host = torch.from_numpy(np.ascontiguousarray(array)).to(dtype)
        if device.type == "cuda":
            host = host.pin_memory()
        return host.to(device, non_blocking=True)

    block_table_gpu = to_device(block_table, torch.int32)
    compact_qsl_cpu = torch.from_numpy(compact_qsl).to(torch.int32)
    compact_qsl_gpu = to_device(compact_qsl, torch.int32)
    positions_gpu = to_device(positions, torch.int32)
    seq_lens_gpu = common_attn_metadata.seq_lens[:num_reqs]
    group_chunks = []
    for g_lo, g_hi in groups:
        # A group's chunks never span two groups: each runs over one gather.
        specs = _rank_chunk_specs(
            seq_lens[g_lo:g_hi],
            rows[g_lo:g_hi],
            rank,
            max_indexer_keys,
            max_logits_bytes,
        )
        chunks = []
        for req_slice, query_slice in specs:
            chunk = build_prefill_chunk_metadata(
                num_decodes + g_lo + req_slice.start,
                num_decodes + g_lo + req_slice.stop,
                compact_qsl_gpu,
                compact_qsl_cpu,
                seq_lens_gpu,
                seq_lens_gpu,
                seq_lens_cpu,
                block_table_gpu,
                1,
                query_slice=query_slice,
                skip_kv_gather=query_slice.start > 0,
                positions=positions_gpu,
            )
            if chunk is not None:
                chunks.append(_with_logits_budget(chunk, max_logits_bytes))
        group_chunks.append(chunks)

    rank_major_plan = None
    half_pages = 0
    if len(groups) == 1 and world > 1:
        from vllm.v1.attention.ops.dcp_shardq.rank_major import (
            plan_rank_major,
            rank_major_slots,
        )

        plan = partial(
            plan_rank_major,
            seq_lens,
            query_lens,
            num_decodes,
            page_tokens=PAGE_TOKENS,
            world=world,
            rank=rank,
            to_device=to_device,
            interleave=interleave,
        )
        if prefetch:
            half_pages = max_pages // 2
            rank_major_plan = plan(pages=half_pages)
        if rank_major_plan is None:
            half_pages = 0
            rank_major_plan = plan(pages=max_pages)
        if rank_major_plan is not None:
            rank_major_plan.slot_mapping = to_device(
                rank_major_slots(rank_major_plan, seq_lens, query_lens), torch.int64
            )
            if request_local:
                # The copies skip the ranks without rows of a request.
                rank_major_plan.needs = rows > 0
    group_token_bounds = np.array(
        [rel_qsl[g_lo] for g_lo, _ in groups] + [rel_qsl[-1]], dtype=np.int64
    )
    # This rank's tokens are in request order, so each group's are one
    # contiguous run of its slice.
    group_local_bounds = np.searchsorted(local_token_ids, group_token_bounds)
    return DcpShardQContext(
        mla_token_bytes=mla_token_bytes,
        index_token_bytes=index_token_bytes,
        rank=rank,
        pages=max_pages,
        num_decodes=num_decodes,
        num_decode_tokens=num_decode_tokens,
        seq_lens=seq_lens_gpu[num_decodes:],
        query_start_loc=common_attn_metadata.query_start_loc[
            num_decodes : num_reqs + 1
        ],
        max_local_pages=max_local_pages,
        block_table=block_table_gpu,
        slot_mapping=to_device(slot_mapping, torch.int64),
        indexer_chunks=[chunk for chunks in group_chunks for chunk in chunks],
        gather_indices=to_device(gather_indices, torch.int64),
        world=world,
        split=split,
        groups=groups,
        group_chunks=group_chunks,
        group_token_bounds=group_token_bounds,
        group_local_bounds=group_local_bounds,
        rank_major=rank_major_plan,
        prefetch=prefetch,
        half_pages=half_pages if rank_major_plan is not None else 0,
        interleave=interleave,
    )


def make_dcp_shardq_planner(
    spec: KVCacheSpec, mla_layer: "MLAAttention", device: torch.device
) -> DcpShardQPlanner | None:
    """The step planner of a sparse MLA metadata builder under DCP, or None
    when DCP ShardQ cannot gather the layer's caches."""
    mla_bytes, index_bytes = _token_bytes(spec, mla_layer)
    if not mla_bytes:
        logger.warning_once(
            "DCP ShardQ needs a one-byte MLA cache in blocks of whole 64-token "
            "pages and an fp8 or MXFP4 indexer cache; DCP prefill steps keep "
            "the DCP path."
        )
        return None
    # gather imports cutlass, so import it only on the SM100 path.
    from vllm.v1.attention.ops.dcp_shardq.gather import DCP_CONTEXT_PUSH_KERNEL

    vllm_config = mla_layer._vllm_config
    world = get_dcp_group().world_size
    # Built with the attention metadata builders, after the engine finalized
    # the interleave (a NIXL P/D instance's is the KV block).
    interleave = vllm_config.parallel_config.cp_kv_cache_interleave_size
    v2 = shardq_v2_enabled(vllm_config) and getattr(
        mla_layer.impl, "supports_dcp_shardq_v2", False
    )
    DCP_CONTEXT_PUSH_KERNEL.register_warmup(
        world=world,
        mla_token_bytes=mla_bytes,
        index_token_bytes=index_bytes,
        push_mla=(True, False) if v2 else (True,),
        interleave=interleave,
    )
    if v2:
        from vllm.v1.attention.ops.dcp_shardq import rank_major

        attention_config = vllm_config.attention_config
        rank_major.set_own_stream(attention_config.shard_q_own_stream)
        rank_major.RANK_MAJOR_PACK_KERNEL.register_warmup(
            row_bytes=mla_bytes, world=world, interleave=interleave
        )
        rank_major.RANK_MAJOR_SIGNAL_KERNEL.register_warmup(world=world)
        return partial(
            build_dcp_shardq_context_v2,
            mla_token_bytes=mla_bytes,
            index_token_bytes=index_bytes,
            max_pages=workspace_pages(vllm_config),
            max_indexer_keys=get_max_prefill_buffer_size(vllm_config),
            max_logits_bytes=sparse_indexer_max_logits_bytes(
                vllm_config.kernel_config
            ),
            world=world,
            rank=get_dcp_group().rank_in_group,
            device=device,
            request_local=attention_config.shard_q_split == "request_local",
            prefetch=attention_config.shard_q_prefetch,
            interleave=interleave,
        )
    if shardq_v2_enabled(vllm_config):
        logger.warning_once(
            "dcp_prefill_layout='shardq_v2' needs the FlashInfer sparse MLA "
            "(trtllm-gen) backend; DCP ShardQ steps use the stock layout."
        )
    return partial(
        build_dcp_shardq_context,
        mla_token_bytes=mla_bytes,
        index_token_bytes=index_bytes,
        max_pages=workspace_pages(vllm_config),
        max_indexer_keys=get_max_prefill_buffer_size(vllm_config),
        max_logits_bytes=sparse_indexer_max_logits_bytes(vllm_config.kernel_config),
        world=world,
        rank=get_dcp_group().rank_in_group,
        device=device,
        interleave=interleave,
    )
