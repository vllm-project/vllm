# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ShardQ prefill steps under DCP: attention over a gathered context.

DCP shards the KV cache by token, so a DCP prefill step runs every query token
with all heads against each rank's 1/W of the keys, merges the indexer's
per-rank top-k across ranks, and combines the attention partials by LSE: per
layer it moves gigabytes and repeats the attention work W times over.

When the TP group is the DCP group, a pure prefill step can instead run as a
TP ShardQ step (vllm.v1.attention.ops.shardq): each rank gathers its requests'
whole context into a symmetric-memory workspace, in token order and in the
paged formats of the MLA and indexer caches, then scores and attends its slice
of the query tokens with all heads over the workspace, exactly as TP ShardQ
does over a replicated cache. No top-k merge and no LSE combine remain.

Per layer, the indexer pushes every rank's owned rows of the step's requests
into all workspaces (prior-context MLA and indexer rows, plus the indexer rows
of the new tokens); the MLA layer then writes the new tokens' MLA rows, which
every rank computes for all tokens, into its own workspace.

A step runs this way when its prefill rows fit the workspace. Its leading
decode rows (rows of at most ``1 + num_speculative_tokens`` tokens, which the
indexer scores on its decode path) keep the DCP path within the step; its
other rows are sharded, including the short prefill pieces that the sparse
MLA backend classifies as decodes. The workspace holds the prefill rows'
requests only. ``DcpShardQPlanner`` decides, and counts the prefill steps and
tokens of each path.

Scope: any sparse MLA layer with a DSA-style fp8 indexer cache, under DCP
with the DCP group equal to the TP group; nothing here is model-specific.
"""

import os
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

import vllm.envs as envs
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import init_logger
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerPrefillChunkMetadata,
    build_prefill_chunk_metadata,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    ConvertReqIndexToGlobalIndexKernel,
)
from vllm.v1.attention.ops.dcp import dcp_a2a_lse_reduce
from vllm.v1.attention.ops.dcp_shardq import PAGE_TOKENS
from vllm.v1.attention.ops.shardq import (
    ShardQSplit,
    _symm_buffer,
    _SymmBuffer,
    fold_split,
    make_shardq_split,
)
from vllm.v1.kv_cache_interface import KVCacheSpec, MLAAttentionSpec

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.attention.ops.dcp_shardq.rank_major import InFlight, RankMajorPlan
    from vllm.v1.attention.ops.dcp import MLADCPManager

logger = init_logger(__name__)

# Workspace block tables are padded to whole multiples of this many pages, so
# their row stride has one Triton specialization.
TABLE_PAGES_ALIGN = 16


@dataclass(frozen=True)
class ContextLayout:
    """Per-token bytes of a DSA layer's MLA and indexer caches."""

    mla_row_bytes: int
    index_row_bytes: int
    index_scale_bytes: int

    @classmethod
    def from_layer(cls, spec: KVCacheSpec, indexer: object) -> "ContextLayout | None":
        """The layout of a DSA layer that DCP ShardQ steps can gather, or None.

        The MLA cache must keep one-byte elements (per-tensor ``fp8``,
        ``nvfp4_ds_mla``) in kernel blocks of whole 64-token pages (a packed
        cache may use e.g. 1024-token blocks), and the indexer fp8 keys
        with one 4-byte scale per ``quant_block_size`` values (or MXFP4 keys:
        64 B of values and 4 B of scales per token).
        """
        k_cache = getattr(indexer, "k_cache", None)
        quant_block = getattr(indexer, "quant_block_size", 0)
        if (
            not isinstance(spec, MLAAttentionSpec)
            or get_dtype_size(spec.dtype) != 1
            or spec.block_size % PAGE_TOKENS
            or k_cache is None
            or not quant_block
        ):
            return None
        if getattr(indexer, "use_fp4_cache", False):
            # MXFP4 keys: head_dim / 2 B of E2M1 values and one UE8M0 scale per
            # 32 values (17 / 32 B per dim), pages of the values then the scales
            # (as the fp8 layout).
            index_row = k_cache.head_dim * 16 // 17
        else:
            # fp8 keys with one 4-byte scale per quant_block values.
            index_row = k_cache.head_dim * quant_block // (quant_block + 4)
        return cls(
            spec.state_content_size_bytes, index_row, k_cache.head_dim - index_row
        )

    @property
    def mla_page_bytes(self) -> int:
        return PAGE_TOKENS * self.mla_row_bytes

    @property
    def index_page_bytes(self) -> int:
        return PAGE_TOKENS * (self.index_row_bytes + self.index_scale_bytes)


# Context tokens the workspace holds (at least max_model_len: it always
# holds one whole request). A step whose prefill rows' context exceeds it runs
# in request groups that each fit (DcpShardQContext.groups), so this only sets
# how many rows share one gather. Measured on VR200 (DCP4 K3.1 DSA layer,
# fp8 KV): steps that fit take the same time at 1M, 2.2M or 4.4M tokens; a
# 16-row step of 2.1M context takes 8.66 ms per layer in one group vs 9.45 ms
# in two. 2M tokens (~1.4 GiB per GPU with fp8 KV) holds a full 32K-token step
# of ~130K-context rows in one group.
WORKSPACE_TOKENS = 2 << 20
# K31DSC_SHARDQ_CONTIG: a DCP ShardQ step of several requests splits its prefill
# tokens request-locally (``_local_split``) instead of by the fold, and the
# rank-major copies skip the ranks without rows of a request (unset: stock).
SHARDQ_CONTIG = os.environ.get("K31DSC_SHARDQ_CONTIG") == "1"
# The keys one token's sparse attention weighs in that split, and how far from an
# even share a rank's work may be to keep a single run of tokens.
SHARDQ_CONTIG_ATTN_KEYS = int(os.environ.get("K31DSC_SHARDQ_CONTIG_A", "65536"))
SHARDQ_CONTIG_TOL = float(os.environ.get("K31DSC_SHARDQ_CONTIG_TOL", "0.02"))
# K31DSC_SHARDQ_PREFETCH: a rank-major step whose rows fit half the workspace's
# MLA pages alternates the halves by DSA layer and copies the next layer's context
# MLA rows into the other half while the layers in between run (unset: stock).
SHARDQ_PREFETCH = os.environ.get("K31DSC_SHARDQ_PREFETCH") == "1"
# A DSA layer's MLA cache (by data_ptr) -> the next DSA layer's, learned from the
# consecutive gathers of one step (every step runs the same layers in order).
_NEXT_MLA_CACHE: dict[int, torch.Tensor] = {}
# The prefetched copies no layer has taken yet (drained before a later gather).
_UNTAKEN: list[Any] = []


def workspace_max_tokens(vllm_config: "VllmConfig") -> int:
    """Tokens of context the workspace holds: ``WORKSPACE_TOKENS``, and at
    least ``max_model_len`` so any one request fits. It costs about
    ``mla_row_bytes + index_row_bytes`` (plus the index scales) per token on
    each rank, ~0.7 GB per 1M tokens with a per-tensor ``fp8`` cache and
    ~0.5 GB with ``nvfp4_ds_mla``. Call it through this module so tests can
    patch it."""
    return max(vllm_config.model_config.max_model_len, WORKSPACE_TOKENS)


def capacity_pages(max_tokens: int, max_reqs: int) -> int:
    """Workspace pages for ``max_tokens`` tokens, each request rounded up."""
    return -(-max_tokens // PAGE_TOKENS) + max_reqs


def dcp_fallback_max_tokens(vllm_config: "VllmConfig", decode_query_len: int) -> int:
    """Most tokens of a step that keeps the DCP path under DCP ShardQ (whose
    steps never fall back for a full workspace): its leading decode rows plus fewer than
    ``sparse_mla_shard_q_min_tokens`` prefill tokens, or a padded step of at
    most the DCP workspace's tokens."""
    from vllm.v1.attention.ops.dcp import get_dcp_workspace_max_num_tokens

    scheduler_config = vllm_config.scheduler_config
    few_tokens = (
        scheduler_config.max_num_seqs * decode_query_len
        + vllm_config.attention_config.sparse_mla_shard_q_min_tokens
        - 1
    )
    return min(
        scheduler_config.max_num_batched_tokens,
        max(few_tokens, get_dcp_workspace_max_num_tokens(vllm_config)),
    )


_PEER_PTRS_HOST: dict[int, list[int]] = {}


def _peer_ptrs_host(buffer: _SymmBuffer) -> list[int]:
    """``buffer``'s peer addresses on the host (cached per buffer)."""
    key = id(buffer)
    ptrs = _PEER_PTRS_HOST.get(key)
    if ptrs is None:
        ptrs = _PEER_PTRS_HOST[key] = buffer.peer_ptrs.tolist()
    return ptrs


def _workspace(layout: ContextLayout, pages: int, device) -> _SymmBuffer:
    # Sizes come from the configuration, so every rank rendezvouses together.
    nbytes = pages * (layout.mla_page_bytes + layout.index_page_bytes)
    return _symm_buffer(
        get_tp_group().device_group, "dcp_shardq_context", nbytes, torch.uint8, device
    )


def reserve_workspace(
    layout: ContextLayout, max_tokens: int, max_reqs: int, device: torch.device
) -> None:
    """Allocate the workspace in the memory profile; symmetric memory lives
    outside the torch caching allocator, so it counts as non-torch memory.
    Also creates the rank-major copies' flag words (a collective)."""
    from vllm.v1.attention.ops.dcp_shardq.rank_major import reserve_flags

    _workspace(layout, capacity_pages(max_tokens, max_reqs), device)
    tp = get_tp_group()
    reserve_flags(tp.device_group, tp.world_size, tp.rank_in_group, device)


# The (group, step shape) keys warm_up_dcp_fallback ran.
_WARMED_UP_DCP_FALLBACK: set[tuple[Any, ...]] = set()


def warm_up_dcp_fallback(dcp_manager: "MLADCPManager", num_tokens: int) -> None:
    """Run ``dcp_manager``'s query gather and output combine of a step of
    ``num_tokens`` tokens, and the combine's Triton kernels for every batch
    size, on dummy inputs (once per process and shape).

    A DCP ShardQ instance takes most prefill steps off the DCP path, so the
    steps that keep it (decode rows, few tokens, a full workspace) may come
    only late, after the KV cache and the caching allocator took the memory.
    Beyond the direct workspaces the DCP path falls back to NCCL collectives,
    which connect their peers and allocate their buffers on first use, and its
    Triton kernels compile on first use; calling this in the memory profile
    run makes both happen there and accounts for them. Every rank of the
    group must call it.
    """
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
    if world == 1 or key in _WARMED_UP_DCP_FALLBACK:
        return
    _WARMED_UP_DCP_FALLBACK.add(key)
    # The gathered query stays alive while the attention writes its partial
    # output and the combine runs, as in a real step.
    gathered_query = None
    if dcp_manager.query_gather is not None:
        gathered_query = dcp_manager.query_gather(
            torch.zeros(
                (num_tokens, dcp_manager.num_heads, dcp_manager.query_head_dim),
                dtype=dcp_manager.query_dtype,
                device=dcp_manager.device,
            )
        )
    # Every head's partial output, as the attention backend returns it.
    partial_output = torch.zeros(
        (num_tokens, world * dcp_manager.num_heads, dcp_manager.output_head_dim),
        dtype=dcp_manager.output_dtype,
        device=dcp_manager.device,
    )
    partial_lse = torch.zeros(
        partial_output.shape[:2], dtype=torch.float32, device=dcp_manager.device
    )

    def batch(num_tokens: int, num_seqs: int) -> dict[str, torch.Tensor]:
        # num_seqs requests of one token each, the last one taking the rest.
        query_start_loc = torch.arange(
            num_seqs + 1, dtype=torch.int32, device=dcp_manager.device
        )
        query_start_loc[-1] = num_tokens
        seq_lens = torch.ones(num_seqs, dtype=torch.int32, device=dcp_manager.device)
        return dict(seq_lens=seq_lens, query_start_loc=query_start_loc)

    dcp_manager.combine(partial_output, partial_lse, **batch(num_tokens, 1))
    if dcp_manager.use_a2a and (
        dcp_manager.direct_a2a is None
        or num_tokens > dcp_manager.direct_a2a.max_num_tokens
    ):
        # The NCCL A2A's pack kernel compiles once per power-of-two
        # bucket of the batch's requests, and both its kernels once per
        # alignment of the per-rank stride of their buffers, a multiple of
        # the token count: a multiple of 16 tokens takes one, an odd count
        # the other one (if any).
        num_seqs = 1
        while num_seqs < 2 * dcp_manager.max_num_seqs and num_seqs <= num_tokens:
            for rows in (round_up(num_seqs, 16), num_seqs | 1):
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


@dataclass
class DcpShardQContext:
    """One step's gathered-context plan (see the module docstring).

    The workspace holds ``pages`` MLA pages, then as many indexer pages.
    """

    layout: ContextLayout
    world: int
    rank: int
    pages: int
    # The step's leading decode rows, which keep the DCP path: its requests
    # before num_decodes and its tokens before num_decode_tokens.
    num_decodes: int
    num_decode_tokens: int
    # The prefill rows' requests: int32 sequence lengths and query start
    # locations, on the device.
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    # Most local 64-token pages of any prefill request on any rank.
    max_local_pages: int
    # int32 [num_reqs, width]: workspace page of each prefill request's
    # 64-token block, addressed like a paged block table by the step's request
    # index (width a multiple of TABLE_PAGES_ALIGN; decode rows' rows unused).
    block_table: torch.Tensor
    # int64 [num_prefill_tokens]: workspace slot of each new prefill token.
    slot_mapping: torch.Tensor
    # Indexer prefill chunks over the workspace, in the non-DCP form (all
    # groups, in order).
    indexer_chunks: list[DeepseekV32IndexerPrefillChunkMetadata]
    # Request groups of the prefill rows (relative to the first prefill row),
    # each fitting the workspace: [lo, hi). Each group's pages start at the
    # workspace's first page, so one block table addresses every group and a
    # group runs while its context is the one in the workspace. Almost every
    # step has one group.
    groups: list[tuple[int, int]] = field(default_factory=list)
    # Each group's indexer chunks.
    group_chunks: list[list[DeepseekV32IndexerPrefillChunkMetadata]] = field(
        default_factory=list
    )
    # Each group's prefill tokens (relative to the first prefill token): G + 1
    # bounds, on the host.
    group_token_bounds: np.ndarray | None = None
    # This rank's ShardQ slice bounds of each group (G + 1, the slice is in
    # request order), set by the planner once the split exists.
    group_local_bounds: np.ndarray | None = None
    # Per layer: the group whose context the workspace holds, and the caches
    # it was gathered from (the indexer gathers, the MLA layer re-gathers the
    # other groups).
    resident_group: int = -1
    gather_args: tuple | None = None
    # Per layer, for a step of several groups: writes the prefill tokens
    # [lo, hi)'s MLA rows into the workspace (set by the MLA layer).
    write_new_tokens: Any = None
    # A step of one group whose MLA rows fit the rank-major layout
    # (rank_major.py): the workspace's MLA pages hold rank-major rows, the
    # context's MLA rows move by the copy engine, and ``mla_slot_mapping``
    # gives the new tokens' rank-major rows (``slot_mapping`` stays the
    # token-ordered one of ``push``).
    rank_major: "RankMajorPlan | None" = None
    # Per layer, under ``rank_major``: the copies into the peers in flight.
    mla_in_flight: "InFlight | None" = None
    # Under SHARDQ_CONTIG: every rank's prefill tokens (relative to the first
    # prefill token, ascending), the planner's split (None: the fold).
    split_tokens: list[np.ndarray] | None = None
    # Under SHARDQ_PREFETCH, a step whose rank-major rows fit half the MLA pages:
    # the plan addresses ``half_pages`` pages, the step's i-th gathered layer uses
    # half i % 2 (``mla_half``), and ``prefetched`` holds the copies started for
    # the next layer (in flight, its MLA cache's and block table's data_ptr).
    half_pages: int = 0
    mla_half: int = 0
    num_layers_gathered: int = 0
    first_mla_cache: Any = None
    prev_mla_cache: Any = None
    prefetched: Any = None

    # The workspace's pages of 64 tokens address its views and block table.
    block_size = PAGE_TOKENS

    @property
    def num_groups(self) -> int:
        return max(len(self.groups), 1)

    def _view(self, dtype: torch.dtype, offset: int, row_bytes: int, device):
        """The workspace pages at ``offset`` as a [pages, 64, row] cache."""
        storage = _workspace(self.layout, self.pages, device).storage
        return torch.as_strided(
            storage.view(dtype),
            (self.pages, PAGE_TOKENS, row_bytes),
            (PAGE_TOKENS * row_bytes, row_bytes, 1),
            offset,
        )

    def mla_view(self, mla_cache: torch.Tensor) -> torch.Tensor:
        """The workspace's MLA pages, typed as ``mla_cache``."""
        layout = self.layout
        if self.half_pages:
            storage = _workspace(layout, self.pages, mla_cache.device).storage
            row_bytes = layout.mla_row_bytes
            return torch.as_strided(
                storage.view(mla_cache.dtype),
                (self.half_pages, PAGE_TOKENS, row_bytes),
                (PAGE_TOKENS * row_bytes, row_bytes, 1),
                self.mla_half * self.half_pages * layout.mla_page_bytes,
            )
        return self._view(mla_cache.dtype, 0, layout.mla_row_bytes, mla_cache.device)

    def index_view(self, index_cache: torch.Tensor) -> torch.Tensor:
        """The workspace's indexer pages, typed as ``index_cache``."""
        layout = self.layout
        return self._view(
            index_cache.dtype,
            self.pages * layout.mla_page_bytes,
            layout.index_row_bytes + layout.index_scale_bytes,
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
    ) -> None:
        """Copy this rank's rows of the prefill requests of ``group`` (all of
        them when the step has one group) of one layer's DCP-local paged
        caches (with the step's kernel block tables) into the workspaces at
        ``dst_addrs``."""
        if self.max_local_pages:
            # gather imports cutlass, so import it only on the SM100 path.
            from vllm.v1.attention.ops.dcp_shardq.gather import (
                DCP_CONTEXT_PUSH_KERNEL,
            )

            lo, hi = self.groups[group] if self.groups else (0, len(self.seq_lens))
            first = self.num_decodes + lo
            last = self.num_decodes + hi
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
                dst_index_offset=self.pages * self.layout.mla_page_bytes,
                rank=self.rank,
                index_row_bytes=self.layout.index_row_bytes,
            )

    def gather(
        self,
        mla_cache: torch.Tensor,
        mla_block_table: torch.Tensor,
        index_cache: torch.Tensor,
        index_block_table: torch.Tensor,
        group: int = 0,
    ) -> torch.Tensor:
        """Push this rank's rows of ``group`` of one layer into every rank's
        workspace (see ``push``) and return the workspace as the indexer's
        cache view, once every rank's rows have landed in it."""
        index_view = self.index_view(index_cache)
        buffer = _workspace(self.layout, self.pages, index_cache.device)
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

    def _gather_rank_major(
        self,
        mla_cache: torch.Tensor,
        mla_block_table: torch.Tensor,
        index_cache: torch.Tensor,
        index_block_table: torch.Tensor,
        buffer: _SymmBuffer,
    ) -> None:
        """Pack this rank's context MLA rows into its region, push the
        indexer rows, then start the MLA rows' copies into the peers on the
        copy engine (the barrier after this call waits for the indexer rows
        only)."""
        from vllm.v1.attention.ops.dcp_shardq import rank_major
        from vllm.v1.attention.ops.dcp_shardq.gather import DCP_CONTEXT_PUSH_KERNEL

        plan = self.rank_major
        assert plan is not None
        peer_ptrs = _peer_ptrs_host(buffer)
        prefetched = None
        if SHARDQ_PREFETCH:
            self._start_layer(mla_cache)
        if self.half_pages:
            prefetched = self._take_prefetched(mla_cache, mla_block_table)
            half_bytes = self.half_pages * self.layout.mla_page_bytes
            self.mla_half = self.num_layers_gathered % 2
            base = self.mla_half * half_bytes
            mla_rows = buffer.storage[base : base + half_bytes]
            peer_ptrs = [ptr + base for ptr in peer_ptrs]
        else:
            mla_rows = buffer.storage[: self.pages * self.layout.mla_page_bytes]
        if prefetched is None:
            rank_major.pack(
                plan, mla_cache, mla_block_table, self.num_decodes, mla_rows
            )
        if self.max_local_pages:
            DCP_CONTEXT_PUSH_KERNEL(
                mla_cache=mla_cache,
                mla_block_table=mla_block_table[self.num_decodes :],
                index_cache=index_cache,
                index_block_table=index_block_table[self.num_decodes :],
                seq_lens=self.seq_lens,
                query_start_loc=self.query_start_loc,
                dst_block_table=self.block_table[self.num_decodes :],
                max_local_pages=self.max_local_pages,
                dst_addrs=buffer.peer_ptrs,
                dst_index_offset=self.pages * self.layout.mla_page_bytes,
                rank=self.rank,
                index_row_bytes=self.layout.index_row_bytes,
                push_mla=False,
            )
        # The copies start once the indexer rows went out: they would slow
        # that push (on the critical path) by sharing NVLink with it.
        packed = torch.cuda.Event()
        packed.record()
        if prefetched is not None:
            self.mla_in_flight = prefetched
        else:
            self.mla_in_flight = rank_major.copy_to_peers(
                plan,
                get_tp_group().device_group,
                peer_ptrs,
                self.layout.mla_row_bytes,
                packed,
                index_cache.device,
            )
        if SHARDQ_PREFETCH:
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
        buffer: _SymmBuffer,
        packed: torch.cuda.Event,
    ) -> None:
        """Learn the layer order; under ``half_pages``, pack the next layer's
        context rows into the other half and copy them into the peers on the
        side stream, after this layer's copies (``packed``: after the barrier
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
        half_bytes = self.half_pages * self.layout.mla_page_bytes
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
            [ptr + base for ptr in _peer_ptrs_host(buffer)],
            self.layout.mla_row_bytes,
            next_packed,
            device,
        )
        self.prefetched = (
            in_flight,
            next_cache.data_ptr(),
            mla_block_table.data_ptr(),
        )
        _UNTAKEN[:] = [in_flight]

    @property
    def mla_slot_mapping(self) -> torch.Tensor:
        """int64 [num_prefill_tokens]: the workspace MLA row of each new
        prefill token (rank-major under ``rank_major``)."""
        if self.rank_major is not None:
            assert self.rank_major.slot_mapping is not None
            return self.rank_major.slot_mapping
        return self.slot_mapping

    def wait_mla(self) -> None:
        """Order the current stream after every rank's context MLA rows landed
        in this rank's workspace (a no-op without ``rank_major``)."""
        if self.mla_in_flight is not None:
            self.mla_in_flight.wait()

    def gathered_indexer_chunks(
        self,
        mla_cache: torch.Tensor,
        mla_block_table: torch.Tensor,
        index_cache: torch.Tensor,
        index_block_table: torch.Tensor,
    ):
        """The indexer's prefill chunks with the workspace view each runs on:
        every group is gathered right before its chunks (every rank runs the
        same groups in the same order), so the last group stays resident."""
        for group in range(self.num_groups):
            view = self.gather(
                mla_cache, mla_block_table, index_cache, index_block_table, group
            )
            chunks = self.group_chunks[group] if self.group_chunks else self.indexer_chunks
            for chunk in chunks:
                yield chunk, view

    def ensure_resident(self, group: int) -> None:
        """Re-gather ``group`` (from the caches this layer's indexer gathered
        from) unless the workspace holds it."""
        if self.resident_group != group:
            assert self.gather_args is not None
            self.gather(*self.gather_args, group)

    def group_tokens(self, group: int) -> tuple[int, int]:
        """The prefill tokens of ``group``, relative to the first one."""
        if self.group_token_bounds is None:
            return 0, int(self.slot_mapping.shape[0])
        return int(self.group_token_bounds[group]), int(
            self.group_token_bounds[group + 1]
        )

    def group_local(self, group: int, num_local: int) -> tuple[int, int]:
        """This rank's ShardQ slice rows of ``group``."""
        if self.group_local_bounds is None:
            return 0, num_local
        return int(self.group_local_bounds[group]), int(
            self.group_local_bounds[group + 1]
        )


# DeepGEMM's prefill logits: rows padded to its 4-token Q block, row stride a
# whole number of 384-key splits rounded to 1024 bytes (bf16: 512 columns).
_LOGITS_ROW_ALIGN = 4
_LOGITS_COL_ALIGN = 384 * 512 // np.gcd(384, 512)


def _logits_width(max_seq_len: int) -> int:
    return round_up(max(max_seq_len, 1), _LOGITS_COL_ALIGN)


def _local_split(
    query_lens: np.ndarray,
    context_lens: np.ndarray,
    world: int,
    attn_keys: int,
    tol: float,
) -> list[np.ndarray] | None:
    """Every rank's tokens (relative to the first prefill token, ascending), or
    None (the fold) for one request: n // world tokens each, as the fold, with
    even work (a token at query position i of a request of context c weighs
    ``attn_keys + c + i + 1`` keys) in few runs of few requests. The requests
    are laid out by context, lightest first; each rank takes a run from the
    light end and one from the heavy end, a single run while its work stays
    within ``tol`` of an even share of the work left."""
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


def _request_rows(
    split_tokens: list[np.ndarray], query_lens: np.ndarray
) -> list[list[np.ndarray]]:
    """Per request, every rank's rows of it (positions within the request)."""
    starts = np.cumsum(query_lens) - query_lens
    out = []
    for lo, ql in zip(starts.tolist(), query_lens.tolist()):
        out.append([t[(t >= lo) & (t < lo + ql)] - lo for t in split_tokens])
    return out


def _rank_query_rows(query_len: int, world: int) -> np.ndarray:
    """Rows of one request of ``query_len`` tokens that each rank scores under
    the ShardQ two-piece fold (``shardq.fold_split``)."""
    pieces = 2 * world
    bounds = (np.arange(pieces + 1) * query_len) // pieces
    lens = np.diff(bounds)
    return lens[:world] + lens[world:][::-1]


def _rank_chunk_specs(
    seq_lens: np.ndarray,
    query_lens: np.ndarray,
    max_keys: int,
    max_logits_elems: int,
    world: int,
    rank: int,
    req_rows: list[list[np.ndarray]] | None = None,
) -> list[tuple[slice, slice]]:
    """This rank's indexer chunks of prefill requests ``seq_lens`` /
    ``query_lens``: (request slice, query-token slice of those requests).

    Each rank scores only its ShardQ rows (two fold pieces per request,
    ``fold_split``, or ``req_rows``: every rank's rows of each request under
    ``_local_split``), so the logits budget bounds a chunk's *local* rows:
    (most rows any rank scores in the chunk, padded to DeepGEMM's 4-row Q
    block) x (the aligned logits row width) <= ``max_logits_elems``.
    Consecutive requests share a chunk while their keys fit ``max_keys`` and
    their logits fit the budget; every rank derives the same plan.

    A request that does not fit alone is cut into the fewest parts whose rows
    fit, and each rank cuts *its own* rows of the request into that many equal
    parts: every rank then scores equal row counts in the same number of
    calls (cutting the global token range instead leaves each rank a
    different, misaligned share of each part, e.g. 435 / 426 + 9 / 142 + 293,
    and the top-k and logits launches pay per call). The rows scored, hence
    the top-k, are unchanged.
    """
    if req_rows is None:
        rows = [fold_split(np.array([0, int(q)]), world) for q in query_lens]
    else:
        rows = req_rows
    n = len(seq_lens)
    out: list[tuple[slice, slice]] = []
    i = 0
    while i < n:
        start, chunk_rows, keys, width = i, np.zeros(world, np.int64), 0, 0
        while i < n:
            new_rows = chunk_rows + np.array([len(r) for r in rows[i]], np.int64)
            new_width = max(width, _logits_width(int(seq_lens[i])))
            new_keys = keys + int(seq_lens[i])
            padded = round_up(int(new_rows.max()), _LOGITS_ROW_ALIGN)
            if new_keys > max_keys or padded * new_width > max_logits_elems:
                break
            chunk_rows, keys, width = new_rows, new_keys, new_width
            i += 1
        if i > start:
            # Whole requests; a rank owning none of their rows skips the chunk.
            if any(len(rows[q][rank]) for q in range(start, i)):
                out.append(
                    (slice(start, i), slice(0, int(query_lens[start:i].sum())))
                )
            continue
        # One request over the budget: the fewest equal parts of every rank's
        # rows that fit (at least one 4-row block per part).
        max_rows = max_logits_elems // _logits_width(int(seq_lens[i]))
        max_rows = max(
            _LOGITS_ROW_ALIGN, max_rows // _LOGITS_ROW_ALIGN * _LOGITS_ROW_ALIGN
        )
        local_max = max(len(r) for r in rows[i])
        parts = max(1, -(-local_max // max_rows))
        own = rows[i][rank]
        cuts = [(j * len(own)) // parts for j in range(parts + 1)]
        keep = [j for j in range(parts) if cuts[j] < cuts[j + 1]]
        if keep:
            # Each part runs from this rank's first row of it (0 for the first
            # part, which gathers the request's keys) to the next part's.
            starts = [0] + [int(own[cuts[j]]) for j in keep[1:]]
            starts.append(int(query_lens[i]))
            out.extend(
                (slice(i, i + 1), slice(lo, hi)) for lo, hi in zip(starts, starts[1:])
            )
        i += 1
    return out


def build_dcp_shardq_context(
    common_attn_metadata: CommonAttentionMetadata,
    layout: ContextLayout,
    max_pages: int,
    max_indexer_keys: int,
    max_logits_elems: int,
    world: int,
    rank: int,
    device: torch.device,
    num_decodes: int = 0,
) -> DcpShardQContext | None:
    """The context plan of a step's prefill rows (its requests from
    ``num_decodes`` on) on DCP rank ``rank`` of ``world``. When their context
    exceeds the ``max_pages`` workspace pages, they run in consecutive
    request groups that each fit (one request always fits: the workspace
    holds at least ``max_model_len`` tokens).

    Every rank derives the same groups and workspace layout; the push kernel
    finds each rank's rows from the step's device sequence lengths. Only the
    indexer chunks are per rank (``_rank_chunk_specs``): no collective runs
    between a group's chunks.
    """
    num_reqs = common_attn_metadata.num_reqs
    query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1]
    seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
    assert seq_lens_cpu is not None
    # Exact for prefill rows.
    seq_lens_cpu = seq_lens_cpu[:num_reqs]
    qsl = query_start_loc_cpu.numpy().astype(np.int64)[num_decodes:]
    num_decode_tokens = int(qsl[0])
    query_lens = np.diff(qsl)
    seq_lens = seq_lens_cpu.numpy().astype(np.int64)[num_decodes:]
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

    context_lens = seq_lens - query_lens
    # Rank 0 holds the most rows: ceil(seq_len / world).
    max_local_pages = -(-int(seq_lens.max()) // (world * PAGE_TOKENS))
    # Columns past a request's pages are never addressed.
    width = -(-int(pages.max()) // TABLE_PAGES_ALIGN) * TABLE_PAGES_ALIGN
    block_table = np.zeros((num_reqs, width), dtype=np.int64)
    block_table[num_decodes:] = page_start[:, None] + np.arange(width)
    slot_mapping = np.repeat(
        page_start * PAGE_TOKENS + context_lens - (qsl[:-1] - qsl[0]), query_lens
    ) + np.arange(int(qsl[-1] - qsl[0]))

    def to_device(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        host = torch.from_numpy(np.ascontiguousarray(array)).to(dtype)
        if device.type == "cuda":
            host = host.pin_memory()
        return host.to(device, non_blocking=True)

    block_table_gpu = to_device(block_table, torch.int32)
    seq_lens_gpu = common_attn_metadata.seq_lens[:num_reqs]
    split_tokens = req_rows = None
    if SHARDQ_CONTIG and world > 1:
        split_tokens = _local_split(
            query_lens,
            context_lens,
            world,
            SHARDQ_CONTIG_ATTN_KEYS,
            SHARDQ_CONTIG_TOL,
        )
        if split_tokens is not None:
            req_rows = _request_rows(split_tokens, query_lens)
    prefill_seq_lens_cpu = seq_lens_cpu[num_decodes:]
    group_chunks = []
    for g_lo, g_hi in groups:
        # A group's chunks never span two groups: each runs over one gather.
        chunk_specs = _rank_chunk_specs(
            prefill_seq_lens_cpu[g_lo:g_hi].numpy(),
            query_lens[g_lo:g_hi],
            max_indexer_keys,
            max_logits_elems,
            world,
            rank,
            None if req_rows is None else req_rows[g_lo:g_hi],
        )
        chunks = [
            build_prefill_chunk_metadata(
                num_decodes + g_lo + req_slice.start,
                num_decodes + g_lo + req_slice.stop,
                common_attn_metadata.query_start_loc,
                query_start_loc_cpu,
                seq_lens_gpu,
                seq_lens_gpu,
                seq_lens_cpu,
                block_table_gpu,
                1,
                query_slice=query_slice,
                skip_kv_gather=query_slice.start > 0,
            )
            for req_slice, query_slice in chunk_specs
        ]
        group_chunks.append([chunk for chunk in chunks if chunk is not None])
    indexer_chunks = [chunk for chunks in group_chunks for chunk in chunks]
    rank_major = None
    half_pages = 0
    if len(groups) == 1 and world > 1:
        from vllm.v1.attention.ops.dcp_shardq.rank_major import (
            plan_rank_major,
            rank_major_slots,
        )

        if SHARDQ_PREFETCH:
            half_pages = max_pages // 2
            rank_major = plan_rank_major(
                seq_lens,
                query_lens,
                num_decodes,
                half_pages,
                PAGE_TOKENS,
                world,
                rank,
                to_device,
            )
        if rank_major is None:
            half_pages = 0
            rank_major = plan_rank_major(
                seq_lens,
                query_lens,
                num_decodes,
                max_pages,
                PAGE_TOKENS,
                world,
                rank,
                to_device,
            )
        if rank_major is not None:
            rank_major.slot_mapping = to_device(
                rank_major_slots(rank_major, seq_lens, query_lens), torch.int64
            )
            if req_rows is not None:
                rank_major.needs = np.array(
                    [[len(r) > 0 for r in rows] for rows in req_rows], dtype=bool
                )
    rel_qsl = qsl - qsl[0]
    group_token_bounds = np.array(
        [rel_qsl[g_lo] for g_lo, _ in groups] + [rel_qsl[-1]], dtype=np.int64
    )
    return DcpShardQContext(
        layout=layout,
        world=world,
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
        indexer_chunks=indexer_chunks,
        groups=groups,
        group_chunks=group_chunks,
        group_token_bounds=group_token_bounds,
        rank_major=rank_major,
        split_tokens=split_tokens,
        half_pages=half_pages if rank_major is not None else 0,
    )


class _GatheredContextIndexRemap(ConvertReqIndexToGlobalIndexKernel):
    """The sparse-MLA top-k remap as a DCP ShardQ step runs it
    (SparseMLACommonImpl.forward_mqa_shardq): onto the workspace's 64-token
    pages, without DCP, with valid counts, through a block table padded to
    TABLE_PAGES_ALIGN pages. Its Triton kernel is the one every
    ConvertReqIndexToGlobalIndexKernel launches, so warming these keys here
    warms the runtime launches."""

    def get_warmup_keys(  # type: ignore[override]
        self, *, num_topk_tokens: int, world: int = 1, rank: int = 0
    ) -> list[ConvertReqIndexToGlobalIndexKernel.CompileKey]:
        # The token-ordered workspace, and the rank-major MLA rows
        # (rank_major.py: the prefill-workspace mode, de-interleaved by DCP).
        return [
            self.dispatch(
                BLOCK_SIZE=PAGE_TOKENS,
                BLOCK_STRIDE_ROWS=PAGE_TOKENS,
                BLOCK_N=128,
                NUM_TOPK_TOKENS=num_topk_tokens,
                HAS_PREFILL_WORKSPACE=rank_major,
                HAS_IDX_MAPPING=False,
                COUNT_VALID=True,
                COMPACT_TO_FRONT=True,
                DCP_SIZE=world if rank_major else 1,
                DCP_RANK=rank if rank_major else 0,
                DCP_INTERLEAVE=1,
                max_num_blocks_per_req=TABLE_PAGES_ALIGN,
            )
            for rank_major in ((False, True) if world > 1 else (False,))
        ]


_GATHERED_CONTEXT_INDEX_REMAP = _GatheredContextIndexRemap()


def register_warmup(layout: ContextLayout, world: int, num_topk_tokens: int) -> None:
    """Register the JIT kernels that only DCP ShardQ steps launch with the
    active warmup registry: the context push and the top-k remap onto the
    workspace. (The prefill chunk metadata kernel warms its non-DCP form when
    ``sparse_mla_shard_q`` is set under DCP; ShardQ's exchange kernel warms
    with every ShardQ layer.)"""
    # gather imports cutlass, so import it only on the SM100 path.
    from vllm.v1.attention.ops.dcp_shardq.gather import DCP_CONTEXT_PUSH_KERNEL

    from vllm.v1.attention.ops.dcp_shardq.rank_major import (
        RANK_MAJOR_PACK_KERNEL,
        RANK_MAJOR_SIGNAL_KERNEL,
    )

    DCP_CONTEXT_PUSH_KERNEL.register_warmup(
        world=world,
        mla_row_bytes=layout.mla_row_bytes,
        index_row_bytes=layout.index_row_bytes,
        index_scale_bytes=layout.index_scale_bytes,
    )
    RANK_MAJOR_PACK_KERNEL.register_warmup(row_bytes=layout.mla_row_bytes, world=world)
    RANK_MAJOR_SIGNAL_KERNEL.register_warmup(world=world)
    _GATHERED_CONTEXT_INDEX_REMAP.register_warmup(
        num_topk_tokens=num_topk_tokens,
        world=world,
        rank=get_tp_group().rank_in_group,
    )


SHARDQ = "ShardQ"
# Why a step keeps the DCP path.
DENSE_MHA = "dense MHA"
FEW_TOKENS = "few tokens"
PADDED = "padded"
WORKSPACE = "workspace full"


class DcpShardQStats:
    """Steps with prefill rows, and their prefill tokens, by path: ShardQ, or
    the DCP path and why. Rank 0 logs them at most every
    VLLM_LOG_STATS_INTERVAL seconds, for the steps since its previous report
    and in total, labeled with the layers of the metadata builder that plans
    them. Every step the builder plans counts, the runner's profile and warmup
    steps included."""

    def __init__(self, log: bool, label: str = "") -> None:
        self.log = log
        self.label = label
        self.interval = envs.VLLM_LOG_STATS_INTERVAL
        self.last_report = time.monotonic()
        # Path -> [steps, tokens].
        self.recent: dict[str, list[int]] = {}
        self.total: dict[str, list[int]] = {}
        # ShardQ steps that ran in more than one request group: [steps, groups].
        self.grouped = [0, 0]

    def record(self, path: str, num_tokens: int) -> None:
        for counts in (self.recent, self.total):
            entry = counts.setdefault(path, [0, 0])
            entry[0] += 1
            entry[1] += num_tokens
        if self.log:
            now = time.monotonic()
            if now - self.last_report >= self.interval:
                self.last_report = now
                logger.info("%s", self.report())
                self.recent.clear()
                self.grouped = [0, 0]

    @staticmethod
    def _share(counts: dict[str, list[int]]) -> tuple[int, int, int, int]:
        steps, tokens = counts.get(SHARDQ, (0, 0))
        all_steps = sum(c[0] for c in counts.values())
        all_tokens = sum(c[1] for c in counts.values())
        return steps, all_steps, tokens, all_tokens

    def report(self) -> str:
        steps, all_steps, tokens, all_tokens = self._share(self.recent)
        _, _, total_tokens, total_all = self._share(self.total)
        fallback = ", ".join(
            f"{path} {c[0]} steps / {c[1]} tokens"
            for path, c in sorted(self.recent.items())
            if path != SHARDQ
        )
        return (
            f"DCP ShardQ prefill{f' [{self.label}]' if self.label else ''}: "
            f"{steps}/{all_steps} steps, "
            f"{tokens}/{all_tokens} tokens "
            f"({100 * tokens / max(all_tokens, 1):.1f}%; "
            f"{100 * total_tokens / max(total_all, 1):.1f}% since start) on "
            f"ShardQ; DCP path: {fallback or 'none'}; "
            f"grouped steps {self.grouped[0]} ({self.grouped[1]} groups)"
        )


class DcpShardQPlanner:
    """Plans the DCP ShardQ steps of one metadata builder (see the module
    docstring); every rank reaches the same decisions from the same batch."""

    def __init__(
        self,
        layout: ContextLayout,
        max_pages: int,
        max_indexer_keys: int,
        max_logits_elems: int,
        min_tokens: int,
        max_decode_query_len: int,
        world: int,
        rank: int,
        device: torch.device,
        label: str = "",
        max_fallback_tokens: int | None = None,
    ) -> None:
        self.layout = layout
        # Most tokens of a DCP-path step the memory profile reserved.
        self.max_fallback_tokens = (
            max_fallback_tokens if max_fallback_tokens is not None else 1 << 62
        )
        self.max_pages = max_pages
        self.max_indexer_keys = max_indexer_keys
        self.max_logits_elems = max_logits_elems
        self.min_tokens = min_tokens
        self.max_decode_query_len = max_decode_query_len
        self.world = world
        self.rank = rank
        self.device = device
        self.stats = DcpShardQStats(log=rank == 0, label=label)

    def plan(
        self, common_attn_metadata: CommonAttentionMetadata, use_dense_mha: bool
    ) -> tuple[ShardQSplit, DcpShardQContext] | None:
        """The prefill rows' token split and context plan of a step that runs
        as a DCP ShardQ step, or None for the DCP path.

        The step's leading decode rows (the requests of at most
        ``max_decode_query_len`` tokens before its first longer one, which the
        indexer scores on its decode path) keep the DCP path; the split and
        the plan cover the rest. A step without prefill rows is not counted.

        ``use_dense_mha``: the step's prefill rows take dense MHA.
        """
        num_reqs = common_attn_metadata.num_reqs
        num_tokens = common_attn_metadata.num_actual_tokens
        if num_reqs == 0 or num_tokens == 0:
            return None
        qsl = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1].numpy()
        qsl = qsl.astype(np.int64)
        query_lens = np.diff(qsl)
        is_prefill = query_lens > self.max_decode_query_len
        if not is_prefill.any():
            return None
        num_decodes = int(is_prefill.argmax())
        num_prefill_tokens = num_tokens - int(qsl[num_decodes])
        context = None
        if qsl[-1] != num_tokens or query_lens.min() == 0:
            path = PADDED
        elif use_dense_mha:
            path = DENSE_MHA
        elif num_prefill_tokens < self.min_tokens:
            path = FEW_TOKENS
        else:
            context = build_dcp_shardq_context(
                common_attn_metadata,
                self.layout,
                self.max_pages,
                self.max_indexer_keys,
                self.max_logits_elems,
                self.world,
                self.rank,
                self.device,
                num_decodes,
            )
            path = SHARDQ if context is not None else WORKSPACE
        self.stats.record(path, num_prefill_tokens)
        if context is None:
            # Dense MHA rows take no MQA combine; the others are bounded.
            if path != DENSE_MHA and num_tokens > self.max_fallback_tokens:
                logger.warning_once(
                    "A %d-token step keeps the DCP path (%s), more than the %d "
                    "tokens the memory profile reserved for it.",
                    num_tokens,
                    path,
                    self.max_fallback_tokens,
                )
            return None
        split = make_shardq_split(
            qsl[num_decodes:] - qsl[num_decodes],
            self.world,
            self.rank,
            self.device,
            per_rank=context.split_tokens,
        )
        if len(context.groups) > 1:
            # The split lists this rank's tokens in request order (each
            # request's two pieces ascending), so each group's are one
            # contiguous run of the slice.
            assert context.group_token_bounds is not None
            context.group_local_bounds = np.searchsorted(
                split.local_idx_cpu, context.group_token_bounds
            )
            self.stats.grouped[0] += 1
            self.stats.grouped[1] += len(context.groups)
        return split, context
