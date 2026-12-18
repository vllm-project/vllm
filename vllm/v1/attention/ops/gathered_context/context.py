# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill rows under DCP attending a gathered context.

A DCP prefill step runs every query token with all heads against each rank's
1/W of the keys, then merges the indexer top-k and combines the attention
partials across ranks. Instead, per layer, every rank pushes its shard of the
step's prefill requests' KV (indexer pages from the indexer, MLA pages from the
MLA layer after its cache write) into every rank's symmetric-memory workspace,
and each rank scores and attends the prefill rows of its rank-local batch (PCP
or attention PCP) over that context, as without DCP. The step's leading
decodes keep the DCP path.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config import get_current_vllm_config
from vllm.distributed import get_max_dcp_group
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.sparse_utils import request_row_bounds
from vllm.v1.attention.ops.cp_common import direct_cp_enabled, symm_mem
from vllm.v1.attention.ops.gathered_context import PAGE_TOKENS, TABLE_PAGES_ALIGN
from vllm.v1.kv_cache_interface import KVCacheSpec, MLAAttentionSpec, SparseCacheRole

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.model_executor.layers.attention.mla_attention import MLAAttention

# Indexer key formats (fp8 or MXFP4): 16-byte aligned values, one 4-byte scale.
INDEX_SCALE_BYTES = 4

GatheredContextPlanner = Callable[..., "GatheredContext"]


def _sections(token_bytes: int, index: bool) -> tuple[tuple[int, int], ...]:
    if not index:
        return ((0, token_bytes),)
    values = token_bytes - INDEX_SCALE_BYTES
    return ((0, values), (PAGE_TOKENS * values, INDEX_SCALE_BYTES))


def _token_bytes(spec: KVCacheSpec) -> int:
    """Cache bytes per token of a cache the gathered context can hold, or 0:
    one-byte entries in blocks of whole pages, and the indexer's fp8 or MXFP4
    keys."""
    if (
        not isinstance(spec, MLAAttentionSpec)
        or get_dtype_size(spec.dtype) != 1
        or spec.block_size % PAGE_TOKENS
    ):
        return 0
    token_bytes = spec.state_content_size_bytes
    if (
        spec.cache_role is SparseCacheRole.INDEXER
        and token_bytes % 16 != INDEX_SCALE_BYTES
    ):
        return 0
    return token_bytes


def can_gather(*layers: Any) -> bool:
    """Whether the gathered context can hold these layers' caches (None:
    absent)."""
    vllm_config = get_current_vllm_config()
    return all(
        _token_bytes(layer.get_kv_cache_config(vllm_config).spec)
        for layer in layers
        if layer is not None
    )


def use_direct_gather(vllm_config: "VllmConfig") -> bool:
    """Use the direct cache exchange only on supported DCP groups."""
    from vllm.platforms import current_platform
    from vllm.utils.import_utils import has_cutedsl

    pc = vllm_config.parallel_config
    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(100)
        and pc.cp_kv_cache_interleave_size == 1
        and not pc.use_ubatching
        and has_cutedsl()
        and direct_cp_enabled(get_max_dcp_group(), torch.uint8, None)
    )


def gathers_context(layer: Any, vllm_config: "VllmConfig") -> bool:
    """Whether a layer's prefill rows attend a gathered context: under DCP,
    in rank-local batches (PCP or attention PCP)."""
    from vllm.v1.attention.ops.shardq import token_sharded_groups

    parallel_config = vllm_config.parallel_config
    return parallel_config.for_group(
        getattr(layer, "parallel_group", None)
    ).decode_context_parallel_size > 1 and (
        bool(token_sharded_groups(layer))
        or (
            parallel_config.prefill_context_parallel_size > 1
            and use_direct_gather(vllm_config)
        )
    )


def workspace_pages(vllm_config: "VllmConfig") -> int:
    """Workspace pages per cache: `max_model_len` tokens, each request rounded
    up."""
    return (
        cdiv(vllm_config.model_config.max_model_len, PAGE_TOKENS)
        + vllm_config.scheduler_config.max_num_seqs
    )


# The workspace holds the MLA pages, then the indexer pages, each region sized
# for the largest such cache of a layer that gathers its context.
_region_token_bytes: tuple[int, int] | None = None


def _regions(vllm_config: "VllmConfig") -> tuple[int, int]:
    global _region_token_bytes
    if _region_token_bytes is None:
        mla = index = 0
        for layer in vllm_config.compilation_config.static_forward_context.values():
            if not isinstance(layer, AttentionLayerBase) or not gathers_context(
                layer, vllm_config
            ):
                continue
            config = layer.get_kv_cache_config(vllm_config)
            if config is None or not isinstance(config.spec, MLAAttentionSpec):
                continue
            if config.spec.cache_role is SparseCacheRole.INDEXER:
                index = max(index, _token_bytes(config.spec))
            else:
                mla = max(mla, _token_bytes(config.spec))
        _region_token_bytes = mla, index
    return _region_token_bytes


@dataclass
class _Workspace:
    storage: torch.Tensor
    handle: Any
    # Every rank's workspace address, [world].
    peer_ptrs: torch.Tensor


# Shared by every layer; sizes come from the configuration.
_workspace_buffer: _Workspace | None = None


def _workspace(vllm_config: "VllmConfig", device: torch.device) -> _Workspace:
    """The symmetric-memory workspace; every rank allocates it together."""
    global _workspace_buffer
    if _workspace_buffer is None:
        nbytes = workspace_pages(vllm_config) * PAGE_TOKENS * sum(_regions(vllm_config))
        group = get_max_dcp_group().device_group
        assert symm_mem is not None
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
    return _workspace_buffer


_dcp_path_warmed_up = False


def reserve_gathered_context(mla_layer: "MLAAttention", device: torch.device) -> None:
    """In the memory profile run: allocate the workspace (symmetric memory is
    non-torch memory), and run one full step of the DCP path's query gather
    and combine. The gathered context takes most prefill steps off that path,
    so its first step may come late, after the KV cache took the memory its
    NCCL collectives allocate on first use."""
    global _dcp_path_warmed_up
    vllm_config = mla_layer._vllm_config
    if not _token_bytes(mla_layer.get_kv_cache_config(vllm_config).spec):
        return
    _workspace(vllm_config, device)
    dcp = mla_layer.dcp_manager
    assert dcp is not None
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


@dataclass
class _Push:
    """Requests that fit together in the symmetric workspace."""

    block_table: torch.Tensor
    seq_lens: torch.Tensor
    page_starts: torch.Tensor
    output_pages: slice


@dataclass
class GatheredContext:
    """One step's plan to gather one cache's shards of a set of requests."""

    vllm_config: "VllmConfig"
    sections: tuple[tuple[int, int], ...]
    token_bytes: int
    # Where this cache's pages start in the workspace.
    offset: int
    pages: int
    rank: int
    interleave: int
    pushes: list[_Push]
    # Most local 64-token pages of any pushed request on any rank.
    max_local_pages: int
    # int32 [num_reqs, width]: workspace page of each row's request's 64-token
    # block (width a multiple of TABLE_PAGES_ALIGN; decode rows unused).
    block_table: torch.Tensor

    block_size = PAGE_TOKENS

    def view(self, cache: torch.Tensor) -> torch.Tensor:
        """The workspace's pages of this cache, in its dtype."""
        storage = _workspace(self.vllm_config, cache.device).storage
        return torch.as_strided(
            storage.view(cache.dtype),
            (self.pages, PAGE_TOKENS, self.token_bytes),
            (PAGE_TOKENS * self.token_bytes, self.token_bytes, 1),
            self.offset,
        )

    def gather(self, cache: torch.Tensor) -> torch.Tensor:
        """Push this rank's KV shards into every rank's workspace."""
        from vllm.v1.attention.ops.gathered_context.gather import (
            DCP_CONTEXT_PUSH_KERNEL,
        )

        view = self.view(cache)
        buffer = _workspace_buffer
        assert buffer is not None
        # Usually the whole step fits in the workspace. For several long
        # cached prefixes, save each push before reusing its pages.
        result = view
        if len(self.pushes) > 1:
            pages = self.pushes[-1].output_pages.stop
            result = view.new_empty((pages, *view.shape[1:]))
        for push in self.pushes:
            buffer.handle.barrier()  # Peers finished reading the previous push.
            if self.max_local_pages:
                DCP_CONTEXT_PUSH_KERNEL(
                    cache=cache.view(torch.uint8),
                    sections=self.sections,
                    block_table=push.block_table,
                    seq_lens=push.seq_lens,
                    page_starts=push.page_starts,
                    max_local_pages=self.max_local_pages,
                    dst_addrs=buffer.peer_ptrs,
                    dst_offset=self.offset,
                    rank=self.rank,
                    interleave=self.interleave,
                )
            buffer.handle.barrier()
            if result is not view:
                dst = result[push.output_pages]
                dst.copy_(view[: dst.shape[0]])
        return result


def _upload(
    array: np.ndarray, dtype: torch.dtype, device: torch.device
) -> torch.Tensor:
    host = torch.from_numpy(np.ascontiguousarray(array)).to(dtype)
    if device.type == "cuda":
        host = host.pin_memory()
    return host.to(device, non_blocking=True)


def _plan(
    common_attn_metadata: CommonAttentionMetadata,
    num_decodes: int,
    step_metadata: CommonAttentionMetadata | None = None,
    row_requests: np.ndarray | None = None,
    *,
    vllm_config: "VllmConfig",
    token_bytes: int,
    index: bool,
    world: int,
    rank: int,
    device: torch.device,
    interleave: int = 1,
) -> GatheredContext:
    """The context of the rows after `num_decodes` of a rank-local batch.
    Every rank pushes its shard of the requests of the batch's
    rows; under attention PCP, of the requests of the step's
    (`step_metadata`) rows after `num_decodes`, `row_requests` mapping the
    batch's rows to the step's. Every rank derives the same pages."""
    cam = common_attn_metadata
    num_reqs = cam.num_reqs
    if step_metadata is None:
        # A dummy batch bypasses the PCP manager: one row per request.
        req_idx = cam.req_idx if cam.req_idx is not None else np.arange(num_reqs)
        bounds = request_row_bounds(req_idx[num_decodes:num_reqs])
        push_rows = num_decodes + bounds[:-1]
        requests = np.repeat(np.arange(bounds.size - 1), np.diff(bounds))
        request_seq_lens = cam.request_seq_lens_cpu
        if request_seq_lens is None:
            assert cam.seq_lens_cpu_upper_bound is not None
            request_seq_lens = cam.seq_lens_cpu_upper_bound.numpy()
        seq_lens = np.asarray(request_seq_lens)[push_rows].astype(np.int64)
        push_rows_gpu = _upload(push_rows, torch.int64, device)
        push_block_table = cam.block_table_tensor[push_rows_gpu]
    else:
        assert row_requests is not None
        step_reqs = slice(num_decodes, step_metadata.num_reqs)
        requests = row_requests[num_decodes:num_reqs] - num_decodes
        assert step_metadata.seq_lens_cpu_upper_bound is not None
        seq_lens = step_metadata.seq_lens_cpu_upper_bound[step_reqs].numpy()
        push_block_table = step_metadata.block_table_tensor[step_reqs]
    pages = -(-seq_lens.astype(np.int64) // PAGE_TOKENS)
    max_pages = workspace_pages(vllm_config)
    # Columns past a request's pages are never addressed.
    width = -(-int(pages.max()) // TABLE_PAGES_ALIGN) * TABLE_PAGES_ALIGN
    ends = np.cumsum(pages)
    starts = ends - pages
    block_table = np.zeros((num_reqs, width), dtype=np.int32)
    block_table[num_decodes:] = starts[requests, None] + np.arange(width)

    pushes = []
    start = offset = 0
    while start < len(pages):
        stop = int(ends.searchsorted(offset + max_pages, side="right"))
        assert stop > start  # Each request fits alone.
        end = int(ends[stop - 1])
        rows = slice(start, stop)
        pushes.append(
            _Push(
                block_table=push_block_table[rows],
                seq_lens=_upload(seq_lens[rows], torch.int32, device),
                page_starts=_upload(starts[rows] - offset, torch.int32, device),
                output_pages=slice(offset, end),
            )
        )
        start, offset = stop, end
    mla_bytes, _ = _regions(vllm_config)
    return GatheredContext(
        vllm_config=vllm_config,
        sections=_sections(token_bytes, index),
        token_bytes=token_bytes,
        offset=max_pages * PAGE_TOKENS * mla_bytes if index else 0,
        pages=max_pages,
        rank=rank,
        interleave=interleave,
        pushes=pushes,
        max_local_pages=cdiv(
            cdiv(int(seq_lens.max()), world * interleave) * interleave, PAGE_TOKENS
        ),
        block_table=_upload(block_table, torch.int32, device),
    )


def make_gathered_context_planner(
    spec: KVCacheSpec, vllm_config: "VllmConfig", device: torch.device
) -> GatheredContextPlanner:
    """Plan prefill gathers for this builder's sharded cache."""
    token_bytes = _token_bytes(spec)
    if not token_bytes:
        raise NotImplementedError(
            "The DCP gathered context needs one-byte MLA caches in blocks of "
            "whole 64-token pages, and an fp8 or MXFP4 indexer cache."
        )
    # gather imports cutlass, so import it only when used.
    from vllm.v1.attention.ops.gathered_context.gather import DCP_CONTEXT_PUSH_KERNEL

    assert isinstance(spec, MLAAttentionSpec)
    index = spec.cache_role is SparseCacheRole.INDEXER
    group = get_max_dcp_group()
    interleave = vllm_config.parallel_config.cp_kv_cache_interleave_size
    DCP_CONTEXT_PUSH_KERNEL.register_warmup(
        world=group.world_size,
        sections=_sections(token_bytes, index),
        interleave=interleave,
    )
    return partial(
        _plan,
        vllm_config=vllm_config,
        token_bytes=token_bytes,
        index=index,
        world=group.world_size,
        rank=group.rank_in_group,
        interleave=interleave,
        device=device,
    )
