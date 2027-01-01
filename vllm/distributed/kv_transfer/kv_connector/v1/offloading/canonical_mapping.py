# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Derivation of canonical page mappings for KV offloading.

The only place in the offloading stack that reasons about parallelism
(TP/DCP/PCP); everything downstream consumes byte mappings. The canonical
page of a layer is the full offloaded block without parallelism: all KV
heads, all block_size * dcp * pcp tokens, in the worker's page encoding.
Uncertifiable layers get an opaque fallback mapping (fail closed).
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import torch

from vllm.config.cache import _layout_from_name
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayout,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_offload.base import CanonicalPageMapping, CopyRun

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Version of the canonical byte format; bump on any layout change
CANONICAL_FORMAT_VERSION = 3


def canonical_format_id(kv_cache_layout: str) -> str:
    """Identity of the canonical byte format, for namespacing persisted KV.
    Canonical pages keep the worker's KV layout family, so the id couples the
    format version with that family; consumers must match it exactly. The family
    keeps its historical NHD/HND spelling so ids stay stable for KV persisted
    before the layout enum existed."""
    layout = KVCacheLayout[kv_cache_layout]
    legacy = {KVCacheLayout.LBNHC: "nhd", KVCacheLayout.LBHNC: "hnd"}
    family = legacy.get(layout, layout.name.lower())
    return f"v{CANONICAL_FORMAT_VERSION}-{family}"


@dataclass(frozen=True, slots=True)
class _RankContext:
    """Sharding parameters of one worker rank within the offload group."""

    tp_size: int
    dcp_size: int
    pcp_size: int
    interleave: int
    total_kv_heads: int
    rank: int

    @property
    def cp_size(self) -> int:
        return self.dcp_size * self.pcp_size

    @property
    def tp_rank(self) -> int:
        return self.rank % self.tp_size

    @property
    def total_cp_rank(self) -> int:
        pcp_rank = self.rank // self.tp_size
        return pcp_rank * self.dcp_size + self.tp_rank % self.dcp_size

    @property
    def portable(self) -> bool:
        # Under PCP > 1, KV tokens remain replicated across PCP-only ranks and
        # shard by dcp_size rather than cp_size, so pages are not topology-free.
        return self.pcp_size == 1


@dataclass(frozen=True, slots=True)
class ByteRegion:
    """A byte region within a page that repeats once per token."""

    local_offset: int
    canonical_offset: int
    bytes_per_token: int
    canonical_token_stride: int


def _coalesce_runs(runs: list[CopyRun]) -> tuple[CopyRun, ...]:
    """Collapse contiguous fragments within and across runs to minimize the
    number of copy ops (e.g. a single-rank mapping becomes one whole-page run).
    """
    out: list[CopyRun] = []
    for run in runs:
        if (
            run.num_fragments > 1
            and run.local_stride == run.fragment_size
            and run.canonical_stride == run.fragment_size
        ):
            size = run.fragment_size * run.num_fragments
            run = CopyRun(run.local_offset, run.canonical_offset, size, 1, size, size)
        prev = out[-1] if out else None
        if (
            prev is not None
            and prev.num_fragments == 1
            and run.num_fragments == 1
            and prev.local_offset + prev.fragment_size == run.local_offset
            and prev.canonical_offset + prev.fragment_size == run.canonical_offset
        ):
            size = prev.fragment_size + run.fragment_size
            out[-1] = CopyRun(
                prev.local_offset, prev.canonical_offset, size, 1, size, size
            )
        else:
            out.append(run)
    return tuple(out)


def _local_to_canonical_token(local_idx: int, ctx: _RankContext) -> int:
    """Canonical position of one of this rank's local token indices."""
    chunk, pos_in_chunk = divmod(local_idx, ctx.interleave)
    return (chunk * ctx.cp_size + ctx.total_cp_rank) * ctx.interleave + pos_in_chunk


def _interleave_cp_tokens(
    regions: list[ByteRegion],
    num_tokens: int,
    ctx: _RankContext,
    token_offset: int = 0,
) -> tuple[CopyRun, ...]:
    """Place each region's num_tokens rows at their canonical token positions,
    one run per chunk of interleaved tokens."""
    runs: list[CopyRun] = []
    for region in regions:
        if ctx.cp_size == 1:
            runs.append(
                CopyRun(
                    region.local_offset,
                    region.canonical_offset
                    + token_offset * region.canonical_token_stride,
                    region.bytes_per_token,
                    num_tokens,
                    region.bytes_per_token,
                    region.canonical_token_stride,
                )
            )
            continue
        for chunk_start in range(0, num_tokens, ctx.interleave):
            canonical_token = _local_to_canonical_token(chunk_start + token_offset, ctx)
            runs.append(
                CopyRun(
                    region.local_offset + chunk_start * region.bytes_per_token,
                    region.canonical_offset
                    + canonical_token * region.canonical_token_stride,
                    region.bytes_per_token,
                    ctx.interleave,
                    region.bytes_per_token,
                    region.canonical_token_stride,
                )
            )
    return _coalesce_runs(runs)


def _packed_kv_regions(
    kv_cache: torch.Tensor,
    spec: AttentionSpec,
    head_shard: int,
    num_head_shards: int,
    cp_size: int,
    prefer_hnd: bool,
) -> list[ByteRegion] | None:
    """K and V adjacent per (token, head), in NHD or HND stride order."""
    bs, heads = spec.block_size, spec.num_kv_heads
    elem = kv_cache.element_size()
    head_elems = 2 * spec.head_size
    if heads * bs * head_elems * elem != spec.real_page_size_bytes:
        return None
    _, head_stride, token_stride, inner_stride = kv_cache.stride()
    if inner_stride != 1:
        return None
    head_bytes = head_elems * elem
    token_row_bytes = heads * head_bytes

    if (
        not prefer_hnd
        and head_stride == head_elems
        and token_stride == heads * head_elems
    ):  # NHD
        return [
            ByteRegion(
                local_offset=0,
                canonical_offset=head_shard * token_row_bytes,
                bytes_per_token=token_row_bytes,
                canonical_token_stride=num_head_shards * token_row_bytes,
            )
        ]

    if head_stride == bs * head_elems and token_stride == head_elems:  # HND
        canonical_span = bs * cp_size  # canonical tokens per offloaded block
        return [
            ByteRegion(
                local_offset=head * bs * head_bytes,
                canonical_offset=(head_shard * heads + head)
                * canonical_span
                * head_bytes,
                bytes_per_token=head_bytes,
                canonical_token_stride=head_bytes,
            )
            for head in range(heads)
        ]
    return None


def _split_kv_regions(
    kv_cache: torch.Tensor,
    spec: AttentionSpec,
    head_shard: int,
    num_head_shards: int,
    cp_size: int,
    prefer_hnd: bool,
) -> list[ByteRegion] | None:
    """K and V in separate page halves, in NHD or HND stride order."""
    bs, heads, head_size = spec.block_size, spec.num_kv_heads, spec.head_size
    elem = kv_cache.element_size()
    if 2 * bs * heads * head_size * elem != spec.real_page_size_bytes:
        return None
    _, half_stride, token_stride, head_stride, inner_stride = kv_cache.stride()
    if inner_stride != 1 or half_stride != bs * heads * head_size:
        return None
    head_bytes = head_size * elem
    token_row_bytes = heads * head_bytes
    canonical_span = bs * cp_size  # canonical tokens per offloaded block

    if (
        not prefer_hnd
        and token_stride == heads * head_size
        and head_stride == head_size
    ):  # NHD
        canonical_half_bytes = canonical_span * num_head_shards * token_row_bytes
        return [
            ByteRegion(
                local_offset=half * bs * token_row_bytes,
                canonical_offset=half * canonical_half_bytes
                + head_shard * token_row_bytes,
                bytes_per_token=token_row_bytes,
                canonical_token_stride=num_head_shards * token_row_bytes,
            )
            for half in range(2)  # K, then V
        ]

    if head_stride == bs * head_size and token_stride == head_size:  # HND
        local_half_bytes = bs * heads * head_bytes
        total_heads = num_head_shards * heads
        return [
            ByteRegion(
                local_offset=half * local_half_bytes + head * bs * head_bytes,
                canonical_offset=(half * total_heads + head_shard * heads + head)
                * canonical_span
                * head_bytes,
                bytes_per_token=head_bytes,
                canonical_token_stride=head_bytes,
            )
            for half in range(2)
            for head in range(heads)
        ]
    return None


def _attention_byte_regions(
    kv_cache: torch.Tensor,
    spec: AttentionSpec,
    num_blocks: int,
    head_shard: int,
    num_head_shards: int,
    cp_size: int,
    layout: KVCacheLayout | None = None,
) -> list[ByteRegion] | None:
    """Byte regions of an attention page, given this rank's head shard.
    None when the physical layout is not recognized (fail closed)."""
    bs, heads, head_size = spec.block_size, spec.num_kv_heads, spec.head_size
    # A one-token, one-head kernel page has identical NHD and HND strides.
    # The manager page still needs the configured order across TP shards.
    prefer_hnd = bs == heads == 1 and layout is not None and layout.is_block_contiguous
    if tuple(kv_cache.shape) == (num_blocks, heads, bs, 2 * head_size):
        return _packed_kv_regions(
            kv_cache, spec, head_shard, num_head_shards, cp_size, prefer_hnd
        )
    if tuple(kv_cache.shape) == (num_blocks, 2, bs, heads, head_size):
        return _split_kv_regions(
            kv_cache, spec, head_shard, num_head_shards, cp_size, prefer_hnd
        )
    return None


def certify_canonical_layer(
    spec: KVCacheSpec,
    manager_cls: type[SingleTypeKVCacheManager] = FullAttentionManager,
    *,
    tp_size: int,
    dcp_size: int,
    pcp_size: int = 1,
    interleave: int = 1,
    total_kv_heads: int = 0,
    kv_cache_layout: str | None = None,
    allow_kernel_block_splitting: bool = True,
) -> int | None:
    """Certified writer count for one canonical layer, or None (fail closed)."""
    if not isinstance(spec, AttentionSpec):
        return None
    if kv_cache_layout is not None:
        layout = _layout_from_name(kv_cache_layout)
        # A single MLA head stays contiguous even when H precedes L or B.
        if not layout.is_block_compact and not (
            type(spec) is MLAAttentionSpec and spec.num_kv_heads == 1
        ):
            return None
    if spec.kv_quant_mode.is_per_token_head or spec.tokens_per_state != 1:
        return None
    cp_size = dcp_size * pcp_size
    alignment = spec.block_stride_alignment
    if (
        isinstance(alignment, MultipleOf)
        and math.gcd(alignment.base, spec.block_size) != spec.block_size
    ):
        if type(spec) is MLAAttentionSpec:
            if spec.page_size_bytes != spec.real_page_size_bytes:
                return None
        elif not allow_kernel_block_splitting or cp_size > 1:
            return None
    bs = spec.block_size
    page = spec.real_page_size_bytes
    if dcp_size > 1 and (not spec.dcp_sharded or spec.page_size_bytes != page):
        return None
    if cp_size > 1 and (interleave > bs or bs % interleave != 0):
        return None

    if type(spec) is MLAAttentionSpec:
        # TP-replicated latent; CP shards its tokens across the DCP groups.
        # Sparse indexer pages pack all tokens' keys before their scales
        # ([K_0..K_{bs-1}][S_0..S_{bs-1}]), so they are not uniform token rows
        # and cannot be token-interleaved across CP ranks yet.
        if (
            not issubclass(manager_cls, FullAttentionManager)
            or spec.num_head_slots is not None
            or page % bs != 0
            or tp_size % dcp_size != 0
            or (
                cp_size > 1
                and (
                    spec.cache_role is SparseCacheRole.INDEXER
                    or spec.alignment is not None
                )
            )
        ):
            return None
        return tp_size // dcp_size
    if isinstance(spec, MLAAttentionSpec):
        return None

    if not issubclass(manager_cls, (FullAttentionManager, SlidingWindowManager)):
        return None
    if (
        spec.num_head_slots is not None
        or spec.state_content_bytes is not None
        or spec.head_size_v != spec.head_size
    ):
        return None
    if total_kv_heads <= 0 or spec.num_kv_heads != max(1, total_kv_heads // tp_size):
        return None
    if total_kv_heads >= tp_size:
        if total_kv_heads % tp_size != 0:
            return None
        replication = 1
    else:
        if tp_size % total_kv_heads != 0:
            return None
        replication = tp_size // total_kv_heads
    # DCP shards tokens across ranks holding replicated KV.
    if replication % dcp_size != 0:
        return None
    return replication // dcp_size


def _layer_mapping(
    spec: KVCacheSpec,
    kv_cache: torch.Tensor | list[torch.Tensor] | None,
    num_blocks: int,
    ctx: _RankContext,
    manager_cls: type[SingleTypeKVCacheManager] = FullAttentionManager,
    kv_cache_layout: str | None = None,
    *,
    allow_kernel_block_splitting: bool = True,
) -> CanonicalPageMapping | None:
    """Certified mapping for one layer at one rank, or None (fail closed)."""
    num_writers = certify_canonical_layer(
        spec,
        manager_cls,
        tp_size=ctx.tp_size,
        dcp_size=ctx.dcp_size,
        pcp_size=ctx.pcp_size,
        interleave=ctx.interleave,
        total_kv_heads=ctx.total_kv_heads,
        kv_cache_layout=kv_cache_layout,
        allow_kernel_block_splitting=allow_kernel_block_splitting,
    )
    if num_writers is None:
        return None
    assert isinstance(spec, AttentionSpec)
    bs = spec.block_size
    page = spec.real_page_size_bytes

    if isinstance(spec, MLAAttentionSpec):
        row = page // bs
        if kv_cache is not None:
            if not isinstance(kv_cache, torch.Tensor) or kv_cache.ndim != 4:
                return None
            elem = kv_cache.element_size()
            kbs = kv_cache.shape[2]
            if (
                row % elem
                or kbs <= 0
                or bs % kbs
                or tuple(kv_cache.shape)
                != (num_blocks * (bs // kbs), 1, kbs, row // elem)
                or kv_cache.stride(3) != 1
                or (kbs > 1 and kv_cache.stride(2) * elem != row)
                or (kbs < bs and kv_cache.stride(0) * elem != kbs * row)
            ):
                return None
        return CanonicalPageMapping(
            canonical_page_size_bytes=ctx.cp_size * page,
            local_page_size_bytes=page,
            runs=_interleave_cp_tokens([ByteRegion(0, 0, row, row)], bs, ctx),
            num_writers=num_writers,
            writer_index=ctx.tp_rank // ctx.dcp_size,
            parallelism_agnostic=ctx.portable,
        )

    if not isinstance(kv_cache, torch.Tensor):
        return None
    replication = num_writers * ctx.dcp_size
    num_head_shards = ctx.tp_size // replication
    head_shard = ctx.tp_rank // replication
    kernel_blocks = kv_cache.shape[0] // num_blocks
    if kernel_blocks > 1:
        if not allow_kernel_block_splitting:
            return None
        if kv_cache.shape[0] != num_blocks * kernel_blocks or bs % kernel_blocks:
            return None
        kernel_bs = bs // kernel_blocks
        if ctx.cp_size > 1 and kernel_bs % ctx.interleave:
            return None
        kernel_spec = replace(spec, block_size=kernel_bs)
        regions = _attention_byte_regions(
            kv_cache,
            kernel_spec,
            kv_cache.shape[0],
            head_shard,
            num_head_shards,
            ctx.cp_size * kernel_blocks,
            _layout_from_name(kv_cache_layout) if kv_cache_layout is not None else None,
        )
        if regions is None:
            return None
        # Local offsets include the padding between physical kernel pages.
        kernel_stride = kv_cache.stride(0) * kv_cache.element_size()
        runs = _coalesce_runs(
            [
                replace(run, local_offset=run.local_offset + i * kernel_stride)
                for i in range(kernel_blocks)
                for run in _interleave_cp_tokens(regions, kernel_bs, ctx, i * kernel_bs)
            ]
        )
    else:
        regions = _attention_byte_regions(
            kv_cache, spec, num_blocks, head_shard, num_head_shards, ctx.cp_size
        )
        if regions is None:
            return None
        runs = _interleave_cp_tokens(regions, bs, ctx)
    return CanonicalPageMapping(
        canonical_page_size_bytes=ctx.cp_size * num_head_shards * page,
        local_page_size_bytes=page,
        runs=runs,
        num_writers=num_writers,
        writer_index=(ctx.tp_rank % replication) // ctx.dcp_size,
        parallelism_agnostic=ctx.portable,
    )


def _opaque_fallback_mapping(
    page_size_bytes: int,
    num_ranks: int,
    rank: int,
    padded_pages: tuple[int, int] | None = None,
) -> CanonicalPageMapping:
    """Pack the worker's payload at a worker-exclusive offset, skipping padding."""
    count, stride = padded_pages or (1, page_size_bytes)
    payload = page_size_bytes // count
    run = CopyRun(0, rank * page_size_bytes, payload, count, stride, payload)
    return CanonicalPageMapping(
        canonical_page_size_bytes=num_ranks * page_size_bytes,
        local_page_size_bytes=page_size_bytes,
        runs=(run,),
        num_writers=1,
        writer_index=0,
        parallelism_agnostic=False,
    )


def _run_intervals(runs: tuple[CopyRun, ...], canonical: bool) -> list[tuple[int, int]]:
    intervals = []
    for run in runs:
        offset = run.canonical_offset if canonical else run.local_offset
        stride = run.canonical_stride if canonical else run.local_stride
        for i in range(run.num_fragments):
            start = offset + i * stride
            intervals.append((start, start + run.fragment_size))
    return sorted(intervals)


def _is_exact_partition(intervals: list[tuple[int, int]], size: int) -> bool:
    return (
        bool(intervals)
        and intervals[0][0] == 0
        and intervals[-1][1] == size
        and all(a[1] == b[0] for a, b in zip(intervals, intervals[1:]))
    )


def _verify_tiling(
    layer_name: str,
    per_rank: list[CanonicalPageMapping],
    padded_pages: tuple[int, int] | None = None,
) -> None:
    """Whichever ranks a block elects as writers must tile the canonical page
    exactly once, and each rank's runs must cover exactly its local page."""
    size = per_rank[0].canonical_page_size_bytes
    num_writers = per_rank[0].num_writers
    for mapping in per_rank:
        assert mapping.canonical_page_size_bytes == size
        assert mapping.num_writers == num_writers
        local = _run_intervals(mapping.runs, canonical=False)
        local_size = mapping.local_page_size_bytes
        if padded_pages is not None:
            count, stride = padded_pages
            payload, remainder = divmod(local_size, count)
            assert remainder == 0 and payload <= stride
            # Filling only the known gaps catches missing bytes and runs that
            # overlap padding, including a run crossing a kernel-page boundary.
            local.extend((i * stride + payload, (i + 1) * stride) for i in range(count))
            local.sort()
            local_size = count * stride
        assert _is_exact_partition(local, local_size), (
            f"runs do not cover the local page of layer {layer_name}"
        )
    for block_id in range(num_writers):
        stored: list[tuple[int, int]] = []
        for mapping in per_rank:
            if mapping.is_writer(block_id):
                stored += _run_intervals(mapping.runs, canonical=True)
        stored.sort()
        assert _is_exact_partition(stored, size), (
            f"writers of block {block_id} do not tile the canonical page "
            f"of layer {layer_name}"
        )


def _unpadded_page_size(spec: KVCacheSpec) -> int | None:
    if isinstance(spec, AttentionSpec):
        return spec.unpadded_page_size_bytes
    if isinstance(spec, MambaSpec):
        return replace(spec, page_size_padded=None).page_size_bytes
    return None


def derive_canonical_mappings(
    vllm_config: "VllmConfig",
    kv_cache_config: KVCacheConfig,
    kv_caches: Mapping[str, torch.Tensor | list[torch.Tensor]],
    *,
    allow_kernel_block_splitting: bool = False,
) -> dict[str, CanonicalPageMapping]:
    """Per-layer canonical page mappings for this worker.

    Empty when the worker group is not exactly the TP x PCP grid; layers
    absent from the result have no canonical representation.

    Only opt into split mappings for a statically portable configuration;
    otherwise existing topology-specific caches must keep their opaque bytes.
    """
    parallel_config = vllm_config.parallel_config
    tp_size = parallel_config.tensor_parallel_size
    pcp_size = parallel_config.prefill_context_parallel_size
    group_size = tp_size * pcp_size
    if parallel_config.world_size != group_size:
        return {}

    def ctx(rank: int) -> _RankContext:
        return _RankContext(
            tp_size=tp_size,
            dcp_size=parallel_config.max_dcp_size,
            pcp_size=pcp_size,
            interleave=parallel_config.cp_kv_cache_interleave_size,
            total_kv_heads=vllm_config.model_config.get_total_num_kv_heads(),
            rank=rank,
        )

    my_rank = parallel_config.rank
    num_blocks = kv_cache_config.num_blocks
    raw_layout = vllm_config.cache_config.kv_cache_layout
    kv_cache_layout = raw_layout if isinstance(raw_layout, str) else None

    mappings: dict[str, CanonicalPageMapping] = {}
    for kv_cache_group in kv_cache_config.kv_cache_groups:
        for layer_name, spec in kv_cache_group.kv_cache_specs.items():
            cache = kv_caches.get(layer_name)
            padded_pages = None
            if (
                isinstance(spec, AttentionSpec)
                and spec.page_size_bytes > spec.unpadded_page_size_bytes
                and isinstance(cache, torch.Tensor)
                and cache.shape[0] > num_blocks
            ):
                count, remainder = divmod(cache.shape[0], num_blocks)
                stride = cache.stride(0) * cache.element_size()
                assert remainder == 0 and count * stride == spec.page_size_bytes
                padded_pages = (count, stride)
            per_rank: list[CanonicalPageMapping] = []
            for rank in range(group_size):
                mapping = _layer_mapping(
                    spec,
                    cache,
                    num_blocks,
                    ctx(rank),
                    kv_cache_group.manager_cls,
                    kv_cache_layout,
                    allow_kernel_block_splitting=allow_kernel_block_splitting,
                )
                if mapping is None:
                    break
                per_rank.append(mapping)
            if len(per_rank) != group_size:
                page = _unpadded_page_size(spec)
                if page is None:
                    continue
                per_rank = [
                    _opaque_fallback_mapping(page, group_size, rank, padded_pages)
                    for rank in range(group_size)
                ]
            _verify_tiling(layer_name, per_rank, padded_pages)
            mappings[layer_name] = per_rank[my_rank]
    return mappings
