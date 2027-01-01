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
from collections import defaultdict
from collections.abc import Sequence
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
    KVCacheBlockSpan,
    KVCacheConfig,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheViews,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    CanonicalPageMapping,
    CopyRun,
)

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
) -> tuple[CopyRun, ...]:
    """Place each region's num_tokens rows at their canonical token positions,
    one run per chunk of interleaved tokens."""
    runs: list[CopyRun] = []
    for region in regions:
        if ctx.cp_size == 1:
            runs.append(
                CopyRun(
                    region.local_offset,
                    region.canonical_offset,
                    region.bytes_per_token,
                    num_tokens,
                    region.bytes_per_token,
                    region.canonical_token_stride,
                )
            )
            continue
        for chunk_start in range(0, num_tokens, ctx.interleave):
            canonical_token = _local_to_canonical_token(chunk_start, ctx)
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

    if head_stride == head_elems and token_stride == heads * head_elems:  # NHD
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

    if token_stride == heads * head_size and head_stride == head_size:  # NHD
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
) -> list[ByteRegion] | None:
    """Byte regions of an attention page, given this rank's head shard.
    None when the physical layout is not recognized (fail closed)."""
    bs, heads, head_size = spec.block_size, spec.num_kv_heads, spec.head_size
    if tuple(kv_cache.shape) == (num_blocks, heads, bs, 2 * head_size):
        return _packed_kv_regions(kv_cache, spec, head_shard, num_head_shards, cp_size)
    if tuple(kv_cache.shape) == (num_blocks, 2, bs, heads, head_size):
        return _split_kv_regions(kv_cache, spec, head_shard, num_head_shards, cp_size)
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
    alignment = spec.block_stride_alignment
    if (
        isinstance(alignment, MultipleOf)
        and math.gcd(alignment.base, spec.block_size) != spec.block_size
        and (
            type(spec) is not MLAAttentionSpec
            or spec.page_size_bytes != spec.real_page_size_bytes
        )
    ):
        return None
    cp_size = dcp_size * pcp_size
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
    regions = _attention_byte_regions(
        kv_cache, spec, num_blocks, head_shard, num_head_shards, ctx.cp_size
    )
    if regions is None:
        return None
    return CanonicalPageMapping(
        canonical_page_size_bytes=ctx.cp_size * num_head_shards * page,
        local_page_size_bytes=page,
        runs=_interleave_cp_tokens(regions, bs, ctx),
        num_writers=num_writers,
        writer_index=(ctx.tp_rank % replication) // ctx.dcp_size,
        parallelism_agnostic=ctx.portable,
    )


def _opaque_fallback_mapping(
    page_size_bytes: int, num_ranks: int, rank: int
) -> CanonicalPageMapping:
    """Fallback: place the worker's page whole at a worker-exclusive offset."""
    run = CopyRun(
        0, rank * page_size_bytes, page_size_bytes, 1, page_size_bytes, page_size_bytes
    )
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


def _verify_tiling(layer_name: str, per_rank: list[CanonicalPageMapping]) -> None:
    """Whichever ranks a block elects as writers must tile the canonical page
    exactly once, and each rank's runs must cover exactly its local page."""
    size = per_rank[0].canonical_page_size_bytes
    num_writers = per_rank[0].num_writers
    for mapping in per_rank:
        assert mapping.canonical_page_size_bytes == size
        assert mapping.num_writers == num_writers
        local = _run_intervals(mapping.runs, canonical=False)
        assert _is_exact_partition(local, mapping.local_page_size_bytes), (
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
    kv_caches: dict[str, torch.Tensor | list[torch.Tensor]],
) -> dict[str, CanonicalPageMapping]:
    """Per-layer canonical page mappings for this worker.

    Empty when the worker group is not exactly the TP x PCP grid; layers
    absent from the result have no canonical representation.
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
            per_rank: list[CanonicalPageMapping] = []
            for rank in range(group_size):
                mapping = _layer_mapping(
                    spec,
                    kv_caches.get(layer_name),
                    num_blocks,
                    ctx(rank),
                    kv_cache_group.manager_cls,
                    kv_cache_layout,
                )
                if mapping is None:
                    break
                per_rank.append(mapping)
            if len(per_rank) != group_size:
                page = _unpadded_page_size(spec)
                if page is None:
                    continue
                per_rank = [
                    _opaque_fallback_mapping(page, group_size, rank)
                    for rank in range(group_size)
                ]
            _verify_tiling(layer_name, per_rank)
            mappings[layer_name] = per_rank[my_rank]
    return mappings


def _joined_span(
    spans: list[KVCacheBlockSpan], sizes: list[int]
) -> KVCacheBlockSpan | None:
    """One span for pages that sit back to back in each block, or None."""
    order = sorted(range(len(spans)), key=lambda i: spans[i].offset)
    first = spans[order[0]]
    end = first.offset
    for i in order:
        span = spans[i]
        if (span.pool, span.block_stride, span.offset) != (
            first.pool,
            first.block_stride,
            end,
        ):
            return None
        end += sizes[i]
    return KVCacheBlockSpan(
        first.pool, first.offset, first.block_stride, end - first.offset
    )


def build_canonical_kv_caches(
    vllm_config: "VllmConfig",
    kv_cache_config: KVCacheConfig,
    kv_caches: KVCacheViews,
    selected_group_ids: Sequence[int],
    *,
    canonical_layout: bool = False,
    per_group_layout: bool = False,
) -> CanonicalKVCaches:
    """Build canonical KV cache transfer regions for `selected_group_ids`."""
    memory = kv_caches.memory
    mappings = derive_canonical_mappings(vllm_config, kv_cache_config, kv_caches)

    # layer_name -> each span of its page, as a (num_blocks, bytes) tensor
    tensors_per_block: dict[str, tuple[torch.Tensor, ...]] = {}
    # layer_name -> size of the (un-padded) page in bytes, per span
    unpadded_page_size_bytes: dict[str, int] = {}
    for group_id in selected_group_ids:
        kv_cache_group = kv_cache_config.kv_cache_groups[group_id]
        assert not kv_cache_group.host_resident
        split = kv_caches.kernel_block_sizes[group_id] != kv_cache_group.block_size
        for layer_name, spec in kv_cache_group.kv_cache_specs.items():
            if not isinstance(spec, (AttentionSpec, MambaSpec)):
                raise NotImplementedError
            unpadded = spec.unpadded_page_size_bytes
            # A padded page split into kernel blocks spreads its padding
            # over them, but offloading copies the payload from page start.
            if split and spec.page_size_bytes > unpadded:
                raise NotImplementedError(
                    "KV offloading does not support padded KV pages split "
                    f"into kernel blocks (layer {layer_name}). Use an "
                    "attention backend that takes the full block size."
                )
            spans = memory.layer_spans[layer_name]
            tensors_per_block[layer_name] = tuple(
                memory.span_view(span, kv_cache_config.pool_num_blocks(span.pool))
                for span in spans
            )
            unpadded_page_size_bytes[layer_name] = unpadded // len(spans)

    # Packed layouts (e.g. DSv4) place several layers' pages in the block
    # slots of the only segment. In direct mode, offload the whole slot as
    # one transfer region, unless groups need separate CPU offsets;
    # canonical mode keeps per-layer refs so each layer maps into its own
    # canonical page.
    pages = {s for n in tensors_per_block for s in memory.layer_spans[n]}
    segments = memory.segments
    is_packed = len(segments) == 1 and len(pages) > 1
    if is_packed and not canonical_layout and not per_group_layout:
        (segment,) = segments
        stride = segment.block_stride
        packed = memory.span_view(
            segment, kv_cache_config.pool_num_blocks(segment.pool)
        )
        return CanonicalKVCaches(
            [CanonicalKVCacheTensor(packed, stride)],
            [[CanonicalKVCacheRef(0, stride)] for _ in selected_group_ids],
        )

    block_tensors: list[CanonicalKVCacheTensor] = []
    block_data_refs: dict[str, list[CanonicalKVCacheRef]] = defaultdict(list)
    # Groups with their own CPU offsets: copy a group's pages as one region
    # when they sit back to back, so each block is one copy, not one per layer.
    joined_refs: dict[int, CanonicalKVCacheRef] = {}
    if per_group_layout:
        for group_id in selected_group_ids:
            names = kv_cache_config.kv_cache_groups[group_id].layer_names
            if any(len(memory.layer_spans[n]) != 1 for n in names):
                continue
            span = _joined_span(
                [memory.layer_spans[n][0] for n in names],
                [unpadded_page_size_bytes[n] for n in names],
            )
            if span is None:
                continue
            num_blocks = kv_cache_config.pool_num_blocks(span.pool)
            block_tensors.append(
                CanonicalKVCacheTensor(memory.span_view(span, num_blocks), span.length)
            )
            joined_refs[group_id] = CanonicalKVCacheRef(
                len(block_tensors) - 1, span.length
            )
    joined_layers = {
        n
        for group_id in joined_refs
        for n in kv_cache_config.kv_cache_groups[group_id].layer_names
    }
    # Keep per-layer tensors for packed canonical caches so groups with
    # different page sizes can reset row offsets independently. Non-packed
    # layouts keep aliased tensors so existing canonical row offsets stay
    # unchanged.
    if is_packed and canonical_layout:
        tensor_groups = [[layer_name] for layer_name in tensors_per_block]
    else:
        # Layers that alias the same bytes (cache groups overlay each other)
        # have equal spans and share one transfer region.
        aliased_layers: dict[tuple[KVCacheBlockSpan, ...], list[str]] = defaultdict(
            list
        )
        for layer_name in tensors_per_block:
            if layer_name not in joined_layers:
                aliased_layers[memory.layer_spans[layer_name]].append(layer_name)
        tensor_groups = list(aliased_layers.values())

    for tensor_layer_names in tensor_groups:
        first_layer_name = tensor_layer_names[0]
        for tensor in tensors_per_block[first_layer_name]:
            block_tensors.append(CanonicalKVCacheTensor(tensor, tensor.shape[1]))

            curr_tensor_idx = len(block_tensors) - 1
            for layer_name in tensor_layer_names:
                mapping = (
                    mappings.get(layer_name)
                    if len(tensors_per_block[first_layer_name]) == 1
                    else None
                )
                assert (
                    mapping is None
                    or mapping.local_page_size_bytes
                    == unpadded_page_size_bytes[layer_name]
                )
                block_data_refs[layer_name].append(
                    CanonicalKVCacheRef(
                        tensor_idx=curr_tensor_idx,
                        page_size_bytes=(unpadded_page_size_bytes[layer_name]),
                        mapping=mapping,
                    )
                )

    group_data_refs: list[list[CanonicalKVCacheRef]] = []
    for group_id in selected_group_ids:
        if group_id in joined_refs:
            group_data_refs.append([joined_refs[group_id]])
            continue
        group_refs: list[CanonicalKVCacheRef] = []
        for layer_name in kv_cache_config.kv_cache_groups[group_id].layer_names:
            group_refs += block_data_refs[layer_name]
        group_data_refs.append(group_refs)

    return CanonicalKVCaches(
        tensors=block_tensors,
        group_data_refs=group_data_refs,
        packed=is_packed,
    )
