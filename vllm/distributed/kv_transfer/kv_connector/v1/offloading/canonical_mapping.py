# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Derivation of canonical page mappings for KV offloading.

The only place in the offloading stack that reasons about parallelism
(TP/DCP/PCP); everything downstream consumes byte mappings. The canonical
page of a layer is the full offloaded block without parallelism: all KV
heads, all block_size * dcp * pcp tokens, in the worker's page encoding.
Uncertifiable layers get an opaque fallback mapping (fail closed).
"""

from dataclasses import dataclass, replace
from math import gcd
from typing import TYPE_CHECKING, Any

import torch

from vllm.model_executor.layers.mamba.mamba_utils import create_conv_temporal_state_spec
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheLayout,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.kv_offload.base import CanonicalPageMapping, CopyRun

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Version of the canonical byte format; bump on any layout change
CANONICAL_FORMAT_VERSION = 2


def canonical_format_id(
    kv_cache_layout: str, state_formats: tuple[str, ...] = ()
) -> str:
    """Identity of the canonical byte format, for namespacing persisted KV.
    Canonical pages keep the worker's KV layout family, so the id couples the
    format version with that family; consumers must match it exactly. The family
    keeps its historical NHD/HND spelling so ids stay stable for KV persisted
    before the layout enum existed."""
    layout = KVCacheLayout[kv_cache_layout]
    legacy = {KVCacheLayout.LBNHC: "nhd", KVCacheLayout.LBHNC: "hnd"}
    family = legacy.get(layout, layout.name.lower())
    return "+".join((f"v{CANONICAL_FORMAT_VERSION}-{family}", *state_formats))


def _common_tp_sizes(kh: int, vh: int) -> tuple[int, ...]:
    common = gcd(kh, vh)
    return tuple(tp for tp in range(1, common + 1) if common % tp == 0)


def short_conv_format_tag(spec: MambaSpec) -> str:
    """Rank-independent format tag for a TP-replicated short-conv state."""
    return f"short-conv-{spec.shapes}-{spec.dtypes}"


@dataclass(frozen=True)
class _GdnGeometry:
    kh: int
    vh: int
    kd: int
    vd: int
    window: int
    layout: str
    conv_elem: int
    recurrent_elem: int

    @property
    def field_widths(self) -> tuple[int, int, int]:
        return (self.kh * self.kd, self.kh * self.kd, self.vh * self.vd)

    def widths(self, tp_size: int) -> tuple[int, int, int]:
        wq, wk, wv = self.field_widths
        return (wq // tp_size, wk // tp_size, wv // tp_size)

    def conv_bytes(self, tp_size: int) -> int:
        return sum(self.widths(tp_size)) * self.window * self.conv_elem

    def recurrent_bytes(self, tp_size: int) -> int:
        return (self.vh // tp_size) * self.vd * self.kd * self.recurrent_elem

    def page_bytes(self, tp_size: int) -> int:
        return self.conv_bytes(tp_size) + self.recurrent_bytes(tp_size)


def _gdn_cross_tp_runs(
    geometry: _GdnGeometry,
    target_tp: int,
    target_rank: int,
    source_tp: int,
) -> tuple[CopyRun, ...] | None:
    if (
        source_tp <= 0
        or target_tp <= 0
        or not 0 <= target_rank < target_tp
        or any(width % source_tp for width in geometry.field_widths)
    ):
        return None

    target_widths = geometry.widths(target_tp)
    source_widths = geometry.widths(source_tp)
    target_channels = sum(target_widths)
    source_channels = sum(source_widths)
    target_conv_bytes = geometry.conv_bytes(target_tp)
    source_conv_bytes = geometry.conv_bytes(source_tp)
    target_page = geometry.page_bytes(target_tp)
    source_page = geometry.page_bytes(source_tp)
    if target_page * target_tp != source_page * source_tp:
        return None

    elem = geometry.conv_elem
    runs: list[CopyRun] = []
    for field_idx, (target_width, source_width) in enumerate(
        zip(target_widths, source_widths, strict=True)
    ):
        target_start = target_rank * target_width
        target_end = target_start + target_width
        target_field = sum(target_widths[:field_idx])
        source_field = sum(source_widths[:field_idx])
        for source_rank in range(source_tp):
            source_start = source_rank * source_width
            source_end = source_start + source_width
            start = max(target_start, source_start)
            end = min(target_end, source_end)
            if start >= end:
                continue
            length = end - start
            if geometry.layout == "sd":
                runs.append(
                    CopyRun(
                        (target_field + start - target_start) * elem,
                        source_rank * source_page
                        + (source_field + start - source_start) * elem,
                        length * elem,
                        geometry.window,
                        target_channels * elem,
                        source_channels * elem,
                    )
                )
            else:
                row_bytes = geometry.window * elem
                runs.append(
                    CopyRun(
                        (target_field + start - target_start) * row_bytes,
                        source_rank * source_page
                        + (source_field + start - source_start) * row_bytes,
                        length * row_bytes,
                        1,
                        length * row_bytes,
                        length * row_bytes,
                    )
                )

    target_heads = geometry.vh // target_tp
    source_heads = geometry.vh // source_tp
    head_bytes = geometry.vd * geometry.kd * geometry.recurrent_elem
    target_head_start = target_rank * target_heads
    target_head_end = target_head_start + target_heads
    for source_rank in range(source_tp):
        source_head_start = source_rank * source_heads
        source_head_end = source_head_start + source_heads
        start = max(target_head_start, source_head_start)
        end = min(target_head_end, source_head_end)
        if start >= end:
            continue
        length = (end - start) * head_bytes
        runs.append(
            CopyRun(
                target_conv_bytes + (start - target_head_start) * head_bytes,
                source_rank * source_page
                + source_conv_bytes
                + (start - source_head_start) * head_bytes,
                length,
                1,
                length,
                length,
            )
        )
    return _coalesce_runs(runs)


def gdn_canonical_mapping(
    spec: MambaSpec, hf_config: Any, tp_size: int, rank: int
) -> tuple[CanonicalPageMapping, str] | None:
    """Map each rank's GDN page into one contiguous canonical slot.

    GDN packs local Q, K, V histories followed by the recurrent state in
    each page. Keeping each rank page contiguous preserves the full local
    copy; cross_tp_runs describe the slices needed when a reader has a
    different TP from the writer.
    """
    if (
        spec.mamba_type.name != "GDN_ATTN"
        or spec.tp_replicated
        or len(spec.shapes) != 2
        or len(spec.dtypes) != 2
        or tp_size <= 0
    ):
        return None
    names = (
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
    )
    values: list[int] = []
    for name in names:
        value = getattr(hf_config, name, None)
        if type(value) is not int or value <= 0:
            return None
        values.append(value)
    kh, vh, kd, vd, kernel = values
    if kh % tp_size or vh % tp_size:
        return None
    widths = (kh * kd // tp_size, kh * kd // tp_size, vh * vd // tp_size)
    channels = sum(widths)
    conv_shape, recurrent_shape = spec.shapes
    if len(conv_shape) != 2 or recurrent_shape != (vh // tp_size, vd, kd):
        return None
    if conv_shape[0] == channels and conv_shape[1] != channels:
        layout, window = "ds", conv_shape[1]
    elif conv_shape[1] == channels and conv_shape[0] != channels:
        layout, window = "sd", conv_shape[0]
    else:
        return None
    if window < kernel - 1 or window <= 0:
        return None
    if any(
        dtype not in (torch.float16, torch.bfloat16, torch.float32)
        for dtype in spec.dtypes
    ):
        return None
    # Equal shapes do not imply the projection order or the sharding contract.
    expected = create_conv_temporal_state_spec(
        spec, {"q": widths[0], "k": widths[1], "v": widths[2]}, dim_first=layout == "ds"
    )
    if spec.component_specs != expected.component_specs:
        return None
    conv_elem, recurrent_elem = (dtype.itemsize for dtype in spec.dtypes)
    geometry = _GdnGeometry(
        kh=kh,
        vh=vh,
        kd=kd,
        vd=vd,
        window=window,
        layout=layout,
        conv_elem=conv_elem,
        recurrent_elem=recurrent_elem,
    )
    page = geometry.page_bytes(tp_size)
    if page != spec.real_page_size_bytes:
        return None
    runs = (CopyRun(0, rank * page, page, 1, page, page),)
    cross_tp_runs: dict[int, tuple[CopyRun, ...]] = {}
    for source_tp in _common_tp_sizes(kh, vh):
        if source_tp == tp_size:
            continue
        alternate = _gdn_cross_tp_runs(geometry, tp_size, rank, source_tp)
        if alternate is not None:
            cross_tp_runs[source_tp] = alternate
    conv_dtype, recurrent_dtype = (
        str(dtype).removeprefix("torch.") for dtype in spec.dtypes
    )
    identity = (
        f"gdn-v4-rankmajor-{layout}-{conv_dtype}-{recurrent_dtype}"
        f"-k{kh}x{kd}-v{vh}x{vd}-w{window}"
    )
    return CanonicalPageMapping(
        canonical_page_size_bytes=page * tp_size,
        local_page_size_bytes=page,
        runs=runs,
        num_writers=1,
        writer_index=0,
        parallelism_agnostic=False,
        format_tag=identity,
        cross_tp_runs=cross_tp_runs or None,
    ), identity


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


def _replicated_page(page: int, ctx: _RankContext, tag: str) -> CanonicalPageMapping:
    return CanonicalPageMapping(
        canonical_page_size_bytes=page,
        local_page_size_bytes=page,
        runs=(CopyRun(0, 0, page, 1, page, page),),
        num_writers=ctx.tp_size,
        writer_index=ctx.tp_rank,
        parallelism_agnostic=True,
        format_tag=tag,
    )


def _layer_mapping(
    spec: KVCacheSpec,
    kv_cache: torch.Tensor | list[torch.Tensor] | None,
    num_blocks: int,
    ctx: _RankContext,
    hf_config: Any = None,
) -> CanonicalPageMapping | None:
    """Certified mapping for one layer at one rank, or None (fail closed)."""
    if isinstance(spec, MambaSpec):
        if (
            ctx.cp_size != 1
            or not isinstance(kv_cache, torch.Tensor)
            or kv_cache.ndim < 2
            or kv_cache.shape[0] != num_blocks
            or not kv_cache[0].is_contiguous()
            or kv_cache[0].numel() * kv_cache.element_size()
            not in (spec.real_page_size_bytes, spec.page_size_bytes)
            or kv_cache.stride(0) * kv_cache.element_size() != spec.page_size_bytes
        ):
            return None
        if spec.tp_replicated and spec.mamba_type.name == "SHORT_CONV":
            return _replicated_page(
                spec.real_page_size_bytes, ctx, short_conv_format_tag(spec)
            )
        result = gdn_canonical_mapping(spec, hf_config, ctx.tp_size, ctx.tp_rank)
        return result[0] if result is not None else None
    if not isinstance(spec, AttentionSpec):
        return None
    bs = spec.block_size
    page = spec.real_page_size_bytes
    if ctx.cp_size > 1 and (ctx.interleave > bs or bs % ctx.interleave):
        return None

    if isinstance(spec, MLAAttentionSpec):
        # TP-replicated latent; CP shards its tokens across the DCP groups
        if (
            spec.tokens_per_state != 1
            or page % bs
            or ctx.tp_size % ctx.dcp_size
            or spec.kv_quant_mode.is_per_token_head
        ):
            return None
        row = page // bs
        return CanonicalPageMapping(
            canonical_page_size_bytes=ctx.cp_size * page,
            local_page_size_bytes=page,
            runs=_interleave_cp_tokens([ByteRegion(0, 0, row, row)], bs, ctx),
            num_writers=ctx.tp_size // ctx.dcp_size,
            writer_index=ctx.tp_rank // ctx.dcp_size,
            parallelism_agnostic=ctx.cp_size == 1,
        )

    if spec.kv_quant_mode.is_per_token_head or not isinstance(kv_cache, torch.Tensor):
        return None
    total, tp = ctx.total_kv_heads, ctx.tp_size
    if spec.num_kv_heads != max(1, total // tp):
        return None
    if total >= tp:
        if total % tp:
            return None
        num_head_shards, replication = tp, 1
    else:
        if tp % total:
            return None
        num_head_shards, replication = total, tp // total
    # DCP shards tokens across ranks holding replicated KV
    if replication % ctx.dcp_size:
        return None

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
        num_writers=replication // ctx.dcp_size,
        writer_index=(ctx.tp_rank % replication) // ctx.dcp_size,
        parallelism_agnostic=ctx.cp_size == 1,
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


def _verify_cross_tp_tiling(
    layer_name: str, per_rank: list[CanonicalPageMapping]
) -> None:
    """Validate the per-source-TP mappings from a source canonical page to
    every target rank's local page."""
    source_tps = set(per_rank[0].cross_tp_runs or ())
    for mapping in per_rank[1:]:
        assert set(mapping.cross_tp_runs or ()) == source_tps, (
            f"ranks disagree on cross-TP source layouts for layer {layer_name}"
        )
    if not source_tps:
        return
    size = per_rank[0].canonical_page_size_bytes
    for source_tp in sorted(source_tps):
        stored: list[tuple[int, int]] = []
        for mapping in per_rank:
            runs = (mapping.cross_tp_runs or {})[source_tp]
            local = _run_intervals(runs, canonical=False)
            assert _is_exact_partition(local, mapping.local_page_size_bytes), (
                f"cross-TP runs do not cover local page of layer {layer_name} "
                f"source_tp={source_tp}"
            )
            assert mapping.canonical_page_size_bytes == size
            stored += _run_intervals(runs, canonical=True)
        stored.sort()
        assert _is_exact_partition(stored, size), (
            f"cross-TP runs do not tile canonical page of layer {layer_name} "
            f"source_tp={source_tp}"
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
            dcp_size=parallel_config.decode_context_parallel_size,
            pcp_size=pcp_size,
            interleave=parallel_config.cp_kv_cache_interleave_size,
            total_kv_heads=vllm_config.model_config.get_total_num_kv_heads(),
            rank=rank,
        )

    my_rank = parallel_config.rank
    num_blocks = kv_cache_config.num_blocks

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
                    getattr(vllm_config.model_config, "hf_text_config", None),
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
            _verify_cross_tp_tiling(layer_name, per_rank)
            mappings[layer_name] = per_rank[my_rank]
    return mappings
