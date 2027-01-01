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
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import groupby, zip_longest
from typing import TYPE_CHECKING

import torch

from vllm.config.cache import _layout_from_name
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    ComponentSpec,
    KVCacheConfig,
    KVCacheGroup,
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


def _mamba_canonical_components(
    spec: MambaSpec,
    tp_size: int,
    *,
    has_lora: bool = False,
) -> tuple[tuple[str, ComponentSpec, torch.dtype, int], ...] | None:
    """Declared DS conv and state components `(name, part, dtype, replicas)` of
    a Mamba page, or None when not certifiable across TP."""
    from vllm.model_executor.layers.mamba.mamba_utils import ConvComponentSpec

    if (
        type(spec) is not MambaSpec
        or has_lora
        or tp_size <= 0
        or spec.tp_replicated
        or not spec.component_specs
        or len(spec.component_specs) != len(spec.dtypes)
        or spec.component_alignment != 1
        or spec.get_block_stride_alignment() != 1
    ):
        return None

    out: list[tuple[str, ComponentSpec, torch.dtype, int]] = []
    for (name, state), dtype in zip(spec.component_specs, spec.dtypes):
        if type(state) is ConvComponentSpec:
            if not state.dim_first or not state.parts:
                return None
            parts = [(f"{name}/{sub}", part) for sub, part in state.components.items()]
        elif type(state) is ComponentSpec:
            parts = [(name, state)]
        else:
            return None

        for part_name, part in parts:
            if (
                type(part) is not ComponentSpec
                or part.num_heads <= 0
                or part.unpadded_page_size_bytes <= 0
            ):
                return None
            max_shards = part.max_tp_shards
            if max_shards is not None and (
                max_shards <= 0 or (max_shards % tp_size and tp_size % max_shards)
            ):
                return None
            replicas = 1 if max_shards is None else max(1, tp_size // max_shards)
            out.append((part_name, part, dtype, replicas))

    if not out or sum(p.unpadded_page_size_bytes for _, p, _, _ in out) != (
        spec.unpadded_page_size_bytes
    ):
        return None
    min_replicas = min(replicas for _, _, _, replicas in out)
    if any(replicas % min_replicas for _, _, _, replicas in out):
        return None
    return tuple(out)


def _canonical_page_bytes(
    spec: KVCacheSpec,
    tp_size: int,
    total_kv_heads: int,
) -> int | None:
    if type(spec) is MambaSpec:
        parts = _mamba_canonical_components(spec, tp_size)
        if parts is None:
            return None
        return sum(
            (tp_size // replicas) * part.unpadded_page_size_bytes
            for _, part, _, replicas in parts
        )
    writers = certify_canonical_layer(
        spec,
        tp_size=tp_size,
        dcp_size=1,
        total_kv_heads=total_kv_heads,
        has_mamba=True,
    )
    if writers is None:
        return None
    return (tp_size // writers) * spec.unpadded_page_size_bytes


def canonical_row_bytes_per_block(
    selected_groups: Sequence[KVCacheGroup],
    *,
    tp_size: int,
    total_kv_heads: int,
    kv_cache_layout: str | None = None,
) -> int | None:
    """TP-invariant canonical CPU bytes per block across `selected_groups`."""
    per_group: list[list[int]] = []
    for group in selected_groups:
        pages: list[int] = []
        for spec, count in Counter(group.kv_cache_specs.values()).items():
            page = _canonical_page_bytes(spec, tp_size, total_kv_heads)
            if page is None:
                return None
            pages.extend([page] * count)
        if pages:
            per_group.append(pages)
    if not per_group:
        return None
    if (
        kv_cache_layout is not None
        and _layout_from_name(kv_cache_layout).is_block_outermost
    ):
        return max(sum(pages) for pages in per_group)
    return sum(map(max, zip_longest(*per_group, fillvalue=0)))


def _spec_format_token(
    spec: KVCacheSpec,
    tp_size: int,
    total_kv_heads: int,
    *,
    has_lora: bool = False,
) -> str:
    if isinstance(spec, MambaSpec):
        parts = _mamba_canonical_components(spec, tp_size, has_lora=has_lora)
        if parts is not None:
            comp_desc = "+".join(
                f"{name}:{part.num_heads * (tp_size // replicas)}"
                f"x{part.num_states}x{part.state_content_size_bytes}"
                f":{str(dtype).removeprefix('torch.')}"
                for name, part, dtype, replicas in parts
            )
            return f"mamba({spec.block_size},{comp_desc})"
        raw_desc = "+".join(
            f"{'x'.join(map(str, s))}:{str(d).removeprefix('torch.')}"
            for s, d in zip(spec.shapes, spec.dtypes)
        )
        return f"mamba_opaque({spec.block_size},tp={tp_size},{raw_desc})"

    if type(spec) is MLAAttentionSpec:
        dtype_str = spec.cache_dtype_str or str(spec.dtype).removeprefix("torch.")
        return f"mla({spec.block_size},{spec.unpadded_page_size_bytes},{dtype_str})"

    if type(spec) is AttentionSpec:
        canon_bytes = _canonical_page_bytes(spec, tp_size, total_kv_heads)
        dtype_str = str(spec.dtype).removeprefix("torch.")
        if canon_bytes is not None:
            return (
                f"attn({spec.block_size},{canon_bytes},"
                f"{spec.head_size}x{spec.head_size_v},{dtype_str},"
                f"{spec.kv_quant_mode.name.lower()})"
            )
        return (
            f"attn_opaque({spec.block_size},tp={tp_size},"
            f"{spec.unpadded_page_size_bytes},"
            f"{spec.head_size}x{spec.head_size_v},{dtype_str},"
            f"{spec.kv_quant_mode.name.lower()})"
        )

    return type(spec).__name__


def canonical_spec_format(
    selected_groups: Sequence[KVCacheGroup],
    *,
    tp_size: int,
    total_kv_heads: int,
    has_lora: bool = False,
) -> str | None:
    """Model-neutral spec descriptor for configs with Mamba specs, or None for
    pure-attention configs so historical `v3-<family>` ids stay unchanged."""
    if not any(
        isinstance(spec, MambaSpec)
        for group in selected_groups
        for spec in group.kv_cache_specs.values()
    ):
        return None

    group_descs: list[str] = []
    for group in selected_groups:
        tokens = (
            _spec_format_token(spec, tp_size, total_kv_heads, has_lora=has_lora)
            for spec in group.kv_cache_specs.values()
        )
        runs = ((tok, sum(1 for _ in run)) for tok, run in groupby(tokens))
        group_descs.append(",".join(f"{n}*{tok}" if n > 1 else tok for tok, n in runs))
    return ";".join(group_descs)


@dataclass(frozen=True, slots=True)
class _RankContext:
    """Sharding parameters of one worker rank within the offload group."""

    tp_size: int
    dcp_size: int
    pcp_size: int
    interleave: int
    total_kv_heads: int
    rank: int
    has_lora: bool = False
    has_mamba: bool = False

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
    has_lora: bool = False,
    has_mamba: bool = False,
) -> int | None:
    """Certified writer count for one canonical layer, or None (fail closed)."""
    if type(spec) is MambaSpec:
        if dcp_size != 1 or pcp_size != 1 or not issubclass(manager_cls, MambaManager):
            return None
        if (
            kv_cache_layout is not None
            and not _layout_from_name(kv_cache_layout).is_block_compact
        ):
            return None
        parts = _mamba_canonical_components(spec, tp_size, has_lora=has_lora)
        if parts is None:
            return None
        return min(replicas for _, _, _, replicas in parts)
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
    if has_mamba and (
        type(spec) is not AttentionSpec
        or spec.max_tp_shards not in (None, total_kv_heads)
    ):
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
        has_lora=ctx.has_lora,
        has_mamba=ctx.has_mamba,
    )
    if num_writers is None:
        return None
    if type(spec) is MambaSpec:
        return _mamba_mapping(spec, kv_cache, num_blocks, ctx, num_writers)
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


def _mamba_mapping(
    spec: MambaSpec,
    raw: torch.Tensor | list[torch.Tensor] | None,
    num_blocks: int,
    ctx: _RankContext,
    num_writers: int,
) -> CanonicalPageMapping | None:
    if (
        not isinstance(raw, torch.Tensor)
        or raw.dtype not in (torch.int8, torch.uint8)
        or tuple(raw.shape) != (num_blocks, 1, 1, spec.unpadded_page_size_bytes)
        or raw.stride(0) < spec.page_size_bytes
        or raw.stride(-1) != 1
    ):
        return None
    parts = _mamba_canonical_components(spec, ctx.tp_size, has_lora=ctx.has_lora)
    assert parts is not None
    base_ptr = raw.data_ptr()
    block_stride = raw.stride(0)
    tp, tp_rank = ctx.tp_size, ctx.tp_rank
    local_offset = 0
    canonical_offset = 0
    reads: list[CopyRun] = []
    writes: list[CopyRun] = []
    for _, part, dtype, replicas in parts:
        itemsize = dtype.itemsize
        if (base_ptr + local_offset) % itemsize or block_stride % itemsize:
            return None
        size = part.unpadded_page_size_bytes
        shard, replica_idx = divmod(tp_rank, replicas)
        run = CopyRun(
            local_offset, canonical_offset + shard * size, size, 1, size, size
        )
        reads.append(run)
        if replica_idx < num_writers:
            writes.append(run)
        local_offset += size
        canonical_offset += (tp // replicas) * size

    return CanonicalPageMapping(
        canonical_page_size_bytes=canonical_offset,
        local_page_size_bytes=local_offset,
        runs=_coalesce_runs(reads),
        num_writers=num_writers,
        writer_index=tp_rank % num_writers,
        parallelism_agnostic=True,
        _store_runs=_coalesce_runs(writes),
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
                stored += _run_intervals(mapping.store_runs, canonical=True)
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

    has_lora = vllm_config.lora_config is not None
    has_mamba = any(
        isinstance(spec, MambaSpec)
        for group in kv_cache_config.kv_cache_groups
        for spec in group.kv_cache_specs.values()
    )

    def ctx(rank: int) -> _RankContext:
        return _RankContext(
            tp_size=tp_size,
            dcp_size=parallel_config.max_dcp_size,
            pcp_size=pcp_size,
            interleave=parallel_config.cp_kv_cache_interleave_size,
            total_kv_heads=vllm_config.model_config.get_total_num_kv_heads(),
            rank=rank,
            has_lora=has_lora,
            has_mamba=has_mamba,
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
