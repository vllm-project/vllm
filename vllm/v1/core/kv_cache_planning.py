# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache planning: grouping, sizing, and memory-fit logic."""

import math
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import replace
from fractions import Fraction
from functools import partial, reduce
from typing import TYPE_CHECKING

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.mem_utils import format_gib
from vllm.v1.core.kv_cache_config_builder import (
    KVCacheConfigBuilder,
    get_kv_cache_config_builder,
)
from vllm.v1.core.kv_cache_utils import (
    _kv_cache_device_name,
    is_mamba_group,
    update_kv_cache_capacity,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.hisparse.layout import (
    get_hisparse_host_pool_bytes,
    get_hisparse_kv_cache_config,
    get_hisparse_kv_cache_groups,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheSpec,
    KVCacheStage,
    KVCacheTensor,
    MambaSpec,
    compute_layout_strides,
)

if TYPE_CHECKING:
    from vllm.v1.worker.worker_base import CompilationTimes


logger = init_logger(__name__)


# Auto-fit warns when it reduces max_model_len below this many tokens, since
# common requests may not fit.
AUTO_FIT_SHORT_MAX_MODEL_LEN = 8192


def _more_kv_cache_memory_hint(
    vllm_config: VllmConfig, after_warmup: bool = False
) -> str:
    """How the user can make room for the KV cache, for error messages.
    after_warmup: the KV cache was sized after CUDA graph capture and warmup."""
    cache_config = vllm_config.cache_config
    if cache_config.enable_extensible_kv_cache:
        used_by = "the model and its activations"
        graphs_hint = ""
        if after_warmup:
            used_by = "the model, its activations, CUDA graphs and warmup"
            graphs_hint = (
                " CUDA graphs take less with fewer or smaller capture sizes in "
                "the compilation config."
            )
        utilization = cache_config.resolved_gpu_memory_utilization
        if utilization < 1.0:
            return (
                f"The KV cache gets what is left after {used_by} within "
                f"`gpu_memory_utilization`={utilization}; increase it (with the "
                "extensible KV cache it defaults to 1.0) or decrease "
                f"`max_model_len` or `max_num_seqs`.{graphs_hint}"
            )
        return (
            "The extensible KV cache already takes all device memory left after "
            f"{used_by}; decrease `max_model_len` or `max_num_seqs`, or the "
            f"model needs a device with more memory.{graphs_hint}"
        )
    return (
        "Try increasing `gpu_memory_utilization` when initializing the engine "
        "(this flag also controls CPU memory reservation on the CPU backend, "
        "despite its name)."
    )


def _check_enough_kv_cache_memory(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    available_memory: int,
    after_warmup: bool = False,
) -> None:
    hint = _more_kv_cache_memory_hint(vllm_config, after_warmup=after_warmup)
    if available_memory <= 0:
        raise ValueError(
            f"No available memory for the cache blocks. {hint} "
            "See https://docs.vllm.ai/en/latest/configuration/conserving_memory/ "
            "for more details."
        )

    needed_memory = _max_memory_usage_bytes_from_groups(
        builder, vllm_config, kv_cache_groups
    )

    if needed_memory > available_memory:
        estimated_max_len = _estimate_max_model_len_from_groups(
            builder, vllm_config, kv_cache_groups, available_memory
        )
        estimated_msg = ""
        if estimated_max_len > 0:
            estimated_msg = (
                "Based on the available memory, "
                f"the estimated maximum model length is {estimated_max_len}. "
            )

        raise ValueError(
            f"To serve at least one request with the model's max seq len "
            f"({vllm_config.model_config.max_model_len}), "
            f"({format_gib(needed_memory)} GiB KV "
            f"cache is needed, which is larger than the available KV cache "
            f"memory ({format_gib(available_memory)} GiB). {estimated_msg}"
            f"{hint} Decreasing `max_model_len` also reduces what is needed. "
            f"See https://docs.vllm.ai/en/latest/configuration/conserving_memory/ "
            f"for more details."
        )


def can_share_block_table(layer_configs: dict[str, KVCacheLayerConfig]) -> bool:
    """Whether the layers can form one KV cache group: one manager policy, block
    size and DCP sharding, with layouts the manager accepts side by side."""
    first = next(iter(layer_configs.values()))
    specs = [lc.spec for lc in layer_configs.values()]
    return (
        all(lc.manager_config == first.manager_config for lc in layer_configs.values())
        and len({(spec.block_size, spec.dcp_sharded) for spec in specs}) == 1
        and first.manager_cls.can_share_block_table(specs)
    )


def _pool_bytes_per_slab(
    vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroup]
) -> int:
    """Bytes consumed by one slab in the worker's shared device KV cache pool."""
    return _get_kv_cache_bytes_per_slab(
        [group for group in kv_cache_groups if not group.host_resident],
        vllm_config.cache_config.get_resolved_kv_cache_layout(),
    )


def _pool_bytes_per_slab_from_builder(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
) -> int:
    """Bytes consumed by one slab in the worker's device KV cache pool.

    Core places one slab with the builder and reads the size of its single
    device backing. A placement with several device allocations declares the
    value through `KVCacheConfigBuilder._get_pool_bytes_per_block`. HiSparse
    keeps the pure computation, since probing its placement would check the host
    pool against `max_model_len` before auto-fit shortens it.
    """
    if not kv_cache_groups:
        return 0
    if vllm_config.attention_config.hisparse_config is not None:
        return _pool_bytes_per_slab(vllm_config, kv_cache_groups)
    pool_bytes = builder._get_pool_bytes_per_block(vllm_config, kv_cache_groups)
    if pool_bytes is not None:
        return pool_bytes
    probe = builder.get_kv_cache_config_from_groups(
        vllm_config, kv_cache_groups, num_blocks=1
    )
    backing_sizes = {
        tensor.size for tensor in probe.kv_cache_tensors if not tensor.host_resident
    }
    if len(backing_sizes) != 1:
        raise ValueError(
            "KV cache tensors must share one device backing allocation, but got "
            f"sizes {sorted(backing_sizes)}. Override "
            "KVCacheConfigBuilder._get_pool_bytes_per_block() for placements "
            "with several device allocations."
        )
    return backing_sizes.pop()


def _get_layer_block_stride(spec: KVCacheSpec) -> int:
    """A layer-outer block stride: the block's bytes padded to its alignment."""
    return round_up(spec.page_size_bytes, spec.get_block_stride_alignment())


def _get_region_widths(
    kv_cache_groups: list[KVCacheGroup], layout: KVCacheLayout
) -> list[int]:
    """Return the padded bytes per slab for each region. Their sum is the slab size."""
    spans = []
    for group in kv_cache_groups:
        if layout.is_block_outermost:
            specs = group.kv_cache_specs.values()
            alignment = math.lcm(*(spec.get_block_stride_alignment() for spec in specs))
            runs = [(1, group.page_size_bytes, alignment)]
        else:
            # Layers of the same spec use the same padded width.
            runs = [
                (
                    len(layer_names),
                    _get_layer_block_stride(spec),
                    spec.get_block_stride_alignment(),
                )
                for spec, layer_names in _group_layers_by_spec(group).items()
            ]

        start = 0
        k = group.blocks_per_slab
        for num_regions, block_bytes, alignment in runs:
            end = start + num_regions
            # Preserve the block's alignment up to the 16 bytes needed by TMA loads.
            slab_alignment = k * math.lcm(alignment, math.gcd(block_bytes, 16))
            spans.append((start, end, k * block_bytes, slab_alignment))
            start = end

    widths: list[int] = []
    end, width, alignment = 0, 0, 1
    for start, span_end, span_width, span_alignment in sorted(spans):
        if start >= end:
            widths += [round_up(width, alignment)] * (end - len(widths))
            width, alignment = 0, 1
        end = max(end, span_end)
        width = max(width, span_width)
        alignment = math.lcm(alignment, span_alignment)
    return widths + [round_up(width, alignment)] * (end - len(widths))


# A slab holds at most this many blocks of the group with the largest block.
_MAX_SLAB_BLOCKS = 4
# Layers that could share a block table are split into at most this many groups.
_MAX_GROUPS_PER_BUCKET = 8


def _grouping_cost(
    groups: list[KVCacheGroup], layout: KVCacheLayout, block_counts: Iterable[int]
) -> tuple[Fraction, int]:
    """Estimated bytes per request, then bytes per slab to break width ties."""
    slab_bytes = _get_kv_cache_bytes_per_slab(groups, layout)
    slabs = sum(
        (
            Fraction(count, group.blocks_per_slab)
            for count, group in zip(block_counts, groups)
        ),
        Fraction(),
    )
    return slabs * slab_bytes, slab_bytes


def _assign_slabs(
    vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroup]
) -> list[KVCacheGroup]:
    """Choose how many blocks of every group one slab holds.

    A slab is regions of `width` bytes: one region holding whole blocks when
    block-outermost, a region per layer otherwise. Every width that is a whole
    number of some group's blocks, from the widest block to `_MAX_SLAB_BLOCKS`
    times it, is tried. The one in which the blocks of a `max_model_len` request
    take the fewest bytes wins, each block taking its share of a slab; the
    blocks a request leaves unused in its last slab are not counted. The
    smallest wins ties.
    """
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    # Bytes one block takes in a region.
    units = [
        group.page_size_bytes
        if layout.is_block_outermost
        else max(map(_get_layer_block_stride, group.kv_cache_specs.values()))
        for group in kv_cache_groups
    ]
    held = [
        group.max_allocated_blocks_per_request(vllm_config) for group in kv_cache_groups
    ]
    shared = {
        i
        for i, group in enumerate(kv_cache_groups)
        if any(spec.requires_shared_block_stride for spec in group.distinct_specs)
    }
    # A request of these managers can hold blocks beyond the ones it uses.
    slabbed = [
        i not in shared
        and issubclass(group.manager_cls, (FullAttentionManager, SlidingWindowManager))
        for i, group in enumerate(kv_cache_groups)
    ]

    def assign(width: int) -> list[KVCacheGroup]:
        return [
            replace(group, blocks_per_slab=width // unit) if several else group
            for group, unit, several in zip(kv_cache_groups, units, slabbed)
        ]

    largest = max(units)
    widths = {largest} | {
        m * unit
        for unit, several in zip(units, slabbed)
        if several
        for m in range(cdiv(largest, unit), _MAX_SLAB_BLOCKS * largest // unit + 1)
    }
    groups = min(
        (assign(w) for w in sorted(widths)),
        key=partial(_grouping_cost, layout=layout, block_counts=held),
    )
    if shared:
        # Fill the chosen slab at one stride that satisfies all sharing groups.
        slab_bytes = _get_kv_cache_bytes_per_slab(groups, layout)
        max_packing = slab_bytes // max(units[i] for i in shared)
        for k in range(max_packing, 0, -1):
            for i in shared:
                groups[i] = replace(groups[i], blocks_per_slab=k)
            if _get_kv_cache_bytes_per_slab(groups, layout) <= slab_bytes:
                break
    return groups


def _get_kv_cache_bytes_per_slab(
    kv_cache_groups: list[KVCacheGroup], layout: KVCacheLayout
) -> int:
    """Return the bytes of one slab, the unit every group allocates in."""
    return sum(_get_region_widths(kv_cache_groups, layout))


def _group_layers_by_spec(group: KVCacheGroup) -> dict[KVCacheSpec, list[str]]:
    """The group's layers by spec, in the order its spec regions are placed.

    Layers with the same spec are placed together, in order of first appearance.
    `get_kv_cache_config_from_groups` places the regions in this order.
    """
    layers_by_spec: defaultdict[KVCacheSpec, list[str]] = defaultdict(list)
    for layer_name, spec in group.kv_cache_specs.items():
        layers_by_spec[spec].append(layer_name)
    return layers_by_spec


def validate_kv_cache_layout(
    layout: KVCacheLayout,
    kv_cache_groups: list[KVCacheGroup],
) -> None:
    """Validate that the resolved layout can express this model's packing.

    The layout was chosen once in the engine core from the backends' supported
    sets; a backend whose model packs pages side by side (e.g. the DeepSeek-V4
    indexer) declares block-outermost layouts there, so an inexpressible
    layout reaching this point is an error.
    """
    page_sizes = {
        spec.page_size_bytes
        for group in kv_cache_groups
        for spec in group.kv_cache_specs.values()
    }
    if len(page_sizes) == 1:
        # A rectangular layer dim exists; every layout can express it.
        return

    # Mixed page sizes need each page to be one contiguous chunk inside its block
    # (a block-compact layout).
    if not layout.is_block_compact:
        raise ValueError(
            f"KV cache layout {layout.name} cannot express this model's "
            f"mixed page sizes ({sorted(page_sizes)}); a backend should "
            "declare block-outermost supported layouts (e.g. BLHNC), or "
            "set VLLM_KV_CACHE_LAYOUT=BLHNC."
        )


def get_kv_cache_config_from_groups(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int,
) -> KVCacheConfig:
    """Materialize KV cache tensors for a device pool of `num_blocks` slabs."""
    if len(kv_cache_groups) == 0:
        # Attention free models do not have KV cache.
        # Return num_blocks=1 as BlockPool always needs a null_block.
        return KVCacheConfig(
            num_blocks=1,
            kv_cache_tensors=[],
            kv_cache_groups=kv_cache_groups,
            prefix_cache_retention_interval=(
                vllm_config.cache_config.prefix_cache_retention_interval
            ),
        )

    if vllm_config.attention_config.hisparse_config is not None:
        host_budget = get_hisparse_host_pool_bytes(vllm_config)
        return get_hisparse_kv_cache_config(
            vllm_config, kv_cache_groups, num_blocks, host_budget
        )

    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    validate_kv_cache_layout(layout, kv_cache_groups)
    widths = _get_region_widths(kv_cache_groups, layout)
    size = sum(widths) * num_blocks

    # Groups alias from byte 0. Spec regions are laid out differently:
    #
    # block-outer (the same packing repeats for every block):
    # group 0: | blk 0 [ A | B  | pad ] | blk 1 [ A | B  | pad ] | ...
    # group 1: | blk 0 [  C  |    D   ] | blk 1 [  C  |    D   ] | ...
    #          |<--- bytes_per_block -->|
    #
    # layer-outer (overlaid regions have one width):
    # group 0: | A [ blk 0 | blk 1 | ... ] | B [ blk 0 | blk 1 | ... ] |
    # group 1: | C [ blk 0 | blk 1 | ... ] | D [ blk 0 | blk 1 | ... ] |
    #
    # A slab is `blocks_per_slab` blocks of a group side by side in a region:
    # the whole slab when block-outer, and when layer-outer the slab's part of
    # each layer's region.

    kv_cache_tensors = []
    for group in kv_cache_groups:
        byte_offset = region = 0
        for spec, layer_names in _group_layers_by_spec(group).items():
            block_stride: int | None = widths[region] // group.blocks_per_slab
            if not layout.is_block_outermost:
                region += len(layer_names)
                if not layout.is_block_compact:
                    # Head groups sit between a layer and its blocks.
                    assert block_stride == spec.page_size_bytes, (
                        f"{layout.name} cannot pad blocks"
                    )
                    block_stride = None
            layer_stride, block_stride, _, _, _ = compute_layout_strides(
                spec,
                num_blocks * group.blocks_per_slab,
                len(layer_names),
                layout,
                fixed_strides=(None, block_stride, None, None, None),
            )
            kv_cache_tensors.append(
                KVCacheTensor(
                    size=size,
                    layers=layer_names,
                    layer_stride=layer_stride,
                    block_stride=block_stride,
                    offset=byte_offset,
                    blocks_per_slab=group.blocks_per_slab,
                )
            )
            # Block-outer layers share each block; layer-outer ones own regions.
            byte_offset += len(layer_names) * (
                spec.page_size_bytes if layout.is_block_outermost else layer_stride
            )

    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=kv_cache_groups,
        prefix_cache_retention_interval=(
            vllm_config.cache_config.prefix_cache_retention_interval
        ),
        slab_sharing=vllm_config.cache_config.slab_sharing,
    )


def _is_local_attention(layer_config: KVCacheLayerConfig) -> bool:
    return issubclass(
        layer_config.manager_cls, (SlidingWindowManager, ChunkedLocalAttentionManager)
    )


def _promote_local_kv_cache_specs(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> dict[str, KVCacheLayerConfig]:
    """Use full-attention allocation for local-attention cache specs.

    The returned specs affect KV cache management only. Attention modules keep
    their original sliding-window or chunked-local compute behavior.

    Promoted layers also take the full-attention block size when there is
    exactly one, so they can share its block table, and their page padding is
    raised to cover the resized page (#48776).
    """
    promoted_specs = layer_configs.copy()

    if can_share_block_table(promoted_specs):
        return promoted_specs

    full_block_sizes = {
        lc.spec.block_size
        for lc in promoted_specs.values()
        if issubclass(lc.manager_cls, FullAttentionManager)
    }
    has_local_attention = any(_is_local_attention(lc) for lc in promoted_specs.values())
    full_attention_block_size = (
        next(iter(full_block_sizes)) if len(full_block_sizes) == 1 else None
    )

    if full_block_sizes and has_local_attention:
        for layer_name, layer_config in layer_configs.items():
            if not _is_local_attention(layer_config):
                continue
            spec = layer_config.spec
            assert isinstance(spec, AttentionSpec)
            promoted_spec = replace(
                spec, block_size=full_attention_block_size or spec.block_size
            )
            if spec.page_size_padded is not None:
                promoted_spec = replace(
                    promoted_spec,
                    page_size_padded=max(
                        spec.page_size_padded, promoted_spec.unpadded_page_size_bytes
                    ),
                )
            # Full allocation holds blocks for all tokens and never frees below
            # the window, so the window, trailing-edge extension and replay
            # bound are dropped.
            promoted_specs[layer_name] = replace(
                layer_config,
                manager_config=FullAttentionManager.config(),
                spec=promoted_spec,
            )

    if not can_share_block_table(promoted_specs):
        raise ValueError("Failed to promote local KV cache specs to one unified type.")

    return promoted_specs


def unify_hybrid_kv_cache_specs(layer_configs: dict[str, KVCacheLayerConfig]):
    """This function tries to convert the KV cache specs to one type if the model
    is a hybrid model with multiple type of KV cache. It will convert all
    local-attention layers to full attention if both types are present.

    Args:
        layer_configs: The KV cache config of each attention layer in the model

    """
    groups: defaultdict[bool, dict[str, KVCacheLayerConfig]] = defaultdict(dict)
    for name, layer_config in layer_configs.items():
        spec = layer_config.spec
        replicated = isinstance(spec, AttentionSpec) and not spec.dcp_sharded
        groups[replicated][name] = layer_config
    for specs in groups.values():
        promoted_specs = _promote_local_kv_cache_specs(specs)
        if promoted_specs == specs:
            continue
        logger.warning(
            "Hybrid KV cache manager is disabled for this hybrid model, "
            "This means we do not enable any optimizations for saving KV cache "
            "memory (e.g., dropping the KV cache outside the sliding window). "
            "The compute of layers like sliding window is still saved."
        )
        layer_configs.update(promoted_specs)


def get_kv_cache_groups(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Split the layers in the model into groups that share a block table.

    Args:
        vllm_config: The global VllmConfig
        layer_configs: The KV cache config of each attention layer in the model

    Returns:
        The generated KVCacheGroups

    """
    if vllm_config.scheduler_config.disable_hybrid_kv_cache_manager:
        unify_hybrid_kv_cache_specs(layer_configs)

    if not layer_configs:
        # Attention-free models have no KV cache groups.
        return []

    host_groups = []
    candidate_groupings: Iterable[list[KVCacheGroup]]
    if groups := get_hisparse_kv_cache_groups(vllm_config, layer_configs):
        if vllm_config.cache_config.kv_cache_layout is None:
            return groups
        host_groups = [g for g in groups if g.host_resident]
        candidate_groupings = [[g for g in groups if not g.host_resident]]
    elif can_share_block_table(layer_configs):
        return [KVCacheGroup.from_layers(layer_configs)]
    else:
        candidate_groupings = _iter_candidate_groupings(vllm_config, layer_configs)

    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()

    def bytes_per_request(groups: list[KVCacheGroup]) -> Fraction:
        counts = (g.max_allocated_blocks_per_request(vllm_config) for g in groups)
        estimate, _ = _grouping_cost(groups, layout, counts)
        return estimate

    packed = (_assign_slabs(vllm_config, grouping) for grouping in candidate_groupings)
    return host_groups + min(packed, key=bytes_per_request)


def bucket_kv_cache_layers(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[dict[str, KVCacheLayerConfig]]:
    # One group per block table; hidden-state layers get groups of their own.
    buckets: list[dict[str, KVCacheLayerConfig]] = []
    for name, layer_config in layer_configs.items():
        for bucket in buckets:
            first = next(iter(bucket.values()))
            if (
                not isinstance(layer_config.spec, HiddenStateCacheSpec)
                and not isinstance(first.spec, HiddenStateCacheSpec)
                and can_share_block_table({**bucket, name: layer_config})
            ):
                bucket[name] = layer_config
                break
        else:
            buckets.append({name: layer_config})
    return buckets


def _iter_candidate_groupings(
    vllm_config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
) -> Iterator[list[KVCacheGroup]]:
    buckets = bucket_kv_cache_layers(layer_configs)
    # Layer-outermost groups all start at a slab's first region, so a group
    # with fewer layers than another leaves regions of its slabs unused. Try
    # splitting every bucket into groups of at most `size` layers, for each size
    # that splits some bucket evenly, and keep the cheapest. Stride the layers:
    # a contiguous split gives the groups of a pipeline stage uneven layers.
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    sizes = {max(map(len, buckets))}
    if not layout.is_block_outermost:
        sizes |= {
            cdiv(len(bucket), num_groups)
            for bucket in buckets
            for num_groups in range(1, _MAX_GROUPS_PER_BUCKET + 1)
        }
    for size in sorted(sizes, reverse=True):
        num_groups = [cdiv(len(bucket), size) for bucket in buckets]
        if max(num_groups) > _MAX_GROUPS_PER_BUCKET:
            continue
        yield [
            KVCacheGroup.from_layers(dict(list(bucket.items())[i::n]))
            for bucket, n in zip(buckets, num_groups)
            for i in range(n)
        ]


def get_kv_cache_groups_from_builder(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Group the layers with the builder and check the result.

    Core checks every grouping, whether it comes from the default grouping, a
    model's `SupportsKVCacheGrouping` or a platform builder.
    """
    groups = builder.get_kv_cache_groups(vllm_config, layer_configs)
    _check_exact_partition(groups, layer_configs)
    return groups


def _check_exact_partition(
    groups: list[KVCacheGroup],
    layer_configs: dict[str, KVCacheLayerConfig],
) -> None:
    """Ensure the groups partition every input layer exactly once."""
    grouped_layers: set[str] = set()
    for group in groups:
        assert not set(group.layer_names) & grouped_layers, (
            f"KV cache group overlaps: {set(group.layer_names) & grouped_layers}."
        )
        grouped_layers |= set(group.layer_names)
    missing = set(layer_configs) - grouped_layers
    assert not missing, f"KV cache groups miss layers: {sorted(missing)}."


def _layer_tp_replicas(spec: KVCacheSpec, tp_size: int, dcp_size: int) -> int:
    if not isinstance(spec, AttentionSpec) or spec.max_tp_shards is None:
        return 1
    if spec.dcp_sharded and dcp_size > 1:
        return 1
    return max(1, tp_size // spec.max_tp_shards)


def kv_cache_groups_tp_replicas(
    groups: list[KVCacheGroup], tp_size: int, dcp_size: int = 1
) -> int:
    """Consecutive TP ranks holding identical KV for every layer."""
    specs = [spec for g in groups for spec in g.kv_cache_specs.values()]
    if not specs:
        return 1
    return reduce(
        math.gcd, (_layer_tp_replicas(s, tp_size, dcp_size) for s in specs), tp_size
    )


def _max_memory_usage_bytes_from_groups(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
) -> int:
    """Calculate maximum memory usage in bytes from KV cache groups.

    This correctly accounts for padding in hybrid models. For example, if a
    model has 8 full attention layers and 9 sliding window layers, they will
    be padded to 9 full + 9 sliding window for uniform group sizes.

    Round each group's block demand up to whole slabs before summing its bytes.
    """
    kv_cache_groups = [group for group in kv_cache_groups if not group.host_resident]
    if not kv_cache_groups:
        return 0

    bytes_per_slab = _pool_bytes_per_slab_from_builder(
        builder, vllm_config, kv_cache_groups
    )
    total_slabs = sum(
        cdiv(group.max_allocated_blocks_per_request(vllm_config), group.blocks_per_slab)
        for group in kv_cache_groups
    )

    return bytes_per_slab * total_slabs


def _estimate_max_model_len_from_groups(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    available_memory: int,
) -> int:
    """Binary search for the maximum model length that fits in available memory.
    Returns 0 if even 1 token doesn't fit.
    """
    original_max = vllm_config.model_config.max_model_len
    hisparse_enabled = (
        vllm_config.attention_config.hisparse_config is not None
        and bool(kv_cache_groups)
    )

    def fits(model_len: int) -> bool:
        vllm_config.model_config.max_model_len = model_len
        if hisparse_enabled:
            try:
                num_blocks = available_memory // _pool_bytes_per_slab_from_builder(
                    builder, vllm_config, kv_cache_groups
                )
                builder.get_kv_cache_config_from_groups(
                    vllm_config, kv_cache_groups, num_blocks
                )
            except ValueError:
                return False
        return (
            _max_memory_usage_bytes_from_groups(builder, vllm_config, kv_cache_groups)
            <= available_memory
        )

    try:
        left, right = 1, original_max
        if not fits(left):
            return 0
        result = 1
        while left <= right:
            mid = (left + right) // 2
            if fits(mid):
                result = mid
                left = mid + 1
            else:
                right = mid - 1
        return result
    finally:
        vllm_config.model_config.max_model_len = original_max


def _auto_fit_max_model_len(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    projected_groups_per_worker: list[list[KVCacheGroup]],
    available_memory: list[int],
    after_warmup: bool = False,
) -> None:
    """When max_model_len is set to -1, this function estimates the largest
    context length that can be supported with the available GPU memory.
    It uses binary search to find the maximum length that fits across all
    workers.

    Args:
        builder: The builder whose hooks drive block accounting.
        vllm_config: The global VllmConfig (will be modified in-place)
        projected_groups_per_worker: KV cache groups projected to each worker.
        available_memory: Memory available for KV cache in bytes for each
            worker.
        after_warmup: Whether this re-fits a length fitted before CUDA graph
            capture and warmup to the memory measured after them.

    """
    original_max = vllm_config.model_config.max_model_len

    if all(not groups for groups in projected_groups_per_worker):
        # All workers have empty specs (attention-free model)
        logger.info_once(
            "Auto-fit max_model_len: attention-free model, "
            "using derived max_model_len=%d",
            original_max,
        )
        return

    # Find the max_model_len that fits across all workers.
    auto_fit_max = original_max
    limiting_worker_mem = available_memory[0]
    for groups, avail_mem in zip(projected_groups_per_worker, available_memory):
        if not groups:
            continue
        worker_max = _estimate_max_model_len_from_groups(
            builder, vllm_config, groups, avail_mem
        )
        if worker_max < auto_fit_max:
            auto_fit_max = worker_max
            limiting_worker_mem = avail_mem

    if auto_fit_max <= 0:
        hint = (
            "CUDA graph capture and warmup left no memory for the KV cache. "
            "Increase `gpu_memory_utilization`, reduce the memory CUDA graphs "
            "take (fewer or smaller capture sizes in the compilation config), "
            "or use more GPUs."
            if after_warmup
            else _more_kv_cache_memory_hint(vllm_config)
        )
        raise ValueError(
            "Cannot auto-fit max_model_len: not enough GPU memory available "
            f"to serve even a single token. {hint}"
        )

    kv_cache_memory = (
        f"{format_gib(limiting_worker_mem)} GiB {_kv_cache_device_name(vllm_config)}"
    )
    if vllm_config.attention_config.hisparse_config is not None:
        host_pool_gib = format_gib(get_hisparse_host_pool_bytes(vllm_config))
        kv_cache_memory += f" + {host_pool_gib} GiB host"

    # Under the extensible KV cache the length is fitted again once CUDA graphs
    # and warmup have taken their memory; say so, and log the final length then.
    tentative = vllm_config.cache_config.enable_extensible_kv_cache and not after_warmup
    tentative_note = (
        "; the final length is set after CUDA graph capture and warmup"
        if tentative
        else ""
    )
    if auto_fit_max >= original_max:
        if after_warmup:
            logger.info(
                "Auto-fit max_model_len: using max_model_len=%d, which fits in "
                "the KV cache memory left after CUDA graph capture and warmup (%s).",
                original_max,
                kv_cache_memory,
            )
            return
        # The model's full context length fits in memory
        logger.info_once(
            "Auto-fit max_model_len: full model context length %d fits in "
            "available KV cache memory (%s)%s",
            original_max,
            kv_cache_memory,
            tentative_note,
        )
        return

    # Need to reduce max_model_len to fit in memory
    vllm_config.model_config.max_model_len = auto_fit_max
    if tentative:
        logger.info_once(
            "Auto-fit max_model_len: reduced from %d to %d to fit in "
            "available KV cache memory (%s)%s",
            original_max,
            auto_fit_max,
            kv_cache_memory,
            tentative_note,
        )
        return

    left = (
        f"{kv_cache_memory} left for the KV cache after CUDA graph capture and warmup"
        if after_warmup
        else f"{kv_cache_memory} available for the KV cache"
    )
    if auto_fit_max >= AUTO_FIT_SHORT_MAX_MODEL_LEN:
        logger.info(
            "--max-model-len auto reduced max_model_len from %d to %d (%s).",
            original_max,
            auto_fit_max,
            left,
        )
        return
    hint = (
        "Increase `gpu_memory_utilization` or set --max-model-len explicitly."
        if vllm_config.cache_config.resolved_gpu_memory_utilization < 1.0
        else "Use more GPUs or set --max-model-len explicitly."
    )
    logger.warning(
        "--max-model-len auto reduced max_model_len from %d to %d (%s). "
        "Requests longer than %d tokens will be rejected. %s",
        original_max,
        auto_fit_max,
        left,
        auto_fit_max,
        hint,
    )


def _project_kv_cache_groups_to_worker(
    global_kv_cache_groups: list[KVCacheGroup],
    worker_spec: dict[str, KVCacheLayerConfig],
) -> list[KVCacheGroup]:
    """Projects global KV cache groups onto a single worker's assigned layers.

    In pipeline parallelism, each worker only owns a subset of layers. This
    function filters the global groups to include only layers present on the
    given worker.

    Args:
        global_kv_cache_groups: The global KV cache groups for the whole model.
        worker_spec: The KV cache spec of each layer on this worker.

    Returns:
        The projected KV cache groups containing only this worker's layers.

    """
    projected_groups: list[KVCacheGroup] = []
    for group in global_kv_cache_groups:
        worker_layer_names = [
            layer_name for layer_name in group.layer_names if layer_name in worker_spec
        ]
        if len(worker_layer_names) == len(group.layer_names):
            projected_groups.append(group)
            continue
        projected_groups.append(
            replace(
                group,
                kv_cache_specs={
                    name: group.kv_cache_specs[name] for name in worker_layer_names
                },
                unprojected_specs=group.distinct_specs,
            )
        )
    return projected_groups


def get_pipeline_stages(
    vllm_config: VllmConfig,
    kv_cache_configs: list[KVCacheConfig],
) -> tuple[KVCacheStage, ...]:
    """The KV cache of every pipeline stage, described by the first worker of
    each stage (workers are ordered by PP rank, then by PCP and TP rank)."""
    pipeline_parallel_size = vllm_config.parallel_config.pipeline_parallel_size
    workers_per_stage = len(kv_cache_configs) // pipeline_parallel_size
    builder = get_kv_cache_config_builder(vllm_config)
    return tuple(
        KVCacheStage(
            bytes_per_block=_pool_bytes_per_slab_from_builder(
                builder, vllm_config, config.kv_cache_groups
            )
        )
        for config in kv_cache_configs[::workers_per_stage]
    )


def get_kv_cache_configs(
    vllm_config: VllmConfig,
    layer_configs: list[dict[str, KVCacheLayerConfig]],
    available_memory: list[int],
    global_kv_cache_groups: list[KVCacheGroup],
) -> list[KVCacheConfig]:
    """Generates the KV cache configurations for a model.
    Since we use a shared centralized controller for all workers, we need the
    `kv_cache_config` to be consistent across all workers to make sure
    the KV cache allocation can be applied to all workers. However, different
    workers may have different memory available, and different type of layers
    (when pipeline parallel is enabled). To handle the difference between
    workers, the current implementation is:
    1. Merge the KV cache specs of all workers to get the KVCacheSpecs for
       the whole model.
    2. Generate the KV cache groups based on the layer ratio of the whole model.
       This also handles spec unification for hybrid models.
       (Steps 1-2 are done by `get_global_kv_cache_groups`.)
    3. Handle auto-fit max_model_len and memory checks using per-worker
       projected groups to account for PP sharding.
    4. Generate the KV cache configs for each worker based on the KV cache
       grouping strategy. (This is reasonable because the layer ratio of
       different PP stages are similar.)
    5. Change the num_blocks of each worker to the smallest among all workers
       and shrink tensor sizes proportionally to avoid allocating unused memory.

    Args:
        vllm_config: The global VllmConfig
        layer_configs: List of dict[layer_name, KVCacheLayerConfig] for each
            worker.
        available_memory: Memory available for KV cache in bytes for each
            worker.
        global_kv_cache_groups: From `get_global_kv_cache_groups`.

    Returns:
        The generated KVCacheConfigs for each worker.

    """
    builder = get_kv_cache_config_builder(vllm_config)

    # If original_max_model_len was -1, automatically
    # determine the maximum model length that fits in available GPU memory.
    # We use per-worker projected groups to account for PP sharding.
    projected_groups_per_worker = [
        _project_kv_cache_groups_to_worker(global_kv_cache_groups, worker_spec)
        for worker_spec in layer_configs
    ]

    # If `num_gpu_blocks_override` is set, the cache size that will actually
    # be allocated is decoupled from the profiled `available_memory`. Reflect
    # that in `available_memory` here so auto-fit, the admission check, and
    # the per-worker config builder all plan against the same effective
    # capacity.
    override = vllm_config.cache_config.num_gpu_blocks_override
    if override is not None:
        adjusted_memory: list[int] = []
        for groups, avail_mem in zip(projected_groups_per_worker, available_memory):
            if not groups:
                adjusted_memory.append(avail_mem)
                continue
            bytes_per_slab = _pool_bytes_per_slab_from_builder(
                builder, vllm_config, groups
            )
            logger.info(
                "Overriding num_gpu_blocks=%d with num_gpu_blocks_override=%d",
                avail_mem // bytes_per_slab,
                override,
            )
            adjusted_memory.append(override * bytes_per_slab)
        available_memory = adjusted_memory

    # Reserve the null block BlockPool permanently holds back, so auto-fit and
    # the capacity check both plan against usable blocks. Allocation below
    # still uses the full memory.
    check_memory = [
        (
            avail_mem - _pool_bytes_per_slab_from_builder(builder, vllm_config, groups)
            if groups
            else avail_mem
        )
        for groups, avail_mem in zip(projected_groups_per_worker, available_memory)
    ]

    if vllm_config.model_config.original_max_model_len == -1:
        _auto_fit_max_model_len(
            builder, vllm_config, projected_groups_per_worker, check_memory
        )

    # Check if the available memory is enough per worker.
    for groups, avail_mem in zip(projected_groups_per_worker, check_memory):
        if not groups:
            continue
        _check_enough_kv_cache_memory(builder, vllm_config, groups, avail_mem)

    kv_cache_configs: list[KVCacheConfig] = []
    for projected_groups, layer_configs_one_worker, available_memory_one_worker in zip(
        projected_groups_per_worker, layer_configs, available_memory
    ):
        assert sum(len(group.layer_names) for group in projected_groups) == len(
            layer_configs_one_worker
        ), "Some layers are not assigned to any group."
        bytes_per_slab = _pool_bytes_per_slab_from_builder(
            builder, vllm_config, projected_groups
        )
        num_blocks = (
            available_memory_one_worker // bytes_per_slab if projected_groups else 1
        )
        kv_cache_configs.append(
            builder.get_kv_cache_config_from_groups(
                vllm_config, projected_groups, num_blocks
            )
        )

    # Change the num_blocks of each rank to the smallest among all ranks.
    # We also need to shrink the tensor size proportionally to avoid
    # allocating unused memory.
    min_num_blocks = min(
        kv_cache_config.num_blocks for kv_cache_config in kv_cache_configs
    )
    for i, kv_cache_config in enumerate(kv_cache_configs):
        if kv_cache_config.num_blocks == min_num_blocks:
            continue
        # Re-plan with exactly the smallest rank's block count, so strides and
        # offsets stay consistent with the shrunken allocation.
        kv_cache_configs[i] = builder.get_kv_cache_config_from_groups(
            vllm_config,
            kv_cache_config.kv_cache_groups,
            min_num_blocks,
        )

    for kv_cache_config in kv_cache_configs:
        kv_cache_config.kv_tp_replicas = kv_cache_groups_tp_replicas(
            kv_cache_config.kv_cache_groups,
            vllm_config.parallel_config.tensor_parallel_size,
            vllm_config.parallel_config.decode_context_parallel_size,
        )

    # Every worker receives the scheduler's new_block_ids_to_zero.
    needs_kv_cache_zeroing = any(cfg.needs_kv_cache_zeroing for cfg in kv_cache_configs)
    for cfg in kv_cache_configs:
        cfg.needs_kv_cache_zeroing = needs_kv_cache_zeroing

    return kv_cache_configs


def resolve_mamba_block_size(
    vllm_config: VllmConfig,
    layer_configs: list[dict[str, KVCacheLayerConfig]],
) -> int | None:
    """Mamba block size for every worker's prefix-caching Mamba specs, or None if
    the workers already agree.

    Without `prefix_match_unit`, a hybrid model's Mamba block holds the tokens
    of a slab of each other group's blocks. Otherwise, as each worker sizes its
    Mamba blocks from the attention layers it holds, which a pipeline stage may
    lack, the result is the largest size that every attention block size of the
    model is a multiple of.
    """
    cache_config = vllm_config.cache_config
    if not cache_config.enable_prefix_caching:
        return None
    configs = [lc for worker in layer_configs for lc in worker.values()]
    mamba_sizes = {
        lc.spec.block_size for lc in configs if isinstance(lc.spec, MambaSpec)
    }
    if vllm_config.model_config.is_hybrid and cache_config.prefix_match_unit is None:
        # Mirrors main's default hit granularity for hybrids; TODO: revisit.
        size = math.lcm(
            *(
                group.block_size * group.blocks_per_slab
                for group in get_global_kv_cache_groups(vllm_config, layer_configs)
                if group.prefix_cacheable and not is_mamba_group(group)
            )
        )
        return None if mamba_sizes == {size} else size
    if len(mamba_sizes) <= 1:
        return None
    return math.gcd(
        *(
            lc.spec.block_size
            for lc in configs
            if not isinstance(lc.spec, MambaSpec)
            and lc.manager_cls.prefix_cacheable(lc.manager_config)
        )
    )


def get_global_kv_cache_groups(
    vllm_config: VllmConfig,
    layer_configs: list[dict[str, KVCacheLayerConfig]],
) -> list[KVCacheGroup]:
    """Group the layers of the whole model (all workers' specs merged)."""
    builder = get_kv_cache_config_builder(vllm_config)

    # Merge the KV cache specs of all workers. Different PP stages may have
    # different layer names, and different TP ranks of the same PP stage should
    # have the same KV cache spec.
    merged_layer_configs: dict[str, KVCacheLayerConfig] = {}
    for layer_configs_one_worker in layer_configs:
        for layer_name, layer_config in layer_configs_one_worker.items():
            if layer_name not in merged_layer_configs:
                merged_layer_configs[layer_name] = layer_config
            else:
                assert merged_layer_configs[layer_name] == layer_config, (
                    "The KV cache configs for the same layer are different "
                    "across workers. This is not supported yet."
                )

    # When speculating with more than 1 speculative module (e.g. multi-layered MTP)
    # tag every sliding window with how many extra tokens to retain in the window.
    extra_retained_tokens = vllm_config.num_reprefillable_tokens
    for layer_name, layer_config in merged_layer_configs.items():
        config = layer_config.manager_config
        if isinstance(config.params, SlidingWindowManager.Params):
            merged_layer_configs[layer_name] = replace(
                layer_config,
                manager_config=config.replace_params(
                    extra_retained_tokens=extra_retained_tokens
                ),
            )

    # Get global KV cache groups. This also handles spec unification for
    # hybrid models when disable_hybrid_kv_cache_manager is enabled.
    # After this call, merged_layer_configs may be modified in-place.
    return get_kv_cache_groups_from_builder(builder, vllm_config, merged_layer_configs)


class DefaultKVCacheConfigBuilder(KVCacheConfigBuilder):
    """Default grouping and placement, backed by the module-level functions here.

    !!! note
        This class is part of the experimental `KVCacheConfigBuilder`
        interface and is subject to change.

    Subclasses override only the hooks they need. The planning flow and its
    invariants (`num_gpu_blocks_override`, null-block reservation, auto-fit,
    admission checks, cross-rank convergence) stay in the Core-owned
    `get_kv_cache_configs`.
    """

    def get_kv_cache_groups(
        self,
        vllm_config: VllmConfig,
        layer_configs: dict[str, KVCacheLayerConfig],
    ) -> list[KVCacheGroup]:
        """See `KVCacheConfigBuilder.get_kv_cache_groups`.

        A model implementing `SupportsKVCacheGrouping` owns the grouping
        decision; otherwise the default grouping is used.
        """
        if not vllm_config.model_config.supports_kv_cache_grouping:
            return get_kv_cache_groups(vllm_config, layer_configs)
        if vllm_config.attention_config.hisparse_config is not None:
            raise ValueError(
                "A model-declared get_kv_cache_groups cannot be combined "
                "with HiSparse, which owns its own KV cache grouping. "
                "Remove one of them."
            )
        model_cls, _ = vllm_config.model_config.registry.resolve_model_cls(
            vllm_config.model_config.architectures,
            vllm_config.model_config,
        )
        return model_cls.get_kv_cache_groups(vllm_config, layer_configs)

    def get_kv_cache_config_from_groups(
        self,
        vllm_config: VllmConfig,
        kv_cache_groups: list[KVCacheGroup],
        num_blocks: int,
    ) -> KVCacheConfig:
        """See `KVCacheConfigBuilder.get_kv_cache_config_from_groups`."""
        return get_kv_cache_config_from_groups(vllm_config, kv_cache_groups, num_blocks)


def shrink_kv_cache_configs(
    vllm_config: VllmConfig, kv_cache_configs: list[KVCacheConfig], num_blocks: int
) -> None:
    """Lower num_blocks of every config in place after measured sizing. The
    tensors' size follows (their strides and offsets keep describing the
    reservation). Raises if max_model_len no longer fits.
    """
    builder = get_kv_cache_config_builder(vllm_config)
    for kv_cache_config in kv_cache_configs:
        assert num_blocks <= kv_cache_config.num_blocks
        kv_cache_config.kv_cache_tensors = [
            tensor
            if tensor.host_resident
            else replace(
                tensor, size=num_blocks * tensor.size // kv_cache_config.num_blocks
            )
            for tensor in kv_cache_config.kv_cache_tensors
        ]
        groups = kv_cache_config.kv_cache_groups
        if groups:
            # The null block is held back by the BlockPool, as in the capacity
            # check of `get_kv_cache_configs`.
            _check_enough_kv_cache_memory(
                builder,
                vllm_config,
                groups,
                (num_blocks - 1)
                * _pool_bytes_per_slab_from_builder(builder, vllm_config, groups),
                after_warmup=True,
            )
        kv_cache_config.num_blocks = num_blocks


def finalize_extensible_kv_cache(
    vllm_config: VllmConfig,
    kv_cache_configs: list[KVCacheConfig],
    scheduler_kv_cache_config: KVCacheConfig,
    compilation_times: list["CompilationTimes"],
) -> int:
    """Settle the KV cache size from the memory workers measured after warmup.

    Every rank must agree on one block count, so the minimum becomes the
    scheduler's num_blocks; the caller commits it on the workers.
    """
    # No measurements: the elastic-EP scale-up path skips warmup. Elastic EP
    # leaves the extensible KV cache off, so this branch is not reached; it
    # keeps the capacity.
    block_counts = (
        times.num_kv_blocks
        for times in compilation_times
        if times.num_kv_blocks is not None
    )
    num_blocks = min(block_counts, default=scheduler_kv_cache_config.num_blocks)
    num_blocks = min(num_blocks, scheduler_kv_cache_config.num_blocks)
    if vllm_config.model_config.original_max_model_len == -1:
        # The context length was fitted to the reserved capacity, before CUDA
        # graphs and warmup took their share; fit it again to the measured one.
        builder = get_kv_cache_config_builder(vllm_config)
        groups_per_worker = [config.kv_cache_groups for config in kv_cache_configs]
        available_memory = [
            (num_blocks - 1)
            * _pool_bytes_per_slab_from_builder(builder, vllm_config, groups)
            if groups
            else 0
            for groups in groups_per_worker
        ]
        _auto_fit_max_model_len(
            builder, vllm_config, groups_per_worker, available_memory, after_warmup=True
        )
    shrink_kv_cache_configs(
        vllm_config, kv_cache_configs + [scheduler_kv_cache_config], num_blocks
    )
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    if scheduler_kv_cache_config.kv_cache_groups:
        update_kv_cache_capacity(vllm_config, scheduler_kv_cache_config)
    return num_blocks
