# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KV cache planning: grouping, sizing, and memory-fit logic."""

import math
from collections import defaultdict
from copy import copy
from dataclasses import replace
from fractions import Fraction
from functools import reduce
from itertools import chain
from typing import TYPE_CHECKING

from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.utils.collection_utils import chunk_list
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.mem_utils import format_gib
from vllm.v1.core.kv_cache_config_builder import (
    KVCacheConfigBuilder,
    get_kv_cache_config_builder,
)
from vllm.v1.core.kv_cache_utils import (
    _kv_cache_device_name,
    is_mamba_group,
    is_mamba_prefix_caching_group,
    update_kv_cache_capacity,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.hisparse.layout import (
    get_hisparse_host_pool_bytes,
    get_hisparse_kv_cache_config,
    get_hisparse_kv_cache_groups,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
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


def _pool_bytes_per_block(
    vllm_config: VllmConfig, kv_cache_groups: list[KVCacheGroup]
) -> int:
    """Bytes consumed by one slab in the worker's shared device KV cache pool."""
    return _get_kv_cache_bytes_per_block(
        [group for group in kv_cache_groups if not group.host_resident],
        vllm_config.cache_config.get_resolved_kv_cache_layout(),
    )


def _pool_bytes_per_block_from_builder(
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
    if not any(g.kv_cache_specs for g in kv_cache_groups):
        return 0
    if vllm_config.attention_config.hisparse_config is not None:
        return _pool_bytes_per_block(vllm_config, kv_cache_groups)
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
        if not group.kv_cache_specs:
            continue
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


_MAX_SLAB_BLOCKS = 4
_MAX_PACKED_SLAB_BLOCKS = 64


def _assign_slabs(
    config: VllmConfig,
    groups: list[KVCacheGroup],
    stages: list[frozenset[str]],
    memory: list[int],
) -> None:
    """Choose one packing across PP, scoring actual aligned stage widths."""
    if len(groups) < 2 or any(g.host_resident for g in groups):
        return
    layout = config.cache_config.get_resolved_kv_cache_layout()
    if not layout.is_block_compact and not layout.is_block_outermost:
        # Head-outer layouts cannot pad a physical block.
        return
    projections = [[g.for_layers(names) for g in groups] for names in stages]
    units = [
        max(stage[i].page_size_bytes for stage in projections)
        for i in range(len(groups))
    ]
    largest = max(units)
    limit = largest * _MAX_SLAB_BLOCKS
    caps = [
        min(limit // u, _MAX_PACKED_SLAB_BLOCKS)
        if g.manager_cls.packs_slabs
        else limit // u
        for g, u in zip(groups, units)
    ]
    demand = [g.max_allocated_blocks_per_request(config) for g in groups]
    override = config.cache_config.num_gpu_blocks_override
    payloads = [
        sum(d * g.page_size_bytes for d, g in zip(demand, stage))
        for stage in projections
    ]
    best = None
    packing = None
    # Search the widest group first. Assign identical geometry together:
    # the larger of two slot counts always dominates the smaller one.
    equivalent = defaultdict(list)
    for i, cap in enumerate(caps):
        key = tuple(tuple(stage[i].kv_cache_specs.values()) for stage in projections)
        equivalent[cap, key].append(i)
    order = sorted(equivalent.values(), key=lambda ids: caps[ids[0]])
    slots = [1] * len(groups)
    remaining = [set(chain.from_iterable(order[d:])) for d in range(len(order))]

    def search(depth: int) -> None:
        nonlocal best, packing, limit
        # Unassigned groups have k=1. Raising k can only increase the
        # per-region maximum and add factors to its alignment.
        sizes = [_get_kv_cache_bytes_per_block(stage, layout) for stage in projections]
        width = max(sizes)
        if width > limit:
            return
        if depth < len(order):
            if best is not None and best[0] == 0:
                # Even perfect packing of the remaining groups cannot recover
                # padding already forced by the assigned strides.
                target = best[2] if best[1] else Fraction(1, 50)
                for stage, size, payload in zip(projections, sizes, payloads):
                    lower_bound = sum(
                        d * (g.page_size_bytes if j in remaining[depth] else size // k)
                        for j, (g, d, k) in enumerate(zip(stage, demand, slots))
                        if g.kv_cache_specs
                    )
                    if lower_bound * (1 - target) > payload:
                        return
            ids = order[depth]
            i = ids[0]
            cap = min(caps[i], limit // units[i])
            # Try filling the current width before exploring alignment conflicts.
            start = min(cap, max(largest, width) // units[i])
            for k in chain(range(start, 0, -1), range(start + 1, cap + 1)):
                if k * units[i] > limit:
                    break
                for j in ids:
                    slots[j] = k
                    for stage in projections:
                        stage[j].blocks_per_slab = k
                search(depth + 1)
            for j in ids:
                slots[j] = 1
                for stage in projections:
                    stage[j].blocks_per_slab = 1
            return

        required = 1 + sum(cdiv(d, k) for d, k in zip(demand, slots))
        capacity = (
            override
            if override is not None
            else min(budget // size for budget, size in zip(memory, sizes) if size)
        )
        if required > capacity and best is not None and best[0] == 0:
            return
        worst = Fraction()
        for stage, size, payload in zip(projections, sizes, payloads):
            if not payload:
                continue
            used = sum(
                Fraction(d * size, k)
                for g, d, k in zip(stage, demand, slots)
                if g.kv_cache_specs
            )
            worst = max(worst, 1 - payload / used)
        over = worst > Fraction(1, 50)
        # Keep an over-capacity candidate only for auto-fit and OOM diagnostics.
        score = (
            max(0, Fraction(required, max(1, capacity)) - 1),
            over,
            worst if over else width,
            width if over else worst,
        )
        if best is None or score < best:
            best, packing = score, slots.copy()
            if required <= capacity and not over:
                limit = width

    search(0)
    if best is None or packing is None:
        raise ValueError("No aligned KV cache slab fits within four group blocks")
    if best[1]:
        logger.warning(
            "No fitting KV slab has at most 2%% padding. Using minimum padding %.2f%%.",
            100 * float(best[2]),
        )
    for group, k in zip(groups, packing):
        group.blocks_per_slab = k


def _get_kv_cache_bytes_per_block(
    kv_cache_groups: list[KVCacheGroup], layout: KVCacheLayout
) -> int:
    """Return the bytes of one slab, the unit every group allocates in."""
    return sum(_get_region_widths(kv_cache_groups, layout))


def _group_layers_by_spec(group: KVCacheGroup) -> dict[KVCacheSpec, list[str]]:
    """The group's layers by spec, in the order its spec regions are placed.

    Layers with the same spec are placed together, in order of first appearance.
    `get_kv_cache_config_from_groups` and HiSparse's
    `_build_hisparse_kv_cache_tensors` place the regions in this order.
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
    if not layout.is_block_outermost:
        counts = {len(g.kv_cache_specs) for g in kv_cache_groups if g.kv_cache_specs}
        if len(counts) > 1:
            raise ValueError(
                f"KV cache layout {layout.name} wastes slab space for groups with "
                f"unequal layer counts ({sorted(counts)}). Use a block-outermost "
                "layout such as BLHNC."
            )
    if len(page_sizes) == 1:
        return

    # Mixed page sizes need each page to be one contiguous chunk inside its block
    # (a block-compact layout).
    if not layout.is_block_compact or (
        not layout.is_block_outermost
        and sum(bool(g.kv_cache_specs) for g in kv_cache_groups) > 1
    ):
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
    for group_id, group in enumerate(kv_cache_groups):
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
                    group_id=group_id,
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
    )


def _is_local_attention(layer_config: KVCacheLayerConfig) -> bool:
    if not issubclass(
        layer_config.manager_cls, (SlidingWindowManager, ChunkedLocalAttentionManager)
    ):
        return False
    params = layer_config.manager_config.params
    return not (
        isinstance(params, SlidingWindowManager.Params) and not params.same_step_hits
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

    if groups := get_hisparse_kv_cache_groups(vllm_config, layer_configs):
        return groups
    buckets: dict[tuple, dict[str, KVCacheLayerConfig]] = defaultdict(dict)
    for name, layer in layer_configs.items():
        buckets[layer.group_key][name] = layer
    return [KVCacheGroup.from_layers(bucket) for bucket in buckets.values()]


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


def layer_tp_replicas(spec: KVCacheSpec, tp_size: int, dcp_size: int) -> int:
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
        math.gcd, (layer_tp_replicas(s, tp_size, dcp_size) for s in specs), tp_size
    )


def _max_memory_usage_bytes_from_groups(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
) -> int:
    """Calculate maximum memory usage in bytes from KV cache groups.

    Round each group's block demand up to whole slabs before summing its bytes.
    """
    kv_cache_groups = [group for group in kv_cache_groups if not group.host_resident]
    if not any(g.kv_cache_specs for g in kv_cache_groups):
        return 0

    bytes_per_slab = _pool_bytes_per_block_from_builder(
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
                num_blocks = available_memory // _pool_bytes_per_block_from_builder(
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


def _fit_and_check_kv_cache_memory(
    builder: KVCacheConfigBuilder,
    vllm_config: VllmConfig,
    groups_per_stage: list[list[KVCacheGroup]],
    available_memory: list[int],
    after_warmup: bool = False,
) -> None:
    """Fit max_model_len to `available_memory` of each pipeline stage when it
    was set to -1, then check that every stage holds a request of that length.
    """
    if vllm_config.model_config.original_max_model_len == -1:
        _auto_fit_max_model_len(
            builder, vllm_config, groups_per_stage, available_memory, after_warmup
        )
    for groups, memory in zip(groups_per_stage, available_memory):
        if groups:
            _check_enough_kv_cache_memory(
                builder, vllm_config, groups, memory, after_warmup
            )


def plan_kv_cache(
    vllm_config: VllmConfig,
    layer_configs: list[dict[str, KVCacheLayerConfig]],
    available_memory: list[int],
    global_kv_cache_groups: list[KVCacheGroup],
) -> tuple[KVCacheConfig, list[KVCacheConfig]]:
    """Generates the KV cache configuration of a model.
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
    3. Project the groups onto each pipeline stage. The workers of a stage
       hold the same layers, so a stage plans with the least memory any of its
       workers has.
    4. Handle auto-fit max_model_len and memory checks for each stage.
    5. Use the smallest num_blocks among the stages for every worker.
    6. Describe the whole model in the scheduler's configuration. Use the
       builder's configuration for each stage's workers so they keep the
       projected groups and the tensors placed for those groups.

    Args:
        vllm_config: The global VllmConfig
        layer_configs: List of dict[layer_name, KVCacheLayerConfig] for each
            worker, ordered by PP rank, then by PCP and TP rank.
        available_memory: Memory available for KV cache in bytes for each
            worker.
        global_kv_cache_groups: From `get_global_kv_cache_groups`.

    Returns:
        The scheduler's KVCacheConfig and one KVCacheConfig per worker,
        in the same order as `layer_configs`.

    """
    builder = get_kv_cache_config_builder(vllm_config)
    parallel_config = vllm_config.parallel_config
    workers_per_stage = len(layer_configs) // parallel_config.pipeline_parallel_size
    stage_layers = [frozenset(layers) for layers in layer_configs[::workers_per_stage]]
    stage_memory = [
        min(chunk) for chunk in chunk_list(available_memory, workers_per_stage)
    ]
    _assign_slabs(vllm_config, global_kv_cache_groups, stage_layers, stage_memory)
    groups_per_stage = [
        [group.for_layers(layers) for group in global_kv_cache_groups]
        for layers in stage_layers
    ]
    bytes_per_block = [
        _pool_bytes_per_block_from_builder(builder, vllm_config, groups)
        for groups in groups_per_stage
    ]
    # If `num_gpu_blocks_override` is set, the cache size that will actually
    # be allocated is decoupled from the profiled `available_memory`. Reflect
    # that in `stage_memory` here so auto-fit, the admission check, and the
    # block count all plan against the same effective capacity.
    override = vllm_config.cache_config.num_gpu_blocks_override
    if override is not None and global_kv_cache_groups:
        for block_bytes, memory in zip(bytes_per_block, stage_memory):
            logger.info(
                "Overriding num_gpu_blocks=%d with num_gpu_blocks_override=%d",
                memory // block_bytes if block_bytes else 0,
                override,
            )
        stage_memory = [override * block_bytes for block_bytes in bytes_per_block]

    # Reserve the null block BlockPool permanently holds back, so auto-fit and
    # the capacity check both plan against usable blocks. Allocation below
    # still uses the full memory.
    check_memory = [
        memory - block_bytes
        for block_bytes, memory in zip(bytes_per_block, stage_memory)
        if block_bytes
    ]

    _fit_and_check_kv_cache_memory(
        builder,
        vllm_config,
        [g for g, w in zip(groups_per_stage, bytes_per_block) if w],
        check_memory,
    )

    num_blocks = (
        min(
            memory // block_bytes
            for block_bytes, memory in zip(bytes_per_block, stage_memory)
            if block_bytes
        )
        if global_kv_cache_groups
        else 1
    )
    stage_configs: list[KVCacheConfig] = []
    for layers, groups in zip(stage_layers, groups_per_stage):
        assert sum(len(group.layer_names) for group in groups) == len(layers), (
            "Some layers are not assigned to any group."
        )
        stage_configs.append(
            builder.get_kv_cache_config_from_groups(vllm_config, groups, num_blocks)
        )

    cache_config = vllm_config.cache_config
    # HiSparse sizes its host pool when it places it, and rejects PP.
    host_pool = stage_configs[0]
    scheduler_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=list(global_kv_cache_groups),
        hisparse_host_num_blocks=host_pool.hisparse_host_num_blocks,
        hisparse_host_block_stride=host_pool.hisparse_host_block_stride,
        hisparse_shared_host_pool=host_pool.hisparse_shared_host_pool,
    )
    kv_tp_replicas = kv_cache_groups_tp_replicas(
        global_kv_cache_groups,
        parallel_config.tensor_parallel_size,
        parallel_config.decode_context_parallel_size,
    )
    global_groups = tuple(global_kv_cache_groups)
    pipeline_stages = tuple(
        KVCacheStage(bytes_per_block=block_bytes, layers=layers)
        for block_bytes, layers in zip(bytes_per_block, stage_layers)
    )
    # Every worker receives the scheduler's new_block_ids_to_zero.
    needs_zeroing = any(
        stage.has_mamba_layers or stage.has_mixed_precision_kv_cache
        for stage in stage_configs
    )
    span = next(
        (
            g.block_size
            * (parallel_config.decode_context_parallel_size if g.dcp_sharded else 1)
            for g in global_groups
            if g.prefix_cacheable
            and (not is_mamba_group(g) or is_mamba_prefix_caching_group(g))
        ),
        cache_config.block_size,
    )
    for config in (scheduler_config, *stage_configs):
        config.block_size = span
        config.prefix_cache_retention_interval = (
            cache_config.prefix_cache_retention_interval
        )
        config.kv_cache_layout = cache_config.kv_cache_layout
        config.kv_tp_replicas = kv_tp_replicas
        config.global_kv_cache_groups = global_groups
        config.pipeline_stages = pipeline_stages
        config.needs_kv_cache_zeroing = needs_zeroing

    worker_configs = [
        copy(stage) for stage in stage_configs for _ in range(workers_per_stage)
    ]
    return scheduler_config, worker_configs


def _normalize_prefix_grid(
    config: VllmConfig,
    workers: list[dict[str, KVCacheLayerConfig]],
    layers: dict[str, KVCacheLayerConfig],
) -> None:
    """Resolve logical prefix tokens once, intersecting every rank's constraints."""
    cache = config.cache_config
    dcp = config.parallel_config.decode_context_parallel_size
    participants = {
        name: lc
        for name, lc in layers.items()
        if lc.manager_cls.prefix_cacheable(lc.manager_config)
        and (
            not isinstance(lc.manager_config.params, MambaManager.Params)
            or lc.manager_config.params.enable_prefix_caching
        )
    }
    if not participants:
        return
    sharded = any(lc.spec.dcp_sharded for lc in participants.values())
    requested = cache.block_size * (dcp if sharded else 1)
    hybrid = len({lc.group_key for lc in participants.values()}) > 1
    explicit = cache.user_specified_block_size
    minimum = (
        max(64, requested)
        if hybrid
        else next(
            lc.spec.block_size * (dcp if lc.spec.dcp_sharded else 1)
            for lc in participants.values()
        )
    )
    if explicit:
        minimum = requested
    # Feasible spans are the union of exact native sizes and multiples.
    bases = set() if explicit else {1}
    exact = {requested} if explicit else set()

    def constrain(divisors: set[int], native: set[int]) -> None:
        nonlocal bases, exact
        exact = {
            n for n in exact if n in native or any(n % d == 0 for d in divisors)
        } | {n for n in native if any(n % b == 0 for b in bases)}
        combined = {math.lcm(b, d) for b in bases for d in divisors}
        bases = {
            b for b in combined if not any(b != c and b % c == 0 for c in combined)
        }

    constraints = defaultdict(set)
    for worker in workers:
        for name, lc in worker.items():
            if lc.kernel_block_sizes:
                constraints[name].add(lc.kernel_block_sizes)
    for name, lc in participants.items():
        spec = lc.spec
        scale = dcp if spec.dcp_sharded else 1
        alignment = max(1, spec.tokens_per_state.numerator)
        params = lc.manager_config.params
        if isinstance(params, MambaManager.Params):
            alignment = math.lcm(
                params.prefill_chunk_alignment, params.prefill_checkpoint_alignment or 1
            )
        constrain({scale * alignment}, set())
        page_owned = isinstance(spec, AttentionSpec) and (
            spec.kv_quant_mode.is_per_token_head
            or spec.kv_quant_mode.is_nvfp4
            or spec.kv_quant_mode.is_turboquant
            or spec.kv_quant_mode.is_ultraquant
            or spec.kv_quant_mode.is_octave
        )
        for choices in constraints[name]:
            divisors = set()
            native = set()
            for k in choices:
                if isinstance(k, int):
                    (native if page_owned else divisors).add(k * scale)
                else:
                    divisors.add(k.base * scale)
            constrain(divisors, native)
    candidates = {round_up(minimum, b) for b in bases} | {
        n for n in exact if n >= minimum
    }
    if not candidates:
        raise ValueError(
            f"No common prefix block size for {list(participants)} "
            f"with requested span {requested} and alignments {bases}"
        )
    span = min(candidates)
    for name, lc in participants.items():
        spec = lc.spec
        local = span // dcp if spec.dcp_sharded else span
        if isinstance(spec, MambaSpec):
            cache.mamba_block_size = span
        if spec.block_size != local:
            spec = replace(spec, block_size=local, page_size_padded=None)
        existing = spec.get_block_stride_alignment()
        alignment = existing
        for choices in constraints[name]:
            kernel = max(
                k if isinstance(k, int) else local
                for k in choices
                if local % (k if isinstance(k, int) else k.base) == 0
            )
            if kernel < local:
                alignment = math.lcm(
                    alignment, spec.copy_with_new_block_size(kernel).page_size_bytes
                )
        if alignment != existing:
            spec = replace(spec, block_stride_alignment=alignment)
        layers[name] = replace(lc, spec=spec)
    cache.block_size = span // dcp if sharded else span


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

    _normalize_prefix_grid(vllm_config, layer_configs, merged_layer_configs)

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
    `plan_kv_cache`.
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


def finalize_extensible_kv_cache(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    compilation_times: list["CompilationTimes"],
) -> int:
    """Settle the KV cache size from the memory workers measured after warmup.

    Every rank must agree on one block count, so the minimum becomes the
    scheduler's num_blocks; the caller commits it on the workers. Raises if
    max_model_len no longer fits.
    """
    # No measurements: the elastic-EP scale-up path skips warmup. Elastic EP
    # leaves the extensible KV cache off, so this branch is not reached; it
    # keeps the capacity.
    block_counts = (
        times.num_kv_blocks
        for times in compilation_times
        if times.num_kv_blocks is not None
    )
    num_blocks = min(block_counts, default=kv_cache_config.num_blocks)
    num_blocks = min(num_blocks, kv_cache_config.num_blocks)
    builder = get_kv_cache_config_builder(vllm_config)
    stages = [s for s in kv_cache_config.pipeline_stages if s.bytes_per_block]
    groups_per_stage = [kv_cache_config.stage_groups(stage.layers) for stage in stages]
    # The null block is held back by the BlockPool, as in the capacity check of
    # `plan_kv_cache`.
    available_memory = [(num_blocks - 1) * stage.bytes_per_block for stage in stages]
    # A context length auto-fitted to the reserved capacity, before CUDA graphs
    # and warmup took their share, is fitted again to the measured one.
    _fit_and_check_kv_cache_memory(
        builder, vllm_config, groups_per_stage, available_memory, after_warmup=True
    )
    kv_cache_config.num_blocks = num_blocks
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    if kv_cache_config.kv_cache_groups:
        update_kv_cache_capacity(vllm_config, kv_cache_config)
    return num_blocks
