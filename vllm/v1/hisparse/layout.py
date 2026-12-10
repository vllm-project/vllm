# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, replace

from vllm.config import VllmConfig
from vllm.config.attention import HiSparseConfig
from vllm.config.kv_transfer import hisparse_host_pool_gib
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    HiSparseDeviceManager,
    HiSparseHostManager,
    HiSparseHotManager,
)
from vllm.v1.hisparse.runtime import (
    ResolvedHiSparseConfig,
    get_hisparse_host_block_stride,
    use_shared_hisparse_host_pool,
)
from vllm.v1.hisparse.types import ACTIVE_TAIL_PAGES
from vllm.v1.kv_cache_interface import (
    HISPARSE_FOLLOWER_CLASS,
    HISPARSE_LEADER_CLASS,
    AttentionSpec,
    HiSparseHotPageSpec,
    HiSparsePageSpec,
    HiSparseResidencyClass,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheGroupRole,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheTensor,
    ManagerConfig,
    MLAAttentionSpec,
    SparseCacheRole,
    compute_layout_strides,
    hisparse_residency_class,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.kv_offload.cpu.platforms.factory import get_device_runtime
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion

logger = init_logger(__name__)

HISPARSE_HOT_SUFFIX = ".hisparse_hot"
HISPARSE_DEVICE_SUFFIX = ".hisparse_device"
# DeepGEMM reads indexer pages through TMA.
_INDEXER_PAGE_ALIGNMENT = 16


@dataclass(frozen=True, slots=True)
class HiSparseLayout:
    host_group: KVCacheGroup
    device_pool_groups: list[KVCacheGroup]
    host_num_blocks: int
    host_block_stride: int
    shared_host_pool: bool


def _is_sparse_spec(spec: KVCacheSpec) -> bool:
    return isinstance(spec, AttentionSpec) and spec.cache_role is not None


def get_hisparse_layers(
    layer_configs: dict[str, KVCacheLayerConfig],
) -> dict[str, KVCacheLayerConfig]:
    """The sparse attention and indexer layers HiSparse manages."""
    if any(
        isinstance(lc.spec, MLAAttentionSpec) and lc.spec.model_version == "deepseek_v4"
        for lc in layer_configs.values()
    ):
        raise ValueError("HiSparse does not support DeepSeek V4.")
    return {
        name: lc
        for name, lc in layer_configs.items()
        if _is_sparse_spec(lc.spec) and issubclass(lc.manager_cls, FullAttentionManager)
    }


def get_hisparse_kv_cache_groups(
    vllm_config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
) -> list[KVCacheGroup] | None:
    """The groups HiSparse allocates: the host group, then the GPU
    groups sharing one device pool. Derived device/hot specs in
    `layer_configs` (see `resolve_hisparse_specs`) are laid out again
    from the attention specs they belong to."""
    attention_config = getattr(vllm_config, "attention_config", None)
    if attention_config is None or attention_config.hisparse_config is None:
        return None

    sparse_layers = get_hisparse_layers(layer_configs)
    other_specs = {
        name: lc
        for name, lc in layer_configs.items()
        if name not in sparse_layers and not isinstance(lc.spec, HiSparsePageSpec)
    }
    if not sparse_layers:
        return None

    from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

    regular_groups = (
        get_kv_cache_groups(vllm_config, other_specs) if other_specs else []
    )
    return _lay_out_hisparse_groups(vllm_config, sparse_layers, regular_groups)


def _lay_out_hisparse_groups(
    vllm_config: VllmConfig,
    sparse_layers: dict[str, KVCacheLayerConfig],
    regular_groups: list[KVCacheGroup],
) -> list[KVCacheGroup]:
    """Lay out the groups to fill the largest regular page. When a block-outer
    layout's pool block is not whole indexer pages, either the block grows to
    whole pages or the pages spread out to divide the block, whichever takes
    less memory per request. Before the layout is resolved, only the per-layer
    specs are used."""
    from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block

    block_bytes = max((g.page_size_bytes for g in regular_groups), default=0)
    groups = _fill_hisparse_groups(
        vllm_config, sparse_layers, regular_groups, block_bytes
    )
    if not block_bytes or vllm_config.cache_config.kv_cache_layout is None:
        return groups
    if _pool_bytes_per_block(vllm_config, groups) == block_bytes:
        return groups
    other_groups = [
        group for group in groups if group.role is not KVCacheGroupRole.HISPARSE_INDEXER
    ]
    candidates = [
        groups,
        _fill_hisparse_groups(
            vllm_config,
            sparse_layers,
            regular_groups,
            _pool_bytes_per_block(vllm_config, other_groups),
            spread_indexer_pages=True,
        ),
    ]
    return min(
        candidates,
        key=lambda groups: (
            _pool_bytes_per_block(vllm_config, groups)
            * sum(
                group.max_allocated_blocks_per_request(vllm_config)
                for group in groups
                if not group.host_resident
            )
        ),
    )


def get_hisparse_host_pool_bytes(vllm_config: VllmConfig) -> int:
    host_pool_gib = hisparse_host_pool_gib(vllm_config.kv_transfer_config)
    if host_pool_gib is None:
        raise ValueError("HiSparse requires HiSparseConnector with host_pool_gib")
    return int(host_pool_gib * 2**30)


def _partition_hisparse_specs(
    specs: dict[str, KVCacheSpec],
) -> tuple[dict[str, AttentionSpec], dict[str, MLAAttentionSpec]]:
    if not all(_is_sparse_spec(spec) for spec in specs.values()):
        raise ValueError("HiSparse requires sparse attention cache specs.")

    host_specs = {
        name: spec
        for name, spec in specs.items()
        if isinstance(spec, AttentionSpec) and spec.cache_role is SparseCacheRole.SPARSE
    }
    indexer_specs = {
        name: spec
        for name, spec in specs.items()
        if isinstance(spec, MLAAttentionSpec)
        and spec.cache_role is SparseCacheRole.INDEXER
    }
    if not host_specs or not indexer_specs:
        raise ValueError("HiSparse requires sparse attention and indexer cache specs.")
    return host_specs, indexer_specs


def _hisparse_config(vllm_config: VllmConfig) -> HiSparseConfig:
    """The HiSparse config of a vLLM config being laid out; the entry point
    has already rejected a config without one."""
    hisparse_config = vllm_config.attention_config.hisparse_config
    assert hisparse_config is not None
    return hisparse_config


def get_hisparse_page_layer_configs(
    vllm_config: VllmConfig, sparse_layers: dict[str, KVCacheLayerConfig]
) -> dict[str, KVCacheLayerConfig]:
    """The device and hot layers HiSparse derives from its host layers.
    They are per-layer, so they don't depend on the KV cache layout that
    groups them."""
    host_specs, _ = _partition_hisparse_specs(
        {name: lc.spec for name, lc in sparse_layers.items()}
    )
    block_sizes = {spec.block_size for spec in host_specs.values()}
    if len(block_sizes) != 1:
        raise ValueError("HiSparse requires one resolved GPU block size.")
    gpu_block_size = block_sizes.pop()
    config = ResolvedHiSparseConfig.from_vllm_config(
        vllm_config,
        max(
            spec.topk_buffer_width
            if spec.topk_buffer_width is not None
            else vllm_config.model_config.hf_text_config.index_topk
            for spec in host_specs.values()
        ),
        gpu_block_size,
    )
    assert config is not None
    device_manager = HiSparseDeviceManager.config()
    hot_manager = HiSparseHotManager.config(
        blocks_per_request=cdiv(config.device_buffer_size, gpu_block_size)
    )
    tiered = _hisparse_config(vllm_config).role_tiered_offload
    layer_configs: dict[str, KVCacheLayerConfig] = {}
    for name, spec in host_specs.items():
        # The role-tiered layout gives leaders and followers separate blocks
        # so follower pages can be released while leader pages stay on device.
        residency_class: HiSparseResidencyClass = (
            HISPARSE_LEADER_CLASS
            if not tiered or spec.is_index_group_leader
            else HISPARSE_FOLLOWER_CLASS
        )
        layer_configs[f"{name}{HISPARSE_DEVICE_SUFFIX}"] = KVCacheLayerConfig(
            device_manager,
            HiSparsePageSpec(
                block_size=gpu_block_size,
                page_size=spec.page_size_bytes,
                residency_class=residency_class,
            ),
        )
        layer_configs[f"{name}{HISPARSE_HOT_SUFFIX}"] = KVCacheLayerConfig(
            hot_manager,
            HiSparseHotPageSpec(
                block_size=gpu_block_size,
                page_size=spec.page_size_bytes,
                block_stride_alignment=spec.block_stride_alignment,
                residency_class=residency_class,
            ),
        )
    return layer_configs


def _index_group_units(
    host_specs: dict[str, AttentionSpec],
) -> list[list[tuple[str, AttentionSpec]]]:
    """One unit per index group: its leader followed by the layers reusing its
    top-k, in layer order."""
    units: list[list[tuple[str, AttentionSpec]]] = []
    for layer_name, layer_spec in host_specs.items():
        if layer_spec.is_index_group_leader or not units:
            units.append([])
        units[-1].append((layer_name, layer_spec))
    return units


def _units_by_residency_class(
    host_specs: dict[str, AttentionSpec],
) -> list[list[tuple[str, AttentionSpec]]]:
    """Index-group units split by role, leaders first: each leader is its own
    unit, and the followers of one index group stay together in one unit.

    A follower unit resolves as a whole (one top-k, one slot map), so a block
    must hold it entirely; packing followers of several index groups into one
    block would split them over blocks and double their resolver passes.
    Leader and follower layers never share a block, so the two kinds of units
    are packed in separate passes.
    """
    leader_units: list[list[tuple[str, AttentionSpec]]] = []
    follower_units: list[list[tuple[str, AttentionSpec]]] = []
    followers: list[tuple[str, AttentionSpec]] = []
    for layer_name, layer_spec in host_specs.items():
        entry = (layer_name, layer_spec)
        if layer_spec.is_index_group_leader:
            if followers:
                follower_units.append(followers)
                followers = []
            leader_units.append([entry])
        else:
            followers.append(entry)
    if followers:
        follower_units.append(followers)
    return leader_units + follower_units


def _fill_hisparse_groups(
    vllm_config: VllmConfig,
    sparse_layers: dict[str, KVCacheLayerConfig],
    regular_groups: list[KVCacheGroup],
    block_bytes: int,
    spread_indexer_pages: bool = False,
) -> list[KVCacheGroup]:
    host_specs, indexer_specs = _partition_hisparse_specs(
        {name: lc.spec for name, lc in sparse_layers.items()}
    )
    page_layer_configs = get_hisparse_page_layer_configs(vllm_config, sparse_layers)
    if len({spec.block_size for spec in indexer_specs.values()}) != 1:
        raise ValueError("HiSparse requires one indexer block size.")
    indexer_page_bytes = sum(spec.page_size_bytes for spec in indexer_specs.values())
    page_stride = None
    if spread_indexer_pages:
        page_bytes = indexer_page_bytes // len(indexer_specs)
        page_stride = block_bytes // next(
            pages
            for pages in range(block_bytes // page_bytes, 0, -1)
            if block_bytes % (pages * _INDEXER_PAGE_ALIGNMENT) == 0
        )
        indexer_page_bytes = page_stride * len(indexer_specs)
    pages_per_block = max(block_bytes // indexer_page_bytes, 1)
    indexer_group = KVCacheGroup.from_layers(
        {
            name: replace(
                sparse_layers[name],
                spec=replace(
                    spec.copy_with_new_block_size(spec.block_size * pages_per_block),
                    page_size_padded=page_stride and page_stride * pages_per_block,
                    block_stride_alignment=page_stride or spec.block_stride_alignment,
                ),
            )
            for name, spec in indexer_specs.items()
        },
        enable_kv_transfer=True,
        role=KVCacheGroupRole.HISPARSE_INDEXER,
    )

    hot_group_page_limit = max(block_bytes, indexer_group.page_size_bytes)
    tiered = _hisparse_config(vllm_config).role_tiered_offload
    hot_units = (
        _units_by_residency_class(host_specs)
        if tiered
        else _index_group_units(host_specs)
    )
    device_groups: list[KVCacheGroup] = []
    hot_groups: list[KVCacheGroup] = []
    # (leader group, layers) per group packed below.
    packed: list[tuple[bool, int]] = []

    def append_hot_group(layers: list[tuple[str, AttentionSpec]]) -> None:
        page_sizes = {spec.page_size_bytes for _, spec in layers}
        if len(page_sizes) != 1:
            raise ValueError(
                "HiSparse hot-cache groups require one page size, got "
                f"{sorted(page_sizes)}."
            )
        alignments = {spec.block_stride_alignment for _, spec in layers}
        if len(alignments) != 1:
            raise ValueError(
                "HiSparse hot-cache groups require one block stride alignment, "
                f"got {alignments}."
            )
        packed.append((layers[0][1].is_index_group_leader, len(layers)))
        for suffix, groups in (
            (HISPARSE_DEVICE_SUFFIX, device_groups),
            (HISPARSE_HOT_SUFFIX, hot_groups),
        ):
            groups.append(
                KVCacheGroup.from_layers(
                    {
                        f"{name}{suffix}": page_layer_configs[f"{name}{suffix}"]
                        for name, _ in layers
                    },
                    enable_kv_transfer=False,
                )
            )

    current: list[tuple[str, AttentionSpec]] = []
    current_page = 0
    current_leader: bool | None = None
    for unit in hot_units:
        unit_page = sum(spec.page_size_bytes for _, spec in unit)
        is_leader = unit[0][1].is_index_group_leader
        if current and (
            current_page + unit_page > hot_group_page_limit
            or is_leader != current_leader
        ):
            append_hot_group(current)
            current = []
            current_page = 0
        current.extend(unit)
        current_page += unit_page
        current_leader = is_leader
    if current:
        append_hot_group(current)
    if tiered:
        logger.info_once(
            "HiSparse role-tiered layout: %d leader layers in %d groups, "
            "%d follower layers in %d groups.",
            sum(n for leader, n in packed if leader),
            sum(leader for leader, _ in packed),
            sum(n for leader, n in packed if not leader),
            sum(not leader for leader, _ in packed),
        )

    host_group = KVCacheGroup.from_layers(
        {
            name: replace(
                sparse_layers[name],
                manager_config=ManagerConfig(
                    HiSparseHostManager, sparse_layers[name].manager_config.params
                ),
            )
            for name in host_specs
        },
        host_resident=True,
        enable_kv_transfer=True,
    )
    return [
        host_group,
        indexer_group,
        *device_groups,
        *hot_groups,
        *regular_groups,
    ]


def create_hisparse_layout(
    vllm_config: VllmConfig,
    groups: list[KVCacheGroup],
    host_budget: int,
) -> HiSparseLayout:
    """Size the host pool for groups laid out by `get_hisparse_kv_cache_groups`."""
    (host_group,) = [group for group in groups if group.host_resident]
    gqa_host_specs = [
        spec
        for spec in host_group.kv_cache_specs.values()
        if not isinstance(spec, MLAAttentionSpec)
    ]
    shared_host_pool = not gqa_host_specs and use_shared_hisparse_host_pool(vllm_config)
    host_block_stride = get_hisparse_host_block_stride(
        host_group.page_size_bytes,
        use_shared_host_pool=shared_host_pool,
    )
    logical_block_bytes = host_block_stride
    if gqa_host_specs:
        total_num_kv_heads = vllm_config.model_config.get_total_num_kv_heads()
        logical_block_bytes = sum(
            spec.num_states * total_num_kv_heads * spec.state_content_size_bytes
            for spec in gqa_host_specs
        )
    gpu_block_size = host_group.block_size
    # A vLLM-managed indexer offload tier holds the same tokens as the host
    # pool, so the budget is split in proportion to their per-token sizes,
    # counting each copy the tier keeps per copy of the host pool.
    indexer_chunk_bytes = indexer_block_size = 0
    indexer_copies = host_pool_copies = 1
    hisparse_config = vllm_config.attention_config.hisparse_config
    assert hisparse_config is not None
    if (
        hisparse_config.auto_total_host_mem_gib is not None
        and vllm_config.kv_transfer_config is not None
        and vllm_config.kv_transfer_config.has_connector("OffloadingConnector")
    ):
        from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
            use_replicated_offload_layout,
        )
        from vllm.v1.core.kv_cache_planning import kv_cache_groups_tp_replicas

        (indexer_group,) = [
            group for group in groups if group.role is KVCacheGroupRole.HISPARSE_INDEXER
        ]
        indexer_block_size = indexer_group.block_size
        indexer_chunk_bytes = round_up(
            indexer_group.page_size_bytes, SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT
        )
        parallel = vllm_config.parallel_config
        num_hosts = parallel.world_size // parallel.local_world_size
        indexer_replicated = get_device_runtime().capabilities.shared_region and (
            use_replicated_offload_layout(
                vllm_config,
                kv_cache_groups_tp_replicas(
                    [indexer_group],
                    parallel.tensor_parallel_size,
                    parallel.decode_context_parallel_size,
                ),
            )
        )
        indexer_copies = num_hosts if indexer_replicated else parallel.world_size
        if not gqa_host_specs:
            host_pool_copies = num_hosts if shared_host_pool else parallel.world_size
        logical_block_bytes += cdiv(
            indexer_chunk_bytes * gpu_block_size * indexer_copies,
            indexer_block_size * host_pool_copies,
        )
    host_num_blocks = host_budget // logical_block_bytes
    indexer_offload_bytes = (
        cdiv(host_num_blocks * gpu_block_size, indexer_block_size)
        * indexer_chunk_bytes
        * indexer_copies
        // host_pool_copies
        if indexer_block_size
        else 0
    )
    if host_num_blocks <= 0:
        raise ValueError("HiSparse has no allocatable host blocks.")
    # Every computed page needs a host block, so one request at max_model_len
    # must fit alongside the pool's null block and a copy-on-write tail.
    min_host_blocks = cdiv(vllm_config.model_config.max_model_len, gpu_block_size) + 2
    if host_num_blocks < min_host_blocks:
        raise ValueError(
            f"HiSparse host pool holds {host_num_blocks * gpu_block_size} tokens "
            f"but max_model_len needs {min_host_blocks * gpu_block_size}; "
            f"increase host_pool_gib to at least "
            f"{cdiv(min_host_blocks * logical_block_bytes * 100, GiB_bytes) / 100:.2f}."
        )
    logger.info_once(
        "HiSparse host pool: %.2f GiB per replica holds %d tokens; pinning "
        "%.2f GiB %s%s.",
        host_budget / GiB_bytes,
        host_num_blocks * gpu_block_size,
        host_num_blocks * host_block_stride / GiB_bytes,
        "per replica, shared by its TP ranks" if shared_host_pool else "per rank",
        f" and {indexer_offload_bytes / GiB_bytes:.2f} GiB for the indexer offload tier"
        if indexer_offload_bytes
        else "",
    )

    return HiSparseLayout(
        host_group=host_group,
        device_pool_groups=[group for group in groups if not group.host_resident],
        host_num_blocks=host_num_blocks,
        host_block_stride=host_block_stride,
        shared_host_pool=shared_host_pool,
    )


def _build_hisparse_kv_cache_tensors(
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int,
    size: int,
    layout: KVCacheLayout,
    bytes_per_block: int,
    *,
    host_resident: bool = False,
) -> list[KVCacheTensor]:
    from vllm.v1.core.kv_cache_planning import _group_layers_by_spec

    interleaved_block_stride = bytes_per_block if layout.is_block_outermost else None
    tensors: list[KVCacheTensor] = []
    for group in kv_cache_groups:
        byte_offset = 0
        for spec, layer_names in _group_layers_by_spec(group).items():
            if isinstance(spec, HiSparsePageSpec):
                if not layout.is_block_outermost:
                    raise ValueError("HiSparse requires a block-outermost KV layout.")
                layer_stride = spec.page_size_bytes
                block_stride = bytes_per_block
            else:
                layer_stride, block_stride, _, _, _ = compute_layout_strides(
                    spec,
                    num_blocks,
                    len(layer_names),
                    layout,
                    fixed_strides=(None, interleaved_block_stride, None, None, None),
                )
            offset = (
                byte_offset
                * max(layer_stride, spec.page_size_bytes)
                // spec.page_size_bytes
            )
            tensors.append(
                KVCacheTensor(
                    size=size,
                    layers=layer_names,
                    layer_stride=layer_stride,
                    block_stride=block_stride,
                    offset=offset,
                    host_resident=host_resident,
                )
            )
            byte_offset += len(layer_names) * spec.page_size_bytes
    return tensors


def get_hisparse_kv_cache_config(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
    num_blocks: int,
    host_budget: int,
) -> KVCacheConfig:
    from vllm.v1.core.kv_cache_planning import (
        _get_kv_cache_bytes_per_block,
        validate_kv_cache_layout,
    )

    hisparse_layout = create_hisparse_layout(vllm_config, kv_cache_groups, host_budget)
    device_pool_groups = hisparse_layout.device_pool_groups
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    validate_kv_cache_layout(layout, device_pool_groups)
    bytes_per_block = _get_kv_cache_bytes_per_block(device_pool_groups, layout)
    size = bytes_per_block * num_blocks
    kv_cache_tensors = _build_hisparse_kv_cache_tensors(
        device_pool_groups, num_blocks, size, layout, bytes_per_block
    )

    host_groups = [hisparse_layout.host_group]
    host_layout = KVCacheLayout.LBNHC
    validate_kv_cache_layout(host_layout, host_groups)
    host_bytes_per_block = _get_kv_cache_bytes_per_block(host_groups, host_layout)
    host_size = host_bytes_per_block * hisparse_layout.host_num_blocks
    kv_cache_tensors[:0] = _build_hisparse_kv_cache_tensors(
        host_groups,
        hisparse_layout.host_num_blocks,
        host_size,
        host_layout,
        host_bytes_per_block,
        host_resident=True,
    )
    logger.info_once(
        "HiSparse HMA: %.1f GiB host pool (%d blocks), %.1f GiB shared "
        "GPU indexer/device/hot pool (%d blocks).",
        host_size / 2**30,
        hisparse_layout.host_num_blocks,
        size / 2**30,
        num_blocks,
    )
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=kv_cache_tensors,
        kv_cache_groups=[*host_groups, *device_pool_groups],
        hisparse_host_num_blocks=hisparse_layout.host_num_blocks,
        hisparse_host_block_stride=hisparse_layout.host_block_stride,
        hisparse_shared_host_pool=hisparse_layout.shared_host_pool,
        prefix_cache_retention_interval=(
            vllm_config.cache_config.prefix_cache_retention_interval
        ),
    )


def get_hisparse_steady_state_concurrency(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> float:
    """Max concurrency at max_model_len once running requests read from host.

    A request reading from host pins only its active tail of each device
    group, but admitting one still takes its full in-flight window, so the
    bound is all-but-one requests at steady state plus one being admitted.
    """
    admission_blocks = 0
    steady_blocks = 0
    host_blocks = 0
    for group in kv_cache_config.kv_cache_groups:
        required = group.max_allocated_blocks_per_request(vllm_config)
        if group.host_resident:
            host_blocks += required
            continue
        admission_blocks += required
        if issubclass(group.manager_cls, HiSparseDeviceManager):
            required = min(required, ACTIVE_TAIL_PAGES)
        steady_blocks += required
    assert kv_cache_config.hisparse_host_num_blocks is not None
    num_blocks = kv_cache_config.num_blocks
    if num_blocks < admission_blocks:
        gpu_concurrency = num_blocks / admission_blocks
    else:
        gpu_concurrency = 1 + (num_blocks - admission_blocks) / steady_blocks
    return min(gpu_concurrency, kv_cache_config.hisparse_host_num_blocks / host_blocks)


def get_hisparse_role_tiered_concurrency(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> float | None:
    """Max concurrency at max_model_len with follower pages released and
    leader pages on device, or None when the layout has no follower groups.

    Same accounting as the steady state, except that follower device groups
    pin only their active tail while leader device groups keep every page
    and leader hot buffers are not allocated.
    """
    admission_blocks = 0
    steady_blocks = 0
    host_blocks = 0
    has_followers = False
    for group in kv_cache_config.kv_cache_groups:
        required = group.max_allocated_blocks_per_request(vllm_config)
        if group.host_resident:
            host_blocks += required
            continue
        admission_blocks += required
        # Indexer groups (a backend may give them their own spec) hold no
        # role-classified pages.
        residency_class = (
            hisparse_residency_class(group)
            if issubclass(
                group.manager_cls, (HiSparseDeviceManager, HiSparseHotManager)
            )
            else HISPARSE_LEADER_CLASS
        )
        if issubclass(group.manager_cls, HiSparseDeviceManager):
            if residency_class == HISPARSE_FOLLOWER_CLASS:
                has_followers = True
                required = min(required, ACTIVE_TAIL_PAGES)
        elif residency_class == HISPARSE_LEADER_CLASS:
            required = 0
        steady_blocks += required
    if not has_followers:
        return None
    assert kv_cache_config.hisparse_host_num_blocks is not None
    num_blocks = kv_cache_config.num_blocks
    if num_blocks < admission_blocks:
        gpu_concurrency = num_blocks / admission_blocks
    else:
        gpu_concurrency = 1 + (num_blocks - admission_blocks) / steady_blocks
    return min(gpu_concurrency, kv_cache_config.hisparse_host_num_blocks / host_blocks)
