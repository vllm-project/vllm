# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, replace
from math import lcm

from vllm.config import VllmConfig
from vllm.config.kv_transfer import hisparse_host_pool_gib
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    HiSparseDeviceManager,
    HiSparseHostManager,
    HiSparseHotManager,
    HiSparseIndexerManager,
)
from vllm.v1.hisparse.runtime import (
    ResolvedHiSparseConfig,
    get_hisparse_host_block_stride,
    use_shared_hisparse_host_pool,
)
from vllm.v1.hisparse.types import ACTIVE_TAIL_PAGES
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiSparseHotPageSpec,
    HiSparsePageSpec,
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
    layer_configs: dict[str, KVCacheLayerConfig] = {}
    previous_page = None
    for name, spec in host_specs.items():
        hot = HiSparseHotPageSpec(
            block_size=gpu_block_size,
            page_size=spec.page_size_bytes,
            block_stride_alignment=spec.block_stride_alignment,
        )
        page = replace(hot, block_stride_alignment=hot.get_block_stride_alignment())
        if not spec.is_index_group_leader and previous_page not in (None, page):
            raise ValueError("HiSparse layers sharing row indices need matching pages.")
        previous_page = page
        # Promotion reinterprets the device block through the hot layer's view.
        layer_configs[f"{name}{HISPARSE_DEVICE_SUFFIX}"] = KVCacheLayerConfig(
            device_manager, page
        )
        layer_configs[f"{name}{HISPARSE_HOT_SUFFIX}"] = KVCacheLayerConfig(
            hot_manager, page
        )
    return layer_configs


def get_hisparse_kv_cache_groups(
    vllm_config: VllmConfig, layer_configs: dict[str, KVCacheLayerConfig]
) -> list[KVCacheGroup] | None:
    """Build the host and device groups from the original attention layers."""
    attention_config = getattr(vllm_config, "attention_config", None)
    if attention_config is None or attention_config.hisparse_config is None:
        return None
    if not (sparse_layers := get_hisparse_layers(layer_configs)):
        return None

    host_specs, indexer_specs = _partition_hisparse_specs(
        {name: lc.spec for name, lc in sparse_layers.items()}
    )
    page_layer_configs = get_hisparse_page_layer_configs(vllm_config, sparse_layers)
    if len({spec.block_size for spec in indexer_specs.values()}) != 1:
        raise ValueError("HiSparse requires one indexer block size.")
    from vllm.v1.core.kv_cache_planning import bucket_kv_cache_layers

    device_layers = {
        name: replace(
            sparse_layers[name],
            manager_config=ManagerConfig(
                HiSparseIndexerManager, sparse_layers[name].manager_config.params
            ),
            spec=replace(
                spec,
                block_stride_alignment=lcm(
                    spec.get_block_stride_alignment(), _INDEXER_PAGE_ALIGNMENT
                ),
            ),
        )
        for name, spec in indexer_specs.items()
    }
    device_layers.update(page_layer_configs)
    device_layers.update(
        (name, lc)
        for name, lc in layer_configs.items()
        if name not in sparse_layers and not isinstance(lc.spec, HiSparsePageSpec)
    )
    device_pool_groups = []
    for bucket in bucket_kv_cache_layers(device_layers):
        group = KVCacheGroup.from_layers(bucket)
        if group.manager_cls is HiSparseIndexerManager:
            group.role = KVCacheGroupRole.HISPARSE_INDEXER
        elif group.manager_cls in (HiSparseDeviceManager, HiSparseHotManager):
            group.enable_kv_transfer = False
        device_pool_groups.append(group)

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
    return [host_group, *device_pool_groups]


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
    bytes_per_slab: int,
    *,
    host_resident: bool = False,
) -> list[KVCacheTensor]:
    from vllm.v1.core.kv_cache_planning import _group_layers_by_spec

    tensors: list[KVCacheTensor] = []
    for group in kv_cache_groups:
        byte_offset = 0
        interleaved_block_stride = (
            bytes_per_slab // group.blocks_per_slab
            if layout.is_block_outermost
            else None
        )
        for spec, layer_names in _group_layers_by_spec(group).items():
            if isinstance(spec, HiSparsePageSpec):
                if interleaved_block_stride is None:
                    raise ValueError("HiSparse requires a block-outermost KV layout.")
                layer_stride = spec.page_size_bytes
                block_stride = interleaved_block_stride
            else:
                layer_stride, block_stride, _, _, _ = compute_layout_strides(
                    spec,
                    num_blocks * group.blocks_per_slab,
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
                    blocks_per_slab=group.blocks_per_slab,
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
        _get_kv_cache_bytes_per_slab,
        validate_kv_cache_layout,
    )

    hisparse_layout = create_hisparse_layout(vllm_config, kv_cache_groups, host_budget)
    device_pool_groups = hisparse_layout.device_pool_groups
    layout = vllm_config.cache_config.get_resolved_kv_cache_layout()
    validate_kv_cache_layout(layout, device_pool_groups)
    bytes_per_slab = _get_kv_cache_bytes_per_slab(device_pool_groups, layout)
    size = bytes_per_slab * num_blocks
    kv_cache_tensors = _build_hisparse_kv_cache_tensors(
        device_pool_groups, num_blocks, size, layout, bytes_per_slab
    )

    host_groups = [hisparse_layout.host_group]
    host_layout = KVCacheLayout.LBNHC
    validate_kv_cache_layout(host_layout, host_groups)
    host_bytes_per_slab = _get_kv_cache_bytes_per_slab(host_groups, host_layout)
    host_size = host_bytes_per_slab * hisparse_layout.host_num_blocks
    kv_cache_tensors[:0] = _build_hisparse_kv_cache_tensors(
        host_groups,
        hisparse_layout.host_num_blocks,
        host_size,
        host_layout,
        host_bytes_per_slab,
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
        slab_sharing_preference=vllm_config.cache_config.slab_sharing_preference,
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
        required = cdiv(
            group.max_allocated_blocks_per_request(vllm_config), group.blocks_per_slab
        )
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
