# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side wiring of HiSparse caches to attention layers."""

from collections import defaultdict
from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import replace
from math import gcd, lcm
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.abstract import (
    get_mamba_prefill_checkpoint_alignment,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    HiSparseDeviceManager,
    HiSparseHotManager,
)
from vllm.v1.hisparse.backend import get_hisparse_backend
from vllm.v1.hisparse.layout import (
    HISPARSE_DEVICE_SUFFIX,
    HISPARSE_HOT_SUFFIX,
    get_hisparse_layers,
    get_hisparse_page_layer_configs,
)
from vllm.v1.hisparse.runtime import (
    HiSparseCacheHandle,
    HiSparseHostPool,
    drop_hisparse_host_pool,
    get_hisparse_host_pool,
    initialize_hisparse_runtime_buffers,
    release_pinned_state,
)
from vllm.v1.hisparse.shared_pool import HiSparseSharedLRUPool
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheTensor,
    KVCacheViews,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    create_kv_cache_views,
)
from vllm.v1.worker.utils import allocate_kv_cache, select_common_block_size

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.v1.attention.backend import AttentionBackend
    from vllm.v1.worker.gpu.block_table import BlockTables


def resolve_hisparse_specs(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
    attn_layers: Mapping[str, "AttentionLayerBase"],
) -> dict[str, KVCacheLayerConfig]:
    """Resolve sparse and indexer block sizes, derive device and hot
    caches, and fit prefix-caching Mamba blocks to the resulting attention blocks."""
    sparse_layers = get_hisparse_layers(layer_configs)
    if not sparse_layers:
        return layer_configs
    block_sizes = {lc.spec.block_size for lc in sparse_layers.values()}
    if len(block_sizes) != 1:
        raise ValueError("HiSparse requires one scheduler block size.")
    backends = [attn_layers[name].get_attn_backend() for name in sparse_layers]
    specs = [lc.spec for lc in sparse_layers.values()]
    try:
        block_size = select_common_block_size(block_sizes.pop(), backends, specs)
    except ValueError as error:
        raise ValueError(
            "HiSparse requires a GPU block size supported by every sparse "
            f"attention and indexer backend: {error}"
        ) from error
    indexer_specs = {
        name: lc.spec
        for name, lc in sparse_layers.items()
        if isinstance(lc.spec, MLAAttentionSpec)
        and lc.spec.cache_role is SparseCacheRole.INDEXER
    }
    indexer_block_size = _largest_exact_kernel_block_size(
        block_size,
        [attn_layers[name].get_attn_backend() for name in indexer_specs],
        list(indexer_specs.values()),
    )
    sparse_layers = {
        name: replace(
            lc,
            spec=lc.spec.copy_with_new_block_size(
                indexer_block_size if name in indexer_specs else block_size
            ),
        )
        for name, lc in sparse_layers.items()
    }
    page_layer_configs = get_hisparse_page_layer_configs(vllm_config, sparse_layers)
    return fit_mamba_blocks_to_attention(
        vllm_config, layer_configs | sparse_layers | page_layer_configs, attn_layers
    )


def _largest_exact_kernel_block_size(
    block_size: int,
    backends: list[type["AttentionBackend"]],
    specs: list[MLAAttentionSpec],
) -> int:
    """Largest exact kernel page all backends accept, as a multiple of block_size."""
    sizes: set[int] | None = None
    for backend, spec in zip(backends, specs, strict=True):
        exact = {
            size
            for size in backend.get_supported_kernel_block_sizes(spec)
            if isinstance(size, int)
        }
        sizes = exact if sizes is None else sizes & exact
    return max(
        (size for size in sizes or () if size % block_size == 0), default=block_size
    )


def fit_mamba_blocks_to_attention(
    vllm_config: VllmConfig,
    layer_configs: dict[str, KVCacheLayerConfig],
    layers: Mapping[str, "AttentionLayerBase"],
) -> dict[str, KVCacheLayerConfig]:
    """Shrink prefix-caching Mamba blocks that would grow the scheduler block.

    Mamba blocks start at `cache_config.block_size`, which resized attention
    specs may no longer use. Rebuilds the Mamba specs at the largest size up to
    it that divides the attention blocks' lcm.
    """
    if not any(isinstance(lc.spec, MambaSpec) for lc in layer_configs.values()):
        return layer_configs
    cache_config = vllm_config.cache_config
    if not cache_config.enable_prefix_caching:
        return layer_configs
    attn_block_sizes = [
        lc.spec.block_size
        for lc in layer_configs.values()
        if not isinstance(lc.spec, MambaSpec)
        and lc.manager_cls.prefix_cacheable(lc.manager_config)
    ]
    if not attn_block_sizes:
        return layer_configs
    scheduler_block_size = lcm(*attn_block_sizes)
    step = lcm(
        gcd(*attn_block_sizes),
        get_mamba_prefill_checkpoint_alignment(vllm_config) or 1,
    )
    block_size = max(
        (
            size
            for size in range(
                step, min(cache_config.block_size, scheduler_block_size) + 1, step
            )
            if scheduler_block_size % size == 0
        ),
        default=cache_config.mamba_block_size,
    )
    if block_size == cache_config.mamba_block_size:
        return layer_configs
    cache_config.mamba_block_size = block_size
    resized = dict(layer_configs)
    for name, lc in layer_configs.items():
        if isinstance(lc.spec, MambaSpec):
            new_config = layers[name].get_kv_cache_config(vllm_config)
            assert new_config is not None and isinstance(new_config.spec, MambaSpec)
            resized[name] = replace(new_config, is_draft=lc.is_draft)
    return resized


def allocate_hisparse_kv_caches(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    layout: KVCacheLayout,
    kernel_block_sizes: list[int],
    host_pool: HiSparseHostPool,
    allocate: Callable[[int], torch.Tensor] | None = None,
) -> KVCacheViews:
    """Allocate the host pool separately from the shared device backing."""
    device_config = copy(kv_cache_config)
    device_config.kv_cache_tensors = [
        tensor
        for tensor in kv_cache_config.kv_cache_tensors
        if not tensor.host_resident
    ]
    kv_caches = allocate_kv_cache(
        device_config, device, layout, kernel_block_sizes, allocate=allocate
    )
    host_tensors = [
        tensor for tensor in kv_cache_config.kv_cache_tensors if tensor.host_resident
    ]
    (host_size,) = {tensor.size for tensor in host_tensors}
    backing = host_pool.allocate(host_size)
    (host_group_id,) = kv_cache_config.host_group_ids
    host_specs = kv_cache_config.kv_cache_groups[host_group_id].kv_cache_specs
    for tensor in host_tensors:
        spec = host_specs[tensor.layers[0]]
        views = create_kv_cache_views(
            backing,
            spec,
            kv_cache_config.num_blocks_of(tensor),
            layout,
            tensor,
            kernel_block_size=kernel_block_sizes[host_group_id],
        )
        kv_caches.update(zip(tensor.layers, views))
    (device_base,) = kv_caches.memory.base_tensors
    (device_reg,) = kv_caches.memory.registration_tensors
    assert host_pool.registered is not None
    kv_caches.memory = replace(
        kv_caches.memory,
        base_tensors=(device_base, backing),
        registration_tensors=(device_reg, (host_pool.registered,)),
        segments=kv_cache_config.segments(layout),
        layer_spans=kv_cache_config.layer_spans(layout),
    )
    return kv_caches


def _collect_shared_pool_plan(
    vllm_config: VllmConfig,
    kv_cache_config: KVCacheConfig,
    forward_context: dict[str, Any],
) -> tuple[int, int, int, int] | None:
    """Return `(shared_hot_bytes, num_slots, max_batch_keys, unit_bytes)` when
    `hisparse_config.shared_hot_pool` is enabled, else None."""
    hisparse_cfg = vllm_config.attention_config.hisparse_config
    if hisparse_cfg is None or not hisparse_cfg.shared_hot_pool:
        return None
    kv_sharing_readers = get_kv_sharing_readers(forward_context)
    reader_handles = {
        h for readers in kv_sharing_readers.values() for h in readers
    }
    runtimes = []
    for group in kv_cache_config.kv_cache_groups:
        if not issubclass(group.manager_cls, HiSparseHotManager):
            continue
        for cache_name in group.layer_names:
            layer_name = cache_name[: -len(HISPARSE_HOT_SUFFIX)]
            handle = _get_hisparse_cache(forward_context, layer_name)
            if handle not in reader_handles:
                runtimes.append(handle.runtime)
    if not runtimes:
        return None
    first = runtimes[0]
    unit_bytes = first.rows_per_unit * first.row_width * first.kv_dtype.itemsize
    for rt in runtimes[1:]:
        rt_ub = rt.rows_per_unit * rt.row_width * rt.kv_dtype.itemsize
        if rt_ub != unit_bytes or rt.rows_per_unit != first.rows_per_unit:
            raise ValueError(
                "HiSparse shared_hot_pool requires all sparse layers to share "
                "one residency unit size and byte width."
            )
    max_batch_keys = max(
        rt.max_swap_rows * rt.index_group.shared_topk.physical_topk_indices.shape[1]
        for rt in runtimes
    )
    if hisparse_cfg.shared_hot_pool_gib is not None:
        desired_slots = int(hisparse_cfg.shared_hot_pool_gib * (2**30)) // unit_bytes
    else:
        desired_slots = sum(rt.max_num_reqs * rt.hot_buffer_stride for rt in runtimes)
    num_slots = max(desired_slots, max_batch_keys)
    return num_slots * unit_bytes, num_slots, max_batch_keys, unit_bytes


def init_hisparse_kv_cache(
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    kernel_block_sizes: list[int],
    vllm_config: VllmConfig,
    forward_context: dict[str, Any],
    block_tables: "BlockTables",
    allocate: Callable[[int], torch.Tensor] | None = None,
) -> KVCacheViews:
    """Allocate and bind HiSparse caches within the caller's allocation context."""
    backend = get_hisparse_backend()
    backend.validate_kv_cache_config(kv_cache_config)
    host_pool = get_hisparse_host_pool(vllm_config, kv_cache_config)
    shared_plan = _collect_shared_pool_plan(
        vllm_config, kv_cache_config, forward_context
    )
    shared_backing_box: list[tuple[torch.Tensor, int]] = []
    effective_allocate = allocate
    if shared_plan is not None:
        shared_hot_bytes, _, _, unit_bytes = shared_plan
        base_alloc = allocate or (
            lambda size: torch.empty(size, dtype=torch.uint8, device=device)
        )
        align = max(unit_bytes, 4096)

        def _alloc_with_shared_hot(size: int) -> torch.Tensor:
            shared_offset = ((size + align - 1) // align) * align
            full_buf = base_alloc(shared_offset + shared_hot_bytes)
            shared_backing_box.append((full_buf, shared_offset))
            return full_buf[:size]

        effective_allocate = _alloc_with_shared_hot
    try:
        kv_caches = allocate_hisparse_kv_caches(
            kv_cache_config,
            device,
            vllm_config.cache_config.get_resolved_kv_cache_layout(),
            kernel_block_sizes,
            host_pool,
            allocate=effective_allocate,
        )
        if shared_backing_box:
            full_buf, _ = shared_backing_box[0]
            _, host_backing = kv_caches.memory.base_tensors
            kv_caches.memory = replace(
                kv_caches.memory, base_tensors=(full_buf, host_backing)
            )
        backend.prepare_kv_cache_views(kv_cache_config, kv_caches, forward_context)
        cache_handles = bind_hisparse_kv_caches(
            forward_context=forward_context,
            kv_cache_config=kv_cache_config,
            kv_caches=kv_caches,
            block_tables=block_tables,
            host_pool=host_pool,
            shared_hot_backing=shared_backing_box[0] if shared_backing_box else None,
            shared_plan=shared_plan,
            vllm_config=vllm_config,
        )
        initialize_hisparse_runtime_buffers(
            cache_handles,
            max_num_reqs=vllm_config.scheduler_config.max_num_seqs,
        )
        return kv_caches
    except Exception:
        release_pinned_state(
            host_pool.pinned, host_pool.shared_region, abort_startup=True
        )
        unbind_hisparse_caches(forward_context)
        drop_hisparse_host_pool(vllm_config)
        raise


def _get_hisparse_cache(
    forward_context: dict[str, Any], layer_name: str
) -> HiSparseCacheHandle:
    attention_layer = forward_context[layer_name]
    hisparse_cache = attention_layer.hisparse_cache
    assert hisparse_cache is not None
    return hisparse_cache


def get_kv_sharing_readers(
    forward_context: dict[str, Any],
) -> defaultdict[str, list[HiSparseCacheHandle]]:
    """Cross-layer KV-sharing layers by target: they own no cache, so HiSparse
    binds them to their target's device, hot and host buffers."""
    readers: defaultdict[str, list[HiSparseCacheHandle]] = defaultdict(list)
    for layer in forward_context.values():
        target = getattr(layer, "kv_sharing_target_layer_name", None)
        cache = getattr(layer, "hisparse_cache", None)
        if target is not None and cache is not None:
            readers[target].append(cache)
    return readers


def unbind_hisparse_caches(forward_context: dict[str, Any]) -> None:
    """Detach HiSparse cache bindings without unregistering the host pool."""
    closed_pools: set[int] = set()
    for layer in forward_context.values():
        if (cache := getattr(layer, "hisparse_cache", None)) is not None:
            pool = getattr(cache.runtime, "shared_pool", None)
            if pool is not None and id(pool) not in closed_pools:
                pool.close()
                closed_pools.add(id(pool))
            cache.unbind_cache()


def _tensor_placements(
    kv_cache_config: KVCacheConfig,
) -> dict[str, tuple[KVCacheTensor, int]]:
    """Each cache's tensor placement and byte offset."""
    return {
        name: (
            tensor_config,
            tensor_config.offset + layer_index * tensor_config.layer_stride,
        )
        for tensor_config in kv_cache_config.kv_cache_tensors
        for layer_index, name in enumerate(tensor_config.layers)
    }


def bind_hisparse_kv_caches(
    *,
    forward_context: dict[str, Any],
    kv_cache_config: KVCacheConfig,
    kv_caches: dict[str, torch.Tensor],
    block_tables: "BlockTables",
    host_pool: HiSparseHostPool,
    shared_hot_backing: tuple[torch.Tensor, int] | None = None,
    shared_plan: tuple[int, int, int, int] | None = None,
    vllm_config: VllmConfig | None = None,
) -> list[HiSparseCacheHandle]:
    """Bind existing cache storage and block tables; return the bound handles."""
    assert host_pool.registered is not None
    (host_group_id,) = kv_cache_config.host_group_ids
    host_specs = kv_cache_config.kv_cache_groups[host_group_id].kv_cache_specs
    kv_sharing_readers = get_kv_sharing_readers(forward_context)
    tensor_configs = _tensor_placements(kv_cache_config)
    device_groups = [
        (group_id, group)
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
        if issubclass(group.manager_cls, HiSparseDeviceManager)
    ]
    residency: torch.Tensor | None = None
    if device_groups:
        table_shapes = {
            block_tables.input_block_tables[group_id].shape
            for group_id, _ in device_groups
        }
        assert len(table_shapes) == 1
        max_num_reqs, max_num_pages = table_shapes.pop()
        residency = torch.zeros(
            (len(device_groups), max_num_reqs, max_num_pages),
            dtype=torch.int32,
            device=block_tables.input_block_tables[device_groups[0][0]].device,
        )
    for device_group_index, (group_id, group) in enumerate(device_groups):
        assert residency is not None
        for cache_name in group.layer_names:
            assert cache_name.endswith(HISPARSE_DEVICE_SUFFIX)
            layer_name = cache_name[: -len(HISPARSE_DEVICE_SUFFIX)]
            tensor_config, byte_offset = tensor_configs[cache_name]
            assert not tensor_config.host_resident
            cache_handle = _get_hisparse_cache(forward_context, layer_name)
            for handle in (cache_handle, *kv_sharing_readers[layer_name]):
                handle.bind_cache(
                    kv_caches[cache_name],
                    byte_offset=byte_offset,
                    block_stride=tensor_config.block_stride,
                    num_blocks=kv_cache_config.num_blocks,
                    block_size=group.block_size,
                    block_table=residency[device_group_index],
                    slot_mapping=block_tables.slot_mappings[group_id],
                )
                handle.residency = residency
                handle.runtime.device_group_index = device_group_index
            assert cache_handle.view is not None
            kv_caches[cache_name] = cache_handle.view.cache

    hot_backing: torch.Tensor | None = None
    cache_handles: list[HiSparseCacheHandle] = []
    for group_id, group in enumerate(kv_cache_config.kv_cache_groups):
        if not issubclass(group.manager_cls, HiSparseHotManager):
            continue
        for cache_name in group.layer_names:
            assert cache_name.endswith(HISPARSE_HOT_SUFFIX)
            raw_tensor = kv_caches[cache_name]
            if hot_backing is None:
                hot_backing = raw_tensor
            elif hot_backing.untyped_storage().data_ptr() != (
                raw_tensor.untyped_storage().data_ptr()
            ):
                raise RuntimeError("HiSparse hot tensors must share one GPU backing.")
            layer_name = cache_name[: -len(HISPARSE_HOT_SUFFIX)]
            cache_handle = _get_hisparse_cache(forward_context, layer_name)
            tensor_config, byte_offset = tensor_configs[cache_name]
            assert not tensor_config.host_resident
            readers = kv_sharing_readers[layer_name]
            for handle in (cache_handle, *readers):
                handle.runtime.bind_hot_cache(
                    raw_tensor,
                    byte_offset=byte_offset,
                    block_stride=tensor_config.block_stride,
                    num_blocks=kv_cache_config.num_blocks,
                    block_size=group.block_size,
                    block_table=block_tables.input_block_tables[group_id],
                    owner=None if handle is cache_handle else cache_handle.runtime,
                )
            device_view = cache_handle.view
            hot = cache_handle.runtime.hot
            assert device_view is not None
            if (
                device_view.cache.untyped_storage().data_ptr()
                != hot.cache.untyped_storage().data_ptr()
                or device_view.cache.data_ptr() != hot.cache.data_ptr()
                or device_view.cache.stride() != hot.cache.stride()
            ):
                raise RuntimeError("HiSparse device and hot layouts must match.")
            host_cache = kv_caches[layer_name]
            assert host_cache.untyped_storage().data_ptr() == (
                host_pool.registered.untyped_storage().data_ptr()
            )
            if not isinstance(host_specs[layer_name], MLAAttentionSpec):
                token_rows = host_cache.transpose(1, 2)
                try:
                    host_cache = token_rows.view(*token_rows.shape[:2], -1)
                except RuntimeError as error:
                    raise ValueError(
                        "HiSparse sparse GQA requires unpadded, "
                        "contiguous token rows in the host KV cache."
                    ) from error
            for handle in (cache_handle, *readers):
                handle.draft_layer = forward_context[layer_name].is_draft_layer
                handle.runtime.host_pool = host_pool
                handle.runtime.bind_host_cache(
                    host_cache,
                    registered_host_pool=host_pool.registered,
                )
            cache_handles.extend((cache_handle, *readers))
            # The hot slab is raw storage owned by the runtime, not a layer
            # cache: nothing downstream binds or registers it.
            del kv_caches[cache_name]

    if hot_backing is None or not cache_handles:
        raise RuntimeError("HiSparse found no hot-cache handles.")
    for cache_handle in cache_handles:
        cache_handle.host_block_table = block_tables.input_block_tables[host_group_id]
        cache_handle.mirror_slot_mapping = block_tables.slot_mappings[host_group_id]

    if shared_hot_backing is not None and shared_plan is not None:
        full_buf, shared_offset = shared_hot_backing
        shared_hot_bytes, num_slots, max_batch_keys, unit_bytes = shared_plan
        reader_set = {h for readers in kv_sharing_readers.values() for h in readers}
        owner_handles = [h for h in cache_handles if h not in reader_set]
        first_rt = owner_handles[0].runtime
        unit = first_rt.rows_per_unit
        shared_hot_slab = (
            full_buf.view(torch.uint8)[
                shared_offset : shared_offset + shared_hot_bytes
            ]
            .view(first_rt.kv_dtype)
            .view(num_slots, unit * first_rt.row_width)
        )
        num_host_units = int(first_rt.residency_host_cache.shape[0])
        hisparse_cfg = (
            vllm_config.attention_config.hisparse_config
            if vllm_config is not None
            else None
        )
        pool = HiSparseSharedLRUPool(
            shared_hot_slab=shared_hot_slab,
            num_layers=len(owner_handles),
            num_host_units=num_host_units,
            max_batch_keys=max_batch_keys,
            unit_bytes=unit_bytes,
            use_copy_engine_prefetch=(
                hisparse_cfg.prefetch_copy_engine if hisparse_cfg is not None else True
            ),
        )
        if hisparse_cfg is not None and hisparse_cfg.nvme_offload_dir is not None:
            from vllm.v1.hisparse.nvme_tier import DirectNVMeMissFiller

            pool.miss_filler = DirectNVMeMissFiller(
                pool=pool,
                offload_dir=hisparse_cfg.nvme_offload_dir,
                num_layers=len(owner_handles),
                num_host_units=num_host_units,
                unit_bytes=unit_bytes,
                max_batch_keys=max_batch_keys,
                io_threads=hisparse_cfg.nvme_io_threads,
                host_caches=[h.runtime.residency_host_cache for h in owner_handles],
            )
        for layer_id, owner_handle in enumerate(owner_handles):
            rt = owner_handle.runtime
            byte_offset = rt.hot_byte_offset
            if (shared_offset - byte_offset) % unit_bytes != 0:
                raise ValueError(
                    f"HiSparse shared hot offset {shared_offset} minus layer "
                    f"offset {byte_offset} must be a multiple of {unit_bytes} B."
                )
            layer_shared_base_unit = (shared_offset - byte_offset) // unit_bytes
            rt.bind_shared_hot_pool(
                pool,
                layer_id=layer_id,
                layer_shared_base_unit=layer_shared_base_unit,
                full_backing=full_buf,
                byte_offset=byte_offset,
            )
            for reader in kv_sharing_readers.get(
                next(
                    name
                    for name, layer in forward_context.items()
                    if getattr(layer, "hisparse_cache", None) is owner_handle
                ),
                (),
            ):
                reader.runtime.bind_shared_hot_pool(
                    pool,
                    layer_id=layer_id,
                    layer_shared_base_unit=layer_shared_base_unit,
                    full_backing=full_buf,
                    byte_offset=byte_offset,
                )
    return cache_handles


def rebind_hisparse_device_caches(
    *,
    forward_context: dict[str, Any],
    kv_cache_config: KVCacheConfig,
    kv_caches: dict[str, torch.Tensor],
) -> None:
    """Rebind the device and hot views over resized raw device storage.

    kv_caches holds each device and hot cache's raw storage, as allocation
    returns it; as in `bind_hisparse_kv_caches`, device entries become their
    views and hot entries are dropped.
    """
    tensor_configs = _tensor_placements(kv_cache_config)
    kv_sharing_readers = get_kv_sharing_readers(forward_context)
    for group in kv_cache_config.kv_cache_groups:
        for cache_name in group.layer_names:
            if issubclass(group.manager_cls, HiSparseDeviceManager):
                layer_name = cache_name[: -len(HISPARSE_DEVICE_SUFFIX)]
                cache_handle = _get_hisparse_cache(forward_context, layer_name)
                tensor_config, byte_offset = tensor_configs[cache_name]
                assert cache_handle.block_table is not None
                assert cache_handle.slot_mapping is not None
                for handle in (cache_handle, *kv_sharing_readers[layer_name]):
                    handle.bind_cache(
                        kv_caches[cache_name],
                        byte_offset=byte_offset,
                        block_stride=tensor_config.block_stride,
                        num_blocks=kv_cache_config.num_blocks,
                        block_size=group.block_size,
                        block_table=cache_handle.block_table,
                        slot_mapping=cache_handle.slot_mapping,
                    )
                assert cache_handle.view is not None
                kv_caches[cache_name] = cache_handle.view.cache
            elif issubclass(group.manager_cls, HiSparseHotManager):
                layer_name = cache_name[: -len(HISPARSE_HOT_SUFFIX)]
                runtime = _get_hisparse_cache(forward_context, layer_name).runtime
                tensor_config, byte_offset = tensor_configs[cache_name]
                raw_tensor = kv_caches.pop(cache_name)
                readers = kv_sharing_readers[layer_name]
                for reader_runtime in (runtime, *(r.runtime for r in readers)):
                    reader_runtime.bind_hot_cache(
                        raw_tensor,
                        byte_offset=byte_offset,
                        block_stride=tensor_config.block_stride,
                        num_blocks=kv_cache_config.num_blocks,
                        block_size=group.block_size,
                        block_table=runtime.hot_block_table,
                        owner=None if reader_runtime is runtime else runtime,
                    )
