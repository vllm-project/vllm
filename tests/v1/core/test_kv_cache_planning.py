# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import mmap
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

import vllm.v1.core.kv_cache_planning as kv_cache_planning
import vllm.v1.core.kv_cache_utils as kv_cache_utils
from tests.v1.core.utils import (
    chunked_local_layer,
    full_layer,
    get_kv_cache_configs,
    mamba_layer,
    new_kv_cache_group,
    new_kv_cache_layer,
    new_kv_cache_spec,
    new_mamba_layer,
    new_mamba_spec,
    new_mla_spec,
    new_sliding_window_layer,
    sliding_window_layer,
    uniform_spec,
)
from tests.v1.spec_decode.utils import fake_speculative_config
from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ModelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.config.attention import HiSparseConfig
from vllm.platforms import current_platform
from vllm.utils.mem_constants import GiB_bytes
from vllm.v1.core.kv_cache_planning import (
    DefaultKVCacheConfigBuilder,
    _estimate_max_model_len_from_groups,
    can_share_block_table,
    get_kv_cache_groups,
    get_pipeline_stages,
    kv_cache_groups_tp_replicas,
)
from vllm.v1.core.kv_cache_utils import (
    generate_scheduler_kv_cache_config,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    HiSparseDeviceManager,
    HiSparseHotManager,
    MambaManager,
    SlidingWindowManager,
    get_kv_cache_kind,
)
from vllm.v1.hisparse.layout import (
    get_hisparse_kv_cache_groups,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiddenStateCacheSpec,
    HiSparsePageSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheLayerConfig,
    KVCacheTensor,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    prefix_lookup_groups,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

pytestmark = pytest.mark.cpu_test


@pytest.mark.parametrize("gpu_block_size", [32, 64])
@pytest.mark.parametrize("shared_host_pool", [False, True])
def test_hisparse_hma_uses_resolved_gpu_block_size(
    monkeypatch, gpu_block_size, shared_host_pool
):
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    specs = {
        "model.layers.0.self_attn": full_layer(
            MLAAttentionSpec(
                block_size=gpu_block_size,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
                cache_role=SparseCacheRole.SPARSE,
                is_index_group_leader=True,
            )
        ),
        "model.layers.0.self_attn.indexer": full_layer(
            MLAAttentionSpec(
                block_size=gpu_block_size,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.bfloat16,
                cache_role=SparseCacheRole.INDEXER,
            )
        ),
    }
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=HiSparseConfig()),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=128),
            max_model_len=gpu_block_size,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2 if shared_host_pool else 1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            world_size=2 if shared_host_pool else 1,
            distributed_executor_backend="mp",
        ),
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=None,
            slab_sharing_preference="exclusive",
            kv_cache_layout=KVCacheLayout.BLHNC.name,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
        ),
    )
    monkeypatch.setattr(
        kv_cache_planning, "get_hisparse_host_pool_bytes", lambda _: 2**30
    )
    cache_config = kv_cache_planning.get_kv_cache_config_from_groups(
        config, get_hisparse_kv_cache_groups(config, specs), num_blocks=7
    )
    assert cache_config.num_blocks == 7
    assert cache_config.hisparse_host_num_blocks is not None
    assert cache_config.hisparse_host_num_blocks > 7

    host_group, indexer_group, *auxiliary_groups = cache_config.kv_cache_groups
    assert cache_config.hisparse_shared_host_pool is shared_host_pool
    host_page = host_group.page_size_bytes
    alignment = mmap.PAGESIZE if shared_host_pool else 1
    expected_host_stride = (host_page + alignment - 1) // alignment * alignment
    assert cache_config.hisparse_host_block_stride == expected_host_stride
    assert cache_config.hisparse_host_num_blocks == 2**30 // expected_host_stride
    assert host_group.host_resident
    assert not any(group.host_resident for group in [indexer_group, *auxiliary_groups])
    host_layers = set(host_group.layer_names)
    for tensor in cache_config.kv_cache_tensors:
        assert all(
            (name in host_layers) == tensor.host_resident for name in tensor.layers
        )
    host_tensor = next(t for t in cache_config.kv_cache_tensors if t.host_resident)
    host_spec = host_group.kv_cache_specs[host_tensor.layers[0]]
    assert host_tensor.block_stride == host_spec.page_size_bytes
    assert host_tensor.layer_stride == (
        host_spec.page_size_bytes * cache_config.hisparse_host_num_blocks
    )
    assert host_group.block_size == gpu_block_size
    assert indexer_group.block_size == gpu_block_size
    host_specs = host_group.kv_cache_specs
    gpu_indexer_specs = indexer_group.kv_cache_specs
    assert set(host_specs) == {"model.layers.0.self_attn"}
    assert set(gpu_indexer_specs) == {"model.layers.0.self_attn.indexer"}
    assert indexer_group.prefix_cacheable
    assert host_group.enable_kv_transfer
    auxiliary_managers = [group.manager_cls for group in auxiliary_groups]
    assert HiSparseDeviceManager in auxiliary_managers
    assert HiSparseHotManager in auxiliary_managers
    assert all(
        isinstance(spec, HiSparsePageSpec) and spec.block_size == gpu_block_size
        for group in auxiliary_groups
        for spec in group.kv_cache_specs.values()
    )
    scheduler_block_size, hash_block_size = kv_cache_utils.resolve_kv_cache_block_sizes(
        cache_config,
        SimpleNamespace(
            cache_config=SimpleNamespace(
                block_size=16,
                enable_prefix_caching=True,
                prefix_match_unit=None,
            ),
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
            kv_transfer_config=object(),
        ),
    )
    assert scheduler_block_size == hash_block_size == gpu_block_size


def test_hisparse_sparse_full_attention_owns_rank_local_complete_kv(monkeypatch):
    from vllm.v1.hisparse.binding import resolve_hisparse_specs

    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    host_names = {"model.layers.0.self_attn", "model.layers.1.self_attn"}
    indexer_names = {f"{name}.indexer" for name in host_names}
    layer_configs: dict[str, KVCacheLayerConfig] = {
        # Dense attention has no sparse cache role, so it stays on the device.
        "dense": full_layer(
            AttentionSpec(
                block_size=16, num_kv_heads=1, head_size=16, dtype=torch.bfloat16
            )
        )
    }
    for name in sorted(host_names):
        layer_configs[name] = full_layer(
            AttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=32,
                dtype=torch.bfloat16,
                cache_role=SparseCacheRole.SPARSE,
                topk_buffer_width=35,
                is_index_group_leader=True,
            )
        )
        layer_configs[f"{name}.indexer"] = full_layer(
            MLAAttentionSpec(
                block_size=16,
                num_kv_heads=1,
                head_size=16,
                dtype=torch.bfloat16,
                tokens_per_state=4,
                cache_role=SparseCacheRole.INDEXER,
            )
        )
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=HiSparseConfig()),
        # QSA has no MLA-only index_topk field.
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(),
            max_model_len=128,
            get_total_num_kv_heads=lambda: 2,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            world_size=2,
            distributed_executor_backend="mp",
        ),
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=None,
            slab_sharing_preference="exclusive",
            enable_prefix_caching=False,
            kv_cache_layout=KVCacheLayout.BLNHC.name,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLNHC,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        speculative_config=None,
        max_in_flight_tokens=128,
        kv_transfer_config=KVTransferConfig(
            kv_connector="HiSparseConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"host_pool_gib": 1 / 1024},
        ),
    )
    backend = SimpleNamespace(get_supported_kernel_block_sizes=lambda _: [16])
    layers = {
        name: SimpleNamespace(get_attn_backend=lambda: backend)
        for name in host_names | indexer_names
    }
    layer_configs = resolve_hisparse_specs(config, layer_configs, layers)
    cache_config = kv_cache_planning.get_kv_cache_config_from_groups(
        config, get_kv_cache_groups(config, layer_configs), num_blocks=7
    )

    # A logical block has 2 layers x 16 tokens x 2 unique heads x K/V x
    # 32 dimensions x 2 bytes = 8192 B. A 1 MiB logical budget holds 128
    # blocks, with half the payload on each TP rank.
    assert cache_config.hisparse_host_num_blocks == 128
    assert cache_config.hisparse_host_block_stride == 4096
    (host_group,) = [g for g in cache_config.kv_cache_groups if g.host_resident]
    assert set(host_group.layer_names) == host_names
    hot_groups = [
        group
        for group in cache_config.kv_cache_groups
        if group.manager_cls is HiSparseHotManager
    ]
    (hot_group,) = hot_groups
    assert set(hot_group.layer_names) == {f"{name}.hisparse_hot" for name in host_names}
    # Both layers share five 16-token blocks for 35 selected rows plus LRU slack.
    assert hot_group.manager_config == HiSparseHotManager.config(blocks_per_request=5)


@pytest.mark.parametrize(
    "max_model_len,num_gpu_blocks,ok",
    [
        (8192, 68, False),
        (8192, 69, True),
        (32768, 139, False),
        (32768, 140, True),
        (-1, 140, True),
    ],
)
def test_hisparse_pool_must_fit_max_model_len(
    monkeypatch, max_model_len, num_gpu_blocks, ok
):
    """The four layers share 32 device and four hot blocks. The indexer needs
    32 slabs at 8192 tokens (128 blocks, four per slab) or 103 at 32768
    (512 blocks, five per slab). The null slab adds one to each minimum."""
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    monkeypatch.setattr(
        kv_cache_planning, "get_hisparse_host_pool_bytes", lambda _: 2**30
    )
    specs: dict[str, KVCacheLayerConfig] = {}
    for i in range(4):
        specs[f"model.layers.{i}.self_attn"] = full_layer(
            MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
                cache_role=SparseCacheRole.SPARSE,
                is_index_group_leader=True,
            )
        )
        specs[f"model.layers.{i}.self_attn.indexer"] = full_layer(
            MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.bfloat16,
                cache_role=SparseCacheRole.INDEXER,
            )
        )
    config = VllmConfig(model_config=ModelConfig(max_model_len=max_model_len))
    config.scheduler_config.max_num_batched_tokens = 2048
    # Async scheduling doubles the in-flight window, and with it the bound.
    config.scheduler_config.async_scheduling = False
    config.attention_config.hisparse_config = HiSparseConfig()
    config.model_config.hf_config.index_topk = 128
    config.cache_config.num_gpu_blocks_override = num_gpu_blocks
    config.cache_config.kv_cache_layout = "BLHNC"
    # Workers report the device/hot caches HiSparse derives.
    specs |= {
        name: KVCacheLayerConfig(group.manager_config, spec)
        for group in get_hisparse_kv_cache_groups(config, specs) or []
        if issubclass(group.manager_cls, (HiSparseDeviceManager, HiSparseHotManager))
        for name, spec in group.kv_cache_specs.items()
    }

    if ok:
        get_kv_cache_configs(config, [specs], [2**34])
    else:
        with pytest.raises(ValueError, match="max seq len"):
            get_kv_cache_configs(config, [specs], [2**34])


def new_chunked_local_attention_layer(attention_chunk_size=4, **spec_kwargs):
    return chunked_local_layer(new_kv_cache_spec(**spec_kwargs), attention_chunk_size)


def test_get_kv_cache_configs_multiple_workers():
    model_config = ModelConfig(max_model_len=16)
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    vllm_config.cache_config.prefix_cache_retention_interval = None

    ref_kv_cache_spec = new_kv_cache_spec()
    same_kv_cache_specs = [
        {
            "layer1": new_kv_cache_layer(),
            "layer2": new_kv_cache_layer(),
        },
        {
            "layer1": new_kv_cache_layer(),
            "layer2": new_kv_cache_layer(),
        },
    ]

    # Basic case. All things are the same.
    kv_cache_configs = get_kv_cache_configs(
        vllm_config,
        same_kv_cache_specs,
        [
            ref_kv_cache_spec.page_size_bytes * 2 * 10,
            ref_kv_cache_spec.page_size_bytes * 2 * 10,
        ],
    )
    expected = KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[
            KVCacheTensor(
                size=ref_kv_cache_spec.page_size_bytes * 10 * 2,
                layers=["layer1", "layer2"],
                layer_stride=ref_kv_cache_spec.page_size_bytes * 10,
                block_stride=ref_kv_cache_spec.page_size_bytes,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(["layer1", "layer2"], ref_kv_cache_spec),
        ],
    )
    assert kv_cache_configs == [expected, expected]

    # Different available memory. This is the case for TP.
    # Use the smallest memory available.
    kv_cache_configs = get_kv_cache_configs(
        vllm_config,
        same_kv_cache_specs,
        [
            ref_kv_cache_spec.page_size_bytes * 2 * 10,
            ref_kv_cache_spec.page_size_bytes * 2 * 20,
        ],
    )
    assert kv_cache_configs == [expected, expected]

    # Different KV cache specs. This is the case for PP.
    different_layer_specs = [
        {
            "layer1": new_kv_cache_layer(),
        },
        {
            "layer2": new_kv_cache_layer(),
            "layer3": new_kv_cache_layer(),
        },
    ]

    # Different workers have different layers.
    kv_cache_configs = get_kv_cache_configs(
        vllm_config,
        different_layer_specs,
        [
            ref_kv_cache_spec.page_size_bytes * 2 * 10,
            ref_kv_cache_spec.page_size_bytes * 2 * 10,
        ],
    )
    assert kv_cache_configs == [
        KVCacheConfig(
            num_blocks=10,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=ref_kv_cache_spec.page_size_bytes * 10,
                    layers=["layer1"],
                    layer_stride=ref_kv_cache_spec.page_size_bytes * 10,
                    block_stride=ref_kv_cache_spec.page_size_bytes,
                ),
            ],
            kv_cache_groups=[
                new_kv_cache_group(["layer1"], new_kv_cache_layer()),
            ],
        ),
        KVCacheConfig(
            num_blocks=10,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=ref_kv_cache_spec.page_size_bytes * 10 * 2,
                    layers=["layer2", "layer3"],
                    layer_stride=ref_kv_cache_spec.page_size_bytes * 10,
                    block_stride=ref_kv_cache_spec.page_size_bytes,
                ),
            ],
            kv_cache_groups=[
                new_kv_cache_group(["layer2", "layer3"], new_kv_cache_layer()),
            ],
        ),
    ]

    # Some layers are the same, some are different. This is the case for TP+PP
    tp_pp_kv_cache_specs = [
        {
            "layer1": new_kv_cache_layer(),
            "layer2": new_kv_cache_layer(),
        },
        {
            "layer1": new_kv_cache_layer(),
            "layer2": new_kv_cache_layer(),
        },
        {
            "layer3": new_kv_cache_layer(),
        },
        {
            "layer3": new_kv_cache_layer(),
        },
    ]

    kv_cache_configs = get_kv_cache_configs(
        vllm_config,
        tp_pp_kv_cache_specs,
        [
            ref_kv_cache_spec.page_size_bytes * 2 * 10,
            ref_kv_cache_spec.page_size_bytes * 2 * 10,
            ref_kv_cache_spec.page_size_bytes * 2 * 10,
            ref_kv_cache_spec.page_size_bytes * 2 * 10,
        ],
    )
    expected_12 = KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[
            KVCacheTensor(
                size=ref_kv_cache_spec.page_size_bytes * 10 * 2,
                layers=["layer1", "layer2"],
                layer_stride=ref_kv_cache_spec.page_size_bytes * 10,
                block_stride=ref_kv_cache_spec.page_size_bytes,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(["layer1", "layer2"], ref_kv_cache_spec),
        ],
    )
    expected_3 = KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[
            KVCacheTensor(
                size=ref_kv_cache_spec.page_size_bytes * 10,
                layers=["layer3"],
                layer_stride=ref_kv_cache_spec.page_size_bytes * 10,
                block_stride=ref_kv_cache_spec.page_size_bytes,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(["layer3"], ref_kv_cache_spec),
        ],
    )
    assert kv_cache_configs == [
        expected_12,
        expected_12,
        expected_3,
        expected_3,
    ]

    # Different workers have different types of layers. This is the case for
    # hybrid models + PP.
    different_type_layer_specs = [
        {
            "layer1": new_kv_cache_layer(),
            "layer2": new_kv_cache_layer(),
        },
        {
            "layer3": new_sliding_window_layer(),
            "layer4": new_sliding_window_layer(),
        },
    ]
    kv_cache_configs = get_kv_cache_configs(
        vllm_config,
        different_type_layer_specs,
        [
            ref_kv_cache_spec.page_size_bytes * 2 * 10,
            ref_kv_cache_spec.page_size_bytes * 2 * 10,
        ],
    )
    assert kv_cache_configs == [
        KVCacheConfig(
            num_blocks=10,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=ref_kv_cache_spec.page_size_bytes * 10 * 2,
                    layers=["layer1", "layer2"],
                    layer_stride=ref_kv_cache_spec.page_size_bytes * 10,
                    block_stride=ref_kv_cache_spec.page_size_bytes,
                ),
            ],
            kv_cache_groups=[
                new_kv_cache_group(["layer1", "layer2"], ref_kv_cache_spec),
                new_kv_cache_group([], new_sliding_window_layer()),
            ],
        ),
        KVCacheConfig(
            num_blocks=10,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=ref_kv_cache_spec.page_size_bytes * 10 * 2,
                    layers=["layer3", "layer4"],
                    layer_stride=ref_kv_cache_spec.page_size_bytes * 10,
                    block_stride=ref_kv_cache_spec.page_size_bytes,
                ),
            ],
            kv_cache_groups=[
                new_kv_cache_group([], ref_kv_cache_spec),
                new_kv_cache_group(["layer3", "layer4"], new_sliding_window_layer()),
            ],
        ),
    ]

    # Two full and four sliding-window layers in all: groups of two layers are
    # the fewest that leave no region unused, so each worker holds three
    # one-layer groups.
    different_type_layer_specs = [
        {
            "layer1": new_kv_cache_layer(),
            "layer2": new_sliding_window_layer(),
            "layer3": new_sliding_window_layer(),
        },
        {
            "layer4": new_kv_cache_layer(),
            "layer5": new_sliding_window_layer(),
            "layer6": new_sliding_window_layer(),
        },
    ]
    kv_cache_configs = get_kv_cache_configs(
        vllm_config,
        different_type_layer_specs,
        [
            ref_kv_cache_spec.page_size_bytes * 10,
            ref_kv_cache_spec.page_size_bytes * 10,
        ],
    )
    assert kv_cache_configs == [
        KVCacheConfig(
            num_blocks=10,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=ref_kv_cache_spec.page_size_bytes * 10,
                    layers=["layer1"],
                    layer_stride=ref_kv_cache_spec.page_size_bytes * 10,
                    block_stride=ref_kv_cache_spec.page_size_bytes,
                ),
                KVCacheTensor(
                    size=ref_kv_cache_spec.page_size_bytes * 10,
                    layers=["layer2"],
                    layer_stride=ref_kv_cache_spec.page_size_bytes * 10,
                    block_stride=ref_kv_cache_spec.page_size_bytes,
                ),
                KVCacheTensor(
                    size=ref_kv_cache_spec.page_size_bytes * 10,
                    layers=["layer3"],
                    layer_stride=ref_kv_cache_spec.page_size_bytes * 10,
                    block_stride=ref_kv_cache_spec.page_size_bytes,
                ),
            ],
            kv_cache_groups=[
                new_kv_cache_group(["layer1"], ref_kv_cache_spec),
                new_kv_cache_group(["layer2"], new_sliding_window_layer()),
                new_kv_cache_group(["layer3"], new_sliding_window_layer()),
            ],
        ),
        KVCacheConfig(
            num_blocks=10,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=ref_kv_cache_spec.page_size_bytes * 10,
                    layers=["layer4"],
                    layer_stride=ref_kv_cache_spec.page_size_bytes * 10,
                    block_stride=ref_kv_cache_spec.page_size_bytes,
                ),
                KVCacheTensor(
                    size=ref_kv_cache_spec.page_size_bytes * 10,
                    layers=["layer5"],
                    layer_stride=ref_kv_cache_spec.page_size_bytes * 10,
                    block_stride=ref_kv_cache_spec.page_size_bytes,
                ),
                KVCacheTensor(
                    size=ref_kv_cache_spec.page_size_bytes * 10,
                    layers=["layer6"],
                    layer_stride=ref_kv_cache_spec.page_size_bytes * 10,
                    block_stride=ref_kv_cache_spec.page_size_bytes,
                ),
            ],
            kv_cache_groups=[
                new_kv_cache_group(["layer4"], ref_kv_cache_spec),
                new_kv_cache_group(["layer5"], new_sliding_window_layer()),
                new_kv_cache_group(["layer6"], new_sliding_window_layer()),
            ],
        ),
    ]

    # Have conflicting layers. Need to raise an error.
    conflicting_layer_specs = [
        {
            "layer1": new_kv_cache_layer(),
        },
        {
            "layer1": new_sliding_window_layer(),
        },
    ]
    with pytest.raises(AssertionError):
        get_kv_cache_configs(
            vllm_config,
            conflicting_layer_specs,
            [
                ref_kv_cache_spec.page_size_bytes * 2 * 10,
                ref_kv_cache_spec.page_size_bytes * 2 * 10,
            ],
        )


@pytest.mark.parametrize(
    "asymmetric_memory",
    [False, True],
    ids=["symmetric", "asymmetric"],
)
def test_get_kv_cache_configs_pp_sharding(asymmetric_memory):
    model_config = ModelConfig(max_model_len=512)
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    vllm_config.cache_config.prefix_cache_retention_interval = None

    ref_kv_cache_spec = new_kv_cache_spec()
    pp_kv_cache_specs = [
        {"layer1": full_layer(ref_kv_cache_spec)},
        {"layer2": full_layer(ref_kv_cache_spec)},
    ]

    expected_num_blocks = model_config.max_model_len // ref_kv_cache_spec.block_size + 1
    avail_memory = ref_kv_cache_spec.page_size_bytes * expected_num_blocks

    # With per-worker validation, each worker only needs memory for its own
    # layers. Worker 2 having more memory shouldn't affect worker 1's config.
    available_memory = (
        [avail_memory, avail_memory * 2] if asymmetric_memory else [avail_memory] * 2
    )

    kv_cache_configs = get_kv_cache_configs(
        vllm_config,
        pp_kv_cache_specs,
        available_memory,
    )

    assert kv_cache_configs == [
        KVCacheConfig(
            num_blocks=expected_num_blocks,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=ref_kv_cache_spec.page_size_bytes * expected_num_blocks,
                    layers=["layer1"],
                    layer_stride=ref_kv_cache_spec.page_size_bytes
                    * expected_num_blocks,
                    block_stride=ref_kv_cache_spec.page_size_bytes,
                ),
            ],
            kv_cache_groups=[new_kv_cache_group(["layer1"], ref_kv_cache_spec)],
        ),
        KVCacheConfig(
            num_blocks=expected_num_blocks,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=ref_kv_cache_spec.page_size_bytes * expected_num_blocks,
                    layers=["layer2"],
                    layer_stride=ref_kv_cache_spec.page_size_bytes
                    * expected_num_blocks,
                    block_stride=ref_kv_cache_spec.page_size_bytes,
                ),
            ],
            kv_cache_groups=[new_kv_cache_group(["layer2"], ref_kv_cache_spec)],
        ),
    ]


def test_project_kv_cache_groups_to_worker():
    layer_a = new_kv_cache_layer()
    layer_b = new_kv_cache_layer(num_kv_heads=4)

    global_groups = [
        new_kv_cache_group(["layer1", "layer2", "layer3"], layer_a),
    ]
    worker_spec = {"layer1": layer_a, "layer2": layer_a}
    projected = kv_cache_planning._project_kv_cache_groups_to_worker(
        global_groups, worker_spec
    )
    assert len(projected) == 1
    assert projected[0].layer_names == ["layer1", "layer2"]
    assert uniform_spec(projected[0]) is layer_a.spec

    projected = kv_cache_planning._project_kv_cache_groups_to_worker(
        global_groups, {"layer4": layer_a}
    )
    assert len(projected) == 1
    assert projected[0].layer_names == []
    assert projected[0].manager_config == global_groups[0].manager_config

    mixed_group = KVCacheGroup.from_layers(
        {"layer1": layer_a, "layer2": layer_b, "layer3": layer_a}
    )
    projected = kv_cache_planning._project_kv_cache_groups_to_worker(
        [mixed_group], {"layer1": layer_a, "layer3": layer_a}
    )
    assert len(projected) == 1
    assert projected[0].layer_names == ["layer1", "layer3"]
    assert projected[0].kv_cache_specs == {
        "layer1": layer_a.spec,
        "layer3": layer_a.spec,
    }


def test_pipeline_stages_describe_every_stage():
    """Every worker learns each PP stage's block size in bytes, draft layers on
    the last stage included."""
    layer = new_kv_cache_layer()
    stage0 = {"layer0": layer, "layer1": layer}
    stage1 = {
        "layer2": layer,
        "layer3": layer,
        "draft.layer0": replace(layer, is_draft=True),
    }
    # Two TP ranks per stage.
    layer_configs = [stage0, stage0, stage1, stage1]
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=512))
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    vllm_config.parallel_config.pipeline_parallel_size = 2
    kv_cache_configs = get_kv_cache_configs(vllm_config, layer_configs, [2**30] * 4)

    stages = get_pipeline_stages(vllm_config, kv_cache_configs)

    page = kv_cache_planning._get_layer_block_stride(layer.spec)
    assert [stage.bytes_per_block for stage in stages] == [2 * page, 3 * page]


@pytest.mark.parametrize("stage_layers", [["other"], ["mixed_mla", "attn1"]])
def test_group_on_pp_stage_keeps_the_whole_groups_specs(stage_layers):
    """A PP stage holding none or only some of a group's layers answers what
    the whole group holds."""
    global_groups = [
        KVCacheGroup.from_layers(
            {
                "mixed_mla": full_layer(new_mla_spec()),
                "mixed_attn": full_layer(new_kv_cache_spec()),
            }
        ),
        new_kv_cache_group(["mla"], new_mla_spec()),
        new_kv_cache_group(["attn1", "attn2"], new_kv_cache_spec()),
        new_kv_cache_group(["attn3"], new_kv_cache_spec(num_kv_heads=4)),
        new_kv_cache_group(["mamba"], new_mamba_spec()),
    ]
    projected = kv_cache_planning._project_kv_cache_groups_to_worker(
        global_groups, dict.fromkeys(stage_layers, full_layer(new_kv_cache_spec()))
    )

    def kinds(groups):
        return [get_kv_cache_kind(g.manager_config, g.distinct_specs) for g in groups]

    assert [g.layer_names for g in projected] == [
        [name for name in g.layer_names if name in stage_layers] for g in global_groups
    ]
    assert [g.distinct_specs for g in projected] == [
        g.distinct_specs for g in global_groups
    ]
    assert kinds(projected) == kinds(global_groups)
    assert [g.uses_slot_mapping for g in projected] == [
        g.uses_slot_mapping for g in global_groups
    ]
    assert prefix_lookup_groups(projected) == prefix_lookup_groups(global_groups)


def test_kv_cache_config_skips_uniform_group_owned_by_other_pp_stage():
    """A PP stage that owns none of a group's layers keeps the group, but must
    not allocate cache for the other stage's layers."""
    spec_a = new_kv_cache_spec()
    spec_b = new_kv_cache_spec(num_kv_heads=4)
    global_groups = [
        new_kv_cache_group(["layer1", "layer2"], spec_a),
        new_kv_cache_group(["layer3"], spec_b),
    ]
    groups = kv_cache_planning._project_kv_cache_groups_to_worker(
        global_groups, {"layer2": full_layer(spec_a)}
    )
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            slab_sharing_preference="exclusive",
            kv_cache_layout=KVCacheLayout.BLHNC.name,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
        ),
    )
    kv_cache_config = kv_cache_planning.get_kv_cache_config_from_groups(
        config, groups, num_blocks=16
    )
    assert [tensor.layers for tensor in kv_cache_config.kv_cache_tensors] == [
        ["layer2"]
    ]


@pytest.mark.parametrize("with_draft", [False, True])
@pytest.mark.parametrize("indexer_alignment", [None, 512])
def test_sparse_mla_preserves_physical_row_addressing(with_draft, indexer_alignment):
    from vllm.v1.attention.backends.mla.sparse_utils import flat_kv_row_view
    from vllm.v1.worker.utils import allocate_kv_cache

    config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    config.cache_config.kv_cache_layout = "BLHNC"
    config.parallel_config.decode_context_parallel_size = 4
    common = dict(block_size=64, num_kv_heads=1, dtype=torch.uint8)
    specs = {
        "target": full_layer(
            MLAAttentionSpec(
                **common,
                head_size=576,
                state_content_bytes=656,
                block_stride_alignment=656,
                cache_dtype_str="fp8_ds_mla",
                cache_role=SparseCacheRole.SPARSE,
                is_index_group_leader=True,
            )
        ),
        "indexer": full_layer(
            MLAAttentionSpec(
                **common,
                head_size=132,
                cache_role=SparseCacheRole.INDEXER,
                block_stride_alignment=indexer_alignment,
            )
        ),
        "draft": sliding_window_layer(
            AttentionSpec(
                block_size=64,
                num_kv_heads=64,
                head_size=64,
                dtype=torch.bfloat16,
                dcp_sharded=False,
            ),
            sliding_window=2048,
        ),
    }
    if not with_draft:
        del specs["draft"]
    groups = get_kv_cache_groups(config, specs)
    cache_config = kv_cache_planning.get_kv_cache_config_from_groups(
        config, groups, num_blocks=16
    )
    caches = allocate_kv_cache(cache_config, torch.device("cpu"), KVCacheLayout.BLHNC)
    cache = caches["target"].squeeze(1)
    if indexer_alignment is not None:
        assert caches["indexer"].stride(0) % indexer_alignment == 0
    rows, stride_rows = flat_kv_row_view(cache, 64)
    cache[1, 0].fill_(7)
    torch.testing.assert_close(rows[stride_rows], cache[1, 0])
    assert torch.all(rows[stride_rows] == 7)


def test_can_share_block_table_keys_on_manager_policy():
    spec = new_kv_cache_spec()
    assert can_share_block_table(
        {"a": sliding_window_layer(spec, 8), "b": sliding_window_layer(spec, 8)}
    )
    # Same layout, different window: different policies.
    assert not can_share_block_table(
        {"a": sliding_window_layer(spec, 8), "b": sliding_window_layer(spec, 16)}
    )
    assert not can_share_block_table(
        {"a": full_layer(spec), "b": sliding_window_layer(spec, 8)}
    )
    # Same policy, different layouts.
    assert can_share_block_table(
        {"a": full_layer(spec), "b": full_layer(new_kv_cache_spec(head_size=128))}
    )
    # Different block sizes never share a block table.
    assert not can_share_block_table(
        {"a": full_layer(spec), "b": full_layer(new_kv_cache_spec(block_size=32))}
    )


def test_layers_group_by_manager_policy_not_layout():
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=16))
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    spec = new_kv_cache_spec()
    wide_spec = new_kv_cache_spec(head_size=128)

    # Same layout, different windows: one group per window.
    groups = get_kv_cache_groups(
        vllm_config,
        {
            "swa8.0": sliding_window_layer(spec, 8),
            "swa16.0": sliding_window_layer(spec, 16),
        },
    )
    assert [g.layer_names for g in groups] == [["swa8.0"], ["swa16.0"]]
    windows = []
    for group in groups:
        params = group.manager_config.params
        assert isinstance(params, SlidingWindowManager.Params)
        windows.append(params.sliding_window)
    assert windows == [8, 16]

    # Same policy, different layouts: one group keeping each layer's spec.
    groups = get_kv_cache_groups(
        vllm_config, {"narrow": full_layer(spec), "wide": full_layer(wide_spec)}
    )
    assert len(groups) == 1
    assert groups[0].layer_names == ["narrow", "wide"]
    assert groups[0].kv_cache_specs == {"narrow": spec, "wide": wide_spec}
    assert groups[0].page_size_bytes == spec.page_size_bytes + wide_spec.page_size_bytes


def test_mamba_can_share_block_table_requires_one_page_size():
    spec = new_mamba_spec()
    assert MambaManager.can_share_block_table([spec, new_mamba_spec()])
    larger = new_mamba_spec(shapes=((2, 1024), (3, 32, 32)))
    assert larger.page_size_bytes != spec.page_size_bytes
    assert not MambaManager.can_share_block_table([spec, larger])
    assert not can_share_block_table({"a": mamba_layer(spec), "b": mamba_layer(larger)})
    # Padding to a common page makes them shareable again.
    padded = replace(spec, page_size_padded=larger.page_size_bytes)
    assert MambaManager.can_share_block_table([padded, larger])


@pytest.mark.parametrize(
    ("model_id", "max_model_len", "want_estimated_max_len"),
    [
        ("Qwen/Qwen1.5-7B", 16385, 16384),
        ("Qwen/Qwen1.5-7B", 16383, 16383),
    ],
)
def test_estimate_max_model_len(model_id, max_model_len, want_estimated_max_len):
    # Create a VllmConfig
    model_config = ModelConfig(
        model_id,
        runner="generate",
        dtype="float16",
        max_model_len=max_model_len,
    )
    scheduler_config = SchedulerConfig(
        max_num_batched_tokens=32768,
        max_model_len=model_config.max_model_len,
        is_encoder_decoder=model_config.is_encoder_decoder,
    )

    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
    )
    vllm_config.cache_config.kv_cache_layout = "LBNHC"

    # Create KV cache specs
    kv_cache_spec = {}
    for i in range(32):
        layer_name = f"layer_{i}"
        kv_cache_spec[layer_name] = full_layer(
            AttentionSpec(
                block_size=16, num_kv_heads=32, head_size=128, dtype=torch.float16
            )
        )
    # Estimate the maximum model length, 16384 model_len need 8GB
    groups = get_kv_cache_groups(vllm_config, kv_cache_spec)
    estimated_max_len = _estimate_max_model_len_from_groups(
        DefaultKVCacheConfigBuilder(), vllm_config, groups, 8 * GiB_bytes
    )
    assert estimated_max_len == want_estimated_max_len


def test_get_kv_cache_config_one_worker():
    # pass max_model_len to pass _check_enough_kv_cache_memory
    model_config = ModelConfig(max_model_len=16)
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    vllm_config.cache_config.prefix_cache_retention_interval = None

    mem_per_block_per_layer = 16 * 2 * 64 * 4 * 2
    # all layers are full attention -> single group
    kv_cache_specs_full = {
        "layer_1": new_kv_cache_layer(),
        "layer_2": new_kv_cache_layer(),
    }
    kv_cache_config_full = get_kv_cache_configs(
        vllm_config, [kv_cache_specs_full], [mem_per_block_per_layer * 2 * 32]
    )[0]
    print(kv_cache_config_full)
    assert kv_cache_config_full == KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[
            KVCacheTensor(
                size=mem_per_block_per_layer * 32 * 2,
                layers=["layer_1", "layer_2"],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(["layer_1", "layer_2"], new_kv_cache_layer())
        ],
    )

    # all layers are sliding window -> single group
    kv_cache_specs_sliding = {
        "layer_1": new_sliding_window_layer(),
        "layer_2": new_sliding_window_layer(),
    }
    kv_cache_config_sliding = get_kv_cache_configs(
        vllm_config, [kv_cache_specs_sliding], [mem_per_block_per_layer * 2 * 32]
    )[0]
    assert kv_cache_config_sliding == KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[
            KVCacheTensor(
                size=mem_per_block_per_layer * 32 * 2,
                layers=["layer_1", "layer_2"],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(["layer_1", "layer_2"], new_sliding_window_layer())
        ],
    )

    # full + sliding, but disable_hybrid_kv_cache_manager
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = True
    kv_cache_specs_hybrid = {
        "layer_1": new_kv_cache_layer(),
        "layer_2": new_sliding_window_layer(),
    }
    kv_cache_config_hybrid = get_kv_cache_configs(
        vllm_config, [kv_cache_specs_hybrid], [mem_per_block_per_layer * 2 * 32]
    )[0]
    assert kv_cache_config_hybrid == KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[
            KVCacheTensor(
                size=mem_per_block_per_layer * 32 * 2,
                layers=["layer_1", "layer_2"],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(["layer_1", "layer_2"], new_kv_cache_layer()),
        ],
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False

    # full + sliding, with hybrid_kv_cache_manager
    kv_cache_specs_hybrid = {
        "layer_1": new_kv_cache_layer(),
        "layer_2": new_sliding_window_layer(),
    }
    kv_cache_config_hybrid = get_kv_cache_configs(
        vllm_config, [kv_cache_specs_hybrid], [mem_per_block_per_layer * 2 * 32]
    )[0]
    assert kv_cache_config_hybrid == KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[
            KVCacheTensor(
                size=mem_per_block_per_layer * 64,
                layers=["layer_1"],
                layer_stride=mem_per_block_per_layer * 64,
                block_stride=mem_per_block_per_layer,
            ),
            KVCacheTensor(
                size=mem_per_block_per_layer * 64,
                layers=["layer_2"],
                layer_stride=mem_per_block_per_layer * 64,
                block_stride=mem_per_block_per_layer,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(["layer_1"], new_kv_cache_layer()),
            new_kv_cache_group(["layer_2"], new_sliding_window_layer()),
        ],
    )

    # 2 full + 4 sliding: groups of two layers are the fewest that leave no
    # region unused
    kv_cache_specs_hybrid = {
        "layer_1": new_kv_cache_layer(),
        "layer_2": new_kv_cache_layer(),
        "layer_3": new_sliding_window_layer(),
        "layer_4": new_sliding_window_layer(),
        "layer_5": new_sliding_window_layer(),
        "layer_6": new_sliding_window_layer(),
    }
    kv_cache_config_hybrid = get_kv_cache_configs(
        vllm_config, [kv_cache_specs_hybrid], [mem_per_block_per_layer * 2 * 32]
    )[0]
    assert kv_cache_config_hybrid == KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[
            KVCacheTensor(
                size=mem_per_block_per_layer * 32 * 2,
                layers=["layer_1", "layer_2"],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer,
            ),
            KVCacheTensor(
                size=mem_per_block_per_layer * 32 * 2,
                layers=["layer_3", "layer_5"],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer,
            ),
            KVCacheTensor(
                size=mem_per_block_per_layer * 32 * 2,
                layers=["layer_4", "layer_6"],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(["layer_1", "layer_2"], new_kv_cache_layer()),
            new_kv_cache_group(["layer_3", "layer_5"], new_sliding_window_layer()),
            new_kv_cache_group(["layer_4", "layer_6"], new_sliding_window_layer()),
        ],
    )

    # 3 full + 7 sliding, and 6 full + 5 sliding (typical for gpt-oss eagle):
    # only groups of one layer leave no region unused
    for num_full, num_sliding in [(3, 7), (6, 5)]:
        full, sliding, kv_cache_specs_hybrid = _hybrid_layers(num_full, num_sliding)
        kv_cache_config_hybrid = get_kv_cache_configs(
            vllm_config, [kv_cache_specs_hybrid], [mem_per_block_per_layer * 32]
        )[0]
        assert kv_cache_config_hybrid == KVCacheConfig(
            num_blocks=32,
            kv_cache_tensors=[
                KVCacheTensor(
                    size=mem_per_block_per_layer * 32,
                    layers=[name],
                    layer_stride=mem_per_block_per_layer * 32,
                    block_stride=mem_per_block_per_layer,
                )
                for name in full + sliding
            ],
            kv_cache_groups=[
                new_kv_cache_group([name], new_kv_cache_layer()) for name in full
            ]
            + [
                new_kv_cache_group([name], new_sliding_window_layer())
                for name in sliding
            ],
        )

    # different hidden size but same policy: one group, per-layer specs
    kv_cache_specs_hybrid = {
        "layer_1": new_kv_cache_layer(head_size=128),
        "layer_2": new_kv_cache_layer(head_size=64),
    }
    kv_cache_config_hybrid = get_kv_cache_configs(
        vllm_config, [kv_cache_specs_hybrid], [mem_per_block_per_layer * 3 * 32]
    )[0]
    # Layers of different page sizes pack densely into one allocation: the
    # 2x-larger layer_1 takes the first region, layer_2 the next.
    assert kv_cache_config_hybrid == KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[
            KVCacheTensor(
                size=mem_per_block_per_layer * 32 * 3,
                layers=["layer_1"],
                layer_stride=mem_per_block_per_layer * 2 * 32,
                block_stride=mem_per_block_per_layer * 2,
            ),
            KVCacheTensor(
                size=mem_per_block_per_layer * 32 * 3,
                layers=["layer_2"],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer,
                offset=mem_per_block_per_layer * 2 * 32,
            ),
        ],
        kv_cache_groups=[KVCacheGroup.from_layers(kv_cache_specs_hybrid)],
    )

    # Different hidden size and different type: two of the smaller blocks per slab
    kv_cache_specs_hybrid = {
        "layer_1": new_kv_cache_layer(head_size=64),
        "layer_2": new_sliding_window_layer(head_size=32),
    }
    kv_cache_config_hybrid = get_kv_cache_configs(
        vllm_config, [kv_cache_specs_hybrid], [mem_per_block_per_layer * 32]
    )[0]
    assert kv_cache_config_hybrid == KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[
            KVCacheTensor(
                size=mem_per_block_per_layer * 32,
                layers=["layer_1"],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer,
            ),
            KVCacheTensor(
                size=mem_per_block_per_layer * 32,
                layers=["layer_2"],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer // 2,
                blocks_per_slab=2,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(["layer_1"], new_kv_cache_layer(head_size=64)),
            new_kv_cache_group(
                ["layer_2"],
                new_sliding_window_layer(head_size=32),
                blocks_per_slab=2,
            ),
        ],
    )

    # Page sizes in a 2:3 ratio: a slab is three of the smaller blocks or two of
    # the larger
    kv_cache_specs_hybrid = {
        "layer_1": new_kv_cache_layer(head_size=64),
        "layer_2": new_sliding_window_layer(head_size=96),
    }
    kv_cache_config_hybrid = get_kv_cache_configs(
        vllm_config, [kv_cache_specs_hybrid], [mem_per_block_per_layer * 2 * 32]
    )[0]
    assert kv_cache_config_hybrid == KVCacheConfig(
        num_blocks=21,
        kv_cache_tensors=[
            KVCacheTensor(
                size=mem_per_block_per_layer * 3 * 21,
                layers=["layer_1"],
                layer_stride=mem_per_block_per_layer * 3 * 21,
                block_stride=mem_per_block_per_layer,
                blocks_per_slab=3,
            ),
            KVCacheTensor(
                size=mem_per_block_per_layer * 3 * 21,
                layers=["layer_2"],
                layer_stride=mem_per_block_per_layer * 3 * 21,
                block_stride=mem_per_block_per_layer * 3 // 2,
                blocks_per_slab=2,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer_1"], new_kv_cache_layer(head_size=64), blocks_per_slab=3
            ),
            new_kv_cache_group(
                ["layer_2"],
                new_sliding_window_layer(head_size=96),
                blocks_per_slab=2,
            ),
        ],
    )

    # Test num_gpu_blocks_override
    vllm_config.cache_config.num_gpu_blocks_override = 16
    kv_cache_config_override_blocks = get_kv_cache_configs(
        vllm_config, [kv_cache_specs_full], [mem_per_block_per_layer * 2 * 32]
    )[0]
    assert kv_cache_config_override_blocks == KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[
            KVCacheTensor(
                size=mem_per_block_per_layer * 16 * 2,
                layers=["layer_1", "layer_2"],
                layer_stride=mem_per_block_per_layer * 16,
                block_stride=mem_per_block_per_layer,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(["layer_1", "layer_2"], new_kv_cache_layer())
        ],
    )


def _hybrid_layers(num_full: int, num_sliding: int):
    full = [f"layer_{i}" for i in range(num_full)]
    sliding = [f"layer_{i}" for i in range(num_full, num_full + num_sliding)]
    layers = {name: new_kv_cache_layer() for name in full}
    layers |= {name: new_sliding_window_layer() for name in sliding}
    return full, sliding, layers


def test_layer_outer_groups_take_largest_common_divisor_of_layer_counts():
    # Groups of ten leave no region unused, and are the fewest that do.
    full, sliding, layers = _hybrid_layers(20, 30)
    groups = get_kv_cache_groups(_grouping_config(), layers)
    assert [group.layer_names for group in groups] == [
        full[0::2],
        full[1::2],
        sliding[0::3],
        sliding[1::3],
        sliding[2::3],
    ]


def test_layer_outer_split_caps_groups_per_block_table():
    # One-layer groups would waste no region but need 30 sliding-window groups;
    # groups of five are the cheapest within the cap of eight.
    full, sliding, layers = _hybrid_layers(1, 30)
    groups = get_kv_cache_groups(_grouping_config(), layers)
    assert [group.layer_names for group in groups] == [full] + [
        sliding[i::6] for i in range(6)
    ]


def test_block_outer_layers_are_never_split():
    # A block-outer slab is a block of the four sliding-window layers, which
    # holds two blocks of the two full-attention layers.
    config = _grouping_config()
    config.cache_config.kv_cache_layout = "BLNHC"
    full, sliding, layers = _hybrid_layers(2, 4)
    groups = get_kv_cache_groups(config, layers)
    assert [(group.layer_names, group.blocks_per_slab) for group in groups] == [
        (full, 2),
        (sliding, 1),
    ]


def test_get_kv_cache_configs_attention_free():
    kv_cache_specs: dict[str, KVCacheLayerConfig] = {}
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=16))
    vllm_config.cache_config.prefix_cache_retention_interval = None
    kv_cache_configs = get_kv_cache_configs(vllm_config, [kv_cache_specs], [0])
    assert kv_cache_configs == [
        KVCacheConfig(
            num_blocks=1,
            kv_cache_tensors=[],
            kv_cache_groups=[],
        )
    ]


def test_mamba_checkpoint_interval_is_independent_of_slab_packing():
    config = VllmConfig(
        model_config=ModelConfig(model="Qwen/Qwen3.5-0.8B", max_model_len=8192),
        cache_config=CacheConfig(block_size=64, enable_prefix_caching=True),
    )
    config.cache_config.kv_cache_layout = "BLNHC"
    layers = {
        "attn": full_layer(new_kv_cache_spec(block_size=64)),
        "mamba": new_mamba_layer(
            block_size=64,
            shapes=((65536,),),
            dtypes=(torch.float32,),
            enable_prefix_caching=True,
        ),
    }
    groups = get_kv_cache_groups(config, layers)
    assert next(g for g in groups if g.layer_names == ["attn"]).blocks_per_slab == 4
    assert kv_cache_planning.resolve_mamba_block_size(config, [layers]) is None

    other_stage = {"mamba2": new_mamba_layer(block_size=96, enable_prefix_caching=True)}
    assert (
        kv_cache_planning.resolve_mamba_block_size(config, [layers, other_stage]) == 192
    )


def test_packed_groups_glm5_like_hybrid():
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=8192))
    vllm_config.cache_config.kv_cache_layout = "BLHNC"
    kpool, block_size = 4, 1024
    kv_cache_spec: dict[str, KVCacheLayerConfig] = {}
    for i in range(11):
        kv_cache_spec[f"layers.{i}.attn"] = full_layer(
            MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
                block_stride_alignment=32 * 576 * 2,
            )
        )
        kv_cache_spec[f"layers.{i}.indexer"] = full_layer(
            MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=132,
                dtype=torch.uint8,
                tokens_per_state=kpool,
                block_stride_alignment=64 * 132,
            )
        )
        kv_cache_spec[f"layers.{i}.tail"] = CircularBufferManager.layer_config(
            AttentionSpec(
                block_size=kpool,
                num_kv_heads=2,
                head_size=128,
                head_size_v=0,
                dtype=torch.bfloat16,
            )
        )
    for i in range(34):
        kv_cache_spec[f"layers.{i}.kda"] = mamba_layer(
            MambaSpec(
                shapes=((3, 6144), (16, 128, 128)),
                dtypes=(torch.bfloat16, torch.float32),
                block_size=block_size,
            ),
            num_speculative_blocks=0,
        )

    groups = kv_cache_planning.get_kv_cache_groups(vllm_config, kv_cache_spec)
    attn = [g for g in groups if g.manager_cls is FullAttentionManager]
    rings = [g for g in groups if g.manager_cls is CircularBufferManager]
    mamba = [g for g in groups if g.manager_cls is MambaManager]
    assert len(attn) == 1 and len(attn[0].layer_names) == 22
    assert len(rings) == 1 and len(rings[0].layer_names) == 11
    assert len(mamba) == 1 and len(mamba[0].layer_names) == 34

    kv_cache_config = kv_cache_planning.get_kv_cache_config_from_groups(
        vllm_config, groups, num_blocks=16
    )
    # Every group's blocks tile one slab; the attention group puts 3 in it.
    slabs = {
        t.block_stride * t.blocks_per_slab for t in kv_cache_config.kv_cache_tensors
    }
    assert slabs == {kv_cache_planning._pool_bytes_per_slab(vllm_config, groups)}
    assert attn[0].blocks_per_slab == 3
    # Blocks sit a whole number of 32-row MLA pages and 64-state indexer pages
    # apart so both caches can be re-paged for their kernels.
    for tensor in kv_cache_config.kv_cache_tensors:
        assert tensor.block_stride % (32 * 576 * 2) == 0
        assert tensor.block_stride % (64 * 132) == 0


def new_swa_mla_layer(head_size=576, sliding_window=128, model_version=None):
    return sliding_window_layer(
        MLAAttentionSpec(
            block_size=16,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=head_size,
            dtype=torch.float32,
            model_version=model_version,
        ),
        sliding_window,
    )


def new_mla_layer(cache_dtype_str=None, block_size: int = 16):
    return full_layer(new_mla_spec(cache_dtype_str, block_size))


def new_indexer_mla_layer(block_size=16):
    # Sparse-attention indexer k_cache: an MLAAttentionSpec with a much smaller
    # page size than the main MLA attention (uint8, small head), so their pages
    # cannot be unified.
    return full_layer(
        MLAAttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=132, dtype=torch.uint8
        )
    )


def test_mixed_page_size_groups_use_spec_compatibility():
    specs = {}
    for i in range(3):
        specs[f"mla.{i}"] = new_mla_layer()
        specs[f"indexer.{i}"] = new_indexer_mla_layer()
    specs.update({f"swa.{i}": new_swa_mla_layer(head_size=1024) for i in range(5)})

    config = _grouping_config()
    config.cache_config = CacheConfig()
    config.cache_config.kv_cache_layout = "BLNHC"
    groups = get_kv_cache_groups(config, specs)

    assert len(groups) == 2
    assert {name for group in groups for name in group.layer_names} == set(specs)
    assert sorted(len(group.layer_names) for group in groups) == [5, 6]


def _grouping_config():
    config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    config.cache_config.kv_cache_layout = "LBNHC"
    return config


def test_hidden_state_group_preserves_hybrid_prefix_cache_granularity():
    block_size = 544
    full_spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        # AttentionSpec stores both K and V, so this produces a
        # 544 * 1 * (512 + 512) * 2 = 1,114,112-byte page.
        head_size=512,
        dtype=torch.bfloat16,
    )
    mamba_spec = MambaSpec(
        block_size=block_size,
        shapes=((557056,),),
        dtypes=(torch.bfloat16,),
    )
    hidden_spec = HiddenStateCacheSpec(
        block_size=block_size,
        num_kv_heads=3,
        head_size=1024,
        dtype=torch.bfloat16,
    )
    assert full_spec.page_size_bytes == mamba_spec.page_size_bytes

    groups = get_kv_cache_groups(
        _grouping_config(),
        {
            "model.full_attn": full_layer(full_spec),
            "model.mamba": mamba_layer(mamba_spec, enable_prefix_caching=True),
            "cache_only_layers.0": full_layer(hidden_spec),
        },
    )

    hidden_group = next(
        group
        for group in groups
        if isinstance(uniform_spec(group), HiddenStateCacheSpec)
    )
    assert hidden_group.block_size == 544

    kv_cache_config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            block_size=16,
            enable_prefix_caching=True,
            prefix_match_unit=None,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        kv_transfer_config=object(),
    )
    assert kv_cache_utils.resolve_kv_cache_block_sizes(
        kv_cache_config, vllm_config
    ) == (544, 544)


def test_multi_run_layer_compact_strides_place_hoisted_heads():
    """A layer-compact run region is its own dense allocation: under LHBNC the head
    groups sit between the layers and the blocks, so a run's block stride is one head
    group's slice, not the whole page (regression test for setStorage out-of-bounds
    on ROCm hybrid models)."""
    full = new_kv_cache_spec()
    swa = new_sliding_window_layer(sliding_window=full.block_size * 2)
    page = full.page_size_bytes
    assert swa.spec.page_size_bytes == page

    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=16))
    vllm_config.cache_config.kv_cache_layout = "LHBNC"
    config = kv_cache_planning.get_kv_cache_config_from_groups(
        vllm_config,
        [
            new_kv_cache_group(["full.0", "full.1"], full),
            new_kv_cache_group(["swa.0", "swa.1"], swa),
        ],
        num_blocks=16,
    )

    num_blocks = config.num_blocks
    head_group = full.block_size * full.state_content_size_bytes
    for tensor in config.kv_cache_tensors:
        # One head group per block, head groups between the layers and blocks.
        assert tensor.block_stride == head_group
        assert tensor.layer_stride == full.num_heads * num_blocks * head_group
        # The last block of the last layer's last head group must stay within the
        # allocation (the old page-based stride overran it).
        end = (
            tensor.offset
            + tensor.layer_stride * (len(tensor.layers) - 1)
            + (full.num_heads - 1) * num_blocks * head_group
            + tensor.block_stride * (num_blocks - 1)
            + head_group
        )
        assert end <= tensor.size


def test_mla_draft_prefers_standard_layout_when_pages_can_be_unified():
    specs = {
        "target.0.attn": new_mla_layer(),
        "draft.0": new_sliding_window_layer(num_kv_heads=1, head_size=288),
    }
    assert len({lc.spec.page_size_bytes for lc in specs.values()}) == 1

    groups = get_kv_cache_groups(_grouping_config(), specs)

    assert len(groups) == 2
    assert {group.manager_cls for group in groups} == {
        FullAttentionManager,
        SlidingWindowManager,
    }


@pytest.mark.parametrize("draft_dcp_sharded", [True, False])
def test_windowed_dspark_draft_keeps_its_dcp_layout(draft_dcp_sharded):
    """A windowed DSpark draft next to a sparse MLA target gets its own group,
    replicated when the draft runs at DCP=1."""
    target = new_mla_layer(cache_dtype_str="fp8_ds_mla", block_size=64)
    draft = sliding_window_layer(
        replace(
            new_mla_spec(block_size=64),
            dtype=torch.bfloat16,
            dcp_sharded=draft_dcp_sharded,
        ),
        sliding_window=36,
    )
    specs = {
        "target.0.attn": target,
        "target.0.indexer.k_cache": new_indexer_mla_layer(block_size=64),
        "target.1.attn": target,
        "draft.2.attn": draft,
        "draft.3.attn": draft,
    }
    config = _grouping_config()
    # The DSA indexer backend only supports BLHNC.
    config.cache_config.kv_cache_layout = "BLHNC"
    groups = get_kv_cache_groups(config, specs)
    assert [g.layer_names for g in groups] == [
        ["target.0.attn", "target.0.indexer.k_cache", "target.1.attn"],
        ["draft.2.attn", "draft.3.attn"],
    ]
    assert [g.dcp_sharded for g in groups] == [True, draft_dcp_sharded]


def test_auto_fit_max_model_len():
    """Test that max_model_len=-1 auto-fits to available GPU memory."""
    # Create config with original_max_model_len=-1 to trigger auto-fit
    model_config = ModelConfig(max_model_len=1024)
    # Simulate the user passing -1 by setting original_max_model_len
    model_config.original_max_model_len = -1
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"

    mem_per_block_per_layer = 16 * 2 * 64 * 4 * 2  # 16KB per block per layer
    kv_cache_specs = {
        "layer_1": new_kv_cache_layer(),
        "layer_2": new_kv_cache_layer(),
    }

    # With enough memory, max_model_len stays at the derived max
    large_available_memory = mem_per_block_per_layer * 2 * 1024  # plenty of memory
    _kv_cache_configs = get_kv_cache_configs(
        vllm_config, [kv_cache_specs], [large_available_memory]
    )
    assert vllm_config.model_config.max_model_len == 1024

    # Reset for next test
    model_config = ModelConfig(max_model_len=1024)
    model_config.original_max_model_len = -1
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"

    # With limited memory, max_model_len should be reduced
    # Need memory for at least max_model_len tokens
    # 32 blocks worth of memory for 2 layers = can fit 32*16=512 tokens
    limited_memory = mem_per_block_per_layer * 2 * 32
    _kv_cache_configs = get_kv_cache_configs(
        vllm_config, [kv_cache_specs], [limited_memory]
    )
    # Should be reduced to fit in memory
    assert vllm_config.model_config.max_model_len < 1024
    assert vllm_config.model_config.max_model_len > 0


def test_auto_fit_max_model_len_with_hybrid():
    """Test that auto-fit works with hybrid KV cache specs."""
    # Create config with original_max_model_len=-1 to trigger auto-fit
    model_config = ModelConfig(max_model_len=8192)
    # Simulate the user passing -1 by setting original_max_model_len
    model_config.original_max_model_len = -1
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    # Without prefix caching a Mamba layer holds 1 + gamma blocks.
    vllm_config.cache_config.enable_prefix_caching = False

    mem_per_block_per_layer = 16 * 2 * 64 * 4 * 2  # 16KB per block per layer
    gamma = 2
    kv_cache_specs = {
        "layer_1": new_mamba_layer(num_speculative_blocks=gamma),
        "layer_2": new_kv_cache_layer(),
    }

    # One extra block on top of what a 1024-token request needs: the pool
    # reserves one block as the null block.
    available_memory = mem_per_block_per_layer * (1024 // 16 + 1 + gamma + 1)
    _kv_cache_configs = get_kv_cache_configs(
        vllm_config, [kv_cache_specs], [available_memory]
    )
    assert vllm_config.model_config.max_model_len == 1024


def test_auto_fit_max_model_len_not_triggered():
    """Test that auto-fit is not triggered when original_max_model_len is not -1."""
    model_config = ModelConfig(max_model_len=16)
    # original_max_model_len should be None by default, not -1
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"

    mem_per_block_per_layer = 16 * 2 * 64 * 4 * 2
    kv_cache_specs = {
        "layer_1": new_kv_cache_layer(),
        "layer_2": new_kv_cache_layer(),
    }

    # This should work normally without auto-fit
    _kv_cache_configs = get_kv_cache_configs(
        vllm_config, [kv_cache_specs], [mem_per_block_per_layer * 2 * 32]
    )
    assert vllm_config.model_config.max_model_len == 16


def test_auto_fit_max_model_len_respects_num_gpu_blocks_override():
    """Auto-fit must size max_model_len against the override-clamped pool, not
    the raw `available_memory`. Without this, auto-fit could pick a
    max_model_len that no longer fits once `num_gpu_blocks_override` is applied.
    """
    model_config = ModelConfig(max_model_len=16384)
    model_config.original_max_model_len = -1  # request auto-fit
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    # Cap the cache to 32 blocks regardless of available memory.
    vllm_config.cache_config.num_gpu_blocks_override = 32

    mem_per_block_per_layer = 16 * 2 * 64 * 4 * 2
    kv_cache_specs = {
        "layer_1": new_kv_cache_layer(),  # block_size=16
        "layer_2": new_kv_cache_layer(),
    }
    # Plenty of raw memory (1024 blocks per layer would fit max_model_len=16384).
    large_available_memory = mem_per_block_per_layer * 2 * 1024

    get_kv_cache_configs(vllm_config, [kv_cache_specs], [large_available_memory])

    # 32 blocks * block_size 16 = 512 token slots, so max_model_len must
    # auto-fit at or below that.
    assert 0 < vllm_config.model_config.max_model_len <= 32 * 16


def test_check_enough_kv_cache_memory_respects_num_gpu_blocks_override():
    """Admission check must use the override-clamped pool size, not raw
    `available_memory`. Without this, startup could accept a max_model_len
    that does not actually fit in `num_gpu_blocks_override` blocks.
    """
    model_config = ModelConfig(max_model_len=16384)
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    # 32 blocks is far too small for max_model_len=16384 (would need 1024).
    vllm_config.cache_config.num_gpu_blocks_override = 32

    mem_per_block_per_layer = 16 * 2 * 64 * 4 * 2
    kv_cache_specs = {
        "layer_1": new_kv_cache_layer(),
        "layer_2": new_kv_cache_layer(),
    }
    # Plenty of raw memory: a bytes-only check against this would pass.
    large_available_memory = mem_per_block_per_layer * 2 * 1024

    with pytest.raises(ValueError, match="max seq len"):
        get_kv_cache_configs(vllm_config, [kv_cache_specs], [large_available_memory])


def test_unify_hybrid_kv_cache_specs():
    # 1. has_full_attention and has_sliding_window
    before_spec_1 = new_kv_cache_layer(block_size=64)
    before_spec_2 = new_sliding_window_layer(
        block_size=16, page_size_padded=32 * 1024, sliding_window=1024
    )
    kv_cache_spec = {
        "layer_1": before_spec_1,
        "layer_2": before_spec_2,
    }
    kv_cache_spec["draft_layer_1"] = replace(
        before_spec_1, spec=replace(before_spec_1.spec, dcp_sharded=False)
    )
    kv_cache_spec["draft_layer_2"] = replace(
        before_spec_2,
        spec=replace(before_spec_2.spec, dcp_sharded=False),
    )
    kv_cache_planning.unify_hybrid_kv_cache_specs(kv_cache_spec)
    expected_spec_1 = new_kv_cache_layer(block_size=64)
    expected_spec_2 = new_kv_cache_layer(block_size=64, page_size_padded=64 * 1024)
    assert kv_cache_spec["layer_1"] == expected_spec_1
    assert kv_cache_spec["layer_2"] == expected_spec_2
    assert kv_cache_spec["layer_2"].spec.page_size_bytes == 64 * 1024
    assert kv_cache_spec["draft_layer_2"] == replace(
        expected_spec_2, spec=replace(expected_spec_2.spec, dcp_sharded=False)
    )

    # 2. has_full_attention and has_chunked_local_attention
    before_spec_1 = new_kv_cache_layer()
    before_spec_2 = new_chunked_local_attention_layer(
        page_size_padded=32 * 1024, attention_chunk_size=512
    )
    kv_cache_spec = {
        "layer_1": before_spec_1,
        "layer_2": before_spec_2,
    }
    kv_cache_planning.unify_hybrid_kv_cache_specs(kv_cache_spec)
    expected_spec_1 = new_kv_cache_layer()
    expected_spec_2 = new_kv_cache_layer(page_size_padded=32 * 1024)

    assert kv_cache_spec["layer_1"] == expected_spec_1
    assert kv_cache_spec["layer_2"] == expected_spec_2

    # 3. has_full_attention, has_sliding_window and has_chunked_local_attention
    before_spec_1 = new_kv_cache_layer()
    before_spec_2 = new_sliding_window_layer(
        page_size_padded=32 * 1024, sliding_window=1024
    )
    before_spec_3 = new_chunked_local_attention_layer(
        page_size_padded=32 * 1024, attention_chunk_size=512
    )
    kv_cache_spec = {
        "layer_1": before_spec_1,
        "layer_2": before_spec_2,
        "layer_3": before_spec_3,
    }
    kv_cache_planning.unify_hybrid_kv_cache_specs(kv_cache_spec)
    expected_spec_1 = new_kv_cache_layer()
    expected_spec_2 = new_kv_cache_layer(page_size_padded=32 * 1024)
    expected_spec_3 = new_kv_cache_layer(page_size_padded=32 * 1024)
    assert kv_cache_spec["layer_1"] == expected_spec_1
    assert kv_cache_spec["layer_2"] == expected_spec_2
    assert kv_cache_spec["layer_3"] == expected_spec_3

    # 4. No full attention layer, should not convert
    kv_cache_spec = {
        "layer_1": new_sliding_window_layer(sliding_window=1024),
        "layer_2": new_chunked_local_attention_layer(attention_chunk_size=512),
    }

    with pytest.raises(ValueError):
        kv_cache_planning.unify_hybrid_kv_cache_specs(kv_cache_spec)

    # Replicated Mamba state still requires the hybrid cache manager.
    kv_cache_spec = {"attention": new_kv_cache_layer(), "mamba": new_mamba_layer()}
    with pytest.raises(ValueError):
        kv_cache_planning.unify_hybrid_kv_cache_specs(kv_cache_spec)


def test_unify_hybrid_promotes_manager_and_keeps_spec_class():
    """Promotion swaps only the manager policy: the layer keeps its layout class
    (here MLA), so the attention backend still sees the same cache layout."""
    swa_mla = new_swa_mla_layer()
    layers = {"full": new_mla_layer(), "swa": swa_mla}

    kv_cache_planning.unify_hybrid_kv_cache_specs(layers)

    promoted = layers["swa"]
    assert promoted.manager_cls is FullAttentionManager
    assert promoted.manager_config == FullAttentionManager.config()
    assert type(promoted.spec) is type(swa_mla.spec) is MLAAttentionSpec
    assert promoted.spec == swa_mla.spec


def test_unify_hybrid_rejects_same_step_hits_false():
    """A sliding-window group with `same_step_hits=False` (Inkling's short conv)
    cannot be promoted to `FullAttentionManager`: keeping every block does not
    remove the single-launch read/write race, so disabling HMA must fail closed
    rather than silently dropping `same_step_hits=False`."""
    conv = sliding_window_layer(
        new_kv_cache_spec(num_kv_heads=1, head_size=64, dtype=torch.bfloat16),
        sliding_window=4,
        same_step_hits=False,
    )
    layers = {
        "full": new_kv_cache_layer(dtype=torch.bfloat16),
        "swa": new_sliding_window_layer(sliding_window=1024, dtype=torch.bfloat16),
        "conv": conv,
    }
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = True
    with pytest.raises(ValueError, match="Failed to promote local KV cache specs"):
        get_kv_cache_groups(vllm_config, layers)

    # A model whose layers are all `same_step_hits=False` already shares one
    # block table and keeps its `SlidingWindowManager` intact.
    conv_only = {"conv_0": conv, "conv_1": conv}
    groups = get_kv_cache_groups(vllm_config, conv_only)
    assert len(groups) == 1
    assert groups[0].manager_cls is SlidingWindowManager
    assert isinstance(groups[0].manager_config.params, SlidingWindowManager.Params)
    assert groups[0].manager_config.params.same_step_hits is False


@pytest.mark.parametrize("use_override", [True, False])
def test_kv_cache_reserves_null_block_for_max_model_len(use_override):
    """A KV cache sized to exactly the blocks a max_model_len request needs must
    be rejected. BlockPool keeps one block as the null block, so only
    num_blocks - 1 are usable; accepting num_blocks == needed would leave the
    request unschedulable and hang the engine. Covers both the
    num_gpu_blocks_override path and the memory-derived block count.
    """
    block_size = 16
    max_model_len = 512  # needs 512 / 16 = 32 blocks
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=max_model_len))
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    spec = new_kv_cache_spec(block_size=block_size)

    # 32 blocks -> only 31 usable after the null block: one short -> reject.
    if use_override:
        # Ample raw memory; the override alone constrains the block count.
        vllm_config.cache_config.num_gpu_blocks_override = 32
        available_memory = [spec.page_size_bytes * 1024]
    else:
        available_memory = [spec.page_size_bytes * 32]

    with pytest.raises(ValueError, match="max seq len"):
        get_kv_cache_configs(
            vllm_config, [{"layer1": full_layer(spec)}], available_memory
        )

    # 33 blocks -> 32 usable after the null block -> accept.
    if use_override:
        vllm_config.cache_config.num_gpu_blocks_override = 33
    else:
        available_memory = [spec.page_size_bytes * 33]
    configs = get_kv_cache_configs(
        vllm_config, [{"layer1": full_layer(spec)}], available_memory
    )
    assert configs[0].num_blocks == 33


def test_auto_fit_max_model_len_reserves_null_block():
    """Auto-fit (max_model_len=-1) must size max_model_len against usable
    blocks, not the total pool. With memory for exactly 64 blocks, one is the
    null block, so auto-fit must settle on 63 * block_size; picking the full
    pool would leave a max-length request unschedulable and hang the engine.
    """
    block_size = 16
    model_config = ModelConfig(max_model_len=1024)
    model_config.original_max_model_len = -1
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    spec = new_kv_cache_spec(block_size=block_size)

    # Exactly the 1024 / 16 = 64 blocks a full-length request would need.
    available_memory = [spec.page_size_bytes * 64]

    get_kv_cache_configs(vllm_config, [{"layer1": full_layer(spec)}], available_memory)

    assert vllm_config.model_config.max_model_len == 63 * block_size


@pytest.mark.parametrize(
    ("method", "num_lookahead_tokens"),
    [("dflash", 4), ("dspark", 3), ("eagle", None)],
)
def test_dflash_drafter_sliding_window_layers_back_only_their_tail(
    method, num_lookahead_tokens
):
    """Only a DFlash-family drafter's own sliding-window layers get the
    tail-only manager."""
    from vllm.config import set_current_vllm_config
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackend

    config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    config.cache_config.kv_cache_layout = "BLHNC"
    config.speculative_config = fake_speculative_config(
        method=method,
        num_speculative_tokens=3,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(), architectures=[]
        ),
        use_dspark=lambda: method == "dspark",
        use_multi_module_mtp=lambda: False,
        parallel_drafting=False,
        prefill_context_kv_only=False,
    )
    with set_current_vllm_config(config):
        target = Attention(
            num_heads=1,
            head_size=64,
            scale=0.125,
            cache_config=config.cache_config,
            per_layer_sliding_window=64,
            prefix="layers.1",
            attn_backend=CPUAttentionBackend,
        )
        draft = Attention(
            num_heads=1,
            head_size=64,
            scale=0.125,
            cache_config=config.cache_config,
            per_layer_sliding_window=64,
            prefix="draft.0",
            attn_backend=CPUAttentionBackend,
        )
        draft.is_draft_layer = True
        target_layer = target.get_kv_cache_config(config)
        draft_layer = draft.get_kv_cache_config(config)
    assert target_layer is not None and draft_layer is not None
    layers = {
        "layers.0": full_layer(new_kv_cache_spec()),
        "layers.1": target_layer,
        "draft.0": draft_layer,
    }
    configs = get_kv_cache_configs(config, [layers], [2**30])
    manager_config_by_layer = {
        name: group.manager_config
        for group in generate_scheduler_kv_cache_config(configs).kv_cache_groups
        for name in group.layer_names
    }

    assert manager_config_by_layer["layers.1"].manager_cls is SlidingWindowManager
    draft_config = manager_config_by_layer["draft.0"]
    if num_lookahead_tokens is None:
        assert draft_config.manager_cls is SlidingWindowManager
        return
    assert draft_config.manager_cls is DFlashSlidingWindowManager
    params = draft_config.params
    assert isinstance(params, DFlashSlidingWindowManager.Params)
    assert params.num_speculative_tokens == 3
    assert params.max_in_flight_steps == config.max_concurrent_batches
    assert params.num_lookahead_tokens == num_lookahead_tokens


_GQA_SPEC = AttentionSpec(
    block_size=16, num_kv_heads=8, head_size=64, dtype=torch.float32
)


_GQA_SWA_LAYER = sliding_window_layer(_GQA_SPEC, sliding_window=128)


@pytest.mark.parametrize(
    "specs,expected",
    [
        pytest.param({"l.0": new_mla_layer(), "l.1": new_mla_layer()}, 4, id="mla"),
        pytest.param(
            {
                "l.0": new_mla_layer(),
                "l.1": new_mla_layer(),
                "s.0": new_swa_mla_layer(),
                "s.1": new_swa_mla_layer(),
            },
            4,
            id="mla-and-swa-mla",
        ),
        pytest.param(
            {"l.0": full_layer(_GQA_SPEC), "l.1": full_layer(_GQA_SPEC)}, 1, id="gqa"
        ),
        pytest.param(
            {"l.0": new_mla_layer(), "l.1": full_layer(_GQA_SPEC)},
            1,
            id="mla-and-gqa-uniform-group",
        ),
        pytest.param(
            {
                "l.0": new_mla_layer(),
                "l.1": new_mla_layer(),
                "s.0": _GQA_SWA_LAYER,
                "s.1": _GQA_SWA_LAYER,
            },
            1,
            id="mla-and-gqa-swa",
        ),
    ],
)
def test_kv_tp_replicas(monkeypatch, specs, expected):
    """Resolved per layer before scheduler flattening hides mixed groups."""
    from vllm.config import ParallelConfig
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "device_count", lambda: 4)
    parallel_config = ParallelConfig(tensor_parallel_size=4)
    vllm_config = VllmConfig(
        model_config=ModelConfig(max_model_len=16), parallel_config=parallel_config
    )
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    mem = sum(lc.spec.page_size_bytes for lc in specs.values()) * 10
    configs = get_kv_cache_configs(vllm_config, [specs], [mem])
    assert configs[0].kv_tp_replicas == expected
    scheduler = generate_scheduler_kv_cache_config(configs)
    assert scheduler.kv_tp_replicas == expected


@pytest.mark.parametrize(
    "specs,tp_size,dcp_size,expected",
    [
        pytest.param([new_mla_spec()], 8, 1, 8, id="mla"),
        pytest.param([new_mla_spec()], 8, 2, 1, id="mla-dcp"),
        pytest.param(
            [replace(new_mla_spec(), max_tp_shards=None)], 8, 1, 1, id="mla-unset"
        ),
        pytest.param([replace(_GQA_SPEC, max_tp_shards=2)], 8, 1, 4, id="gqa-partial"),
        pytest.param([replace(_GQA_SPEC, max_tp_shards=8)], 4, 1, 1, id="gqa-sharded"),
        pytest.param(
            [new_mla_spec(), replace(_GQA_SPEC, max_tp_shards=4)],
            8,
            1,
            2,
            id="mla-and-gqa-partial",
        ),
        pytest.param(
            [
                HiddenStateCacheSpec(
                    block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float32
                )
            ],
            8,
            1,
            1,
            id="hidden-state",
        ),
    ],
)
def test_kv_cache_groups_tp_replicas(specs, tp_size, dcp_size, expected):
    """Replicas are the gcd of each layer's tp_size // max_tp_shards."""
    groups = [new_kv_cache_group([f"l.{i}"], spec) for i, spec in enumerate(specs)]
    assert kv_cache_groups_tp_replicas(groups, tp_size, dcp_size) == expected


def test_shrink_kv_cache_configs_keeps_tensors_and_checks_fit():
    """Shrinking to the measured block count lowers `num_blocks` and the
    tensors' sizes; their placements keep describing the reserved capacity.
    A count too small for `max_model_len` is rejected."""
    spec = new_kv_cache_spec()
    vllm_config = VllmConfig(
        model_config=ModelConfig(max_model_len=spec.block_size * 4)
    )
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    groups = [new_kv_cache_group(["layer.0", "layer.1"], spec)]
    config = kv_cache_planning.get_kv_cache_config_from_groups(
        vllm_config, groups, num_blocks=16
    )
    scheduler_config = generate_scheduler_kv_cache_config([config])
    assert config.num_blocks == 16
    tensors_before = copy.deepcopy(config.kv_cache_tensors)

    kv_cache_planning.shrink_kv_cache_configs(
        vllm_config, [config, scheduler_config], 10
    )
    assert config.num_blocks == 10
    assert scheduler_config.num_blocks == 10
    assert config.kv_cache_tensors == [
        replace(tensor, size=tensor.size * 10 // 16) for tensor in tensors_before
    ]

    # 4 blocks are needed for max_model_len plus the null block.
    with pytest.raises(ValueError, match="max seq len"):
        kv_cache_planning.shrink_kv_cache_configs(vllm_config, [config], 4)
    kv_cache_planning.shrink_kv_cache_configs(vllm_config, [config], 5)
    assert config.num_blocks == 5


def test_finalize_extensible_kv_cache_keeps_measured_count():
    """The smallest count measured across ranks becomes every config's
    num_blocks, not rounded to granules."""
    from vllm.v1.worker.worker_base import CompilationTimes

    spec = new_kv_cache_spec()
    vllm_config = VllmConfig(
        model_config=ModelConfig(max_model_len=spec.block_size * 4)
    )
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    groups = [new_kv_cache_group(["layer.0", "layer.1"], spec)]
    capacity = 1000
    config = kv_cache_planning.get_kv_cache_config_from_groups(
        vllm_config, groups, num_blocks=capacity
    )
    scheduler_config = generate_scheduler_kv_cache_config([config])

    measured = [
        CompilationTimes(0.0, 0.0, num_kv_blocks=num_blocks)
        for num_blocks in (999, 997)
    ]
    assert (
        kv_cache_planning.finalize_extensible_kv_cache(
            vllm_config, [config], scheduler_config, measured
        )
        == 997
    )
    assert config.num_blocks == scheduler_config.num_blocks == 997
    assert vllm_config.cache_config.num_gpu_blocks == 997


def test_finalize_extensible_kv_cache_refits_auto_max_model_len():
    """With `--max-model-len auto`, the context length fitted to the reserved
    capacity is fitted again to the count measured after warmup, instead of
    failing startup."""
    from vllm.v1.worker.worker_base import CompilationTimes

    spec = new_kv_cache_spec()
    model_config = ModelConfig(max_model_len=spec.block_size * 16)
    model_config.original_max_model_len = -1
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    groups = [new_kv_cache_group(["layer.0", "layer.1"], spec)]
    config = kv_cache_planning.get_kv_cache_config_from_groups(
        vllm_config, groups, num_blocks=32
    )
    scheduler_config = generate_scheduler_kv_cache_config([config])

    measured = [CompilationTimes(0.0, 0.0, num_kv_blocks=9)]
    kv_cache_planning.finalize_extensible_kv_cache(
        vllm_config, [config], scheduler_config, measured
    )
    # 8 usable blocks besides the null block.
    assert vllm_config.model_config.max_model_len == spec.block_size * 8
    assert config.num_blocks == 9


@pytest.mark.parametrize("short", [True, False])
def test_finalize_extensible_kv_cache_auto_max_model_len_warns_when_short(
    short, monkeypatch, caplog_vllm
):
    """A re-fit length below AUTO_FIT_SHORT_MAX_MODEL_LEN is a warning that says
    what gets rejected; a longer one is logged at info."""
    from vllm.v1.worker.worker_base import CompilationTimes

    spec = new_kv_cache_spec()
    fitted = spec.block_size * 8
    monkeypatch.setattr(
        kv_cache_planning,
        "AUTO_FIT_SHORT_MAX_MODEL_LEN",
        fitted + 1 if short else fitted,
    )
    model_config = ModelConfig(max_model_len=spec.block_size * 16)
    model_config.original_max_model_len = -1
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    groups = [new_kv_cache_group(["layer.0", "layer.1"], spec)]
    config = kv_cache_planning.get_kv_cache_config_from_groups(
        vllm_config, groups, num_blocks=32
    )
    scheduler_config = generate_scheduler_kv_cache_config([config])

    caplog_vllm.clear()
    measured = [CompilationTimes(0.0, 0.0, num_kv_blocks=9)]
    kv_cache_planning.finalize_extensible_kv_cache(
        vllm_config, [config], scheduler_config, measured
    )
    assert vllm_config.model_config.max_model_len == fitted
    records = [
        r for r in caplog_vllm.records if "auto reduced max_model_len" in r.getMessage()
    ]
    assert len(records) == 1
    message = records[0].getMessage()
    assert f"to {fitted} (" in message
    if short:
        assert records[0].levelname == "WARNING"
        assert f"longer than {fitted} tokens will be rejected" in message
        assert "gpu_memory_utilization" in message
    else:
        assert records[0].levelname == "INFO"


def test_finalize_extensible_kv_cache_auto_max_model_len_no_room():
    """When CUDA graphs and warmup leave no KV cache blocks, the auto-fit error
    points at what the user can change, not at max_model_len."""
    from vllm.v1.worker.worker_base import CompilationTimes

    spec = new_kv_cache_spec()
    model_config = ModelConfig(max_model_len=spec.block_size * 16)
    model_config.original_max_model_len = -1
    vllm_config = VllmConfig(model_config=model_config)
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    groups = [new_kv_cache_group(["layer.0", "layer.1"], spec)]
    config = kv_cache_planning.get_kv_cache_config_from_groups(
        vllm_config, groups, num_blocks=32
    )
    scheduler_config = generate_scheduler_kv_cache_config([config])

    # Only the null block fits.
    measured = [CompilationTimes(0.0, 0.0, num_kv_blocks=1)]
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        kv_cache_planning.finalize_extensible_kv_cache(
            vllm_config, [config], scheduler_config, measured
        )


def test_shrink_kv_cache_configs_leaves_host_resident_tensors():
    """HiSparse's host pool is sized by its own block count, not the device
    pool's, so the measured shrink leaves host-resident tensors as is."""
    spec = new_kv_cache_spec()
    vllm_config = VllmConfig(
        model_config=ModelConfig(max_model_len=spec.block_size * 4)
    )
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    groups = [new_kv_cache_group(["layer.0", "layer.1"], spec)]
    config = kv_cache_planning.get_kv_cache_config_from_groups(
        vllm_config, groups, num_blocks=16
    )
    host_tensor = KVCacheTensor(
        size=16 * 3000,
        layers=["host.0"],
        layer_stride=16 * 3000,
        block_stride=3000,
        host_resident=True,
    )
    config.kv_cache_tensors.insert(0, host_tensor)

    kv_cache_planning.shrink_kv_cache_configs(vllm_config, [config], 10)
    assert config.num_blocks == 10
    assert config.kv_cache_tensors[0] == host_tensor
    assert config.kv_cache_tensors[1].size == 2 * spec.page_size_bytes * 10
