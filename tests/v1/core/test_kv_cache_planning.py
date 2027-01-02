# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
    plan_kv_cache,
    sliding_window_layer,
    uniform_spec,
)
from tests.v1.kv_connector.unit.utils import as_single_stage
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
    kv_cache_groups_tp_replicas,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    HiSparseDeviceManager,
    HiSparseHotManager,
    MambaManager,
    SlidingWindowManager,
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
            max_dcp_size=1,
            world_size=2 if shared_host_pool else 1,
            distributed_executor_backend="mp",
        ),
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=None,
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
            parallel_config=SimpleNamespace(max_dcp_size=1),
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
            max_dcp_size=1,
            world_size=2,
            distributed_executor_backend="mp",
        ),
        cache_config=SimpleNamespace(
            prefix_cache_retention_interval=None,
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
    assert {tuple(group.layer_names) for group in hot_groups} == {
        (f"{name}.hisparse_hot",) for name in host_names
    }
    # One decode query plus one selection's LRU slack: 70 rows occupy five
    # 16-token blocks, without reducing the 35 selected token slots.
    assert all(
        group.manager_config == HiSparseHotManager.config(blocks_per_request=5)
        for group in hot_groups
    )


@pytest.mark.parametrize(
    "max_model_len,num_gpu_blocks,ok",
    [
        (8192, 160, False),
        (8192, 1000, True),
        (32768, 656, False),
        (32768, 657, True),
        (-1, 657, True),
    ],
)
def test_hisparse_pool_must_fit_max_model_len(
    monkeypatch, max_model_len, num_gpu_blocks, ok
):
    """Each device group takes its own blocks from HiSparse's shared GPU pool,
    so a pool that fits only the indexer pages must be rejected at startup.
    Device pages are capped at the in-flight window: at 32768 tokens with 2048
    in flight, one request needs 512 indexer + 4 x 32 device + 16 hot blocks,
    plus the null block. Auto-fit (-1) must pick a length that passes the same
    check."""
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
    vllm_config.parallel_config.pipeline_parallel_size = 2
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

    # When divided into multiple KVCacheGroups, need to ensure the number of
    # layers per group is similar.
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
    vllm_config.parallel_config.pipeline_parallel_size = 2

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


def test_kv_cache_group_for_layers():
    layer_a = new_kv_cache_layer()
    layer_b = new_kv_cache_layer(num_kv_heads=4)

    group = new_kv_cache_group(["layer1", "layer2", "layer3"], layer_a)
    projected = group.for_layers({"layer1": layer_a, "layer2": layer_a})
    assert projected.layer_names == ["layer1", "layer2"]
    assert uniform_spec(projected) is layer_a.spec

    projected = group.for_layers({"layer4": layer_a})
    assert projected.layer_names == []
    assert projected.manager_config == group.manager_config

    mixed_group = KVCacheGroup.from_layers(
        {"layer1": layer_a, "layer2": layer_b, "layer3": layer_a}
    )
    projected = mixed_group.for_layers({"layer1": layer_a, "layer3": layer_a})
    assert projected.layer_names == ["layer1", "layer3"]
    assert projected.kv_cache_specs == {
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

    kv_cache_config, _ = plan_kv_cache(vllm_config, layer_configs, [2**30] * 4)
    stages = kv_cache_config.pipeline_stages

    page = kv_cache_planning._get_layer_block_stride(layer.spec)
    assert [stage.bytes_per_block for stage in stages] == [2 * page, 3 * page]
    assert stages[1].layers == frozenset(stage1)


def test_workers_share_the_whole_model_stages():
    """The scheduler's config holds every layer and no tensors, each worker's
    its PP stage's layers and tensors, and all share the whole model's groups
    and stages, so whole-model facts read the same on every stage, even one
    holding no layer of some kind."""
    attn = new_kv_cache_spec()
    mamba = MambaSpec(
        block_size=attn.block_size,
        shapes=((attn.page_size_bytes // 4,),),
        dtypes=(torch.float32,),
    )
    stage0 = {"attn0": full_layer(attn), "attn1": full_layer(attn)}
    stage1 = {"attn2": full_layer(attn), "mamba": mamba_layer(mamba)}
    layer_configs = [stage0, stage0, stage1, stage1]
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=512))
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    vllm_config.parallel_config.pipeline_parallel_size = 2

    kv_cache_config, worker_configs = plan_kv_cache(
        vllm_config, layer_configs, [2**30] * 4
    )

    assert sorted(
        name for group in kv_cache_config.kv_cache_groups for name in group.layer_names
    ) == ["attn0", "attn1", "attn2", "mamba"]
    assert kv_cache_config.kv_cache_tensors == []
    for config, layers in zip(worker_configs, layer_configs, strict=True):
        assert config.pipeline_stages is kv_cache_config.pipeline_stages
        assert config.kv_cache_layout == "LBNHC"
        assert config.global_kv_cache_groups == tuple(kv_cache_config.kv_cache_groups)
        assert {
            name for tensor in config.kv_cache_tensors for name in tensor.layers
        } == set(layers)
        assert {
            name for group in config.kv_cache_groups for name in group.layer_names
        } == set(layers)
    assert not worker_configs[0].has_mamba_layers
    assert kv_cache_config.has_mamba_layers


def test_kv_cache_config_skips_uniform_group_owned_by_other_pp_stage():
    """A PP stage that owns none of a group's layers keeps the group, but must
    not allocate cache for the other stage's layers."""
    spec_a = new_kv_cache_spec()
    spec_b = new_kv_cache_spec(num_kv_heads=4)
    global_groups = [
        new_kv_cache_group(["layer1", "layer2"], spec_a),
        new_kv_cache_group(["layer3"], spec_b),
    ]
    groups = [group.for_layers({"layer2"}) for group in global_groups]
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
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
    caches = allocate_kv_cache(
        cache_config, torch.device("cpu"), KVCacheLayout.BLHNC, [64] * len(groups)
    )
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

    # 2 full + 4 sliding, 2 layers per group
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

    # 3 full + 7 sliding, pad to 3 full + 9 sliding
    kv_cache_specs_hybrid = {
        "layer_1": new_kv_cache_layer(),
        "layer_2": new_kv_cache_layer(),
        "layer_3": new_kv_cache_layer(),
        "layer_4": new_sliding_window_layer(),
        "layer_5": new_sliding_window_layer(),
        "layer_6": new_sliding_window_layer(),
        "layer_7": new_sliding_window_layer(),
        "layer_8": new_sliding_window_layer(),
        "layer_9": new_sliding_window_layer(),
        "layer_10": new_sliding_window_layer(),
    }
    kv_cache_config_hybrid = get_kv_cache_configs(
        vllm_config, [kv_cache_specs_hybrid], [mem_per_block_per_layer * 3 * 32]
    )[0]
    assert kv_cache_config_hybrid == KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[
            KVCacheTensor(
                size=mem_per_block_per_layer * 32 * 3,
                layers=["layer_1", "layer_2", "layer_3"],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer,
            ),
            KVCacheTensor(
                size=mem_per_block_per_layer * 32 * 3,
                layers=["layer_4", "layer_7", "layer_10"],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer,
            ),
            KVCacheTensor(
                size=mem_per_block_per_layer * 32 * 3,
                layers=["layer_5", "layer_8"],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer,
            ),
            KVCacheTensor(
                size=mem_per_block_per_layer * 32 * 3,
                layers=["layer_6", "layer_9"],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(["layer_1", "layer_2", "layer_3"], new_kv_cache_layer()),
            new_kv_cache_group(
                ["layer_4", "layer_7", "layer_10"], new_sliding_window_layer()
            ),
            new_kv_cache_group(["layer_5", "layer_8"], new_sliding_window_layer()),
            new_kv_cache_group(["layer_6", "layer_9"], new_sliding_window_layer()),
        ],
    )

    # 6 full + 5 sliding, pad to 6 full + 6 sliding. This is a typical case for gpt-oss
    # eagle where there is only one more full attention layer than sliding window layers
    kv_cache_specs_hybrid = {
        "layer_1": new_kv_cache_layer(),
        "layer_2": new_kv_cache_layer(),
        "layer_3": new_kv_cache_layer(),
        "layer_4": new_kv_cache_layer(),
        "layer_5": new_kv_cache_layer(),
        "layer_6": new_kv_cache_layer(),
        "layer_7": new_sliding_window_layer(),
        "layer_8": new_sliding_window_layer(),
        "layer_9": new_sliding_window_layer(),
        "layer_10": new_sliding_window_layer(),
        "layer_11": new_sliding_window_layer(),
    }

    kv_cache_config_hybrid = get_kv_cache_configs(
        vllm_config, [kv_cache_specs_hybrid], [mem_per_block_per_layer * 6 * 32]
    )[0]
    print(kv_cache_config_hybrid)
    assert kv_cache_config_hybrid == KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[
            KVCacheTensor(
                size=mem_per_block_per_layer * 32 * 6,
                layers=[
                    "layer_1",
                    "layer_2",
                    "layer_3",
                    "layer_4",
                    "layer_5",
                    "layer_6",
                ],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer,
            ),
            KVCacheTensor(
                size=mem_per_block_per_layer * 32 * 6,
                layers=["layer_7", "layer_8", "layer_9", "layer_10", "layer_11"],
                layer_stride=mem_per_block_per_layer * 32,
                block_stride=mem_per_block_per_layer,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer_1", "layer_2", "layer_3", "layer_4", "layer_5", "layer_6"],
                new_kv_cache_layer(),
            ),
            new_kv_cache_group(
                ["layer_7", "layer_8", "layer_9", "layer_10", "layer_11"],
                new_sliding_window_layer(),
            ),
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

    # Different hidden size and different type, align by different block size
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
                block_stride=mem_per_block_per_layer,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(["layer_1"], new_kv_cache_layer(head_size=64)),
            new_kv_cache_group(
                ["layer_2"], new_sliding_window_layer(head_size=32, block_size=32)
            ),
        ],
    )

    # different hidden size that cannot be aligned by using different block size,
    # but can be aligned by padding the smaller physical page.
    swa_spec = new_sliding_window_layer(head_size=96)
    kv_cache_specs_hybrid = {
        "layer_1": new_kv_cache_layer(head_size=64),
        "layer_2": swa_spec,
    }

    kv_cache_config_hybrid = get_kv_cache_configs(
        vllm_config, [kv_cache_specs_hybrid], [mem_per_block_per_layer * 2 * 32]
    )[0]
    padded_page_size = swa_spec.spec.page_size_bytes
    assert kv_cache_config_hybrid == KVCacheConfig(
        num_blocks=42,
        kv_cache_tensors=[
            KVCacheTensor(
                size=padded_page_size * 42,
                layers=["layer_1"],
                layer_stride=padded_page_size * 42,
                block_stride=padded_page_size,
            ),
            KVCacheTensor(
                size=padded_page_size * 42,
                layers=["layer_2"],
                layer_stride=padded_page_size * 42,
                block_stride=padded_page_size,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(
                ["layer_1"],
                new_kv_cache_layer(
                    head_size=64,
                    page_size_padded=padded_page_size,
                ),
            ),
            new_kv_cache_group(
                ["layer_2"],
                new_sliding_window_layer(head_size=96),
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
    # 11 * (1.18 MB MLA + 34 KB indexer) per block fits 12 fp32-SSM KDA states.
    assert len(mamba) == 3
    assert sum(len(g.layer_names) for g in mamba) == 34

    kv_cache_config = kv_cache_planning.get_kv_cache_config_from_groups(
        vllm_config, groups, num_blocks=16
    )
    strides = {t.block_stride for t in kv_cache_config.kv_cache_tensors}
    assert len(strides) == 1
    (block_stride,) = strides
    # Blocks sit a whole number of 32-row MLA pages and 64-state indexer pages
    # apart so both caches can be re-paged for their kernels.
    assert block_stride % (32 * 576 * 2) == 0
    assert block_stride % (64 * 132) == 0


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

    assert len(groups) == 3
    assert {name for group in groups for name in group.layer_names} == set(specs)
    assert sorted(len(group.layer_names) for group in groups) == [2, 3, 6]


def _grouping_config():
    cache_config = CacheConfig()
    cache_config.kv_cache_layout = "LBNHC"
    return SimpleNamespace(
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        speculative_config=None,
        cache_config=cache_config,
    )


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
    assert hidden_group.block_size == 136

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
        parallel_config=SimpleNamespace(max_dcp_size=1),
        kv_transfer_config=object(),
    )
    assert kv_cache_utils.resolve_kv_cache_block_sizes(
        kv_cache_config, vllm_config
    ) == (544, 136)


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


def test_draft_only_bucket_does_not_set_the_group_size():
    """Muse Spark shape: 46 sliding-window + 16 full-attention target layers and a
    5-layer DSpark drafter whose tail-only manager gets its own bucket. Groups are
    sized from the target's buckets (16), so the full-attention layers fill one
    unpadded group; sizing from the draft bucket (5) would pad them to 20."""
    spec = new_kv_cache_spec()
    specs = {}
    for i in range(62):
        specs[f"target.{i}.attn"] = (
            full_layer(spec) if i % 4 == 1 else sliding_window_layer(spec, 128)
        )
    for i in range(5):
        specs[f"draft.{i}.attn"] = replace(
            DFlashSlidingWindowManager.layer_config(
                spec,
                sliding_window=128,
                num_speculative_tokens=3,
                num_lookahead_tokens=3,
            ),
            is_draft=True,
        )
    assert sum(lc.manager_cls is FullAttentionManager for lc in specs.values()) == 16

    groups = get_kv_cache_groups(_grouping_config(), specs)

    full_groups = [g for g in groups if g.manager_cls is FullAttentionManager]
    assert [len(g.layer_names) for g in full_groups] == [16]
    sw_groups = [g for g in groups if g.manager_cls is SlidingWindowManager]
    assert sorted(len(g.layer_names) for g in sw_groups) == [15, 15, 16]
    draft_groups = [g for g in groups if g.manager_cls is DFlashSlidingWindowManager]
    assert [len(g.layer_names) for g in draft_groups] == [5]
    assert len(groups) == 5


def test_full_attention_draft_only_bucket_still_sets_the_group_size():
    """A draft-only full-attention bucket (here split off by its DCP layout) is
    unbounded, so it still sizes the groups instead of being padded per token."""
    spec = new_kv_cache_spec()
    specs = {
        f"target.{i}.attn": (
            full_layer(spec) if i % 4 == 1 else sliding_window_layer(spec, 128)
        )
        for i in range(62)
    }
    specs["draft.0.attn"] = replace(
        full_layer(replace(spec, dcp_sharded=False)), is_draft=True
    )

    groups = get_kv_cache_groups(_grouping_config(), specs)

    assert {len(g.layer_names) for g in groups} == {1}
    assert len(groups) == 63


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


@pytest.mark.parametrize(
    "draft",
    [
        new_sliding_window_layer(block_size=16),
        sliding_window_layer(
            new_mla_spec(),
            sliding_window=128,
            bounded_replay=True,
        ),
    ],
    ids=["swa", "swa_mla"],
)
def test_mla_with_incompatible_swa_uses_one_full_allocation_group(caplog_vllm, draft):
    # Sparse MLA pages cannot be padded safely. Keeping the draft's attention
    # compute sliding-window while promoting only its allocation semantics lets
    # every layer share the target's block table and remain contiguous.
    specs = {
        "target.0.attn": new_mla_layer(block_size=64),
        "target.0.indexer": new_indexer_mla_layer(block_size=64),
        "draft.0": draft,
    }

    groups = get_kv_cache_groups(_grouping_config(), specs)
    assert len(groups) == 1
    assert set(groups[0].layer_names) == set(specs)
    assert groups[0].manager_cls is FullAttentionManager
    assert groups[0].block_size == 64
    promoted_draft = groups[0].kv_cache_specs["draft.0"]
    assert isinstance(promoted_draft, AttentionSpec)
    assert promoted_draft == replace(
        draft.spec,
        block_size=64,
        page_size_padded=promoted_draft.page_size_padded,
    )
    assert specs["draft.0"] is draft
    assert "attention compute is unchanged" in caplog_vllm.text


def test_hidden_states_with_tp_scales_page_size():
    """When TP shrinks KV pages below the hidden-state per-token cost,
    get_kv_cache_groups must scale up target block sizes so that the
    common page accommodates the unsharded hidden states."""
    # Simulate TP=4 sharding a model with 8 KV heads → 2 per rank.
    # KV page = block_size(16) * num_kv_heads(2) * head_size(64) * dtype(2)
    #         = 16 * 2 * 64 * 2 = 4096 bytes.
    kv_spec = new_kv_cache_layer(
        block_size=16,
        num_kv_heads=2,
        head_size=64,
        dtype=torch.bfloat16,
    )
    # Hidden-state per-token cost = num_hidden_states(6) * hidden_size(512)
    #   * dtype(2) = 6144 bytes, which exceeds the 4096-byte KV page.
    hs_spec = HiddenStateCacheSpec(
        block_size=16,
        num_kv_heads=6,
        head_size=512,
        dtype=torch.bfloat16,
    )
    specs = {
        "target.0.attn": kv_spec,
        "target.1.attn": kv_spec,
        "cache_only_layers.48": full_layer(hs_spec),
    }

    groups = get_kv_cache_groups(_grouping_config(), specs)

    # The hidden-state layer should be present and no assertion should fire.
    all_layers = {name for g in groups for name in g.layer_names}
    assert "cache_only_layers.48" in all_layers

    # The target group block sizes must have been scaled up.
    for g in groups:
        if "cache_only_layers.48" not in g.layer_names:
            assert g.block_size > kv_spec.spec.block_size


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


def test_unify_kv_cache_page_size_uses_padding_for_non_divisible_sizes():
    """DFlash drafters can have a smaller head size than the target model.

    For example, MiMo uses 192-dim target KV heads while its DFlash draft uses
    128-dim KV heads. The resulting page sizes are 3:2 rather than an integer
    block-size multiple, so the smaller page must be padded instead.
    """
    # Attention layers read padded pages through a strided view, so padding is
    # allowed.
    target_spec = new_kv_cache_spec(
        block_size=16,
        num_kv_heads=1,
        head_size=192,
        dtype=torch.bfloat16,
    )
    draft_spec = new_kv_cache_spec(
        block_size=16,
        num_kv_heads=1,
        head_size=128,
        dtype=torch.bfloat16,
    )

    unified_specs = kv_cache_planning.unify_kv_cache_spec_page_size(
        {
            "target_attn": full_layer(target_spec),
            "draft_attn": sliding_window_layer(draft_spec, 1024),
        }
    )

    assert unified_specs["target_attn"].spec == target_spec
    unified_draft_spec = unified_specs["draft_attn"].spec
    assert isinstance(unified_draft_spec, AttentionSpec)
    assert unified_draft_spec.block_size == draft_spec.block_size
    assert unified_draft_spec.real_page_size_bytes == draft_spec.real_page_size_bytes
    assert unified_draft_spec.page_size_padded == target_spec.page_size_bytes
    assert unified_draft_spec.page_size_bytes == target_spec.page_size_bytes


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


def test_unify_kv_cache_spec_page_size_mamba():
    """Regression test for https://github.com/vllm-project/vllm/issues/43626.

    MambaSpec's page_size_bytes is determined by its state shapes and does not
    change with block_size, so unify_kv_cache_spec_page_size must pad the Mamba
    page instead of scaling its block_size. This situation arises when a layer
    with a page larger than the (already platform-aligned) Mamba page joins the
    specs, e.g. a dense draft model with more KV heads than the hybrid main
    model.
    """
    # 1. Hybrid main model (Mamba + full attention, pages already aligned at
    # 16KB) plus a dense draft model layer with a 2x larger page (32KB).
    # Reproduces the bare AssertionError from #43626: 32768 % 16384 == 0, so
    # the old code scaled the Mamba block_size, which left page_size_bytes
    # unchanged at 16384.
    mamba_spec = new_mamba_spec()  # page_size_bytes = 16384
    main_attn_spec = new_kv_cache_spec()  # page_size_bytes = 16384
    draft_attn_spec = new_kv_cache_spec(num_kv_heads=4)  # page_size_bytes = 32768
    assert mamba_spec.page_size_bytes == main_attn_spec.page_size_bytes == 16384
    assert draft_attn_spec.page_size_bytes == 32768

    unified = kv_cache_planning.unify_kv_cache_spec_page_size(
        {
            "mamba_layer": mamba_layer(mamba_spec),
            "main_attn_layer": full_layer(main_attn_spec),
            "draft_attn_layer": full_layer(draft_attn_spec),
        }
    )
    # Mamba page is padded; block_size (caching granularity) is unchanged.
    unified_mamba = unified["mamba_layer"].spec
    assert isinstance(unified_mamba, MambaSpec)
    assert unified_mamba.page_size_bytes == 32768
    assert unified_mamba.page_size_padded == 32768
    assert unified_mamba.block_size == mamba_spec.block_size
    # Attention layer with smaller page still unifies by scaling block_size.
    unified_main = unified["main_attn_layer"].spec
    assert isinstance(unified_main, AttentionSpec)
    assert unified_main.page_size_bytes == 32768
    assert unified_main.block_size == 2 * main_attn_spec.block_size
    assert unified_main.page_size_padded is None
    # Layer already at max page size is unchanged.
    assert unified["draft_attn_layer"].spec == draft_attn_spec

    # 2. Mamba page already padded by the platform (state smaller than the
    # padded page); the padding is re-applied at the new maximum.
    padded_mamba_spec = new_mamba_spec(
        shapes=((2, 256), (3, 32, 32)), page_size_padded=16384
    )
    assert padded_mamba_spec.page_size_bytes == 16384
    unified = kv_cache_planning.unify_kv_cache_spec_page_size(
        {
            "mamba_layer": mamba_layer(padded_mamba_spec),
            "draft_attn_layer": full_layer(draft_attn_spec),
        }
    )
    unified_mamba = unified["mamba_layer"].spec
    assert isinstance(unified_mamba, MambaSpec)
    assert unified_mamba.page_size_bytes == 32768
    assert unified_mamba.page_size_padded == 32768

    # 3. Mamba page that does not evenly divide the maximum page size is
    # padded as well (the divisibility constraint only applies to block_size
    # scaling).
    odd_mamba_spec = new_mamba_spec(shapes=((6144,),))
    assert odd_mamba_spec.page_size_bytes == 24576
    assert 32768 % odd_mamba_spec.page_size_bytes != 0
    unified = kv_cache_planning.unify_kv_cache_spec_page_size(
        {
            "mamba_layer": mamba_layer(odd_mamba_spec),
            "draft_attn_layer": full_layer(draft_attn_spec),
        }
    )
    assert unified["mamba_layer"].spec.page_size_bytes == 32768

    # 4. Attention layers with non-divisible page sizes are padded too: every
    # backend reads a padded page through the view's block stride, so there is
    # no longer a case that must raise.
    unified = kv_cache_planning.unify_kv_cache_spec_page_size(
        {
            "attn_layer": new_kv_cache_layer(block_size=24),  # 24576
            "draft_attn_layer": full_layer(draft_attn_spec),  # 32768
        }
    )
    unified_attn = unified["attn_layer"].spec
    assert isinstance(unified_attn, AttentionSpec)
    assert unified_attn.page_size_padded == 32768
    assert unified_attn.page_size_bytes == 32768
    assert unified_attn.block_size == 24

    # 5. Uniform page sizes are returned unchanged.
    specs = {
        "mamba_layer": new_mamba_layer(),
        "attn_layer": new_kv_cache_layer(),
    }
    assert kv_cache_planning.unify_kv_cache_spec_page_size(specs) == specs


@pytest.mark.parametrize(
    "draft_page,expected_block,expected_padded",
    [
        # Unpadded (16 KiB) divides 256 KiB: scale block_size and drop padding.
        (262144, 256, None),
        # Only padded (18 KiB) divides 36 KiB: scale block_size and padding.
        (36864, 32, 36864),
        # Neither divides 50 KiB: keep block_size and pad directly.
        (51200, 16, 51200),
    ],
)
def test_unify_kv_cache_spec_page_size_padded_attention(
    draft_page, expected_block, expected_padded
):
    """Unifying a padded non-MLA AttentionSpec (16 KiB unpadded, 18 KiB padded)
    against a larger page prefers unpadded integer scaling, then padded integer
    scaling, then direct padding."""
    target_swa = sliding_window_layer(
        AttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=18432,
        ),
        sliding_window=2048,
    )
    draft_swa = sliding_window_layer(
        AttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=draft_page,
        ),
        sliding_window=2048,
    )
    unified = kv_cache_planning.unify_kv_cache_spec_page_size(
        {"target.sw": target_swa, "draft.sw": draft_swa}
    )
    sw_spec = unified["target.sw"].spec
    assert isinstance(sw_spec, AttentionSpec)
    assert sw_spec.block_size == expected_block
    assert sw_spec.page_size_padded == expected_padded
    assert sw_spec.page_size_bytes == draft_page


@pytest.mark.parametrize("kernel_block_size", [16, 64, 256])
def test_unify_kv_cache_spec_page_size_nvfp4_with_larger_fp8_draft_allocator(
    kernel_block_size,
):
    """Non-divisible NVFP4 full-attention pages (18 KiB) unified against a
    larger power-of-2 FP8 draft page (128 KiB) scale by the largest aligned
    power-of-2 ratio (4x -> block_size 256) in LBNHC without KV transfer/offload,
    and allocate cleanly across kernel block sizes dividing 256."""
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.kv_cache_interface import KVCacheLayout, create_kv_cache_views

    vllm_config = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_prefix_caching=True)
    )
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    target_full = full_layer(
        AttentionSpec(
            block_size=64,
            num_kv_heads=2,
            head_size=72,
            dtype=torch.uint8,
            # FlashInfer SM80/90/120 stamps MultipleOf(64) via
            # customize_attention_spec.
            block_stride_alignment=MultipleOf(64),
        )
    )
    draft_swa = sliding_window_layer(
        AttentionSpec(
            block_size=64,
            num_kv_heads=8,
            head_size=128,
            dtype=torch.float8_e4m3fn,
        ),
        sliding_window=2048,
    )
    # Include target.sw (32 KiB -> exact-divisible 256) matching the hybrid
    # layout whose baseline lcm is already 256.
    target_swa = sliding_window_layer(
        AttentionSpec(
            block_size=64,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.float8_e4m3fn,
        ),
        sliding_window=2048,
    )
    assert target_full.spec.unpadded_page_size_bytes == 18432
    assert target_swa.spec.page_size_bytes == 32768
    assert draft_swa.spec.page_size_bytes == 131072
    layer_configs = {
        "target.full": target_full,
        "target.sw": target_swa,
        "draft.sw": draft_swa,
    }

    # Both default (0) and dense (None) retention intervals permit scaling.
    for retention_interval in (0, None):
        cfg_retention = VllmConfig(
            cache_config=CacheConfig(
                block_size=64, prefix_cache_retention_interval=retention_interval
            )
        )
        cfg_retention.cache_config.kv_cache_layout = "LBNHC"
        retention_groups = get_kv_cache_groups(cfg_retention, layer_configs)
        retention_full = next(
            g for g in retention_groups if "target.full" in g.layer_names
        )
        assert retention_full.kv_cache_specs["target.full"].block_size == 256

    groups = get_kv_cache_groups(vllm_config, layer_configs)
    full_group = next(g for g in groups if "target.full" in g.layer_names)
    full_spec = full_group.kv_cache_specs["target.full"]
    assert isinstance(full_spec, AttentionSpec)
    assert full_spec.block_size == 256
    assert full_spec.page_size_padded == 131072
    assert full_spec.page_size_bytes == 131072

    num_blocks = 2
    kv_config = kv_cache_planning.get_kv_cache_config_from_groups(
        vllm_config, groups, num_blocks
    )
    tensor = next(t for t in kv_config.kv_cache_tensors if "target.full" in t.layers)
    assert tensor.block_stride == 131072

    raw = torch.zeros(tensor.size, dtype=torch.int8)
    views = create_kv_cache_views(
        raw,
        full_spec,
        num_blocks,
        KVCacheLayout.LBNHC,
        tensor,
        kernel_block_size=kernel_block_size,
    )
    expected_ratio = 256 // kernel_block_size
    assert len(views) == 1
    assert views[0].shape[0] == num_blocks * expected_ratio
    assert views[0].stride(0) == 131072 // expected_ratio


def test_unify_kv_cache_spec_page_size_padded_scaling_guards():
    """Verify fallback to ratio=1 when layout, transfer, offloading, dtype
    alignment under sub-block splitting, or int stride alignment disqualifies
    padded block scaling."""
    target_full = full_layer(
        AttentionSpec(
            block_size=64,
            num_kv_heads=2,
            head_size=72,
            dtype=torch.uint8,
        )
    )
    draft_swa = sliding_window_layer(
        AttentionSpec(
            block_size=64,
            num_kv_heads=8,
            head_size=128,
            dtype=torch.float8_e4m3fn,
        ),
        sliding_window=2048,
    )

    # 1. Non-layer-compact layout (BLNHC).
    # 2. kv_transfer_config set.
    # 3. cache_config.kv_offloading_size set.
    for layout_name, offload_size, transfer_cfg in [
        ("BLNHC", None, None),
        (
            "LBNHC",
            None,
            KVTransferConfig(
                kv_connector="ExampleConnector",
                kv_role="kv_both",
            ),
        ),
        ("LBNHC", 1.0, None),
    ]:
        cache_cfg = CacheConfig(block_size=64, kv_offloading_size=offload_size)
        cache_cfg.kv_cache_layout = layout_name
        cfg = VllmConfig(cache_config=cache_cfg, kv_transfer_config=transfer_cfg)
        groups = get_kv_cache_groups(
            cfg,
            {"target.full": target_full, "draft.sw": draft_swa},
        )
        full_group = next(g for g in groups if "target.full" in g.layer_names)
        assert full_group.kv_cache_specs["target.full"].block_size == 64

    # 4. BF16 counterexample: 1284 // 64 is not divisible by bf16 itemsize (2).
    bf16_small = full_layer(
        AttentionSpec(
            block_size=32,
            num_kv_heads=1,
            head_size=5,
            dtype=torch.bfloat16,
        )
    )
    bf16_large = sliding_window_layer(
        AttentionSpec(
            block_size=32,
            num_kv_heads=1,
            head_size=5,
            dtype=torch.bfloat16,
            page_size_padded=1284,
        ),
        sliding_window=1024,
    )
    unified_bf16 = kv_cache_planning.unify_kv_cache_spec_page_size(
        {"small": bf16_small, "large": bf16_large},
        allow_padded_block_scaling=True,
    )
    assert unified_bf16["small"].spec.block_size == 32
    assert unified_bf16["small"].spec.page_size_padded == 1284

    # 5. Strict int block_stride_alignment disqualifies non-aligned sub-pages.
    aligned_small = full_layer(
        AttentionSpec(
            block_size=64,
            num_kv_heads=2,
            head_size=72,
            dtype=torch.uint8,
            block_stride_alignment=4096,
        )
    )
    unified_aligned = kv_cache_planning.unify_kv_cache_spec_page_size(
        {"target.full": aligned_small, "draft.sw": draft_swa},
        allow_padded_block_scaling=True,
    )
    assert unified_aligned["target.full"].spec.block_size == 64
    assert unified_aligned["target.full"].spec.page_size_padded == 131072

    # 6. Explicit prefix_match_unit preserves block sizes and resolves cleanly.
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    pmu_cfg = VllmConfig(
        cache_config=CacheConfig(
            block_size=64, enable_prefix_caching=True, prefix_match_unit=64
        )
    )
    pmu_cfg.cache_config.kv_cache_layout = "LBNHC"
    pmu_groups = get_kv_cache_groups(
        pmu_cfg, {"target.full": target_full, "draft.sw": draft_swa}
    )
    pmu_full = next(g for g in pmu_groups if "target.full" in g.layer_names)
    assert pmu_full.kv_cache_specs["target.full"].block_size == 64
    pmu_kv_config = kv_cache_planning.get_kv_cache_config_from_groups(
        pmu_cfg, pmu_groups, num_blocks=16
    )
    assert kv_cache_utils.resolve_kv_cache_block_sizes(pmu_kv_config, pmu_cfg) == (
        64,
        64,
    )

    # 7. Positive prefix_cache_retention_interval preserves block sizes and
    # allows KVCacheManager initialization without ValueError.
    ret_cfg = VllmConfig(
        cache_config=CacheConfig(
            block_size=64,
            enable_prefix_caching=True,
            prefix_cache_retention_interval=64,
        )
    )
    ret_cfg.cache_config.kv_cache_layout = "LBNHC"
    ret_groups = get_kv_cache_groups(
        ret_cfg, {"target.full": target_full, "draft.sw": draft_swa}
    )
    ret_full = next(g for g in ret_groups if "target.full" in g.layer_names)
    assert ret_full.kv_cache_specs["target.full"].block_size == 64
    ret_kv_config = kv_cache_planning.get_kv_cache_config_from_groups(
        ret_cfg, ret_groups, num_blocks=16
    )
    assert kv_cache_utils.resolve_kv_cache_block_sizes(ret_kv_config, ret_cfg) == (
        64,
        64,
    )
    KVCacheManager(
        ret_kv_config,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=64,
        scheduler_block_size=64,
    )


def test_unify_kv_cache_spec_page_size_chunked_local_prefix_lookup():
    """Mixing a non-divisible full-attention page (18 KiB) with a larger
    chunked-local page (128 KiB) must keep block_size=64 on both groups so
    ChunkedLocalAttentionManager's block_size == alignment_tokens invariant
    holds during prefix lookup."""
    from tests.v1.core.test_prefix_caching import make_request
    from vllm.utils.hashing import sha256
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import init_none_hash

    init_none_hash(sha256)
    vllm_config = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_prefix_caching=True)
    )
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    target_full = full_layer(
        AttentionSpec(
            block_size=64,
            num_kv_heads=2,
            head_size=72,
            dtype=torch.uint8,
            block_stride_alignment=MultipleOf(64),
        )
    )
    target_local = chunked_local_layer(
        AttentionSpec(
            block_size=64,
            num_kv_heads=8,
            head_size=128,
            dtype=torch.float8_e4m3fn,
        ),
        attention_chunk_size=512,
    )
    layer_configs = {"target.full": target_full, "target.local": target_local}

    unified = kv_cache_planning.unify_kv_cache_spec_page_size(
        layer_configs, allow_padded_block_scaling=True
    )
    assert list(unified.keys()) == ["target.full", "target.local"]
    assert unified["target.full"].spec.block_size == 64
    assert unified["target.local"].spec.block_size == 64

    groups = get_kv_cache_groups(vllm_config, layer_configs)
    assert sorted(g.block_size for g in groups) == [64, 64]

    kv_config = kv_cache_planning.get_kv_cache_config_from_groups(
        vllm_config, groups, num_blocks=16
    )
    manager = KVCacheManager(
        kv_config,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=64,
        scheduler_block_size=64,
    )
    req = make_request("chunked-local-req", list(range(128)), 64, sha256)
    _, num_computed = manager.get_computed_blocks(req)[:2]
    assert num_computed == 0


def test_unify_kv_cache_spec_page_size_special_managers_and_compressed_specs():
    """Verify padded block scaling skips SinkFullAttentionManager (including
    under DCP), leaves CircularBufferManager ring capacity untouched, and skips
    compressed AttentionSpecs with tokens_per_state != 1."""
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.single_type_kv_cache_manager import SinkFullAttentionManager

    draft_swa = sliding_window_layer(
        AttentionSpec(
            block_size=64,
            num_kv_heads=8,
            head_size=128,
            dtype=torch.float8_e4m3fn,
        ),
        sliding_window=2048,
    )
    small_spec = AttentionSpec(
        block_size=64,
        num_kv_heads=2,
        head_size=72,
        dtype=torch.uint8,
        block_stride_alignment=MultipleOf(64),
    )

    # 1. SinkFullAttentionManager is skipped (StaticSinkAttention uses
    # cache_config.block_size rather than the group block size).
    sink_128 = SinkFullAttentionManager.layer_config(small_spec, sink_len=128)
    unified_sink_128 = kv_cache_planning.unify_kv_cache_spec_page_size(
        {"target.sink": sink_128, "draft.sw": draft_swa},
        allow_padded_block_scaling=True,
    )
    assert unified_sink_128["target.sink"].spec.block_size == 64
    assert unified_sink_128["target.sink"].spec.page_size_padded == 131072

    vllm_config = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_prefix_caching=False)
    )
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    sink_groups = get_kv_cache_groups(
        vllm_config, {"target.sink": sink_128, "draft.sw": draft_swa}
    )
    sink_group = next(g for g in sink_groups if "target.sink" in g.layer_names)
    assert sink_group.block_size == 64
    sink_kv_config = kv_cache_planning.get_kv_cache_config_from_groups(
        vllm_config, sink_groups, num_blocks=16
    )
    KVCacheManager(
        sink_kv_config,
        max_model_len=1024,
        enable_caching=False,
        hash_block_size=64,
        scheduler_block_size=64,
    )

    # 2. DCP=2 with sink_len=256 also stays at block_size=64 so
    # sink_len % (block_size * dcp) == 0 holds.
    sink_256 = SinkFullAttentionManager.layer_config(small_spec, sink_len=256)
    draft_full = full_layer(
        AttentionSpec(
            block_size=64,
            num_kv_heads=8,
            head_size=128,
            dtype=torch.float8_e4m3fn,
        )
    )
    dcp_cfg = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_prefix_caching=False)
    )
    dcp_cfg.cache_config.kv_cache_layout = "LBNHC"
    dcp_cfg.parallel_config.decode_context_parallel_size = 2
    dcp_groups = get_kv_cache_groups(
        dcp_cfg, {"target.sink": sink_256, "draft.full": draft_full}
    )
    dcp_sink_group = next(g for g in dcp_groups if "target.sink" in g.layer_names)
    assert dcp_sink_group.block_size == 64
    dcp_kv_config = kv_cache_planning.get_kv_cache_config_from_groups(
        dcp_cfg, dcp_groups, num_blocks=16
    )
    KVCacheManager(
        dcp_kv_config,
        max_model_len=1024,
        enable_caching=False,
        dcp_world_size=2,
        hash_block_size=128,
        scheduler_block_size=128,
    )

    # 3. CircularBufferManager keeps ring capacity untouched.
    ring_layer = CircularBufferManager.layer_config(small_spec)
    unified_ring = kv_cache_planning.unify_kv_cache_spec_page_size(
        {"target.ring": ring_layer, "draft.sw": draft_swa},
        allow_padded_block_scaling=True,
    )
    assert unified_ring["target.ring"].spec.block_size == 64

    # 4. Compressed AttentionSpec (tokens_per_state != 1) skips scaling.
    compressed = full_layer(replace(small_spec, tokens_per_state=2))
    unified_compressed = kv_cache_planning.unify_kv_cache_spec_page_size(
        {"target.comp": compressed, "draft.sw": draft_swa},
        allow_padded_block_scaling=True,
    )
    assert unified_compressed["target.comp"].spec.block_size == 64

    # 5. With Mamba prefix caching enabled, managers lacking fine-grained hash
    # lookup (SWA) keep block_size=64 while full attention still scales so
    # partial_hash_hits_enabled remains True.
    mamba_spec = new_mamba_spec(
        shapes=((2, 256), (3, 32, 32)),
        block_size=256,
        page_size_padded=131072,
    )
    mamba_pc = mamba_layer(mamba_spec, enable_prefix_caching=True)
    full_small = full_layer(small_spec)
    swa_small = sliding_window_layer(small_spec, sliding_window=2048)
    unified_mamba_hybrid = kv_cache_planning.unify_kv_cache_spec_page_size(
        {"mamba": mamba_pc, "full": full_small, "swa": swa_small},
        allow_padded_block_scaling=True,
    )
    assert unified_mamba_hybrid["full"].spec.block_size == 256
    assert unified_mamba_hybrid["swa"].spec.block_size == 64

    from vllm.v1.kv_cache_interface import KVCacheGroup

    hybrid_groups = [
        KVCacheGroup.from_layers({name: unified_mamba_hybrid[name]})
        for name in ("mamba", "full", "swa")
    ]
    assert kv_cache_utils.partial_hash_hits_enabled(
        hybrid_groups,
        hash_block_size=64,
        dcp_world_size=1,
        manager_classes=[g.manager_cls for g in hybrid_groups],
    )


def test_unify_kv_cache_spec_page_size_preserves_prefix_cache_hit_granularity():
    """When enable_prefix_caching=True, a 2-group (18 KiB full @ 64,
    128 KiB SWA @ 64) model must preserve (64, 64) so a 128-token shared prefix
    remains a cache hit instead of dropping to 0. With prefix caching disabled,
    the full group may scale to 256."""
    from tests.v1.core.test_prefix_caching import make_request
    from vllm.utils.hashing import sha256
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import init_none_hash

    init_none_hash(sha256)
    target_full = full_layer(
        AttentionSpec(
            block_size=64,
            num_kv_heads=2,
            head_size=72,
            dtype=torch.uint8,
            block_stride_alignment=MultipleOf(64),
        )
    )
    draft_swa = sliding_window_layer(
        AttentionSpec(
            block_size=64,
            num_kv_heads=8,
            head_size=128,
            dtype=torch.float8_e4m3fn,
        ),
        sliding_window=2048,
    )
    layer_configs = {"target.full": target_full, "draft.sw": draft_swa}

    pc_cfg = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_prefix_caching=True)
    )
    pc_cfg.cache_config.kv_cache_layout = "LBNHC"
    pc_groups = get_kv_cache_groups(pc_cfg, layer_configs)
    assert sorted(g.block_size for g in pc_groups) == [64, 64]

    pc_kv_config = kv_cache_planning.get_kv_cache_config_from_groups(
        pc_cfg, pc_groups, num_blocks=16
    )
    scheduler_bs, hash_bs = kv_cache_utils.resolve_kv_cache_block_sizes(
        pc_kv_config, pc_cfg
    )
    assert (scheduler_bs, hash_bs) == (64, 64)

    manager = KVCacheManager(
        pc_kv_config,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=hash_bs,
        scheduler_block_size=scheduler_bs,
    )
    prefix = list(range(128))
    req1 = make_request("pc-1", prefix + list(range(1000, 1064)), 64, sha256)
    assert manager.allocate_slots(req1, 192) is not None
    req1.num_computed_tokens = 192
    manager.free(req1)

    req2 = make_request("pc-2", prefix + list(range(2000, 2064)), 64, sha256)
    _, num_computed = manager.get_computed_blocks(req2)[:2]
    assert num_computed == 128

    # With prefix caching disabled, the same 2-group model scales to 256.
    nopc_cfg = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_prefix_caching=False)
    )
    nopc_cfg.cache_config.kv_cache_layout = "LBNHC"
    nopc_groups = get_kv_cache_groups(nopc_cfg, layer_configs)
    nopc_full = next(g for g in nopc_groups if "target.full" in g.layer_names)
    assert nopc_full.block_size == 256


def test_unify_kv_cache_spec_page_size_preserves_mamba_partial_prefix_hits():
    """With Mamba prefix caching enabled and DCP=1, scaling must not raise the
    auto hash_block_size (GCD) when baseline Mamba partial hash hits are active,
    so a 128-token sub-block checkpoint remains a cache hit."""
    from tests.v1.core.test_prefix_caching import make_request
    from vllm.utils.hashing import sha256
    from vllm.v1.attention.backend import MultipleOf
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.kv_cache_utils import init_none_hash

    init_none_hash(sha256)
    mamba_spec = new_mamba_spec(
        shapes=((2, 256), (3, 32, 32)),
        block_size=256,
        page_size_padded=131072,
    )
    mamba_pc = mamba_layer(mamba_spec, enable_prefix_caching=True)
    small_spec = AttentionSpec(
        block_size=64,
        num_kv_heads=2,
        head_size=72,
        dtype=torch.uint8,
        block_stride_alignment=MultipleOf(64),
    )
    full_small = full_layer(small_spec)
    swa_small = sliding_window_layer(small_spec, sliding_window=2048)

    pc_cfg = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_prefix_caching=True)
    )
    pc_cfg.cache_config.kv_cache_layout = "LBNHC"

    # 1. 2-group (Mamba 256, Full 18 KiB @ 64): keep GCD=64 and 128-token hit.
    groups = get_kv_cache_groups(pc_cfg, {"mamba": mamba_pc, "full": full_small})
    assert {g.layer_names[0]: g.block_size for g in groups} == {
        "mamba": 256,
        "full": 64,
    }
    kv_config = kv_cache_planning.get_kv_cache_config_from_groups(
        pc_cfg, groups, num_blocks=16
    )
    scheduler_bs, hash_bs = kv_cache_utils.resolve_kv_cache_block_sizes(
        kv_config, pc_cfg
    )
    assert (scheduler_bs, hash_bs) == (256, 64)
    assert kv_cache_utils.partial_hash_hits_enabled(
        groups,
        hash_bs,
        dcp_world_size=1,
        manager_classes=[g.manager_cls for g in groups],
    )
    manager = KVCacheManager(
        kv_config,
        max_model_len=1024,
        enable_caching=True,
        hash_block_size=hash_bs,
        scheduler_block_size=scheduler_bs,
    )
    prefix = list(range(128))
    req1 = make_request("mamba-pc-1", prefix + [999], hash_bs, sha256)
    computed_blocks, num_computed = manager.get_computed_blocks(req1)[:2]
    assert num_computed == 0
    assert manager.allocate_slots(req1, 128, num_computed, computed_blocks) is not None
    manager.free(req1)
    manager.new_step_starts()

    req2 = make_request("mamba-pc-2", prefix + list(range(2000, 2064)), hash_bs, sha256)
    assert manager.get_computed_blocks(req2)[1] == 128

    # 2. 3-group (Mamba 256, Full 64, SWA 64): SWA anchors GCD=64 so Full scales.
    groups_3 = get_kv_cache_groups(
        pc_cfg, {"mamba": mamba_pc, "full": full_small, "swa": swa_small}
    )
    sizes_3 = {g.layer_names[0]: g.block_size for g in groups_3}
    assert sizes_3 == {"mamba": 256, "full": 256, "swa": 64}
    kv_config_3 = kv_cache_planning.get_kv_cache_config_from_groups(
        pc_cfg, groups_3, num_blocks=16
    )
    assert kv_cache_utils.resolve_kv_cache_block_sizes(kv_config_3, pc_cfg) == (
        256,
        64,
    )
    assert kv_cache_utils.partial_hash_hits_enabled(
        groups_3,
        64,
        dcp_world_size=1,
        manager_classes=[g.manager_cls for g in groups_3],
    )

    # 3. With prefix caching disabled, the 2-group model scales Full to 256.
    nopc_cfg = VllmConfig(
        cache_config=CacheConfig(block_size=64, enable_prefix_caching=False)
    )
    nopc_cfg.cache_config.kv_cache_layout = "LBNHC"
    mamba_nopc = mamba_layer(mamba_spec, enable_prefix_caching=False)
    groups_nopc = get_kv_cache_groups(
        nopc_cfg, {"mamba": mamba_nopc, "full": full_small}
    )
    assert {g.layer_names[0]: g.block_size for g in groups_nopc} == {
        "mamba": 256,
        "full": 256,
    }

    # 4. Multiple deferred scalable layers must not jointly raise GCD 64 -> 128.
    full_36k = full_layer(
        AttentionSpec(
            block_size=64,
            num_kv_heads=4,
            head_size=72,
            dtype=torch.uint8,
            block_stride_alignment=MultipleOf(64),
        )
    )
    groups_4 = get_kv_cache_groups(
        pc_cfg, {"mamba": mamba_pc, "full": full_small, "full_36k": full_36k}
    )
    assert {g.layer_names[0]: g.block_size for g in groups_4} == {
        "mamba": 256,
        "full": 64,
        "full_36k": 64,
    }
    kv_config_4 = kv_cache_planning.get_kv_cache_config_from_groups(
        pc_cfg, groups_4, num_blocks=16
    )
    assert kv_cache_utils.resolve_kv_cache_block_sizes(kv_config_4, pc_cfg) == (
        256,
        64,
    )


def test_unify_kv_cache_spec_page_size_aligned_mla_not_padded():
    """An alignment-padded MLAAttentionSpec is never padded to an arbitrary
    max_page_size."""
    mla_aligned = full_layer(
        MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=656,
            dtype=torch.uint8,
            alignment=4096,
        )
    )
    assert isinstance(mla_aligned.spec, MLAAttentionSpec)
    assert mla_aligned.spec.page_size_padded == 45056

    larger_swa = sliding_window_layer(
        AttentionSpec(
            block_size=16,
            num_kv_heads=2,
            head_size=128,
            dtype=torch.bfloat16,
            page_size_padded=51200,
        ),
        sliding_window=2048,
    )
    with pytest.raises(NotImplementedError):
        kv_cache_planning.unify_kv_cache_spec_page_size(
            {"mla": mla_aligned, "draft.sw": larger_swa}
        )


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
    kv_cache_config, _ = plan_kv_cache(config, [layers], [2**30])
    manager_config_by_layer = {
        name: group.manager_config
        for group in kv_cache_config.kv_cache_groups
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
    kv_cache_config, worker_configs = plan_kv_cache(vllm_config, [specs], [mem])
    assert kv_cache_config.kv_tp_replicas == expected
    [worker_config] = worker_configs
    assert worker_config.kv_tp_replicas == expected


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


def _single_stage_config(vllm_config, groups, num_blocks):
    """The config of a model with one pipeline stage."""
    return as_single_stage(
        kv_cache_planning.get_kv_cache_config_from_groups(
            vllm_config, groups, num_blocks
        )
    )


def test_finalize_extensible_kv_cache_rejects_count_short_of_max_model_len():
    """A measured block count too small for `max_model_len` is rejected."""
    from vllm.v1.worker.worker_base import CompilationTimes

    spec = new_kv_cache_spec()
    vllm_config = VllmConfig(
        model_config=ModelConfig(max_model_len=spec.block_size * 4)
    )
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    groups = [new_kv_cache_group(["layer.0", "layer.1"], spec)]
    config = _single_stage_config(vllm_config, groups, 16)

    # 4 blocks are needed for max_model_len plus the null block.
    with pytest.raises(ValueError, match="max seq len"):
        kv_cache_planning.finalize_extensible_kv_cache(
            vllm_config, config, [CompilationTimes(0.0, 0.0, num_kv_blocks=4)]
        )
    kv_cache_planning.finalize_extensible_kv_cache(
        vllm_config, config, [CompilationTimes(0.0, 0.0, num_kv_blocks=5)]
    )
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
    config = _single_stage_config(vllm_config, groups, capacity)

    measured = [
        CompilationTimes(0.0, 0.0, num_kv_blocks=num_blocks)
        for num_blocks in (999, 997)
    ]
    assert (
        kv_cache_planning.finalize_extensible_kv_cache(vllm_config, config, measured)
        == 997
    )
    assert config.num_blocks == 997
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
    config = _single_stage_config(vllm_config, groups, 32)
    measured = [CompilationTimes(0.0, 0.0, num_kv_blocks=9)]
    kv_cache_planning.finalize_extensible_kv_cache(vllm_config, config, measured)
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
    config = _single_stage_config(vllm_config, groups, 32)
    caplog_vllm.clear()
    measured = [CompilationTimes(0.0, 0.0, num_kv_blocks=9)]
    kv_cache_planning.finalize_extensible_kv_cache(vllm_config, config, measured)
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
    config = _single_stage_config(vllm_config, groups, 32)
    # Only the null block fits.
    measured = [CompilationTimes(0.0, 0.0, num_kv_blocks=1)]
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        kv_cache_planning.finalize_extensible_kv_cache(vllm_config, config, measured)
