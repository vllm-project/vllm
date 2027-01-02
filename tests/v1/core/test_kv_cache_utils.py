# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
import importlib
import json
import mmap
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args, get_type_hints

import msgspec
import numpy as np
import pytest
import torch

import vllm.v1.core.kv_cache_planning as kv_cache_planning
import vllm.v1.core.kv_cache_utils as kv_cache_utils
from tests.v1.core.utils import (
    full_layer,
    mamba_layer,
    new_kv_cache_group,
    new_kv_cache_spec,
    new_mamba_layer,
    new_mla_spec,
    plan_kv_cache,
    sliding_window_layer,
    uniform_spec,
)
from vllm.config import (
    CacheConfig,
    CompilationConfig,
    CUDAGraphMode,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.config.attention import HiSparseConfig
from vllm.config.kv_events import KVEventsConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.distributed.kv_events import (
    AllBlocksCleared,
    BlockRemoved,
    BlockStored,
    KVEventBatch,
)
from vllm.logger import _print_warning_once
from vllm.lora.request import LoRARequest
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256, sha256_cbor, xxhash, xxhash_cbor
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.attention.backends.utils import resolve_kv_cache_layout
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_planning import (
    _pool_bytes_per_block,
    get_kv_cache_groups,
)
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    FreeKVCacheBlockQueue,
    KVCacheBlock,
    generate_block_hash_extra_keys,
    get_kv_cache_capacity,
    get_max_concurrency_for_kv_cache_config,
    get_request_block_hasher,
    hash_block_tokens,
    init_none_hash,
    make_block_hash_with_group_id,
    null_head_len,
    tensor_data,
    to_event_extra_keys,
    warn_if_mamba_prefill_exceeds_cudagraph_capture,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    HiSparseDeviceManager,
    HiSparseHostManager,
    HiSparseHotManager,
    MambaManager,
    SinkFullAttentionManager,
    SlidingWindowManager,
    get_kv_cache_kind,
)
from vllm.v1.hisparse.layout import (
    create_hisparse_layout,
    get_hisparse_kv_cache_groups,
    get_hisparse_steady_state_concurrency,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    HiSparsePageSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheGroupRole,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheSpecKind,
    KVCacheTensor,
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    prefix_lookup_groups,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.metrics.stats import CachingMetrics, PrefixCacheStats
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def test_hisparse_steady_state_concurrency_excludes_released_device_pages():
    """Running requests pin only their device tail; the newest still needs its
    full in-flight window to be admitted."""
    block_size = 16
    config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=10 * block_size),
        parallel_config=SimpleNamespace(max_dcp_size=1),
        max_in_flight_tokens=10 * block_size,
    )
    attn_spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=64, dtype=torch.float16
    )
    page = HiSparsePageSpec(block_size=block_size, page_size=attn_spec.page_size_bytes)
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["source"],
                HiSparseHostManager.layer_config(attn_spec),
                host_resident=True,
            ),
            new_kv_cache_group(["indexer"], attn_spec),
            new_kv_cache_group(
                ["device"],
                HiSparseDeviceManager.layer_config(page),
            ),
            new_kv_cache_group(
                ["hot"],
                HiSparseHotManager.layer_config(page, blocks_per_request=4),
            ),
        ],
        hisparse_host_num_blocks=100,
    )

    # Admission takes indexer 10 + device 10 + hot 4 = 24 blocks and steady
    # state 16, so 3 fit (2 x 16 + 24 <= 64) but not 4 (3 x 16 + 24 > 64).
    assert get_hisparse_steady_state_concurrency(config, kv_cache_config) == 3.5
    # The worst-case bound charges all 10 device pages.
    assert get_max_concurrency_for_kv_cache_config(
        config, kv_cache_config
    ) == pytest.approx(64 / 24)


def _hisparse_mla_layout_inputs(
    monkeypatch, kv_transfer_config=None, hisparse_config=None, tp_size=1
):
    monkeypatch.setattr(
        current_platform,
        "get_hisparse_backend_cls",
        lambda: "vllm.v1.hisparse.backend.CUDAHiSparseBackend",
    )
    specs = {
        "model.layers.0.self_attn": MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.bfloat16,
            cache_role=SparseCacheRole.SPARSE,
            is_index_group_leader=True,
            max_tp_shards=1,
        ),
        "model.layers.0.self_attn.indexer": MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            cache_role=SparseCacheRole.INDEXER,
            max_tp_shards=1,
        ),
    }
    config = SimpleNamespace(
        attention_config=SimpleNamespace(
            hisparse_config=hisparse_config or HiSparseConfig()
        ),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(index_topk=128),
            max_model_len=64 * 4,
            use_mla=True,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp_size,
            world_size=tp_size,
            local_world_size=tp_size,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            max_dcp_size=1,
            distributed_executor_backend="mp",
            nnodes_within_dp=1,
        ),
        cache_config=SimpleNamespace(num_gpu_blocks_override=7, kv_cache_layout=None),
        kv_transfer_config=kv_transfer_config,
    )
    groups = get_hisparse_kv_cache_groups(
        config, {name: full_layer(spec) for name, spec in specs.items()}
    )
    return config, groups, specs["model.layers.0.self_attn"].page_size_bytes


@pytest.mark.parametrize("extra_blocks,ok", [(1, False), (2, True)])
def test_hisparse_host_pool_must_fit_max_model_len(monkeypatch, extra_blocks, ok):
    """Every page needs a host block, so one max_model_len request must fit."""
    config, groups, host_page = _hisparse_mla_layout_inputs(monkeypatch)
    host_budget = (4 + extra_blocks) * host_page

    if ok:
        layout = create_hisparse_layout(config, groups, host_budget=host_budget)
        assert layout.host_num_blocks == 4 + extra_blocks
    else:
        with pytest.raises(ValueError, match="increase host_pool_gib"):
            create_hisparse_layout(config, groups, host_budget=host_budget)


@pytest.mark.parametrize("managed", [True, False])
def test_hisparse_host_pool_shared_with_indexer_offload(monkeypatch, managed):
    """With hisparse_config.auto_total_host_mem_gib, the indexer offload tier vLLM adds
    takes its share of the budget, sized to hold the same tokens as the host
    pool; an explicit KV transfer config keeps host_pool_gib for HiSparse."""
    kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "HiSparseConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"host_pool_gib": 1},
                },
                {"kv_connector": "OffloadingConnector", "kv_role": "kv_both"},
            ]
        },
    )
    hisparse_config = HiSparseConfig(auto_total_host_mem_gib=1 if managed else None)
    config, groups, _ = _hisparse_mla_layout_inputs(
        monkeypatch, kv_transfer_config, hisparse_config
    )
    (indexer,) = [g for g in groups if g.role is KVCacheGroupRole.HISPARSE_INDEXER]
    host_budget = 1000 * 64 * 1024

    layout = create_hisparse_layout(config, groups, host_budget=host_budget)

    indexer_bytes_per_block = cdiv(
        round_up(indexer.page_size_bytes, mmap.PAGESIZE) * 64, indexer.block_size
    )
    assert layout.host_num_blocks == host_budget // (
        layout.host_block_stride + (indexer_bytes_per_block if managed else 0)
    )


@pytest.mark.parametrize(
    "shared_region,indexer_dcp,indexer_copies",
    [(True, 1, 1), (False, 1, 4), (True, 2, 4)],
)
def test_hisparse_host_pool_counts_indexer_offload_copies(
    monkeypatch, shared_region, indexer_dcp, indexer_copies
):
    """Under TP, the indexer tier's share of auto_total_host_mem_gib counts one
    copy when the ranks share it and one per rank otherwise."""
    monkeypatch.setattr(
        "vllm.v1.hisparse.layout.get_device_runtime",
        lambda: SimpleNamespace(
            capabilities=SimpleNamespace(shared_region=shared_region)
        ),
    )
    kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "HiSparseConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"host_pool_gib": 1},
                },
                {"kv_connector": "OffloadingConnector", "kv_role": "kv_both"},
            ]
        },
    )
    config, groups, _ = _hisparse_mla_layout_inputs(
        monkeypatch,
        kv_transfer_config,
        HiSparseConfig(auto_total_host_mem_gib=1),
        tp_size=4,
    )
    config.parallel_config.max_dcp_size = indexer_dcp
    (indexer,) = [g for g in groups if g.role is KVCacheGroupRole.HISPARSE_INDEXER]
    host_budget = 1000 * 64 * 1024

    layout = create_hisparse_layout(config, groups, host_budget=host_budget)

    indexer_bytes_per_block = cdiv(
        round_up(indexer.page_size_bytes, mmap.PAGESIZE) * 64 * indexer_copies,
        indexer.block_size * indexer_dcp,
    )
    assert layout.host_num_blocks == host_budget // (
        layout.host_block_stride + indexer_bytes_per_block
    )


def test_hisparse_derived_specs_do_not_affect_kv_cache_layout(monkeypatch):
    """Workers report HiSparse's device/hot caches, which lay out their own raw
    backing; KV cache layout resolution must skip them."""
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    specs: dict[str, KVCacheLayerConfig] = {
        "model.layers.0.self_attn": full_layer(
            MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=576,
                dtype=torch.bfloat16,
                cache_role=SparseCacheRole.SPARSE,
                is_index_group_leader=True,
            )
        ),
        "model.layers.0.self_attn.indexer": full_layer(
            MLAAttentionSpec(
                block_size=64,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.bfloat16,
                cache_role=SparseCacheRole.INDEXER,
            )
        ),
    }
    config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    config.attention_config.hisparse_config = HiSparseConfig()
    config.model_config.hf_config.index_topk = 128
    reported = specs | {
        name: KVCacheLayerConfig(group.manager_config, spec)
        for group in get_hisparse_kv_cache_groups(config, specs) or []
        if issubclass(group.manager_cls, (HiSparseDeviceManager, HiSparseHotManager))
        for name, spec in group.kv_cache_specs.items()
    }
    assert len(reported) > len(specs)

    layouts = []
    for worker_specs in (specs, reported):
        config.cache_config.kv_cache_layout = None
        layouts.append(
            resolve_kv_cache_layout(
                config, [["BLHNC", "LBNHC"]], list(worker_specs.values())
            )
        )
    assert layouts[0] == layouts[1]


@pytest.mark.parametrize(
    ("host_alignment", "hot_alignment"),
    [(None, 576 * 2), (MultipleOf(64), 64 * 576 * 2), (MultipleOf(32), 32 * 576 * 2)],
)
def test_hisparse_packs_hot_layers_up_to_largest_device_page(
    host_alignment, hot_alignment
):
    """Hybrid models share the device pool with larger non-MLA pages; hot
    layers must pack up to that page, not one group per index group, and
    indexer blocks fill it. Hot blocks are whole rows apart unless the
    attention kernel reads fixed pages."""
    mla = dict(block_size=64, num_kv_heads=1, dtype=torch.bfloat16)
    specs: dict[str, KVCacheSpec] = {}
    for layer in range(2):
        specs[f"model.layers.{layer}.self_attn"] = MLAAttentionSpec(
            head_size=576,
            cache_role=SparseCacheRole.SPARSE,
            is_index_group_leader=True,
            block_stride_alignment=host_alignment,
            **mla,
        )
        specs[f"model.layers.{layer}.self_attn.indexer"] = MLAAttentionSpec(
            head_size=128,
            cache_role=SparseCacheRole.INDEXER,
            **mla,
        )
    specs["model.layers.2.self_attn"] = AttentionSpec(
        block_size=64, num_kv_heads=1, head_size=4096, dtype=torch.bfloat16
    )
    config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    config.attention_config.hisparse_config = HiSparseConfig()
    config.model_config.hf_text_config.index_topk = 128

    groups = get_hisparse_kv_cache_groups(
        config, {name: full_layer(spec) for name, spec in specs.items()}
    )
    assert groups is not None
    hot_groups = [g for g in groups if issubclass(g.manager_cls, HiSparseHotManager)]
    assert len(hot_groups) == 1
    assert len(hot_groups[0].layer_names) == 2
    hot_spec = uniform_spec(hot_groups[0])
    assert hot_spec.get_block_stride_alignment() == hot_alignment
    (indexer_group,) = (
        g for g in groups if g.role == KVCacheGroupRole.HISPARSE_INDEXER
    )
    assert indexer_group.block_size == 2048


@pytest.mark.parametrize(
    ("kv_cache_layout", "indexer_block_size"), [(None, 4096), ("BLHNC", 2304)]
)
def test_hisparse_indexer_pages_divide_pool_block(kv_cache_layout, indexer_block_size):
    """A block-outer pool block is whole hot rows, and indexer kernel pages
    spread out to divide it when growing it to whole pages costs more."""
    mla = dict(block_size=64, num_kv_heads=1, dtype=torch.bfloat16)
    specs: dict[str, KVCacheSpec] = {
        "model.layers.0.self_attn": MLAAttentionSpec(
            head_size=576,
            cache_role=SparseCacheRole.SPARSE,
            is_index_group_leader=True,
            **mla,
        ),
        "model.layers.0.self_attn.indexer": MLAAttentionSpec(
            head_size=128,
            cache_role=SparseCacheRole.INDEXER,
            block_stride_alignment=MultipleOf(64),
            **mla,
        ),
        "model.layers.1.self_attn": AttentionSpec(
            block_size=64, num_kv_heads=1, head_size=4096, dtype=torch.bfloat16
        ),
    }
    config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    config.attention_config.hisparse_config = HiSparseConfig()
    config.cache_config.kv_cache_layout = kv_cache_layout
    config.model_config.hf_text_config.index_topk = 128

    groups = get_hisparse_kv_cache_groups(
        config, {name: full_layer(spec) for name, spec in specs.items()}
    )
    assert groups is not None
    (indexer_group,) = (
        g for g in groups if g.role == KVCacheGroupRole.HISPARSE_INDEXER
    )
    assert indexer_group.block_size == indexer_block_size
    if kv_cache_layout is not None:
        assert _pool_bytes_per_block(config, groups) == 1_049_472


def test_hisparse_rejects_deepseek_v4():
    full_specs = {
        "model.layers.0.attn": MLAAttentionSpec(
            block_size=256,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            model_version="deepseek_v4",
        )
    }
    config = SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=HiSparseConfig()),
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=512)),
        cache_config=SimpleNamespace(num_gpu_blocks_override=7, kv_cache_layout=None),
    )

    with pytest.raises(ValueError, match="does not support DeepSeek V4"):
        get_hisparse_kv_cache_groups(
            config, {name: full_layer(spec) for name, spec in full_specs.items()}
        )


@pytest.fixture(autouse=True)
def _auto_init_hash_fn(request):
    hash_fn: Callable
    if "hash_fn" in request.fixturenames:
        hash_fn = request.getfixturevalue("hash_fn")
    else:
        hash_fn = sha256
    init_none_hash(hash_fn)


def make_request(
    request_id: str,
    prompt_token_ids: list[int] | None,
    block_size: int = 3,
    hash_fn: Callable = hash,
    mm_positions: list[PlaceholderRange] | None = None,
    mm_hashes: list[str] | None = None,
    cache_salt: str | None = None,
    prompt_embeds: torch.Tensor | None = None,
    num_hash_lookahead_tokens: int = 0,
    num_prompt_embeds_hash_threads: int = 1,
):
    mm_features = []
    if mm_positions is not None:
        for j, position in enumerate(mm_positions):
            identifier = mm_hashes[j] if mm_hashes else f"hash_{j}"
            mm_feature = MultiModalFeatureSpec(
                data=MultiModalKwargsItem.dummy(),
                mm_position=position,
                identifier=identifier,
                modality="image",
            )
            mm_features.append(mm_feature)

    sampling_params = SamplingParams(max_tokens=17)
    sampling_params.update_from_generation_config({}, eos_token_id=100)

    return Request(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        mm_features=mm_features if mm_features else None,
        sampling_params=sampling_params,
        pooling_params=None,
        lora_request=None,
        cache_salt=cache_salt,
        block_hasher=get_request_block_hasher(
            block_size,
            hash_fn,
            num_hash_lookahead_tokens,
            num_prompt_embeds_hash_threads,
        ),
        prompt_embeds=prompt_embeds,
    )


@pytest.mark.parametrize("dcp", [1, 4])
def test_effective_attention_block_size_matches_events(dcp):
    from vllm.distributed.kv_events import BlockStored
    from vllm.v1.engine.core import EngineCore

    config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["attention"], new_kv_cache_spec()),
        ],
    )
    manager = KVCacheManager(
        config,
        max_model_len=256,
        scheduler_block_size=16 * dcp,
        hash_block_size=16 * dcp,
        dcp_world_size=dcp,
        enable_kv_cache_events=True,
    )
    core = EngineCore.__new__(EngineCore)
    core.vllm_config = SimpleNamespace(cache_config=CacheConfig(block_size=16))
    core.scheduler = SimpleNamespace(kv_cache_manager=manager)
    core._initialize_effective_attention_block_size()
    block_size = core.vllm_config.cache_config.effective_attention_block_size
    assert block_size == 16 * dcp

    request = make_request(
        "block-size", list(range(64)), block_size=16 * dcp, hash_fn=sha256
    )
    assert manager.allocate_slots(request, 64) is not None
    assert [
        event.block_size
        for event in manager.take_events()
        if isinstance(event, BlockStored)
    ] == [block_size]


def test_kv_cache_config_selects_only_transferable_groups():
    """Connectors must see a stable projection of transfer-eligible groups."""
    groups = [
        new_kv_cache_group(["layer.0"], new_kv_cache_spec()),
        new_kv_cache_group(["layer.1"], new_kv_cache_spec(), enable_kv_transfer=False),
        new_kv_cache_group(["layer.2"], new_kv_cache_spec()),
    ]
    config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )

    assert config.transfer_group_ids == (0, 2)
    assert config.transfer_groups == (groups[0], groups[2])
    assert config.transfer_group_index_by_layer == {"layer.0": 0, "layer.2": 1}
    first_blocks = [1, 2]
    third_blocks = [4]
    assert config.select_transfer_block_ids((first_blocks, [3], third_blocks)) == (
        first_blocks,
        third_blocks,
    )


def test_kv_cache_config_selects_prefix_cacheable_groups():
    """Prefix stores exclude scratch state without changing transfer groups."""
    full_group = new_kv_cache_group(["full"], new_kv_cache_spec())
    qsa_group = new_kv_cache_group(
        ["qsa"],
        CircularBufferManager.layer_config(
            AttentionSpec(
                block_size=4,
                num_kv_heads=1,
                head_size=64,
                head_size_v=0,
                dtype=torch.float16,
            )
        ),
    )
    disabled_group = new_kv_cache_group(
        ["disabled"], new_kv_cache_spec(), enable_kv_transfer=False
    )
    config = KVCacheConfig(
        num_blocks=1,
        kv_cache_tensors=[],
        kv_cache_groups=[full_group, qsa_group, disabled_group],
    )
    assert config.transfer_group_ids == (0, 1)
    assert config.select_transfer_block_ids(([1], [2], [3])) == ([1], [2])
    assert config.prefix_cacheable_group_ids == (0,)
    assert config.prefix_cacheable_groups == (full_group,)


def test_kv_cache_blocks_selects_requested_groups():
    blocks = KVCacheBlocks(
        (
            [KVCacheBlock(1)],
            [KVCacheBlock(2)],
            [KVCacheBlock(3)],
        )
    )

    assert blocks.get_block_ids(group_ids=(0, 2)) == ([1], [3])


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
def test_none_hash(monkeypatch, hash_fn):
    import vllm.v1.core.kv_cache_utils

    # case 1: PYTHONHASHSEED is not set -> deterministic default seed so that
    # independent processes compute identical block hashes for identical
    # content (e.g. for KV cache reuse across nodes).
    with monkeypatch.context() as m:
        m.delenv("PYTHONHASHSEED", raising=False)
        reloaded_kv_cache_utils = importlib.reload(vllm.v1.core.kv_cache_utils)
        reloaded_kv_cache_utils.init_none_hash(hash_fn)
        none_hash = reloaded_kv_cache_utils.NONE_HASH
        assert isinstance(none_hash, bytes)
        assert none_hash != b""
        assert none_hash == hash_fn(reloaded_kv_cache_utils.DEFAULT_NONE_HASH_SEED)
        # deterministic across re-initialization within the same environment
        reloaded_kv_cache_utils.init_none_hash(hash_fn)
        assert none_hash == reloaded_kv_cache_utils.NONE_HASH

    # case 2: PYTHONHASHSEED is set, use the seed and hash_fn
    with monkeypatch.context() as m:
        m.setenv("PYTHONHASHSEED", "python hash seed")
        reloaded_kv_cache_utils = importlib.reload(vllm.v1.core.kv_cache_utils)
        reloaded_kv_cache_utils.init_none_hash(hash_fn)
        assert reloaded_kv_cache_utils.NONE_HASH is not None
        assert isinstance(reloaded_kv_cache_utils.NONE_HASH, bytes)
        assert hash_fn("python hash seed") == reloaded_kv_cache_utils.NONE_HASH


@pytest.mark.parametrize("non_crypto_fn", [xxhash, xxhash_cbor])
def test_none_hash_seed_random_for_non_crypto(monkeypatch, non_crypto_fn):
    """Non-cryptographic algorithms keep the per-process random seed.

    A deterministic seed is safe for SHA-256, whose collision resistance does
    not depend on a secret, but xxHash is not collision resistant: a known seed
    would let an attacker precompute colliding blocks offline. Keep the
    unpredictable seed there unless the operator opts into a shared one.
    """
    # PYTHONHASHSEED unset -> unpredictable, differs per resolution.
    with monkeypatch.context() as m:
        m.delenv("PYTHONHASHSEED", raising=False)
        seeds = {kv_cache_utils.resolve_none_hash_seed(non_crypto_fn) for _ in range(5)}
        assert len(seeds) == 5
        assert kv_cache_utils.DEFAULT_NONE_HASH_SEED not in seeds

    # PYTHONHASHSEED set -> operator opt-in wins, so peers can share a cache.
    with monkeypatch.context() as m:
        m.setenv("PYTHONHASHSEED", "12345")
        assert kv_cache_utils.resolve_none_hash_seed(non_crypto_fn) == "12345"


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
def test_none_hash_seed_deterministic_for_crypto(monkeypatch, hash_fn):
    with monkeypatch.context() as m:
        m.delenv("PYTHONHASHSEED", raising=False)
        seed = kv_cache_utils.resolve_none_hash_seed(hash_fn)
        assert seed == kv_cache_utils.DEFAULT_NONE_HASH_SEED
        assert seed == kv_cache_utils.resolve_none_hash_seed(hash_fn)


def test_get_none_hash_seed_reports_effective_seed(monkeypatch):
    """P2P advertises the seed NONE_HASH was actually derived from.

    The P2P tier is constructed before init_none_hash runs, so it must read the
    resolved seed lazily rather than re-deriving it.
    """
    import vllm.v1.core.kv_cache_utils

    with monkeypatch.context() as m:
        m.delenv("PYTHONHASHSEED", raising=False)
        reloaded = importlib.reload(vllm.v1.core.kv_cache_utils)
        reloaded.init_none_hash(sha256)
        assert reloaded.get_none_hash_seed() == reloaded.DEFAULT_NONE_HASH_SEED

    with monkeypatch.context() as m:
        m.setenv("PYTHONHASHSEED", "12345")
        reloaded = importlib.reload(vllm.v1.core.kv_cache_utils)
        reloaded.init_none_hash(sha256)
        assert reloaded.get_none_hash_seed() == "12345"


def test_kv_cache_block():
    # Test KVCacheBlock initialization
    block = KVCacheBlock(block_id=0)
    assert block.block_id == 0
    assert block.ref_cnt == 0
    assert block.block_hash is None

    # Test reference count manipulation
    block.ref_cnt += 1
    assert block.ref_cnt == 1
    block.ref_cnt -= 1
    assert block.ref_cnt == 0

    # Test block hash setting and resetting
    block_hash = make_block_hash_with_group_id(BlockHash(b"abc"), 0)
    block.set_block_hash(block_hash)
    assert block.block_hash == block_hash

    block.reset_hash()
    assert block.block_hash is None


def test_kv_cache_block_uses_slots():
    block = KVCacheBlock(block_id=0)

    # Slots eliminate per-instance __dict__, saving ~264 bytes per block.
    # At 100K+ blocks this avoids tens of MB of overhead and GC pressure.
    assert not hasattr(block, "__dict__")

    # Verify that slots actually prevent dynamic attribute assignment.
    with pytest.raises(AttributeError):
        block.unexpected_field = True  # type: ignore[attr-defined]


def test_free_kv_cache_block_queue_initialization():
    # Test with a single block
    block = KVCacheBlock(block_id=0)
    queue = FreeKVCacheBlockQueue([block])
    assert queue.num_free_blocks == 1
    assert queue.fake_free_list_head.next_free_block is block
    assert queue.fake_free_list_tail.prev_free_block is block


def test_free_kv_cache_block_queue_operations():
    # Create a list of KVCacheBlock objects
    blocks = [KVCacheBlock(block_id=i) for i in range(5)]

    # Create a FreeKVCacheBlockQueue with these blocks
    queue = FreeKVCacheBlockQueue(blocks)

    # Check initial state
    assert queue.num_free_blocks == 5
    assert queue.fake_free_list_head.next_free_block is blocks[0]
    assert queue.fake_free_list_tail.prev_free_block is blocks[4]

    # Pop the first block
    block1 = queue.popleft()
    assert block1 == blocks[0]
    assert queue.num_free_blocks == 4
    assert queue.fake_free_list_head.next_free_block is blocks[1]
    assert queue.fake_free_list_tail.prev_free_block is blocks[4]

    # Remove a block from the middle
    block_to_remove = blocks[2]
    queue.remove(block_to_remove)
    assert queue.num_free_blocks == 3
    assert blocks[1].next_free_block is blocks[3]
    assert blocks[3].prev_free_block is blocks[1]

    # Append a block back
    queue.append(block_to_remove)
    assert queue.num_free_blocks == 4
    assert queue.fake_free_list_tail.prev_free_block is block_to_remove
    assert block_to_remove.prev_free_block is blocks[4]
    assert block_to_remove.next_free_block is queue.fake_free_list_tail

    # Pop blocks until empty
    for _ in range(4):
        queue.popleft()
    assert queue.num_free_blocks == 0
    assert queue.fake_free_list_head.next_free_block is queue.fake_free_list_tail
    assert queue.fake_free_list_tail.prev_free_block is queue.fake_free_list_head

    # Attempt to pop from an empty queue
    with pytest.raises(ValueError) as e:
        queue.popleft()
    assert str(e.value) == "No free blocks available"


def test_free_kv_cache_block_queue_append_n():
    # Create an empty FreeKVCacheBlockQueue with these blocks
    queue = FreeKVCacheBlockQueue([])
    blocks = [KVCacheBlock(block_id=i) for i in range(6)]
    # Append 0 block
    # fake_head->fake_tail
    queue.append_n([])
    assert queue.num_free_blocks == 0
    assert queue.fake_free_list_head.next_free_block is queue.fake_free_list_tail
    assert queue.fake_free_list_tail.prev_free_block is queue.fake_free_list_head
    # Append 1 block
    # fake_head->b0->fake_tail
    queue.append_n(blocks[0:1])
    assert queue.num_free_blocks == 1
    assert queue.fake_free_list_head.next_free_block is blocks[0]
    assert blocks[0].prev_free_block is queue.fake_free_list_head
    assert blocks[0].next_free_block is queue.fake_free_list_tail
    assert queue.fake_free_list_tail.prev_free_block is blocks[0]
    # Append 2 blocks
    # fake_head->b0->b4->b5->fake_tail
    queue.append_n(blocks[4:6])
    assert queue.num_free_blocks == 3
    assert queue.fake_free_list_head.next_free_block is blocks[0]
    assert blocks[0].prev_free_block is queue.fake_free_list_head
    assert blocks[0].next_free_block is blocks[4]
    assert blocks[4].prev_free_block is blocks[0]
    assert blocks[4].next_free_block is blocks[5]
    assert blocks[5].prev_free_block is blocks[4]
    assert blocks[5].next_free_block is queue.fake_free_list_tail
    assert queue.fake_free_list_tail.prev_free_block is blocks[5]
    # Append 3 blocks
    # fake_head->b0->b4->b5->b1->b2->b3->fake_tail
    queue.append_n(blocks[1:4])
    assert queue.num_free_blocks == 6
    assert queue.fake_free_list_head.next_free_block is blocks[0]
    assert blocks[0].prev_free_block is queue.fake_free_list_head
    assert blocks[0].next_free_block is blocks[4]
    assert blocks[4].prev_free_block is blocks[0]
    assert blocks[4].next_free_block is blocks[5]
    assert blocks[5].prev_free_block is blocks[4]
    assert blocks[5].next_free_block is blocks[1]
    assert blocks[1].prev_free_block is blocks[5]
    assert blocks[1].next_free_block is blocks[2]
    assert blocks[2].prev_free_block is blocks[1]
    assert blocks[2].next_free_block is blocks[3]
    assert blocks[3].prev_free_block is blocks[2]
    assert blocks[3].next_free_block is queue.fake_free_list_tail
    assert queue.fake_free_list_tail.prev_free_block is blocks[3]

    # Create an empty FreeKVCacheBlockQueue
    invalid_queue = FreeKVCacheBlockQueue([])
    # set prev_free_block to None and this will cause assertion in append_n
    invalid_queue.fake_free_list_tail.prev_free_block = None
    with pytest.raises(AssertionError):
        # Append 1 block
        # fake_head->fake_tail
        invalid_queue.append_n(blocks[0:1])
    assert invalid_queue.num_free_blocks == 0
    assert (
        invalid_queue.fake_free_list_head.next_free_block
        == invalid_queue.fake_free_list_tail
    )


def test_free_kv_cache_block_queue_prepend_n():
    # Seed the queue with one block so prepend has an existing head to splice
    # in front of (fake_head->b0->fake_tail).
    blocks = [KVCacheBlock(block_id=i) for i in range(6)]
    queue = FreeKVCacheBlockQueue(blocks[0:1])

    # Prepend 0 blocks is a no-op.
    queue.prepend_n([])
    assert queue.num_free_blocks == 1
    assert queue.fake_free_list_head.next_free_block is blocks[0]

    # Prepend 2 blocks; they land in front of the existing head, in order.
    # fake_head->b4->b5->b0->fake_tail
    queue.prepend_n(blocks[4:6])
    assert queue.num_free_blocks == 3
    assert queue.fake_free_list_head.next_free_block is blocks[4]
    assert blocks[4].prev_free_block is queue.fake_free_list_head
    assert blocks[4].next_free_block is blocks[5]
    assert blocks[5].prev_free_block is blocks[4]
    assert blocks[5].next_free_block is blocks[0]
    assert blocks[0].prev_free_block is blocks[5]
    assert blocks[0].next_free_block is queue.fake_free_list_tail
    assert queue.fake_free_list_tail.prev_free_block is blocks[0]

    # A second prepend goes ahead of everything previously prepended.
    # fake_head->b1->b2->b4->b5->b0->fake_tail
    queue.prepend_n(blocks[1:3])
    assert queue.num_free_blocks == 5
    assert queue.fake_free_list_head.next_free_block is blocks[1]
    assert blocks[1].next_free_block is blocks[2]
    assert blocks[2].next_free_block is blocks[4]

    # The popleft order reflects the front-to-back queue order.
    assert [queue.popleft().block_id for _ in range(5)] == [1, 2, 4, 5, 0]
    assert queue.num_free_blocks == 0


def test_free_kv_cache_block_queue_popleft_n():
    blocks = [KVCacheBlock(block_id=i) for i in range(6)]
    # Create an empty FreeKVCacheBlockQueue with these blocks
    queue = FreeKVCacheBlockQueue(
        [blocks[1], blocks[3], blocks[5], blocks[4], blocks[0], blocks[2]]
    )
    assert queue.num_free_blocks == 6
    assert queue.fake_free_list_head.next_free_block is blocks[1]
    assert blocks[1].prev_free_block is queue.fake_free_list_head
    assert blocks[1].next_free_block is blocks[3]
    assert blocks[3].prev_free_block is blocks[1]
    assert blocks[3].next_free_block is blocks[5]
    assert blocks[5].prev_free_block is blocks[3]
    assert blocks[5].next_free_block is blocks[4]
    assert blocks[4].prev_free_block is blocks[5]
    assert blocks[4].next_free_block is blocks[0]
    assert blocks[0].prev_free_block is blocks[4]
    assert blocks[0].next_free_block is blocks[2]
    assert blocks[2].prev_free_block is blocks[0]
    assert blocks[2].next_free_block is queue.fake_free_list_tail
    assert queue.fake_free_list_tail.prev_free_block is blocks[2]

    # Pop 0 block
    # fake_head->b1->b3->b5->b4->b0->b2->fake_tail
    assert len(queue.popleft_n(0)) == 0
    assert queue.num_free_blocks == 6
    # Pop 1 block
    # fake_head->b3->b5->b4->b0->b2->fake_tail
    result_blocks = queue.popleft_n(1)
    assert queue.num_free_blocks == 5
    assert len(result_blocks) == 1
    assert result_blocks[0] is blocks[1]
    for block in result_blocks:
        assert block.prev_free_block is None
        assert block.next_free_block is None
    # Pop 2 blocks
    # fake_head->b4->b0->b2->fake_tail
    result_blocks = queue.popleft_n(2)
    assert len(result_blocks) == 2
    assert queue.num_free_blocks == 3
    assert result_blocks[0] is blocks[3]
    assert result_blocks[1] is blocks[5]
    for block in result_blocks:
        assert block.prev_free_block is None
        assert block.next_free_block is None
    # Pop 3 blocks
    # fake_head->fake_tail
    result_blocks = queue.popleft_n(3)
    assert len(result_blocks) == 3
    assert queue.num_free_blocks == 0
    assert result_blocks[0] is blocks[4]
    assert result_blocks[1] is blocks[0]
    assert result_blocks[2] is blocks[2]
    for block in result_blocks:
        assert block.prev_free_block is None
        assert block.next_free_block is None


@pytest.mark.parametrize("num_blocks", [1, 2, 16])
def test_free_kv_cache_block_queue_popleft_n_drain_and_refill(num_blocks):
    """Draining a batch must leave the sentinels ready for reuse."""
    blocks = [KVCacheBlock(block_id=i) for i in range(num_blocks)]
    queue = FreeKVCacheBlockQueue(blocks)

    assert queue.popleft_n(num_blocks) == blocks
    assert queue.num_free_blocks == 0
    assert queue.fake_free_list_head.next_free_block is queue.fake_free_list_tail
    assert queue.fake_free_list_tail.prev_free_block is queue.fake_free_list_head
    assert all(b.prev_free_block is None and b.next_free_block is None for b in blocks)
    assert queue.popleft_n(0) == []

    queue.append_n(blocks)
    assert queue.popleft_n(num_blocks) == blocks
    assert queue.num_free_blocks == 0


def test_free_kv_cache_block_queue_get_all_free_blocks():
    # Create a list of KVCacheBlock objects
    blocks = [KVCacheBlock(block_id=i) for i in range(5)]

    # Create a FreeKVCacheBlockQueue with these blocks
    queue = FreeKVCacheBlockQueue(blocks)

    # Check all blocks are correctly retrieved
    assert queue.get_all_free_blocks() == blocks

    # Pop a block and check again
    queue.popleft()
    assert queue.get_all_free_blocks() == blocks[1:]

    # Remove a block and check again
    block_to_remove = blocks[2]
    queue.remove(block_to_remove)
    assert queue.get_all_free_blocks() == blocks[1:2] + blocks[3:]

    # Append a block back and check again
    queue.append(block_to_remove)
    assert queue.get_all_free_blocks() == blocks[1:2] + blocks[3:] + [block_to_remove]


def test_free_kv_cache_block_queue_insert_before_cached():
    """Middle-tier blocks sit after prepended blocks and before appended ones."""
    blocks = [KVCacheBlock(block_id=i) for i in range(8)]
    queue = FreeKVCacheBlockQueue(blocks[:2])  # [0, 1] (uncached)

    # Inserting before any append places blocks at the tail without setting
    # _cached_head, so subsequent appends still follow them.
    queue.insert_before_cached([blocks[2]])
    assert [b.block_id for b in queue.get_all_free_blocks()] == [0, 1, 2]

    queue.append_n([blocks[3], blocks[4]])
    assert [b.block_id for b in queue.get_all_free_blocks()] == [0, 1, 2, 3, 4]

    # Repeated middle-tier inserts preserve FIFO order before _cached_head (3).
    queue.insert_before_cached([blocks[5], blocks[6]])
    queue.prepend_n([blocks[7]])
    assert [b.block_id for b in queue.get_all_free_blocks()] == [
        7,
        0,
        1,
        2,
        5,
        6,
        3,
        4,
    ]
    assert queue.num_free_blocks == 8

    # Removing _cached_head (3) advances it to 4.
    queue.remove(blocks[3])
    queue.insert_before_cached([blocks[3]])
    assert [b.block_id for b in queue.get_all_free_blocks()] == [
        7,
        0,
        1,
        2,
        5,
        6,
        3,
        4,
    ]

    # Removing the last appended block (4) clears _cached_head to None.
    queue.remove(blocks[4])
    queue.append(blocks[4])
    assert [b.block_id for b in queue.get_all_free_blocks()] == [
        7,
        0,
        1,
        2,
        5,
        6,
        3,
        4,
    ]


@pytest.mark.parametrize("pop_mode", ["popleft", "popleft_1", "popleft_n"])
def test_free_kv_cache_block_queue_cached_head_across_pops(pop_mode):
    """Popping past _cached_head updates it so later middle-tier inserts stay
    ahead of remaining appended blocks (and clear it when drained)."""
    blocks = [KVCacheBlock(block_id=i) for i in range(5)]
    queue = FreeKVCacheBlockQueue([blocks[0]])
    queue.append_n([blocks[1], blocks[2], blocks[3]])

    if pop_mode == "popleft":
        popped = [queue.popleft(), queue.popleft()]
    elif pop_mode == "popleft_1":
        popped = queue.popleft_n(1) + queue.popleft_n(1)
    else:
        popped = queue.popleft_n(2)
    assert [b.block_id for b in popped] == [0, 1]

    # Remaining queue is [2, 3] with _cached_head at 2.
    queue.insert_before_cached([blocks[4]])
    assert [b.block_id for b in queue.get_all_free_blocks()] == [4, 2, 3]

    # Draining the queue clears _cached_head cleanly.
    drained = queue.popleft_n(queue.num_free_blocks)
    assert [b.block_id for b in drained] == [4, 2, 3]
    queue.insert_before_cached([blocks[0]])
    queue.append(blocks[1])
    assert [b.block_id for b in queue.get_all_free_blocks()] == [0, 1]


def test_free_kv_cache_block_queue_reset_cached_head():
    blocks = [KVCacheBlock(block_id=i) for i in range(4)]
    queue = FreeKVCacheBlockQueue([])
    queue.append_n([blocks[0], blocks[1]])
    queue.reset_cached_head()
    # After reset, all existing blocks act as uncached; middle-tier inserts go
    # after them and before new appends.
    queue.insert_before_cached([blocks[2]])
    queue.append(blocks[3])
    assert [b.block_id for b in queue.get_all_free_blocks()] == [0, 1, 2, 3]


def test_block_pool_free_and_deprioritize_blocks_ordering():
    """free_blocks + deprioritize_blocks keeps [uncached, deprioritized, LRU]."""
    from vllm.v1.core.block_pool import BlockPool

    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=16)
    c_lru, d1, d2, d3, pinned, uncached = pool.get_new_blocks(6)
    for idx, blk in enumerate((c_lru, d1, d2, d3, pinned)):
        blk.set_block_hash(
            make_block_hash_with_group_id(BlockHash(f"h{idx}".encode()), 0)
        )
    pool.touch([pinned])  # ref_cnt == 2; stays referenced after one free_blocks.

    pool.free_blocks([c_lru])
    for batch in ([d1, d2, pinned], [d3, uncached]):
        pool.free_blocks(batch)
        before_count = pool.free_block_queue.num_free_blocks
        pool.deprioritize_blocks(b for b in batch if b.block_hash is not None)
        assert pool.free_block_queue.num_free_blocks == before_count

    # 8 blocks total: 1 null block + 1 still-pinned block -> 6 free blocks.
    assert pool.free_block_queue.num_free_blocks == 6
    free_ids = [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]
    assert free_ids[0] == uncached.block_id
    assert free_ids[-4:] == [d1.block_id, d2.block_id, d3.block_id, c_lru.block_id]
    assert pinned.block_id not in free_ids
    assert pool.get_new_blocks(1)[0].block_id == uncached.block_id
    assert d1.block_hash is not None


def test_generate_block_hash_extra_keys():
    request = make_request(
        request_id="0",
        prompt_token_ids=[_ for _ in range(20)],
        mm_positions=[
            PlaceholderRange(offset=0, length=5),
            PlaceholderRange(offset=10, length=5),
        ],
        mm_hashes=["hash1", "hash2"],
    )

    # Test with no extra keys
    extra_keys, next_mm_idx = generate_block_hash_extra_keys(request, 0, 5, 0)
    assert extra_keys == (("mm", "hash1", 0),)
    assert next_mm_idx == 1

    # Test with partial overlap
    extra_keys, next_mm_idx = generate_block_hash_extra_keys(request, 3, 8, 0)
    assert extra_keys == (("mm", "hash1", -3),)
    assert next_mm_idx == 1

    # Test with no overlap
    extra_keys, next_mm_idx = generate_block_hash_extra_keys(request, 6, 10, 0)
    assert extra_keys is None
    assert next_mm_idx == 1

    # Test with multiple extra keys
    extra_keys, next_mm_idx = generate_block_hash_extra_keys(request, 0, 15, 0)
    assert extra_keys == (("mm", "hash1", 0), ("mm", "hash2", 10))
    assert next_mm_idx == 2


def test_generate_block_hash_extra_keys_no_mm_inputs():
    request = make_request(
        request_id="0",
        prompt_token_ids=[_ for _ in range(6)],
        mm_positions=None,
        mm_hashes=None,
    )

    extra_keys, next_mm_idx = generate_block_hash_extra_keys(request, 0, 5, 0)
    assert extra_keys is None
    assert next_mm_idx == 0


def test_generate_block_hash_extra_keys_cache_salt():
    request = make_request(
        request_id="0",
        prompt_token_ids=[_ for _ in range(6)],
        mm_positions=None,
        mm_hashes=None,
        cache_salt="salt",
    )

    # salt is added for the first token
    extra_keys, _ = generate_block_hash_extra_keys(request, 0, 1, 0)
    assert extra_keys == (("cache_salt", "salt"),)
    extra_keys, _ = generate_block_hash_extra_keys(request, 0, 10, 0)
    assert extra_keys == (("cache_salt", "salt"),)

    # no salt added for other tokens
    extra_keys, _ = generate_block_hash_extra_keys(request, 1, 2, 0)
    assert extra_keys is None
    extra_keys, _ = generate_block_hash_extra_keys(request, 6, 10, 0)
    assert extra_keys is None

    # works together with other extra keys
    request_mm = make_request(
        request_id="0",
        prompt_token_ids=[_ for _ in range(20)],
        mm_positions=[
            PlaceholderRange(offset=0, length=5),
        ],
        mm_hashes=["hash1"],
        cache_salt="salt",
    )

    # Test with no extra keys
    extra_keys, next_mm_idx = generate_block_hash_extra_keys(request_mm, 0, 5, 0)
    assert extra_keys == (("mm", "hash1", 0), ("cache_salt", "salt"))
    assert next_mm_idx == 1


def test_generate_block_hash_extra_keys_prompt_embeds():
    prompt_embeds = torch.randn(10, 3)
    request = make_request(
        request_id="0",
        prompt_token_ids=None,
        mm_positions=None,
        mm_hashes=None,
        prompt_embeds=prompt_embeds,
    )

    # Test with prompt embeds for the first block
    extra_keys, _ = generate_block_hash_extra_keys(request, 0, 5, 0)
    expected_embeds = prompt_embeds[0:5]
    expected_hash = hashlib.sha256(kv_cache_utils.tensor_data(expected_embeds)).digest()
    assert extra_keys == (("prompt_embeds", expected_hash),)

    # Test with prompt embeds for the second block
    extra_keys, _ = generate_block_hash_extra_keys(request, 5, 10, 0)
    expected_embeds = prompt_embeds[5:10]
    expected_hash = hashlib.sha256(kv_cache_utils.tensor_data(expected_embeds)).digest()
    assert extra_keys == (("prompt_embeds", expected_hash),)


def test_generate_block_hash_extra_keys_prompt_embeds_cached(monkeypatch):
    prompt_embeds = torch.randn(10, 3)
    request = make_request(
        request_id="0",
        prompt_token_ids=None,
        mm_positions=None,
        mm_hashes=None,
        prompt_embeds=prompt_embeds,
        block_size=20,
    )

    num_tensor_data_calls = 0
    original_tensor_data = kv_cache_utils.tensor_data

    def counting_tensor_data(tensor: torch.Tensor):
        nonlocal num_tensor_data_calls
        num_tensor_data_calls += 1
        return original_tensor_data(tensor)

    monkeypatch.setattr(kv_cache_utils, "tensor_data", counting_tensor_data)

    extra_keys_1, _ = generate_block_hash_extra_keys(request, 0, 5, 0)
    extra_keys_2, _ = generate_block_hash_extra_keys(request, 0, 5, 0)
    assert extra_keys_1 == extra_keys_2
    assert num_tensor_data_calls == 1


def test_generate_block_hash_extra_keys_different_prompt_embeds():
    prompt_embeds1 = torch.randn(10, 3)
    prompt_embeds2 = torch.randn(10, 3)
    request1 = make_request(
        request_id="0",
        prompt_token_ids=None,
        mm_positions=None,
        mm_hashes=None,
        prompt_embeds=prompt_embeds1,
    )
    request2 = make_request(
        request_id="1",
        prompt_token_ids=None,
        mm_positions=None,
        mm_hashes=None,
        prompt_embeds=prompt_embeds2,
    )

    extra_keys1, _ = generate_block_hash_extra_keys(request1, 0, 5, 0)
    extra_keys2, _ = generate_block_hash_extra_keys(request2, 0, 5, 0)
    assert extra_keys1 != extra_keys2


def test_generate_block_hash_extra_keys_lora():
    request = make_request(
        request_id="0",
        prompt_token_ids=[_ for _ in range(6)],
    )

    request.lora_request = LoRARequest(
        lora_name="test_lora_adapter", lora_int_id=1, lora_path="/path/to/lora"
    )

    extra_keys, _ = generate_block_hash_extra_keys(request, 0, 3, 0)
    assert extra_keys == (("lora", "test_lora_adapter", "/path/to/lora"),)

    request.lora_request = None
    extra_keys, _ = generate_block_hash_extra_keys(request, 0, 3, 0)
    assert extra_keys is None


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
def test_lora_name_and_cache_salt_block_hashes_do_not_collide(hash_fn):
    """A cache_salt equal to a LoRA name must not share that LoRA's blocks."""
    lora_request = LoRARequest(
        lora_name="foo", lora_int_id=1, lora_path="/path/to/lora"
    )
    lora_req = Request(
        request_id="lora",
        prompt_token_ids=[0, 1, 2],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        lora_request=lora_request,
        block_hasher=get_request_block_hasher(3, hash_fn),
    )
    salted_req = make_request("salted", [0, 1, 2], hash_fn=hash_fn, cache_salt="foo")

    assert lora_req.block_hashes[0] != salted_req.block_hashes[0]


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
def test_lora_path_or_version_change_changes_block_hashes(hash_fn):
    """A LoRA name must not reuse blocks of another adapter or weight version."""

    def make_lora_request(lora_path: str, lora_version: str | None = None) -> Request:
        return Request(
            request_id="lora",
            prompt_token_ids=[0, 1, 2],
            sampling_params=SamplingParams(max_tokens=1),
            pooling_params=None,
            lora_request=LoRARequest(
                lora_name="foo",
                lora_int_id=1,
                lora_path=lora_path,
                lora_version=lora_version,
            ),
            block_hasher=get_request_block_hasher(3, hash_fn),
        )

    requests = [
        make_lora_request("/path/to/lora_a"),
        make_lora_request("/path/to/lora_b"),
        make_lora_request("/path/to/lora_a", "step-1"),
        make_lora_request("/path/to/lora_a", "step-2"),
    ]

    assert len({request.block_hashes[0] for request in requests}) == len(requests)


def test_to_event_extra_keys_keeps_untagged_event_format():
    """KV events keep publishing the extra-key shapes consumers already parse."""
    request = make_request(
        "0",
        list(range(10)),
        mm_positions=[PlaceholderRange(offset=2, length=3)],
        mm_hashes=["hash1"],
        cache_salt="salt",
    )
    request.lora_request = LoRARequest(
        lora_name="adapter", lora_int_id=1, lora_path="/path/to/lora"
    )

    extra_keys, _ = generate_block_hash_extra_keys(request, 0, 5, 0)

    assert extra_keys == (
        ("lora", "adapter", "/path/to/lora"),
        ("mm", "hash1", 2),
        ("cache_salt", "salt"),
    )
    event_keys = ("adapter", ("hash1", 2), "salt")
    assert to_event_extra_keys([extra_keys, None]) == [event_keys, None]
    assert to_event_extra_keys([]) is None
    assert to_event_extra_keys(None) is None


def test_kv_event_fields_are_the_ones_the_rust_frontend_forwards():
    """The Rust frontend decodes KV events field by field to serve them over
    gRPC, so it does not forward an event type or field it does not know."""
    (events,) = get_args(get_type_hints(KVEventBatch)["events"])
    fields = {
        struct.__name__: [field.encode_name for field in msgspec.structs.fields(struct)]
        for struct in (KVEventBatch, *get_args(events))
    }
    assert fields == {
        "KVEventBatch": ["ts", "events", "data_parallel_rank"],
        "BlockStored": [
            "block_hashes",
            "parent_block_hash",
            "token_ids",
            "block_size",
            "lora_id",
            "medium",
            "lora_name",
            "extra_keys",
            "group_idx",
            "kv_cache_spec_kind",
            "kv_cache_spec_sliding_window",
            "locality",
            "ownership",
            "session_id",
            "lookahead_token_ids",
        ],
        "BlockRemoved": [
            "block_hashes",
            "medium",
            "group_idx",
            "locality",
            "ownership",
        ],
        "AllBlocksCleared": [],
    }, (
        "KV cache events changed: update the decoder in "
        "rust/src/engine-core-client/src/protocol/kv_events.rs and the messages "
        "in rust/proto/kv_events.proto, then this list."
    )


def test_kv_event_batch_matches_rust_frontend_vector():
    """Keep the Rust frontend's KV event decoder fixture pinned to the real
    Python `msgspec` wire encoding."""
    vector_path = (
        Path(__file__).resolve().parents[3]
        / "rust"
        / "src"
        / "engine-core-client"
        / "src"
        / "tests"
        / "kv_event_batch_vector.json"
    )
    batch = KVEventBatch(
        1.5,
        [
            BlockStored(
                [2**64 - 1, -7, b"\xab\xcd"],
                None,
                [1, 70000],
                1,
                None,
                "GPU",
                None,
                [("salt", b"digest", ("img", 3)), None, None],
            ),
            BlockRemoved([7], "GPU"),
            AllBlocksCleared(),
        ],
        0,
    )
    assert json.loads(vector_path.read_text()) == {
        "msgpack_hex": msgspec.msgpack.encode(batch).hex()
    }, (
        "KVEventBatch wire encoding changed: update "
        "rust/src/engine-core-client/src/protocol/kv_events.rs and "
        "rust/src/engine-core-client/src/tests/kv_event_batch_vector.json."
    )


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
def test_hash_block_tokens(hash_fn):
    parent_block_hash = BlockHash(b"123")
    curr_block_token_ids = (1, 2, 3)
    extra_keys = ("key1", "key2")

    block_hash = hash_block_tokens(
        hash_fn, parent_block_hash, curr_block_token_ids, extra_keys
    )
    expected = hash_fn((parent_block_hash, curr_block_token_ids, extra_keys))
    assert block_hash == expected


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
def test_request_block_hasher(hash_fn):
    request = make_request(
        request_id="0",
        prompt_token_ids=[_ for _ in range(6)],
        block_size=3,
        hash_fn=hash_fn,
        mm_positions=[
            PlaceholderRange(offset=0, length=3),
            PlaceholderRange(offset=3, length=3),
        ],
        mm_hashes=["hash1", "hash2"],
    )

    block_hashes = request.block_hashes
    assert len(block_hashes) == 2
    assert block_hashes[0] == hash_fn(
        (kv_cache_utils.NONE_HASH, (0, 1, 2), (("mm", "hash1", 0),))
    )
    assert block_hashes[1] == hash_fn(
        (block_hashes[0], (3, 4, 5), (("mm", "hash2", 0),))
    )


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
def test_request_continues_from_frontend_block_hashes(hash_fn):
    """Frontend-computed prompt block hashes are used as is, and blocks that
    outputs complete chain onto them."""
    frontend_hashes = [BlockHash(bytes([i]) * 32) for i in range(1, 4)]
    sampling_params = SamplingParams(max_tokens=17)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    request = Request(
        request_id="0",
        prompt_token_ids=list(range(10)),
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(3, hash_fn),
        block_hashes=list(frontend_hashes),
    )
    assert request.block_hashes == frontend_hashes

    request.append_output_token_ids([10, 11])
    assert request.block_hashes == [
        *frontend_hashes,
        hash_fn((frontend_hashes[-1], (9, 10, 11), None)),
    ]


def test_frontend_block_hashes_count_check():
    from vllm.v1.engine import EngineCoreRequest, PrefixHashConfig

    def frontend_hashes(config, num_hashes):
        request = EngineCoreRequest(
            request_id="0",
            prompt_token_ids=np.arange(10, dtype=np.int32),
            mm_features=None,
            sampling_params=SamplingParams(),
            pooling_params=None,
            arrival_time=0.0,
            lora_request=None,
            cache_salt=None,
            data_parallel_rank=None,
            block_hashes=[bytes([i]) * 32 for i in range(num_hashes)],
        )
        return kv_cache_utils.frontend_block_hashes(request, config)

    config = PrefixHashConfig(
        hash_algo="sha256", hash_block_size=3, none_hash=kv_cache_utils.NONE_HASH
    )
    # 10 prompt tokens make 3 full blocks of 3.
    assert frontend_hashes(config, 3) == [bytes([i]) * 32 for i in range(3)]
    assert frontend_hashes(config, 2) is None
    assert frontend_hashes(config, 4) is None
    # The engine doesn't hash blocks.
    assert frontend_hashes(None, 3) is None
    # With 2 lookahead tokens, the last full block isn't hashed until the 2
    # tokens after it exist: (10 - 2) // 3 = 2.
    config.num_lookahead_tokens = 2
    assert frontend_hashes(config, 2) == [bytes([i]) * 32 for i in range(2)]
    assert frontend_hashes(config, 3) is None


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
@pytest.mark.parametrize("lookahead", [False, True])
def test_request_block_hasher_incremental_append_with_multiple_mm_features(
    hash_fn, lookahead
):
    mm_positions = [
        PlaceholderRange(offset=4, length=2),
        PlaceholderRange(offset=6, length=1),
    ]
    num_tokens = 7 + lookahead
    incremental = make_request(
        request_id="incremental",
        prompt_token_ids=list(range(num_tokens)),
        block_size=4,
        hash_fn=hash_fn,
        mm_positions=mm_positions,
        mm_hashes=["A", "B"],
        num_hash_lookahead_tokens=lookahead,
    )
    incremental.append_output_token_ids(num_tokens)
    fresh = make_request(
        request_id="fresh",
        prompt_token_ids=list(range(num_tokens + 1)),
        block_size=4,
        hash_fn=hash_fn,
        mm_positions=mm_positions,
        mm_hashes=["A", "B"],
        num_hash_lookahead_tokens=lookahead,
    )

    mm_keys = (("mm", "A", 0), ("mm", "B", 2))
    extra_keys = (mm_keys, 8) if lookahead else mm_keys
    expected_second_hash = hash_fn(
        (incremental.block_hashes[0], (4, 5, 6, 7), extra_keys)
    )
    assert incremental.block_hashes[1] == expected_second_hash
    assert incremental.block_hashes == fresh.block_hashes


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
@pytest.mark.parametrize(
    ("num_lookahead", "first_mm_keys"),
    [(1, (("mm", "A", 3),)), (2, (("mm", "A", 3), ("mm", "B", 5)))],
)
def test_lookahead_block_hash_keeps_mm_inputs_for_next_block(
    hash_fn, num_lookahead, first_mm_keys
):
    """MM inputs in a block's lookahead tokens still key the next block."""
    request = make_request(
        request_id="0",
        prompt_token_ids=list(range(8 + num_lookahead)),
        block_size=4,
        hash_fn=hash_fn,
        mm_positions=[
            PlaceholderRange(offset=3, length=2),
            PlaceholderRange(offset=5, length=1),
        ],
        mm_hashes=["A", "B"],
        num_hash_lookahead_tokens=num_lookahead,
    )

    first_hash = hash_fn(
        (
            kv_cache_utils.NONE_HASH,
            (0, 1, 2, 3),
            (first_mm_keys, *range(4, 4 + num_lookahead)),
        )
    )
    second_mm_keys = (("mm", "A", -1), ("mm", "B", 1))
    second_hash = hash_fn(
        (first_hash, (4, 5, 6, 7), (second_mm_keys, *range(8, 8 + num_lookahead)))
    )
    assert request.block_hashes == [first_hash, second_hash]


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        *(
            pytest.param({"method": method}, 1, id=method)
            for method in ("eagle", "eagle3", "mtp")
        ),
        *(
            pytest.param({"method": method}, 0, id=method)
            for method in ("dflash", "dspark", "ngram")
        ),
        pytest.param({"enable_prefix_caching": False}, 0, id="no-prefix-caching"),
        pytest.param({"num_prefill_lookahead_tokens": 2}, 2, id="multi-module-mtp"),
        pytest.param({"kv_connector": True}, 1, id="kv-connector"),
        pytest.param({"method": None}, 0, id="no-speculation"),
    ],
)
def test_num_hash_lookahead_tokens(overrides: dict[str, Any], expected: int):
    """Resolve hash lookahead during config construction, without loading weights."""
    num_lookahead = overrides.get("num_prefill_lookahead_tokens", 1)
    method = overrides.get("method", "mtp")
    speculative_config = None
    if method is not None:
        speculative_config = SpeculativeConfig(
            model="ngram",
            num_speculative_tokens=num_lookahead,
        )
        speculative_config.method = method
        if num_lookahead > 1 or method == "dspark":
            speculative_config.draft_model_config = ModelConfig(
                model="facebook/opt-125m",
                hf_overrides={"n_predict": num_lookahead},
            )
            speculative_config.draft_parallel_config = ParallelConfig()
    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            enable_prefix_caching=overrides.get("enable_prefix_caching", True)
        ),
        speculative_config=speculative_config,
        kv_transfer_config=(
            KVTransferConfig(kv_connector="ExampleConnector", kv_role="kv_both")
            if overrides.get("kv_connector")
            else None
        ),
    )

    assert vllm_config.num_hash_lookahead_tokens == expected


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
def test_hash_tokens_different_mm_input(hash_fn):
    request1 = make_request(
        request_id="0",
        prompt_token_ids=[_ for _ in range(6)],
        block_size=3,
        hash_fn=hash_fn,
        mm_positions=[
            PlaceholderRange(offset=0, length=3),
            PlaceholderRange(offset=3, length=3),
        ],
        mm_hashes=["hash1", "hash2"],
    )
    request2 = make_request(
        request_id="1",
        prompt_token_ids=[_ for _ in range(6)],
        mm_positions=[
            PlaceholderRange(offset=0, length=3),
            PlaceholderRange(offset=3, length=3),
        ],
        mm_hashes=["hash3", "hash2"],
    )
    block_hashes1 = request1.block_hashes
    block_hashes2 = request2.block_hashes
    assert block_hashes1[0] != block_hashes2[0]
    assert block_hashes1[1] != block_hashes2[1]


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
def test_hash_request_tokens_no_mm_inputs(hash_fn):
    request = make_request(
        request_id="0",
        prompt_token_ids=[_ for _ in range(6)],
        block_size=3,
        hash_fn=hash_fn,
        mm_positions=None,
        mm_hashes=None,
    )

    block_hashes = request.block_hashes

    assert len(block_hashes) == 2
    assert block_hashes[0] == hash_fn((kv_cache_utils.NONE_HASH, (0, 1, 2), None))
    assert block_hashes[1] == hash_fn((block_hashes[0], (3, 4, 5), None))


def _stats(requests: int, queries: int, hits: int) -> PrefixCacheStats:
    return PrefixCacheStats(requests=requests, queries=queries, hits=hits)


def test_metrics_empty_distinguishes_no_queries_from_no_hits():
    """`hit_rate` alone cannot tell the two apart; `empty` can.

    Both an unobserved window and a genuine all-miss window report a hit
    rate of 0.0, so anything surfacing that number to a human has to check
    `empty` first - which is what the prefix-cache log line does.
    """
    metrics = CachingMetrics(max_recent_requests=5)
    assert metrics.empty
    assert metrics.hit_rate == 0.0

    metrics.observe(_stats(1, 20, 0))
    assert not metrics.empty
    assert metrics.hit_rate == 0.0


def test_metrics():
    """Test the prefix caching metrics."""
    metrics = CachingMetrics(max_recent_requests=5)
    assert metrics.hit_rate == 0.0

    metrics.observe(_stats(1, 20, 9))
    # 9 / 20 = 0.45
    assert metrics.hit_rate == 0.45

    metrics.observe(_stats(4, 80, 16))

    # 25 / 100 = 0.25
    assert metrics.hit_rate == 0.25

    metrics.observe(_stats(1, 10, 2))

    # Remove (20, 9) and add (10, 2): 18 / 90 = 0.2
    assert metrics.aggregated_requests == 5
    assert metrics.aggregated_query_total == 90
    assert metrics.aggregated_query_hit == 18
    assert metrics.hit_rate == 0.2

    metrics.reset()
    assert metrics.hit_rate == 0.0
    assert metrics.aggregated_requests == 0
    assert metrics.aggregated_query_total == 0
    assert metrics.aggregated_query_hit == 0
    assert not metrics.query_queue


def test_metrics_empty_stats():
    """Test the prefix caching metrics with empty stats."""
    metrics = CachingMetrics(max_recent_requests=5)
    metrics.observe(_stats(0, 0, 0))
    metrics.observe(_stats(1, 20, 9))
    metrics.observe(_stats(0, 0, 0))
    metrics.observe(_stats(4, 80, 16))
    metrics.observe(_stats(0, 0, 0))
    metrics.observe(_stats(1, 10, 2))
    # Remove (20, 9) and add (10, 2): 18 / 90 = 0.2
    assert metrics.aggregated_requests == 5
    assert metrics.aggregated_query_total == 90
    assert metrics.aggregated_query_hit == 18
    assert metrics.hit_rate == 0.2

    # Only the latest added stats preserved 10 / 20 = 0.5
    metrics.observe(_stats(11, 20, 10))
    assert metrics.aggregated_requests == 11
    assert metrics.aggregated_query_total == 20
    assert metrics.aggregated_query_hit == 10
    assert metrics.hit_rate == 0.5

    # Only the latest added stats preserved 30 / 40 = 0.75
    metrics.observe(_stats(22, 40, 30))
    assert metrics.aggregated_requests == 22
    assert metrics.aggregated_query_total == 40
    assert metrics.aggregated_query_hit == 30
    assert metrics.hit_rate == 0.75


@pytest.mark.parametrize("sliding_window", [None, 256])
@pytest.mark.parametrize("disable_hybrid", [False, True])
@pytest.mark.parametrize("pcp_size", [1, 4])
def test_dcp_target_allocates_replicated_draft_independently(
    monkeypatch, sliding_window, disable_hybrid, pcp_size
):
    """A draft must retain all positions even when the target shards them."""
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    config.parallel_config.decode_context_parallel_size = 4
    config.parallel_config.prefill_context_parallel_size = pcp_size
    config.scheduler_config.disable_hybrid_kv_cache_manager = disable_hybrid
    config.cache_config.block_size = 16
    config.cache_config.kv_cache_layout = None
    draft_args = dict(
        block_size=16,
        num_kv_heads=8,
        head_size=64,
        dtype=torch.bfloat16,
        dcp_sharded=False,
    )
    draft = (
        full_layer(AttentionSpec(**draft_args))
        if sliding_window is None
        else sliding_window_layer(AttentionSpec(**draft_args), sliding_window)
    )
    specs = {"target": full_layer(new_mla_spec()), "draft": draft}
    layout = resolve_kv_cache_layout(config, [["LBHNC", "BLHNC"]], specs.values())
    assert layout == KVCacheLayout.BLHNC
    groups = get_kv_cache_groups(config, specs)
    assert [group.layer_names for group in groups] == [["target"], ["draft"]]
    widths = [g.max_num_blocks_per_req(config, 1024) for g in groups]
    assert widths == [16, 64]

    cache_config = kv_cache_planning.get_kv_cache_config_from_groups(
        config, groups, num_blocks=128
    )
    assert get_max_concurrency_for_kv_cache_config(config, cache_config) > 0
    manager = KVCacheManager(
        cache_config,
        max_model_len=1024,
        hash_block_size=16,
        scheduler_block_size=64,
        dcp_world_size=4,
        enable_caching=True,
    )
    assert manager.coordinator.group_block_sizes == (64, 16)
    request = make_request("replicated-draft", [1] * 65, block_size=16, hash_fn=sha256)
    blocks = manager.allocate_slots(request, 65)
    assert blocks is not None
    assert [len(group) for group in blocks.blocks] == [2, 5]
    manager.cache_blocks(request, 64)
    cached_request = make_request(
        "cached-draft", [1] * 65, block_size=16, hash_fn=sha256
    )
    cached_blocks, num_cached, _ = manager.get_computed_blocks(cached_request)
    assert num_cached == 64
    assert [len(group) for group in cached_blocks.blocks] == [1, 4]


def test_dcp_hybrid_target_pads_replicated_draft_pages(monkeypatch):
    """A hybrid target keeps a layer-compact layout next to a replicated draft:
    the draft's pages are padded to the target's instead of packing blocks."""
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    config.parallel_config.decode_context_parallel_size = 4
    config.cache_config.block_size = 16
    config.cache_config.kv_cache_layout = None
    target = new_mla_spec()
    mamba = MambaSpec(
        block_size=16,
        shapes=((target.page_size_bytes // 4,),),
        dtypes=(torch.float32,),
    )
    draft = sliding_window_layer(
        AttentionSpec(
            block_size=16,
            num_kv_heads=8,
            head_size=64,
            dtype=torch.bfloat16,
            dcp_sharded=False,
        ),
        sliding_window=256,
    )
    specs = {"target": full_layer(target), "mamba": mamba_layer(mamba), "draft": draft}
    layout = resolve_kv_cache_layout(config, [["LBHNC", "BLHNC"]], specs.values())
    assert layout == KVCacheLayout.LBHNC
    groups = get_kv_cache_groups(config, specs)
    assert {
        spec.page_size_bytes for g in groups for spec in g.kv_cache_specs.values()
    } == {target.page_size_bytes}


def test_dcp_replicated_kpool_tail_keeps_block_interior_layout(monkeypatch):
    """A replicated kpool tail ring is per-request state, not a draft group."""
    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    config.parallel_config.decode_context_parallel_size = 4
    config.cache_config.kv_cache_layout = None
    tail = CircularBufferManager.layer_config(
        AttentionSpec(
            block_size=4,
            num_kv_heads=2,
            head_size=128,
            head_size_v=0,
            dtype=torch.bfloat16,
            dcp_sharded=False,
        )
    )
    layout = resolve_kv_cache_layout(
        config, [["LBHNC"]], [full_layer(new_mla_spec()), tail]
    )
    assert layout == KVCacheLayout.LBHNC


def test_pipeline_stages_resolve_a_layout_every_stage_supports(monkeypatch):
    """PP stages hold different layers, so their workers can report different
    supported layouts (e.g. only one stage has FlashInfer layers on SM100)."""
    from vllm.v1.attention.backends.utils import (
        get_supported_kv_cache_layouts,
        resolve_kv_cache_layout,
    )

    monkeypatch.delenv("VLLM_KV_CACHE_LAYOUT", raising=False)
    config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    config.cache_config.kv_cache_layout = None
    any_layout = [layout.name for layout in get_supported_kv_cache_layouts([])]
    layout = resolve_kv_cache_layout(config, [["LBHNC", "BLHNC"], any_layout])
    assert layout == KVCacheLayout.LBHNC

    # A stage that declares nothing must not outvote a declared preference.
    config.cache_config.kv_cache_layout = None
    layout = resolve_kv_cache_layout(config, [["BLHNC", "LBNHC"], any_layout])
    assert layout == KVCacheLayout.BLHNC

    config.cache_config.kv_cache_layout = None
    with pytest.raises(ValueError, match="No KV cache layout satisfies"):
        resolve_kv_cache_layout(config, [["LBHNC"], ["LBNHC"]])


@pytest.mark.parametrize("use_mla", [False, True])
def test_full_attention_merge_preserves_replicated_cache_geometry(use_mla):
    config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    config.parallel_config.decode_context_parallel_size = 4
    draft = replace(
        new_mla_spec() if use_mla else new_kv_cache_spec(),
        block_size=16,
        dcp_sharded=False,
    )
    merged = new_kv_cache_group(["draft.0", "draft.1"], draft)
    assert not merged.dcp_sharded
    assert merged.max_num_blocks_per_req(config, 1024) == 64
    assert merged.max_allocated_blocks_per_request(config) == 64
    assert merged.page_size_bytes == 2 * draft.page_size_bytes
    assert kv_cache_utils.resolve_dcp_kv_block_size(merged, 4) == 16
    with pytest.raises(AssertionError):
        KVCacheGroup.from_layers(
            {"a": full_layer(draft), "b": full_layer(replace(draft, dcp_sharded=True))}
        )


@pytest.mark.parametrize(
    "layer_type,dcp_size,expected_width",
    [
        ("mla", 1, 64),
        ("mla", 2, 32),
        # Mamba state is replicated, not DCP-sharded, and its width is the
        # resident state block count rather than cdiv(max_len, block_size).
        ("mamba", 2, 3),
    ],
)
def test_group_block_table_width_matches_layer(layer_type, dcp_size, expected_width):
    # The runner sizes the block table from the group spec while the metadata
    # builders are constructed from the per-layer spec, so the aggregate must
    # report the same width as the layers it wraps.
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    vllm_config.parallel_config.decode_context_parallel_size = dcp_size
    layer = full_layer(new_mla_spec()) if layer_type == "mla" else new_mamba_layer()
    single = new_kv_cache_group(["layer1"], layer)
    multi = new_kv_cache_group(["layer1", "layer2"], layer)

    assert single.max_num_blocks_per_req(vllm_config, 1024) == expected_width
    assert multi.max_num_blocks_per_req(vllm_config, 1024) == expected_width


def test_get_max_concurrency_for_kv_cache_config():
    # Create a VllmConfig
    model_id = "Qwen/Qwen1.5-7B"
    max_model_len = 16384
    model_config = ModelConfig(
        model_id,
        runner="generate",
        dtype="float16",
        max_model_len=max_model_len,
    )
    scheduler_config = SchedulerConfig(
        max_num_batched_tokens=1024,
        enable_chunked_prefill=True,
        max_model_len=model_config.max_model_len,
        is_encoder_decoder=model_config.is_encoder_decoder,
        # Pin to sync: SWA per-request bounds grow with overlapping batches.
        async_scheduling=False,
    )

    vllm_config = VllmConfig(
        model_config=model_config,
        scheduler_config=scheduler_config,
    )
    assert vllm_config.max_concurrent_batches == 1

    full_attention_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=32,
        head_size=128,
        dtype=torch.float16,
    )

    sliding_window_spec = sliding_window_layer(full_attention_spec, 1024)

    kv_cache_config_full_attention = KVCacheConfig(
        num_blocks=int(1024 * 1.5),
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group([f"layer_{i}" for i in range(32)], full_attention_spec),
        ],
    )
    max_concurrency_full_attention = get_max_concurrency_for_kv_cache_config(
        vllm_config, kv_cache_config_full_attention
    )
    assert max_concurrency_full_attention == 1.5

    kv_cache_config_sliding_window = KVCacheConfig(
        num_blocks=129 * 3,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group([f"layer_{i}" for i in range(32)], sliding_window_spec),
        ],
    )
    max_concurrency_sliding_window = get_max_concurrency_for_kv_cache_config(
        vllm_config, kv_cache_config_sliding_window
    )
    assert max_concurrency_sliding_window == 3

    kv_cache_config_hybrid_model = KVCacheConfig(
        num_blocks=(1024 + 129) * 3,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group([f"layer_{i}" for i in range(32)], full_attention_spec),
            new_kv_cache_group(
                [f"layer_{i}" for i in range(32, 64)], sliding_window_spec
            ),
        ],
    )
    max_concurrency_hybrid_model = get_max_concurrency_for_kv_cache_config(
        vllm_config, kv_cache_config_hybrid_model
    )
    assert max_concurrency_hybrid_model == 3
    num_tokens, max_concurrency = get_kv_cache_capacity(
        vllm_config, kv_cache_config_hybrid_model
    )
    assert num_tokens == max_concurrency_hybrid_model * max_model_len
    assert max_concurrency == max_concurrency_hybrid_model

    # Unequal group sizes in the standard layout: each group's pages cost
    # whole pool blocks, so a request needs 1024 + 129 = 1153 blocks — the
    # same as the equal-hybrid case above, regardless of the second group
    # holding only 2 layers.
    kv_cache_config_unequal_groups = KVCacheConfig(
        num_blocks=1153 * 3,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group([f"layer_{i}" for i in range(32)], full_attention_spec),
            new_kv_cache_group(["layer_32", "layer_33"], sliding_window_spec),
        ],
    )
    assert (
        get_max_concurrency_for_kv_cache_config(
            vllm_config, kv_cache_config_unequal_groups
        )
        == 3
    )

    # Multi-layer group (worker config shape): the aggregated
    # spec's memory/page ratio equals a single layer's page count, so the
    # group needs 1024 blocks and the request 1153 in total. The previous
    # formula normalized both groups' memory by the first group's page size,
    # reporting 3459/1057 = 3.27 here instead of 3 — and a different value
    # again for the scheduler-config shape below.
    kv_cache_config_uniform_group = KVCacheConfig(
        num_blocks=1153 * 3,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group([f"layer_{i}" for i in range(4)], full_attention_spec),
            new_kv_cache_group(["layer_4", "layer_5"], sliding_window_spec),
        ],
    )
    assert (
        get_max_concurrency_for_kv_cache_config(
            vllm_config, kv_cache_config_uniform_group
        )
        == 3
    )


def test_allocate_with_lookahead():
    """Verify that lookahead tokens correctly affect block allocation."""
    block_size = 4
    config = KVCacheConfig(
        num_blocks=10,
        kv_cache_tensors=[
            KVCacheTensor(
                size=100,
                layers=["layer1"],
                layer_stride=100,
                block_stride=10,
            ),
        ],
        kv_cache_groups=[
            new_kv_cache_group(["layer1"], new_kv_cache_spec(block_size=block_size)),
        ],
    )

    request = make_request(
        request_id="0",
        prompt_token_ids=[],
        block_size=block_size,
        mm_positions=None,
        mm_hashes=None,
    )

    # Test case 1: Requires additional lookahead tokens
    kv_cache_manager = KVCacheManager(
        kv_cache_config=config,
        max_model_len=100,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
    )
    blocks = kv_cache_manager.allocate_slots(
        request,
        num_new_tokens=3,
        num_lookahead_tokens=2,  # Total required: 3+2=5 tokens
    )
    assert blocks is not None
    assert len(blocks.get_block_ids()[0]) == 2  # ceil(5/4)=2 blocks

    # Test case 2: With precomputed blocks
    kv_cache_manager = KVCacheManager(
        kv_cache_config=config,
        max_model_len=100,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
    )
    # required_blocks = ceil((3 + 2) /4) = 2
    blocks = kv_cache_manager.allocate_slots(
        request,
        num_new_tokens=3,
        num_lookahead_tokens=2,
    )
    assert blocks is not None
    assert len(blocks.get_block_ids()[0]) == 2

    # Test case 3: With precomputed blocks
    # required_blocks = ceil((3 + 4) / 4) = 2
    kv_cache_manager = KVCacheManager(
        kv_cache_config=config,
        max_model_len=100,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
    )
    blocks = kv_cache_manager.allocate_slots(
        request,
        num_new_tokens=3,
        num_lookahead_tokens=4,
    )
    assert blocks is not None
    assert len(blocks.get_block_ids()[0]) == 2


@pytest.mark.parametrize(
    "first_dtype,second_dtype,needs_zeroing",
    [
        (torch.float32, torch.float32, False),
        (torch.float16, torch.float32, True),
        (torch.float32, torch.float16, True),
    ],
)
def test_pp_stages_share_the_zeroing_contract(first_dtype, second_dtype, needs_zeroing):
    """The scheduler and every PP stage's workers agree on the zeroing contract,
    which one stage's mixed precision decides."""
    config = VllmConfig(model_config=ModelConfig(max_model_len=128))
    config.cache_config.kv_cache_layout = "LBNHC"
    config.parallel_config.pipeline_parallel_size = 2
    layer_configs = [
        {
            "layer_0": full_layer(new_kv_cache_spec()),
            "layer_1": full_layer(new_kv_cache_spec(dtype=first_dtype)),
        },
        {
            "layer_2": full_layer(new_kv_cache_spec()),
            "layer_3": full_layer(new_kv_cache_spec(dtype=second_dtype)),
        },
    ]
    kv_cache_config, worker_configs = plan_kv_cache(
        config, layer_configs, [2**20, 2**20]
    )
    assert kv_cache_config.needs_kv_cache_zeroing is needs_zeroing
    for worker_config in worker_configs:
        assert worker_config.needs_kv_cache_zeroing is needs_zeroing


def test_resolve_dcp_kv_block_size_scales_only_sharded_groups():
    attention = AttentionSpec(
        block_size=16,
        num_kv_heads=1,
        head_size=64,
        dtype=torch.float16,
    )
    mamba = MambaSpec(
        block_size=16,
        shapes=((1, 1),),
        dtypes=(torch.float16,),
    )
    attention_group = new_kv_cache_group(["attention.0", "attention.1"], attention)
    mamba_group = new_kv_cache_group(["mamba.0", "mamba.1"], mamba)

    assert kv_cache_utils.resolve_dcp_kv_block_size(attention_group, 4) == 64
    assert kv_cache_utils.resolve_dcp_kv_block_size(mamba_group, 4) == 16


def _hybrid_prefix_match_config(
    full_block_size: int,
    mamba_block_size: int | None = None,
    swa_block_size: int | None = None,
    full_tokens_per_state: int = 1,
) -> KVCacheConfig:
    groups = [
        new_kv_cache_group(
            ["full"],
            AttentionSpec(
                block_size=full_block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
                tokens_per_state=full_tokens_per_state,
            ),
        )
    ]
    if mamba_block_size is not None:
        groups.append(
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=mamba_block_size,
                    shapes=((1, 1),),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            )
        )
    if swa_block_size is not None:
        groups.append(
            new_kv_cache_group(
                ["swa"],
                AttentionSpec(
                    block_size=swa_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
                SlidingWindowManager.config(sliding_window=swa_block_size),
            )
        )
    return KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=groups)


@pytest.mark.parametrize(
    ("layout", "unit", "error_match"),
    [
        ((768, 6144, 768, 1), 128, "SlidingWindowManager"),
        ((768, 768, 768, 1), 128, "SlidingWindowManager"),
        ((64, None, 64, 1), 16, "scheduler block size"),
        ((1024, 8192, None, 128), 64, "per-state compression"),
    ],
)
def test_explicit_prefix_match_unit_rejects_fallback_to_scheduler_block(
    layout: tuple[int, int | None, int | None, int],
    unit: int,
    error_match: str,
):
    kv_cache_config = _hybrid_prefix_match_config(*layout)
    vllm_config = VllmConfig(
        cache_config=CacheConfig(enable_prefix_caching=True, prefix_match_unit=unit)
    )

    with pytest.raises(ValueError, match=error_match):
        kv_cache_utils.resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)


@pytest.mark.parametrize(
    ("layout", "unit", "enable_prefix_caching", "expected"),
    [
        ((768, 6144, 768, 1), 768, True, (6144, 768, 768)),
        ((1024, 8192, None, 1), 128, True, (8192, 128, 128)),
        ((384, 6144, 768, 1), None, True, (6144, 384, 6144)),
        ((768, 6144, 768, 1), 128, False, (6144, 128, 6144)),
    ],
)
def test_prefix_match_unit_allows_supported_and_fallback_unset(
    layout: tuple[int, int | None, int | None, int],
    unit: int | None,
    enable_prefix_caching: bool,
    expected: tuple[int, int, int],
):
    kv_cache_config = _hybrid_prefix_match_config(*layout)
    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            enable_prefix_caching=enable_prefix_caching,
            prefix_match_unit=unit,
        ),
        kv_transfer_config=(
            None
            if enable_prefix_caching
            else KVTransferConfig(kv_connector="ExampleConnector", kv_role="kv_both")
        ),
    )

    scheduler_bs, hash_bs = kv_cache_utils.resolve_kv_cache_block_sizes(
        kv_cache_config, vllm_config
    )
    hit_align = kv_cache_utils.resolve_cache_hit_alignment_tokens(
        kv_cache_config, vllm_config, scheduler_bs, hash_bs
    )
    assert (scheduler_bs, hash_bs, hit_align) == expected


def _swa_mla_spec(head_size=576):
    return MLAAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=head_size, dtype=torch.float32
    )


def _group_kind(group: KVCacheGroup) -> KVCacheSpecKind:
    return get_kv_cache_kind(group.manager_config, group.kv_cache_specs.values())


def test_group_kind_follows_manager_and_layout():
    assert (
        _group_kind(new_kv_cache_group(["l"], new_mla_spec()))
        == KVCacheSpecKind.MLA_ATTENTION
    )
    assert (
        _group_kind(
            new_kv_cache_group(["l"], sliding_window_layer(_swa_mla_spec(), 128))
        )
        == KVCacheSpecKind.SLIDING_WINDOW_MLA
    )
    sink = SinkFullAttentionManager.layer_config(
        AttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float32),
        sink_len=4,
    )
    assert (
        _group_kind(new_kv_cache_group(["l"], sink))
        == KVCacheSpecKind.SINK_FULL_ATTENTION
    )


def test_group_kind_covers_every_layer_spec():
    mla_group = KVCacheGroup.from_layers(
        {
            "layer_1": full_layer(new_mla_spec()),
            "layer_2": full_layer(new_mla_spec(cache_dtype_str="fp8")),
        }
    )
    assert _group_kind(mla_group) == KVCacheSpecKind.MLA_ATTENTION

    swa_mla_group = KVCacheGroup.from_layers(
        {
            "layer_1": sliding_window_layer(_swa_mla_spec(), 128),
            "layer_2": sliding_window_layer(_swa_mla_spec(head_size=1024), 128),
        }
    )
    assert _group_kind(swa_mla_group) == KVCacheSpecKind.SLIDING_WINDOW_MLA

    # MLA next to a non-MLA layout under one policy is not an MLA group.
    mixed_group = KVCacheGroup.from_layers(
        {
            "layer_1": full_layer(new_mla_spec()),
            "layer_2": full_layer(new_kv_cache_spec()),
        }
    )
    assert _group_kind(mixed_group) == KVCacheSpecKind.FULL_ATTENTION


def test_prefix_lookup_groups_batch_across_layouts():
    # The hit logic reads no layout, so layouts do not split lookups.
    spec = new_kv_cache_spec()
    wide = new_kv_cache_spec(num_kv_heads=4)
    packed = {"x": full_layer(spec), "y": full_layer(wide)}
    groups = [
        new_kv_cache_group(["a"], spec),
        new_kv_cache_group(["b"], spec),
        new_kv_cache_group(["c"], wide),
        KVCacheGroup.from_layers(packed),
        KVCacheGroup.from_layers({f"{k}2": v for k, v in packed.items()}),
    ]
    assert [g.group_ids for g in prefix_lookup_groups(groups)] == [[0, 1, 2, 3, 4]]


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
def test_request_block_hasher_with_prompt_embeds(hash_fn: Callable[[Any], bytes]):
    block_size = 3
    num_tokens = 2 * block_size
    prompt_token_ids = [_ for _ in range(num_tokens)]
    hidden_size = 5
    prompt_embeds = torch.randn((num_tokens, hidden_size))

    request = make_request(
        request_id="0",
        prompt_token_ids=prompt_token_ids,
        block_size=block_size,
        hash_fn=hash_fn,
        prompt_embeds=prompt_embeds,
    )

    block_hashes = request.block_hashes
    assert len(block_hashes) == 2

    block1_embeds_hash = hashlib.sha256(
        tensor_data(prompt_embeds[:block_size])
    ).digest()
    expected_hash1 = hash_fn(
        (
            kv_cache_utils.NONE_HASH,
            tuple(prompt_token_ids[:block_size]),
            (("prompt_embeds", block1_embeds_hash),),
        )
    )
    assert block_hashes[0] == expected_hash1

    block2_embeds_hash = hashlib.sha256(
        tensor_data(prompt_embeds[block_size:num_tokens])
    ).digest()
    expected_hash2 = hash_fn(
        (
            block_hashes[0],
            tuple(prompt_token_ids[block_size:num_tokens]),
            (("prompt_embeds", block2_embeds_hash),),
        )
    )
    assert block_hashes[1] == expected_hash2


@pytest.mark.parametrize("hash_fn", [sha256, sha256_cbor])
def test_request_with_prompt_embeds_and_mm_inputs(hash_fn: Callable[[Any], bytes]):
    block_size = 3
    num_tokens = 2 * block_size
    prompt_token_ids = [_ for _ in range(num_tokens)]
    hidden_size = 5
    prompt_embeds = torch.randn((num_tokens, hidden_size))

    request = make_request(
        request_id="0",
        prompt_token_ids=prompt_token_ids,
        block_size=block_size,
        hash_fn=hash_fn,
        mm_positions=[
            PlaceholderRange(offset=0, length=3),
            PlaceholderRange(offset=3, length=3),
        ],
        mm_hashes=["hash1", "hash2"],
        prompt_embeds=prompt_embeds,
    )

    block_hashes = request.block_hashes
    assert len(block_hashes) == 2

    block1_embeds_hash = hashlib.sha256(
        tensor_data(prompt_embeds[:block_size])
    ).digest()
    expected_hash1 = hash_fn(
        (
            kv_cache_utils.NONE_HASH,
            tuple(prompt_token_ids[:block_size]),
            (("mm", "hash1", 0), ("prompt_embeds", block1_embeds_hash)),
        )
    )
    assert block_hashes[0] == expected_hash1

    block2_embeds_hash = hashlib.sha256(
        tensor_data(prompt_embeds[block_size:num_tokens])
    ).digest()
    expected_hash2 = hash_fn(
        (
            block_hashes[0],
            tuple(prompt_token_ids[block_size:num_tokens]),
            (("mm", "hash2", 0), ("prompt_embeds", block2_embeds_hash)),
        )
    )
    assert block_hashes[1] == expected_hash2


@pytest.mark.parametrize("layout", ["contiguous", "sliced", "non_contiguous"])
@pytest.mark.parametrize("num_lookahead", [0, 1])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_parallel_prompt_embeds_hashing_matches_sequential(
    layout: str, num_lookahead: int, dtype: torch.dtype
):
    """Hashing prompt embeds on the thread pool must not change any block hash,
    including blocks hashed later as the request grows. With lookahead, the
    last prompt block reads past the prompt embeds. bfloat16 has no numpy
    dtype, so its bytes are exported through a uint8 view. A non-contiguous
    tensor is hashed block by block, off the pool, since hashing it whole would
    copy it."""
    block_size = 16
    num_prompt_tokens = 64 * block_size
    if layout == "non_contiguous":
        prompt_embeds = torch.randn(2048, num_prompt_tokens, dtype=dtype).t()
    else:
        offset = 3 if layout == "sliced" else 0
        storage = torch.randn(offset + num_prompt_tokens, 2048, dtype=dtype)
        prompt_embeds = storage[offset:]
    block_nbytes = block_size * prompt_embeds[:1].nbytes
    assert block_nbytes >= kv_cache_utils.PROMPT_EMBEDS_PARALLEL_HASH_MIN_BLOCK_BYTES
    assert prompt_embeds.nbytes >= kv_cache_utils.PROMPT_EMBEDS_PARALLEL_HASH_MIN_BYTES
    kv_cache_utils._prompt_embeds_hash_pool.cache_clear()

    sequential, parallel = (
        make_request(
            request_id=str(num_threads),
            prompt_token_ids=None,
            block_size=block_size,
            hash_fn=sha256,
            prompt_embeds=prompt_embeds,
            num_hash_lookahead_tokens=num_lookahead,
            num_prompt_embeds_hash_threads=num_threads,
        )
        for num_threads in (1, 4)
    )
    # The pool is created only to hash blocks on it.
    num_pools = kv_cache_utils._prompt_embeds_hash_pool.cache_info().currsize
    assert num_pools == (0 if layout == "non_contiguous" else 1)
    num_blocks = (num_prompt_tokens - num_lookahead) // block_size
    assert len(parallel.block_hashes) == num_blocks
    assert parallel.block_hashes == sequential.block_hashes

    for request in (sequential, parallel):
        request.append_output_token_ids(list(range(2 * block_size)))
    assert len(parallel.block_hashes) == num_blocks + 2
    assert parallel.block_hashes == sequential.block_hashes


def test_unpadded_page_size_includes_per_token_head_scales():
    # Per-token-head quant carries inline fp32 scales that are carved from the
    # raw KV allocation, so they must be budgeted into the offload width. The
    # packing is published by the owning backend's customize_spec hook.
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend

    dense = new_kv_cache_spec(dtype=torch.uint8)
    spec = TritonAttentionBackend.customize_spec(
        new_kv_cache_spec(
            dtype=torch.uint8, kv_quant_mode=KVQuantMode.FP8_PER_TOKEN_HEAD
        )
    )
    scales = 2 * spec.block_size * spec.num_kv_heads * 4
    assert spec.unpadded_page_size_bytes == dense.unpadded_page_size_bytes + scales
    assert spec.page_size_bytes == spec.unpadded_page_size_bytes


def test_page_size_padded_wins():
    # An explicit padded page size takes precedence over the unpadded size.
    from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend

    spec = TritonAttentionBackend.customize_spec(
        new_kv_cache_spec(
            dtype=torch.uint8,
            kv_quant_mode=KVQuantMode.FP8_PER_TOKEN_HEAD,
            page_size_padded=65536,
        )
    )
    assert spec.page_size_bytes == 65536


def test_hma_not_disabled_when_kv_events_enabled():
    """Test enabling KV events must not force disable_hybrid_kv_cache_manager to True.

    This test guards against that regression by verifying that a VllmConfig
    with kv_events_config set still resolves disable_hybrid_kv_cache_manager
    to False (i.e. HMA remains enabled) when no other condition requires it
    to be disabled.
    """
    model_config = ModelConfig(max_model_len=16)
    kv_events_config = KVEventsConfig(
        enable_kv_cache_events=True,
        publisher="null",
    )

    # Leave disable_hybrid_kv_cache_manager as None (the default) so that
    # VllmConfig.__post_init__ resolves it automatically.
    vllm_config = VllmConfig(
        model_config=model_config,
        kv_events_config=kv_events_config,
    )

    assert vllm_config.scheduler_config.disable_hybrid_kv_cache_manager is False, (
        "kv_events_config must not force-disable the hybrid KV cache manager."
    )


def test_resolve_block_hashes_gate():
    # Resolve symbols through the module so they stay consistent with each other
    # even after other tests reload ``kv_cache_utils``.
    resolve_block_hashes = kv_cache_utils.resolve_block_hashes
    BlockHashListWithBlockSize = kv_cache_utils.BlockHashListWithBlockSize
    # Raw, hash_block_size-granularity hashes (contents are opaque here).
    raw = [BlockHash(bytes([i])) for i in range(8)]

    # block_size == hash_block_size: always reuse the raw hashes.
    assert resolve_block_hashes(raw, 2, 2, alignment_tokens=2) is raw
    assert (
        resolve_block_hashes(
            raw, 2, 2, supports_fine_grained_hash_lookup=True, alignment_tokens=2
        )
        is raw
    )

    # Fine-grained manager, partial hits ON (alignment_tokens == hash_block_size
    # < block_size): keep raw hashes so the manager can scan at hash granularity.
    assert (
        resolve_block_hashes(
            raw, 2, 4, supports_fine_grained_hash_lookup=True, alignment_tokens=2
        )
        is raw
    )

    # Fine-grained manager, partial hits OFF (alignment_tokens ==
    # scheduler_block_size >= block_size): must fall back to a block-size view,
    # exactly like the pre-refactor coordinator did.
    off = resolve_block_hashes(
        raw, 2, 4, supports_fine_grained_hash_lookup=True, alignment_tokens=4
    )
    assert isinstance(off, BlockHashListWithBlockSize)
    assert off.scale_factor == 2

    # Non-fine-grained manager (e.g. sliding window): always a block-size view
    # when block_size != hash_block_size, regardless of alignment_tokens.
    swa = resolve_block_hashes(
        raw, 2, 4, supports_fine_grained_hash_lookup=False, alignment_tokens=2
    )
    assert isinstance(swa, BlockHashListWithBlockSize)
    assert swa.scale_factor == 2


def test_resolve_block_hashes_rejects_mismatched_view():
    resolve_block_hashes = kv_cache_utils.resolve_block_hashes
    BlockHashListWithBlockSize = kv_cache_utils.BlockHashListWithBlockSize
    raw = [BlockHash(bytes([i])) for i in range(8)]

    # A view built at this block_size is returned as-is (idempotent).
    view = BlockHashListWithBlockSize(raw, 2, 4)
    assert resolve_block_hashes(view, 2, 4) is view

    # A view built at a different block_size must fail loudly rather than be
    # silently reinterpreted at the wrong granularity.
    mismatched = BlockHashListWithBlockSize(raw, 2, 8)
    with pytest.raises(AssertionError):
        resolve_block_hashes(mismatched, 2, 4)


def test_mamba_group_requires_block_zeroing():
    mamba = MambaSpec(
        block_size=4,
        shapes=((4, 1),),
        dtypes=(torch.float32,),
    )
    vllm_config = VllmConfig(model_config=ModelConfig(max_model_len=128))
    vllm_config.cache_config.kv_cache_layout = "LBNHC"
    config, _ = plan_kv_cache(vllm_config, [{"mamba": mamba_layer(mamba)}], [2**20])

    assert config.needs_kv_cache_zeroing


def test_null_head_len():
    null = KVCacheBlock(0, is_null=True)
    real = [KVCacheBlock(i) for i in range(1, 4)]
    tables = [
        [],
        real,
        [null] * 5,
        [null] * 5 + real,
        [null] * 2 + real[:1] + [null] * 3 + real[1:],  # not one contiguous head
    ]
    for table in tables:
        expected = next((i for i, b in enumerate(table) if not b.is_null), len(table))
        assert null_head_len(table) == expected
    blocks = KVCacheBlocks(([null] * 4 + real, [null] + real[:1] + [null]))
    assert blocks.get_unhashed_block_ids_all_groups() == [[1, 2, 3], [1]]


def _make_hybrid_vllm_config(
    *,
    enable_prefix_caching: bool = True,
    enforce_eager: bool = False,
    cudagraph_mode: CUDAGraphMode = CUDAGraphMode.FULL_AND_PIECEWISE,
    max_prefill_cudagraph_capture_tokens: int | None = 512,
    prefill_cudagraph_capture_token_sizes: list[int] | None = None,
    max_cudagraph_capture_size: int | None = 512,
    use_breakable_cudagraph: bool | None = True,
    max_num_batched_tokens: int = 2048,
    max_num_scheduled_tokens: int | None = None,
    draft_slots: int = 0,
) -> VllmConfig:
    config = VllmConfig(
        cache_config=CacheConfig(enable_prefix_caching=enable_prefix_caching),
        model_config=ModelConfig(
            max_model_len=max(max_num_batched_tokens, 2048),
            enforce_eager=enforce_eager,
        ),
        scheduler_config=SchedulerConfig(
            max_num_batched_tokens=max_num_batched_tokens,
            max_num_scheduled_tokens=max_num_scheduled_tokens,
            max_model_len=max(max_num_batched_tokens, 2048),
            is_encoder_decoder=False,
        ),
        compilation_config=CompilationConfig(
            use_breakable_cudagraph=use_breakable_cudagraph,
        ),
    )
    config.cache_config.enable_prefix_caching = enable_prefix_caching
    config.compilation_config.cudagraph_mode = cudagraph_mode
    config.compilation_config.max_prefill_cudagraph_capture_tokens = (
        max_prefill_cudagraph_capture_tokens
    )
    config.compilation_config.prefill_cudagraph_capture_token_sizes = (
        prefill_cudagraph_capture_token_sizes
    )
    config.compilation_config.use_breakable_cudagraph = use_breakable_cudagraph
    if max_cudagraph_capture_size is not None:
        config.compilation_config.max_cudagraph_capture_size = (
            max_cudagraph_capture_size
        )
    if draft_slots > 0:
        config.speculative_config = SimpleNamespace(
            max_num_new_slots_for_drafting=draft_slots
        )
    return config


def _make_mamba_kv_cache_config(has_mamba: bool = True) -> KVCacheConfig:
    groups = [new_kv_cache_group(["attn"], new_kv_cache_spec(block_size=16))]
    if has_mamba:
        mamba = MambaSpec(block_size=576, shapes=((4, 1),), dtypes=(torch.float32,))
        groups.append(
            new_kv_cache_group(
                ["mamba"],
                mamba,
                MambaManager.config(enable_prefix_caching=True),
            )
        )
    return KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=groups)


@pytest.mark.parametrize(
    ("cudagraph_mode", "use_breakable_cudagraph", "expect_eager_python_note"),
    [
        (CUDAGraphMode.FULL_AND_PIECEWISE, True, True),
        (CUDAGraphMode.FULL_AND_PIECEWISE, False, False),
        (CUDAGraphMode.FULL, True, False),
    ],
)
def test_warn_if_mamba_prefill_exceeds_cudagraph_capture_block_size(
    caplog_vllm: pytest.LogCaptureFixture,
    cudagraph_mode: CUDAGraphMode,
    use_breakable_cudagraph: bool,
    expect_eager_python_note: bool,
):
    _print_warning_once.cache_clear()
    # Even when max_cudagraph_capture_size is larger (e.g. spec decode),
    # prefill replay is bounded by max_prefill_cudagraph_capture_tokens.
    vllm_config = _make_hybrid_vllm_config(
        cudagraph_mode=cudagraph_mode,
        max_prefill_cudagraph_capture_tokens=512,
        max_cudagraph_capture_size=2048,
        use_breakable_cudagraph=use_breakable_cudagraph,
        max_num_batched_tokens=2048,
    )
    kv_cache_config = _make_mamba_kv_cache_config(has_mamba=True)

    warn_if_mamba_prefill_exceeds_cudagraph_capture(
        vllm_config, kv_cache_config, scheduler_block_size=576
    )

    assert "scheduler_block_size=576 tokens" in caplog_vllm.text
    assert "max_prefill_cudagraph_capture_tokens=512" in caplog_vllm.text
    if expect_eager_python_note:
        assert "eager Python" in caplog_vllm.text
    else:
        assert "eager Python" not in caplog_vllm.text


def test_warn_if_mamba_prefill_exceeds_cudagraph_capture_batch_size(
    caplog_vllm: pytest.LogCaptureFixture,
):
    _print_warning_once.cache_clear()
    vllm_config = _make_hybrid_vllm_config(
        max_prefill_cudagraph_capture_tokens=1024,
        max_num_batched_tokens=2048,
    )
    kv_cache_config = _make_mamba_kv_cache_config(has_mamba=True)

    warn_if_mamba_prefill_exceeds_cudagraph_capture(
        vllm_config, kv_cache_config, scheduler_block_size=576
    )

    assert "schedule prefill steps up to 2048 tokens" in caplog_vllm.text
    assert "max_prefill_cudagraph_capture_tokens=1024" in caplog_vllm.text


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_prefill_cudagraph_capture_tokens": 2048, "max_num_batched_tokens": 2048},
        {"max_prefill_cudagraph_capture_tokens": 512, "max_num_batched_tokens": 512},
        {
            "max_prefill_cudagraph_capture_tokens": 512,
            "max_num_batched_tokens": 2048,
            "max_num_scheduled_tokens": 512,
        },
        {
            "max_prefill_cudagraph_capture_tokens": 512,
            "max_num_batched_tokens": 515,
            "draft_slots": 3,
        },
        {"enable_prefix_caching": False},
        {"enforce_eager": True},
        {"cudagraph_mode": CUDAGraphMode.NONE},
        {"cudagraph_mode": CUDAGraphMode.FULL_DECODE_ONLY},
        {
            "max_prefill_cudagraph_capture_tokens": 0,
            "prefill_cudagraph_capture_token_sizes": [],
        },
    ],
)
def test_warn_if_mamba_prefill_exceeds_cudagraph_capture_silent(
    caplog_vllm: pytest.LogCaptureFixture, kwargs: dict[str, Any]
):
    _print_warning_once.cache_clear()
    vllm_config = _make_hybrid_vllm_config(**kwargs)
    kv_cache_config = _make_mamba_kv_cache_config(has_mamba=True)

    warn_if_mamba_prefill_exceeds_cudagraph_capture(
        vllm_config, kv_cache_config, scheduler_block_size=576
    )

    assert "Hybrid Mamba prefix caching" not in caplog_vllm.text


def test_warn_if_mamba_prefill_exceeds_cudagraph_capture_no_mamba(
    caplog_vllm: pytest.LogCaptureFixture,
):
    _print_warning_once.cache_clear()
    vllm_config = _make_hybrid_vllm_config(
        max_prefill_cudagraph_capture_tokens=512,
        max_num_batched_tokens=2048,
    )
    kv_cache_config = _make_mamba_kv_cache_config(has_mamba=False)

    warn_if_mamba_prefill_exceeds_cudagraph_capture(
        vllm_config, kv_cache_config, scheduler_block_size=576
    )

    assert "Hybrid Mamba prefix caching" not in caplog_vllm.text


def test_warn_if_mamba_prefill_exceeds_cudagraph_capture_dedup(
    caplog_vllm: pytest.LogCaptureFixture,
):
    _print_warning_once.cache_clear()
    vllm_config = _make_hybrid_vllm_config(
        max_prefill_cudagraph_capture_tokens=512,
        max_num_batched_tokens=2048,
    )
    kv_cache_config = _make_mamba_kv_cache_config(has_mamba=True)

    warn_if_mamba_prefill_exceeds_cudagraph_capture(
        vllm_config, kv_cache_config, scheduler_block_size=576
    )
    warn_if_mamba_prefill_exceeds_cudagraph_capture(
        vllm_config, kv_cache_config, scheduler_block_size=576
    )

    matches = [
        r for r in caplog_vllm.records if "Hybrid Mamba prefix caching" in r.message
    ]
    assert len(matches) == 1
