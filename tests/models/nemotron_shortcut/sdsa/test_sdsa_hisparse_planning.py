# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA under HiSparse: backend declarations, the core's sparse-source spec and
how HiSparse groups the SDSA layers with the indexer caches and GDP state."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from tests.v1.core.utils import full_layer
from vllm.config import CacheConfig, ModelConfig, VllmConfig, set_current_vllm_config
from vllm.config.attention import HiSparseConfig
from vllm.models.nemotron_shortcut.nvidia.sdsa.attention import (
    SdsaCoreAttention,
    SdsaIndexerCache,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.backend import (
    SdsaAttentionBackend,
    SdsaHiSparseAttentionBackend,
    SdsaIndexerBackend,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import SdsaConfig
from vllm.models.nemotron_shortcut.nvidia.sdsa.sdsa_cache import (
    packed_sdsa_block_size,
)
from vllm.v1.attention.backends.utils import get_supported_kv_cache_layouts
from vllm.v1.core.single_type_kv_cache_manager import (
    HiSparseDeviceManager,
    HiSparseHostManager,
    HiSparseHotManager,
    MambaManager,
)
from vllm.v1.hisparse.layout import get_hisparse_kv_cache_groups
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroupRole,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

pytestmark = pytest.mark.skip_global_cleanup

PAGE = 64
TOP_K = 2048


def _core_layer(top_k: int | None = TOP_K, *, fp8: bool = True) -> SdsaCoreAttention:
    """A core layer holding only what its KV cache config reads."""
    layer = object.__new__(SdsaCoreAttention)
    layer.attn_type = "decoder"
    layer.kv_cache_dtype = "fp8_e4m3" if fp8 else "auto"
    layer.kv_cache_torch_dtype = torch.uint8 if fp8 else torch.bfloat16
    layer.sliding_window = None
    layer.num_kv_heads = 1
    layer.head_size = 256
    layer.head_size_v = 256
    layer.hisparse_top_k = top_k
    return layer


def _vllm_config(*, hisparse: bool) -> SimpleNamespace:
    return SimpleNamespace(
        cache_config=SimpleNamespace(block_size=PAGE),
        attention_config=SimpleNamespace(
            hisparse_config=HiSparseConfig() if hisparse else None
        ),
    )


def test_hisparse_core_backend_takes_any_layout_and_nvfp4():
    """The core reads HiSparse's rows, not a layer cache, so only HiSparse's
    block-outermost layout matters. NVFP4 K and V are one 288-byte row per token
    (nvfp4_rows.py), so it is supported."""
    assert not SdsaAttentionBackend.supports_hisparse()
    # BLHNC first: the default layout is unchanged.
    assert SdsaAttentionBackend.supported_kv_cache_layouts() == (
        KVCacheLayout.BLHNC,
        KVCacheLayout.BLNHC,
    )
    assert "nvfp4" in SdsaAttentionBackend.supported_kv_cache_dtypes

    assert SdsaHiSparseAttentionBackend.supports_hisparse()
    assert SdsaHiSparseAttentionBackend.supported_kv_cache_layouts() is None
    assert {"auto", "bfloat16", "fp8", "fp8_e4m3", "nvfp4"} <= set(
        SdsaHiSparseAttentionBackend.supported_kv_cache_dtypes
    )


def test_hisparse_connector_layout_is_supported_by_the_sdsa_backends():
    """The connector asks for BLNHC for a non-MLA model. The SDSA caches have one KV
    head, so BLNHC and BLHNC are the same memory order, and every SDSA backend
    declares both, BLHNC first."""
    plain = get_supported_kv_cache_layouts([SdsaAttentionBackend, SdsaIndexerBackend])
    hisparse = get_supported_kv_cache_layouts(
        [SdsaHiSparseAttentionBackend, SdsaIndexerBackend]
    )
    for layouts in (plain, hisparse):
        assert KVCacheLayout.BLHNC in layouts
        assert KVCacheLayout.BLNHC in layouts
    assert plain[0] is KVCacheLayout.BLHNC
    assert KVCacheLayout.BLHNC.is_block_outermost
    assert KVCacheLayout.BLNHC.is_block_outermost


@pytest.mark.parametrize("fp8", [True, False])
def test_core_publishes_sparse_source_role_only_under_hisparse(fp8):
    layer = _core_layer(fp8=fp8)

    plain = layer.get_kv_cache_config(_vllm_config(hisparse=False))
    assert plain is not None
    assert plain.spec.cache_role is None
    assert not plain.spec.is_index_group_leader

    config = layer.get_kv_cache_config(_vllm_config(hisparse=True))
    assert config is not None
    spec = config.spec
    assert spec.cache_role is SparseCacheRole.SPARSE
    assert spec.topk_buffer_width == TOP_K
    assert spec.is_index_group_leader
    # One row per token: [K256 | V256] of one KV head.
    assert (spec.num_kv_heads, spec.head_size, spec.head_size_v) == (1, 256, 256)
    assert spec.block_size == PAGE
    assert config.manager_cls.__name__ == "FullAttentionManager"
    # The rest of the spec is the plain core's.
    assert spec.dtype == plain.spec.dtype
    assert spec.page_size_bytes == plain.spec.page_size_bytes


def _gdp_layer(page_bytes: int):
    """A GDP state layer with a page of `page_bytes`."""
    spec = MambaSpec(
        block_size=PAGE,
        shapes=((page_bytes // 4,),),
        dtypes=(torch.float32,),
    )
    assert spec.page_size_bytes == page_bytes
    return MambaManager.layer_config(spec)


def _hybrid_layers(num_sdsa_layers: int, *, fp8: bool = True):
    layers = {}
    for index in range(num_sdsa_layers):
        core = _core_layer(fp8=fp8).get_kv_cache_config(_vllm_config(hisparse=True))
        assert core is not None
        layers[f"model.layers.{index}.self_attn.attn.core"] = core
        layers[f"model.layers.{index}.self_attn.attn.indexer.cache"] = full_layer(
            MLAAttentionSpec(
                block_size=PAGE,
                num_kv_heads=1,
                head_size=128,
                dtype=torch.uint8,
                cache_role=SparseCacheRole.INDEXER,
                max_tp_shards=1,
            )
        )
    layers["model.layers.99.mixer"] = _gdp_layer(384 * 1024)
    return layers


@pytest.mark.parametrize("fp8", [True, False])
def test_hisparse_groups_sdsa_cores_indexers_and_gdp(fp8):
    """HiSparse puts the cores in a host source group, the indexers in one GPU
    group and derives resident and hot pages per core; GDP stays a regular
    group sharing the device pool."""
    config = VllmConfig(model_config=ModelConfig(max_model_len=4096))
    config.attention_config.hisparse_config = HiSparseConfig()
    config.model_config.hf_text_config.index_topk = TOP_K
    layers = _hybrid_layers(3, fp8=fp8)

    groups = get_hisparse_kv_cache_groups(config, layers)
    assert groups is not None

    (source,) = (g for g in groups if issubclass(g.manager_cls, HiSparseHostManager))
    assert source.host_resident
    assert sorted(source.layer_names) == sorted(
        name for name in layers if name.endswith(".core")
    )

    (indexer,) = (g for g in groups if g.role == KVCacheGroupRole.HISPARSE_INDEXER)
    assert sorted(indexer.layer_names) == sorted(
        name for name in layers if name.endswith(".indexer.cache")
    )

    resident = [g for g in groups if issubclass(g.manager_cls, HiSparseDeviceManager)]
    hot = [g for g in groups if issubclass(g.manager_cls, HiSparseHotManager)]
    derived = {
        name.removesuffix(".hisparse_device")
        for g in resident
        for name in g.layer_names
    }
    assert derived == set(source.layer_names)
    assert {
        name.removesuffix(".hisparse_hot") for g in hot for name in g.layer_names
    } == set(source.layer_names)

    regular = [g for g in groups if g.layer_names == ["model.layers.99.mixer"]]
    assert len(regular) == 1
    assert isinstance(next(iter(regular[0].kv_cache_specs.values())), MambaSpec)
    # Each hot and resident page is one SDSA core page.
    core_page = next(iter(source.kv_cache_specs.values())).page_size_bytes
    assert core_page == PAGE * 512 * (1 if fp8 else 2)
    assert {
        spec.page_size_bytes
        for g in resident + hot
        for spec in g.kv_cache_specs.values()
    } == {core_page}


def test_core_spec_is_not_a_sparse_source_without_hisparse():
    """Without HiSparse, no layer is a sparse source, so HiSparse planning does
    not apply."""
    config = VllmConfig(model_config=ModelConfig(max_model_len=4096))
    config.model_config.hf_text_config.index_topk = TOP_K
    layers = {
        "core": _core_layer().get_kv_cache_config(_vllm_config(hisparse=False)),
    }
    assert isinstance(layers["core"].spec, AttentionSpec)
    assert get_hisparse_kv_cache_groups(config, layers) is None


def _super_like_layers(num_sdsa: int, num_gdp: int, block_size: int, gdp_page: int):
    """SDSA cores with FP8 rows and NVFP4 indexers, plus GDP state layers whose
    padded page is `gdp_page`."""
    layers = {}
    for index in range(num_sdsa):
        layers[f"model.layers.{index}.self_attn.attn.core"] = full_layer(
            AttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=256,
                head_size_v=256,
                dtype=torch.uint8,
                cache_role=SparseCacheRole.SPARSE,
                topk_buffer_width=TOP_K,
                is_index_group_leader=True,
            )
        )
        layers[f"model.layers.{index}.self_attn.attn.indexer.cache"] = full_layer(
            MLAAttentionSpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=72,
                dtype=torch.uint8,
                cache_role=SparseCacheRole.INDEXER,
                max_tp_shards=1,
            )
        )
    gdp = MambaSpec(
        block_size=block_size,
        shapes=((gdp_page // 4,),),
        dtypes=(torch.float32,),
    )
    for index in range(num_gdp):
        layers[f"model.layers.{100 + index}.mixer"] = MambaManager.layer_config(gdp)
    return layers


def _sdsa_indexer_layer(name: str, block_size: int, dtype: str, config: VllmConfig):
    """Build an indexer cache spec through Nemotron Shortcut's cache module."""
    with set_current_vllm_config(config):
        cache = SdsaIndexerCache(
            SdsaConfig(indexer_dtype=dtype), name, CacheConfig(block_size=block_size)
        )
    return cache.get_kv_cache_config(config)


class _OptInModel:
    @classmethod
    def get_hisparse_state_group_layers(cls, vllm_config, num_sparse_layers):
        return num_sparse_layers


def _plan(layers, block_size):
    from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block

    config = VllmConfig(model_config=ModelConfig(max_model_len=4096))
    config.attention_config.hisparse_config = HiSparseConfig()
    config.model_config.hf_text_config.index_topk = TOP_K
    config.cache_config.block_size = block_size
    config.cache_config.kv_cache_layout = "BLNHC"
    # The model opts in to the state group split, as Nemotron Shortcut does.
    with patch("vllm.v1.hisparse.layout._get_model_class", lambda _: _OptInModel):
        groups = get_hisparse_kv_cache_groups(config, layers)
    assert groups is not None
    return groups, _pool_bytes_per_block(config, groups)


def test_hisparse_splits_state_layers_to_the_sparse_layer_count():
    """With 40 state layers and 12 sparse sources the state layers form 4 groups
    of 10, so the largest group, and the pool block, is a sparse group's page."""
    block_size, core_page = 768, 768 * 512
    layers = _super_like_layers(12, 40, block_size, core_page)
    groups, pool = _plan(layers, block_size)

    state_groups = [
        g
        for g in groups
        if isinstance(next(iter(g.kv_cache_specs.values())), MambaSpec)
    ]
    assert [len(g.layer_names) for g in state_groups] == [10, 10, 10, 10]
    names = [name for g in state_groups for name in g.layer_names]
    assert sorted(names) == sorted(n for n in layers if n.endswith(".mixer"))
    assert pool == 12 * core_page
    resident = [g for g in groups if issubclass(g.manager_cls, HiSparseDeviceManager)]
    hot = [g for g in groups if issubclass(g.manager_cls, HiSparseHotManager)]
    assert [g.page_size_bytes for g in resident + hot] == [pool, pool]


def test_hisparse_keeps_state_layers_whole_when_not_far_above_sparse_count():
    block_size, core_page = 768, 768 * 512
    layers = _super_like_layers(12, 13, block_size, core_page)
    groups, _ = _plan(layers, block_size)
    state_groups = [
        g
        for g in groups
        if isinstance(next(iter(g.kv_cache_specs.values())), MambaSpec)
    ]
    assert [len(g.layer_names) for g in state_groups] == [13]


def test_hisparse_spread_indexer_pages_fit_mtp_cache_specs():
    """The MTP's BF16 indexer page must fit beside the target's NVFP4 pages."""
    from vllm.v1.hisparse.layout import _fill_hisparse_groups

    block_size = PAGE
    core_page = block_size * 288
    layers = _super_like_layers(12, 40, block_size, core_page)
    config = VllmConfig(model_config=ModelConfig(max_model_len=4096))
    config.attention_config.hisparse_config = HiSparseConfig()
    config.model_config.hf_text_config.index_topk = TOP_K
    for index in range(12):
        name = f"model.layers.{index}.self_attn.attn.indexer.cache"
        layers[name] = _sdsa_indexer_layer(name, block_size, "nvfp4", config)
    # A checkpoint can quantize the target indexers to NVFP4 and keep the MTP
    # layer in BF16, so the draft indexer page is larger.
    name = "model.mtp.layers.0.self_attn.indexer.cache"
    layers[name] = _sdsa_indexer_layer(name, block_size, "bf16", config)

    groups = _fill_hisparse_groups(
        config,
        {
            name: layer
            for name, layer in layers.items()
            if name.endswith((".core", ".cache"))
        },
        regular_groups=[],
        block_bytes=13 * core_page,
        spread_indexer_pages=True,
    )
    indexer_group = next(
        g for g in groups if g.role == KVCacheGroupRole.HISPARSE_INDEXER
    )
    assert indexer_group.page_size_bytes >= max(
        spec.unpadded_page_size_bytes for spec in indexer_group.kv_cache_specs.values()
    )


def _hook_config(*, hisparse: bool, layer_types: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="fp8"),
        attention_config=SimpleNamespace(
            hisparse_config=HiSparseConfig() if hisparse else None
        ),
        speculative_config=None,
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(layer_types=layer_types, index_topk=2048)
        ),
    )


SUPER_LAYER_TYPES = (
    ["linear_attention"] * 16
    + ["shortcut_moe_attn"] * 12
    + ["shortcut_moe_gdp"] * 24
    + ["mlp"] * 4
)


@pytest.mark.parametrize(("bytes_per_token", "expected"), [(512, 640), (1024, 320)])
def test_packed_block_size_fits_one_state_group_in_the_core_row(
    bytes_per_token, expected
):
    """40 GDP layers and 12 SDSA layers: state groups of 10, so a row of 12 core
    pages should hold about 10 state pages (384,000 B each)."""
    config = _hook_config(hisparse=True, layer_types=SUPER_LAYER_TYPES)
    block = packed_sdsa_block_size(config, bytes_per_token, 384_000, 64)
    assert block == expected
    assert block % 64 == 0
    assert 12 * block * bytes_per_token >= 10 * 384_000


@pytest.mark.parametrize("layer_types", [["mlp"] * 4, ["shortcut_moe_attn"] * 4])
def test_packed_block_size_needs_both_layer_kinds(layer_types):
    config = _hook_config(hisparse=True, layer_types=layer_types)
    assert packed_sdsa_block_size(config, 512, 384_000, 64) is None


class _KernelSizes:
    """A backend that accepts the given kernel block sizes."""

    def __init__(self, *sizes: int) -> None:
        self.sizes = sizes

    def get_supported_kernel_block_sizes(self, spec):
        return list(self.sizes)


@pytest.mark.parametrize(
    ("block_size", "kernel_sizes", "expected"),
    [
        (64, (64, 128), 128),  # a multiple of the block: the largest
        (4224, (64,), 64),  # a packed block: the kernel page that divides it
        (4224, (64, 128), 128),  # the largest that divides it
        (4224, (64, 256), 64),  # 256 does not divide 4224
        (4224, (4224, 64), 4224),
        (100, (64,), 100),  # none fits: the block itself
    ],
)
def test_indexer_block_size_divides_packed_block(block_size, kernel_sizes, expected):
    from vllm.v1.hisparse.binding import _largest_exact_kernel_block_size

    backend = _KernelSizes(*kernel_sizes)
    assert (
        _largest_exact_kernel_block_size(
            block_size, [backend], [None], split_manager_block=True
        )
        == expected
    )
    if block_size != 4224:
        return
    # Without state layers, a packed block keeps the block size itself.
    assert _largest_exact_kernel_block_size(block_size, [backend], [None]) == max(
        (s for s in kernel_sizes if s % block_size == 0), default=block_size
    )


def test_indexer_block_is_a_multiple_of_the_source_block():
    """A 640-token source block over 64-token indexer pages: the indexer block must
    be whole source blocks, or the scheduler's hit grid (the LCM of the group
    blocks) grows to 20480. Hot and resident pages then fill the pool block."""
    from dataclasses import replace
    from math import lcm

    layers = _super_like_layers(12, 40, 640, 369_920)
    for name, layer in list(layers.items()):
        if isinstance(layer.spec, MLAAttentionSpec) and (
            layer.spec.cache_role is SparseCacheRole.INDEXER
        ):
            layers[name] = replace(layer, spec=layer.spec.copy_with_new_block_size(64))
    groups, pool = _plan(layers, 640)
    sizes = [g.block_size for g in groups]
    indexer = next(g for g in groups if g.role is KVCacheGroupRole.HISPARSE_INDEXER)
    assert indexer.block_size % 640 == 0
    assert lcm(*sizes) == indexer.block_size  # no larger hit grid
    resident = [g for g in groups if issubclass(g.manager_cls, HiSparseDeviceManager)]
    hot = [g for g in groups if issubclass(g.manager_cls, HiSparseHotManager)]
    assert [g.page_size_bytes for g in resident + hot] == [pool, pool]
