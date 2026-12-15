# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 drafts on Kimi-K3.1: dense MLA drafts (EAGLE3, DSpark) on dense MLA
(FLASHINFER_MLA, ROCM_AITER_MLA on ROCm), GQA drafts (Qwen3 DSpark) in a KV
cache group of their own."""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import (
    full_layer,
    mamba_layer,
    plan_kv_cache,
    sliding_window_layer,
)
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator
from vllm.model_executor.models.config import KimiK3ForConditionalGenerationConfig
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.core.kv_cache_planning import get_kv_cache_groups
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)

# Kimi-K3.1's text config: DSA with 128-dim indexer keys, on a KDA hybrid.
K31_TEXT_CONFIG = SimpleNamespace(
    dsa_config=SimpleNamespace(index_head_dim=128), linear_attn_config={}
)


MLA_DRAFT = SimpleNamespace(kv_lora_rank=512)
GQA_DRAFT = SimpleNamespace(num_key_value_heads=16)


@pytest.mark.parametrize(
    ("method", "draft_text_config", "expected"),
    [
        # A dense Kimi-K3 draft reads its own fp8 MLA cache.
        ("eagle3", MLA_DRAFT, (AttentionBackendEnum.FLASHINFER_MLA, "fp8")),
        ("dspark", MLA_DRAFT, (AttentionBackendEnum.FLASHINFER_MLA, "fp8")),
        # A GQA draft (Qwen3 DSpark) keeps its own cache, off the sparse MLA path.
        ("dspark", GQA_DRAFT, (AttentionBackendEnum.FLASH_ATTN, "auto")),
        # Other methods are left alone: n-gram has no draft layers.
        ("ngram", None, (None, None)),
    ],
)
def test_kimi_k31_defaults_draft_attention(method, draft_text_config, expected):
    if current_platform.is_rocm() and draft_text_config is MLA_DRAFT:
        expected = (AttentionBackendEnum.ROCM_AITER_MLA, "fp8")
    spec_config = SimpleNamespace(
        method=method,
        attention_backend=None,
        kv_cache_dtype=None,
        draft_model_config=SimpleNamespace(hf_text_config=draft_text_config),
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=K31_TEXT_CONFIG),
        cache_config=SimpleNamespace(cache_dtype="auto"),
        attention_config=SimpleNamespace(backend=None),
        speculative_config=spec_config,
    )

    KimiK3ForConditionalGenerationConfig.verify_and_update_config(vllm_config)

    assert (spec_config.attention_backend, spec_config.kv_cache_dtype) == expected


def _k31_cache_dtype(cache_dtype, backend=None):
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=K31_TEXT_CONFIG),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        attention_config=SimpleNamespace(backend=backend),
        speculative_config=None,
    )
    KimiK3ForConditionalGenerationConfig.verify_and_update_config(vllm_config)
    return vllm_config.cache_config.cache_dtype


@pytest.mark.parametrize("cache_dtype", ["fp8_ds_mla", "nvfp4_ds_mla"])
def test_kimi_k31_accepts_ds_mla_cache_dtypes(cache_dtype):
    assert _k31_cache_dtype(cache_dtype) == cache_dtype


@pytest.mark.parametrize(
    ("sm100", "backend", "cache_dtype", "expected"),
    [
        # SM10x defaults to FlashInfer sparse MLA, which reads per-tensor fp8.
        (True, None, "auto", "fp8_e4m3"),
        (True, None, "fp8", "fp8"),
        (True, AttentionBackendEnum.FLASHINFER_MLA_SPARSE, "auto", "fp8_e4m3"),
        # FlashMLA sparse, explicit or the default elsewhere, reads fp8_ds_mla.
        (True, AttentionBackendEnum.FLASHMLA_SPARSE, "auto", "fp8_ds_mla"),
        (True, AttentionBackendEnum.FLASHMLA_SPARSE, "fp8", "fp8_ds_mla"),
        (False, None, "auto", "fp8_ds_mla"),
    ],
)
def test_kimi_k31_defaults_kv_cache_to_its_sparse_backend(
    monkeypatch, sm100, backend, cache_dtype, expected
):
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda family: sm100
    )
    assert _k31_cache_dtype(cache_dtype, backend) == expected


def _k31_config(block_size: int):
    config = VllmConfig(
        model_config=ModelConfig(max_model_len=32768),
        cache_config=CacheConfig(block_size=block_size),
    )
    config.cache_config.kv_cache_layout = "BLHNC"
    return config


@pytest.mark.parametrize(("block_size", "draft_kv_heads"), [(8960, 16), (1280, 2)])
def test_gqa_draft_gets_its_own_group_and_a_fitting_block(block_size, draft_kv_heads):
    config = _k31_config(block_size)
    target = _k31_layers(block_size, tp=16 // draft_kv_heads, num_spec=0)
    draft = sliding_window_layer(
        AttentionSpec(
            block_size=block_size,
            num_kv_heads=draft_kv_heads,
            head_size=64,
            dtype=torch.bfloat16,
        ),
        sliding_window=2048,
    )
    draft_layers = {f"draft.layers.{i}.attn": draft for i in range(5)}
    layers = target | draft_layers
    groups = get_kv_cache_groups(config, layers)
    assert groups[:-1] == get_kv_cache_groups(config, target)
    assert groups[-1].layer_names == list(draft_layers)
    plan, _ = plan_kv_cache(config, [layers], [2**35])
    group = plan.kv_cache_groups[-1]
    assert group.block_size == plan.block_size == block_size
    assert group.page_size_bytes == len(draft_layers) * draft.spec.page_size_bytes
    assert (
        group.blocks_per_slab * group.page_size_bytes <= plan.max_stage_bytes_per_block
    )


# Kimi-K3.1 has a DSA layer every fourth layer and at the end.
K31_DSA_LAYERS = [i for i in range(93) if i % 4 == 3 or i == 92]
MLA_BYTES, INDEX_BYTES = 656, 132


def _k31_layers(block_size: int, tp: int, num_spec: int):
    shapes = MambaStateShapeCalculator.kda_state_shape(
        tp, 96, 128, conv_kernel_size=4, num_spec=num_spec
    )
    kda = mamba_layer(
        MambaSpec(
            block_size=block_size, shapes=shapes, dtypes=(torch.bfloat16, torch.float32)
        ),
        enable_prefix_caching=True,
        num_speculative_blocks=num_spec,
    )
    mla = full_layer(
        MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.uint8,
            cache_dtype_str="fp8_ds_mla",
            state_content_bytes=MLA_BYTES,
        )
    )
    indexer = full_layer(
        MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=INDEX_BYTES,
            dtype=torch.uint8,
            cache_role=SparseCacheRole.INDEXER,
        )
    )
    layers = {}
    for i in range(93):
        if i in K31_DSA_LAYERS:
            layers[f"model.layers.{i}.self_attn"] = mla
            layers[f"model.layers.{i}.indexer"] = indexer
        else:
            layers[f"model.layers.{i}.kda"] = kda
    return layers


@pytest.mark.parametrize("num_spec", [0, 5, 7])
@pytest.mark.parametrize("tp", [1, 2, 4, 8, 16])
def test_packed_dsa_blocks_share_the_prefix_grid_with_kda(tp, num_spec):
    """Divisible prefix sizes across TP must still pack growing KDA states tightly."""
    block_size = 8192 // tp
    config = _k31_config(block_size)
    layers = _k31_layers(block_size, tp, num_spec)
    plan, _ = plan_kv_cache(config, [layers], [2**35])
    kda, mla, indexer = plan.kv_cache_groups
    assert [len(g.layer_names) for g in (kda, mla, indexer)] == [69, 24, 24]
    assert {g.block_size for g in plan.kv_cache_groups} == {block_size}
    slab = plan.max_stage_bytes_per_block
    assert 0.85 * slab < kda.blocks_per_slab * kda.page_size_bytes <= slab
    assert mla.blocks_per_slab * 24 * block_size * MLA_BYTES <= slab
    assert indexer.blocks_per_slab * 24 * block_size * INDEX_BYTES <= slab


def test_packed_dsa_block_counts_a_dense_mla_draft_in_the_row():
    block_size = 1024
    config = _k31_config(block_size)
    layers = _k31_layers(block_size, tp=8, num_spec=5)
    draft = full_layer(
        MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=576,
            dtype=torch.float8_e4m3fn,
            cache_dtype_str="fp8",
        )
    )
    for i in range(5):
        layers[f"draft.layers.{i}.self_attn"] = draft

    plan, _ = plan_kv_cache(config, [layers], [2**35])
    kda, mla, indexer = plan.kv_cache_groups
    assert len(mla.layer_names) == 24 + 5
    assert mla.page_size_bytes == block_size * (24 * MLA_BYTES + 5 * 576)
    assert indexer.page_size_bytes == block_size * 24 * INDEX_BYTES
    slab = plan.max_stage_bytes_per_block
    assert 0.85 * slab < kda.blocks_per_slab * kda.page_size_bytes <= slab
    assert mla.blocks_per_slab * mla.page_size_bytes <= slab
