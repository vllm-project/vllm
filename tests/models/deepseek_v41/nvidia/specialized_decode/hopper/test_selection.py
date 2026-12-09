# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Which attention layer DeepSeek-V4.1 picks on SM90, and what the SM90 layer
changes in the FlashMLA layer: query padding and the decode tile scheduler."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import (
    AttentionConfig,
    CacheConfig,
    ParallelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.models.deepseek_v41 import attention as dsv41_attention
from vllm.models.deepseek_v41.attention import _resolve_dsv4_kv_cache_format
from vllm.models.deepseek_v41.nvidia import model
from vllm.models.deepseek_v41.nvidia.flashmla import (
    DeepseekSparseSWAFlashMLAMetadataBuilder,
    DeepseekV4FlashMLAAttention,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.attention import (
    AmpereCompressor,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper.attention import (
    DeepseekV41HopperAttention,
    HopperCompressor,
    HopperPackedBackend,
    HopperSWAMetadataBuilder,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.hopper.indexer import (
    HopperIndexerCache,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import MLAAttentionSpec


def _config(backend=None, pcp=1):
    return SimpleNamespace(
        attention_config=SimpleNamespace(backend=backend),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp),
    )


@pytest.fixture
def sm90(monkeypatch):
    monkeypatch.setattr(model, "is_ampere", lambda: False)
    monkeypatch.setattr(model, "is_hopper", lambda: True)


def test_sm90_takes_the_hopper_layer(sm90):
    assert model._select_dsv4_attn_cls(_config()) is DeepseekV41HopperAttention


@pytest.mark.parametrize(
    "config",
    [
        # An explicit FlashMLA backend keeps the stock decode.
        _config(backend=AttentionBackendEnum.FLASHMLA_SPARSE_DSV41),
        # Prefill context parallelism keeps the stock layer.
        _config(pcp=2),
    ],
)
def test_sm90_keeps_the_flashmla_layer(sm90, config):
    assert model._select_dsv4_attn_cls(config) is DeepseekV4FlashMLAAttention


@pytest.mark.parametrize("heads", [8, 16, 32, 20, 64, 128])
def test_query_padding(heads):
    stock = DeepseekV4FlashMLAAttention.get_padded_num_q_heads(heads)
    got = DeepseekV41HopperAttention.get_padded_num_q_heads(heads)
    assert got == (heads if heads in (8, 16, 32) else stock)


def test_no_decode_tile_scheduler(monkeypatch):
    planned = []

    def build_tile_scheduler(self, num_decode_tokens):
        planned.append(num_decode_tokens)
        return {}

    monkeypatch.setattr(
        DeepseekSparseSWAFlashMLAMetadataBuilder,
        "build_tile_scheduler",
        build_tile_scheduler,
    )
    builder = object.__new__(HopperSWAMetadataBuilder)
    assert builder.build_tile_scheduler(48) == {}
    assert planned == [0]


def test_hopper_compact_kv_contract_and_indexer_alignment(
    sm90, monkeypatch: pytest.MonkeyPatch
):
    fake_platform = SimpleNamespace(
        is_cuda=lambda: True,
        is_rocm=lambda: False,
        is_device_capability_family=lambda family: family == 90,
        is_device_capability=lambda cap: cap == 90,
    )
    monkeypatch.setattr(dsv41_attention, "current_platform", fake_platform)
    monkeypatch.setattr(dsv41_attention, "_use_v41_mxfp8_kv_record", lambda: False)

    assert "nvfp4_ds_mla" in HopperPackedBackend.supported_kv_cache_dtypes
    assert HopperPackedBackend.supports_pcp() is False
    assert issubclass(HopperCompressor, AmpereCompressor)
    assert DeepseekV41HopperAttention.backend_cls is HopperPackedBackend
    assert DeepseekV41HopperAttention.compressor_cls is HopperCompressor
    assert DeepseekV41HopperAttention.supports_sm90_compact_cache is True
    assert DeepseekV4FlashMLAAttention.supports_sm90_compact_cache is False
    # Natural weights are preserved for both auto and nvfp4_ds_mla.
    assert DeepseekV41HopperAttention.accepts_unnormed_unroped_query.fget(None) is False

    for dtype, exp_align in (("auto", 576), ("nvfp4_ds_mla", 512)):
        cfg = VllmConfig(
            cache_config=CacheConfig(block_size=64, cache_dtype=dtype),
            parallel_config=ParallelConfig(),
            attention_config=AttentionConfig(),
        )
        assert model._select_dsv4_attn_cls(cfg) is DeepseekV41HopperAttention
        fmt = _resolve_dsv4_kv_cache_format(
            True,
            cfg.cache_config,
            supports_sm90_compact_cache=DeepseekV41HopperAttention.supports_sm90_compact_cache,
        )
        assert fmt.kv_page_alignment == exp_align
        with set_current_vllm_config(cfg):
            idx_cache = HopperIndexerCache(
                132, torch.uint8, f"layers.0.{dtype}.idx", cfg.cache_config, 2
            )
        spec = idx_cache.get_kv_cache_config(cfg).spec
        assert isinstance(spec, MLAAttentionSpec)
        assert spec.alignment == exp_align
