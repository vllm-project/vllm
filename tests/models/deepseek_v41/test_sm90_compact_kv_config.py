# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA-free CPU tests for SM90 opt-in 528/288 compact KV configuration."""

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
from vllm.config.kv_transfer import KVTransferConfig
from vllm.models.deepseek_v41 import attention as dsv41_attention
from vllm.models.deepseek_v41.attention import (
    DeepseekV4IndexerCache,
    _resolve_dsv4_kv_cache_format,
)
from vllm.models.deepseek_v41.nvidia import model as dsv41_model
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import MLAAttentionSpec


def _mock_sm90(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_platform = SimpleNamespace(
        is_cuda=lambda: True,
        is_rocm=lambda: False,
        is_device_capability_family=lambda family: family == 90,
        is_device_capability=lambda cap: cap == 90,
    )
    monkeypatch.setattr(dsv41_attention, "current_platform", fake_platform)
    monkeypatch.setattr(dsv41_attention, "_use_v41_mxfp8_kv_record", lambda: False)
    monkeypatch.setattr(dsv41_model, "is_ampere", lambda: False)
    monkeypatch.setattr(dsv41_model, "is_hopper", lambda: True)


def _sm90_vllm_config(
    *,
    cache_dtype: str = "auto",
    enable_prefix_caching: bool = True,
    block_size: int | None = 64,
    pcp: int = 1,
    dcp: int = 1,
    backend: AttentionBackendEnum | None = None,
    kv_transfer_config: KVTransferConfig | None = None,
) -> VllmConfig:
    return VllmConfig(
        cache_config=CacheConfig(
            block_size=block_size,
            cache_dtype=cache_dtype,
            enable_prefix_caching=enable_prefix_caching,
        ),
        parallel_config=ParallelConfig(
            tensor_parallel_size=max(1, dcp),
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
            distributed_executor_backend="external_launcher",
        ),
        attention_config=AttentionConfig(backend=backend),
        kv_transfer_config=kv_transfer_config,
    )


def test_sm90_auto_retains_legacy_584_format(monkeypatch: pytest.MonkeyPatch):
    _mock_sm90(monkeypatch)
    cfg = _sm90_vllm_config(cache_dtype="auto", enable_prefix_caching=True)
    dsv41_model._validate_sm90_compact_cache(cfg)

    fmt = _resolve_dsv4_kv_cache_format(
        True, cfg.cache_config, supports_sm90_compact_cache=True
    )
    assert fmt.kv_cache_dtype == "fp8_ds_mla"
    assert cfg.cache_config.cache_dtype == "fp8_ds_mla"
    assert fmt.kv_mxfp8 is False
    assert fmt.swa_bytes_per_token == 584
    assert fmt.compressed_bytes_per_token == 584
    assert fmt.kv_page_alignment == 576

    with set_current_vllm_config(cfg):
        idx = DeepseekV4IndexerCache(
            132, torch.uint8, "layers.0.indexer", cfg.cache_config, compress_ratio=2
        )
    spec = idx.get_kv_cache_config(cfg).spec
    assert isinstance(spec, MLAAttentionSpec)
    assert spec.alignment == 576


def test_sm90_nvfp4_opt_in_selects_528_288_with_prefix_caching(
    monkeypatch: pytest.MonkeyPatch,
):
    _mock_sm90(monkeypatch)
    cfg = _sm90_vllm_config(cache_dtype="nvfp4_ds_mla", enable_prefix_caching=True)
    dsv41_model._validate_sm90_compact_cache(cfg)

    fmt = _resolve_dsv4_kv_cache_format(
        True, cfg.cache_config, supports_sm90_compact_cache=True
    )
    assert fmt.kv_cache_dtype == "nvfp4_ds_mla"
    assert fmt.kv_mxfp8 is True
    assert fmt.swa_bytes_per_token == 528
    assert fmt.compressed_bytes_per_token == 288
    assert fmt.kv_page_alignment == 512

    with set_current_vllm_config(cfg):
        idx = DeepseekV4IndexerCache(
            132, torch.uint8, "layers.0.indexer", cfg.cache_config, compress_ratio=2
        )
    spec = idx.get_kv_cache_config(cfg).spec
    assert isinstance(spec, MLAAttentionSpec)
    assert spec.alignment == 512


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"pcp": 2}, "PCP > 1"),
        ({"dcp": 2}, "decode_context_parallel_size=1"),
        (
            {"backend": AttentionBackendEnum.FLASHMLA_SPARSE_DSV41},
            "FLASHMLA_SPARSE_DSV41",
        ),
        ({"block_size": 16}, "block_size=64"),
        ({"block_size": 32}, "block_size=64"),
        ({"block_size": 128}, "block_size=64"),
        (
            {
                "kv_transfer_config": KVTransferConfig(
                    kv_connector="NixlConnector", kv_role="kv_both"
                )
            },
            "KV transfer",
        ),
    ],
)
def test_sm90_nvfp4_rejects_unsupported_configs(
    monkeypatch: pytest.MonkeyPatch, kwargs: dict, match: str
):
    _mock_sm90(monkeypatch)
    cfg = _sm90_vllm_config(cache_dtype="nvfp4_ds_mla", **kwargs)
    with pytest.raises(ValueError, match=match):
        dsv41_model._select_dsv4_attn_cls(cfg)


def test_sm90_non_hopper_layer_rejects_nvfp4_format(monkeypatch: pytest.MonkeyPatch):
    _mock_sm90(monkeypatch)
    cfg = _sm90_vllm_config(cache_dtype="nvfp4_ds_mla")
    with pytest.raises(ValueError, match="nvfp4_ds_mla"):
        _resolve_dsv4_kv_cache_format(
            True, cfg.cache_config, supports_sm90_compact_cache=False
        )
