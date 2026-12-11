# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3 drafts on Kimi-K3.1: dense MLA drafts (EAGLE3, DSpark) on dense MLA
(FLASHINFER_MLA, ROCM_AITER_MLA on ROCm)."""

from types import SimpleNamespace

import pytest

from vllm.model_executor.models.config import KimiK3ForConditionalGenerationConfig
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum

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
