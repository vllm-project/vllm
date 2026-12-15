# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for attention configuration and per-KV-group backend selection."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import CacheConfig, VllmConfig
from vllm.config.attention import AttentionConfig, HiSparseConfig
from vllm.model_executor.layers.attention.attention import (
    Attention,
)
from vllm.v1.attention.backend import AttentionType
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.attention.selector import get_attn_spec_kind
from vllm.v1.hisparse.runtime import ResolvedHiSparseConfig
from vllm.v1.kv_cache_interface import (
    KVCacheSpecKind,
    get_kv_quant_mode,
)


@pytest.mark.parametrize(
    ("group_quant_dtype", "expected"), [("nvfp4", "nvfp4"), ("fp8", "fp8")]
)
def test_flashinfer_resolves_kv_cache_dtype_recipe_per_group(
    monkeypatch, group_quant_dtype, expected
):
    """Under nvfp4_swa_fp8, the FP8 sliding-window group takes its layers' dtype
    instead of the global NVFP4 `cache_dtype`, and the NVFP4 group keeps it."""
    pytest.importorskip("flashinfer")
    from vllm.config import CacheConfig
    from vllm.v1.attention.backends import flashinfer

    monkeypatch.setattr(flashinfer, "get_kv_cache_dtype_from_layers", lambda *_: "fp8")
    builder = SimpleNamespace(
        cache_config=CacheConfig(cache_dtype="nvfp4_swa_fp8"),
        kv_cache_spec=SimpleNamespace(
            kv_quant_mode=get_kv_quant_mode(group_quant_dtype)
        ),
        vllm_config=None,
        layer_names=["layer.0"],
    )
    resolved = flashinfer.FlashInferMetadataBuilder._resolve_cache_dtype(builder)
    assert resolved == expected


def _draft_sw_layer(kv_cache_dtype: str, dtype: torch.dtype) -> SimpleNamespace:
    # Qwen3.8-27B DFlash2 draft layer: sliding window, 8 KV heads of 128.
    return SimpleNamespace(
        attn_type=AttentionType.DECODER,
        kv_cache_dtype=kv_cache_dtype,
        kv_cache_torch_dtype=dtype,
        sliding_window=2048,
        attn_backend=TritonAttentionBackend,
        num_kv_heads=8,
        head_size=128,
        head_size_v=128,
        layer_name="draft.layers.0.self_attn.attn",
        is_draft_layer=True,
    )


@pytest.mark.parametrize("draft", [True, False])
@pytest.mark.parametrize("block_size", [64, 784])
def test_sliding_window_uses_configured_block_size(draft, block_size):
    layer = _draft_sw_layer("auto", torch.bfloat16)
    layer.is_draft_layer = draft
    config = VllmConfig(cache_config=CacheConfig(block_size=block_size))
    layer_config = Attention.get_kv_cache_config(layer, config)
    assert layer_config is not None
    assert layer_config.spec.block_size == block_size
    assert layer_config.spec.page_size_padded is None


@pytest.mark.parametrize(
    "signals,expected",
    [
        (dict(use_mla=False, has_sliding_window=False), "full"),
        (dict(use_mla=True, has_sliding_window=False), "mla"),
        (dict(use_mla=True, has_sliding_window=True), "sw_mla"),
        (dict(use_mla=False, has_sliding_window=True), "sw"),
    ],
)
def test_get_attn_spec_kind_decoder(signals, expected):
    kind_by_name = {
        "full": KVCacheSpecKind.FULL_ATTENTION,
        "mla": KVCacheSpecKind.MLA_ATTENTION,
        "sw_mla": KVCacheSpecKind.SLIDING_WINDOW_MLA,
        "sw": KVCacheSpecKind.SLIDING_WINDOW,
    }
    kind = get_attn_spec_kind(attn_type=AttentionType.DECODER, **signals)
    assert kind is kind_by_name[expected]


@pytest.mark.parametrize(
    "attn_type,expected",
    [
        (AttentionType.ENCODER_ONLY, KVCacheSpecKind.ENCODER_ONLY_ATTENTION),
        (AttentionType.ENCODER_DECODER, KVCacheSpecKind.CROSS_ATTENTION),
    ],
)
def test_get_attn_spec_kind_attn_type(attn_type, expected):
    kind = get_attn_spec_kind(
        use_mla=False,
        has_sliding_window=False,
        attn_type=attn_type,
    )
    assert kind is expected


def test_backend_per_kind_parses_strings():
    # The field's before-validator parses backend names from strings.
    backend_per_kind: dict[str, str] = {
        "mla_attention": "FLASHINFER_MLA",
        "sliding_window_mla": "triton_mla",  # case-insensitive
    }
    cfg = AttentionConfig(backend_per_kind=backend_per_kind)
    assert cfg.backend_per_kind["mla_attention"] is AttentionBackendEnum.FLASHINFER_MLA
    assert cfg.backend_per_kind["sliding_window_mla"] is AttentionBackendEnum.TRITON_MLA


def test_backend_per_kind_rejects_unknown_kind():
    backend_per_kind: dict[str, str] = {"not_a_kind": "TRITON_MLA"}
    with pytest.raises(ValueError, match="Unknown KV cache group kind"):
        AttentionConfig(backend_per_kind=backend_per_kind)


@pytest.mark.parametrize(
    "config",
    [
        {"backend": "TORCH_SDPA"},
        {"backend": AttentionBackendEnum.TORCH_SDPA},
        {"backend_per_kind": {"full_attention": "TORCH_SDPA"}},
        {"backend_per_kind": {"full_attention": AttentionBackendEnum.TORCH_SDPA}},
    ],
)
def test_decoder_backend_rejects_torch_sdpa(config):
    with pytest.raises(
        ValueError,
        match="only supported for multi-modal encoder attention",
    ):
        AttentionConfig(**config)


def test_backend_per_kind_defaults_empty():
    assert AttentionConfig().backend_per_kind == {}


def test_hisparse_device_buffer_size_boundaries():
    vllm_config = SimpleNamespace(
        attention_config=AttentionConfig(hisparse_config=HiSparseConfig()),
        speculative_config=None,
    )
    resolved = ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k=128)
    assert resolved is not None
    assert resolved.device_buffer_size == 256

    vllm_config.attention_config.hisparse_config = HiSparseConfig(
        device_buffer_size=127
    )
    with pytest.raises(ValueError, match="expected at least 128"):
        ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k=128)

    vllm_config.attention_config.hisparse_config = HiSparseConfig(
        device_buffer_size=32768
    )
    resolved = ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k=128)
    assert resolved is not None
    assert resolved.device_buffer_size == 32768

    vllm_config.attention_config.hisparse_config = HiSparseConfig(
        device_buffer_size=32769
    )
    with pytest.raises(ValueError, match="int16 slot-index limit"):
        ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k=128)


def test_hisparse_device_buffer_covers_speculative_window():
    vllm_config = SimpleNamespace(
        attention_config=AttentionConfig(hisparse_config=HiSparseConfig()),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=3,
            max_num_new_slots_for_drafting=0,
        ),
    )

    resolved = ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k=128)
    assert resolved is not None
    assert resolved.device_buffer_size == 5 * 128

    vllm_config.attention_config.hisparse_config = HiSparseConfig(
        device_buffer_size=4 * 128 - 1
    )
    with pytest.raises(ValueError, match="expected at least 512"):
        ResolvedHiSparseConfig.from_vllm_config(vllm_config, model_top_k=128)
