# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for attention configuration and per-KV-group backend selection."""

from types import SimpleNamespace

import pytest

from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
from vllm.config.attention import AttentionConfig, HiSparseConfig
from vllm.model_executor.layers.attention.attention import (
    Attention,
    _largest_kernel_block_within,
)
from vllm.v1.attention.backend import AttentionType, MultipleOf
from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackend
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.selector import get_attn_spec_kind
from vllm.v1.core.single_type_kv_cache_manager import (
    DFlashSlidingWindowManager,
    get_manager_for_kv_cache_spec,
)
from vllm.v1.hisparse.runtime import ResolvedHiSparseConfig
from vllm.v1.kv_cache_interface import KVCacheSpecKind, SlidingWindowSpec


@pytest.mark.parametrize(
    "supported_sizes,expected",
    [
        ([MultipleOf(16)], 1536),
        ([16, 32], 32),
        ([2048], 2048),
        ([MultipleOf(2048)], 2048),
    ],
)
def test_largest_kernel_block_within(supported_sizes, expected):
    class Backend:
        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec=None):
            return supported_sizes

    assert _largest_kernel_block_within(Backend, 1024, 1024 * 1536, 2048) == expected


@pytest.mark.parametrize("method", ["dflash", "dspark", "eagle"])
def test_only_dflash_draft_sliding_window_uses_tail_manager(method):
    """Only a DFlash-family drafter's own layers use tail-only allocation."""
    config = VllmConfig(model_config=ModelConfig(max_model_len=1024))
    config.cache_config.kv_cache_layout = "BLHNC"
    config.speculative_config = SimpleNamespace(
        method=method,
        num_speculative_tokens=3,
        draft_model_config=SimpleNamespace(
            hf_config=SimpleNamespace(sample_from_anchor=True)
        ),
        use_dflash=lambda: method == "dflash",
        use_dspark=lambda: method == "dspark",
        use_eagle=lambda: True,
        uses_draft_model=lambda: False,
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
        target_spec = target.get_kv_cache_spec(config)
        draft_spec = draft.get_kv_cache_spec(config)

    assert type(target_spec) is SlidingWindowSpec
    assert type(draft_spec) is SlidingWindowSpec
    if method == "eagle":
        assert draft_spec.num_speculative_tokens is None
        return
    assert draft_spec.num_speculative_tokens == 3
    assert draft_spec.max_in_flight_steps == config.max_concurrent_batches
    assert draft_spec.num_lookahead_tokens == config.num_lookahead_tokens
    manager = get_manager_for_kv_cache_spec(
        draft_spec,
        max_in_flight_tokens=64,
        max_model_len=config.model_config.max_model_len,
        block_pool=SimpleNamespace(null_block=None),
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=draft_spec.block_size,
    )
    assert type(manager) is DFlashSlidingWindowManager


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
    cfg = AttentionConfig(
        backend_per_kind={
            "mla_attention": "FLASHINFER_MLA",
            "sliding_window_mla": "triton_mla",  # case-insensitive
        }
    )
    assert cfg.backend_per_kind["mla_attention"] is AttentionBackendEnum.FLASHINFER_MLA
    assert cfg.backend_per_kind["sliding_window_mla"] is AttentionBackendEnum.TRITON_MLA


def test_backend_per_kind_rejects_unknown_kind():
    with pytest.raises(ValueError, match="Unknown KV cache group kind"):
        AttentionConfig(backend_per_kind={"not_a_kind": "TRITON_MLA"})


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
            parallel_drafting=False,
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
