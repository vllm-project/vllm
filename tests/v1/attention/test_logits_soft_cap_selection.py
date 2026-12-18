# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend selection must not route logits_soft_cap layers to ROCM_ATTN."""

import pytest
import torch

from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backends.cpu_attn import CPUAttentionBackend
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
from vllm.v1.attention.backends.rocm_attn import (
    RocmAttentionBackend,
    RocmAttentionImpl,
)
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.attention.selector import AttentionSelectorConfig


def _selector_config(**overrides) -> AttentionSelectorConfig:
    return AttentionSelectorConfig(
        head_size=128,
        dtype=torch.bfloat16,
        kv_cache_dtype="auto",
        block_size=16,
        **overrides,
    )


def test_soft_cap_capability_flags():
    assert RocmAttentionBackend.supports_logits_soft_cap() is False
    assert TritonAttentionBackend.supports_logits_soft_cap() is True
    assert FlashAttentionBackend.supports_logits_soft_cap() is True
    assert CPUAttentionBackend.supports_logits_soft_cap() is True


def test_rocm_attn_is_invalid_for_soft_cap_layers():
    capabilities = DeviceCapability(9, 4)
    with_cap = _selector_config(has_logits_soft_cap=True)

    assert RocmAttentionBackend.validate_configuration(
        **with_cap._asdict(), device_capability=capabilities
    ) == ["logits_soft_cap not supported"]
    assert (
        TritonAttentionBackend.validate_configuration(
            **with_cap._asdict(), device_capability=capabilities
        )
        == []
    )

    without_cap = _selector_config()
    assert (
        RocmAttentionBackend.validate_configuration(
            **without_cap._asdict(), device_capability=capabilities
        )
        == []
    )


def test_rocm_attn_impl_rejects_logits_soft_cap():
    with pytest.raises(NotImplementedError, match="logits_soft_cap"):
        RocmAttentionImpl(
            num_heads=8,
            head_size=128,
            scale=128**-0.5,
            num_kv_heads=4,
            alibi_slopes=None,
            sliding_window=None,
            kv_cache_dtype="auto",
            logits_soft_cap=50.0,
        )


def test_rocm_attn_impl_accepts_layers_without_soft_cap():
    impl = RocmAttentionImpl(
        num_heads=8,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=4,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="auto",
        logits_soft_cap=None,
    )
    assert impl.logits_soft_cap == 0


def test_selector_config_carries_soft_cap_flag():
    config = _selector_config(has_logits_soft_cap=True)
    assert config.has_logits_soft_cap is True
    assert "has_logits_soft_cap=True" in repr(config)
    assert _selector_config().has_logits_soft_cap is False
