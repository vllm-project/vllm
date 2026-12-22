# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for Muse Glimmer's default attention backends."""

import pytest
from transformers import MuseGlimmerConfig

from tests.config_utils import create_test_model_config, create_test_vllm_config
from vllm.config import (
    AttentionConfig,
    CacheConfig,
    ParallelConfig,
    SpeculativeConfig,
)
from vllm.platforms import current_platform


@pytest.mark.parametrize(
    "capability,attention,dcp,drafts,cache_dtype,expected",
    [
        (86, {}, 1, False, "auto", {"sliding_window": "TRITON_ATTN"}),
        (90, {}, 1, False, "auto", {}),
        # The user's choice wins.
        (86, {"backend": "FLASH_ATTN"}, 1, False, "auto", {}),
        (86, {"flash_attn_version": 2}, 1, False, "auto", {}),
        # Triton does not support DCP.
        (86, {}, 2, False, "auto", {}),
        (86, {}, 1, True, "auto", {}),
        # Triton does not support these on SM86.
        (86, {}, 1, False, "fp8_e5m2", {}),
        (86, {}, 1, False, "nvfp4", {}),
    ],
    ids=[
        "sm86",
        "sm90",
        "user_backend",
        "user_fa_version",
        "dcp",
        "drafts",
        "fp8_kv",
        "nvfp4_kv",
    ],
)
def test_sliding_window_backend_default(
    monkeypatch, capability, attention, dcp, drafts, cache_dtype, expected
) -> None:
    model_config = create_test_model_config(
        MuseGlimmerConfig(architectures=["MuseGlimmerForConditionalGeneration"])
    )
    # DCP needs more TP ranks than the model has KV heads (2).
    parallel_config = ParallelConfig(
        tensor_parallel_size=2 * dcp, decode_context_parallel_size=dcp
    )
    speculative_config = None
    if drafts:
        speculative_config = SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=2,
            target_model_config=model_config,
            target_parallel_config=parallel_config,
        )
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "is_device_capability", lambda cap: cap == capability
    )
    vllm_config = create_test_vllm_config(
        model_config=model_config,
        attention_config=AttentionConfig(**attention),
        cache_config=CacheConfig(cache_dtype=cache_dtype),
        parallel_config=parallel_config,
        speculative_config=speculative_config,
    )

    per_kind = vllm_config.attention_config.backend_per_kind
    assert {kind: backend.name for kind, backend in per_kind.items()} == expected


@pytest.mark.parametrize(
    "cache_dtype,expected", [("auto", []), ("bfloat16", ["TRITON_ATTN"])]
)
def test_compressed_tensors_kv_cache_scheme(monkeypatch, cache_dtype, expected) -> None:
    hf_config = MuseGlimmerConfig(architectures=["MuseGlimmerForConditionalGeneration"])
    hf_config.quantization_config = {
        "quant_method": "compressed-tensors",
        "format": "float-quantized",
        "config_groups": {},
        "kv_cache_scheme": {"num_bits": 8, "type": "float", "strategy": "tensor"},
    }
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_platform, "is_device_capability", lambda cap: cap == 86)
    vllm_config = create_test_vllm_config(
        model_config=create_test_model_config(hf_config),
        cache_config=CacheConfig(cache_dtype=cache_dtype),
    )

    per_kind = vllm_config.attention_config.backend_per_kind
    assert [backend.name for backend in per_kind.values()] == expected
