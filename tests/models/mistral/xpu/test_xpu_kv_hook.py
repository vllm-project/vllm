# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 4 latent KV cache dtype on XPU (no device needed)."""

from types import SimpleNamespace

import pytest

import vllm.model_executor.models.config as model_config
from vllm.model_executor.models.config import MistralLarge4ForCausalLM


class _Platform:
    def __init__(self, xpu: bool):
        self._xpu = xpu

    def is_xpu(self) -> bool:
        return self._xpu

    def is_rocm(self) -> bool:
        return False


def _vllm_config(cache_dtype: str, fp8_kv_cache: bool = True):
    return SimpleNamespace(
        attention_config=SimpleNamespace(sparse_mla_force_mqa=False),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, set_dcp_defaults=lambda **_: None
        ),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(fp8_kv_cache=fp8_kv_cache)
        ),
    )


@pytest.mark.parametrize("cache_dtype", ["auto", "bfloat16"])
def test_xpu_keeps_bf16_latent_cache(monkeypatch, cache_dtype: str):
    monkeypatch.setattr(model_config, "current_platform", _Platform(xpu=True))
    cfg = _vllm_config(cache_dtype)
    MistralLarge4ForCausalLM.verify_and_update_config(cfg)
    # "auto" is the model dtype (bfloat16) for the latent cache.
    assert cfg.cache_config.cache_dtype == "auto"
    assert cfg.attention_config.sparse_mla_force_mqa


@pytest.mark.parametrize("cache_dtype", ["fp8_ds_mla", "fp8", "fp8_e4m3"])
def test_xpu_rejects_quantized_latent_cache(monkeypatch, cache_dtype: str):
    monkeypatch.setattr(model_config, "current_platform", _Platform(xpu=True))
    with pytest.raises(ValueError, match=cache_dtype):
        MistralLarge4ForCausalLM.verify_and_update_config(_vllm_config(cache_dtype))


def test_non_xpu_keeps_fp8_ds_mla_default(monkeypatch):
    monkeypatch.setattr(model_config, "current_platform", _Platform(xpu=False))
    cfg = _vllm_config("auto")
    MistralLarge4ForCausalLM.verify_and_update_config(cfg)
    assert cfg.cache_config.cache_dtype == "fp8_ds_mla"
