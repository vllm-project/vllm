# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 4 config hook on XPU: latent KV cache dtype and unsupported
inputs (mocked platform, no device needed)."""

from types import SimpleNamespace

import pytest

import vllm.model_executor.models.config as model_config
from vllm.config.multimodal import MultiModalConfig
from vllm.model_executor.models.config import MistralLarge4ForCausalLM
from vllm.platforms import current_platform

if not current_platform.is_xpu():
    pytest.skip("XPU-only config hook", allow_module_level=True)


class _Platform:
    def __init__(self, xpu: bool):
        self._xpu = xpu

    def is_xpu(self) -> bool:
        return self._xpu

    def is_rocm(self) -> bool:
        return False


def _vllm_config(
    cache_dtype: str,
    fp8_kv_cache: bool = True,
    multimodal_config: MultiModalConfig | None = None,
    quantization: str | None = None,
    spec_method: str | None = None,
):
    return SimpleNamespace(
        attention_config=SimpleNamespace(sparse_mla_force_mqa=False),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, set_dcp_defaults=lambda **_: None
        ),
        cache_config=SimpleNamespace(cache_dtype=cache_dtype),
        model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(fp8_kv_cache=fp8_kv_cache),
            multimodal_config=multimodal_config,
            quantization=quantization,
        ),
        speculative_config=(
            None if spec_method is None else SimpleNamespace(method=spec_method)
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


def test_xpu_rejects_image_inputs(monkeypatch):
    monkeypatch.setattr(model_config, "current_platform", _Platform(xpu=True))
    with pytest.raises(ValueError, match="image inputs"):
        MistralLarge4ForCausalLM.verify_and_update_config(
            _vllm_config("auto", multimodal_config=MultiModalConfig())
        )


@pytest.mark.parametrize(
    "mm_config",
    [
        MultiModalConfig(language_model_only=True),
        MultiModalConfig(limit_per_prompt={"image": 0}),
    ],
)
def test_xpu_accepts_text_only_multimodal_checkpoint(monkeypatch, mm_config):
    monkeypatch.setattr(model_config, "current_platform", _Platform(xpu=True))
    MistralLarge4ForCausalLM.verify_and_update_config(
        _vllm_config("auto", multimodal_config=mm_config)
    )


@pytest.mark.parametrize(
    "quantization,rejected",
    [("compressed-tensors", True), ("modelopt_mixed", False), ("fp8", False)],
)
def test_xpu_dspark_rejects_quantized_draft_checkpoint(
    monkeypatch, quantization: str, rejected: bool
):
    monkeypatch.setattr(model_config, "current_platform", _Platform(xpu=True))
    cfg = _vllm_config("auto", quantization=quantization, spec_method="dspark")
    if rejected:
        with pytest.raises(ValueError, match="compressed-tensors"):
            MistralLarge4ForCausalLM.verify_and_update_config(cfg)
    else:
        MistralLarge4ForCausalLM.verify_and_update_config(cfg)
