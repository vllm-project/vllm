# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The draft must honour `attention_backend` from --speculative-config.

`init_attn_backend` reads the backend off each constructed layer, so these
assert on the config `load_eagle_model` hands to `get_model`.
"""

from unittest.mock import patch

import pytest

from tests.v1.spec_decode.utils import local_speculative_config
from vllm.config import AttentionConfig, CacheConfig, DeviceConfig, VllmConfig
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model


def _config(tmp_path, target_backend: str, draft_backend: str | None) -> VllmConfig:
    spec = local_speculative_config(tmp_path, "eagle3", attention_backend=draft_backend)
    return VllmConfig(
        model_config=spec.target_model_config,
        attention_config=AttentionConfig(backend=target_backend),
        device_config=DeviceConfig("cpu"),
        speculative_config=spec,
    )


class _Captured(Exception):
    def __init__(self, vllm_config):
        self.vllm_config = vllm_config


def _capture_draft_config(cfg):
    def _fake_get_model(*, vllm_config, model_config):
        raise _Captured(vllm_config)

    with (
        patch("vllm.v1.worker.gpu.spec_decode.eagle.utils.get_model", _fake_get_model),
        pytest.raises(_Captured) as exc,
    ):
        load_eagle_model(object(), cfg)
    return exc.value.vllm_config


def test_draft_attention_backend_overrides_the_target(tmp_path):
    used = _capture_draft_config(_config(tmp_path, "FLASHINFER", "TRITON_ATTN"))
    assert used.attention_config.backend is AttentionBackendEnum.TRITON_ATTN


def test_unset_leaves_the_target_backend_in_place(tmp_path):
    """Clearing it lets the draft autoselect a KV layout the target lacks."""
    cfg = _config(tmp_path, "FLEX_ATTENTION", None)
    used = _capture_draft_config(cfg)
    assert used is cfg
    assert used.attention_config.backend is AttentionBackendEnum.FLEX_ATTENTION


def test_override_does_not_mutate_the_target_config(tmp_path):
    cfg = _config(tmp_path, "FLASHINFER", "TRITON_ATTN")
    _capture_draft_config(cfg)
    assert cfg.attention_config.backend is AttentionBackendEnum.FLASHINFER


def test_draft_attn_builders_get_overrides_and_keep_resolved_cache_state(tmp_path):
    """The draft's metadata builders read the same kernel overrides as its
    layers, without losing state the engine core resolved on the target, e.g.
    an fp8 draft next to an NVFP4 target with a resolved KV cache layout."""
    spec = local_speculative_config(
        tmp_path,
        "dflash",
        draft_architecture="DFlashDraftModel",
        attention_backend="TRITON_ATTN",
        kv_cache_dtype="fp8",
    )
    cfg = VllmConfig(
        attention_config=AttentionConfig(backend="FLASHINFER"),
        cache_config=CacheConfig(cache_dtype="nvfp4"),
        device_config=DeviceConfig("cpu"),
        speculative_config=spec,
    )
    cfg.cache_config.kv_cache_layout = "HND"
    speculator = object.__new__(DFlashSpeculator)
    speculator.vllm_config = cfg
    speculator.speculative_config = cfg.speculative_config
    speculator.requires_non_causal = True

    used = speculator.attn_vllm_config

    assert used.attention_config.backend is AttentionBackendEnum.TRITON_ATTN
    assert used.attention_config.use_non_causal
    assert used.cache_config.cache_dtype == "fp8"
    assert used.cache_config.kv_cache_layout == "HND"
    assert cfg.attention_config.backend is AttentionBackendEnum.FLASHINFER
    assert cfg.cache_config.cache_dtype == "nvfp4"
