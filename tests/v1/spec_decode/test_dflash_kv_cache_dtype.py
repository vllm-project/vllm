# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prevent target NVFP4 KV cache dtypes from leaking into DFlash drafters.

When a target model runs with ``--kv-cache-dtype nvfp4`` (or ``nvfp4_4over6``)
and ``speculative_config.kv_cache_dtype`` is unset, DFlash/DFlash2 drafters
must fall back to ``"auto"`` (draft model dtype) in both ``load_dflash_model``
and ``DFlashSpeculator.attn_vllm_config`` so non-NVFP4 backends
(FlashAttention, TritonAttention) and non-causal attention paths do not crash.
"""

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch

from vllm.config import CacheConfig, LoadConfig, SpeculativeConfig
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dflash.utils import (
    _draft_cache_config,
    load_dflash_model,
)
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model

pytestmark = pytest.mark.cpu_test


@dataclass(slots=True)
class _AttentionConfig:
    backend: str | None = None
    use_non_causal: bool = False


@dataclass(slots=True)
class _KernelConfig:
    moe_backend: str | None = None


@dataclass(slots=True)
class _SpeculativeConfig:
    method: str = "dflash"
    attention_backend: str | None = None
    moe_backend: str | None = None
    kv_cache_dtype: str | None = None
    draft_tensor_parallel_size: int | None = None
    draft_enable_eplb: bool = True
    resolved_draft_num_redundant_experts: int | None = None
    draft_model_config: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(
            use_mla=False,
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(
                num_hidden_layers=5,
                is_causal=True,
                layer_types=["sliding_attention"] * 5,
            ),
        )
    )
    draft_load_config: object = None

    apply_draft_overrides = SpeculativeConfig.apply_draft_overrides
    apply_draft_eplb_overrides = SpeculativeConfig.apply_draft_eplb_overrides
    resolve_kv_cache_dtype = SpeculativeConfig.resolve_kv_cache_dtype


@dataclass(slots=True)
class _EPLBConfig:
    initial_placement: str | None = None


@dataclass(slots=True)
class _ParallelConfig:
    tensor_parallel_size: int = 1
    eplb_config: _EPLBConfig = field(default_factory=_EPLBConfig)


@dataclass(slots=True)
class _VllmConfig:
    attention_config: _AttentionConfig
    kernel_config: _KernelConfig
    cache_config: Any
    speculative_config: _SpeculativeConfig
    load_config: LoadConfig = field(default_factory=LoadConfig)
    parallel_config: _ParallelConfig = field(default_factory=_ParallelConfig)
    model_config: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(dtype=torch.bfloat16)
    )


class _Captured(Exception):
    def __init__(self, vllm_config):
        self.vllm_config = vllm_config


def _make_config(
    target_dtype: str,
    draft_dtype: str | None = None,
    *,
    method: str = "dflash",
    kv_cache_layout: str | None = None,
    target_model_dtype: torch.dtype = torch.bfloat16,
    draft_model_dtype: torch.dtype = torch.bfloat16,
) -> _VllmConfig:
    cache_config = CacheConfig(cache_dtype=target_dtype)
    if kv_cache_layout is not None:
        cache_config.kv_cache_layout = kv_cache_layout
    spec_config = _SpeculativeConfig(
        method=method,
        kv_cache_dtype=draft_dtype,
    )
    spec_config.draft_model_config.dtype = draft_model_dtype
    return _VllmConfig(
        attention_config=_AttentionConfig(),
        kernel_config=_KernelConfig(),
        cache_config=cache_config,
        speculative_config=spec_config,
        model_config=SimpleNamespace(dtype=target_model_dtype),
    )


def _capture_dflash_load_config(cfg: _VllmConfig):
    def _fake_get_model(*, vllm_config, model_config):
        raise _Captured(vllm_config)

    with (
        patch("vllm.v1.worker.gpu.spec_decode.dflash.utils.get_model", _fake_get_model),
        pytest.raises(_Captured) as exc,
    ):
        load_dflash_model(object(), cfg)
    return exc.value.vllm_config


def _make_dflash_speculator(cfg: _VllmConfig) -> DFlashSpeculator:
    speculator = object.__new__(DFlashSpeculator)
    speculator.vllm_config = cfg
    speculator.speculative_config = cfg.speculative_config
    speculator.requires_non_causal = False
    speculator.dtype = cfg.speculative_config.draft_model_config.dtype
    return speculator


@pytest.mark.parametrize("target_dtype", ["nvfp4", "nvfp4_4over6"])
def test_dflash_drops_inherited_nvfp4_kv_cache_dtype(target_dtype):
    cfg = _make_config(target_dtype, draft_dtype=None, kv_cache_layout="HND")

    loaded = _capture_dflash_load_config(cfg)
    assert loaded.cache_config is not cfg.cache_config
    assert loaded.cache_config.cache_dtype == "auto"
    assert loaded.cache_config.kv_cache_layout == "HND"
    assert not loaded.cache_config.user_specified_block_size
    assert cfg.cache_config.cache_dtype == target_dtype
    assert cfg.cache_config.kv_cache_layout == "HND"

    attn_cfg = _make_dflash_speculator(cfg).attn_vllm_config
    assert attn_cfg.cache_config is not cfg.cache_config
    assert attn_cfg.cache_config.cache_dtype == "auto"
    assert attn_cfg.cache_config.kv_cache_layout == "HND"
    assert not attn_cfg.cache_config.user_specified_block_size
    assert cfg.cache_config.cache_dtype == target_dtype


@pytest.mark.parametrize("draft_dtype", ["auto", "bfloat16", "float16", "fp8", "nvfp4"])
def test_dflash_explicit_kv_cache_dtype_override_wins(draft_dtype):
    cfg = _make_config("nvfp4", draft_dtype=draft_dtype, kv_cache_layout="HND")

    loaded = _capture_dflash_load_config(cfg)
    assert loaded.cache_config.cache_dtype == draft_dtype
    assert loaded.cache_config.kv_cache_layout == "HND"
    assert not loaded.cache_config.user_specified_block_size
    if draft_dtype != "nvfp4":
        assert loaded.cache_config is not cfg.cache_config
    else:
        assert loaded.cache_config is cfg.cache_config
    assert cfg.cache_config.cache_dtype == "nvfp4"
    assert cfg.cache_config.kv_cache_layout == "HND"

    attn_cfg = _make_dflash_speculator(cfg).attn_vllm_config
    assert attn_cfg.cache_config.cache_dtype == draft_dtype
    assert attn_cfg.cache_config.kv_cache_layout == "HND"
    assert not attn_cfg.cache_config.user_specified_block_size
    assert cfg.cache_config.cache_dtype == "nvfp4"


@pytest.mark.parametrize(
    ("target_dtype", "draft_dtype"),
    [
        ("nvfp4", None),
        ("nvfp4_4over6", None),
        ("auto", "fp8"),
        ("bfloat16", "fp8"),
        ("fp8", "bfloat16"),
    ],
)
def test_draft_cache_config_preserves_resolved_layout_and_init_false_fields(
    target_dtype, draft_dtype
):
    cfg = _make_config(target_dtype, draft_dtype=draft_dtype, kv_cache_layout="HND")
    expected_dtype = "auto" if draft_dtype is None else draft_dtype

    draft_cache = _draft_cache_config(cfg)
    assert draft_cache is not cfg.cache_config
    assert draft_cache.cache_dtype == expected_dtype
    assert draft_cache.kv_cache_layout == "HND"
    assert not draft_cache.user_specified_block_size
    assert cfg.cache_config.cache_dtype == target_dtype
    assert cfg.cache_config.kv_cache_layout == "HND"


@pytest.mark.parametrize(
    "target_dtype",
    ["auto", "bfloat16", "float16", "fp8", "fp8_e4m3", "fp8_e5m2"],
)
def test_dflash_inherits_compatible_target_kv_cache_dtype(target_dtype):
    cfg = _make_config(target_dtype, draft_dtype=None, kv_cache_layout="HND")

    loaded = _capture_dflash_load_config(cfg)
    assert loaded.cache_config is cfg.cache_config
    assert loaded.cache_config.cache_dtype == target_dtype

    attn_cfg = _make_dflash_speculator(cfg).attn_vllm_config
    assert attn_cfg.cache_config.cache_dtype == target_dtype
    assert attn_cfg.cache_config.kv_cache_layout == "HND"


def test_non_dflash_speculator_unaffected_by_nvfp4_guard():
    cfg = _make_config("nvfp4", draft_dtype=None, method="eagle3")
    assert cfg.speculative_config.resolve_kv_cache_dtype("nvfp4") == "nvfp4"

    def _fake_get_model(*, vllm_config, model_config):
        raise _Captured(vllm_config)

    with (
        patch("vllm.v1.worker.gpu.spec_decode.eagle.utils.get_model", _fake_get_model),
        pytest.raises(_Captured) as exc,
    ):
        load_eagle_model(object(), cfg)

    assert exc.value.vllm_config.cache_config.cache_dtype == "nvfp4"

    # Subclasses like DSparkSpeculator inherit DFlashSpeculator.attn_vllm_config
    # with a non-"dflash" method and must keep inheriting target NVFP4.
    dspark_cfg = _make_config("nvfp4", draft_dtype=None, method="dspark")
    assert dspark_cfg.speculative_config.resolve_kv_cache_dtype("nvfp4") == "nvfp4"
    attn_cfg = _make_dflash_speculator(dspark_cfg).attn_vllm_config
    assert attn_cfg.cache_config is dspark_cfg.cache_config
    assert attn_cfg.cache_config.cache_dtype == "nvfp4"


def test_dflash_resolved_dtype_accepted_by_non_nvfp4_backends():
    cfg = _make_config("nvfp4", draft_dtype=None)
    resolved = _capture_dflash_load_config(cfg).cache_config.cache_dtype

    assert not FlashAttentionBackend.supports_kv_cache_dtype("nvfp4")
    assert not TritonAttentionBackend.supports_kv_cache_dtype("nvfp4")
    assert FlashAttentionBackend.supports_kv_cache_dtype(resolved)
    assert TritonAttentionBackend.supports_kv_cache_dtype(resolved)


def test_dflash_minimal_cache_config_without_cache_dtype():
    cfg = _VllmConfig(
        attention_config=_AttentionConfig(),
        kernel_config=_KernelConfig(),
        cache_config=SimpleNamespace(),
        speculative_config=_SpeculativeConfig(kv_cache_dtype=None),
    )

    assert cfg.speculative_config.resolve_kv_cache_dtype(None) is None
    loaded = _capture_dflash_load_config(cfg)
    assert loaded.cache_config is cfg.cache_config


def test_dflash_nvfp4_fallback_preserves_bf16_draft_dtype_with_fp16_target():
    cfg = _make_config(
        "nvfp4",
        draft_dtype=None,
        kv_cache_layout="HND",
        target_model_dtype=torch.float16,
        draft_model_dtype=torch.bfloat16,
    )

    loaded = _capture_dflash_load_config(cfg)
    assert loaded.cache_config.cache_dtype == "auto"
    assert loaded.cache_config.kv_cache_layout == "HND"
    assert loaded.model_config.dtype == torch.bfloat16
    assert cfg.cache_config.cache_dtype == "nvfp4"
    assert cfg.model_config.dtype == torch.float16

    attn_cfg = _make_dflash_speculator(cfg).attn_vllm_config
    assert attn_cfg.cache_config.cache_dtype == "auto"
    assert attn_cfg.cache_config.kv_cache_layout == "HND"
    assert attn_cfg.model_config.dtype == torch.bfloat16
    assert cfg.cache_config.cache_dtype == "nvfp4"
    assert cfg.model_config.dtype == torch.float16
