# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The draft must honour `attention_backend` from --speculative-config.

`init_attn_backend` reads the backend off each constructed layer, so these
assert on the config `load_eagle_model` hands to `get_model`.
"""

from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.config import CacheConfig, LoadConfig, SpeculativeConfig
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.dflash.utils import load_dflash_model
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model
from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import (
    StandaloneARSpeculator,
)


@dataclass(slots=True)
class _AttentionConfig:
    backend: str | None = None
    use_non_causal: bool = False
    backend_per_kind: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class _KernelConfig:
    moe_backend: str | None = None


@dataclass(slots=True)
class _CacheConfig:
    cache_dtype: str = "auto"
    kv_cache_dtype_per_layer: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class _SpeculativeConfig:
    attention_backend: str | None = None
    moe_backend: str | None = None
    kv_cache_dtype: str | None = None
    draft_enable_eplb: bool = True
    resolved_draft_num_redundant_experts: int | None = None
    draft_tensor_parallel_size: int | None = None
    draft_model_config: object = None
    draft_load_config: object = None
    draft_parallel_config: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(tensor_parallel_size=1)
    )

    apply_draft_overrides = SpeculativeConfig.apply_draft_overrides
    apply_draft_eplb_overrides = SpeculativeConfig.apply_draft_eplb_overrides


@dataclass(slots=True)
class _EPLBConfig:
    initial_placement: str | None = None
    num_redundant_experts: int = 0


@dataclass(slots=True)
class _ParallelConfig:
    eplb_config: _EPLBConfig = field(default_factory=_EPLBConfig)
    enable_eplb: bool = False
    pipeline_parallel_size: int = 1
    tensor_parallel_size: int = 1
    enable_elastic_ep: bool = False


@dataclass(slots=True)
class _VllmConfig:
    attention_config: _AttentionConfig
    kernel_config: _KernelConfig
    cache_config: _CacheConfig
    speculative_config: _SpeculativeConfig
    load_config: LoadConfig = field(default_factory=LoadConfig)
    quant_config: object = None
    parallel_config: _ParallelConfig = field(default_factory=_ParallelConfig)
    model_config: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(dtype=torch.bfloat16)
    )


def _config(target_backend: str, draft_backend: str | None) -> _VllmConfig:
    return _VllmConfig(
        attention_config=_AttentionConfig(backend=target_backend),
        kernel_config=_KernelConfig(),
        cache_config=_CacheConfig(),
        speculative_config=_SpeculativeConfig(attention_backend=draft_backend),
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


def test_draft_attention_backend_overrides_the_target():
    used = _capture_draft_config(_config("FLASHINFER", "TRITON_ATTN"))
    assert used.attention_config.backend == "TRITON_ATTN"


def test_unset_leaves_the_target_backend_in_place():
    """Clearing it lets the draft autoselect a KV layout the target lacks."""
    cfg = _config("FLEX_ATTENTION", None)
    used = _capture_draft_config(cfg)
    assert used is cfg
    assert used.attention_config.backend == "FLEX_ATTENTION"


def test_override_does_not_mutate_the_target_config():
    cfg = _config("FLASHINFER", "TRITON_ATTN")
    _capture_draft_config(cfg)
    assert cfg.attention_config.backend == "FLASHINFER"


def test_draft_drops_target_per_layer_kv_cache_dtypes():
    cfg = _config("FLASHMLA_SPARSE", None)
    cfg.cache_config.kv_cache_dtype_per_layer = {"fp8_ds_mla": "0"}
    used = _capture_draft_config(cfg)
    assert used.cache_config.kv_cache_dtype_per_layer == {}
    assert cfg.cache_config.kv_cache_dtype_per_layer == {"fp8_ds_mla": "0"}


def test_draft_attn_builders_get_overrides_and_keep_resolved_cache_state():
    """The draft's metadata builders read the same kernel overrides as its
    layers, without losing state the engine core resolved on the target, e.g.
    an fp8 draft next to an NVFP4 target with a resolved KV cache layout."""
    cache_config = CacheConfig(cache_dtype="nvfp4")
    cache_config.kv_cache_layout = "HND"
    cfg = _VllmConfig(
        attention_config=_AttentionConfig(backend="FLASHINFER"),
        kernel_config=_KernelConfig(),
        cache_config=cache_config,
        speculative_config=_SpeculativeConfig(
            attention_backend="TRITON_ATTN", kv_cache_dtype="fp8"
        ),
    )
    speculator = object.__new__(DFlashSpeculator)
    speculator.vllm_config = cfg
    speculator.speculative_config = cfg.speculative_config
    speculator.requires_non_causal = True
    speculator.dtype = torch.bfloat16

    used = speculator.attn_vllm_config

    assert used.attention_config.backend == "TRITON_ATTN"
    assert used.attention_config.use_non_causal
    assert used.cache_config.cache_dtype == "fp8"
    assert used.cache_config.kv_cache_layout == "HND"
    assert cfg.attention_config.backend == "FLASHINFER"
    assert cfg.cache_config.cache_dtype == "nvfp4"


def test_draft_attention_backend_clears_inherited_backend_per_kind():
    """An explicit draft attention_backend must not be shadowed by the target's
    backend_per_kind map (which takes precedence in attention selection)."""
    per_kind = {"full_attention": "B12X", "sliding_window": "B12X"}
    cfg = _VllmConfig(
        attention_config=_AttentionConfig(
            backend="FLASHINFER", backend_per_kind=dict(per_kind)
        ),
        kernel_config=_KernelConfig(),
        cache_config=_CacheConfig(),
        speculative_config=_SpeculativeConfig(attention_backend="FLASH_ATTN"),
    )
    used = _capture_draft_config(cfg)
    assert used.attention_config.backend == "FLASH_ATTN"
    assert used.attention_config.backend_per_kind == {}
    assert cfg.attention_config.backend_per_kind == per_kind


def test_unset_preserves_inherited_backend_per_kind():
    per_kind = {"full_attention": "B12X", "sliding_window": "FLASH_ATTN"}
    cfg = _VllmConfig(
        attention_config=_AttentionConfig(
            backend=None, backend_per_kind=dict(per_kind)
        ),
        kernel_config=_KernelConfig(),
        cache_config=_CacheConfig(),
        speculative_config=_SpeculativeConfig(attention_backend=None),
    )
    used = _capture_draft_config(cfg)
    assert used.attention_config.backend_per_kind == per_kind


def test_dflash_loader_and_attn_builders_clear_backend_per_kind():
    per_kind = {"full_attention": "B12X", "sliding_window": "B12X"}
    draft_mc = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_config=SimpleNamespace(is_causal=False, num_hidden_layers=2),
    )
    cfg = _VllmConfig(
        attention_config=_AttentionConfig(
            backend=None, backend_per_kind=dict(per_kind)
        ),
        kernel_config=_KernelConfig(),
        cache_config=_CacheConfig(),
        speculative_config=_SpeculativeConfig(
            attention_backend="FLASH_ATTN",
            draft_model_config=draft_mc,
        ),
    )

    speculator = object.__new__(DFlashSpeculator)
    speculator.vllm_config = cfg
    speculator.speculative_config = cfg.speculative_config
    speculator.requires_non_causal = True
    speculator.dtype = torch.bfloat16

    builder_cfg = speculator.attn_vllm_config
    assert builder_cfg.attention_config.backend == "FLASH_ATTN"
    assert builder_cfg.attention_config.backend_per_kind == {}

    def _fake_get_model(*, vllm_config, model_config):
        raise _Captured(vllm_config)

    with (
        patch("vllm.v1.worker.gpu.spec_decode.dflash.utils.get_model", _fake_get_model),
        pytest.raises(_Captured) as exc,
    ):
        load_dflash_model(object(), cfg)

    loader_cfg = exc.value.vllm_config
    assert loader_cfg.attention_config.backend == "FLASH_ATTN"
    assert loader_cfg.attention_config.backend_per_kind == {}
    assert cfg.attention_config.backend_per_kind == per_kind


def test_dspark_loader_clears_inherited_backend_per_kind():
    per_kind = {"full_attention": "B12X", "sliding_window": "B12X"}
    draft_mc = SimpleNamespace(
        dtype=torch.bfloat16,
        hf_config=SimpleNamespace(
            is_causal=False, num_hidden_layers=2, model_type="muse_spark"
        ),
    )
    cfg = _VllmConfig(
        attention_config=_AttentionConfig(
            backend=None, backend_per_kind=dict(per_kind)
        ),
        kernel_config=_KernelConfig(),
        cache_config=_CacheConfig(),
        speculative_config=_SpeculativeConfig(
            attention_backend="FLASH_ATTN",
            draft_model_config=draft_mc,
        ),
    )

    def _fake_get_model(*, vllm_config, model_config):
        raise _Captured(vllm_config)

    with (
        patch("vllm.model_executor.model_loader.get_model", _fake_get_model),
        patch(
            "vllm.model_executor.models.utils.get_draft_quant_config",
            return_value=None,
        ),
        pytest.raises(_Captured) as exc,
    ):
        load_dspark_model(object(), cfg)

    loader_cfg = exc.value.vllm_config
    assert loader_cfg.attention_config.backend == "FLASH_ATTN"
    assert loader_cfg.attention_config.backend_per_kind == {}
    assert cfg.attention_config.backend_per_kind == per_kind


def test_standalone_ar_attn_builders_clear_backend_per_kind():
    per_kind = {"full_attention": "B12X", "sliding_window": "B12X"}
    cfg = _VllmConfig(
        attention_config=_AttentionConfig(
            backend="FLASHINFER", backend_per_kind=dict(per_kind)
        ),
        kernel_config=_KernelConfig(),
        cache_config=_CacheConfig(),
        speculative_config=_SpeculativeConfig(
            attention_backend="FLASH_ATTN", kv_cache_dtype=None
        ),
    )

    speculator = object.__new__(StandaloneARSpeculator)
    speculator.vllm_config = cfg
    speculator.speculative_config = cfg.speculative_config

    builder_cfg = speculator.attn_vllm_config
    assert builder_cfg.attention_config.backend == "FLASH_ATTN"
    assert builder_cfg.attention_config.backend_per_kind == {}
    assert cfg.attention_config.backend == "FLASHINFER"
    assert cfg.attention_config.backend_per_kind == per_kind

    cfg_unset = _VllmConfig(
        attention_config=_AttentionConfig(
            backend=None, backend_per_kind=dict(per_kind)
        ),
        kernel_config=_KernelConfig(),
        cache_config=_CacheConfig(),
        speculative_config=_SpeculativeConfig(
            attention_backend=None, kv_cache_dtype=None
        ),
    )
    speculator_unset = object.__new__(StandaloneARSpeculator)
    speculator_unset.vllm_config = cfg_unset
    speculator_unset.speculative_config = cfg_unset.speculative_config
    assert (
        speculator_unset.attn_vllm_config.attention_config.backend_per_kind == per_kind
    )

    cfg_kv = _VllmConfig(
        attention_config=_AttentionConfig(
            backend="FLASHINFER", backend_per_kind=dict(per_kind)
        ),
        kernel_config=_KernelConfig(),
        cache_config=_CacheConfig(cache_dtype="auto"),
        speculative_config=_SpeculativeConfig(
            attention_backend="FLASH_ATTN", kv_cache_dtype="fp8"
        ),
    )
    draft_cfg = cfg_kv.speculative_config.apply_draft_overrides(cfg_kv)
    speculator_kv = object.__new__(StandaloneARSpeculator)
    speculator_kv.vllm_config = cfg_kv
    speculator_kv.speculative_config = cfg_kv.speculative_config
    speculator_kv._draft_vllm_config = draft_cfg
    assert speculator_kv.attn_vllm_config is draft_cfg
    assert draft_cfg.attention_config.backend == "FLASH_ATTN"
    assert draft_cfg.attention_config.backend_per_kind == {}
    assert draft_cfg.cache_config.cache_dtype == "fp8"
