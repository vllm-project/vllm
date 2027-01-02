# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The draft must honour `attention_backend` from --speculative-config.

`init_attn_backend` reads the backend off each constructed layer, so these
assert on the config each draft loader hands to `get_model`.
"""

from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm.config import (
    AttentionConfig,
    CacheConfig,
    LoadConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.selector import get_attn_backend
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils
from vllm.v1.worker.gpu.spec_decode.gemma4 import speculator as gemma4_speculator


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
    attention_backend: str | AttentionBackendEnum | None = None
    moe_backend: str | None = None
    kv_cache_dtype: str | None = None
    draft_enable_eplb: bool = True
    resolved_draft_num_redundant_experts: int | None = None
    draft_model_config: object = None
    draft_load_config: object = None

    apply_draft_overrides = SpeculativeConfig.apply_draft_overrides
    apply_draft_eplb_overrides = SpeculativeConfig.apply_draft_eplb_overrides


@dataclass(slots=True)
class _EPLBConfig:
    initial_placement: str | None = None


@dataclass(slots=True)
class _ParallelConfig:
    eplb_config: _EPLBConfig = field(default_factory=_EPLBConfig)


@dataclass(slots=True)
class _VllmConfig:
    attention_config: _AttentionConfig
    kernel_config: _KernelConfig
    cache_config: _CacheConfig
    speculative_config: _SpeculativeConfig
    load_config: LoadConfig = field(default_factory=LoadConfig)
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


def _load_eagle(cfg):
    eagle_utils.load_eagle_model(object(), cfg)


def _load_gemma4(cfg):
    speculator = object.__new__(gemma4_speculator.Gemma4Speculator)
    speculator.vllm_config = cfg
    speculator.speculative_config = cfg.speculative_config
    speculator.load_draft_model(object(), set())


_LOADERS = {
    "eagle": (eagle_utils, _load_eagle),
    "gemma4": (gemma4_speculator, _load_gemma4),
}


def _capture_draft_config(drafter, cfg):
    def _fake_get_model(*, vllm_config, model_config, load_config=None):
        raise _Captured(vllm_config)

    module, load = _LOADERS[drafter]
    with (
        patch.object(module, "get_model", _fake_get_model),
        pytest.raises(_Captured) as exc,
    ):
        load(cfg)
    return exc.value.vllm_config


@pytest.mark.parametrize("drafter", _LOADERS)
def test_draft_attention_backend_overrides_the_target(drafter):
    used = _capture_draft_config(drafter, _config("FLASHINFER", "TRITON_ATTN"))
    assert used.attention_config.backend == "TRITON_ATTN"


@pytest.mark.parametrize("drafter", _LOADERS)
def test_unset_leaves_the_target_backend_in_place(drafter):
    """Clearing it lets the draft autoselect a KV layout the target lacks."""
    cfg = _config("FLEX_ATTENTION", None)
    used = _capture_draft_config(drafter, cfg)
    assert used is cfg
    assert used.attention_config.backend == "FLEX_ATTENTION"


@pytest.mark.parametrize("drafter", _LOADERS)
def test_override_does_not_mutate_the_target_config(drafter):
    cfg = _config("FLASHINFER", "TRITON_ATTN")
    _capture_draft_config(drafter, cfg)
    assert cfg.attention_config.backend == "FLASHINFER"


def test_draft_drops_target_per_layer_kv_cache_dtypes():
    cfg = _config("FLASHMLA_SPARSE", None)
    cfg.cache_config.kv_cache_dtype_per_layer = {"fp8_ds_mla": "0"}
    used = _capture_draft_config("eagle", cfg)
    assert used.cache_config.kv_cache_dtype_per_layer == {}
    assert cfg.cache_config.kv_cache_dtype_per_layer == {"fp8_ds_mla": "0"}


def test_gemma4_draft_keeps_the_target_kv_cache_dtype():
    """Its layers read the target's KV cache, so only their kernels can differ."""
    cfg = _config("FLASHINFER", "TRITON_ATTN")
    cfg.speculative_config.kv_cache_dtype = "fp8"
    used = _capture_draft_config("gemma4", cfg)
    assert used.attention_config.backend == "TRITON_ATTN"
    assert used.cache_config is cfg.cache_config


def test_gemma4_draft_attn_builders_keep_the_target_cache_config():
    """A separate draft kv_cache_dtype must not reach builders that read the
    target's KV cache, and the resolved layout has to survive."""
    cfg = _config("FLASHINFER", "TRITON_ATTN")
    cfg.cache_config = CacheConfig()
    cfg.cache_config.kv_cache_layout = "HND"
    cfg.speculative_config.kv_cache_dtype = "fp8"
    speculator = object.__new__(gemma4_speculator.Gemma4Speculator)
    speculator.vllm_config = cfg
    speculator.speculative_config = cfg.speculative_config

    used = speculator.attn_vllm_config

    assert used.attention_config.backend == "TRITON_ATTN"
    assert used.cache_config is cfg.cache_config
    assert used.cache_config.kv_cache_layout == "HND"
    assert cfg.attention_config.backend == "FLASHINFER"


def test_gemma4_draft_backend_replaces_the_target_per_kind_map():
    """A per-kind entry outranks `backend`, so the draft drops the target's map
    without touching the dict it shares with the target."""
    cfg = _config("FLASHINFER", "TRITON_ATTN")
    cfg.attention_config.backend_per_kind = {"sliding_window": "FLASHINFER"}
    speculator = object.__new__(gemma4_speculator.Gemma4Speculator)
    speculator.vllm_config = cfg
    speculator.speculative_config = cfg.speculative_config

    for used in (_capture_draft_config("gemma4", cfg), speculator.attn_vllm_config):
        assert used.attention_config.backend == "TRITON_ATTN"
        assert used.attention_config.backend_per_kind == {}
    assert cfg.attention_config.backend_per_kind == {"sliding_window": "FLASHINFER"}


def _selected_backends(vllm_config) -> dict[bool, AttentionBackendEnum | None]:
    """The backend the selector requests for full (False) and sliding (True)
    layers under `vllm_config`."""
    selected = {}

    def record(backend, attn_selector_config, num_heads=None, **kwargs):
        selected[attn_selector_config.has_sliding_window] = backend
        return object

    with (
        set_current_vllm_config(vllm_config),
        patch("vllm.v1.attention.selector._cached_get_attn_backend", record),
    ):
        for has_sliding_window in (False, True):
            get_attn_backend(
                256, torch.bfloat16, None, has_sliding_window=has_sliding_window
            )
    return selected


@pytest.mark.parametrize("kind", ["sliding_window", "full_attention"])
def test_gemma4_draft_backend_wins_over_the_target_per_kind_backend(kind):
    """Gemma 4 MTP has sliding-window and full-attention layers; neither may
    stay on a backend the target pinned for its own layers of that kind."""
    cfg = VllmConfig(
        attention_config=AttentionConfig(
            backend_per_kind={kind: AttentionBackendEnum.FLASHINFER}
        )
    )
    speculator = object.__new__(gemma4_speculator.Gemma4Speculator)
    speculator.vllm_config = cfg
    speculator.speculative_config = _SpeculativeConfig(
        attention_backend=AttentionBackendEnum.TRITON_ATTN
    )

    assert set(_selected_backends(speculator.attn_vllm_config).values()) == {
        AttentionBackendEnum.TRITON_ATTN
    }
    # The target still selects per kind.
    assert AttentionBackendEnum.FLASHINFER in _selected_backends(cfg).values()


def test_gemma4_draft_without_a_backend_follows_the_target_per_kind_map():
    cfg = VllmConfig(
        attention_config=AttentionConfig(
            backend_per_kind={"sliding_window": AttentionBackendEnum.FLASHINFER}
        )
    )
    speculator = object.__new__(gemma4_speculator.Gemma4Speculator)
    speculator.vllm_config = cfg
    speculator.speculative_config = _SpeculativeConfig()

    assert _selected_backends(speculator.attn_vllm_config) == {
        False: None,
        True: AttentionBackendEnum.FLASHINFER,
    }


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
