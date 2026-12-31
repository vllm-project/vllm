# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The draft model must honour `moe_backend` from --speculative-config.

The draft is loaded with the target's VllmConfig, so without an explicit
override it inherits the target's --moe-backend. An MTP head on a quantized
target is typically unquantized, and quantized-only backends reject it, so the
server fails to start rather than falling back.
"""

from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm.config import LoadConfig, SpeculativeConfig
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dspark.config import dspark_draft_supports_eplb
from vllm.v1.worker.gpu.spec_decode.dspark.utils import load_dspark_model
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model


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
    draft_model_config: object = None
    draft_load_config: object = None
    draft_parallel_config: object = None

    apply_draft_overrides = SpeculativeConfig.apply_draft_overrides
    apply_draft_eplb_overrides = SpeculativeConfig.apply_draft_eplb_overrides


@dataclass(slots=True)
class _EPLBConfig:
    initial_placement: str | None = None
    num_redundant_experts: int = 16


@dataclass(slots=True)
class _ParallelConfig:
    all2all_backend: str = "allgather_reducescatter"
    pipeline_parallel_size: int = 1
    tensor_parallel_size: int = 1
    enable_eplb: bool = False
    enable_elastic_ep: bool = False
    eplb_config: _EPLBConfig = field(default_factory=_EPLBConfig)


@dataclass(slots=True)
class _AttentionConfig:
    backend: object = None
    use_non_causal: bool = False


@dataclass(slots=True)
class _VllmConfig:
    kernel_config: _KernelConfig
    cache_config: _CacheConfig
    speculative_config: _SpeculativeConfig
    load_config: LoadConfig = field(default_factory=LoadConfig)
    parallel_config: _ParallelConfig = field(default_factory=_ParallelConfig)
    attention_config: _AttentionConfig = field(default_factory=_AttentionConfig)
    model_config: object = None
    quant_config: object = None


def _config(target_moe: str, draft_moe: str | None) -> _VllmConfig:
    return _VllmConfig(
        kernel_config=_KernelConfig(moe_backend=target_moe),
        cache_config=_CacheConfig(),
        speculative_config=_SpeculativeConfig(moe_backend=draft_moe),
    )


class _Captured(Exception):
    """Stops load_eagle_model once we hold the config it would have used."""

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


def test_draft_moe_backend_overrides_the_target():
    """A draft moe_backend must reach the draft's kernel config."""
    used = _capture_draft_config(_config("flashinfer_b12x", "flashinfer_cutlass"))
    assert used.kernel_config.moe_backend == "flashinfer_cutlass"


def test_draft_inherits_target_when_no_override():
    """No override means the draft still inherits the target, as before."""
    used = _capture_draft_config(_config("flashinfer_b12x", None))
    assert used.kernel_config.moe_backend == "flashinfer_b12x"


def test_override_does_not_mutate_the_target_config():
    """The target must keep its own backend after the draft is built."""
    cfg = _config("flashinfer_b12x", "flashinfer_cutlass")
    _capture_draft_config(cfg)
    assert cfg.kernel_config.moe_backend == "flashinfer_b12x"


@pytest.mark.parametrize(
    ("on_gfx942", "requested", "draft_experts", "draft_topk", "expected", "draft_eplb"),
    [
        # Smaller DeepSeek-V4.1 DSpark geometry on gfx942 falls back to auto
        # MoE and disables draft EPLB while keeping target MegaMoE + EPLB.
        (True, None, 128, 3, "auto", False),
        # Explicit speculative_config.moe_backend takes precedence.
        (True, "aiter_triton_mxfp4_bf16", 128, 3, "aiter_triton_mxfp4_bf16", False),
        # Matching target geometry keeps MegaMoE and draft EPLB on gfx942.
        (True, None, 384, 6, "aiter_mega_moe", True),
        # gfx950 MegaMoEV2 supports the smaller DSpark geometry + draft EPLB.
        (False, None, 128, 3, "aiter_mega_moe", True),
    ],
)
def test_dspark_gfx942_moe_backend_and_eplb_resolution(
    monkeypatch,
    on_gfx942,
    requested,
    draft_experts,
    draft_topk,
    expected,
    draft_eplb,
):
    monkeypatch.setattr(current_platform, "is_rocm", lambda: True)
    monkeypatch.setattr(
        current_platform,
        "is_device_capability",
        lambda cap, device_id=0: cap == ((9, 4) if on_gfx942 else (9, 5)),
    )
    hf_config = SimpleNamespace(
        model_type="deepseek_v41",
        num_hidden_layers=1,
        n_routed_experts=384,
        num_experts_per_tok=6,
        dspark_n_routed_experts=draft_experts,
        dspark_num_experts_per_tok=draft_topk,
    )
    draft_model_config = SimpleNamespace(hf_config=hf_config)
    spec = _SpeculativeConfig(
        moe_backend=requested,
        draft_enable_eplb=True,
        draft_model_config=draft_model_config,
        draft_parallel_config=SimpleNamespace(tensor_parallel_size=1),
    )
    cfg = _VllmConfig(
        kernel_config=_KernelConfig(moe_backend="aiter_mega_moe"),
        cache_config=_CacheConfig(),
        speculative_config=spec,
        parallel_config=_ParallelConfig(enable_eplb=True),
        model_config=SimpleNamespace(hf_config=hf_config),
    )

    def _fake_get_model(*, vllm_config, model_config):
        raise _Captured(vllm_config)

    with (
        patch("vllm.model_executor.model_loader.get_model", _fake_get_model),
        patch(
            "vllm.model_executor.models.utils.get_draft_quant_config",
            lambda _: None,
        ),
        pytest.raises(_Captured) as exc,
    ):
        load_dspark_model(object(), cfg)

    used = exc.value.vllm_config
    assert used.kernel_config.moe_backend == expected
    assert cfg.kernel_config.moe_backend == "aiter_mega_moe"
    assert dspark_draft_supports_eplb(draft_model_config) is draft_eplb
    assert used.parallel_config.enable_eplb is draft_eplb
    assert used.parallel_config.eplb_config.num_redundant_experts == (
        16 if draft_eplb else 0
    )
    assert cfg.parallel_config.enable_eplb is True
