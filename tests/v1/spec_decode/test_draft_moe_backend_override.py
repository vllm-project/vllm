# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The draft model must honour `moe_backend` from --speculative-config.

The draft is loaded with the target's VllmConfig, so without an explicit
override it inherits the target's --moe-backend. An MTP head on a quantized
target is typically unquantized, and quantized-only backends reject it, so the
server fails to start rather than falling back.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from unittest.mock import patch

import pytest

from vllm.config import (
    DeviceConfig,
    EPLBConfig,
    LoadConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
)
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

    apply_draft_overrides = SpeculativeConfig.apply_draft_overrides
    apply_draft_eplb_overrides = SpeculativeConfig.apply_draft_eplb_overrides


@dataclass(slots=True)
class _EPLBConfig:
    initial_placement: str | None = None


@dataclass(slots=True)
class _ParallelConfig:
    all2all_backend: str = "allgather_reducescatter"
    eplb_config: _EPLBConfig = field(default_factory=_EPLBConfig)


@dataclass(slots=True)
class _VllmConfig:
    kernel_config: _KernelConfig
    cache_config: _CacheConfig
    speculative_config: _SpeculativeConfig
    load_config: LoadConfig = field(default_factory=LoadConfig)
    parallel_config: _ParallelConfig = field(default_factory=_ParallelConfig)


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


def _write_moe_model_config(path: Path, num_experts: int) -> ModelConfig:
    from transformers import DeepseekV2Config

    path.mkdir(parents=True, exist_ok=True)
    hf_config = DeepseekV2Config(
        architectures=["DeepseekV2ForCausalLM"],
        n_routed_experts=num_experts,
        num_experts_per_tok=2,
        n_shared_experts=1,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=128,
        max_position_embeddings=2048,
    )
    (path / "config.json").write_text(json.dumps(hf_config.to_dict()), encoding="utf-8")
    return ModelConfig(model=str(path), tokenizer_mode="skip", max_model_len=2048)


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize(
    ("target_load_format", "draft_load_format", "expected_is_draft"),
    [
        pytest.param("auto", "safetensors", None, id="explicit-draft-load-config"),
        pytest.param("ipc_cache", None, True, id="ipc-cache-draft-load-config"),
    ],
)
def test_load_eagle_model_preserves_heterogeneous_draft_eplb_with_draft_load_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    target_load_format: str,
    draft_load_format: str | None,
    expected_is_draft: bool | None,
):
    """Applying a draft LoadConfig must not revalidate draft EPLB counts
    against the target model's expert count."""
    from vllm.platforms import current_platform

    monkeypatch.setattr(current_platform, "supports_eplb", lambda: True)
    target_model_config = _write_moe_model_config(tmp_path / "target", num_experts=4)
    draft_model_config = _write_moe_model_config(tmp_path / "draft", num_experts=6)
    target_parallel_config = ParallelConfig(
        tensor_parallel_size=4,
        enable_expert_parallel=True,
        enable_eplb=True,
        eplb_config=EPLBConfig(num_redundant_experts=0),
        distributed_executor_backend="mp",
    )
    target_model_config.verify_with_parallel_config(target_parallel_config)

    draft_load_config = (
        LoadConfig(load_format=draft_load_format)
        if draft_load_format is not None
        else None
    )
    speculative_config = SpeculativeConfig(
        method="eagle3",
        model=draft_model_config.model,
        num_speculative_tokens=1,
        target_model_config=target_model_config,
        target_parallel_config=target_parallel_config,
        draft_load_config=draft_load_config,
    )
    target_vllm_config = VllmConfig(
        model_config=target_model_config,
        parallel_config=target_parallel_config,
        load_config=LoadConfig(load_format=target_load_format),
        device_config=DeviceConfig(device="cpu"),
        speculative_config=speculative_config,
    )

    used = _capture_draft_config(target_vllm_config)

    assert used.parallel_config.eplb_config.num_redundant_experts == 2
    assert used.load_config.load_format == (draft_load_format or target_load_format)
    assert used.load_config.model_loader_extra_config.get("is_draft") is (
        expected_is_draft
    )
    assert target_vllm_config.parallel_config.eplb_config.num_redundant_experts == 0
    assert target_vllm_config.load_config.load_format == target_load_format
