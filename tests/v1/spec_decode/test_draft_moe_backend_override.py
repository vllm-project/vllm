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
from vllm.v1.worker.gpu.spec_decode.eagle.utils import load_eagle_model


@dataclass(slots=True)
class _KernelConfig:
    moe_backend: str | None = None


@dataclass(slots=True)
class _CacheConfig:
    cache_dtype: str = "auto"


@dataclass(slots=True)
class _SpeculativeConfig:
    attention_backend: str | None = None
    moe_backend: str | None = None
    kv_cache_dtype: str | None = None
    draft_enable_eplb: bool = True
    resolved_draft_num_redundant_experts: int | None = None
    draft_model_config: object = None
    draft_load_config: object = None

    _draft_moe_backend = SpeculativeConfig._draft_moe_backend
    apply_draft_overrides = SpeculativeConfig.apply_draft_overrides
    apply_draft_eplb_overrides = SpeculativeConfig.apply_draft_eplb_overrides


@dataclass(slots=True)
class _ParallelConfig:
    all2all_backend: str = "allgather_reducescatter"


@dataclass(slots=True)
class _VllmConfig:
    kernel_config: _KernelConfig
    cache_config: _CacheConfig
    speculative_config: _SpeculativeConfig
    load_config: LoadConfig = field(default_factory=LoadConfig)
    parallel_config: _ParallelConfig = field(default_factory=_ParallelConfig)


def _config(
    target_moe: str, draft_moe: str | None, draft_arch: str = "Qwen4ExpMTP"
) -> _VllmConfig:
    return _VllmConfig(
        kernel_config=_KernelConfig(moe_backend=target_moe),
        cache_config=_CacheConfig(),
        speculative_config=_SpeculativeConfig(
            moe_backend=draft_moe,
            draft_model_config=SimpleNamespace(architectures=[draft_arch]),
        ),
    )


def _self_dispatching_config(
    draft_moe: str | None,
    draft_arch: str = "Qwen4ExpMTP",
    target_moe: str = "flashinfer_moe_ep_cutedsl",
) -> _VllmConfig:
    cfg = _config(target_moe, draft_moe, draft_arch)
    cfg.parallel_config.all2all_backend = "passthrough"
    return cfg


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


@pytest.mark.parametrize("target_moe", ["flashinfer_moe_ep_cutedsl", "qwen4_mega_moe"])
@pytest.mark.parametrize("draft_moe", [None, "flashinfer_trtllm"])
def test_draft_leaves_self_dispatching_target_backend(draft_moe, target_moe):
    """A draft not validated with the target's self-dispatching backend (e.g.
    an FP8 MTP head of an NVFP4 target) needs a regular backend and all2all."""
    cfg = _self_dispatching_config(draft_moe, target_moe=target_moe)
    used = _capture_draft_config(cfg)
    assert used.kernel_config.moe_backend == (draft_moe or "auto")
    assert used.parallel_config.all2all_backend == "allgather_reducescatter"
    assert cfg.kernel_config.moe_backend == target_moe
    assert cfg.parallel_config.all2all_backend == "passthrough"


def test_validated_draft_inherits_self_dispatching_target_backend():
    used = _capture_draft_config(_self_dispatching_config(None, "DeepSeekV4MTPModel"))
    assert used.kernel_config.moe_backend == "flashinfer_moe_ep_cutedsl"
    assert used.parallel_config.all2all_backend == "passthrough"
