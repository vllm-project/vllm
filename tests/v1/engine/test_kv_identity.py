# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engines share KV cache only when their KV identities are equal, so the
identity must change with what computes the KV and nothing else."""

import dataclasses

import pytest
from huggingface_hub import ResolvedRevision

from vllm.config import AttentionConfig, CacheConfig, ModelConfig, VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.transformers_utils.repo_utils import hf_api
from vllm.v1.kv_identity import (
    ATTENTION_FACTORS_OUTSIDE_KV,
    CACHE_FACTORS_OUTSIDE_KV,
    MODEL_FACTORS_OUTSIDE_KV,
    compute_kv_identity,
    kv_config_digest,
)

MODEL = "facebook/opt-125m"
WEIGHTS = {"weights": "0" * 64, "weights_source": "hf_cache"}


def _identity(model: str = MODEL, **cache_kwargs) -> str:
    model_kwargs = cache_kwargs.pop("model_kwargs", {})
    attention_kwargs = cache_kwargs.pop("attention_kwargs", {})
    config = VllmConfig(
        model_config=ModelConfig(model, **model_kwargs),
        cache_config=CacheConfig(**cache_kwargs),
        attention_config=AttentionConfig(**attention_kwargs),
    )
    return compute_kv_identity(
        config, kv_config_digest(config), [WEIGHTS, WEIGHTS]
    ).digest


def test_factors_outside_kv_name_config_fields():
    """A renamed field would silently rejoin the identity."""
    assert {f.name for f in dataclasses.fields(ModelConfig)} >= MODEL_FACTORS_OUTSIDE_KV
    assert {f.name for f in dataclasses.fields(CacheConfig)} >= CACHE_FACTORS_OUTSIDE_KV
    assert {
        f.name for f in dataclasses.fields(AttentionConfig)
    } >= ATTENTION_FACTORS_OUTSIDE_KV


@pytest.mark.parametrize(
    "kwargs",
    [
        {"block_size": 32},
        {"gpu_memory_utilization": 0.5},
        {"enable_prefix_caching": False},
        {"model_kwargs": {"enforce_eager": True}},
        {"model_kwargs": {"max_logprobs": 5}},
        {"attention_kwargs": {"backend": "FLASH_ATTN"}},
    ],
)
def test_settings_outside_kv_keep_identity(kwargs):
    assert _identity(**kwargs) == _identity()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cache_dtype": "fp8"},
        {"cache_dtype": "fp8", "kv_cache_dtype_skip_layers": ["0"]},
        {"model_kwargs": {"dtype": "float32"}},
        {"model_kwargs": {"max_model_len": 1024}},
        {"model_kwargs": {"quantization": "fp8_per_tensor"}},
        {"model_kwargs": {"hf_overrides": {"num_hidden_layers": 6}}},
        pytest.param(
            {
                "model_kwargs": {
                    "override_generation_config": {"attn_temperature_tuning": True}
                }
            },
            id="llama4-attn-temperature-tuning",
        ),
        pytest.param(
            {"attention_kwargs": {"indexer_kv_dtype": "fp8"}}, id="indexer-kv-dtype"
        ),
        {"attention_kwargs": {"use_non_causal": True}},
    ],
)
def test_settings_that_change_kv_change_identity(kwargs):
    assert _identity(**kwargs) != _identity()


def test_moving_branch_identifies_weights_by_commit():
    """Two commits behind `main` hold different weights."""
    config = VllmConfig(model_config=ModelConfig(MODEL))
    weights = set()
    for commit in ("a" * 40, "b" * 40):
        config.model_config.revision = ResolvedRevision(commit, initial="main")
        weights.add(compute_kv_identity(config, "", [None]).components["weights"])
    assert len(weights) == 2


def test_tensorizer_identifies_weights_by_uri():
    """Two Tensorizer files for the same model hold different weights."""
    config = VllmConfig(model_config=ModelConfig(MODEL))
    weights = set()
    for uri in ("s3://bucket/a/model.tensors", "s3://bucket/b/model.tensors"):
        config.load_config = EngineArgs(
            model=MODEL,
            load_format="tensorizer",
            model_loader_extra_config={"tensorizer_uri": uri},
        ).create_load_config()
        weights.add(compute_kv_identity(config, "", [None]).components["weights"])
    assert len(weights) == 2


def test_local_snapshot_matches_hub_id():
    """The checkpoint is identified by content: serving the same files from a
    local path keeps the identity."""
    snapshot = hf_api().snapshot_download(MODEL, allow_patterns=["*.json"])

    assert _identity(snapshot) == _identity()


def test_engine_reports_identity(vllm_runner):
    """The engine identifies Hub weights by content and reports the identity
    to the frontend and on `vllm:cache_config_info`."""
    with vllm_runner(MODEL, max_model_len=256, enforce_eager=True) as runner:
        cache_config = runner.llm.llm_engine.vllm_config.cache_config

        assert cache_config.kv_identity is not None
        assert cache_config.kv_identity_components["weights_source"] == "hf_cache"
        assert cache_config.metrics_info()["kv_identity"] == cache_config.kv_identity
