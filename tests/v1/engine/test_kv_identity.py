# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engines share KV cache only when their KV identities are equal, so the
identity must change with what computes the KV and nothing else."""

import dataclasses

import pytest
from huggingface_hub import ResolvedRevision
from safetensors.torch import load_file, save_file

from vllm.config import AttentionConfig, CacheConfig, ModelConfig, VllmConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.kv_identity import (
    ATTENTION_FACTORS_OUTSIDE_KV,
    CACHE_FACTORS_OUTSIDE_KV,
    MODEL_FACTORS_OUTSIDE_KV,
    compute_kv_identity,
    kv_config_digest,
)

MODEL = "facebook/opt-125m"


def _identity(model: str = MODEL, **cache_kwargs) -> str:
    model_kwargs = cache_kwargs.pop("model_kwargs", {})
    attention_kwargs = cache_kwargs.pop("attention_kwargs", {})
    config = VllmConfig(
        model_config=ModelConfig(model, **model_kwargs),
        cache_config=CacheConfig(**cache_kwargs),
        attention_config=AttentionConfig(**attention_kwargs),
    )
    return compute_kv_identity(config, kv_config_digest(config)).digest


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
        weights.add(compute_kv_identity(config, "").components["weights"])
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
        weights.add(compute_kv_identity(config, "").components["weights"])
    assert len(weights) == 2


@pytest.mark.parametrize(
    ("source", "local"),
    [
        ("weights.gguf", True),
        ("gguf:Q4_0", True),
        ("org/model-GGUF:Q4_0", False),
        ("s3://bucket/weights", False),
    ],
)
def test_weight_source_is_bound_at_launch(tmp_path, monkeypatch, source, local):
    (tmp_path / "gguf").mkdir()
    (tmp_path / "weights.gguf").touch()
    monkeypatch.chdir(tmp_path)
    config = VllmConfig(model_config=ModelConfig(MODEL, model_weights=source))

    monkeypatch.chdir(tmp_path.parent)
    expected_source = str(tmp_path / source) if local else source
    expected = VllmConfig(
        model_config=ModelConfig(MODEL, model_weights=expected_source)
    )
    assert compute_kv_identity(config, "") == compute_kv_identity(expected, "")


def test_engines_distinguish_relative_weight_paths(vllm_runner, tmp_path, monkeypatch):
    first, second = tmp_path / "a" / "weights", tmp_path / "b" / "weights"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    options = dict(max_model_len=256, enforce_eager=True)
    with vllm_runner(MODEL, **options) as writer:
        writer.llm.llm_engine.engine_core.save_sharded_state(path=str(first))

    for shard in first.glob("*.safetensors"):
        save_file(
            {name: -tensor for name, tensor in load_file(shard).items()},
            second / shard.name,
        )

    weights = []
    for checkpoint in (first, second):
        monkeypatch.chdir(checkpoint.parent)
        with vllm_runner(
            MODEL, model_weights="weights", load_format="sharded_state", **options
        ) as runner:
            cache = runner.llm.llm_engine.vllm_config.cache_config
            weights.append(cache.kv_identity_components["weights"])

    assert weights[0] != weights[1]


def test_engine_reports_identity(vllm_runner):
    """The engine reports the identity to the frontend and on
    `vllm:cache_config_info`."""
    with vllm_runner(MODEL, max_model_len=256, enforce_eager=True) as runner:
        cache_config = runner.llm.llm_engine.vllm_config.cache_config

        assert cache_config.kv_identity is not None
        assert cache_config.kv_identity_components["weights_source"] == "path"
        assert cache_config.metrics_info()["kv_identity"] == cache_config.kv_identity
