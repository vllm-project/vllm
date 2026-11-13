# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Engines share KV cache only when their KV identities are equal, so the
identity must change with what computes the KV and nothing else."""

import dataclasses

import pytest
import transformers.configuration_utils
from huggingface_hub import ResolvedRevision
from transformers import AutoConfig, GenerationConfig, Llama4TextConfig

from vllm.config import (
    AttentionConfig,
    CacheConfig,
    KVTransferConfig,
    ModelConfig,
    VllmConfig,
)
from vllm.engine.arg_utils import EngineArgs
from vllm.transformers_utils.repo_utils import hf_api
from vllm.v1.kv_identity import (
    ATTENTION_FACTORS_OUTSIDE_KV,
    CACHE_FACTORS_OUTSIDE_KV,
    MODEL_FACTORS_OUTSIDE_KV,
    KVIdentityTracker,
    compute_kv_identity,
    is_known_kv_identity,
    kv_config_digest,
)

MODEL = "facebook/opt-125m"
MM_MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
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
    model_factors = ModelConfig(MM_MODEL).compile_factors().keys()
    assert {
        f.name for f in dataclasses.fields(ModelConfig)
    } | model_factors >= MODEL_FACTORS_OUTSIDE_KV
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
        {"model_kwargs": {"dtype": "float32"}},
        {"model_kwargs": {"max_model_len": 1024}},
        {"model_kwargs": {"quantization": "fp8_per_tensor"}},
        {"model_kwargs": {"hf_overrides": {"num_hidden_layers": 6}}},
        pytest.param(
            {"attention_kwargs": {"indexer_kv_dtype": "fp8"}}, id="indexer-kv-dtype"
        ),
        {"attention_kwargs": {"use_non_causal": True}},
    ],
)
def test_settings_that_change_kv_change_identity(kwargs):
    assert _identity(**kwargs) != _identity()


def test_kv_cache_dtype_skip_layers_change_identity():
    fp8 = _identity(cache_dtype="fp8")
    assert _identity(cache_dtype="fp8", kv_cache_dtype_skip_layers=["0"]) != fp8


def test_kv_roles_keep_multimodal_identity():
    """A multimodal KV consumer accepts embedding inputs and its producer does
    not, yet both compute the same KV."""
    digests = {
        kv_config_digest(
            VllmConfig(
                model_config=ModelConfig(MM_MODEL),
                kv_transfer_config=KVTransferConfig(
                    kv_connector="NixlConnector", kv_role=role
                ),
            )
        )
        for role in ("kv_producer", "kv_consumer")
    }
    assert len(digests) == 1


def test_transformers_upgrade_keeps_identity(monkeypatch):
    """Serialized HF configs record the Transformers version, which must not move
    the offloading namespace on every upgrade."""
    identity = _identity()
    monkeypatch.setattr(transformers.configuration_utils, "__version__", "0.0.0")
    assert _identity() == identity


def test_generation_config_file_changes_llama4_identity(tmp_path, monkeypatch):
    """Llama4's NoPE layers tune the attention temperature as the generation
    config says, which changes the KV of every later layer."""
    model = tmp_path / "llama4"
    Llama4TextConfig(architectures=["Llama4ForCausalLM"]).save_pretrained(model)
    identities = set()
    for tuning in (True, False):
        launch = tmp_path / str(tuning)
        GenerationConfig(attn_temperature_tuning=tuning).save_pretrained(launch / "gen")
        monkeypatch.chdir(launch)
        identities.add(_identity(str(model), model_kwargs={"generation_config": "gen"}))
    assert len(identities) == 2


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


@pytest.mark.parametrize(
    ("weights_kwargs", "checkpoints"),
    [
        ({"model": "ckpt"}, 2),
        ({"model_weights": "ckpt"}, 2),
        (
            {
                "load_format": "tensorizer",
                "model_loader_extra_config": {"tensorizer_uri": "ckpt/model.tensors"},
            },
            2,
        ),
        ({"model_weights": "org/model"}, 1),
        ({"model_weights": "s3://bucket/weights"}, 1),
    ],
    ids=["model", "model_weights", "tensorizer_uri", "hub", "object_storage"],
)
def test_only_local_weight_paths_name_the_launch_directory(
    tmp_path, monkeypatch, weights_kwargs, checkpoints
):
    """`ckpt` launched from two directories is two checkpoints, while a Hub or
    object storage source is one."""
    weights = set()
    for launch in (tmp_path / "a", tmp_path / "b"):
        AutoConfig.from_pretrained(MODEL).save_pretrained(launch / "ckpt")
        (launch / "ckpt" / "model.tensors").touch()
        monkeypatch.chdir(launch)
        args = EngineArgs(**{"model": MODEL, **weights_kwargs})
        config = VllmConfig(
            model_config=args.create_model_config(),
            load_config=args.create_load_config(),
        )
        weights.add(compute_kv_identity(config, "", [None]).components["weights"])
    assert len(weights) == checkpoints


def test_local_snapshot_matches_hub_id():
    """The checkpoint is identified by content: serving the same files from a
    local path keeps the identity."""
    snapshot = hf_api().snapshot_download(MODEL, allow_patterns=["*.json"])

    assert _identity(snapshot) == _identity()


def _tracker(weights: dict[str, str] = WEIGHTS) -> KVIdentityTracker:
    config = VllmConfig(model_config=ModelConfig(MODEL))
    return KVIdentityTracker(config, kv_config_digest(config), [weights])


def test_unknown_weights_match_no_engine():
    """Weights that changed without being identified must not pair with any
    engine, including another engine whose weights are unknown."""
    tracker = _tracker()
    first, second = tracker.unknown(), tracker.unknown()

    assert not is_known_kv_identity(first.digest)
    assert first.digest != second.digest
    assert first.components["weights_source"] == "unknown"


def test_reload_identifies_files_by_content():
    """A reload of the startup files restores the startup identity. A reload
    the files cannot vouch for, identified by path or not digested, does not."""
    tracker = _tracker()
    startup = tracker.identity
    tracker.unknown()

    assert tracker.reloaded([WEIGHTS, None]) == startup
    other_files = {"weights": "1" * 64, "weights_source": "hashed"}
    assert tracker.reloaded([other_files]).digest != startup.digest
    path = {"weights": "2" * 64, "weights_source": "path"}
    assert not is_known_kv_identity(tracker.reloaded([path]).digest)
    assert not is_known_kv_identity(tracker.reloaded([None]).digest)


def test_reload_keeps_startup_config():
    """Memory auto-fit lowers `max_model_len` after startup; a reload of the
    same files must still match engines that did not auto-fit."""
    config = VllmConfig(model_config=ModelConfig(MODEL))
    tracker = KVIdentityTracker(config, kv_config_digest(config), [WEIGHTS])
    startup = tracker.identity
    config.model_config.max_model_len //= 2

    assert tracker.reloaded([WEIGHTS]) == startup


def test_weight_version_identifies_updated_weights():
    """Engines that load the same files and update to the same version match,
    whatever happened in between; other versions or files do not."""
    first, second = _tracker(), _tracker()
    second.unknown()
    step_1 = first.versioned("step-1")

    assert second.versioned("step-1") == step_1
    assert step_1.components["weight_version"] == "step-1"
    assert step_1.digest != _tracker().identity.digest
    assert first.versioned("step-2").digest != step_1.digest
    other_files = _tracker({"weights": "1" * 64, "weights_source": "hf_cache"})
    assert other_files.versioned("step-1").digest != step_1.digest


def test_engine_reports_identity(vllm_runner):
    """The engine identifies Hub weights by content and reports the identity
    to the frontend and on `vllm:cache_config_info`."""
    with vllm_runner(MODEL, max_model_len=256, enforce_eager=True) as runner:
        cache_config = runner.llm.llm_engine.vllm_config.cache_config

        assert cache_config.kv_identity is not None
        assert cache_config.kv_identity_components["weights_source"] == "hf_cache"
        assert cache_config.metrics_info()["kv_identity"] == cache_config.kv_identity
