# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import contextlib
import hashlib
import json
from types import MethodType, SimpleNamespace
from typing import Any

import huggingface_hub
import numpy as np
import pytest
import regex as re
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import Qwen2Config

from tests.utils import create_new_process_for_each_test
from vllm.config import (
    ActivationMonitorConfig,
    CacheConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    replace,
)
from vllm.config.activation_monitor import NoNormalization
from vllm.model_executor.layers.activation_monitor import load_activation_monitor
from vllm.sampling_params import SamplingParams
from vllm.transformers_utils import repo_utils
from vllm.v1.outputs import ActivationScores
from vllm.v1.worker.gpu.activation_monitor import (
    ActivationMonitorRunner,
    init_activation_monitor,
)
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers

HIDDEN = 8
NUM_LAYERS = 4
CPU = torch.device("cpu")


def _write_probe(path, tensors, **config):
    save_file(tensors, str(path / "probe.safetensors"))
    config = {
        "format_version": 1,
        "weights": "probe.safetensors",
        "outputs": [{"name": "a", "score_type": "logit"}],
        **config,
    }
    (path / "config.json").write_text(json.dumps(config))
    return ActivationMonitorConfig(model=str(path))


def test_linear_probe_reads_taps_in_layer_order(tmp_path):
    torch.manual_seed(0)
    w_final = torch.randn(1, HIDDEN)
    w_layer1 = torch.randn(1, HIDDEN)
    bias = torch.randn(1)
    config = _write_probe(
        tmp_path,
        # Final-residual weights are keyed by the model's layer count.
        {"layers.4.weight": w_final, "layers.1.weight": w_layer1, "bias": bias},
        architecture="linear",
        tap_ids=["model.final_residual", "layer.1.input"],
    )

    monitor = load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)

    assert monitor.aux_layers == (1, NUM_LAYERS)
    layer1, final = torch.randn(3, HIDDEN), torch.randn(3, HIDDEN)
    expected = final @ w_final.T + layer1 @ w_layer1.T + bias
    torch.testing.assert_close(monitor([layer1, final]), expected)


def test_linear_final_residual_needs_model_layer_count(tmp_path):
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["model.final_residual"],
    )
    with pytest.raises(
        ValueError,
        match=r"missing \['layers\.4\.weight'\], unexpected \['layers\.1\.weight'\]",
    ):
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)


def test_explicit_tap_must_be_below_model_depth(tmp_path):
    """`layer.N.input` exists only below the model's depth; the residual at
    the depth is `model.final_residual` (see the test above)."""
    config = _write_probe(
        tmp_path,
        {f"layers.{NUM_LAYERS}.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=[f"layer.{NUM_LAYERS}.input"],
    )
    with pytest.raises(ValueError, match=r"tap 'layer\.4\.input' exceeds"):
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)


# Both casts round, so a probe that skips either one fails.
RMS_NORM = {
    "type": "rms_norm",
    "epsilon": 1e-6,
    "input_dtype": "float16",
    "output_dtype": "bfloat16",
}


def _rms_norm(x, gain):
    """`RMS_NORM` with its float16 and bfloat16 round trips."""
    x = F.rms_norm(x.half().float(), (HIDDEN,), gain, 1e-6)
    return x.half().bfloat16().float()


@pytest.mark.parametrize(
    "normalization, match",
    [
        ({"type": "rms_norm", "epsilon": 1e-6}, "missing required field `input_dtype`"),
        ({**RMS_NORM, "output_dtype": "float64"}, r"\$\.normalization\.output_dtype"),
        (
            {k: v for k, v in RMS_NORM.items() if k != "epsilon"},
            "missing required field `epsilon`",
        ),
        ({**RMS_NORM, "epsilon": 0.0}, r"\$\.normalization\.epsilon"),
    ],
)
def test_rms_norm_requires_training_dtypes(tmp_path, normalization, match):
    with pytest.raises(ValueError, match=match):
        _write_probe(
            tmp_path,
            {
                "layers.3.weight": torch.randn(1, HIDDEN),
                "layers.3.gain": torch.rand(HIDDEN),
            },
            architecture="linear",
            tap_ids=["layer.3.input"],
            normalization=normalization,
        )


@pytest.mark.parametrize("kind", ["rms_norm", "per_tap_standardization"])
def test_linear_probe_normalizes_each_tap(tmp_path, kind):
    torch.manual_seed(0)
    tensors = {"bias": torch.randn(2)}
    for layer in (1, NUM_LAYERS):
        tensors[f"layers.{layer}.weight"] = torch.randn(2, HIDDEN)
        if kind == "rms_norm":
            tensors[f"layers.{layer}.gain"] = torch.rand(HIDDEN)
        else:
            tensors[f"layers.{layer}.mean"] = torch.randn(HIDDEN)
            tensors[f"layers.{layer}.scale"] = torch.rand(HIDDEN)
    config = _write_probe(
        tmp_path,
        tensors,
        architecture="linear",
        # Out of layer order, so mixing up tap and layer order fails.
        tap_ids=["model.final_residual", "layer.1.input"],
        outputs=[{"name": n, "score_type": "logit"} for n in "ab"],
        normalization=RMS_NORM if kind == "rms_norm" else {"type": kind},
    )

    monitor = load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)

    def score(x, layer):
        if kind == "rms_norm":
            x = _rms_norm(x, tensors[f"layers.{layer}.gain"])
        else:
            x = (x - tensors[f"layers.{layer}.mean"]) * tensors[f"layers.{layer}.scale"]
        return x @ tensors[f"layers.{layer}.weight"].T

    layer1, final = torch.randn(5, HIDDEN), torch.randn(5, HIDDEN)
    expected = tensors["bias"] + score(layer1, 1) + score(final, NUM_LAYERS)
    torch.testing.assert_close(monitor([layer1, final]), expected, atol=1e-5, rtol=1e-5)


def test_standardization_keeps_bias_beside_large_mean(tmp_path):
    """Folded into the bias, `1 - weight @ mean` rounds to `-8e8` in float32
    and the score becomes 0 instead of the bias."""
    mean = torch.full((HIDDEN,), 1e8)
    config = _write_probe(
        tmp_path,
        {
            "layers.1.weight": torch.ones(1, HIDDEN),
            "layers.1.mean": mean,
            "layers.1.scale": torch.ones(HIDDEN),
            "bias": torch.ones(1),
        },
        architecture="linear",
        tap_ids=["layer.1.input"],
        normalization={"type": "per_tap_standardization"},
    )

    monitor = load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)

    assert monitor([mean.expand(2, HIDDEN)]).tolist() == [[1.0], [1.0]]


@pytest.fixture
def default_dtype(request):
    """Run the test under `request.param` as torch's default dtype."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(request.param)
    yield
    torch.set_default_dtype(previous)


# The probe's layers must not depend on the process's default dtype.
@pytest.mark.parametrize(
    "default_dtype",
    [torch.float32, torch.float16, torch.float64],
    ids=str,
    indirect=True,
)
@pytest.mark.usefixtures("default_dtype")
def test_mlp_probe(tmp_path):
    torch.manual_seed(0)
    f32 = torch.float32
    tensors = {
        "input_norm.weight": torch.rand(HIDDEN, dtype=f32),
        "feature.weight": torch.randn(16, HIDDEN, dtype=f32),
        "feature.bias": torch.randn(16, dtype=f32),
        "readout.weight": torch.randn(1, 16, dtype=f32),
        "readout.bias": torch.randn(1, dtype=f32),
    }
    config = _write_probe(
        tmp_path,
        tensors,
        architecture="mlp",
        tap_ids=["layer.2.input"],
        hidden_size=HIDDEN,
        feature_size=16,
        compute_dtype="bfloat16",
        normalization=RMS_NORM,
    )

    monitor = load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)

    x = torch.randn(4, HIDDEN, dtype=f32).to(torch.bfloat16)
    normed = _rms_norm(x.float(), tensors["input_norm.weight"]).bfloat16()
    feature = (tensors["feature.weight"].bfloat16(), tensors["feature.bias"].bfloat16())
    features = F.gelu(F.linear(normed, *feature)).float()
    expected = F.linear(features, tensors["readout.weight"], tensors["readout.bias"])
    torch.testing.assert_close(monitor([x]), expected)


def test_probe_rejects_mismatched_model(tmp_path):
    config = _write_probe(
        tmp_path,
        {"layers.9.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.9.input"],
    )
    with pytest.raises(ValueError, match=r"tap 'layer\.9\.input' exceeds"):
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)
    with pytest.raises(
        ValueError, match=r"'layers\.9\.weight' has shape \(1, 8\), expected \(1, 16\)"
    ):
        load_activation_monitor(config, HIDDEN * 2, 16, CPU)


@pytest.mark.parametrize(
    ("tensors", "num_outputs", "misshapen"),
    [
        ({"layers.1.weight": torch.randn(2, HIDDEN)}, 1, "layers.1.weight"),
        # A one-column weight must not pass by broadcasting the default bias.
        ({"layers.1.weight": torch.randn(1, HIDDEN)}, 2, "layers.1.weight"),
        (
            {"layers.1.weight": torch.randn(2, HIDDEN), "bias": torch.randn(1)},
            2,
            "bias",
        ),
    ],
)
def test_probe_rejects_output_count_mismatch(tmp_path, tensors, num_outputs, misshapen):
    config = _write_probe(
        tmp_path,
        tensors,
        architecture="linear",
        tap_ids=["layer.1.input"],
        outputs=[{"name": str(i), "score_type": "logit"} for i in range(num_outputs)],
    )
    with pytest.raises(ValueError, match=rf"'{re.escape(misshapen)}' has shape"):
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)


MLP_TENSORS = {
    "feature.weight": torch.randn(16, HIDDEN),
    "feature.bias": torch.randn(16),
    "readout.weight": torch.randn(1, 16),
    "readout.bias": torch.randn(1),
}
LINEAR = {"architecture": "linear", "tap_ids": ["layer.1.input"]}
MLP = {"architecture": "mlp", "tap_ids": ["layer.1.input"]}


@pytest.mark.parametrize(
    ("tensors", "config", "match"),
    [
        # Missing tensors.
        pytest.param(
            {"layers.1.weight": torch.randn(1, HIDDEN)},
            {**LINEAR, "normalization": {"type": "per_tap_standardization"}},
            r"missing \['layers\.1\.mean', 'layers\.1\.scale'\]",
            id="linear-missing-standardization",
        ),
        pytest.param(
            {"layers.1.weight": torch.randn(1, HIDDEN)},
            {**LINEAR, "normalization": RMS_NORM},
            r"missing \['layers\.1\.gain'\]",
            id="linear-missing-gain",
        ),
        pytest.param(
            {k: v for k, v in MLP_TENSORS.items() if k != "readout.bias"},
            MLP,
            r"missing \['readout\.bias'\]",
            id="mlp-missing-readout-bias",
        ),
        pytest.param(
            MLP_TENSORS,
            {**MLP, "normalization": RMS_NORM},
            r"missing \['input_norm\.weight'\]",
            id="mlp-missing-input-norm",
        ),
        # Tensors the probe would not use.
        pytest.param(
            {**MLP_TENSORS, "input_norm.weight": torch.rand(HIDDEN)},
            MLP,
            r"unexpected \['input_norm\.weight'\]",
            id="mlp-unexpected-input-norm",
        ),
        pytest.param(
            {"weight": torch.randn(1, HIDDEN)},
            LINEAR,
            r"unexpected \['weight'\]",
            id="linear-unexpected-weight",
        ),
        # The other architecture's tensors.
        pytest.param(
            MLP_TENSORS,
            LINEAR,
            r"unexpected \['feature\.bias', 'feature\.weight', 'readout\.bias', "
            r"'readout\.weight'\]",
            id="linear-given-mlp-tensors",
        ),
        pytest.param(
            {"layers.1.weight": torch.randn(1, HIDDEN)},
            MLP,
            r"unexpected \['layers\.1\.weight'\]",
            id="mlp-given-linear-tensors",
        ),
        # Wrong rank, size or dtype.
        pytest.param(
            {**MLP_TENSORS, "feature.weight": torch.tensor(1.0)},
            MLP,
            r"2-D 'feature\.weight'",
            id="mlp-scalar-feature-weight",
        ),
        pytest.param(
            MLP_TENSORS,
            {**MLP, "feature_size": 32},
            "declares feature_size 32",
            id="mlp-declared-feature-size",
        ),
        # Loads, but would fail on the first batch it scores.
        pytest.param(
            {
                **MLP_TENSORS,
                "feature.weight": torch.empty(0, HIDDEN),
                "feature.bias": torch.empty(0),
                "readout.weight": torch.empty(1, 0),
            },
            MLP,
            r"'feature\.weight' has no rows",
            id="mlp-zero-feature-size",
        ),
        pytest.param(
            {"layers.1.weight": torch.ones(1, HIDDEN, dtype=torch.int32)},
            LINEAR,
            r"'layers\.1\.weight' has dtype torch\.int32",
            id="int32",
        ),
        pytest.param(
            {"layers.1.weight": torch.ones(1, HIDDEN).to(torch.float8_e4m3fn)},
            LINEAR,
            r"'layers\.1\.weight' has dtype torch\.float8_e4m3fn",
            id="float8",
        ),
    ],
)
def test_probe_rejects_missing_or_unexpected_tensors(tmp_path, tensors, config, match):
    config = _write_probe(tmp_path, tensors, **config)
    with pytest.raises(ValueError, match=match):
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)


def test_mlp_probe_accepts_null_normalization(tmp_path):
    tensors = {
        "feature.weight": torch.randn(16, HIDDEN),
        "feature.bias": torch.randn(16),
        "readout.weight": torch.randn(1, 16),
        "readout.bias": torch.randn(1),
    }
    config = _write_probe(
        tmp_path,
        tensors,
        architecture="mlp",
        tap_ids=["layer.2.input"],
        hidden_size=HIDDEN,
        feature_size=16,
        normalization=None,
    )

    monitor = load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)

    x = torch.randn(3, HIDDEN)
    features = F.gelu(F.linear(x, tensors["feature.weight"], tensors["feature.bias"]))
    expected = F.linear(features, tensors["readout.weight"], tensors["readout.bias"])
    torch.testing.assert_close(monitor([x]), expected)


def test_probe_rejects_unknown_normalization(tmp_path):
    with pytest.raises(ValueError, match=r"'rmsnorm' - at `\$\.normalization\.type`"):
        _write_probe(
            tmp_path,
            {"layers.2.weight": torch.randn(1, HIDDEN)},
            architecture="linear",
            tap_ids=["layer.2.input"],
            normalization={"type": "rmsnorm"},
        )


@pytest.mark.parametrize(
    ("config", "field"),
    [
        ({"weight_sha256": "0" * 64}, "weight_sha256"),
        ({"base_model": {"id": None, "commit": "a" * 40}}, "commit"),
        (
            {"outputs": [{"name": "a", "score_type": "logit", "threshold": 0.5}]},
            "threshold",
        ),
        ({"normalization": {**RMS_NORM, "eps": 1e-5}}, "eps"),
        ({"normalization": {"type": "none", "epsilon": 1e-6}}, "epsilon"),
        (
            {"normalization": {"type": "per_tap_standardization", "epsilon": 1e-6}},
            "epsilon",
        ),
    ],
    ids=[
        "top-level",
        "base-model",
        "output",
        "rms-norm",
        "no-normalization",
        "per-tap-standardization",
    ],
)
def test_probe_rejects_unknown_config_fields(tmp_path, config, field):
    """A misspelled or misnamed field must fail, not silently skip its check."""
    with pytest.raises(ValueError, match=f"unknown field `{field}`"):
        _write_probe(
            tmp_path, {"layers.1.weight": torch.randn(1, HIDDEN)}, **LINEAR, **config
        )


# `{}` also means no normalization.
@pytest.mark.parametrize("normalization", [None, {}, {"type": "none"}])
def test_linear_probe_accepts_no_normalization(tmp_path, normalization):
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.1.input"],
        normalization=normalization,
    )
    # Every spelling decodes to the same typed value.
    assert config.spec.normalization == NoNormalization()
    load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (
            {"normalization": {"type": "per_tap_standardization"}},
            "Unsupported MLP probe normalization",
        ),
        ({"tap_ids": ["layer.1.input", "layer.2.input"]}, "exactly one tap"),
    ],
    ids=["per-tap-standardization", "two-taps"],
)
def test_mlp_probe_rejects_unsupported_config(tmp_path, config, match):
    """These need only config.json, so they fail before any weights load."""
    with pytest.raises(ValueError, match=match):
        _write_probe(tmp_path, MLP_TENSORS, **{**MLP, **config})


MODEL_ID = "org/base"
COMMIT, OTHER_COMMIT = "a" * 40, "b" * 40


def _save_checkpoint(path):
    Qwen2Config(
        hidden_size=HIDDEN,
        intermediate_size=16,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=2,
        num_key_value_heads=1,
        vocab_size=128,
        architectures=["Qwen2ForCausalLM"],
    ).save_pretrained(path)


@pytest.fixture
def hub_cache(tmp_path, monkeypatch):
    """An offline Hugging Face cache holding `org/base` at `COMMIT`, whose
    `main` points at `COMMIT`."""
    cache = tmp_path / "hub"
    repo = cache / "models--org--base"
    _save_checkpoint(repo / "snapshots" / COMMIT)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(COMMIT)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_CACHE", str(cache))
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_OFFLINE", True)
    return repo


@pytest.mark.parametrize(
    "served, accepted",
    [
        # By Hub ID: the revision resolves through the cache.
        (MODEL_ID, True),
        # By Hugging Face cache path: the snapshot names its commit.
        (f"snapshots/{COMMIT}", True),
        (f"snapshots/{OTHER_COMMIT}", False),
        # A plain directory has no identity to check the pin against.
        ("plain/models--org--base", False),
    ],
)
def test_probe_checks_base_model_revision(tmp_path, hub_cache, served, accepted):
    if served != MODEL_ID:
        served = hub_cache / served
        _save_checkpoint(served)
    model_config = ModelConfig(str(served), skip_tokenizer_init=True)
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.1.input"],
        base_model={"id": MODEL_ID, "revision": COMMIT},
    )
    if accepted:
        config.verify_with_model_config(model_config)
    else:
        with pytest.raises(ValueError, match=r"base_model\.revision to null"):
            config.verify_with_model_config(model_config)


def test_local_snapshot_revision_comes_from_its_path(tmp_path, hub_cache):
    """VLLM ignores `revision` for a local directory, so passing the pinned
    commit does not make another snapshot match."""
    served = hub_cache / "snapshots" / OTHER_COMMIT
    _save_checkpoint(served)
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.1.input"],
        base_model={"id": MODEL_ID, "revision": COMMIT},
    )
    model_config = ModelConfig(str(served), revision=COMMIT, skip_tokenizer_init=True)
    with pytest.raises(ValueError, match=f"revision is {OTHER_COMMIT}"):
        config.verify_with_model_config(model_config)


def test_probe_rejects_other_base_model_commit(tmp_path, hub_cache):
    (hub_cache / "refs" / "main").write_text(OTHER_COMMIT)
    _save_checkpoint(hub_cache / "snapshots" / OTHER_COMMIT)
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.1.input"],
        base_model={"id": MODEL_ID, "revision": COMMIT},
    )
    model_config = ModelConfig(MODEL_ID, skip_tokenizer_init=True)
    with pytest.raises(ValueError, match=r"base_model\.revision to null"):
        config.verify_with_model_config(model_config)
    config.verify_with_model_config(
        ModelConfig(MODEL_ID, revision=COMMIT, skip_tokenizer_init=True)
    )


def test_probe_base_revision_must_be_a_commit(tmp_path, hub_cache):
    """A branch name never matches the served model's commit."""
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.1.input"],
        base_model={"id": MODEL_ID, "revision": "main"},
    )
    model_config = ModelConfig(MODEL_ID, skip_tokenizer_init=True)
    with pytest.raises(ValueError, match="'main', which is not a commit"):
        config.verify_with_model_config(model_config)


@pytest.mark.parametrize(("revision", "accepted"), [("main", True), ("gone", False)])
def test_probe_revision_resolves_to_commit(hub_cache, revision, accepted):
    """Every process must load the same probe files, so a Hub revision is
    pinned to a commit, and one that cannot be pinned fails instead of
    loading a moving branch."""
    probe = hub_cache.parent / "models--org--probe"
    snapshot = probe / "snapshots" / OTHER_COMMIT
    snapshot.mkdir(parents=True)
    _write_probe(
        snapshot,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.1.input"],
    )
    (probe / "refs").mkdir()
    (probe / "refs" / "main").write_text(OTHER_COMMIT)
    if accepted:
        config = ActivationMonitorConfig(model="org/probe", revision=revision)
        assert config.revision == OTHER_COMMIT
        # Workers load the pinned commit even after the branch moves.
        (probe / "refs" / "main").write_text(COMMIT)
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)
    else:
        with pytest.raises(ValueError, match="to a commit"):
            ActivationMonitorConfig(model="org/probe", revision=revision)


def test_probe_revision_must_resolve_to_a_commit(hub_cache):
    """Offline, the hub returns a cached ref without checking it."""
    refs = hub_cache.parent / "models--org--probe" / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("not-a-commit")
    with pytest.raises(ValueError, match="'not-a-commit', which is not a commit"):
        ActivationMonitorConfig(model="org/probe")


def test_probe_revision_failure_names_its_cause(hub_cache):
    with pytest.raises(
        ValueError, match=r"activation monitor org/missing to a commit \(.+\)"
    ):
        ActivationMonitorConfig(model="org/missing")


def test_probe_without_base_revision_accepts_any_revision(tmp_path):
    served = tmp_path / "plain" / "models--org--base"
    _save_checkpoint(served)
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.1.input"],
        base_model={"id": MODEL_ID, "revision": None},
    )
    config.verify_with_model_config(ModelConfig(str(served), skip_tokenizer_init=True))


@pytest.mark.parametrize("served", ["org/other", "plain/base"])
def test_probe_rejects_other_base_model(tmp_path, hub_cache, served):
    """Another Hub ID, or a local directory that is not the base model's cache
    snapshot, fails with a way out."""
    if served == "org/other":
        other = hub_cache.parent / "models--org--other"
        _save_checkpoint(other / "snapshots" / COMMIT)
        (other / "refs").mkdir()
        (other / "refs" / "main").write_text(COMMIT)
    else:
        served = tmp_path / served
        _save_checkpoint(served)
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.1.input"],
        base_model={"id": MODEL_ID, "revision": None},
    )
    model_config = ModelConfig(str(served), skip_tokenizer_init=True)
    with pytest.raises(ValueError, match="Set base_model.id to null"):
        config.verify_with_model_config(model_config)


def test_probe_declared_hidden_size_must_match_model(tmp_path):
    served = tmp_path / "base"
    _save_checkpoint(served)
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        **LINEAR,
        hidden_size=HIDDEN * 2,
    )
    model_config = ModelConfig(str(served), skip_tokenizer_init=True)
    with pytest.raises(ValueError, match="declares hidden_size 16"):
        config.verify_with_model_config(model_config)


def test_compile_factors_follow_tap_ids(tmp_path):
    """Editing a probe's taps in place must not reuse a compiled graph that
    returns the old layers."""
    weights = {"layers.1.weight": torch.randn(1, HIDDEN)}
    first = _write_probe(
        tmp_path, weights, architecture="linear", tap_ids=["layer.1.input"]
    )
    second = _write_probe(
        tmp_path, weights, architecture="linear", tap_ids=["layer.2.input"]
    )
    assert first.compile_factors() != second.compile_factors()


def test_probe_checks_declared_weights_sha256(tmp_path):
    weights = {"layers.1.weight": torch.randn(1, HIDDEN)}
    save_file(weights, str(tmp_path / "probe.safetensors"))
    digest = hashlib.sha256((tmp_path / "probe.safetensors").read_bytes()).hexdigest()
    for declared, ok in [(digest, True), ("0" * 64, False)]:
        config = _write_probe(
            tmp_path,
            weights,
            architecture="linear",
            tap_ids=["layer.1.input"],
            weights_sha256=declared,
        )
        if ok:
            load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)
        else:
            with pytest.raises(ValueError, match="SHA-256"):
                load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)


@pytest.mark.parametrize("weights_dtype, ok", [("float32", True), ("bfloat16", False)])
def test_probe_checks_declared_weights_dtype(tmp_path, weights_dtype, ok):
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        **LINEAR,
        weights_dtype=weights_dtype,
        # Optional fields spelled out as null or "none" must still load.
        base_model={"id": None, "revision": None},
        normalization={"type": "none"},
    )
    if ok:
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)
    else:
        with pytest.raises(ValueError, match="declares weights_dtype bfloat16"):
            load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)


@pytest.mark.parametrize(
    "weights", ["../probe.safetensors", "/etc/passwd", "", ".", "./"]
)
def test_probe_weights_stay_inside_probe_directory(tmp_path, weights):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "architecture": "linear",
                "weights": weights,
                "tap_ids": ["layer.1.input"],
                "outputs": [{"name": "a", "score_type": "logit"}],
            }
        )
    )
    with pytest.raises(ValueError, match=r"weights '.*' must be a relative path"):
        ActivationMonitorConfig(model=str(tmp_path))


def test_probe_rejects_directory_without_config_json(tmp_path):
    """The CLI reports a ValueError as a bad argument, and other errors as a
    traceback."""
    with pytest.raises(ValueError, match="Could not read config.json"):
        ActivationMonitorConfig(model=str(tmp_path))


def test_probe_rejects_non_finite_weights(tmp_path):
    weight = torch.randn(1, HIDDEN)
    weight[0, 0] = float("nan")
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": weight},
        architecture="linear",
        tap_ids=["layer.1.input"],
    )
    with pytest.raises(ValueError, match=r"'layers\.1\.weight' is not finite"):
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)


@pytest.mark.parametrize(
    ("tensors", "config", "overflow"),
    [
        # Finite in float32, infinite in the float16 compute dtype.
        (
            {
                "feature.weight": torch.full((16, HIDDEN), 1e5),
                "feature.bias": torch.zeros(16),
                "readout.weight": torch.randn(1, 16),
                "readout.bias": torch.zeros(1),
            },
            {"architecture": "mlp", "compute_dtype": "float16"},
            r"'feature\.weight' is not finite in torch\.float16",
        ),
        # Finite in float64, infinite in float32.
        (
            {
                "layers.1.weight": torch.ones(1, HIDDEN, dtype=torch.float64),
                "layers.1.mean": torch.zeros(HIDDEN, dtype=torch.float64),
                "layers.1.scale": torch.full((HIDDEN,), 1e300, dtype=torch.float64),
            },
            {
                "architecture": "linear",
                "normalization": {"type": "per_tap_standardization"},
            },
            r"'norm\.scale' is not finite in torch\.float32",
        ),
    ],
)
def test_probe_rejects_weights_that_overflow(tmp_path, tensors, config, overflow):
    config = _write_probe(tmp_path, tensors, tap_ids=["layer.1.input"], **config)
    with pytest.raises(ValueError, match=overflow):
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)


@pytest.mark.parametrize(
    ("config", "match"),
    [
        (
            {"outputs": [{"name": "a", "score_type": "logit"}] * 2},
            r"outputs have duplicate names: \['a', 'a'\]",
        ),
        ({"outputs": []}, "needs at least one output"),
        ({"tap_ids": []}, "needs at least one tap"),
        (
            {"tap_ids": ["layer.1.input", "layer.1.input"]},
            "taps read the same layer more than once",
        ),
        # Declared, so it fails before any weights load.
        ({"architecture": "mlp", "feature_size": 0}, r"Expected `int` >= 1"),
    ],
    ids=[
        "duplicate-outputs",
        "no-outputs",
        "no-taps",
        "same-tap",
        "zero-feature-size",
    ],
)
def test_probe_rejects_invalid_outputs_or_taps(tmp_path, config, match):
    config = {"architecture": "linear", "tap_ids": ["layer.1.input"], **config}
    with pytest.raises(ValueError, match=match):
        monitor_config = _write_probe(
            tmp_path, {"layers.1.weight": torch.randn(2, HIDDEN)}, **config
        )
        monitor_config.spec.tap_layers(NUM_LAYERS)


def test_probe_rejects_invalid_config_json(tmp_path):
    (tmp_path / "config.json").write_text("{")
    with pytest.raises(ValueError, match="Invalid config.json of activation monitor"):
        ActivationMonitorConfig(model=str(tmp_path))


def test_probe_revision_does_not_hide_unexpected_errors(hub_cache, monkeypatch):
    """Only file and Hub errors become a ValueError about the revision."""

    class BrokenApi:
        def resolve_revision(self, *args, **kwargs):
            raise RuntimeError("bug")

    monkeypatch.setattr(repo_utils, "hf_api", BrokenApi)
    with pytest.raises(RuntimeError, match="bug"):
        ActivationMonitorConfig(model="org/probe")


def test_activation_scores_slice_by_logits_row():
    # Request 0 verified two drafts (3 logits rows), request 1 decoded one.
    scores = ActivationScores(
        scores=np.arange(8, dtype=np.float32).reshape(4, 2),
        cu_num_logits=np.array([0, 3, 4]),
    )
    # Only the first two of request 0's tokens were accepted.
    np.testing.assert_array_equal(scores.slice_request(0, 2), [[0, 1], [2, 3]])
    np.testing.assert_array_equal(scores.slice_request(1, 1), [[6, 7]])
    # More tokens than logits rows is malformed.
    assert scores.slice_request(1, 2) is None


def test_runner_scores_logits_rows_of_opted_in_batches(tmp_path):
    """The runner hook scores each logits row, with offsets matching the
    batch, only on steps where a request in the batch opted in."""
    config = _write_probe(
        tmp_path,
        {
            "layers.1.weight": torch.randn(1, HIDDEN),
            "layers.3.weight": torch.randn(1, HIDDEN),
        },
        architecture="linear",
        tap_ids=["layer.1.input", "layer.3.input"],
    )
    runner = ActivationMonitorRunner(
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)
    )
    batch = InputBatch.make_dummy(2, 6, InputBuffers(4, 8, CPU))
    aux_hidden_states = [torch.randn(6, HIDDEN) for _ in runner.monitor.aux_layers]
    scored, unscored = batch.req_ids

    runner.add_request(unscored, SamplingParams())
    assert runner.score(aux_hidden_states, batch) is None

    runner.add_request(scored, SamplingParams(return_activation_scores=True))
    scored_rows = runner.score(aux_hidden_states, batch)
    assert scored_rows is not None
    scores, cu_num_logits = scored_rows
    expected = runner.monitor([h[batch.logits_indices] for h in aux_hidden_states])
    torch.testing.assert_close(scores, expected, atol=0, rtol=0)
    assert cu_num_logits is batch.cu_num_logits_np

    runner.remove_request(scored)
    assert runner.score(aux_hidden_states, batch) is None


def test_runner_checks_the_model_returns_every_layer(tmp_path):
    """A decoder that skips a layer the probe reads fails the dummy run,
    not the first request that asks for scores."""
    config = _write_probe(
        tmp_path,
        {
            "layers.1.weight": torch.randn(1, HIDDEN),
            "layers.4.weight": torch.randn(1, HIDDEN),
        },
        architecture="linear",
        tap_ids=["layer.1.input", "model.final_residual"],
    )
    runner = ActivationMonitorRunner(
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)
    )
    aux_hidden_states = [torch.randn(2, HIDDEN), torch.randn(2, HIDDEN)]
    runner.check_aux_hidden_states(aux_hidden_states)
    for returned in (aux_hidden_states[:1], None):
        with pytest.raises(
            ValueError,
            match=r"per layer \[1, 4\], but the model returned [01]$",
        ):
            runner.check_aux_hidden_states(returned)


def test_speculator_gets_no_aux_hidden_states_with_a_monitor(tmp_path):
    """With a monitor, a speculator that reads no aux hidden states gets none:
    MTP and EAGLE-1 would take any it gets for EAGLE-3's."""
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.1.input"],
    )
    runner = ActivationMonitorRunner(
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)
    )
    aux_hidden_states = [torch.randn(2, HIDDEN)]
    with_monitor = SimpleNamespace(activation_monitor=runner)
    without_monitor = SimpleNamespace(activation_monitor=None)
    assert (
        GPUModelRunner._drafter_aux_hidden_states(with_monitor, aux_hidden_states)
        is None
    )
    assert (
        GPUModelRunner._drafter_aux_hidden_states(without_monitor, aux_hidden_states)
        is aux_hidden_states
    )


def test_drafter_timing_hands_the_drafter_what_the_runner_would(tmp_path):
    """`vllm bench forward` routes the decoder's aux hidden states through the
    runner's helper, so a monitor's taps never reach the timed drafter."""
    from vllm.benchmarks.forward.speculator import DraftBench
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.1.input"],
    )
    proposed = []
    unused = SimpleNamespace(gpu=None)
    runner = SimpleNamespace(
        speculator=SimpleNamespace(propose=lambda *args, **_: proposed.append(args[4])),
        vllm_config=SimpleNamespace(
            speculative_config=SimpleNamespace(
                method="mtp", uses_target_hidden_states=True
            )
        ),
        activation_monitor=ActivationMonitorRunner(
            load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)
        ),
        use_aux_hidden_state_outputs=True,
        model=None,
        pcp_manager=None,
        draft_context=contextlib.nullcontext,
        device=CPU,
        dp_size=1,
        req_states=SimpleNamespace(
            last_sampled_tokens=torch.zeros(2), next_prefill_tokens=None
        ),
        sampler=SimpleNamespace(
            sampling_states=SimpleNamespace(draft_temperature=unused, seeds=unused)
        ),
        num_speculative_steps=1,
    )
    runner._drafter_aux_hidden_states = MethodType(
        GPUModelRunner._drafter_aux_hidden_states, runner
    )
    bench = DraftBench(runner)
    bench.prepare(
        SimpleNamespace(num_reqs=2, num_draft_tokens_per_req=None),
        SimpleNamespace(attn_metadata=None, slot_mapping=None),
    )
    bench.propose((torch.randn(2, HIDDEN), [torch.randn(2, HIDDEN)]))
    assert proposed == [None]


def _speculative_config(tmp_path, method, **kwargs):
    """A real speculative config over a tiny target model, built offline."""
    _save_checkpoint(tmp_path / "target")
    return SpeculativeConfig(
        method=method,
        num_speculative_tokens=kwargs.pop("num_speculative_tokens", 3),
        target_model_config=ModelConfig(
            str(tmp_path / "target"), skip_tokenizer_init=True
        ),
        target_parallel_config=ParallelConfig(),
        **kwargs,
    )


@pytest.mark.parametrize(
    ("method", "kwargs", "match"),
    [
        ("ngram", {}, None),
        # Rejected even for speculators that read no aux states.
        ("ngram", {"enable_adaptive_verification": True}, "adaptive verification"),
        (
            "extract_hidden_states",
            {"num_speculative_tokens": 1},
            "cannot share aux hidden states",
        ),
    ],
)
def test_monitor_checks_speculative_config(tmp_path, method, kwargs, match):
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.1.input"],
    )
    spec_config = _speculative_config(tmp_path, method, **kwargs)
    if match is None:
        config.verify_with_speculative_config(spec_config)
    else:
        with pytest.raises(NotImplementedError, match=match):
            config.verify_with_speculative_config(spec_config)


@pytest.fixture
def gpu_platform(monkeypatch):
    """VllmConfig accepts a monitor only on CUDA and ROCm."""
    from vllm.config.vllm import current_platform

    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: True)
    monkeypatch.setattr(
        current_platform, "uses_standalone_cpu_model_runner", lambda: False
    )


def _monitor_vllm_config(tmp_path, **kwargs):
    """A VllmConfig with a monitor on a tiny target model, built offline."""
    _save_checkpoint(tmp_path / "target")
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.1.input"],
    )
    return VllmConfig(
        model_config=ModelConfig(str(tmp_path / "target"), skip_tokenizer_init=True),
        activation_monitor_config=config,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            # Without a backend, ParallelConfig needs two GPUs on CUDA hosts.
            {
                "parallel_config": ParallelConfig(
                    pipeline_parallel_size=2, distributed_executor_backend="mp"
                )
            },
            "pipeline parallelism",
        ),
        (
            {
                "kv_transfer_config": KVTransferConfig(
                    kv_connector="ExampleConnector", kv_role="kv_both"
                )
            },
            "KV transfer",
        ),
        ({"cache_config": CacheConfig(kv_sharing_fast_prefill=True)}, "fast-prefill"),
    ],
    ids=["pipeline_parallel", "kv_transfer", "fast_prefill"],
)
def test_vllm_config_rejects_unsupported_setups(tmp_path, gpu_platform, kwargs, match):
    """Fail before any worker starts or loads weights."""
    with pytest.raises(NotImplementedError, match=match):
        _monitor_vllm_config(tmp_path, **kwargs)


def test_vllm_config_allows_local_kv_offloading(tmp_path, gpu_platform):
    """--kv-offloading-size synthesizes a KV connector, but every token is
    still sampled locally."""
    config = _monitor_vllm_config(
        tmp_path, cache_config=CacheConfig(kv_offloading_size=1)
    )
    assert config.kv_transfer_config is not None


def test_vllm_config_rejects_other_platforms(tmp_path, gpu_platform, monkeypatch):
    from vllm.config.vllm import current_platform

    monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: False)
    with pytest.raises(NotImplementedError, match="only supported on CUDA and ROCm"):
        _monitor_vllm_config(tmp_path)


def test_monitor_needs_the_aux_hidden_state_interface(tmp_path, gpu_platform):
    vllm_config = _monitor_vllm_config(tmp_path)
    with pytest.raises(ValueError, match="does not expose aux hidden states"):
        init_activation_monitor(torch.nn.Linear(1, 1), vllm_config, CPU)


def test_vllm_config_checks_monitor_with_speculative_config(tmp_path, gpu_platform):
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.1.input"],
    )
    spec_config = _speculative_config(
        tmp_path, "extract_hidden_states", num_speculative_tokens=1
    )
    with pytest.raises(NotImplementedError, match="cannot share aux hidden states"):
        VllmConfig(
            model_config=spec_config.target_model_config,
            speculative_config=spec_config,
            activation_monitor_config=config,
        )


def test_drafter_config_checks_probe_against_target(tmp_path, gpu_platform):
    """Draft-model speculators rebuild the config around the draft model, but
    the probe still reads the target."""
    _save_checkpoint(tmp_path / "draft")
    spec_config = _speculative_config(
        tmp_path, "draft_model", model=str(tmp_path / "draft")
    )
    config = _write_probe(
        tmp_path,
        {"layers.1.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.1.input"],
        base_model={"id": str(tmp_path / "target")},
    )
    vllm_config = VllmConfig(
        model_config=spec_config.target_model_config,
        speculative_config=spec_config,
        activation_monitor_config=config,
    )
    replace(vllm_config, model_config=spec_config.draft_model_config)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")
@pytest.mark.parametrize("architecture", ["linear", "mlp"])
@pytest.mark.parametrize("normalization", ["none", "rms_norm"])
@create_new_process_for_each_test("spawn")
@torch.inference_mode()
def test_probe_is_batch_invariant(tmp_path, monkeypatch, architecture, normalization):
    """With `VLLM_BATCH_INVARIANT=1`, unrelated rows in a batch must not change
    a token's score, eagerly or in a CUDA graph."""
    from vllm.model_executor.determinism.batch_invariant import init_batch_invariance

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    init_batch_invariance()
    hidden, feature = 4096, 512
    generator = torch.Generator().manual_seed(0)
    if architecture == "linear":
        tensors = {"layers.2.weight": torch.randn(2, hidden, generator=generator)}
        extra: dict[str, Any] = {
            "outputs": [{"name": n, "score_type": "logit"} for n in "ab"]
        }
    else:
        tensors = {
            "feature.weight": torch.randn(feature, hidden, generator=generator) * 0.02,
            "feature.bias": torch.randn(feature, generator=generator) * 0.02,
            "readout.weight": torch.randn(1, feature, generator=generator) * 0.02,
            "readout.bias": torch.zeros(1),
        }
        extra = {"compute_dtype": "bfloat16"}
    if normalization == "rms_norm":
        # The norm runs in aten, outside the batch-invariant kernels.
        gain = "layers.2.gain" if architecture == "linear" else "input_norm.weight"
        tensors[gain] = torch.rand(hidden, generator=generator)
        extra["normalization"] = {
            **RMS_NORM,
            "input_dtype": "bfloat16",
            "output_dtype": "bfloat16",
        }
    config = _write_probe(
        tmp_path,
        tensors,
        architecture=architecture,
        tap_ids=["layer.2.input"],
        **extra,
    )
    monitor = load_activation_monitor(config, hidden, NUM_LAYERS, torch.device("cuda"))
    anchors = torch.randn(3, hidden, generator=generator).bfloat16().cuda()
    expected = torch.cat([monitor([row[None]]) for row in anchors])
    for rows in (3, 32, 128, 1024):
        batch = torch.randn(rows, hidden, generator=generator).bfloat16().cuda()
        positions = torch.tensor([0, rows // 2, rows - 1], device="cuda")
        batch[positions] = anchors
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                monitor([batch])
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = monitor([batch])
        eager = monitor([batch])
        graph.replay()
        torch.testing.assert_close(eager[positions], expected, atol=0, rtol=0)
        torch.testing.assert_close(captured[positions], expected, atol=0, rtol=0)
