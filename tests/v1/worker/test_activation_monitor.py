# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import hashlib
import json

import huggingface_hub
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import Qwen2Config, Qwen3Config

from tests.utils import create_new_process_for_each_test
from vllm.config import (
    ActivationMonitorConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.layers.activation_monitor import load_activation_monitor
from vllm.sampling_params import SamplingParams
from vllm.v1.outputs import ActivationScores
from vllm.v1.worker.gpu.activation_monitor import ActivationMonitorRunner
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    set_eagle3_aux_hidden_state_layers,
)

HIDDEN = 8
NUM_LAYERS = 4
CPU = torch.device("cpu")


def _write_probe(path, tensors, sidecar=None, **config):
    save_file(tensors, str(path / "probe.safetensors"))
    config = {
        "format_version": 1,
        "weights": "probe.safetensors",
        "outputs": [{"name": "a", "score_type": "logit"}],
        **config,
    }
    (path / "config.json").write_text(json.dumps(config))
    return ActivationMonitorConfig(model=str(path), sidecar=sidecar)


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
    with pytest.raises(ValueError, match="do not match"):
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
    with pytest.raises(ValueError, match="exceeds"):
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)


def test_linear_probe_folds_per_tap_standardization(tmp_path):
    torch.manual_seed(0)
    weight, mean, scale = (
        torch.randn(2, HIDDEN),
        torch.randn(HIDDEN),
        torch.rand(HIDDEN),
    )
    config = _write_probe(
        tmp_path,
        {
            "layers.2.weight": weight,
            "layers.2.mean": mean,
            "layers.2.scale": scale,
        },
        architecture="linear",
        tap_ids=["layer.2.input"],
        outputs=[
            {"name": "a", "score_type": "logit"},
            {"name": "b", "score_type": "logit"},
        ],
        normalization={"type": "per_tap_standardization"},
    )

    monitor = load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)

    x = torch.randn(5, HIDDEN)
    expected = ((x - mean) * scale) @ weight.T
    torch.testing.assert_close(monitor([x]), expected, atol=1e-5, rtol=1e-5)


RMS_NORM = {
    "type": "rms_norm",
    "epsilon": 1e-6,
    "input_dtype": "float32",
    "output_dtype": "float32",
}


@pytest.mark.parametrize(
    "normalization, match",
    [
        ({"type": "rms_norm", "epsilon": 1e-6}, "input_dtype"),
        ({**RMS_NORM, "output_dtype": "float64"}, "output_dtype"),
        ({k: v for k, v in RMS_NORM.items() if k != "epsilon"}, "epsilon"),
        ({**RMS_NORM, "epsilon": 0.0}, "epsilon"),
    ],
)
def test_rms_norm_requires_training_dtypes(tmp_path, normalization, match):
    with pytest.raises(Exception, match=match):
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


def test_linear_probe_rms_norm(tmp_path):
    torch.manual_seed(0)
    weight, gain = torch.randn(1, HIDDEN), torch.rand(HIDDEN)
    config = _write_probe(
        tmp_path,
        {"layers.3.weight": weight, "layers.3.gain": gain},
        architecture="linear",
        tap_ids=["layer.3.input"],
        normalization=RMS_NORM,
    )

    monitor = load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)

    x = torch.randn(4, HIDDEN)
    expected = F.rms_norm(x, (HIDDEN,), gain, 1e-6) @ weight.T
    torch.testing.assert_close(monitor([x]), expected)


def test_mlp_probe(tmp_path):
    torch.manual_seed(0)
    tensors = {
        "input_norm.weight": torch.rand(HIDDEN),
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
        normalization=RMS_NORM,
    )

    monitor = load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)

    x = torch.randn(4, HIDDEN).to(torch.bfloat16)
    normed = F.rms_norm(x.float(), (HIDDEN,), tensors["input_norm.weight"], 1e-6)
    features = F.gelu(
        F.linear(normed, tensors["feature.weight"], tensors["feature.bias"])
    )
    expected = F.linear(features, tensors["readout.weight"], tensors["readout.bias"])
    torch.testing.assert_close(monitor([x]), expected)


MINGRU = dict(
    architecture="mingru",
    tap_ids=["layer.2.input"],
    hidden_size=HIDDEN,
    feature_size=16,
    memory_size=4,
    input_dtype="bfloat16",
    compute_dtype="bfloat16",
)


def _mingru_tensors():
    return {
        "input_norm.weight": torch.rand(HIDDEN),
        "feature.weight": torch.randn(16, HIDDEN),
        "feature.bias": torch.randn(16),
        "memory.input_norm.weight": torch.rand(16),
        "memory.gate.weight": torch.randn(4, 16),
        "memory.gate.bias": torch.randn(4),
        "memory.candidate.weight": torch.randn(4, 16),
        "memory.candidate.bias": torch.randn(4),
        "readout.weight": torch.randn(1, 4),
        "readout.bias": torch.randn(1),
    }


def test_mingru_probe_exports_features(tmp_path):
    torch.manual_seed(0)
    tensors = _mingru_tensors()
    config = _write_probe(tmp_path, tensors, sidecar="ipc:///tmp/scorer", **MINGRU)

    monitor = load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)

    assert monitor.exports_features
    x = torch.randn(4, HIDDEN).to(torch.bfloat16)
    normed = F.rms_norm(x.float(), (HIDDEN,), tensors["input_norm.weight"], 1e-6)
    expected = F.gelu(
        F.linear(
            normed.to(torch.bfloat16),
            tensors["feature.weight"].to(torch.bfloat16),
            tensors["feature.bias"].to(torch.bfloat16),
        )
    )
    torch.testing.assert_close(monitor([x]), expected)


@pytest.mark.parametrize(
    ("architecture", "sidecar"), [("mingru", None), ("mlp", "ipc:///tmp/scorer")]
)
def test_sidecar_is_required_exactly_for_mingru(tmp_path, architecture, sidecar):
    config = {**MINGRU, "architecture": architecture}
    with pytest.raises(ValueError, match="sidecar"):
        _write_probe(tmp_path, _mingru_tensors(), sidecar=sidecar, **config)


@pytest.mark.parametrize(
    ("name", "shape"), [("memory.gate.weight", (4, 15)), ("readout.weight", (2, 4))]
)
def test_mingru_probe_checks_scorer_tensors(tmp_path, name, shape):
    tensors = {**_mingru_tensors(), name: torch.randn(shape)}
    config = _write_probe(tmp_path, tensors, sidecar="ipc:///tmp/scorer", **MINGRU)
    with pytest.raises(ValueError, match=name):
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)


def test_probe_rejects_mismatched_model(tmp_path):
    config = _write_probe(
        tmp_path,
        {"layers.9.weight": torch.randn(1, HIDDEN)},
        architecture="linear",
        tap_ids=["layer.9.input"],
    )
    with pytest.raises(ValueError, match="exceed"):
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)
    with pytest.raises(ValueError, match=r"expected \(1, 16\)"):
        load_activation_monitor(config, HIDDEN * 2, 16, CPU)


@pytest.mark.parametrize(
    ("tensors", "num_outputs"),
    [
        ({"layers.1.weight": torch.randn(2, HIDDEN)}, 1),
        # A one-column weight must not pass by broadcasting the default bias.
        ({"layers.1.weight": torch.randn(1, HIDDEN)}, 2),
        ({"layers.1.weight": torch.randn(2, HIDDEN), "bias": torch.randn(1)}, 2),
    ],
)
def test_probe_rejects_output_count_mismatch(tmp_path, tensors, num_outputs):
    config = _write_probe(
        tmp_path,
        tensors,
        architecture="linear",
        tap_ids=["layer.1.input"],
        outputs=[{"name": str(i), "score_type": "logit"} for i in range(num_outputs)],
    )
    with pytest.raises(ValueError, match="shape"):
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


def test_mlp_probe_rejects_unknown_normalization(tmp_path):
    config = _write_probe(
        tmp_path,
        {
            "input_norm.weight": torch.rand(HIDDEN),
            "feature.weight": torch.randn(16, HIDDEN),
            "feature.bias": torch.randn(16),
            "readout.weight": torch.randn(1, 16),
            "readout.bias": torch.randn(1),
        },
        architecture="mlp",
        tap_ids=["layer.2.input"],
        normalization={"type": "rmsnorm"},
    )
    with pytest.raises(ValueError, match="Unsupported MLP probe normalization"):
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)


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
        with pytest.raises(ValueError, match="revision"):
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
    with pytest.raises(ValueError, match="revision"):
        config.verify_with_model_config(model_config)
    config.verify_with_model_config(
        ModelConfig(MODEL_ID, revision=COMMIT, skip_tokenizer_init=True)
    )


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
    else:
        with pytest.raises(ValueError, match="to a commit"):
            ActivationMonitorConfig(model="org/probe", revision=revision)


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


@pytest.mark.parametrize("weights", ["../probe.safetensors", "/etc/passwd", ""])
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
    with pytest.raises(Exception, match="inside the probe directory"):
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
    with pytest.raises(ValueError, match="not finite"):
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)


@pytest.mark.parametrize(
    ("tensors", "config"),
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
        ),
        # Folding the scale into the weight overflows float32.
        (
            {
                "layers.1.weight": torch.full((1, HIDDEN), 1e20),
                "layers.1.mean": torch.zeros(HIDDEN),
                "layers.1.scale": torch.full((HIDDEN,), 1e20),
            },
            {
                "architecture": "linear",
                "normalization": {"type": "per_tap_standardization"},
            },
        ),
    ],
)
def test_probe_rejects_weights_that_overflow(tmp_path, tensors, config):
    config = _write_probe(tmp_path, tensors, tap_ids=["layer.1.input"], **config)
    with pytest.raises(ValueError, match="not finite in torch.float"):
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)


def test_probe_rejects_duplicate_output_names(tmp_path):
    with pytest.raises(Exception, match="unique names"):
        _write_probe(
            tmp_path,
            {"layers.1.weight": torch.randn(2, HIDDEN)},
            architecture="linear",
            tap_ids=["layer.1.input"],
            outputs=[
                {"name": "a", "score_type": "logit"},
                {"name": "a", "score_type": "logit"},
            ],
        )


def test_activation_scores_slice_by_logits_row():
    # Request 0 verified two drafts (3 logits rows), request 1 decoded one.
    scores = ActivationScores(
        scores=np.arange(8, dtype=np.float32).reshape(4, 2),
        cu_num_logits=np.array([0, 3, 4]),
    )
    # Only the first two of request 0's tokens were accepted.
    np.testing.assert_array_equal(scores.slice_request(0, 2, 2), [[0, 1], [2, 3]])
    np.testing.assert_array_equal(scores.slice_request(1, 1, 2), [[6, 7]])
    # More tokens than logits rows, or the wrong width, is malformed.
    assert scores.slice_request(1, 2, 2) is None
    assert scores.slice_request(0, 1, 3) is None


def test_dflash_and_monitor_share_residual_taps(tmp_path, dist_init):
    """The drafter keeps its original tap order around an extra probe tap."""
    from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

    config = Qwen3Config(
        architectures=["Qwen3ForCausalLM"],
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        vocab_size=128,
        max_position_embeddings=128,
    )
    target_path, draft_path = tmp_path / "target", tmp_path / "draft"
    config.save_pretrained(target_path)
    config.architectures = ["DFlashDraftModel"]
    config.dflash_config = {"target_layer_ids": [0, 2], "block_size": 4}
    config.save_pretrained(draft_path)
    model_config = ModelConfig(str(target_path), skip_tokenizer_init=True)
    spec_config = SpeculativeConfig(
        model=str(draft_path),
        method="dflash",
        num_speculative_tokens=3,
        target_model_config=model_config,
        target_parallel_config=ParallelConfig(),
    )
    vllm_config = VllmConfig(model_config=model_config)
    with set_current_vllm_config(vllm_config):
        model = Qwen3ForCausalLM(vllm_config=vllm_config)

    indices = set_eagle3_aux_hidden_state_layers(
        model, spec_config, additional_layers=(2, 3)
    )
    assert model.model.aux_hidden_state_layers == (1, 2, 3)
    assert indices == ((0, 2), (1, 2))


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
    num_sampled = torch.ones(2, dtype=torch.int32)
    scored, unscored = batch.req_ids

    runner.add_request(unscored, SamplingParams())
    assert runner.score(aux_hidden_states, batch, num_sampled) is None

    runner.add_request(scored, SamplingParams(return_activation_scores=True))
    scores, cu_num_logits = runner.score(aux_hidden_states, batch, num_sampled)
    expected = runner.monitor([h[batch.logits_indices] for h in aux_hidden_states])
    torch.testing.assert_close(scores, expected, atol=0, rtol=0)
    torch.testing.assert_close(cu_num_logits, batch.cu_num_logits)

    runner.remove_request(scored)
    assert runner.score(aux_hidden_states, batch, num_sampled) is None


def test_runner_captures_every_row_with_device_starts(tmp_path):
    """A sidecar monitor projects every scheduled row of every generation
    request and takes each request's first position from the device
    positions, which async scheduling with drafts can move below the CPU
    count."""
    config = _write_probe(
        tmp_path, _mingru_tensors(), sidecar="ipc:///tmp/scorer", **MINGRU
    )
    runner = ActivationMonitorRunner(
        load_activation_monitor(config, HIDDEN, NUM_LAYERS, CPU)
    )
    batch = InputBatch.make_dummy(2, 6, InputBuffers(4, 8, CPU))
    aux_hidden_states = [torch.randn(6, HIDDEN).to(torch.bfloat16)]
    assert runner.capture(aux_hidden_states, batch) is None

    for req_id in batch.req_ids:
        runner.add_request(req_id, SamplingParams())
    starts = (10, 3)
    for (start, end), first in zip(
        zip(batch.query_start_loc_np, batch.query_start_loc_np[1:]), starts
    ):
        batch.positions[start:end] = torch.arange(first, first + end - start)
    captured = runner.capture(aux_hidden_states, batch)

    assert captured is not None
    torch.testing.assert_close(
        captured.rows, runner.monitor(aux_hidden_states), atol=0, rtol=0
    )
    assert captured.token_starts.tolist() == list(starts)
    np.testing.assert_array_equal(captured.query_start_loc, batch.query_start_loc_np)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a CUDA device")
@pytest.mark.parametrize("architecture", ["linear", "mlp"])
@create_new_process_for_each_test("spawn")
@torch.inference_mode()
def test_probe_is_batch_invariant(tmp_path, monkeypatch, architecture):
    """With `VLLM_BATCH_INVARIANT=1`, unrelated rows in a batch must not change
    a token's score, eagerly or in a CUDA graph."""
    from vllm.model_executor.determinism.batch_invariant import init_batch_invariance

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    init_batch_invariance()
    hidden, feature = 4096, 512
    generator = torch.Generator().manual_seed(0)
    if architecture == "linear":
        tensors = {"layers.2.weight": torch.randn(2, hidden, generator=generator)}
        extra = {"outputs": [{"name": n, "score_type": "logit"} for n in "ab"]}
    else:
        tensors = {
            "feature.weight": torch.randn(feature, hidden, generator=generator) * 0.02,
            "feature.bias": torch.randn(feature, generator=generator) * 0.02,
            "readout.weight": torch.randn(1, feature, generator=generator) * 0.02,
            "readout.bias": torch.zeros(1),
        }
        extra = {"compute_dtype": "bfloat16"}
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
