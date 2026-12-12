# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Activation monitors in the model runner and the engine config."""

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.v1.worker.test_activation_monitor import (
    CPU,
    HIDDEN,
    NUM_LAYERS,
    _save_checkpoint,
    _write_probe,
)
from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ModelConfig,
    ParallelConfig,
    SpeculativeConfig,
    VllmConfig,
    replace,
)
from vllm.model_executor.layers.activation_monitor import load_activation_monitor
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.v1.outputs import ActivationScores
from vllm.v1.worker.gpu.activation_monitor import (
    ActivationMonitorRunner,
    init_activation_monitor,
)
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers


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


@pytest.mark.parametrize(
    ("num_rows", "cu_num_logits", "req_idx"),
    [
        # The offsets promise a row that the scores array does not hold.
        (0, [0, 1], 0),
        (1, [0, 1, 2], 1),
        # Offsets outside the array.
        (2, [-1, 1], 0),
        # A request the offsets do not cover.
        (1, [0, 1], 1),
    ],
    ids=["no_rows", "truncated", "negative_offset", "missing_offsets"],
)
def test_activation_scores_reject_rows_the_step_lacks(num_rows, cu_num_logits, req_idx):
    """The rows returned must exist, not just be promised by the offsets."""
    scores = ActivationScores(
        scores=np.zeros((num_rows, 2), dtype=np.float32),
        cu_num_logits=np.array(cu_num_logits),
    )
    assert scores.slice_request(req_idx, 1) is None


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
        GPUModelRunner.drafter_aux_hidden_states(with_monitor, aux_hidden_states)
        is None
    )
    assert (
        GPUModelRunner.drafter_aux_hidden_states(without_monitor, aux_hidden_states)
        is aux_hidden_states
    )


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Forward graph timing requires CUDA."
)
def test_drafter_timing_runs_with_a_monitor(tmp_path):
    """`vllm bench forward` hands the timed drafter the aux hidden states the
    runner would: none for EAGLE-1, whose drafter rejects any it is given, so a
    monitor's taps would fail the run."""
    hidden = 256
    config = dict(
        architectures=["LlamaForCausalLM"],
        model_type="llama",
        hidden_size=hidden,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=1024,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        dtype="bfloat16",
    )
    target, draft, probe = (tmp_path / name for name in ("target", "draft", "probe"))
    for path, overrides in [
        (target, {}),
        (draft, {"architectures": ["EagleLlamaForCausalLM"], "num_hidden_layers": 1}),
    ]:
        path.mkdir()
        (path / "config.json").write_text(json.dumps(config | overrides))
    probe.mkdir()
    _write_probe(
        probe,
        {f"layers.{n}.weight": torch.randn(1, hidden) for n in (1, 2)},
        architecture="linear",
        tap_ids=["layer.1.input", "layer.2.input"],
    )
    output = tmp_path / "output.json"
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "bench",
        "forward",
        "--model",
        str(target),
        "--skip-tokenizer-init",
        "--speculative-config",
        json.dumps(
            {
                "method": "eagle",
                "model": str(draft),
                "num_speculative_tokens": 3,
            }
        ),
        "--activation-monitor-config",
        json.dumps({"model": str(probe)}),
        "--max-model-len",
        "2048",
        "--max-num-batched-tokens",
        "256",
        "--gpu-memory-utilization",
        "0.2",
        "--kv-len-jitter",
        "0",
        "--case",
        "verify=4*4@128:3",
        "--iters",
        "3",
        "--samples",
        "2",
        "--output-json",
        str(output),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    for row in json.loads(output.read_text()):
        (rank,) = row["ranks"]
        assert rank["timing_scope"] == "target_sampler_and_drafter"
        assert rank["drafter"]["num_draft_tokens"] == 3
        assert rank["drafter"]["graph_matches_eager"]
        assert rank["drafter"]["valid_token_ids"]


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
            "support only DFlash, DSpark and EAGLE-3",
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


def test_compile_factors_name_a_monitor_only_when_configured(tmp_path, gpu_platform):
    """Without a monitor the compile hash, and the FlashInfer autotune key
    built from the same factors, stay as they are without this feature."""
    with_monitor = _monitor_vllm_config(tmp_path)
    without_monitor = replace(with_monitor, activation_monitor_config=None)
    assert "activation_monitor" not in without_monitor.compile_factors()
    factors = with_monitor.compile_factors()
    assert factors.pop("activation_monitor") == (
        with_monitor.activation_monitor_config.compile_factors()
    )
    assert factors == without_monitor.compile_factors()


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
    with pytest.raises(
        NotImplementedError, match="support only DFlash, DSpark and EAGLE-3"
    ):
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
