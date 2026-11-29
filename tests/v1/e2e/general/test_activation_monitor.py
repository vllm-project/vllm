# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Activation monitor scores through `LLM.generate`, checked against the
residual stream that Hugging Face Transformers computes for the same tokens."""

import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM

from vllm import SamplingParams
from vllm.exceptions import VLLMValidationError
from vllm.platforms import current_platform

MODEL = "Qwen/Qwen3-0.6B"
TAP_LAYERS = (4, 20)
NUM_OUTPUTS = 2
EPSILON = 1e-6
PROMPTS = [
    (
        "the quick brown fox jumps over the lazy dog "
        "the quick brown cat jumps over the lazy"
    ),
    "The capital of France is",
]

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Activation monitors need a GPU"
)


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    """A random RMS-normalized linear probe over two residual taps."""
    hidden = 1024
    generator = torch.Generator().manual_seed(0)
    tensors = {"bias": torch.randn(NUM_OUTPUTS, generator=generator)}
    for layer in TAP_LAYERS:
        tensors[f"layers.{layer}.weight"] = (
            torch.randn(NUM_OUTPUTS, hidden, generator=generator) / hidden**0.5
        )
        tensors[f"layers.{layer}.gain"] = torch.rand(hidden, generator=generator)
    path = tmp_path_factory.mktemp("probe")
    save_file(tensors, str(path / "probe.safetensors"))
    (path / "config.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "architecture": "linear",
                "weights": "probe.safetensors",
                "base_model": {"id": MODEL},
                "tap_ids": [f"layer.{layer}.input" for layer in TAP_LAYERS],
                "outputs": [
                    {"name": f"signal_{i}", "score_type": "logit"}
                    for i in range(NUM_OUTPUTS)
                ],
                "normalization": {
                    "type": "rms_norm",
                    "epsilon": EPSILON,
                    "input_dtype": "float32",
                    "output_dtype": "float32",
                },
            }
        )
    )
    return path, tensors


def _reference_scores(prompt_ids, output_ids, tensors) -> torch.Tensor:
    """Probe scores from Transformers hidden states. `hidden_states[k]` is the
    residual entering layer k, which is what `layer.k.input` taps."""
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
    ids = torch.tensor([prompt_ids + output_ids[:-1]], device="cuda")
    with torch.inference_mode():
        hidden_states = model(ids, output_hidden_states=True).hidden_states
    # Token i is predicted from position len(prompt) - 1 + i.
    rows = slice(len(prompt_ids) - 1, None)
    scores = tensors["bias"].cuda().expand(len(output_ids), -1).clone()
    for layer in TAP_LAYERS:
        x = hidden_states[layer][0, rows].float()
        gain = tensors[f"layers.{layer}.gain"].cuda()
        x = F.rms_norm(x, (x.shape[-1],), gain, EPSILON)
        scores += x @ tensors[f"layers.{layer}.weight"].cuda().T
    del model
    torch.accelerator.empty_cache()
    return scores.cpu()


@pytest.mark.parametrize(
    "llm_kwargs",
    [
        pytest.param({"enforce_eager": True}, id="eager"),
        pytest.param({"enforce_eager": False}, id="cuda_graph"),
        pytest.param(
            {
                "speculative_config": {
                    "method": "ngram",
                    "num_speculative_tokens": 3,
                    "prompt_lookup_max": 4,
                    "prompt_lookup_min": 2,
                },
                "per_request_spec_decode_metrics": "summary",
            },
            id="ngram_spec_decode",
        ),
    ],
)
def test_scores_match_residual_stream(vllm_runner, probe, llm_kwargs):
    """Each score row comes from the position that predicted its token, also
    when drafts are rejected, and only requests that opt in get scores."""
    probe_path, tensors = probe
    with vllm_runner(
        MODEL,
        activation_monitor_config={"model": str(probe_path)},
        max_model_len=512,
        gpu_memory_utilization=0.5,
        **llm_kwargs,
    ) as runner:
        outputs = runner.llm.generate(
            PROMPTS,
            [
                SamplingParams(
                    temperature=0, max_tokens=16, return_activation_scores=True
                ),
                SamplingParams(temperature=0, max_tokens=16),
            ],
        )

    scored, unscored = (output.outputs[0] for output in outputs)
    if "speculative_config" in llm_kwargs:
        # The scored request must have both accepted and rejected drafts.
        metrics = scored.spec_decode_metrics
        assert metrics is not None
        accepted = sum(j * count for j, count in enumerate(metrics.histogram))
        assert 0 < accepted < metrics.num_verified_tokens
    assert unscored.activation_scores is None
    assert scored.activation_scores.shape == (len(scored.token_ids), NUM_OUTPUTS)

    expected = _reference_scores(
        list(outputs[0].prompt_token_ids), list(scored.token_ids), tensors
    )
    # vLLM and Transformers kernels differ in bf16, so the residuals agree to
    # bf16 precision rather than exactly.
    torch.testing.assert_close(
        torch.from_numpy(scored.activation_scores), expected, atol=5e-2, rtol=5e-2
    )


def test_rejects_kv_transfer(probe):
    """A prefill instance samples the first token, so a decode instance would
    return one score row too few."""
    from vllm.engine.arg_utils import EngineArgs

    probe_path, _ = probe
    args = EngineArgs(
        model=MODEL,
        activation_monitor_config={"model": str(probe_path)},
        kv_transfer_config={"kv_connector": "ExampleConnector", "kv_role": "kv_both"},
    )
    with pytest.raises(NotImplementedError, match="KV transfer"):
        args.create_engine_config()


def test_allows_local_kv_offloading(probe):
    """--kv-offloading-size synthesizes a KV connector, but every token is
    still sampled locally."""
    from vllm.engine.arg_utils import EngineArgs

    probe_path, _ = probe
    config = EngineArgs(
        model=MODEL,
        activation_monitor_config={"model": str(probe_path)},
        kv_offloading_size=1,
    ).create_engine_config()
    assert config.kv_transfer_config is not None


def test_rejects_kv_sharing_fast_prefill(probe):
    """The fast-prefill forward returns no aux hidden states."""
    from vllm.engine.arg_utils import EngineArgs

    probe_path, _ = probe
    args = EngineArgs(
        model=MODEL,
        activation_monitor_config={"model": str(probe_path)},
        kv_sharing_fast_prefill=True,
    )
    with pytest.raises(NotImplementedError, match="fast-prefill"):
        args.create_engine_config()


MINGRU_TAP, FEATURES, MEMORY = 14, 16, 8


@pytest.fixture(scope="module")
def mingru_probe(tmp_path_factory):
    """A random minGRU probe, whose recurrence runs in the sidecar scorer.
    Weights are scaled by fan-in, as a trained probe's would be, so bf16
    differences in the residual are not amplified into the scores."""
    hidden = 1024
    generator = torch.Generator().manual_seed(0)

    def randn(*shape, scale=1.0):
        return torch.randn(*shape, generator=generator) * scale

    tensors = {
        "input_norm.weight": torch.rand(hidden, generator=generator),
        "feature.weight": randn(FEATURES, hidden, scale=hidden**-0.5),
        "feature.bias": randn(FEATURES),
        "memory.input_norm.weight": torch.rand(FEATURES, generator=generator),
        "memory.gate.weight": randn(MEMORY, FEATURES, scale=FEATURES**-0.5),
        "memory.gate.bias": randn(MEMORY),
        "memory.candidate.weight": randn(MEMORY, FEATURES, scale=FEATURES**-0.5),
        "memory.candidate.bias": randn(MEMORY),
        "readout.weight": randn(1, MEMORY, scale=MEMORY**-0.5),
        "readout.bias": randn(1),
    }
    path = tmp_path_factory.mktemp("mingru")
    save_file(tensors, str(path / "probe.safetensors"))
    (path / "config.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "architecture": "mingru",
                "weights": "probe.safetensors",
                "base_model": {"id": MODEL},
                "tap_ids": [f"layer.{MINGRU_TAP}.input"],
                "outputs": [{"name": "signal", "score_type": "logit"}],
                "hidden_size": hidden,
                "feature_size": FEATURES,
                "memory_size": MEMORY,
                "input_dtype": "bfloat16",
                "compute_dtype": "bfloat16",
            }
        )
    )
    return path, tensors


class _Scorer:
    """The sidecar scorer's store and ingest loop, on a background thread."""

    def __init__(self, probe_path, address):
        import asyncio
        import threading

        from vllm.activation_monitors.scorer import (
            ScoreStore,
            _ingest,
            load_scorer_probe,
        )

        recurrence, outputs, digest = load_scorer_probe(str(probe_path), None, address)
        self.store = ScoreStore(recurrence, "probe", outputs, digest, True)
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.ingest = asyncio.run_coroutine_threadsafe(
            _ingest(self.store, address), self.loop
        )

    def scores(self, rid):
        """Wait for the request to finish and return its status and scores
        for every position."""
        import asyncio

        from fastapi import HTTPException

        async def read():
            while True:
                try:
                    entry = self.store.resolve(rid)
                    break
                except HTTPException:
                    await asyncio.sleep(0.05)
            while not entry.done:
                await entry.changed.wait()
            return entry.status, entry.scores[: entry.next_pos].copy()

        return asyncio.run_coroutine_threadsafe(read(), self.loop).result(60)

    def close(self):
        self.ingest.cancel()
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()


def _sidecar_reference(sequences, tensors, recurrence) -> list[torch.Tensor]:
    """Scores for every position of each `prompt + output[:-1]`, from the
    Transformers residual at the tap."""
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda()
    weight = tensors["feature.weight"].cuda().to(torch.bfloat16)
    bias = tensors["feature.bias"].cuda().to(torch.bfloat16)
    gain = tensors["input_norm.weight"].cuda()
    references = []
    for ids in sequences:
        with torch.inference_mode():
            hidden_states = model(
                torch.tensor([ids], device="cuda"), output_hidden_states=True
            ).hidden_states
        x = hidden_states[MINGRU_TAP][0].float()
        x = F.rms_norm(x, (x.shape[-1],), gain, EPSILON).to(torch.bfloat16)
        features = F.gelu(F.linear(x, weight, bias))
        references.append(recurrence.scan(features.cpu(), recurrence.initial_state()))
    del model
    torch.accelerator.empty_cache()
    return references


@pytest.mark.parametrize(
    "llm_kwargs, env",
    [
        pytest.param({"enforce_eager": True}, {}, id="eager"),
        pytest.param(
            {
                "enforce_eager": False,
                "enable_chunked_prefill": True,
                "max_num_batched_tokens": 16,
                "max_num_seqs": 4,
            },
            {"VLLM_GPU_SYNC_CHECK": "error"},
            id="cuda_graph_chunked_prefill",
        ),
        pytest.param(
            {
                "async_scheduling": True,
                "speculative_config": {
                    "method": "ngram",
                    "num_speculative_tokens": 3,
                    "prompt_lookup_max": 4,
                    "prompt_lookup_min": 2,
                },
                "per_request_spec_decode_metrics": "summary",
            },
            {},
            id="ngram_async_scheduling",
        ),
        pytest.param(
            {
                "num_gpu_blocks_override": 12,
                "max_model_len": 128,
                "disable_log_stats": False,
            },
            {},
            id="preemption",
        ),
    ],
)
def test_sidecar_scores_every_position_once(
    vllm_runner, mingru_probe, monkeypatch, tmp_path, llm_kwargs, env
):
    """The scorer sees every prompt and output position once and in order:
    across chunked prefill, rejected drafts and preemption, its scores match
    the recurrence over the Transformers residual stream."""
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    probe_path, tensors = mingru_probe
    address = f"ipc://{tmp_path}/scorer.sock"
    scorer = _Scorer(probe_path, address)
    num_requests = 8 if "num_gpu_blocks_override" in llm_kwargs else 2
    prompts = (PROMPTS * num_requests)[:num_requests]
    try:
        with vllm_runner(
            MODEL,
            activation_monitor_config={"model": str(probe_path), "sidecar": address},
            **{"max_model_len": 512, "gpu_memory_utilization": 0.5, **llm_kwargs},
        ) as runner:
            outputs = runner.llm.generate(
                prompts, SamplingParams(temperature=0, max_tokens=48, ignore_eos=True)
            )
            # The engine has no inline scores to return in sidecar mode.
            with pytest.raises(VLLMValidationError, match="sidecar"):
                runner.llm.generate(
                    PROMPTS[0], SamplingParams(return_activation_scores=True)
                )
            if "num_gpu_blocks_override" in llm_kwargs:
                preemptions = next(
                    m.value
                    for m in runner.llm.get_metrics()
                    if m.name == "vllm:num_preemptions"
                )
        results = [scorer.scores(output.request_id) for output in outputs]
    finally:
        scorer.close()

    if "speculative_config" in llm_kwargs:
        spec = outputs[0].outputs[0].spec_decode_metrics
        accepted = sum(j * count for j, count in enumerate(spec.histogram))
        assert 0 < accepted < spec.num_verified_tokens
    if "num_gpu_blocks_override" in llm_kwargs:
        assert preemptions > 0
    sequences = [
        list(o.prompt_token_ids) + list(o.outputs[0].token_ids[:-1]) for o in outputs
    ]
    expected = _sidecar_reference(sequences, tensors, scorer.store.recurrence)
    for (status, scores), reference in zip(results, expected):
        assert status == "completed"
        # The residuals agree to bf16 precision, as in the inline test above.
        torch.testing.assert_close(
            torch.from_numpy(scores), reference, atol=5e-2, rtol=5e-2
        )
