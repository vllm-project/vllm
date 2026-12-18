# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Activation monitors through `LLM.generate`: scores match the residual stream
that Hugging Face Transformers computes for the same tokens, and a monitor
leaves speculative decoding unchanged."""

import json

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, Qwen3Config

from tests.utils import multi_gpu_marks
from vllm import SamplingParams, TokensPrompt
from vllm.platforms import current_platform

MODEL = "Qwen/Qwen3-0.6B"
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


def _save_probe(path, model):
    """Save a random RMS-normalized linear probe over two residual taps of
    `model`, and return the tapped layers and the probe's tensors."""
    config = AutoConfig.from_pretrained(model).get_text_config()
    hidden = config.hidden_size
    # An early and a late tap.
    tap_layers = (4, config.num_hidden_layers - 8)
    generator = torch.Generator().manual_seed(0)
    tensors = {"bias": torch.randn(NUM_OUTPUTS, generator=generator)}
    for layer in tap_layers:
        tensors[f"layers.{layer}.weight"] = (
            torch.randn(NUM_OUTPUTS, hidden, generator=generator) / hidden**0.5
        )
        tensors[f"layers.{layer}.gain"] = torch.rand(hidden, generator=generator)
    save_file(tensors, str(path / "probe.safetensors"))
    (path / "config.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "architecture": "linear",
                "weights": "probe.safetensors",
                "base_model": {"id": model},
                "tap_ids": [f"layer.{layer}.input" for layer in tap_layers],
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
    return tap_layers, tensors


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    """A random RMS-normalized linear probe over two residual taps of MODEL."""
    path = tmp_path_factory.mktemp("probe")
    return path, *_save_probe(path, MODEL)


def _reference_scores(
    prompt_ids, output_ids, tap_layers, tensors, model_name=MODEL
) -> torch.Tensor:
    """Probe scores from Transformers hidden states. `hidden_states[k]` is the
    residual entering layer k, which is what `layer.k.input` taps."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16
    ).cuda()
    ids = torch.tensor([prompt_ids + output_ids[:-1]], device="cuda")
    with torch.inference_mode():
        hidden_states = model(ids, output_hidden_states=True).hidden_states
    # Token i is predicted from position len(prompt) - 1 + i.
    rows = slice(len(prompt_ids) - 1, None)
    scores = tensors["bias"].cuda().expand(len(output_ids), -1).clone()
    for layer in tap_layers:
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
                "enable_chunked_prefill": True,
                "max_num_batched_tokens": 8,
                "max_num_seqs": 4,
            },
            id="chunked_prefill",
        ),
        pytest.param(
            {"tensor_parallel_size": 2}, id="tp2", marks=multi_gpu_marks(num_gpus=2)
        ),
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
    when drafts are rejected, prefills are chunked or the prompt hits the
    prefix cache, and only requests that opt in get scores."""
    probe_path, tap_layers, tensors = probe
    scored_params = SamplingParams(
        temperature=0, max_tokens=16, return_activation_scores=True
    )
    with vllm_runner(
        MODEL,
        activation_monitor_config={"model": str(probe_path)},
        max_model_len=512,
        gpu_memory_utilization=0.5,
        **llm_kwargs,
    ) as runner:
        outputs = runner.llm.generate(
            PROMPTS, [scored_params, SamplingParams(temperature=0, max_tokens=16)]
        )
        cached = runner.llm.generate(PROMPTS[0], scored_params)[0]

    scored, unscored = (output.outputs[0] for output in outputs)
    if "speculative_config" in llm_kwargs:
        # The scored request must have both accepted and rejected drafts.
        metrics = scored.spec_decode_metrics
        assert metrics is not None
        accepted = sum(j * count for j, count in enumerate(metrics.histogram))
        assert 0 < accepted < metrics.num_verified_tokens
    assert unscored.activation_scores is None
    assert scored.activation_scores.shape == (len(scored.token_ids), NUM_OUTPUTS)
    # The first call cached the prompt's first full block.
    assert cached.num_cached_tokens > 0

    prompt_ids = list(outputs[0].prompt_token_ids)
    for output in (scored, cached.outputs[0]):
        expected = _reference_scores(
            prompt_ids, list(output.token_ids), tap_layers, tensors
        )
        # vLLM and Transformers kernels differ in bf16, so the residuals agree
        # to bf16 precision rather than exactly.
        torch.testing.assert_close(
            torch.from_numpy(output.activation_scores), expected, atol=5e-2, rtol=5e-2
        )


@pytest.mark.parametrize(
    ("model", "speculative_config", "gpu_memory_utilization"),
    [
        pytest.param(
            "Qwen/Qwen3.5-0.8B",
            {"method": "mtp", "num_speculative_tokens": 1},
            0.5,
            id="mtp",
        ),
        # The drafter reads its aux hidden states next to the monitor's.
        pytest.param(
            "Qwen/Qwen3-1.7B",
            {
                "method": "eagle3",
                "model": "AngelSlim/Qwen3-1.7B_eagle3",
                "num_speculative_tokens": 3,
            },
            0.5,
            id="eagle3",
        ),
        pytest.param(
            "Qwen/Qwen3-4B",
            {
                "method": "dflash",
                "model": "z-lab/Qwen3-4B-DFlash-b16",
                "num_speculative_tokens": 3,
                # More drafts once one request finishes.
                "num_speculative_tokens_per_batch_size": [[1, 1, 3], [2, 1024, 2]],
            },
            0.8,
            id="dflash_dynamic",
        ),
        pytest.param(
            "Qwen/Qwen3-4B",
            {
                "method": "dspark",
                "model": "deepseek-ai/dspark_qwen3_4b_block7",
                "num_speculative_tokens": 7,
            },
            0.8,
            id="dspark",
        ),
    ],
)
def test_monitor_leaves_speculative_decoding_unchanged(
    vllm_runner,
    monkeypatch,
    tmp_path,
    model,
    speculative_config,
    gpu_memory_utilization,
):
    """With a monitor, the drafter proposes and the target accepts exactly what
    they would without one, and every request's scores come from the probe's
    own layers, not the drafter's."""
    # Queue both prompts before the first step, so both runs schedule the same
    # batches.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    tap_layers, tensors = _save_probe(tmp_path, model)
    params = SamplingParams(temperature=0, max_tokens=16)
    scored_params = SamplingParams(
        temperature=0, max_tokens=16, return_activation_scores=True
    )
    runs = []
    for monitor, sampling_params in [
        (None, [params, params]),
        ({"model": str(tmp_path)}, [scored_params, scored_params]),
    ]:
        with vllm_runner(
            model,
            activation_monitor_config=monitor,
            speculative_config=speculative_config,
            per_request_spec_decode_metrics="summary",
            max_model_len=512,
            gpu_memory_utilization=gpu_memory_utilization,
            # For the hybrid, multimodal Qwen3.5; the Qwen3 models get vLLM's
            # defaults.
            block_size=None,
            enable_chunked_prefill=None,
            limit_mm_per_prompt={"image": 0, "video": 0},
            # Inductor can compile the two engines' graphs to different
            # kernels, and timing-based kernel choices can differ too; either
            # can flip a near-tie token or a draft. The eager backend keeps
            # CUDA graphs.
            compilation_config={"backend": "eager"},
            enable_flashinfer_autotune=False,
        ) as runner:
            outputs = runner.llm.generate(PROMPTS, sampling_params)
        runs.append(outputs)

    baseline, monitored = ([output.outputs[0] for output in run] for run in runs)
    for expected, actual in zip(baseline, monitored):
        assert actual.token_ids == expected.token_ids
        assert actual.spec_decode_metrics == expected.spec_decode_metrics
    accepted = sum(
        j * count
        for output in monitored
        for j, count in enumerate(output.spec_decode_metrics.histogram)
    )
    assert accepted > 0
    for request in runs[1]:
        output = request.outputs[0]
        expected = _reference_scores(
            list(request.prompt_token_ids),
            list(output.token_ids),
            tap_layers,
            tensors,
            model_name=model,
        )
        # To bf16 precision, as in test_scores_match_residual_stream.
        torch.testing.assert_close(
            torch.from_numpy(output.activation_scores), expected, atol=5e-2, rtol=5e-2
        )


def _reset_peak_memory(worker) -> int:
    torch.accelerator.synchronize()
    torch.accelerator.reset_peak_memory_stats()
    return torch.accelerator.memory_allocated()


def _peak_memory_and_budget(worker) -> tuple[int, int]:
    torch.accelerator.synchronize()
    return torch.accelerator.max_memory_allocated(), worker.peak_activation_memory


def test_profiled_memory_covers_a_fully_scored_batch(
    vllm_runner, monkeypatch, tmp_path
):
    """Scoring gathers every tap's row for each logits row. The memory profile
    must leave room for that when every request of a full batch is scored,
    even when the probe is wide relative to the rest of the step."""
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    hidden, num_layers, num_seqs = 2048, 8, 1024
    model = tmp_path / "model"
    Qwen3Config(
        hidden_size=hidden,
        intermediate_size=hidden,
        num_hidden_layers=num_layers,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        vocab_size=1024,
        architectures=["Qwen3ForCausalLM"],
    ).save_pretrained(model)
    # A tap at every layer input and the final residual.
    probe = tmp_path / "probe"
    probe.mkdir()
    save_file(
        {f"layers.{n}.weight": torch.randn(1, hidden) for n in range(num_layers + 1)},
        str(probe / "probe.safetensors"),
    )
    (probe / "config.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "architecture": "linear",
                "weights": "probe.safetensors",
                "tap_ids": [f"layer.{n}.input" for n in range(num_layers)]
                + ["model.final_residual"],
                "outputs": [{"name": "signal", "score_type": "logit"}],
            }
        )
    )
    with vllm_runner(
        str(model),
        load_format="dummy",
        skip_tokenizer_init=True,
        dtype="bfloat16",
        activation_monitor_config={"model": str(probe)},
        # One step schedules every request, as the profile run does.
        max_num_seqs=num_seqs,
        max_num_batched_tokens=num_seqs,
        max_model_len=64,
        enforce_eager=True,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.3,
    ) as runner:
        [base] = runner.collective_rpc(_reset_peak_memory)
        outputs = runner.llm.generate(
            [TokensPrompt(prompt_token_ids=[i % 1000 + 1]) for i in range(num_seqs)],
            SamplingParams(
                max_tokens=2, ignore_eos=True, return_activation_scores=True
            ),
            use_tqdm=False,
        )
        [(peak, budget)] = runner.collective_rpc(_peak_memory_and_budget)

    for output in outputs:
        assert output.outputs[0].activation_scores.shape == (2, 1)
    assert peak - base <= budget
