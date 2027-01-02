# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, field
from typing import Any

import pytest
import torch

from tests.models.utils import check_logprobs_close
from tests.utils import multi_gpu_only, single_gpu_only
from vllm import SamplingParams
from vllm.config import CompilationConfig, VllmConfig, replace
from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform

from ..utils import (
    compute_acceptance_len,
    compute_acceptance_rate,
    evaluate_llm_for_gsm8k,
    get_test_prompts,
    greedy_sampling,
    stochastic_sampling,
)


# Tomas R: TODO: Improve naming of this class and
# assert_draft_model_correctness and move to common SD test utils
@dataclass(slots=True)
class ArgsTest:
    target_model: str
    draft_model: str
    sampling_config: SamplingParams
    num_speculative_tokens: int
    expected_acceptance_rate: float
    expected_acceptance_len: float
    expected_gsm8k_accuracy: float = 0.0  # skip by default
    # Defaults
    method: str = "draft_model"
    enforce_eager: bool = False
    target_tensor_parallel_size: int = 1
    draft_tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    max_model_len: int = 2048
    gpu_memory_utilization: float | None = 0.5
    # Doubling 100 to 200 reduces sampling standard error by about 29%.
    num_prompts: int = 200
    max_num_seqs: int = 100
    enable_prefix_caching: bool | None = None
    enable_adaptive_verification: bool = False
    chat_template_kwargs: dict | None = None
    reject_full_acceptance: bool = False
    engine_kwargs: dict[str, Any] = field(default_factory=dict)


def some_high_acceptance_metrics() -> dict:
    return {
        "sampling_config": greedy_sampling(),
        "num_speculative_tokens": 3,
        "expected_acceptance_len": 3.4,  # ref: 3.75
        "expected_acceptance_rate": 0.8,  # ref: 0.9
    }


@single_gpu_only
def test_draft_decode_padding_after_skipped_drafts(vllm_runner, monkeypatch):
    """A smaller batch can reuse a draft graph after a step that skipped drafts."""
    # Queue each whole batch before the scheduler takes its first step.
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    model = "Qwen/Qwen3-0.6B"
    with vllm_runner(
        model,
        max_model_len=256,
        max_num_seqs=8,
        enable_prefix_caching=False,
        disable_log_stats=False,
        compilation_config={
            "mode": 0,
            "cudagraph_mode": "FULL_DECODE_ONLY",
            "decode_cudagraph_capture_request_sizes": [1, 2, 4, 8],
        },
        speculative_config={
            "method": "draft_model",
            "model": model,
            "num_speculative_tokens": 2,
            "draft_sample_method": "greedy",
            "enable_adaptive_verification": False,
        },
    ) as runner:
        # Skipping drafts leaves -1 in all eight rows. The next draft prefill
        # updates seven rows before decode replays the eight-request graph.
        for size, limit in [(8, 1), (7, 4)]:
            outputs = runner.llm.generate(
                ["The capital of France is"] * size,
                SamplingParams(temperature=0, max_tokens=limit, ignore_eos=True),
            )
            assert len(outputs) == size
            for output in outputs:
                assert output.outputs[0].finish_reason == "length"
                assert len(output.outputs[0].token_ids) == limit
        assert compute_acceptance_rate(runner.llm.get_metrics()) > 0


@single_gpu_only
def test_draft_temperature_scale_handles_mixed_target_temperatures(
    vllm_runner, monkeypatch
):
    """Identity scaling preserves seeded output, half scaling changes acceptance
    and greedy requests are unaffected by scaling."""
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    model = "Qwen/Qwen3-0.6B"
    prompts = [
        "The capital of France is",
        "Write a short story about a robot:",
        "Explain why the sky is blue:",
        "The first ten prime numbers are",
    ]
    temperatures = [0.0, 0.5, 1.0, 1.5]
    params = [
        SamplingParams(temperature=t, seed=42 + i, max_tokens=32, ignore_eos=True)
        for i, t in enumerate(temperatures)
    ]
    results = []
    acceptance_rates = []
    for scale in (None, 1.0, 0.5):
        options = {} if scale is None else {"draft_temperature_scale": scale}
        with vllm_runner(
            model,
            max_model_len=256,
            max_num_seqs=4,
            speculative_config={
                "method": "draft_model",
                "model": model,
                "num_speculative_tokens": 3,
                "draft_sample_method": "probabilistic",
                **options,
            },
            disable_log_stats=False,
        ) as runner:
            outputs = runner.llm.generate(prompts, params)
            results.append([list(out.outputs[0].token_ids) for out in outputs])
            acceptance_rates.append(compute_acceptance_rate(runner.llm.get_metrics()))
    assert results[0] == results[1]
    assert results[2][0] == results[0][0]
    assert acceptance_rates[0] == acceptance_rates[1]
    assert 0 < acceptance_rates[2] < acceptance_rates[0]
    assert [p.temperature for p in params] == temperatures


cases = [
    # Same model for draft and target, greedy sampling.
    ArgsTest(
        target_model="Qwen/Qwen3-0.6B",
        draft_model="Qwen/Qwen3-0.6B",
        sampling_config=greedy_sampling(),
        num_speculative_tokens=3,  # K
        expected_acceptance_len=0.98 * (3 + 1),  # epsilon discount of K + 1
        expected_acceptance_rate=0.98,  # slight epsilon
        expected_gsm8k_accuracy=0.25,  # ref: 35-40%
    ),
    # Smaller draft model, stochastic sampling.
    ArgsTest(
        target_model="Qwen/Qwen3-1.7B",
        draft_model="Qwen/Qwen3-0.6B",
        sampling_config=stochastic_sampling(),
        num_speculative_tokens=3,
        expected_acceptance_len=3.4,  # ref: 3.7
        expected_acceptance_rate=0.80,  # ref: 0.90
        expected_gsm8k_accuracy=0.5,  # ref: 60%. Note gsm8k always runs greedy sampling
    ),
]


@pytest.mark.parametrize("args", cases)
@single_gpu_only
def test_draft_model_correctness(args: ArgsTest, vllm_runner):
    assert_draft_model_correctness(args, vllm_runner)


def _invalidate_draft_logits(worker) -> None:
    draft = worker.get_draft_model()
    assert draft is not None
    assert (
        draft.lm_head.weight.data_ptr() != worker.get_model().lm_head.weight.data_ptr()
    )
    with torch.no_grad():
        draft.lm_head.weight.fill_(float("nan"))


def _acceptance_estimator_state(worker) -> dict[str, list]:
    speculator = worker.model_runner.speculator
    estimator = speculator.acceptance_estimator
    assert estimator is not None
    state = {
        name: getattr(estimator, name).cpu().tolist()
        for name in ("features", "predictions", "counts", "info", "grad")
    }
    state["confidence"] = speculator.draft_token_confidence_probs.cpu().tolist()
    return state


@single_gpu_only
def test_adaptive_verification_ignores_invalid_draft_logits(vllm_runner, monkeypatch):
    """Malformed draft logits use fallback confidence without training on it."""
    monkeypatch.setenv("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    model = "Qwen/Qwen3-0.6B"
    prompts = ["The capital of France is"]
    with vllm_runner(
        model,
        enforce_eager=False,
        max_model_len=256,
        max_num_batched_tokens=256,
        max_num_seqs=1,
        gpu_memory_utilization=0.5,
        speculative_config={
            "method": "draft_model",
            "model": model,
            "num_speculative_tokens": 2,
            "draft_sample_method": "greedy",
            "enable_adaptive_verification": True,
        },
    ) as runner:
        runner.collective_rpc(_invalidate_draft_logits)
        outputs = runner.get_llm().generate(
            prompts,
            SamplingParams(temperature=0, max_tokens=8, ignore_eos=True),
        )
        states = runner.collective_rpc(_acceptance_estimator_state)

    assert len(outputs[0].outputs[0].token_ids) == 8
    assert states
    for state in states:
        for name in ("predictions", "features", "counts", "info", "grad"):
            assert not torch.tensor(state[name]).any(), name
        # Rows past the batch are never written; the buffer is uninitialized.
        assert not torch.tensor(state["confidence"][: len(prompts)]).any()


@pytest.mark.parametrize(
    "models",
    [
        # target_model,         draft_model
        ("Qwen/Qwen3-1.7B-FP8", "Qwen/Qwen3-0.6B"),  # target quantized
        ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-0.6B-FP8"),  # draft quantized
    ],
    ids=["target_quantized", "draft_quantized"],
)
@single_gpu_only
def test_draft_model_quantization(models: tuple[str, str], vllm_runner):
    tgt_model, draft_model = models
    sd_case = ArgsTest(
        target_model=tgt_model,
        draft_model=draft_model,
        **some_high_acceptance_metrics(),
    )
    assert_draft_model_correctness(sd_case, vllm_runner)


@single_gpu_only
def test_draft_model_transformers_backend(vllm_runner):
    """Ensure that Attention prefixes don't collide between the target and
    draft models when both models use the Transformers modelling backend."""
    sd_case = ArgsTest(
        target_model="allenai/OLMo-2-0425-1B-Instruct",
        draft_model="allenai/OLMo-2-0425-1B-Instruct",
        sampling_config=greedy_sampling(),
        num_speculative_tokens=3,
        expected_acceptance_len=0.98 * (3 + 1),  # epsilon discount of K + 1
        expected_acceptance_rate=0.98,  # slight epsilon
    )
    assert_draft_model_correctness(sd_case, vllm_runner)


@multi_gpu_only(num_gpus=2)
def test_draft_model_tensor_parallelism(vllm_runner):
    """Ensure spec decode works when running with TP > 1."""
    sd_case = ArgsTest(
        target_model="Qwen/Qwen3-1.7B",
        target_tensor_parallel_size=2,
        draft_model="Qwen/Qwen3-0.6B",
        draft_tensor_parallel_size=2,
        **some_high_acceptance_metrics(),
        expected_gsm8k_accuracy=0.5,
    )
    assert_draft_model_correctness(sd_case, vllm_runner)


@pytest.mark.skipif(
    current_platform.is_xpu(),
    reason="The fastsafetensors GPU loader isn't supported on XPU.",
)
@multi_gpu_only(num_gpus=2)
def test_draft_model_pipeline_parallelism(vllm_runner):
    """Ensure the draft model runs whole on the last stage when PP > 1.

    fastsafetensors synchronizes across ranks, so it must load the draft model
    without the other stages.
    """
    sd_case = ArgsTest(
        target_model="Qwen/Qwen3-1.7B",
        draft_model="Qwen/Qwen3-0.6B",
        pipeline_parallel_size=2,
        **some_high_acceptance_metrics(),
        engine_kwargs={"load_format": "fastsafetensors"},
    )
    assert_draft_model_correctness(sd_case, vllm_runner)


@multi_gpu_only(num_gpus=2)
def test_draft_model_engine_args_tensor_parallelism():
    """Ensure the vllm_config for the draft model is created correctly,
    and independently of the target model (quantization, TP, etc.)"""
    engine_args = EngineArgs(
        model="Qwen/Qwen3-1.7B-FP8",  # <<< tgt quantized
        tensor_parallel_size=2,
        speculative_config={
            "model": "Qwen/Qwen3-0.6B",  # <<< draft not quantized
            "method": "draft_model",
            "num_speculative_tokens": 3,
            "draft_tensor_parallel_size": 1,  # <<< valid arg name
        },
    )
    target_config: VllmConfig = engine_args.create_engine_config()
    assert target_config.parallel_config.tensor_parallel_size == 2
    assert target_config.quant_config is not None
    assert target_config.quant_config.get_name() == "fp8"

    speculative_config = target_config.speculative_config
    assert speculative_config is not None
    draft_config: VllmConfig = replace(
        target_config,
        quant_config=None,
        parallel_config=replace(
            speculative_config.draft_parallel_config,
            rank=target_config.parallel_config.rank,
        ),
        model_config=speculative_config.draft_model_config,
    )
    assert draft_config.parallel_config.tensor_parallel_size == 1
    assert draft_config.quant_config is None


def test_draft_model_engine_args_rejects_invalid_tp_argname():
    """The user should pass "draft_tensor_parallel_size" rather than
    "tensor_parallel_size". We enforce this with validation."""
    engine_args = EngineArgs(
        model="Qwen/Qwen3-1.7B",
        tensor_parallel_size=1,
        speculative_config={
            "model": "Qwen/Qwen3-0.6B",
            "method": "draft_model",
            "num_speculative_tokens": 3,
            "tensor_parallel_size": 1,  # <<< invalid arg name
        },
    )
    with pytest.raises(ValueError, match="draft_tensor_parallel_size"):
        engine_args.create_engine_config()


def assert_draft_model_correctness(args: ArgsTest, vllm_runner):
    """Check speculative decoding acceptance metrics and GSM8K accuracy."""
    test_prompts = get_test_prompts(mm_enabled=False, num_prompts=args.num_prompts)

    kwargs = vllm_runner_kwargs(args)
    with vllm_runner(args.target_model, **kwargs) as spec_runner:
        spec_llm = spec_runner.llm

        # we don't check the outputs, only check the metrics
        spec_llm.chat(
            test_prompts,
            args.sampling_config,
            chat_template_kwargs=args.chat_template_kwargs,
        )
        metrics = spec_llm.get_metrics()
        acceptance_rate: float = compute_acceptance_rate(metrics)
        acceptance_len: float = compute_acceptance_len(metrics)

        # Need to evaluate after getting metrics to avoid polluting the AR
        evaluate_llm_for_gsm8k(
            spec_llm, expected_accuracy_threshold=args.expected_gsm8k_accuracy
        )

        print(
            f"spec-decode: target={args.target_model}, draft={args.draft_model}, "
            f"temperature={args.sampling_config.temperature:.2f}, "
            f"acceptance_rate={acceptance_rate:.2f}, "
            f"acceptance_len={acceptance_len:.2f}, "
        )

        context = (
            f"method={args.method} "
            f"target={args.target_model}, draft={args.draft_model}, "
            f"eager={args.enforce_eager}, "
            f"acceptance_rate={acceptance_rate:.3f}, "
            f"acceptance_len={acceptance_len:.3f}"
        )
        assert acceptance_rate >= args.expected_acceptance_rate, (
            f"{context}; expected acceptance_rate >= "
            f"{args.expected_acceptance_rate:.3f}"
        )
        assert acceptance_len >= args.expected_acceptance_len, (
            f"{context}; expected acceptance_len >= {args.expected_acceptance_len:.3f}"
        )
        if args.reject_full_acceptance:
            assert acceptance_len < args.num_speculative_tokens + 1, (
                f"{context}; acceptance_len is at its ceiling"
            )
        # Assert async scheduling is active by default.
        has_async = spec_llm.llm_engine.vllm_config.scheduler_config.async_scheduling

    assert has_async, f"Expected async_scheduling=True for {args.method} spec decode"


def vllm_runner_kwargs(args: ArgsTest) -> dict[str, Any]:
    kwargs = dict(
        block_size=None,
        enable_chunked_prefill=None,
        compilation_config=CompilationConfig(),
        speculative_config={
            "model": args.draft_model,
            "method": args.method,
            "num_speculative_tokens": args.num_speculative_tokens,
            "max_model_len": args.max_model_len,
            "enforce_eager": args.enforce_eager,
            "draft_tensor_parallel_size": args.draft_tensor_parallel_size,
            "enable_adaptive_verification": args.enable_adaptive_verification,
        },
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.target_tensor_parallel_size,
        pipeline_parallel_size=args.pipeline_parallel_size,
        enforce_eager=args.enforce_eager,
        disable_log_stats=False,  # enables get_metrics()
        enable_prefix_caching=args.enable_prefix_caching,
    )
    kwargs.update(args.engine_kwargs)
    return kwargs


@single_gpu_only
def test_mamba_draft_model_restores_state_across_rounds(tmp_path):
    """Recurrent standalone draft models must restore their step-0 checkpoint
    between verification rounds so later-round acceptance stays intact and
    concurrent batches match greedy non-speculative outputs."""
    from transformers import AutoConfig, AutoModelForCausalLM

    from vllm import LLM
    from vllm.inputs import TokensPrompt

    torch.manual_seed(0)
    cfg = AutoConfig.for_model(
        "nemotron_h",
        vocab_size=1024,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=32,
        layers_block_type=["mamba", "attention"],
        ssm_state_size=16,
        mamba_num_heads=8,
        mamba_head_dim=32,
        n_groups=1,
    )
    model_dir = str(tmp_path / "tiny_nemotron_h")
    AutoModelForCausalLM.from_config(cfg).to(torch.float32).save_pretrained(model_dir)

    gen = torch.Generator().manual_seed(1)
    prompts = [
        TokensPrompt(prompt_token_ids=torch.randint(3, 1000, (40,), generator=gen).tolist())
        for _ in range(4)
    ]
    sp = SamplingParams(
        temperature=0.0,
        max_tokens=25,
        ignore_eos=True,
        detokenize=False,
        logprobs=5,
    )
    common_kwargs = dict(
        skip_tokenizer_init=True,
        dtype="float32",
        max_model_len=1024,
        max_num_seqs=4,
        gpu_memory_utilization=0.2,
        kv_cache_memory_bytes=2**28,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
    )

    ref_llm = LLM(model_dir, **common_kwargs)
    ref_outputs = [
        (list(out.outputs[0].token_ids), out.outputs[0].text, out.outputs[0].logprobs)
        for out in ref_llm.generate(prompts, sp)
    ]
    del ref_llm
    torch.cuda.empty_cache()

    spec_llm = LLM(
        model_dir,
        **common_kwargs,
        disable_log_stats=False,
        speculative_config={
            "method": "draft_model",
            "model": model_dir,
            "num_speculative_tokens": 3,
        },
    )
    spec_outputs = [
        (list(out.outputs[0].token_ids), out.outputs[0].text, out.outputs[0].logprobs)
        for out in spec_llm.generate(prompts, sp)
    ]
    acceptance_rate = compute_acceptance_rate(spec_llm.get_metrics())
    del spec_llm
    torch.cuda.empty_cache()

    check_logprobs_close(
        outputs_0_lst=ref_outputs,
        outputs_1_lst=spec_outputs,
        name_0="reference",
        name_1="speculative",
    )
    assert acceptance_rate >= 0.95, f"Expected acceptance_rate >= 0.95, got {acceptance_rate:.3f}"
