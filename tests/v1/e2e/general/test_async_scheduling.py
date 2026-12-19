# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
from itertools import repeat
from typing import Any

import pytest
import torch._dynamo.config as dynamo_config

import vllm.envs as envs
from tests.utils import (
    large_gpu_mark,
    single_gpu_only,
)
from vllm import SamplingParams
from vllm.logprobs import Logprob
from vllm.platforms import current_platform
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.engine.core_client import InprocClient
from vllm.v1.metrics.reader import Counter, Metric, Vector

from ....conftest import VllmRunner
from ....models.utils import check_outputs_equal

MODEL = "Qwen/Qwen3-0.6B"
MTP_MODEL = "meta-llama/Llama-3.2-1B-Instruct"

# Need to enforce eager for MRV2 while we sort out cudagraph issues.
ENFORCE_EAGER = os.getenv("ENFORCE_EAGER", "0") == "1"

first_prompt = (
    "The following numbers of the sequence "
    + ", ".join(str(i) for i in range(10))
    + " are:"
)
example_prompts = [first_prompt, "In one word, the capital of France is "] + [
    f"Tell me about the number {i}: " for i in range(32)
]

default_params = dict(
    temperature=0.0,  # greedy
    max_tokens=30,
    min_tokens=28,
)


@single_gpu_only
def test_without_spec_decoding(
    sample_json_schema,
    monkeypatch: pytest.MonkeyPatch,
):
    """Test consistency of combos of async scheduling, preemption,
    uni/multiproc executor, prefill chunking."""
    struct_outputs = StructuredOutputsParams(json=sample_json_schema)
    test_sampling_params: list[dict[str, Any]] = [
        dict(),
        # dict(min_tokens=20),
        dict(frequency_penalty=-1.0),
        dict(bad_words=["the", " the"]),
        dict(logprobs=2),
        dict(logprobs=2, frequency_penalty=-1.0),
        dict(prompt_logprobs=2),
        dict(prompt_logprobs=2, logprobs=2),
        dict(structured_outputs=struct_outputs),
        dict(
            structured_outputs=struct_outputs,
            logprobs=2,
        ),
        dict(
            structured_outputs=struct_outputs,
            frequency_penalty=-1.0,
        ),
        dict(
            structured_outputs=struct_outputs,
            logprobs=2,
            frequency_penalty=-1.0,
        ),
    ]

    # test_preemption, executor, async_scheduling,
    # spec_config, test_prefill_chunking[, async_scheduling_depth]
    test_configs = [
        (False, "mp", False, None, False),
        (True, "mp", False, None, True),
        (False, "mp", True, None, False),
        (False, "uni", True, None, False),
        (True, "mp", True, None, False),
        (True, "uni", True, None, False),
        (False, "mp", True, None, True),
        (True, "mp", True, None, True),
        (True, "uni", True, None, True),
        (False, "mp", True, None, False, 4),
        (True, "mp", True, None, True, 4),
    ]

    if current_platform.is_rocm():
        # On ROCm, Only test with structured_outputs (deterministic)
        # and skip chunk_prefill (more variable).
        test_configs = [
            cfg
            for cfg in test_configs
            if not cfg[4]  # skip chunk_prefill=True
        ]
        test_sampling_params = [
            p for p in test_sampling_params if p.get("structured_outputs") is not None
        ]

    run_tests(monkeypatch, MODEL, test_configs, test_sampling_params)


@single_gpu_only
@large_gpu_mark(min_gb=16)
def test_with_eagle3_spec_decoding(sample_json_schema, monkeypatch: pytest.MonkeyPatch):
    """Test consistency and acceptance rates with some different combos of
    preemption, executor, async scheduling, prefill chunking,
    spec decoding model length.
    """
    spec_config = {
        "method": "eagle3",
        "num_speculative_tokens": 2,
        "model": "nm-testing/Llama3_2_1B_speculator.eagle3",
    }
    # Set small draft model len to force doesn't-fit-in-drafter case.
    spec_config_short = spec_config | {"max_model_len": 50}

    struct_outputs = StructuredOutputsParams(json=sample_json_schema)

    test_sampling_params = [
        dict(),
        dict(frequency_penalty=-1.0),
        dict(bad_words=["the", " the"]),
        dict(logprobs=2),
        dict(logprobs=2, frequency_penalty=-1.0),
        dict(prompt_logprobs=2),
        dict(prompt_logprobs=2, logprobs=2),
        dict(structured_outputs=struct_outputs),
        dict(
            structured_outputs=struct_outputs,
            logprobs=2,
            frequency_penalty=-1.0,
        ),
    ]

    # test_preemption, executor, async_scheduling,
    # spec_config, test_prefill_chunking[, async_scheduling_depth]
    test_configs = [
        (False, "mp", False, None, False),
        (False, "mp", False, spec_config, False),
        (True, "mp", False, spec_config, True),
        (True, "uni", False, spec_config_short, True),
        (False, "mp", True, spec_config, False),
        (True, "mp", True, spec_config, False),
        (False, "mp", True, spec_config_short, True),
        (True, "uni", True, spec_config, False),
        (True, "uni", True, spec_config_short, False),
        (True, "mp", True, spec_config, True),
        (True, "uni", True, spec_config_short, True),
        (False, "mp", True, spec_config, False, 4),
        (True, "mp", True, spec_config, True, 3),
        (True, "uni", True, spec_config_short, True, 4),
    ]

    run_tests(monkeypatch, MTP_MODEL, test_configs, test_sampling_params)


@pytest.mark.flaky(reruns=2, only_on=current_platform.is_rocm())
@pytest.mark.skipif(
    current_platform.is_xpu(),
    reason=("XPU matmul/attention kernels are not batch-invariant"),
)
def test_with_ngram_gpu_spec_decoding(monkeypatch: pytest.MonkeyPatch):
    """Test ngram_gpu speculative decoding with different configurations.

    This test specifically validates ngram_gpu behavior with various:
    - Number of speculative tokens (2-6)
    - Prompt lookup window sizes (min/max)
    - Async scheduling enabled (as in production)
    - Different executors and chunking settings
    """
    # Variant with larger speculation window
    ngram_gpu_config = {
        "method": "ngram_gpu",
        "num_speculative_tokens": 3,
        "prompt_lookup_max": 3,
        "prompt_lookup_min": 2,
    }

    # Test configurations covering various scenarios
    # test_preemption, executor, async_scheduling,
    # spec_config, test_prefill_chunking[, async_scheduling_depth]
    test_configs = [
        (False, "mp", False, None, False),
        (False, "mp", False, ngram_gpu_config, False),
        (True, "mp", False, ngram_gpu_config, True),
        (False, "mp", True, ngram_gpu_config, False),
        (True, "mp", True, ngram_gpu_config, False),
        (True, "uni", True, ngram_gpu_config, False),
        (True, "mp", True, ngram_gpu_config, True),
        (True, "mp", True, ngram_gpu_config, True, 4),
    ]

    # Use MODEL (Qwen) for ngram_gpu tests as it's lighter weight
    # and ngram_gpu doesn't require a specific draft model
    run_tests(monkeypatch, MODEL, test_configs, [{}])


@single_gpu_only
def test_async_spec_decode_structured_output(vllm_runner):
    """Test async scheduling with speculative decoding and structured output.
    Exercises both when a structured output request has sampling deferred and not.
    """
    with vllm_runner(
        MODEL,
        max_model_len=20,
        max_num_seqs=1,
        async_scheduling=True,
        enforce_eager=True,
        disable_log_stats=False,
        structured_outputs_config={"backend": "xgrammar"},
        speculative_config={
            "method": "ngram_gpu",
            "prompt_lookup_max": 1,
            "prompt_lookup_min": 1,
            "num_speculative_tokens": 7,
        },
    ) as runner:
        assert runner.llm.llm_engine.vllm_config.scheduler_config.async_scheduling
        # After prefill, batch A proposes `a a a a a a a`.
        # Batch B accepts `a a a a b` and proposes `c d`.
        # Batch C is empty due to max_model_len.
        # Batch D accepts `c e`.
        prompt = "a a a a a a a a b c d"
        constrained_output = "a a a a a b c e"
        prompt_token_ids = runner.llm.get_tokenizer().encode(
            prompt, add_special_tokens=False
        )
        assert len(prompt_token_ids) == 11
        metrics_before = runner.llm.get_metrics()
        outputs = runner.llm.generate(
            runner.get_inputs([prompt_token_ids]),
            SamplingParams(
                temperature=0,
                structured_outputs=StructuredOutputsParams(regex=constrained_output),
            ),
            use_tqdm=False,
        )
        metrics_after = runner.llm.get_metrics()

    assert len(outputs) == 1
    assert outputs[0].finished
    assert outputs[0].outputs
    assert outputs[0].outputs[0].finish_reason == "stop"
    assert outputs[0].outputs[0].text == constrained_output
    assert _get_count(metrics_before, metrics_after, "vllm:spec_decode_num_drafts") > 0


@dynamo_config.patch(cache_size_limit=16)
def run_tests(
    monkeypatch: pytest.MonkeyPatch,
    model: str,
    test_configs: list[tuple],
    test_sampling_params: list[dict[str, Any]],
):
    """Test consistency of combos of async scheduling, preemption,
    uni/multiproc executor with spec decoding."""
    # Flex attention supports float32.
    attention_config = {"backend": "FLEX_ATTENTION"}

    with monkeypatch.context() as m:
        # lock matmul precision to full FP32 (IEEE)
        m.setenv("VLLM_FLOAT32_MATMUL_PRECISION", "highest")
        outputs: list[tuple[str, list, list]] = []
        for n, (
            test_preemption,
            executor,
            async_scheduling,
            spec_config,
            test_prefill_chunking,
            *async_scheduling_depth,
        ) in enumerate(test_configs, 1):
            test_str = f"{n}/{len(test_configs)}"
            test_results = run_test(
                model,
                test_str,
                test_sampling_params,
                test_preemption,
                executor,
                async_scheduling,
                spec_config,
                test_prefill_chunking=test_prefill_chunking,
                attention_config=attention_config,
                async_scheduling_depth=(
                    async_scheduling_depth[0] if async_scheduling_depth else 2
                ),
            )
            outputs.append(test_results)

    baseline_config, baseline_tests, _ = outputs[0]
    _, _, baseline_acceptances = next(
        (o for o in outputs if o[2] is not None), (None, None, None)
    )

    print(f"BASELINE: config=[{baseline_config}], accept_rates={baseline_acceptances}")

    failure = None
    for test_config, test_outputs, test_acceptance_lengths in outputs[1:]:
        for (base_outs, base_logprobs), base_acceptance_length, (
            test_outs,
            test_logprobs,
        ), test_acceptance_length, params in zip(
            baseline_tests,
            baseline_acceptances or repeat(None),
            test_outputs,
            test_acceptance_lengths or repeat(None),
            test_sampling_params,
        ):
            reason = None
            try:
                check_outputs_equal(
                    outputs_0_lst=base_outs,
                    outputs_1_lst=test_outs,
                    name_0=f"baseline=[{baseline_config}], params={params}",
                    name_1=f"config=[{test_config}], params={params}",
                )
            except AssertionError as e:
                reason = "outputs ", e

            if reason is None:
                try:
                    assert _all_logprobs_match(base_logprobs, test_logprobs)
                except AssertionError as e:
                    reason = "logprobs", e

            if reason is None:
                try:
                    if (
                        base_acceptance_length is not None
                        and test_acceptance_length is not None
                    ):
                        if "spec_mml=None" in test_config:
                            # Preemption causes more variance in acceptance rates
                            if (
                                current_platform.is_rocm()
                                and "preemption=True" in test_config
                            ):
                                tolerance = 0.10
                            else:
                                tolerance = 0.05
                            assert (
                                test_acceptance_length > base_acceptance_length
                                or test_acceptance_length
                                == pytest.approx(base_acceptance_length, rel=tolerance)
                            )
                        else:
                            # Currently the reported acceptance rate is expected to be
                            # lower when we sometimes skip drafting altogether.
                            assert test_acceptance_length > 1.1
                except AssertionError as e:
                    reason = "accept  ", e

            if reason is None:
                print(
                    f"\033[32mPASSED\033[0m:           "
                    f"config=[{test_config}], params={params}"
                    f" accept_rate={test_acceptance_length}"
                )
            else:
                reason_str, _ = reason
                print(
                    f"\033[31mFAILED\033[0m({reason_str}): "
                    f"config=[{test_config}], params={params}"
                    f" accept_rate={test_acceptance_length}"
                )
                if failure is None:
                    _, failure = reason

    if failure is not None:
        raise failure


def run_test(
    model: str,
    test_str: str,
    sampling_param_tests: list[dict[str, Any]],
    test_preemption: bool,
    executor: str,
    async_scheduling: bool,
    spec_config: dict[str, Any] | None,
    test_prefill_chunking: bool,
    attention_config: dict[str, Any] | None = None,
    async_scheduling_depth: int = 2,
):
    spec_decoding = spec_config is not None
    cache_arg: dict[str, Any] = (
        # Force preemptions: with 33 blocks (one is the reserved null block)
        # the cache holds at most a single max-length request, so the ~34
        # concurrent prompts contend and trigger preemption. (Prompts here are
        # << max_model_len, so dropping max_model_len from 4096 to 512 doesn't
        # change generation behavior.)
        dict(num_gpu_blocks_override=33, max_model_len=512)
        if test_preemption
        else dict(gpu_memory_utilization=0.9, max_model_len=4096)
    )
    spec_mml = (spec_config or {}).get("max_model_len")
    spec_method = (spec_config or {}).get("method", "none")
    test_config = (
        f"executor={executor}, preemption={test_preemption}, "
        f"async_sched={async_scheduling}, "
        f"chunk_prefill={test_prefill_chunking}, "
        f"spec_decoding={spec_decoding}, spec_method={spec_method}, spec_mml={spec_mml}"
    )
    if async_scheduling:
        test_config += f", async_depth={async_scheduling_depth}"
    print("-" * 80)
    print(f"---- TESTING {test_str}: {test_config}")
    print("-" * 80)

    with VllmRunner(
        model,
        enable_chunked_prefill=test_prefill_chunking,
        # Force prefill chunking
        max_num_batched_tokens=48 if test_prefill_chunking else None,
        enforce_eager=ENFORCE_EAGER,
        async_scheduling=async_scheduling,
        async_scheduling_depth=async_scheduling_depth,
        distributed_executor_backend=executor,
        dtype="float32",
        speculative_config=spec_config,
        disable_log_stats=False,
        attention_config=attention_config,
        enable_prefix_caching=False if current_platform.is_rocm() else None,
        **cache_arg,
    ) as vllm_model:
        results = []
        acceptance_lengths: list[float] | None = [] if spec_decoding else None
        for override_params in sampling_param_tests:
            metrics_before = vllm_model.llm.get_metrics()
            print(f"----------- RUNNING PARAMS: {override_params}")
            results.append(
                vllm_model.generate(
                    example_prompts,
                    sampling_params=SamplingParams(**default_params, **override_params),
                    return_logprobs=True,
                )
            )
            metrics_after = vllm_model.llm.get_metrics()
            if acceptance_lengths is not None:
                acceptance_length = _get_acceptance_length(
                    metrics_before, metrics_after
                )
                _check_draft_counts(metrics_before, metrics_after)
                acceptance_lengths.append(acceptance_length)
                print(f"ACCEPTANCE RATE {acceptance_length}")

            if test_preemption:
                preemptions = _get_count(
                    metrics_before, metrics_after, "vllm:num_preemptions"
                )
                assert preemptions > 0, "preemption test had no preemptions"

    if len(results) > 1:
        # First check that the different parameter configs
        # actually result in different output.
        for (other_test_outs, other_test_logprobs), params in zip(
            results[1:], sampling_param_tests[1:]
        ):
            with pytest.raises(AssertionError):
                check_outputs_equal(
                    outputs_0_lst=results[0][0],
                    outputs_1_lst=other_test_outs,
                    name_0=f"baseline params={params}",
                    name_1=f"other params={params}",
                )
                assert _all_logprobs_match(results[0][1], other_test_logprobs)

    return test_config, results, acceptance_lengths


def _all_logprobs_match(req_a, req_b) -> bool:
    return (
        req_a == req_b
        or len(req_a) == len(req_b)
        and all(
            len(seq_a) == len(seq_b)
            and all(_logprobs_match(a, b) for a, b in zip(seq_a, seq_b))
            for seq_a, seq_b in zip(req_a, req_b)
        )
    )


def _logprobs_match(
    lps_a: dict[int, Logprob] | None,
    lps_b: dict[int, Logprob] | None,
) -> bool:
    if lps_a is None or lps_b is None:
        return lps_a is lps_b
    rel_tol, abs_tol = 1e-3, 1e-6
    return (
        len(lps_a) == len(lps_b)
        and lps_a.keys() == lps_b.keys()
        and all(
            a.decoded_token == b.decoded_token
            and a.rank == pytest.approx(b.rank, rel=0.005)
            and a.logprob == pytest.approx(b.logprob, rel=rel_tol, abs=abs_tol)
            for a, b in ((lps_a[x], lps_b[x]) for x in lps_a)
        )
    )


def _get_acceptance_length(before: list[Metric], after: list[Metric]) -> float:
    draft = _get_count(before, after, "vllm:spec_decode_num_drafts")
    accept = _get_count(before, after, "vllm:spec_decode_num_accepted_tokens")
    return 1 + accept / draft if draft > 0 else 1.0


def _check_draft_counts(before: list[Metric], after: list[Metric]) -> None:
    drafted = _get_count(before, after, "vllm:spec_decode_num_draft_tokens")
    verified = _get_count(before, after, "vllm:spec_decode_num_verified_tokens")
    accepted = _get_count(before, after, "vllm:spec_decode_num_accepted_tokens")
    assert drafted >= verified >= accepted, (drafted, verified, accepted)
    # Per-position counts split the totals, and are the denominator of the
    # per-position acceptance rate.
    drafted_per_pos = _get_vector(
        before, after, "vllm:spec_decode_num_draft_tokens_per_pos"
    )
    accepted_per_pos = _get_vector(
        before, after, "vllm:spec_decode_num_accepted_tokens_per_pos"
    )
    assert sum(drafted_per_pos) == drafted, (drafted_per_pos, drafted)
    assert all(d >= a for d, a in zip(drafted_per_pos, accepted_per_pos)), (
        drafted_per_pos,
        accepted_per_pos,
    )


def _get_vector(before: list[Metric], after: list[Metric], name: str) -> list[int]:
    before_metric = next(m for m in before if m.name == name)
    after_metric = next(m for m in after if m.name == name)
    assert isinstance(before_metric, Vector)
    assert isinstance(after_metric, Vector)
    return [a - b for a, b in zip(after_metric.values, before_metric.values)]


def _get_count(before: list[Metric], after: list[Metric], name: str) -> int:
    before_metric = next(m for m in before if m.name == name)
    after_metric = next(m for m in after if m.name == name)
    assert isinstance(before_metric, Counter)
    assert isinstance(after_metric, Counter)
    return after_metric.value - before_metric.value


@single_gpu_only
def test_remaining_prefill_orders_requests_and_preserves_greedy_outputs(
    vllm_runner: type[VllmRunner], monkeypatch: pytest.MonkeyPatch
):
    """Check admission-sensitive completion order and output preservation.

    Queue both requests before stepping the in-process engine. With one
    active request, completion order reflects admission order. Batch-invariant
    kernels separately isolate output equality from numerical differences.
    """
    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    envs.disable_envs_cache()
    try:
        warm = "The quick brown fox jumps over the lazy dog. " * 12
        prompts = ["Explain the solar system. " * 40, "What is 2 + 2?", warm]
        results = []
        for scheduler_cls, expected_order in (
            ("vllm.v1.core.sched.async_scheduler.AsyncScheduler", ["long", "short"]),
            (
                "vllm.v1.core.sched.remaining_prefill.RemainingPrefillAsyncScheduler",
                ["short", "long"],
            ),
        ):
            with vllm_runner(
                MODEL,
                scheduler_cls=scheduler_cls,
                async_scheduling=True,
                enable_prefix_caching=True,
                enable_chunked_prefill=True,
                max_num_seqs=1,
                max_num_batched_tokens=64,
                max_model_len=512,
                dtype="float32",
                enforce_eager=True,
                attention_config={"backend": "FLEX_ATTENTION"},
            ) as model:
                engine = model.llm.llm_engine
                assert isinstance(engine.engine_core, InprocClient)
                params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
                engine.add_request("long", {"prompt_token_ids": [42] * 128}, params)
                engine.add_request("short", {"prompt_token_ids": [43] * 16}, params)
                assert engine.get_num_unfinished_requests() == 2
                completed = []
                while engine.has_unfinished_requests():
                    completed.extend(o.request_id for o in engine.step() if o.finished)
                assert completed == expected_order

                model.generate_greedy([warm], max_tokens=1)
                outputs = model.llm.generate(
                    prompts, SamplingParams(temperature=0, max_tokens=8)
                )
                assert outputs[2].num_cached_tokens > 0
                results.append([list(r.outputs[0].token_ids) for r in outputs])
        assert results[0] == results[1]
    finally:
        # Engine startup re-enables the cache; don't leak it to later tests.
        envs.disable_envs_cache()
