# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest

from tests.utils import single_gpu_only
from vllm import SamplingParams
from vllm.config import CompilationConfig
from vllm.platforms import current_platform

from ..utils import (
    evaluate_llm_for_gsm8k,
    get_spec_decode_metric_value,
    get_test_prompts,
)

if TYPE_CHECKING:
    from vllm.config.speculative import DynamicSDSchedule


@pytest.fixture
def disable_vllm_compile_cache_on_rocm(request: pytest.FixtureRequest) -> None:
    if current_platform.is_rocm():
        request.getfixturevalue("disable_vllm_compile_cache")


@pytest.mark.parametrize(
    "speculative_config",
    [
        {
            "method": "ngram",
            "prompt_lookup_max": 5,
            "prompt_lookup_min": 3,
            "num_speculative_tokens": 3,
        },
        {"method": "suffix"},
    ],
)
@pytest.mark.usefixtures("disable_vllm_compile_cache_on_rocm")
@single_gpu_only
def test_ngram_and_suffix_correctness(
    speculative_config: dict,
    model_name: str,
    vllm_runner,
):
    with vllm_runner(
        model_name,
        block_size=None,
        # Keep LLM defaults; VllmRunner only provides lifecycle cleanup here.
        enable_chunked_prefill=None,
        speculative_config=speculative_config,
        max_model_len=4096,
        # Preserve LLM's default compilation/cudagraph configuration. Without
        # this, VllmRunner injects its reduced test-only capture sizes.
        compilation_config=CompilationConfig(),
    ) as runner:
        evaluate_llm_for_gsm8k(runner.llm)


@pytest.mark.parametrize("async_scheduling", [True], ids=["async"])
@single_gpu_only
def test_ngram_gpu_default_with_async_scheduling(
    async_scheduling: bool,
    vllm_runner,
):
    """Test ngram_gpu speculative decoding (k=3) correctness with and without
    async scheduling, validated via GSM8K accuracy.
    Uses Qwen/Qwen3-8B (ref GSM8K accuracy: 87%-92%).
    """
    qwen3_model = "Qwen/Qwen3-8B"
    with vllm_runner(
        qwen3_model,
        block_size=None,
        speculative_config={
            "method": "ngram_gpu",
            "prompt_lookup_max": 3,
            "prompt_lookup_min": 2,
            "num_speculative_tokens": 2,
        },
        max_model_len=4096,
        async_scheduling=async_scheduling,
        enable_chunked_prefill=None,
        compilation_config=CompilationConfig(),
    ) as spec_runner:
        # Assert the resolved async_scheduling config matches what was requested.
        assert (
            spec_runner.llm.llm_engine.vllm_config.scheduler_config.async_scheduling
            == async_scheduling
        )
        evaluate_llm_for_gsm8k(spec_runner.llm, expected_accuracy_threshold=0.8)


@single_gpu_only
def test_suffix_cross_request_acceptance(
    sampling_config: SamplingParams,
    model_name: str,
    vllm_runner,
):
    """Repeating the same prompts should let suffix decoding draft the earlier
    responses from its corpus of finished requests."""
    test_prompts = get_test_prompts(mm_enabled=False)
    k = 8

    with vllm_runner(
        model_name,
        block_size=None,
        speculative_config={"method": "suffix", "num_speculative_tokens": k},
        max_model_len=1024,
        disable_log_stats=False,
        enable_chunked_prefill=None,
        compilation_config=CompilationConfig(),
    ) as spec_runner:
        num_drafts = []
        num_accept = []
        for _ in range(2):
            spec_runner.llm.chat(test_prompts, sampling_config)
            metrics = spec_runner.llm.get_metrics()
            num_drafts.append(
                get_spec_decode_metric_value(metrics, "vllm:spec_decode_num_drafts")
            )
            num_accept.append(
                get_spec_decode_metric_value(
                    metrics, "vllm:spec_decode_num_accepted_tokens"
                )
            )

    # Stats are cumulative; compare per-draft acceptance of the two runs.
    first = num_accept[0] / num_drafts[0]
    second = (num_accept[1] - num_accept[0]) / (num_drafts[1] - num_drafts[0])
    summary = f"accepted per draft: first={first:.2f}, second={second:.2f}"
    # Without the corpus, the repeated pass stays close to the first.
    assert second > 2 * first, summary


def _dynamic_sd_ngram_config(
    schedule: DynamicSDSchedule,
) -> dict[str, str | int | DynamicSDSchedule]:
    return {
        "method": "ngram",
        "prompt_lookup_max": 3,
        "prompt_lookup_min": 2,
        "num_speculative_tokens": 3,
        "num_speculative_tokens_per_batch_size": schedule,
    }


@single_gpu_only
def test_dynamic_sd_invalid_schedule_fails_at_config_time(vllm_runner):
    """An invalid schedule raises the config error itself, not an engine
    startup failure after the model has loaded."""
    with (
        pytest.raises(ValueError, match="non-overlapping"),
        vllm_runner(
            "Qwen/Qwen3-0.6B",
            speculative_config=_dynamic_sd_ngram_config([(1, 16, 3), (16, 32, 2)]),
        ),
    ):
        pass


@single_gpu_only
def test_dynamic_sd_empty_schedule_falls_back_to_static_k(
    sampling_config: SamplingParams,
    vllm_runner,
):
    """An empty schedule serves with the static num_speculative_tokens."""
    with vllm_runner(
        "Qwen/Qwen3-0.6B",
        speculative_config=_dynamic_sd_ngram_config([]),
        disable_log_stats=False,
    ) as runner:
        speculative_config = runner.llm.llm_engine.vllm_config.speculative_config
        assert speculative_config.num_speculative_tokens_per_batch_size is None

        runner.llm.chat(
            get_test_prompts(mm_enabled=False, num_prompts=8), sampling_config
        )
        metrics = runner.llm.get_metrics()
        num_drafts = get_spec_decode_metric_value(
            metrics, "vllm:spec_decode_num_drafts"
        )
        num_draft_tokens = get_spec_decode_metric_value(
            metrics, "vllm:spec_decode_num_draft_tokens"
        )
        assert num_drafts > 0
        assert num_draft_tokens == 3 * num_drafts


@single_gpu_only
def test_unmatched_lookup_counts_only_accepted_slots(model_name: str, vllm_runner):
    """Slots a lookup cannot fill repeat the last token: a context shorter than
    `prompt_lookup_min` never matches, so a slot counts as a draft token only when
    verification accepts it, as it does here because the text repeats one token."""
    with vllm_runner(
        model_name,
        block_size=None,
        speculative_config={
            "method": "ngram",
            "prompt_lookup_min": 64,
            "prompt_lookup_max": 64,
            "num_speculative_tokens": 3,
        },
        max_model_len=1024,
        disable_log_stats=False,
        enable_chunked_prefill=None,
        compilation_config=CompilationConfig(),
    ) as spec_runner:
        spec_runner.llm.generate(
            " a" * 32, SamplingParams(temperature=0, max_tokens=16, ignore_eos=True)
        )
        metrics = spec_runner.llm.get_metrics()

    counts = {
        name: get_spec_decode_metric_value(metrics, f"vllm:spec_decode_num_{name}")
        for name in ("draft_tokens", "accepted_tokens")
    }
    assert counts["draft_tokens"] == counts["accepted_tokens"] > 0, counts


@single_gpu_only
def test_ngram_verification_applies_logit_bias_and_min_p(
    model_name: str,
    vllm_runner,
):
    """logit_bias and min_p apply to the target logits that verify drafts, so
    they also hold on the tokens that verification produces."""
    copy_prompt = (
        "Copy the sentence below many times.\n\n"
        + "The quick brown fox jumps over the lazy dog. " * 12
        + "The quick brown"
    )
    min_p = 0.3

    with vllm_runner(
        model_name,
        speculative_config={
            "method": "ngram",
            "prompt_lookup_max": 5,
            "prompt_lookup_min": 2,
            "num_speculative_tokens": 5,
        },
        disable_log_stats=False,
    ) as runner:
        llm = runner.llm

        def generate(prompts: list[str], params: SamplingParams):
            def num_accepted() -> float:
                return get_spec_decode_metric_value(
                    llm.get_metrics(), "vllm:spec_decode_num_accepted_tokens"
                )

            before = num_accepted()
            outputs = llm.generate(prompts, params)
            return [output.outputs[0] for output in outputs], num_accepted() - before

        [fox] = llm.get_tokenizer().encode(" fox", add_special_tokens=False)
        greedy = {"temperature": 0, "max_tokens": 64}
        [unbiased], _ = generate([copy_prompt], SamplingParams(**greedy))
        assert fox in unbiased.token_ids, unbiased.text
        [banned], accepted = generate(
            [copy_prompt], SamplingParams(**greedy, logit_bias={fox: -100})
        )
        assert accepted > 0
        assert fox not in banned.token_ids, banned.text

        def num_below_min_p(outputs) -> int:
            # At temperature 1, min_p keeps x iff lp(x) >= max lp + log(min_p).
            return sum(
                lps[token].logprob
                < max(lp.logprob for lp in lps.values()) + math.log(min_p) - 1e-3
                for output in outputs
                for token, lps in zip(output.token_ids, output.logprobs)
            )

        prompts = [copy_prompt, "Write a short story about a lighthouse keeper.\n\n"]
        stochastic = {
            "temperature": 1.0,
            "max_tokens": 128,
            "ignore_eos": True,
            "seed": 0,
            "logprobs": 1,
        }
        filtered, accepted = generate(
            prompts, SamplingParams(**stochastic, min_p=min_p)
        )
        assert accepted > 0
        num_filtered_below = num_below_min_p(filtered)
        assert num_filtered_below == 0
        unfiltered, _ = generate(prompts, SamplingParams(**stochastic))
        num_unfiltered_below = num_below_min_p(unfiltered)
        assert num_unfiltered_below > 0


@single_gpu_only
def test_synthetic_rejection_keeps_only_top_p_token(
    model_name: str,
    vllm_runner,
):
    """Synthetic acceptance rejects drafts without looking at the target. The
    prompt repeats one token and logit_bias makes it the one token top_p keeps,
    so every n-gram draft is that token and rejecting it empties the residual.
    The recovered token is drawn from the target, so it is that token too."""
    with vllm_runner(
        model_name,
        speculative_config={
            "method": "ngram",
            "prompt_lookup_max": 5,
            "prompt_lookup_min": 2,
            "num_speculative_tokens": 3,
            "rejection_sample_method": "synthetic",
            # Reject every draft, so every step resamples from the residual.
            "synthetic_acceptance_length": 1.0,
        },
        max_model_len=2048,
        enforce_eager=True,
        disable_log_stats=False,
    ) as runner:
        llm = runner.llm
        [token] = llm.get_tokenizer().encode(" fox", add_special_tokens=False)
        params = SamplingParams(
            temperature=1.0,
            top_p=1e-6,
            logit_bias={token: 100},
            max_tokens=64,
            ignore_eos=True,
        )

        def metric(name: str) -> float:
            return get_spec_decode_metric_value(llm.get_metrics(), name)

        [output] = llm.generate({"prompt_token_ids": [token] * 32}, params)
        num_drafts = metric("vllm:spec_decode_num_draft_tokens")
        num_accepted = metric("vllm:spec_decode_num_accepted_tokens")
    assert num_drafts > 0
    assert num_accepted == 0
    assert list(output.outputs[0].token_ids) == [token] * 64


@single_gpu_only
def test_ngram_metrics_survive_frontend_stop(vllm_runner):
    with vllm_runner(
        "Qwen/Qwen3-0.6B",
        max_model_len=64,
        enforce_eager=True,
        speculative_config={
            "method": "ngram",
            "prompt_lookup_min": 1,
            "prompt_lookup_max": 3,
            "num_speculative_tokens": 3,
        },
        per_request_spec_decode_metrics="detailed",
    ) as runner:
        [x] = runner.llm.get_tokenizer().encode("x", add_special_tokens=False)
        # Force the target to accept each n-gram. Only the frontend recognizes
        # the text stop after prefill and two verification outputs (1+4+4).
        params = SamplingParams(
            temperature=0, stop="x" * 9, allowed_token_ids=[x], max_tokens=16
        )
        [result] = runner.llm.generate({"prompt_token_ids": [x] * 12}, params)
        [output] = result.outputs
        assert output.stop_reason == "x" * 9
        assert output.spec_decode_metrics is not None
        assert output.spec_decode_metrics.per_step_accepted == [3, 3]
