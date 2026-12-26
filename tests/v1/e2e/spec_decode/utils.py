# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests.evals.gsm8k.gsm8k_eval import _build_gsm8k_prompts, evaluate_gsm8k_offline
from vllm import LLM, SamplingParams
from vllm.assets.base import VLLM_S3_BUCKET_URL
from vllm.assets.image import VLM_IMAGES_DIR
from vllm.model_executor.model_loader.weight_utils import download_weights_from_hf
from vllm.outputs import RequestOutput
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.metrics.reader import Counter, Gauge, Metric


def _skip_if_insufficient_gpus_for_tp(tp_size: int):
    """Skip if fewer than `tp_size` accelerators are available."""
    available_gpus = torch.accelerator.device_count()
    if available_gpus < tp_size:
        pytest.skip(
            f"Test requires {tp_size} GPUs, but only {available_gpus} available"
        )


Messages = list[dict[str, Any]]


def get_test_prompts(mm_enabled: bool, num_prompts: int = 100) -> list[Messages]:
    prompt_types = ["repeat", "gsm8k"]
    if mm_enabled:
        prompt_types.append("mm")
    prompts: list[Messages] = []

    num_repeat_prompts = num_prompts // len(prompt_types)
    if mm_enabled:
        num_gsm8k_prompts = num_prompts // len(prompt_types)
        num_mm_prompts = num_prompts - num_repeat_prompts - num_gsm8k_prompts
    else:
        num_mm_prompts = 0
        num_gsm8k_prompts = num_prompts - num_repeat_prompts

    # Generate a mixed batch of prompts, some of which can be easily
    # predicted by n-gram matching and some which likely cannot.
    set_random_seed(0)
    for _ in range(num_repeat_prompts):
        word_choices = ["test", "temp", "hello", "where"]
        word = random.choice(word_choices)
        prompts.append(
            [
                {
                    "role": "user",
                    "content": f"""
        please repeat the word '{word}' 10 times.
        give no other output than the word at least ten times in a row,
        in lowercase with spaces between each word and without quotes.
        """,
                }
            ]
        )
    prompts.extend(
        [{"role": "user", "content": prompt}]
        for prompt in _build_gsm8k_prompts(
            num_questions=num_gsm8k_prompts, num_shots=5
        )[0]
    )
    for _ in range(num_mm_prompts):
        placeholders = [
            {
                "type": "image_url",
                "image_url": {
                    "url": f"{VLLM_S3_BUCKET_URL}/{VLM_IMAGES_DIR}/stop_sign.jpg"
                },
            }
        ]
        prompt = [
            *placeholders,
            {"type": "text", "text": "The meaning of the image is"},
        ]
        prompts.append([{"role": "user", "content": prompt}])

    return prompts


def greedy_sampling() -> SamplingParams:
    return SamplingParams(temperature=0, max_tokens=10, ignore_eos=False)


def stochastic_sampling() -> SamplingParams:
    return SamplingParams(temperature=1.0, max_tokens=10, ignore_eos=False)


def evaluate_llm_for_gsm8k(
    llm: LLM, expected_accuracy_threshold: float = 0.70, **gsm8k_kwargs: Any
) -> None:
    """Evaluate the LLM on GSM8K and check that accuracy is above a sanity threshold.

    The default threshold assumes the LLM uses the same target model as the "model_name"
    fixture, with max model len == 4096. Precomputed reference value is 75% to 80%
    on GSM8K with greedy decoding, so we check that it's above a sanity threshold of 70%
    to verify that the model is correct.

    Extra keyword arguments are forwarded to `evaluate_gsm8k_offline` for
    suites that need non-default sampling or prompting.
    """
    if expected_accuracy_threshold <= 0.0:
        print("Skipping GSM8K evaluation")
        return
    results = evaluate_gsm8k_offline(llm, **gsm8k_kwargs)
    accuracy = results["accuracy"]
    print(f"GSM8K accuracy: {accuracy:.3f}")
    assert accuracy >= expected_accuracy_threshold, (
        f"Expected GSM8K accuracy >= {expected_accuracy_threshold}, got {accuracy:.3f}"
    )


def assert_spec_decode_metrics(
    metrics: list[Metric],
    expected_acceptance_rate: float | None,
    expected_acceptance_len: float | None,
    context: str,
) -> None:
    """Assert acceptance rate/length from spec-decode counters.

    Thresholds stay at the call site; pass None to skip a check.
    """
    if expected_acceptance_rate is not None:
        acceptance_rate = compute_acceptance_rate(metrics)
        assert acceptance_rate >= expected_acceptance_rate, (
            f"{context}; expected acceptance_rate >= "
            f"{expected_acceptance_rate:.3f}, got {acceptance_rate:.3f}"
        )
    if expected_acceptance_len is not None:
        acceptance_len = compute_acceptance_len(metrics)
        assert acceptance_len >= expected_acceptance_len, (
            f"{context}; expected acceptance_len >= "
            f"{expected_acceptance_len:.3f}, got {acceptance_len:.3f}"
        )


def assert_request_outputs_match(
    ref_outputs: Sequence[RequestOutput],
    spec_outputs: Sequence[RequestOutput],
    *,
    required_matches: int,
    context: str,
    max_mismatches: int = 3,
) -> None:
    """Assert a thresholded exact-text match with bounded failure diagnostics."""
    assert ref_outputs, f"{context}: no reference outputs"
    assert len(ref_outputs) == len(spec_outputs), (
        f"{context}: output count differs: "
        f"reference={len(ref_outputs)}, speculative={len(spec_outputs)}"
    )
    assert 0 <= required_matches <= len(ref_outputs), (
        f"{context}: invalid required_matches={required_matches} for "
        f"{len(ref_outputs)} outputs"
    )

    mismatches: list[str] = []
    matches = 0
    for index, (ref_output, spec_output) in enumerate(zip(ref_outputs, spec_outputs)):
        assert ref_output.outputs, (
            f"{context}: reference output {index} has no candidate"
        )
        assert spec_output.outputs, (
            f"{context}: speculative output {index} has no candidate"
        )
        ref_candidate = ref_output.outputs[0]
        spec_candidate = spec_output.outputs[0]
        if ref_candidate.text == spec_candidate.text:
            matches += 1
        elif len(mismatches) < max_mismatches:
            mismatches.append(
                f"[{index}] ref_text={ref_candidate.text[:240]!r}, "
                f"spec_text={spec_candidate.text[:240]!r}\n"
                f"    ref_token_ids={list(ref_candidate.token_ids)[:64]}\n"
                f"    spec_token_ids={list(spec_candidate.token_ids)[:64]}"
            )

    print(
        f"{context}: exact text matches={matches}/{len(ref_outputs)} "
        f"(required={required_matches})"
    )
    mismatch_summary = "\n".join(mismatches) or "no mismatches captured"
    assert matches >= required_matches, (
        f"{context}: only {matches}/{len(ref_outputs)} outputs matched; "
        f"required at least {required_matches}. First mismatches:\n"
        f"{mismatch_summary}"
    )


def copy_checkpoint_without(model_name: str, path: Path, prefix: str) -> Path:
    """Copy of `model_name` without the tensors whose name starts with `prefix`."""
    src = Path(download_weights_from_hf(model_name, None, allow_patterns=["*"]))
    index = json.loads((src / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    kept = {n: s for n, s in weight_map.items() if not n.startswith(prefix)}
    changed = {s for n, s in weight_map.items() if n.startswith(prefix)}
    for file in src.iterdir():
        if file.name not in changed | {"model.safetensors.index.json"}:
            (path / file.name).symlink_to(file)
    for shard in changed & set(kept.values()):
        with safe_open(src / shard, framework="pt") as f:
            tensors = {n: f.get_tensor(n) for n, s in kept.items() if s == shard}
        save_file(tensors, path / shard, metadata={"format": "pt"})
    index["weight_map"] = kept
    (path / "model.safetensors.index.json").write_text(json.dumps(index))
    return path


def get_spec_decode_metric_value(metrics: Sequence[Metric], metric_name: str) -> float:
    """Get a spec-decode metric with an actionable error when stats are absent."""
    name2metric = {metric.name: metric for metric in metrics}
    metric = name2metric.get(metric_name)
    assert metric is not None, (
        f"Missing metric {metric_name!r}. Ensure disable_log_stats=False. "
        "Available spec-decode metrics: "
        f"{sorted(name for name in name2metric if 'spec_decode' in name) or ['<none>']}"
    )
    assert isinstance(metric, Counter | Gauge), f"{metric_name!r} has no scalar value"
    return float(metric.value)


def compute_acceptance_rate(
    metrics: list[Metric], prev_metrics: list[Metric] | None = None
) -> float:
    n_draft_toks = get_spec_decode_metric_value(
        metrics, "vllm:spec_decode_num_draft_tokens"
    )
    if n_draft_toks == 0:
        return float("nan")
    n_accepted_toks = get_spec_decode_metric_value(
        metrics, "vllm:spec_decode_num_accepted_tokens"
    )
    if prev_metrics is not None:
        n_draft_toks -= get_spec_decode_metric_value(
            prev_metrics, "vllm:spec_decode_num_draft_tokens"
        )
        n_accepted_toks -= get_spec_decode_metric_value(
            prev_metrics, "vllm:spec_decode_num_accepted_tokens"
        )
        if n_draft_toks <= 0:
            return float("nan")
    return n_accepted_toks / n_draft_toks


def compute_acceptance_len(
    metrics: list[Metric], prev_metrics: list[Metric] | None = None
) -> float:
    n_drafts = get_spec_decode_metric_value(metrics, "vllm:spec_decode_num_drafts")
    n_accepted_toks = get_spec_decode_metric_value(
        metrics, "vllm:spec_decode_num_accepted_tokens"
    )
    if n_drafts == 0:
        return 1
    if prev_metrics is not None:
        n_drafts -= get_spec_decode_metric_value(
            prev_metrics, "vllm:spec_decode_num_drafts"
        )
        n_accepted_toks -= get_spec_decode_metric_value(
            prev_metrics, "vllm:spec_decode_num_accepted_tokens"
        )
        if n_drafts <= 0:
            return 1
    return 1 + (n_accepted_toks / n_drafts)


def check_spec_decode_matches_reference(
    vllm_runner,
    sampling_config: SamplingParams,
    prompts: list[Messages],
    *,
    target_model: str | None,
    target_engine_kwargs: dict[str, Any],
    spec_model: str,
    spec_engine_kwargs: dict[str, Any],
    prompts_required_matches: int,
    gsm8k_spec_accuracy_threshold: float,
    # A threshold <= 0 skips the target engine's GSM8K check.
    gsm8k_target_accuracy_threshold: float = 0.0,
    expected_target_model: str | None = None,
) -> None:
    """Check that a speculative engine reproduces a target engine's outputs.

    The speculative engine runs first. If `target_model` is None (speculators
    checkpoints), the target model it resolves from `spec_model` must equal
    `expected_target_model`.
    """
    with vllm_runner(spec_model, **spec_engine_kwargs) as spec_runner:
        vllm_config = spec_runner.llm.llm_engine.vllm_config
        spec_config = vllm_config.speculative_config
        assert spec_config is not None
        assert vllm_config.scheduler_config.async_scheduling
        assert spec_config.num_speculative_tokens > 0, (
            spec_config.num_speculative_tokens
        )
        if target_model is None:
            assert spec_config.model == spec_model, (spec_config.model, spec_model)
            target_model = vllm_config.model_config.model
            assert target_model == expected_target_model, (
                target_model,
                expected_target_model,
            )
        evaluate_llm_for_gsm8k(
            spec_runner.llm, expected_accuracy_threshold=gsm8k_spec_accuracy_threshold
        )
        spec_outputs = spec_runner.llm.chat(prompts, sampling_config)

    with vllm_runner(target_model, **target_engine_kwargs) as target_runner:
        evaluate_llm_for_gsm8k(
            target_runner.llm,
            expected_accuracy_threshold=gsm8k_target_accuracy_threshold,
        )
        target_outputs = target_runner.llm.chat(prompts, sampling_config)

    context = f"{spec_config.method} target={target_model}, draft={spec_config.model}"
    attention_config = target_engine_kwargs.get("attention_config")
    if attention_config is not None:
        context += f", backend={attention_config['backend']}"
    assert_request_outputs_match(
        target_outputs,
        spec_outputs,
        required_matches=prompts_required_matches,
        context=context,
    )
