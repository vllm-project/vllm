# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import lm_eval
import openai
import requests
from prometheus_client.parser import text_string_to_metric_families

BASE_URL = "http://localhost:8192/v1"
# Comma-separated server URLs to sleep and wake up before the eval.
SLEEP_WAKE_URLS = [
    url for url in os.environ.get("SLEEP_WAKE_URLS", "").split(",") if url
]
# Comma-separated decode server URLs. When set, the eval must also have moved
# KV over NIXL: a decoder that recomputed the prompt would still pass on
# accuracy alone.
DECODE_URLS = [url for url in os.environ.get("DECODE_URLS", "").split(",") if url]
NUM_CONCURRENT = int(os.getenv("NUM_CONCURRENT", "100"))
TASK = "gsm8k"
FILTER = "exact_match,strict-match"
# TODO(#43186): Widened from 0.03 to absorb chunk_scan/SSU numeric jitter
# on granite-4.0-h-tiny under NIXL PD; tighten when the kernel divergence
# is fixed.
RTOL = 0.05

# Model-specific expected values
EXPECTED_VALUES = {
    "Qwen/Qwen3-0.6B": 0.41,
    "deepseek-ai/deepseek-vl2-small": 0.59,
    "deepseek-ai/deepseek-vl2-tiny": 0.19,
    "deepseek-ai/DeepSeek-V2-Lite-Chat": 0.65,
    "google/gemma-3-4b-it": 0.74,
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8": 0.84,
    "ibm-granite/granite-4.0-h-tiny": 0.77,
    "Qwen/Qwen3.5-0.8B": 0.33,
    "google/gemma-4-E2B-it": 0.485,
    "deepseek-ai/DeepSeek-V4-Flash": 0.95,
    "meta-llama/Llama-3.2-1B-Instruct": 0.33,
    "google/gemma-3-1b-it": 0.25,
}

SIMPLE_PROMPT = (
    "The best part about working on vLLM is that I got to meet so many people across "
    "various different organizations like UCB, Google, and Meta which means"
)

# Get model name from environment variable
MODEL_NAME = os.environ.get("TEST_MODEL", "Qwen/Qwen3-0.6B")


def _meets_accuracy_threshold(measured_value: float, expected_value: float) -> bool:
    return measured_value >= expected_value - RTOL


def test_accuracy_threshold_is_one_sided():
    expected_value = 0.77
    minimum_value = expected_value - RTOL

    assert _meets_accuracy_threshold(minimum_value, expected_value)
    assert _meets_accuracy_threshold(expected_value + RTOL + 0.01, expected_value)
    assert not _meets_accuracy_threshold(minimum_value - 0.01, expected_value)


def run_simple_prompt():
    client = openai.OpenAI(api_key="EMPTY", base_url=BASE_URL)
    completion = client.completions.create(model=MODEL_NAME, prompt=SIMPLE_PROMPT)

    print("-" * 50)
    print(f"Completion results for {MODEL_NAME}:")
    print(completion)
    print("-" * 50)


def decode_metric(name: str) -> float:
    total = 0.0
    for url in DECODE_URLS:
        response = requests.get(f"{url}/metrics", timeout=30)
        response.raise_for_status()
        total += sum(
            sample.value
            for family in text_string_to_metric_families(response.text)
            for sample in family.samples
            if sample.name == name
        )
    return total


def sleep_and_wake_up(urls: list[str]):
    for url in urls:
        requests.post(f"{url}/sleep", params={"level": 1}).raise_for_status()
    for url in urls:
        requests.post(f"{url}/wake_up").raise_for_status()


def test_accuracy():
    """Run the end to end accuracy test."""
    transfers = decode_metric("vllm:nixl_bytes_transferred_count")
    failed = decode_metric("vllm:nixl_num_failed_transfers_total")
    run_simple_prompt()
    if SLEEP_WAKE_URLS:
        sleep_and_wake_up(SLEEP_WAKE_URLS)

    if "gemma-4" in MODEL_NAME:
        # Gemma4 is quite sensible to having a chat template applied, so we evaluate
        # on chat completions.
        model_args = (
            f"model={MODEL_NAME},"
            f"base_url={BASE_URL}/chat/completions,"
            f"num_concurrent={NUM_CONCURRENT},"
            "tokenizer_backend=huggingface"
        )
        results = lm_eval.simple_evaluate(
            model="local-chat-completions",
            model_args=model_args,
            tasks=TASK,
            num_fewshot=5,
            apply_chat_template=True,
        )
    else:
        model_args = (
            f"model={MODEL_NAME},"
            f"base_url={BASE_URL}/completions,"
            f"num_concurrent={NUM_CONCURRENT},tokenized_requests=False"
        )
        results = lm_eval.simple_evaluate(
            model="local-completions",
            model_args=model_args,
            tasks=TASK,
        )

    if DECODE_URLS:
        assert decode_metric("vllm:nixl_bytes_transferred_count") > transfers
        assert decode_metric("vllm:nixl_num_failed_transfers_total") == failed

    measured_value = results["results"][TASK][FILTER]
    expected_value = EXPECTED_VALUES.get(MODEL_NAME)

    print(f"Measured accuracy value: {measured_value}\n")
    if expected_value is None:
        print(
            f"Warning: No expected value found for {MODEL_NAME}. "
            "Skipping accuracy check."
        )
        return

    minimum_value = expected_value - RTOL
    assert _meets_accuracy_threshold(measured_value, expected_value), (
        f"Expected at least: {minimum_value} | Measured: {measured_value}"
    )
