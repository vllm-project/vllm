# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HTTP requests and Prometheus counters for disaggregated serving tests."""

import requests
from prometheus_client.parser import text_string_to_metric_families

PROMPT_SOURCES = ("local_compute", "local_cache_hit", "external_kv_transfer")


def complete(url: str, model: str, prompt: str, max_tokens: int, **options) -> dict:
    """Run a greedy completion and return the full response, including usage."""
    response = requests.post(
        f"{url}/v1/completions",
        json={
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            **options,
        },
        timeout=120,
    )
    response.raise_for_status()
    return response.json()


def fetch_metrics(url: str, *counters: str) -> dict[str, float]:
    """Read prompt sources and connector counters in one scrape per server."""
    response = requests.get(f"{url}/metrics", timeout=10)
    response.raise_for_status()
    values: dict[str, float] = {}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name == "vllm:prompt_tokens_by_source_total":
                key = sample.labels["source"]
            elif sample.name in counters:
                key = sample.name
            else:
                continue
            values[key] = values.get(key, 0) + sample.value
    return values


def metrics_delta(
    before: dict[str, float], after: dict[str, float]
) -> dict[str, float]:
    return {key: after[key] - value for key, value in before.items()}
