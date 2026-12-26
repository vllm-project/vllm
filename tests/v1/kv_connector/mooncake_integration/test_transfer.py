# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check one cold P/D request on otherwise idle Mooncake servers."""

import os
import time

import requests
from prometheus_client.parser import text_string_to_metric_families

BYTES = "vllm:mooncake_bytes_transferred_sum"
FAILURES = (
    "vllm:mooncake_num_failed_transfers_total",
    "vllm:mooncake_num_failed_recvs_total",
)
SOURCES = ("local_compute", "local_cache_hit", "external_kv_transfer")


def _metrics(url: str) -> dict[str, float]:
    response = requests.get(f"{url}/metrics", timeout=10)
    response.raise_for_status()
    values: dict[str, float] = {}
    for family in text_string_to_metric_families(response.text):
        for sample in family.samples:
            if sample.name == "vllm:prompt_tokens_by_source_total":
                key = sample.labels["source"]
            elif sample.name in (BYTES, *FAILURES):
                key = sample.name
            else:
                continue
            values[key] = values.get(key, 0) + sample.value
    return values


def test_cold_transfer():
    """A cold dense prompt without speculative decoding needs no local tail."""
    mode = os.environ["MOONCAKE_MODE"]
    prefill = f"http://localhost:{os.environ['PREFILL_PORT']}"
    decode = f"http://localhost:{os.environ['DECODE_PORT']}"
    proxy = f"http://localhost:{os.environ['PROXY_PORT']}"
    body = {
        "model": os.environ["TEST_MODEL"],
        "prompt": "Station codes:\nOslo: 7183\n"
        + "".join(f"Station {i}: {137 * i + 42}\n" for i in range(32))
        + "Oslo:",
        "temperature": 0,
        "max_tokens": 8,
        "ignore_eos": True,
        "return_token_ids": True,
    }

    def complete(url: str, source: str):
        p0, d0 = _metrics(prefill), _metrics(decode)
        response = requests.post(f"{url}/v1/completions", json=body, timeout=120)
        response.raise_for_status()
        choice = response.json()["choices"][0]
        assert choice["finish_reason"] == "length"
        assert len(choice["token_ids"]) == body["max_tokens"]
        prompt_len = len(choice["prompt_token_ids"])
        assert prompt_len > 0

        # The two engines publish stats independently of the response.
        # Once D has accounted for this prompt, a wrong source is conclusive.
        deadline = time.monotonic() + 15
        while True:
            p = {k: v - p0[k] for k, v in _metrics(prefill).items()}
            d = {k: v - d0[k] for k, v in _metrics(decode).items()}
            for name in FAILURES:
                assert p[name] == d[name] == 0, f"Mooncake failure: P={p} D={d}"
            total = sum(d[key] for key in SOURCES)
            if total >= prompt_len:
                assert total == d[source] == prompt_len, (
                    f"Expected {prompt_len} tokens from {source} on D: {d}"
                )
                transferred = (d if mode == "pull" else p)[BYTES]
                if source == "local_compute":
                    assert transferred == 0
                    break
                if transferred > 0:
                    break
            assert time.monotonic() < deadline, f"Missing {mode} metrics: P={p} D={d}"
            time.sleep(0.2)

        print(f"Mooncake {mode} {url} deltas: P={p} D={d}")
        return choice

    local = complete(decode, "local_compute")
    remote = complete(proxy, "external_kv_transfer")
    assert remote["prompt_token_ids"] == local["prompt_token_ids"]
    assert remote["token_ids"] == local["token_ids"]
