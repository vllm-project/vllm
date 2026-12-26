# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Verify spec-decode admission with real NIXL transfers and an exact-fit pool."""

import os

import pytest
import requests
from prometheus_client.parser import text_string_to_metric_families

TIMEOUT_S = 60


def _remote_prompt_tokens(url: str) -> float:
    response = requests.get(f"{url}/metrics", timeout=TIMEOUT_S)
    response.raise_for_status()
    return sum(
        sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
        if sample.name == "vllm:prompt_tokens_by_source_total"
        and sample.labels.get("source") == "external_kv_transfer"
    )


@pytest.mark.parametrize(
    ("prompt_len", "token_offset", "max_tokens"),
    [(126, 1000, 2), (127, 10000, 1)],
    ids=["room-in-last-block", "capped-by-max-model-len"],
)
def test_async_load_admits_request_filling_free_blocks(
    prompt_len, token_offset, max_tokens
):
    """Four 32-token blocks suffice for the prompt and capped first spec step."""
    prefill_host = os.getenv("PREFILL_HOST", "localhost")
    decode_host = os.getenv("DECODE_HOST", "localhost")
    prefill_url = f"http://{prefill_host}:{os.environ['PREFILL_PORT']}"
    decode_url = f"http://{decode_host}:{os.environ['DECODE_PORT']}"

    models = requests.get(f"{decode_url}/v1/models", timeout=TIMEOUT_S)
    models.raise_for_status()
    model = models.json()["data"][0]["id"]
    # Distinct prefixes keep the second case from hitting the local cache.
    prompt = [token_offset + 7 * i for i in range(prompt_len)]
    prefill = requests.post(
        f"{prefill_url}/v1/completions",
        json={
            "model": model,
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0,
            "kv_transfer_params": {
                "do_remote_decode": True,
                "do_remote_prefill": False,
                "remote_engine_id": None,
                "remote_block_ids": None,
                "remote_host": None,
                "remote_port": None,
            },
        },
        timeout=TIMEOUT_S,
    )
    prefill.raise_for_status()
    prefill_output = prefill.json()
    assert prefill_output["usage"]["prompt_tokens"] == prompt_len
    transfer = prefill_output["kv_transfer_params"]
    assert transfer["remote_block_ids"]

    before = _remote_prompt_tokens(decode_url)
    decode = requests.post(
        f"{decode_url}/v1/completions",
        json={
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0,
            "ignore_eos": True,
            "kv_transfer_params": transfer,
        },
        timeout=TIMEOUT_S,
    )
    decode.raise_for_status()
    usage = decode.json()["usage"]
    assert usage["prompt_tokens"] == prompt_len
    assert usage["completion_tokens"] == max_tokens
    assert _remote_prompt_tokens(decode_url) > before
