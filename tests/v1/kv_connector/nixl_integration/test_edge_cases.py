# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import time

import httpx
import openai

PREFILL_HOST = os.getenv("PREFILL_HOST", "localhost")
PREFILL_PORT = os.getenv("PREFILL_PORT", None)
DECODE_HOST = os.getenv("DECODE_HOST", "localhost")
DECODE_PORT = os.getenv("DECODE_PORT", None)
PROXY_HOST = os.getenv("PROXY_HOST", "localhost")
PROXY_PORT = os.getenv("PROXY_PORT", None)

if PREFILL_PORT is None or DECODE_PORT is None or PROXY_PORT is None:
    raise ValueError("Please set the PREFILL_PORT, DECODE_PORT, and PROXY_PORT.")

LONG_PROMPT = "Red Hat is the best company in the world to work for because it works on open source software, which means that all the contributions are delivered to the community. As a result, when working on projects like vLLM we are able to meet many amazing people from various organizations like AMD, Google, NVIDIA, "  # noqa: E501
PROMPT = "Red Hat is the best company in the world to work for because it works on open source software, which means that all the contributions are delivered to the community. As a result,"  # noqa: E501
SHORT_PROMPT = "Red Hat is "


def test_edge_cases():
    # Set the OpenAI API key and base URL
    decode_client = openai.OpenAI(
        api_key="MY_KEY",
        base_url=f"http://{DECODE_HOST}:{DECODE_PORT}/v1",
    )
    prefill_client = openai.OpenAI(
        api_key="MY_KEY",
        base_url=f"http://{PREFILL_HOST}:{PREFILL_PORT}/v1",
    )
    proxy_client = openai.OpenAI(
        api_key="MY_KEY",
        base_url=f"http://{PROXY_HOST}:{PROXY_PORT}/v1",
    )

    # Get the list of models
    models = decode_client.models.list()
    MODEL = models.data[0].id

    # (1) Check that we can handle a very short prompt,
    # less than the length of the block size.
    completion = proxy_client.completions.create(
        model=MODEL, prompt=SHORT_PROMPT, temperature=0
    )
    proxy_response = completion.choices[0].text
    completion = prefill_client.completions.create(
        model=MODEL, prompt=SHORT_PROMPT, temperature=0
    )
    prefill_response = completion.choices[0].text
    print(f"SMALL PROMPT: {proxy_response=}")
    assert proxy_response == prefill_response

    # (2) Check that we can handle a full prefix cache
    # hit on the D worker but not on the P worker.
    # (2a): prime the D worker.
    completion = decode_client.completions.create(
        model=MODEL, prompt=PROMPT, temperature=0
    )
    decode_response = completion.choices[0].text
    # (2b): send via the P/D setup
    completion = proxy_client.completions.create(
        model=MODEL, prompt=PROMPT, temperature=0
    )
    proxy_response = completion.choices[0].text
    print(f"FULL CACHE HIT: {proxy_response=}")
    assert proxy_response == decode_response

    # (3) Check that we can handle a partial prefix cache
    # hit on the D worker.
    completion = proxy_client.completions.create(
        model=MODEL, prompt=LONG_PROMPT, temperature=0
    )
    proxy_response = completion.choices[0].text
    completion = prefill_client.completions.create(
        model=MODEL, prompt=LONG_PROMPT, temperature=0
    )
    prefill_response = completion.choices[0].text
    print(f"PARTIAL CACHE HIT: {proxy_response=}")
    assert proxy_response == prefill_response

    # (4) Check that the children of an n > 1 decode request share one read of
    # the prefill's KV. The prefill frees it after the first read, so another
    # read would send a notification the prefill no longer recognizes.
    expired_before = notifications_after_expiry(prefill_client)
    completion = prefill_client.completions.create(
        model=MODEL,
        prompt=LONG_PROMPT,
        max_tokens=1,
        extra_body={
            "kv_transfer_params": {
                "do_remote_decode": True,
                "do_remote_prefill": False,
                "remote_engine_id": None,
                "remote_block_ids": None,
                "remote_host": None,
                "remote_port": None,
            }
        },
    )
    kv_transfer_params = completion.model_extra["kv_transfer_params"]
    completion = decode_client.completions.create(
        model=MODEL,
        prompt=LONG_PROMPT,
        n=4,
        # n > 1 rejects greedy sampling; top_k=1 keeps the children identical,
        # up to numerical near-ties in later tokens.
        max_tokens=1,
        temperature=1.0,
        extra_body={"top_k": 1, "kv_transfer_params": kv_transfer_params},
    )
    texts = [choice.text for choice in completion.choices]
    print(f"PARALLEL SAMPLING: {texts=}")
    assert texts == [texts[0]] * 4
    assert wait_for_notifications_after_expiry(prefill_client) == expired_before


def notifications_after_expiry(client: openai.OpenAI) -> float:
    metrics = httpx.get(f"{str(client.base_url).removesuffix('/v1/')}/metrics").text
    values = [
        float(line.rsplit(" ", 1)[1])
        for line in metrics.splitlines()
        if line.startswith("vllm:nixl_num_notifications_after_expiry_total")
    ]
    assert values, "Prefill doesn't report vllm:nixl_num_notifications_after_expiry"
    return sum(values)


def wait_for_notifications_after_expiry(
    client: openai.OpenAI, num_stable_polls: int = 5, max_polls: int = 30
) -> float:
    """The metric once the prefill has drained the decode's notifications."""
    model = client.models.list().data[0].id
    value = notifications_after_expiry(client)
    stable_polls = 0
    for _ in range(max_polls):
        # Steps the prefill, which drains notifications and logs metrics.
        client.completions.create(model=model, prompt=SHORT_PROMPT, max_tokens=1)
        time.sleep(1)
        new_value = notifications_after_expiry(client)
        stable_polls = stable_polls + 1 if new_value == value else 0
        value = new_value
        if stable_polls == num_stable_polls:
            break
    return value
