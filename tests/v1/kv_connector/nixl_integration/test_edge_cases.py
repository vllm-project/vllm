# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import openai

from tests.models.utils import check_logprobs_close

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


def _extract_output(completion) -> tuple[list[str], str, list[dict[str, float]]]:
    choice = completion.choices[0]
    assert choice.logprobs is not None
    return choice.logprobs.tokens, choice.text, choice.logprobs.top_logprobs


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
        model=MODEL, prompt=SHORT_PROMPT, temperature=0, logprobs=5
    )
    proxy_output = _extract_output(completion)
    completion = prefill_client.completions.create(
        model=MODEL, prompt=SHORT_PROMPT, temperature=0, logprobs=5
    )
    prefill_output = _extract_output(completion)
    print(f"SMALL PROMPT: proxy_response={proxy_output[1]!r}")
    check_logprobs_close(
        outputs_0_lst=[prefill_output],
        outputs_1_lst=[proxy_output],
        name_0="prefill",
        name_1="proxy",
    )

    # (2) Check that we can handle a full prefix cache
    # hit on the D worker but not on the P worker.
    # (2a): prime the D worker.
    completion = decode_client.completions.create(
        model=MODEL, prompt=PROMPT, temperature=0, logprobs=5
    )
    decode_output = _extract_output(completion)
    # (2b): send via the P/D setup
    completion = proxy_client.completions.create(
        model=MODEL, prompt=PROMPT, temperature=0, logprobs=5
    )
    proxy_output = _extract_output(completion)
    print(f"FULL CACHE HIT: proxy_response={proxy_output[1]!r}")
    check_logprobs_close(
        outputs_0_lst=[decode_output],
        outputs_1_lst=[proxy_output],
        name_0="decode",
        name_1="proxy",
    )

    # (3) Check that we can handle a partial prefix cache
    # hit on the D worker.
    completion = proxy_client.completions.create(
        model=MODEL, prompt=LONG_PROMPT, temperature=0, logprobs=5
    )
    proxy_output = _extract_output(completion)
    completion = prefill_client.completions.create(
        model=MODEL, prompt=LONG_PROMPT, temperature=0, logprobs=5
    )
    prefill_output = _extract_output(completion)
    print(f"PARTIAL CACHE HIT: proxy_response={proxy_output[1]!r}")
    check_logprobs_close(
        outputs_0_lst=[prefill_output],
        outputs_1_lst=[proxy_output],
        name_0="prefill",
        name_1="proxy",
    )
