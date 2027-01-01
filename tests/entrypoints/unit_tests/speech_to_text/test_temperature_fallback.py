# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from vllm.entrypoints.speech_to_text.base.temperature_fallback import (
    TEMPERATURES,
    generate_with_temperature_fallback,
    needs_fallback,
)
from vllm.sampling_params import SamplingParams

pytestmark = pytest.mark.cpu_test

VOCAB_SIZE = 51866
LOOPING = [7, 8, 9, 10] * 80
DIVERSE = list(range(1000, 50000, 613))


def _completion(token_ids, cumulative_logprob=None, text=""):
    return SimpleNamespace(
        token_ids=token_ids, cumulative_logprob=cumulative_logprob, text=text
    )


@pytest.mark.parametrize(
    ("token_ids", "cumulative_logprob", "expected"),
    [
        ([], None, True),
        (LOOPING, None, True),
        (DIVERSE, None, False),
        (DIVERSE, -0.5 * len(DIVERSE), False),
        (DIVERSE, -1.5 * len(DIVERSE), True),
    ],
)
def test_needs_fallback(token_ids, cumulative_logprob, expected):
    completion = _completion(token_ids, cumulative_logprob)
    assert needs_fallback(completion, VOCAB_SIZE) is expected


def test_repeated_sentence_is_not_treated_as_a_loop():
    """A sentence said twice in one 30s chunk is normal long-form audio."""
    text = "Mary had a little lamb, its fleece was white as snow. " * 2
    completion = _completion(list(range(40)), text=text)
    assert needs_fallback(completion, VOCAB_SIZE) is False


def test_repeated_short_phrase_still_needs_fallback():
    text = "thank you. " * 12
    completion = _completion([7, 8] * 12, text=text)
    assert needs_fallback(completion, VOCAB_SIZE) is True


def test_long_form_keeps_a_repeated_sentence():
    text = "Mary had a little lamb, its fleece was white as snow. " * 2
    completion = _completion(
        list(range(20)) * 2,
        cumulative_logprob=-100,
        text=text,
    )
    assert needs_fallback(completion, VOCAB_SIZE, long_form=True) is False


def test_long_form_retries_a_short_ngram_loop():
    completion = _completion([7, 8] * 12, cumulative_logprob=-0.1)
    assert needs_fallback(completion, VOCAB_SIZE, long_form=True) is True


@pytest.mark.asyncio
async def test_retries_until_clean_output():
    calls: list[tuple[float, str]] = []

    async def generate(prompt, params, request_id, **kwargs):
        calls.append((params.temperature, request_id))
        token_ids = LOOPING if params.temperature < 0.4 else DIVERSE
        yield SimpleNamespace(outputs=[_completion(token_ids)])

    sampling_params = SamplingParams(temperature=0.0)
    outputs = [
        out
        async for out in generate_with_temperature_fallback(
            generate, {"prompt": "x"}, sampling_params, "req", VOCAB_SIZE
        )
    ]

    assert calls == [(0.0, "req"), (0.2, "req-fallback-1"), (0.4, "req-fallback-2")]
    assert [out.outputs[0].token_ids for out in outputs] == [DIVERSE]
    # The caller's params are left untouched.
    assert sampling_params.temperature == 0.0
    assert sampling_params.logprobs is None


@pytest.mark.asyncio
async def test_keeps_last_attempt_when_all_fail():
    temperatures: list[float] = []

    async def generate(prompt, params, request_id, **kwargs):
        temperatures.append(params.temperature)
        yield SimpleNamespace(outputs=[_completion(LOOPING)])

    outputs = [
        out
        async for out in generate_with_temperature_fallback(
            generate,
            {"prompt": "x"},
            SamplingParams(temperature=0.0),
            "req",
            VOCAB_SIZE,
        )
    ]

    assert temperatures == list(TEMPERATURES)
    assert len(outputs) == 1
    assert outputs[0].outputs[0].token_ids == LOOPING


@pytest.mark.asyncio
async def test_long_form_keeps_temperature_zero_when_every_attempt_loops():
    temperatures: list[float] = []

    async def generate(prompt, params, request_id, **kwargs):
        temperatures.append(params.temperature)
        token = int(params.temperature * 10) + 7
        yield SimpleNamespace(
            outputs=[_completion([token, token + 1, token + 2, token + 3] * 20)]
        )

    outputs = [
        out
        async for out in generate_with_temperature_fallback(
            generate,
            {"prompt": "x"},
            SamplingParams(temperature=0.0),
            "req",
            VOCAB_SIZE,
            long_form=True,
        )
    ]

    assert temperatures == list(TEMPERATURES)
    assert outputs[0].outputs[0].token_ids[0] == 7


@pytest.mark.asyncio
async def test_on_attempt_reports_each_attempt_id_before_generate():
    events: list[tuple[str, str]] = []
    seen_kwargs: list[dict] = []

    async def generate(prompt, params, request_id, **kwargs):
        events.append(("generate", request_id))
        seen_kwargs.append(dict(kwargs))
        token_ids = LOOPING if params.temperature < 0.4 else DIVERSE
        yield SimpleNamespace(outputs=[_completion(token_ids)])

    outputs = [
        out
        async for out in generate_with_temperature_fallback(
            generate,
            {"prompt": "x"},
            SamplingParams(temperature=0.0),
            "req",
            VOCAB_SIZE,
            on_attempt=lambda attempt_id: events.append(("on_attempt", attempt_id)),
            data_parallel_rank=1,
        )
    ]

    assert events == [
        ("on_attempt", "req"),
        ("generate", "req"),
        ("on_attempt", "req-fallback-1"),
        ("generate", "req-fallback-1"),
        ("on_attempt", "req-fallback-2"),
        ("generate", "req-fallback-2"),
    ]
    assert seen_kwargs == [{"data_parallel_rank": 1}] * 3
    assert [out.outputs[0].token_ids for out in outputs] == [DIVERSE]
