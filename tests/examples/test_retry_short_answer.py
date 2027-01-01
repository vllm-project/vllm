# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import httpx
import pytest

from examples.reasoning.retry_short_answer import short_answer

pytestmark = pytest.mark.skip_global_cleanup


def reply(content, tokens, finish="repetition", reason="repetition_detected"):
    return {
        "choices": [
            {
                "message": {"content": content, "reasoning": "private"},
                "finish_reason": finish,
                "stop_reason": reason,
            }
        ],
        "usage": {"completion_tokens": tokens},
    }


def run(*responses):
    requests = []

    def serve(request):
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=responses[len(requests) - 1])

    with httpx.Client(
        base_url="http://localhost/v1/", transport=httpx.MockTransport(serve)
    ) as client:
        result = short_answer(
            client,
            "model",
            "Pick A or B",
            valid_format=lambda text: text in {"A", "B"},
            max_completion_tokens=64,
        )
    return result, requests


def test_retry_spends_only_the_remainder_and_drops_the_first_answer():
    result, (first, retry) = run(reply("xy" * 12, 43), reply(" B\n", 2, "stop", None))
    assert result == ("B", 45)
    assert first["messages"] == [{"role": "user", "content": "Pick A or B"}]
    assert first["max_completion_tokens"] == 64
    assert first["chat_template_kwargs"]["enable_thinking"] is True
    assert first["repetition_detection"]["min_count"] == 4
    assert retry == {
        **first,
        "max_completion_tokens": 21,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def test_second_repetition_does_not_trigger_a_third_request():
    result, requests = run(reply("x" * 24, 30), reply("y" * 24, 24))
    assert result == (None, 54)
    assert len(requests) == 2


def test_retry_at_the_budget_boundary():
    result, (_, retry) = run(reply("x" * 24, 62), reply("A", 2, "stop", None))
    assert retry["max_completion_tokens"] == 2
    assert result == ("A", 64)


def test_do_not_replay_a_tool_call():
    first = reply("x" * 24, 24)
    first["choices"][0]["message"]["tool_calls"] = [{"id": "call_1"}]
    result, requests = run(first)
    assert result == (None, 24)
    assert len(requests) == 1


@pytest.mark.parametrize(
    ("first", "expected"),
    [
        (reply("A", 4, "stop", None), ("A", 4)),
        (reply("x" * 24, 24, "stop", None), (None, 24)),
        (reply("x" * 24, 24, "length", None), (None, 24)),
        (reply(None, 24), (None, 24)),
        (reply("  ", 24), (None, 24)),
        (reply("B", 24), (None, 24)),
        (reply("x" * 24, 24, reason=None), (None, 24)),
        (reply("x" * 24, 63), (None, 63)),
        (reply("x" * 24, 64), (None, 64)),
    ],
)
def test_no_retry(first, expected):
    result, requests = run(first)
    assert result == expected
    assert len(requests) == 1


@pytest.mark.parametrize("tokens", [None, -1, 0, True, 65])
def test_invalid_usage_stops_before_retry(tokens):
    with pytest.raises(ValueError, match="completion token count"):
        run(reply("x" * 24, tokens))


def test_reject_usage_above_the_remaining_budget():
    with pytest.raises(ValueError, match="completion token count"):
        run(reply("x" * 24, 60), reply("B", 5, "stop", None))
