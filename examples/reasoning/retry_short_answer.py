# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Retry a short answer once before displaying it.

Run `vllm serve Qwen/Qwen3-8B --reasoning-parser qwen3`, then
`python examples/reasoning/retry_short_answer.py`.

Use this only for tasks with a known answer format where repetition is
unexpected. Request-wide detection can also stop reasoning or legitimate
copies. A retry uses a second prefill and may change the answer.
"""

from collections.abc import Callable

import httpx


def short_answer(
    client: httpx.Client,
    model: str,
    question: str,
    *,
    valid_format: Callable[[str], bool],
    max_completion_tokens: int,
) -> tuple[str | None, int]:
    """Return a complete answer or None, and completion tokens across attempts."""
    if max_completion_tokens <= 0:
        raise ValueError("Expected a positive completion token budget")

    used = 0
    for thinking in (True, False):
        remaining = max_completion_tokens - used
        response = client.post(
            "chat/completions",
            json={
                "model": model,
                "messages": [{"role": "user", "content": question}],
                "temperature": 0,
                "max_completion_tokens": remaining,
                "chat_template_kwargs": {"enable_thinking": thinking},
                "repetition_detection": {
                    "min_pattern_size": 6,
                    "max_pattern_size": 32,
                    "min_count": 4,
                },
            },
        )
        response.raise_for_status()
        result = response.json()
        # Charge the entire generation, including reasoning and discarded text.
        tokens = (result.get("usage") or {}).get("completion_tokens")
        if type(tokens) is not int or not 0 < tokens <= remaining:
            raise ValueError("Missing or invalid completion token count")
        used += tokens

        choice = result["choices"][0]
        message = choice["message"]
        answer = (message.get("content") or "").strip()
        if not answer or message.get("tool_calls"):
            break
        valid = valid_format(answer)
        if choice["finish_reason"] == "stop" and valid:
            return answer, used
        # Leave room for at least one answer token and the end marker.
        if (
            valid
            or choice["finish_reason"] != "repetition"
            or choice.get("stop_reason") != "repetition_detected"
            or max_completion_tokens - used < 2
        ):
            break

    return None, used


if __name__ == "__main__":
    with httpx.Client(base_url="http://127.0.0.1:8000/v1/", timeout=60) as client:
        answer, tokens = short_answer(
            client,
            "Qwen/Qwen3-8B",
            "Which number is even, A) 3 or B) 4? Reply with just A or B.",
            valid_format=lambda text: text in {"A", "B"},
            max_completion_tokens=512,
        )
        print("Answer:", answer)
        print("Completion tokens:", tokens)
