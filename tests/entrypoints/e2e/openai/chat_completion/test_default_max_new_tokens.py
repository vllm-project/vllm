# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""In `--override-generation-config`, `default_max_new_tokens` applies only to
requests that leave the output length unset, and `max_new_tokens` caps all."""

import json

import pytest

from tests.utils import RemoteOpenAIServer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"


@pytest.fixture(scope="module")
def server():
    args = [
        "--max-model-len",
        "2048",
        "--enforce-eager",
        "--override-generation-config",
        json.dumps({"default_max_new_tokens": 8, "max_new_tokens": 64}),
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested, expected", [(None, 8), (4, 4), (32, 32), (100, 64)]
)
async def test_default_max_new_tokens(server, requested: int | None, expected: int):
    async with server.get_async_client() as client:
        chat = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "Count from one to one hundred."}],
            temperature=0,
            max_completion_tokens=requested,
            extra_body={"ignore_eos": True},
        )
    assert chat.usage.completion_tokens == expected
    assert chat.choices[0].finish_reason == "length"
