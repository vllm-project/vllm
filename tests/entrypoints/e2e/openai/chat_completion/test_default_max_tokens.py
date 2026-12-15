# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`--default-max-tokens` applies only to requests that leave the output length
unset; a request that sets it may ask for more."""

import pytest

from tests.utils import RemoteOpenAIServer

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_MAX_TOKENS = 8

pytestmark = pytest.mark.skip_rust_frontend(
    "--default-max-tokens is not implemented in the Rust frontend"
)


@pytest.fixture(scope="module")
def server():
    args = [
        "--max-model-len",
        "2048",
        "--enforce-eager",
        "--default-max-tokens",
        str(DEFAULT_MAX_TOKENS),
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.mark.asyncio
@pytest.mark.parametrize("max_completion_tokens", [None, 4, 32])
async def test_default_max_tokens(server, max_completion_tokens: int | None):
    async with server.get_async_client() as client:
        chat = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "Count from one to one hundred."}],
            temperature=0,
            max_completion_tokens=max_completion_tokens,
            extra_body={"ignore_eos": True},
        )
    expected = max_completion_tokens or DEFAULT_MAX_TOKENS
    assert chat.usage.completion_tokens == expected
    assert chat.choices[0].finish_reason == "length"
