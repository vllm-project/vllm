# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from tests.utils import RemoteOpenAIServer

MODEL_NAME = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def server():
    args = ["--dtype", "bfloat16", "--max-model-len", "256", "--enforce-eager"]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.mark.asyncio
@pytest.mark.parametrize("return_as_token_id", [False, True])
async def test_chat_logprob_bytes_are_each_tokens_own(server, return_as_token_id):
    # Qwen3 splits both emoji across several tokens.
    text = "I love \U0001fae0 and \U0001fabf!"
    async with server.get_async_client() as client:
        completion = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": "Hi"}],
            temperature=0,
            logprobs=True,
            top_logprobs=3,
            extra_body={
                "structured_outputs": {"choice": [text]},
                "chat_template_kwargs": {"enable_thinking": False},
                "return_tokens_as_token_ids": return_as_token_id,
            },
        )

    choice = completion.choices[0]
    assert choice.message.content == text
    entries = choice.logprobs.content
    # A token holding part of a character has bytes, although its `token` is "".
    assert all(entry.bytes for entry in entries)
    assert all(top.bytes for entry in entries for top in entry.top_logprobs)
    joined = b"".join(bytes(entry.bytes) for entry in entries)
    assert joined == f"{text}<|im_end|>".encode()
