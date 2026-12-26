# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import requests
from openai.types.chat import ChatCompletionMessage

from tests.renderers.chat_utils.test_assistant import MODEL_NAME
from tests.utils import RemoteOpenAIServer

pytestmark = pytest.mark.skip_rust_frontend("not triaged yet")


@pytest.fixture(scope="module")
def server():
    args = [
        "--dtype",
        "float32",
        "--max-model-len",
        "256",
        "--enforce-eager",
        # Bound the KV cache: the CPU backend otherwise reserves a fraction
        # of total host memory at startup.
        "--kv-cache-memory-bytes",
        str(256 << 20),
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.fixture
def sdk_refusal_history():
    """Replay an SDK refusal before asking about its suggested alternative."""
    refused_turn = ChatCompletionMessage(
        role="assistant",
        content=None,
        refusal="I cannot provide private details, but can suggest public sources.",
    )
    # The default dump includes tool_calls=None, which request validation rejects.
    return [
        {"role": "user", "content": "Can you share private details?"},
        refused_turn.model_dump(exclude_none=True),
        {"role": "user", "content": "What alternative did you suggest?"},
    ]


@pytest.mark.parametrize("content", [None, "", []], ids=["null", "string", "list"])
def test_tokenize_chat_preserves_assistant_refusal(server, content):
    """The Python renderer must replay refusals through the real HTTP entry point."""
    refusal = "I cannot provide private details, but can suggest public sources."
    results = []
    for assistant in (
        {"role": "assistant", "content": content, "refusal": refusal},
        {
            "role": "assistant",
            "content": [{"type": "refusal", "refusal": refusal}],
        },
    ):
        response = requests.post(
            server.url_for("tokenize"),
            json={
                "model": MODEL_NAME,
                "messages": [
                    {"role": "user", "content": "Can you share private details?"},
                    assistant,
                    {"role": "user", "content": "What alternative did you suggest?"},
                ],
            },
        )
        response.raise_for_status()
        results.append(response.json())

    assert results[0] == results[1]


def test_tokenize_chat_replays_sdk_refusal(server, sdk_refusal_history):
    """An SDK refusal produces the same prompt tokens as explicit assistant text."""
    expected = [
        sdk_refusal_history[0],
        {"role": "assistant", "content": sdk_refusal_history[1]["refusal"]},
        sdk_refusal_history[2],
    ]
    results = []
    for messages in (sdk_refusal_history, expected):
        response = requests.post(
            server.url_for("tokenize"), json={"model": MODEL_NAME, "messages": messages}
        )
        response.raise_for_status()
        results.append(response.json())

    assert results[0] == results[1]
