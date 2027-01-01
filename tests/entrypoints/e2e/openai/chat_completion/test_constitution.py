# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""E2E: --constitution is injected server-side on every chat-like render."""

import pytest
import requests

from tests.utils import RemoteOpenAIServer

# The Rust frontend does not implement --constitution.
pytestmark = pytest.mark.skip_rust_frontend(
    "constitution is not implemented in the Rust frontend"
)

MODEL_NAME = "Qwen/Qwen3-0.6B"
CONSTITUTION = "# Constitution\n\n1. Be honest.\n2. Be safe.\n"


@pytest.fixture(scope="module")
def constitution_file(tmp_path_factory):
    f = tmp_path_factory.mktemp("constitution") / "constitution.md"
    f.write_text(CONSTITUTION)
    return f


@pytest.fixture(scope="module")
def server(constitution_file):
    args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--enforce-eager",
        "--constitution",
        str(constitution_file),
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


def _rendered_text(server, messages) -> str:
    r = requests.post(
        server.url_for("tokenize"),
        json={"model": MODEL_NAME, "messages": messages, "return_token_strs": True},
        timeout=60,
    )
    r.raise_for_status()
    return "".join(r.json()["token_strs"])


def test_constitution_injected_when_client_sends_no_system_message(server):
    text = _rendered_text(server, [{"role": "user", "content": "hi"}])
    assert "Be honest." in text
    assert text.index("Be honest.") < text.index("hi")


def test_constitution_merges_before_client_system_message(server):
    text = _rendered_text(
        server,
        [
            {"role": "system", "content": "You are the bank assistant."},
            {"role": "user", "content": "hi"},
        ],
    )
    assert "Be honest." in text
    assert "You are the bank assistant." in text
    assert text.index("Be honest.") < text.index("You are the bank assistant.")


def test_inline_literal_constitution(tmp_path_factory):
    args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "4096",
        "--enforce-eager",
        "--constitution",
        "Be terse.",
    ]
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        text = _rendered_text(remote_server, [{"role": "user", "content": "hi"}])
    assert "Be terse." in text
