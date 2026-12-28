# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project


import base64
from io import BytesIO

import pytest
import requests
import torch

from tests.utils import RemoteOpenAIServer

pytestmark = pytest.mark.skip_rust_frontend("does not support --max-tokenize-tokens")

MODEL_NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"


@pytest.fixture(scope="module")
def tokenizer_server():
    args = [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "8192",
        "--max-tokenize-tokens",
        "64",
        "--enable-prompt-embeds",
        "--enforce-eager",
        "--max-num-seqs",
        "128",
    ]

    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


def test_tokenize_request_rejects_over_limit_requests(tokenizer_server):
    response = requests.post(
        tokenizer_server.url_for("tokenize"),
        json={"model": MODEL_NAME, "prompt": "hello " * 80},
    )

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["param"] == "input_tokens"
    assert "maximum context length" in error["message"]


def test_tokenize_chat_checks_expanded_prompt_embeds_length(tokenizer_server):
    buffer = BytesIO()
    torch.save(torch.ones((65, 576), dtype=torch.bfloat16), buffer)
    encoded_embeds = base64.b64encode(buffer.getvalue()).decode("ascii")
    response = requests.post(
        tokenizer_server.url_for("tokenize"),
        json={
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "prompt_embeds", "data": encoded_embeds}],
                }
            ],
        },
        timeout=10,
    )

    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["param"] == "input_tokens"
    assert "maximum context length" in error["message"]


@pytest.mark.parametrize("endpoint", ["tokenize", "v1/chat/completions"])
def test_reject_request_tokenizer_options(tokenizer_server, endpoint):
    request = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": "hello"}],
        "chat_template_kwargs": {"padding": False},
    }
    if endpoint == "v1/chat/completions":
        request["max_completion_tokens"] = 1
    response = requests.post(
        tokenizer_server.url_for(endpoint),
        json=request,
        timeout=10,
    )
    assert response.status_code == 400, response.text
    assert response.json()["error"]["param"] == "chat_template_kwargs"


def test_tokenize_accepts_template_variables(tokenizer_server):
    response = requests.post(
        tokenizer_server.url_for("tokenize"),
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "hello"}],
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=10,
    )
    assert response.status_code == 200, response.text
    assert response.json()["tokens"]
