# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import httpx
import pytest

from tests.utils import RemoteLaunchRenderServer
from vllm.tokenizers import get_tokenizer

pytestmark = pytest.mark.skip_rust_frontend(
    "`vllm launch render` does not start the Rust frontend yet"
)

MODEL = "vllm/tiny-random-LlamaForCausalLM"
CHAT = "/v1/chat/completions/render"
TEMPLATE = (
    "{{ messages[-1].content }}<end>"
    "{% if add_generation_prompt %}<assistant>{% endif %}"
)
_CONFLICTING_FLAGS = {"add_generation_prompt": True, "continue_final_message": True}


@pytest.fixture(scope="module")
def client():
    args = [
        "--chat-template",
        TEMPLATE,
        "--default-chat-template-kwargs",
        '{"continue_final_message": true}',
    ]
    with (
        RemoteLaunchRenderServer(MODEL, args) as server,
        httpx.Client(base_url=server.url_for(""), timeout=30) as client,
    ):
        yield client


@pytest.fixture(scope="module")
def tokenizer():
    return get_tokenizer(MODEL)


@pytest.mark.parametrize(
    "flags,expected",
    [
        ({}, "Hello"),
        ({"continue_final_message": None}, "Hello"),
        ({"chat_template_kwargs": {"continue_final_message": None}}, "Hello"),
        (
            {"chat_template_kwargs": {"continue_final_message": False}},
            "Hello<end><assistant>",
        ),
        (
            {
                "continue_final_message": False,
                "add_generation_prompt": False,
                "chat_template_kwargs": {"add_generation_prompt": True},
            },
            "Hello<end>",
        ),
    ],
)
def test_chat_and_tokenize_generation_flags(client, tokenizer, flags, expected):
    body = {"messages": [{"role": "assistant", "content": "Hello"}], **flags}
    render = client.post(CHAT, json=body)
    tokenize = client.post("/tokenize", json=body)
    assert render.status_code == tokenize.status_code == 200
    ids = tokenizer.encode(expected, add_special_tokens=False)
    assert render.json()["token_ids"] == tokenize.json()["tokens"] == ids


@pytest.mark.parametrize(
    "status,expected",
    [
        ("completed", "Hello<end><assistant>"),
        ("in_progress", "Hello"),
        ("incomplete", "Hello"),
    ],
)
def test_responses_status_overrides_flags(client, tokenizer, status, expected):
    message = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": status,
        "content": [{"type": "output_text", "text": "Hello", "annotations": []}],
    }
    response = client.post(
        "/v1/responses/render",
        json={"input": [message], "chat_template_kwargs": _CONFLICTING_FLAGS},
    )
    assert response.status_code == 200, response.text
    assert response.json()["token_ids"] == tokenizer.encode(
        expected, add_special_tokens=False
    )


@pytest.fixture(scope="module")
def harmony_client():
    with (
        RemoteLaunchRenderServer("openai/gpt-oss-20b", []) as server,
        httpx.Client(base_url=server.url_for(""), timeout=30) as client,
    ):
        yield client


@pytest.mark.parametrize(
    "template_kwargs, overrides, error",
    [
        ({"chat_template": 123}, {}, None),
        (_CONFLICTING_FLAGS, {"add_generation_prompt": None}, "Cannot set both"),
        (_CONFLICTING_FLAGS, {"add_generation_prompt": False}, None),
        (
            {"add_generation_prompt": True, "continue_final_message": "false"},
            {"add_generation_prompt": None},
            "continue_final_message must be a boolean or null",
        ),
    ],
)
def test_harmony_generation_flag_validation(
    harmony_client, template_kwargs, overrides, error
):
    body = {
        "messages": [{"role": "user", "content": "Hello"}],
        "chat_template_kwargs": template_kwargs,
        **overrides,
    }
    render = harmony_client.post(CHAT, json=body)
    tokenize = harmony_client.post("/tokenize", json=body)
    if error is None:
        assert render.status_code == tokenize.status_code == 200
        rendered = render.json()
        assert rendered["token_ids"] == tokenize.json()["tokens"]
        assert rendered["parse_context"]["chat_template_kwargs"] == {}
    else:
        assert render.status_code == tokenize.status_code == 400
        assert render.json()["error"] == tokenize.json()["error"]
        assert error in render.json()["error"]["message"]
