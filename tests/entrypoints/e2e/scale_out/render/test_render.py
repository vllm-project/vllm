# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for the /render endpoints that expose prompt preprocessing."""

import json
from http import HTTPStatus

import httpx
import numpy as np
import pytest
import pytest_asyncio
from PIL import Image

from tests.entrypoints.unit_tests.scale_out.render.test_render import (
    MODEL_NAME,
)
from tests.utils import RemoteLaunchRenderServer
from vllm.multimodal.utils import encode_image_url, encode_video_url
from vllm.tokenizers import get_tokenizer

pytestmark = pytest.mark.skip_rust_frontend(
    "`vllm launch render` does not start the Rust frontend yet"
)

GPT_OSS_MODEL_NAME = "openai/gpt-oss-20b"
MISTRAL_MODEL_NAME = "mistralai/Magistral-Small-2509"
DEEPSEEK_V41_MODEL_NAME = "deepseek-ai/DeepSeek-V4.1-Flash"


@pytest.fixture(scope="module")
def server():
    args: list[str] = ["--trust-request-chat-template"]

    with RemoteLaunchRenderServer(MODEL_NAME, args) as remote_server:
        yield remote_server


def test_cohere_request_template_rejected_with_server_template():
    pytest.importorskip("cohere_melody")
    model = "facebook/opt-125m"
    args = [
        "--tokenizer-mode",
        "cohere",
        "--served-model-name",
        model,
        "--trust-request-chat-template",
        "--chat-template",
        "{{ 'Configured template' }}",
        "--chat-template-content-format",
        "openai",
    ]
    with RemoteLaunchRenderServer(model, args) as cohere_server:
        chat = {
            "model": model,
            "messages": [{"role": "user", "content": "Hello"}],
        }
        for endpoint in ("v1/chat/completions/render", "tokenize"):
            url = cohere_server.url_for(endpoint)
            valid = httpx.post(url, json=chat, timeout=10)
            assert valid.status_code == 200
            invalid = httpx.post(
                url,
                json={**chat, "chat_template": "{{ 'Request template' }}"},
                timeout=10,
            )
            assert invalid.status_code == 400
            assert invalid.json()["error"]["param"] == "chat_template"

        invalid_responses = httpx.post(
            cohere_server.url_for("v1/responses/render"),
            json={
                "model": model,
                "input": "Hello",
                "chat_template_kwargs": {"chat_template": "{{ 'Request template' }}"},
            },
            timeout=10,
        )
        assert invalid_responses.status_code == 400
        assert invalid_responses.json()["error"]["param"] == "chat_template"


@pytest_asyncio.fixture
async def client(server):
    async with httpx.AsyncClient(
        base_url=server.url_for(""), timeout=30.0
    ) as http_client:
        yield http_client


@pytest.mark.asyncio
async def test_responses_render_basic(client):
    response = await client.post(
        "/v1/responses/render",
        json={
            "model": MODEL_NAME,
            "input": "When should a Responses handler return an empty string?",
            "max_output_tokens": 7,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["model"] == MODEL_NAME
    assert data["request_id"].startswith("resp_")
    assert data["sampling_params"]["max_tokens"] == 7
    assert data["token_ids"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", [None, "other", "search"])
async def test_responses_render_references_only_template_tools(client, tool_name):
    search = {
        "type": "function",
        "name": "search",
        "defer_loading": True,
        "parameters": {"type": "object", "properties": {}},
    }
    tools = [{"type": "function", "function": {"name": tool_name}}] if tool_name else []
    template = (
        "{% for message in messages if message.role == 'tool' %}"
        "{% if message.content is string %}{{ message.content }}{% else %}"
        "{% for part in message.content %}"
        "{{ part.name if part.type == 'tool_reference' else part.text }}"
        "{% endfor %}{% endif %}{% endfor %}"
    )
    response = await client.post(
        "/v1/responses/render",
        json={
            "model": MODEL_NAME,
            "input": [
                {"type": "tool_search_call", "call_id": "c1", "arguments": {}},
                {"type": "tool_search_output", "call_id": "c1", "tools": [search]},
            ],
            "tools": [{"type": "tool_search", "execution": "client"}, search],
            "chat_template_kwargs": {"chat_template": template, "tools": tools},
        },
    )
    assert response.status_code == 200
    prompt = get_tokenizer(MODEL_NAME).decode(
        response.json()["token_ids"], skip_special_tokens=True
    )
    if tool_name == "search":
        assert prompt == "search"
    else:
        schema = json.loads(prompt)
        assert schema["name"] == "search"
        assert schema["parameters"] == search["parameters"]


@pytest.mark.asyncio
async def test_responses_render_input_text_matches_chat_text_part(client):
    text = "Which color should I remember?"
    responses_render = await client.post(
        "/v1/responses/render",
        json={
            "model": MODEL_NAME,
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": text}]}
            ],
        },
    )
    # The Responses route rejects "text" parts and always adds special tokens.
    chat_render = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": [{"type": "text", "text": text}]}],
            "add_special_tokens": True,
        },
    )

    assert responses_render.status_code == 200
    assert chat_render.status_code == 200
    assert responses_render.json()["token_ids"] == chat_render.json()["token_ids"]


@pytest.mark.asyncio
async def test_responses_render_input_list_reports_only_first_invalid_item(client):
    invalid_item = {"type": "message", "role": "user"}
    first = await client.post(
        "/v1/responses/render", json={"model": MODEL_NAME, "input": [invalid_item]}
    )
    multiple = await client.post(
        "/v1/responses/render",
        json={"model": MODEL_NAME, "input": [invalid_item, invalid_item]},
    )

    assert first.status_code == multiple.status_code == 400
    first_summary = first.json()["error"]["message"].splitlines()[0]
    assert multiple.json()["error"]["message"].splitlines()[0] == first_summary


@pytest.mark.asyncio
async def test_responses_render_includes_prior_input_items(client):
    current_turn = {
        "role": "user",
        "content": "Which color should I remember?",
    }
    current_turn_response = await client.post(
        "/v1/responses/render",
        json={"model": MODEL_NAME, "input": [current_turn]},
    )
    multi_turn_response = await client.post(
        "/v1/responses/render",
        json={
            "model": MODEL_NAME,
            "input": [
                {"role": "user", "content": "Remember the color cobalt."},
                {"role": "assistant", "content": "I will remember cobalt."},
                current_turn,
            ],
        },
    )

    assert current_turn_response.status_code == 200
    assert multi_turn_response.status_code == 200
    current_turn_token_ids = current_turn_response.json()["token_ids"]
    multi_turn_token_ids = multi_turn_response.json()["token_ids"]
    assert len(multi_turn_token_ids) > len(current_turn_token_ids)


@pytest.mark.asyncio
async def test_responses_render_rejects_previous_response_id_over_http(client):
    response = await client.post(
        "/v1/responses/render",
        json={
            "model": MODEL_NAME,
            "input": "Continue the previous response.",
            "previous_response_id": "resp_previous",
        },
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "previous_response_id"


@pytest.mark.asyncio
async def test_completion_render_basic(client):
    """Test basic completion render endpoint."""
    # Make request to render endpoint
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": "When should a chat-completions handler return an empty string?",
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Verify response structure - list of GenerateRequest
    assert isinstance(data, list)
    assert len(data) > 0

    # Verify first prompt is a GenerateRequest
    first_prompt = data[0]
    assert "token_ids" in first_prompt
    assert "sampling_params" in first_prompt
    assert "model" in first_prompt
    assert "request_id" in first_prompt
    assert isinstance(first_prompt["token_ids"], list)
    assert len(first_prompt["token_ids"]) > 0
    assert first_prompt["model"] == MODEL_NAME
    assert first_prompt["request_id"].startswith("cmpl-")


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt", [[9999999], [1, 9999999]])
async def test_completion_render_rejects_out_of_vocab_token_ids(client, prompt):
    """User-visible /v1/completions/render must reject out-of-vocab token ids."""
    response = await client.post(
        "/v1/completions/render",
        json={"model": MODEL_NAME, "prompt": prompt},
    )

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "BadRequestError"
    assert "out of vocabulary" in error["message"]


@pytest.mark.asyncio
async def test_chat_completion_render_basic(client):
    """Test basic chat completion render endpoint."""
    # Make request to render endpoint
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Returning an empty string for the prompt may be confusing."
                    ),
                }
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Verify response structure - should be a GenerateRequest
    assert isinstance(data, dict)
    assert "token_ids" in data
    assert isinstance(data["token_ids"], list)
    assert len(data["token_ids"]) > 0

    # Verify token IDs are integers and BOS token is present
    token_ids = data["token_ids"]
    assert all(isinstance(tid, int) for tid in token_ids)
    assert token_ids[0] == 1


@pytest.mark.asyncio
async def test_completion_render_multiple_prompts(client):
    """Test completion render with multiple prompts."""
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": ["Hello world", "Goodbye world"],
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Should return two GenerateRequest items
    assert isinstance(data, list)
    assert len(data) == 2

    # Verify both prompts have GenerateRequest fields
    for prompt in data:
        assert "token_ids" in prompt
        assert "sampling_params" in prompt
        assert "model" in prompt
        assert "request_id" in prompt
        assert len(prompt["token_ids"]) > 0
        assert prompt["request_id"].startswith("cmpl-")


CHAT_BODY = {
    "model": MODEL_NAME,
    "messages": [{"role": "user", "content": "Hello"}],
}


@pytest.mark.asyncio
async def test_chat_render_honors_body_request_id(client):
    response = await client.post(
        "/v1/chat/completions/render", json={**CHAT_BODY, "request_id": "abc"}
    )

    assert response.status_code == 200
    assert response.json()["request_id"] == "chatcmpl-abc"


@pytest.mark.asyncio
async def test_chat_render_header_request_id_wins(client):
    response = await client.post(
        "/v1/chat/completions/render",
        json={**CHAT_BODY, "request_id": "abc"},
        headers={"X-Request-Id": "hdr"},
    )

    assert response.status_code == 200
    assert response.json()["request_id"] == "chatcmpl-hdr"


@pytest.mark.asyncio
async def test_chat_render_generates_unique_request_ids(client):
    ids = set()
    for _ in range(2):
        response = await client.post("/v1/chat/completions/render", json=CHAT_BODY)
        assert response.status_code == 200
        request_id = response.json()["request_id"]
        assert request_id.startswith("chatcmpl-")
        ids.add(request_id)

    assert len(ids) == 2


@pytest.mark.asyncio
async def test_completion_render_request_id_single_prompt(client):
    response = await client.post(
        "/v1/completions/render",
        json={"model": MODEL_NAME, "prompt": "Hello world", "request_id": "abc"},
    )

    assert response.status_code == 200
    assert [r["request_id"] for r in response.json()] == ["cmpl-abc"]


@pytest.mark.asyncio
async def test_completion_render_request_id_multiple_prompts(client):
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": ["Hello world", "Goodbye world"],
            "request_id": "abc",
        },
        headers={"X-Request-Id": "hdr"},
    )

    assert response.status_code == 200
    assert [r["request_id"] for r in response.json()] == ["cmpl-hdr-0", "cmpl-hdr-1"]


@pytest.mark.asyncio
async def test_chat_completion_render_multi_turn(client):
    """Test chat completion render with multi-turn conversation."""
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there!"},
                {"role": "user", "content": "How are you?"},
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Verify tokenization occurred
    assert isinstance(data, dict)
    assert "token_ids" in data
    assert isinstance(data["token_ids"], list)
    assert len(data["token_ids"]) > 0


@pytest.mark.asyncio
async def test_chat_completion_render_with_stream_true(client):
    """Render accepts stream params but still returns JSON (non-streamed)."""
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "stream": True,
            "stream_options": {
                "include_usage": True,
                "continuous_usage_stats": True,
            },
            "messages": [
                {
                    "role": "user",
                    "content": "Stream options should be accepted by /render.",
                }
            ],
        },
    )

    assert response.status_code == 200
    assert response.headers.get("content-type", "").startswith("application/json")

    data = response.json()
    assert isinstance(data, dict)
    assert "token_ids" in data
    assert isinstance(data["token_ids"], list)
    assert len(data["token_ids"]) > 0

    # /render should preserve stream fields on the returned token-in request.
    assert data.get("stream") is True
    assert isinstance(data.get("stream_options"), dict)
    assert data["stream_options"].get("include_usage") is True
    assert data["stream_options"].get("continuous_usage_stats") is True


@pytest.mark.asyncio
async def test_completion_render_error_invalid_model(client):
    """Test completion render with invalid model returns error."""
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": "invalid-model-name",
            "prompt": "Hello",
        },
    )

    assert response.status_code == 404
    data = response.json()
    assert "error" in data


@pytest.mark.asyncio
async def test_chat_completion_render_error_invalid_model(client):
    """Test chat completion render with invalid model returns error."""
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": "invalid-model-name",
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )

    assert response.status_code == 404
    data = response.json()
    assert "error" in data


@pytest.mark.asyncio
async def test_completion_render_no_generation(client):
    """Verify render endpoint does not generate text."""
    # This test verifies that calling render is fast (no generation)
    import time

    start = time.perf_counter()
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": "Tell me a very long story about " * 10,
        },
    )
    elapsed = time.perf_counter() - start

    assert response.status_code == 200
    # Render should be fast (< 1 second) since no generation
    assert elapsed < 1.0


@pytest.mark.asyncio
async def test_chat_completion_render_with_sampling_params(client):
    """Verify sampling params are correctly returned by /render."""
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Test sampling params"}],
            "temperature": 0.123,
            "top_p": 0.456,
            "frequency_penalty": 1.1,
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert "sampling_params" in data
    sampling_params = data["sampling_params"]

    assert sampling_params.get("temperature") == 0.123
    assert sampling_params.get("top_p") == 0.456
    assert sampling_params.get("frequency_penalty") == 1.1

    # Check that internal fields are not present
    assert "_all_stop_token_ids" not in sampling_params


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "max_tokens", [{"max_tokens": 16}, {}], ids=["sixteen", "omitted"]
)
async def test_completion_render_keeps_default_max_tokens(client, max_tokens):
    """`max_tokens=16` (also the completions default) equals the
    `SamplingParams` default; /render must still return it, or generate
    treats it as unset."""
    response = await client.post(
        "/v1/completions/render",
        json={"model": MODEL_NAME, "prompt": "Hello, world.", **max_tokens},
    )

    assert response.status_code == 200
    assert response.json()[0]["sampling_params"].get("max_tokens") == 16


@pytest.mark.asyncio
@pytest.mark.parametrize("return_token_offsets", [False, True])
async def test_completion_render_emits_token_offsets(client, return_token_offsets):
    """Echo source offsets are exposed only when explicitly requested."""
    prompt = "É world."
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "echo": True,
            "logprobs": 0,
            "return_token_offsets": return_token_offsets,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    offsets = data[0]["token_offsets"]
    if not return_token_offsets:
        assert offsets is None
        return
    assert offsets is not None
    assert len(offsets) == len(data[0]["token_ids"])
    for start, end in offsets:
        assert isinstance(start, int) and isinstance(end, int)
        assert 0 <= start <= end <= len(prompt)


@pytest.mark.asyncio
async def test_completion_render_default_no_token_offsets(client):
    """Without the flag, token_offsets must be null (existing responses
    unchanged)."""
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": "Hello, world.",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data[0]["token_offsets"] is None


@pytest.mark.asyncio
async def test_chat_render_emits_token_offsets(client):
    """With return_token_offsets, /v1/chat/completions/render returns
    per-token offsets relative to the templated prompt string."""
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Hello, world."}],
            "return_token_offsets": True,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)
    offsets = data["token_offsets"]
    assert offsets is not None
    assert len(offsets) == len(data["token_ids"])
    for start, end in offsets:
        assert isinstance(start, int) and isinstance(end, int)
        assert 0 <= start <= end


@pytest.mark.asyncio
async def test_chat_render_default_no_token_offsets(client):
    """Without the flag, chat render token_offsets must be null."""
    response = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Hello, world."}],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["token_offsets"] is None


@pytest.mark.asyncio
async def test_completion_render_truncated_token_offsets(client):
    """Truncation must shorten token_offsets together with token_ids.

    An explicit truncation_side turns off tokenizer-level truncation, so the
    tokenizer returns offsets for the whole prompt and they are reduced
    afterwards -- separately from token_ids. GenerateRequest documents that the
    two lists have equal length.
    """
    prompt = "The quick brown fox jumps over the lazy dog."
    keep = 4
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "return_token_offsets": True,
            "truncate_prompt_tokens": keep,
            "truncation_side": "left",
        },
    )

    assert response.status_code == 200
    data = response.json()
    token_ids = data[0]["token_ids"]
    offsets = data[0]["token_offsets"]

    assert len(token_ids) == keep
    assert len(offsets) == len(token_ids)

    # Equal length is not enough: truncating from the left keeps the *last*
    # tokens, so the surviving offsets must cover the end of the prompt. The
    # BOS token is kept as well, and it spans no characters of the prompt.
    assert offsets[-1][1] == len(prompt)
    assert token_ids[0] == get_tokenizer(MODEL_NAME).bos_token_id
    assert offsets[0] == [0, 0]
    assert offsets[1][0] > 0


@pytest.mark.asyncio
async def test_completion_render_multiple_prompts_token_offsets(client):
    """Each prompt in a batch gets its own offsets aligned with its tokens."""
    prompts = ["Hello, world.", "Goodbye, world."]
    response = await client.post(
        "/v1/completions/render",
        json={
            "model": MODEL_NAME,
            "prompt": prompts,
            "return_token_offsets": True,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert len(data) == len(prompts)
    for item, prompt in zip(data, prompts):
        offsets = item["token_offsets"]
        assert offsets is not None
        assert len(offsets) == len(item["token_ids"])
        for start, end in offsets:
            assert 0 <= start <= end <= len(prompt)


@pytest.mark.asyncio
async def test_messages_render_basic(client):
    """Test basic Anthropic Messages render endpoint."""
    response = await client.post(
        "/v1/messages/render",
        json={
            "model": MODEL_NAME,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Render this Anthropic message."}],
        },
    )

    assert response.status_code == 200
    data = response.json()

    # Single GenerateRequest, like chat render.
    assert isinstance(data, dict)
    assert "token_ids" in data
    assert "sampling_params" in data
    assert "model" in data
    assert data["model"] == MODEL_NAME

    token_ids = data["token_ids"]
    assert isinstance(token_ids, list)
    assert len(token_ids) > 0
    assert all(isinstance(tid, int) for tid in token_ids)
    assert token_ids[0] == 1  # BOS


@pytest.mark.asyncio
async def test_messages_render_system_and_multi_turn(client):
    """System field + multi-turn messages render to a single prompt."""
    response = await client.post(
        "/v1/messages/render",
        json={
            "model": MODEL_NAME,
            "max_tokens": 16,
            "system": "You are a helpful assistant.",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi! How can I help?"},
                {"role": "user", "content": "What is 2 + 2?"},
            ],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, dict)
    assert len(data["token_ids"]) > 0
    assert data["token_ids"][0] == 1  # BOS


@pytest.mark.asyncio
async def test_messages_render_merges_inline_system(client):
    """Inline system messages merge into the leading system block.

    The model's chat template rejects non-leading system messages, so the
    /v1/messages server path detects merge_inline_system=True and render must
    produce the same tokens as the manually pre-merged request.
    """
    inline = await client.post(
        "/v1/messages/render",
        json={
            "model": MODEL_NAME,
            "max_tokens": 16,
            "system": "You are a helpful assistant.",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi! How can I help?"},
                {"role": "system", "content": "Be brief."},
                {"role": "user", "content": "What is 2 + 2?"},
            ],
        },
    )
    assert inline.status_code == 200

    merged = await client.post(
        "/v1/messages/render",
        json={
            "model": MODEL_NAME,
            "max_tokens": 16,
            "system": "You are a helpful assistant.Be brief.",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi! How can I help?"},
                {"role": "user", "content": "What is 2 + 2?"},
            ],
        },
    )
    assert merged.status_code == 200

    assert inline.json()["token_ids"] == merged.json()["token_ids"]


@pytest.mark.asyncio
async def test_messages_render_error_invalid_model(client):
    """Messages render with an invalid model returns an error."""
    response = await client.post(
        "/v1/messages/render",
        json={
            "model": "invalid-model-name",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )

    assert response.status_code == 404
    data = response.json()
    assert "error" in data


@pytest.mark.asyncio
async def test_tokenize_matches_chat_render_with_empty_tools(client):
    """`tools: []` renders like omitted tools in /tokenize, as on the chat route."""
    body = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": [],
        "chat_template": (
            "{% if tools is not none %}You can call tools.\n{% endif %}"
            "{% for message in messages %}{{ message['content'] }}{% endfor %}"
        ),
    }
    render = await client.post("/v1/chat/completions/render", json=body)
    tokenize = await client.post("/tokenize", json=body)

    assert render.status_code == tokenize.status_code == 200
    assert tokenize.json()["tokens"] == render.json()["token_ids"]


@pytest.fixture(scope="module")
def gpt_oss_server():
    with RemoteLaunchRenderServer(GPT_OSS_MODEL_NAME, []) as remote_server:
        yield remote_server


@pytest.mark.asyncio
async def test_tokenize_matches_chat_render_for_gpt_oss(gpt_oss_server):
    """GPT-OSS chats are rendered with Harmony in /tokenize, as on the chat route."""
    messages = [
        {"role": "system", "content": "Answer in one word."},
        {"role": "user", "content": "What is the capital of France?"},
    ]
    async with httpx.AsyncClient(
        base_url=gpt_oss_server.url_for(""), timeout=30.0
    ) as client:
        render = await client.post(
            "/v1/chat/completions/render", json={"messages": messages}
        )
        tokenize = await client.post("/tokenize", json={"messages": messages})

    assert render.status_code == tokenize.status_code == 200
    assert tokenize.json()["tokens"] == render.json()["token_ids"]


@pytest.fixture(scope="module")
def mistral_server():
    args = ["--tokenizer-mode", "mistral"]
    with RemoteLaunchRenderServer(MISTRAL_MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.mark.asyncio
async def test_responses_render_content_parts_match_strings_on_mistral(mistral_server):
    """Mistral tokenizers only accept chat parts, so Responses parts must convert."""
    system = "Answer in one word."
    question = "What is the capital of France?"
    answer = "Paris."
    follow_up = "And of Italy?"
    string_input = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": follow_up},
    ]
    parts_input = [
        {"role": "system", "content": [{"type": "input_text", "text": system}]},
        {"role": "user", "content": [{"type": "input_text", "text": question}]},
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": answer, "annotations": []}],
        },
        {"role": "user", "content": [{"type": "input_text", "text": follow_up}]},
    ]
    async with httpx.AsyncClient(
        base_url=mistral_server.url_for(""), timeout=30.0
    ) as client:
        string_render = await client.post(
            "/v1/responses/render",
            json={"model": MISTRAL_MODEL_NAME, "input": string_input},
        )
        parts_render = await client.post(
            "/v1/responses/render",
            json={"model": MISTRAL_MODEL_NAME, "input": parts_input},
        )

    assert string_render.status_code == 200
    assert parts_render.status_code == 200, parts_render.text
    assert parts_render.json()["token_ids"] == string_render.json()["token_ids"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "output_item"),
    [
        pytest.param(
            {"type": "function_call", "name": "get_weather", "arguments": "{}"},
            {"type": "function_call_output"},
            id="function",
        ),
        pytest.param(
            {"type": "function_call", "name": "get_weather", "arguments": "{}"},
            {
                "type": "function_call_output",
                "id": "fco_1",
                "status": "completed",
                "created_by": "resp_1",
            },
            id="function_output_item",
        ),
        pytest.param(
            {"type": "custom_tool_call", "name": "run", "input": "date"},
            {"type": "custom_tool_call_output"},
            id="custom",
        ),
        pytest.param(
            {"type": "custom_tool_call", "name": "run", "input": "date"},
            {"type": "custom_tool_call_output", "id": "ctco_1", "status": "completed"},
            id="custom_output_item",
        ),
    ],
)
async def test_responses_render_tool_output_parts_match_strings_on_mistral(
    mistral_server, call, output_item
):
    def render_body(output):
        return {
            "model": MISTRAL_MODEL_NAME,
            "input": [
                {"role": "user", "content": "What is the weather in Paris?"},
                {**call, "call_id": "abcdef123"},
                {**output_item, "call_id": "abcdef123", "output": output},
            ],
        }

    async with httpx.AsyncClient(
        base_url=mistral_server.url_for(""), timeout=30.0
    ) as client:
        string_render = await client.post(
            "/v1/responses/render", json=render_body("22C")
        )
        parts_render = await client.post(
            "/v1/responses/render",
            json=render_body([{"type": "input_text", "text": "22C"}]),
        )

    assert string_render.status_code == 200
    assert parts_render.status_code == 200, parts_render.text
    assert parts_render.json()["token_ids"] == string_render.json()["token_ids"]


@pytest.fixture(scope="module")
def deepseek_v41_server():
    args = [
        "--tokenizer-mode",
        "deepseek_v41",
        "--tool-call-parser",
        "deepseek_v41",
        "--enable-auto-tool-choice",
        "--language-model-only",
    ]
    with RemoteLaunchRenderServer(DEEPSEEK_V41_MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.mark.asyncio
async def test_messages_render_tool_search_result_for_deepseek_v41(
    deepseek_v41_server,
):
    """A tool search result renders as one result naming the tools it found,
    followed by a system turn listing them, as in deepseek-recipe."""
    request = {
        "model": DEEPSEEK_V41_MODEL_NAME,
        "max_tokens": 16,
        "tools": [
            {"name": "tool_search", "input_schema": {"type": "object"}},
            {"name": "read_file", "input_schema": {"type": "object"}},
            {
                "name": "get_weather",
                "input_schema": {"type": "object"},
                "defer_loading": True,
            },
        ],
        "messages": [
            {"role": "user", "content": "Read notes.txt and find a weather tool."},
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "tool_search",
                        "input": {"query": "weather"},
                    },
                    {
                        "type": "tool_use",
                        "id": "toolu_2",
                        "name": "read_file",
                        "input": {"path": "notes.txt"},
                    },
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_1",
                        "content": [
                            {"type": "tool_reference", "tool_name": "get_weather"}
                        ],
                    },
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_2",
                        "content": "notes",
                    },
                ],
            },
        ],
    }
    async with httpx.AsyncClient(
        base_url=deepseek_v41_server.url_for(""), timeout=30.0
    ) as client:
        render = await client.post("/v1/messages/render", json=request)
        assert render.status_code == 200, render.text
        detokenize = await client.post(
            "/detokenize", json={"tokens": render.json()["token_ids"]}
        )

    assert detokenize.status_code == 200
    assert (
        "<｜User｜><tool_result>get_weather</tool_result>\n\n"
        "<tool_result>notes</tool_result><｜System｜>\n\n### Updated Tool Schemas\n\n"
        '{"name": "get_weather", "parameters": {"type": "object"}}<｜Assistant｜>'
    ) in detokenize.json()["prompt"]


@pytest.mark.asyncio
@pytest.mark.parametrize("token", ["<think>", "<｜deepseek_image｜>"])
async def test_chat_render_keeps_reserved_tokens_as_text_for_deepseek_v41(
    deepseek_v41_server, token
):
    """As in deepseek-recipe, a reserved token in client text is plain text."""
    async with httpx.AsyncClient(
        base_url=deepseek_v41_server.url_for(""), timeout=30.0
    ) as client:
        tokenize = await client.post("/tokenize", json={"prompt": token})
        assert tokenize.status_code == 200, tokenize.text
        token_id = tokenize.json()["tokens"][-1]

        async def count(text):
            render = await client.post(
                "/v1/chat/completions/render",
                json={
                    "model": DEEPSEEK_V41_MODEL_NAME,
                    "messages": [{"role": "user", "content": text}],
                },
            )
            assert render.status_code == 200, render.text
            return render.json()["token_ids"].count(token_id)

        assert await count(f"a {token} b") == await count("a b")


@pytest.mark.asyncio
@pytest.mark.parametrize("override", ["omitted", None, False, True])
async def test_render_omits_null_token_id_override(client, override):
    """Default requests must not send a new field to older generate nodes."""
    body = {"model": MODEL_NAME, "messages": [{"role": "user", "content": "Hi"}]}
    if override != "omitted":
        body["return_tokens_as_token_ids"] = override
    response = await client.post("/v1/chat/completions/render", json=body)
    response.raise_for_status()
    context = response.json()["parse_context"]
    if override is None or override == "omitted":
        assert "return_tokens_as_token_ids" not in context
    else:
        assert context["return_tokens_as_token_ids"] is override


_IMAGE_PART = {
    "type": "image_url",
    "image_url": {"url": encode_image_url(Image.new("RGB", (224, 224)))},
}
_VIDEO_PART = {
    "type": "video_url",
    "video_url": {"url": encode_video_url(np.zeros((8, 224, 224, 3), dtype=np.uint8))},
}
QWEN2_VL_MODEL = "Qwen/Qwen2-VL-2B-Instruct"
LLAVA_OV_MODEL = "llava-hf/llava-onevision-qwen2-7b-ov-hf"


@pytest.fixture(scope="module")
def qwen2_vl_server():
    with RemoteLaunchRenderServer(QWEN2_VL_MODEL, []) as remote_server:
        yield remote_server


@pytest.fixture(scope="module")
def llava_ov_server():
    with RemoteLaunchRenderServer(LLAVA_OV_MODEL, []) as remote_server:
        yield remote_server


def _render_mm_payloads(
    remote_server: RemoteLaunchRenderServer,
    model: str,
    content: list[dict],
) -> dict[str, httpx.Response]:
    return {
        mm_payload: httpx.post(
            remote_server.url_for("v1/chat/completions/render"),
            json={
                "model": model,
                "messages": [{"role": "user", "content": content}],
                "mm_payload": mm_payload,
            },
            timeout=120,
        )
        for mm_payload in ("tensors", "metadata", "none")
    }


@pytest.mark.parametrize("content", [[_IMAGE_PART], [_IMAGE_PART, _VIDEO_PART]])
def test_chat_render_metadata_payload_omits_tensors_only(qwen2_vl_server, content):
    responses = _render_mm_payloads(qwen2_vl_server, QWEN2_VL_MODEL, content)

    assert {r.status_code for r in responses.values()} == {HTTPStatus.OK}
    tensors = responses["tensors"].json()
    metadata = responses["metadata"].json()
    assert metadata["token_ids"] == tensors["token_ids"]
    assert metadata["features"]["kwargs_data"] is None
    assert metadata["features"]["mm_metadata"] is not None
    for key in ("mm_hashes", "mm_placeholders", "mm_metadata"):
        assert metadata["features"][key] == tensors["features"][key]
    assert responses["none"].json()["features"]["mm_metadata"] is None


def test_chat_render_metadata_payload_rejects_modality_without_metadata(
    llava_ov_server,
):
    """LLaVA-OneVision has `keep_on_cpu` image fields but none for video."""
    responses = _render_mm_payloads(
        llava_ov_server, LLAVA_OV_MODEL, [_IMAGE_PART, _VIDEO_PART]
    )

    assert responses["metadata"].status_code == HTTPStatus.BAD_REQUEST
    assert "requires metadata for every modality" in responses["metadata"].text
    for mm_payload in ("tensors", "none"):
        assert responses[mm_payload].status_code == HTTPStatus.OK
        assert responses[mm_payload].json()["features"]["mm_metadata"] is None
    assert set(responses["tensors"].json()["features"]["kwargs_data"]) == {
        "image",
        "video",
    }


def test_chat_render_metadata_payload_keeps_complete_metadata(llava_ov_server):
    responses = _render_mm_payloads(llava_ov_server, LLAVA_OV_MODEL, [_IMAGE_PART])

    assert {r.status_code for r in responses.values()} == {HTTPStatus.OK}
    metadata = responses["metadata"].json()["features"]
    assert metadata["kwargs_data"] is None
    assert metadata["mm_metadata"] is not None
    assert (
        metadata["mm_metadata"]
        == responses["tensors"].json()["features"]["mm_metadata"]
    )
