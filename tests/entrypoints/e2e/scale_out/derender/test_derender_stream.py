# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Integration tests for streaming derender against a running render server.

Covers the full HTTP round-trip through the streaming endpoint. The
streaming logic itself is unit-tested in
`tests/entrypoints/unit_tests/scale_out/derender/test_derender_stream.py`.
"""

import json

import httpx
import pytest
import pytest_asyncio

from tests.entrypoints.e2e.scale_out.derender.utils import stream_chat_derender
from tests.entrypoints.unit_tests.scale_out.derender.test_derender_stream import (
    MODEL_NAME,
    _generate_logprobs,
    _make_stream_chunk,
)
from tests.utils import RemoteLaunchRenderServer
from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS
from vllm.tokenizers import get_tokenizer

pytestmark = pytest.mark.skip_rust_frontend(
    "`vllm launch render` does not start the Rust frontend yet"
)


@pytest.fixture(scope="module")
def tokenizer():
    """Load the tiny tokenizer used across tests."""
    return get_tokenizer(MODEL_NAME)


@pytest.fixture(scope="module")
def server(request):
    args = getattr(request, "param", [])
    with RemoteLaunchRenderServer(MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server):
    async with httpx.AsyncClient(
        base_url=server.url_for(""), timeout=30.0
    ) as http_client:
        yield http_client


async def _render_chat(client) -> dict:
    """Render a minimal chat request and return the GenerateRequest dict."""
    resp = await client.post(
        "/v1/chat/completions/render",
        json={
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": "Hello"}],
        },
    )
    assert resp.status_code == 200
    return resp.json()


@pytest.mark.asyncio
async def test_streaming_completion_derender_roundtrip(client):
    """Streaming completions derender: chunked text == non streaming text."""
    gen_req = await _render_chat(client)
    token_ids: list[int] = gen_req["token_ids"][:8]
    mid = len(token_ids) // 2
    chunk1_ids, chunk2_ids = token_ids[:mid], token_ids[mid:]

    # Non streaming baseline.
    non_stream_resp = await client.post(
        "/v1/completions/derender",
        json={
            "model": MODEL_NAME,
            "generate_responses": [
                {
                    "request_id": "test-ns",
                    "choices": [
                        {
                            "index": 0,
                            "token_ids": token_ids,
                            "finish_reason": "stop",
                        }
                    ],
                }
            ],
        },
    )
    assert non_stream_resp.status_code == 200
    expected_text = non_stream_resp.json()["choices"][0]["text"]

    # Streaming call 1.
    r1 = await client.post(
        "/v1/completions/derender",
        json={
            "stream": True,
            "model": MODEL_NAME,
            "generate_chunk": {
                "request_id": "test-s",
                "choices": [
                    {"index": 0, "token_ids": chunk1_ids, "finish_reason": None}
                ],
            },
            "stream_state": None,
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    text1 = d1["chunk"]["choices"][0]["text"]
    state1 = d1["stream_state"]

    # Streaming call 2 (final chunk).
    r2 = await client.post(
        "/v1/completions/derender",
        json={
            "stream": True,
            "model": MODEL_NAME,
            "generate_chunk": {
                "request_id": "test-s",
                "choices": [
                    {"index": 0, "token_ids": chunk2_ids, "finish_reason": "stop"}
                ],
            },
            "stream_state": state1,
        },
    )
    assert r2.status_code == 200
    text2 = r2.json()["chunk"]["choices"][0]["text"]

    assert text1 + text2 == expected_text


@pytest.mark.asyncio
async def test_streaming_chat_derender_roundtrip(client):
    """Streaming chat derender (plain detok): chunked text == non streaming text."""
    gen_req = await _render_chat(client)
    token_ids: list[int] = gen_req["token_ids"][:8]
    mid = len(token_ids) // 2
    chunk1_ids, chunk2_ids = token_ids[:mid], token_ids[mid:]

    # Non streaming baseline.
    ns = await client.post(
        "/v1/chat/completions/derender",
        json={
            "model": MODEL_NAME,
            "generate_response": {
                "request_id": "test-ns",
                "choices": [
                    {
                        "index": 0,
                        "token_ids": token_ids,
                        "finish_reason": "stop",
                    }
                ],
            },
        },
    )
    assert ns.status_code == 200
    expected_content = ns.json()["choices"][0]["message"]["content"]

    # Streaming call 1.
    r1 = await client.post(
        "/v1/chat/completions/derender",
        json={
            "stream": True,
            "model": MODEL_NAME,
            "generate_chunk": {
                "request_id": "test-s",
                "choices": [
                    {"index": 0, "token_ids": chunk1_ids, "finish_reason": None}
                ],
            },
            "stream_state": None,
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    text1 = d1["chunk"]["choices"][0]["delta"].get("content") or ""
    state1 = d1["stream_state"]
    # role=assistant on the first chunk
    assert d1["chunk"]["choices"][0]["delta"].get("role") == "assistant"

    # Streaming call 2.
    r2 = await client.post(
        "/v1/chat/completions/derender",
        json={
            "stream": True,
            "model": MODEL_NAME,
            "generate_chunk": {
                "request_id": "test-s",
                "choices": [
                    {"index": 0, "token_ids": chunk2_ids, "finish_reason": "stop"}
                ],
            },
            "stream_state": state1,
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    text2 = d2["chunk"]["choices"][0]["delta"].get("content") or ""
    # role must NOT be repeated on subsequent chunks
    assert d2["chunk"]["choices"][0]["delta"].get("role") is None

    assert text1 + text2 == expected_content


@pytest.mark.asyncio
async def test_streaming_derender_invalid_body_returns_400(client):
    """Missing required field in streaming request returns 400."""
    r = await client.post(
        "/v1/completions/derender",
        json={
            "stream": True,
            # missing required 'model' and 'generate_chunk'
        },
    )
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_streaming_derender_non_object_body_returns_400(client):
    """A non object JSON body (e.g. a list) returns 400, not a 500."""
    r = await client.post(
        "/v1/completions/derender",
        json=[1, 2, 3],
    )
    assert r.status_code == 400


@pytest.mark.asyncio
async def test_streaming_usage_chunk(client):
    """Usage only final chunk is forwarded with correct token counts."""
    gen_req = await _render_chat(client)
    token_ids: list[int] = gen_req["token_ids"][:6]
    state: dict = {}

    # Send content chunk first.
    r1 = await client.post(
        "/v1/completions/derender",
        json={
            "stream": True,
            "model": MODEL_NAME,
            "generate_chunk": {
                "request_id": "usage-test",
                "choices": [
                    {"index": 0, "token_ids": token_ids, "finish_reason": "stop"}
                ],
            },
            "stream_state": None,
        },
    )
    assert r1.status_code == 200
    state = r1.json()["stream_state"]

    # Send usage only final chunk.
    r2 = await client.post(
        "/v1/completions/derender",
        json={
            "stream": True,
            "model": MODEL_NAME,
            "generate_chunk": {
                "request_id": "usage-test",
                "choices": [],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": len(token_ids),
                    "total_tokens": 10 + len(token_ids),
                },
            },
            "stream_state": state,
            "prompt_tokens": 10,
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["chunk"]["choices"] == []
    assert d2["chunk"]["usage"]["prompt_tokens"] == 10
    assert d2["chunk"]["usage"]["completion_tokens"] == len(token_ids)


# ---------------------------------------------------------------------------
# Integration tests for parser configured (reasoning + tool calls) require a
# live render server. Mirrors the parser_server / parser_tokenizer pattern
# from test_derender.py.
# ---------------------------------------------------------------------------

PARSER_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"

_PARSER_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
        },
    }
]


@pytest.fixture(scope="module")
def parser_server():
    args = [
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--reasoning-parser",
        "deepseek_r1",
    ]
    with RemoteLaunchRenderServer(PARSER_MODEL, args) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def parser_client(parser_server):
    async with httpx.AsyncClient(
        base_url=parser_server.url_for(""), timeout=60.0
    ) as http_client:
        yield http_client


@pytest.fixture(scope="module")
def parser_tokenizer():
    return get_tokenizer(PARSER_MODEL)


def _require_parser_markers(tokenizer, text: str, *markers: str) -> list[int]:
    """Encode text and skip the test if any marker is lost in roundtrip."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    for m in markers:
        if m not in decoded:
            pytest.skip(f"Marker {m!r} lost in encode->decode roundtrip")
    return ids


async def _render_parser_chat(client, messages: list[dict]) -> dict:
    resp = await client.post(
        "/v1/chat/completions/render",
        json={"model": PARSER_MODEL, "messages": messages},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunking",
    [
        "whole",
        "per_token",
        pytest.param(
            "triples",
            marks=pytest.mark.xfail(
                reason="<think> leaks into reasoning when it shares a "
                "multi-token delta with reasoning text (vllm#55195)"
            ),
        ),
    ],
)
async def test_stream_parsed_matches_batch_reasoning(
    parser_client, parser_tokenizer, chunking
):
    """Streamed == batch: assembled reasoning/content equal the non
    streaming `/derender` result over the same token IDs, for every
    chunking of the same output (chunking invariance)."""
    messages = [{"role": "user", "content": "What is 2+3?"}]
    gen_req = await _render_parser_chat(parser_client, messages)

    reasoning_text = "The user wants 2 plus 3. That is 5."
    answer_text = "The answer is 5."
    output_text = f"<think>{reasoning_text}</think>{answer_text}"
    output_ids = _require_parser_markers(parser_tokenizer, output_text, "</think>")

    chat_request = {
        "model": PARSER_MODEL,
        "messages": messages,
        "include_reasoning": True,
    }

    batch_resp = await parser_client.post(
        "/v1/chat/completions/derender",
        json={
            "model": PARSER_MODEL,
            "generate_response": {
                "request_id": "batch",
                "choices": [
                    {"index": 0, "token_ids": output_ids, "finish_reason": "stop"}
                ],
            },
            "prompt_tokens": len(gen_req["token_ids"]),
            "chat_request": chat_request,
        },
    )
    assert batch_resp.status_code == 200, batch_resp.text
    batch_msg = batch_resp.json()["choices"][0]["message"]

    n = len(output_ids)
    chunk_sizes = {
        "whole": [n],
        "per_token": [1] * n,
        "triples": [3] * (n // 3) + [n % 3],
    }[chunking]
    chunk_sizes = [c for c in chunk_sizes if c > 0]
    streamed = await stream_chat_derender(
        parser_client,
        output_ids,
        chunk_sizes,
        chat_request,
        len(gen_req["token_ids"]),
        gen_req["token_ids"],
    )
    assert streamed["content"] == batch_msg["content"]
    assert streamed["reasoning"] == batch_msg.get("reasoning")


@pytest.mark.asyncio
async def test_stream_parsed_matches_batch_tool_call(parser_client, parser_tokenizer):
    """Tool call name+id+arguments parity between streamed and batch, plus
    the finish_reason -> "tool_calls" rewrite for auto tool choice."""
    messages = [{"role": "user", "content": "Weather in Paris?"}]
    gen_req = await _render_parser_chat(parser_client, messages)

    output_text = (
        "<think>Let me check.</think>"
        '<tool_call>\n{"name": "get_weather", '
        '"arguments": {"city": "Paris"}}\n</tool_call>'
    )
    output_ids = _require_parser_markers(
        parser_tokenizer, output_text, "</think>", "<tool_call>", "</tool_call>"
    )
    chat_request = {
        "model": PARSER_MODEL,
        "messages": messages,
        "tools": _PARSER_TOOLS,
        "tool_choice": "auto",
    }

    batch_resp = await parser_client.post(
        "/v1/chat/completions/derender",
        json={
            "model": PARSER_MODEL,
            "generate_response": {
                "request_id": "batch",
                "choices": [
                    {"index": 0, "token_ids": output_ids, "finish_reason": "stop"}
                ],
            },
            "prompt_tokens": len(gen_req["token_ids"]),
            "chat_request": chat_request,
        },
    )
    assert batch_resp.status_code == 200, batch_resp.text
    batch_choice = batch_resp.json()["choices"][0]
    if not batch_choice["message"].get("tool_calls"):
        pytest.skip("Model did not emit a tool call")

    for chunk_sizes in ([len(output_ids)], [1] * len(output_ids)):
        # Snapshot of tool_calls[0]["arguments"] after every chunk, to check
        # it only ever grows by appending. It never retracts or duplicates
        # already streamed text. That's the exact failure mode the
        # replay + parse_delta design (over diff-based streaming) exists to
        # avoid. Parity with the batch result alone wouldn't catch a
        # transient mid-stream regression.
        arg_snapshots: list[str] = []

        def _record(
            tool_calls: list[dict], _snapshots: list[str] = arg_snapshots
        ) -> None:
            if tool_calls and tool_calls[0]["arguments"]:
                _snapshots.append(tool_calls[0]["arguments"])

        streamed = await stream_chat_derender(
            parser_client,
            output_ids,
            chunk_sizes,
            chat_request,
            len(gen_req["token_ids"]),
            gen_req["token_ids"],
            on_chunk=_record,
        )
        assert streamed["tool_calls"]
        assert streamed["tool_calls"][0]["name"] == "get_weather"
        assert streamed["tool_calls"][0]["id"] is not None
        assert json.loads(streamed["tool_calls"][0]["arguments"]) == json.loads(
            batch_choice["message"]["tool_calls"][0]["function"]["arguments"]
        )
        assert streamed["finish_reason"] == "tool_calls"

        assert arg_snapshots, "expected at least one tool-call argument delta"
        for prev, curr in zip(arg_snapshots, arg_snapshots[1:]):
            assert curr.startswith(prev), (
                f"tool-call arguments regressed: {prev!r} -> {curr!r}"
            )
        assert arg_snapshots[-1] == streamed["tool_calls"][0]["arguments"]


@pytest.mark.asyncio
async def test_stream_parsed_cjk_across_chunk_boundaries(
    parser_client, parser_tokenizer
):
    """CJK/emoji tokens split across chunk boundaries with a parser active
    across the reasoning -> content transition (parser path regression
    guard analogous to #46159 in the plain detok path)."""
    messages = [{"role": "user", "content": "Reply in Chinese"}]
    gen_req = await _render_parser_chat(parser_client, messages)

    reasoning_text = "思考中"
    answer_text = "你好世界 😀"
    output_text = f"<think>{reasoning_text}</think>{answer_text}"
    output_ids = _require_parser_markers(parser_tokenizer, output_text, "</think>")

    chat_request = {
        "model": PARSER_MODEL,
        "messages": messages,
        "include_reasoning": True,
    }
    streamed = await stream_chat_derender(
        parser_client,
        output_ids,
        [1] * len(output_ids),
        chat_request,
        len(gen_req["token_ids"]),
        gen_req["token_ids"],
    )
    assert "�" not in (streamed["content"] or "")
    assert "�" not in (streamed["reasoning"] or "")
    assert answer_text in (streamed["content"] or "")


@pytest.mark.asyncio
async def test_stream_parsed_include_reasoning_false(parser_client, parser_tokenizer):
    """include_reasoning=False emits no reasoning deltas on the streaming
    parser path."""
    messages = [{"role": "user", "content": "What is 2+3?"}]
    gen_req = await _render_parser_chat(parser_client, messages)

    output_text = "<think>reasoning here</think>The answer is 5."
    output_ids = _require_parser_markers(parser_tokenizer, output_text, "</think>")

    chat_request = {
        "model": PARSER_MODEL,
        "messages": messages,
        "include_reasoning": False,
    }
    streamed = await stream_chat_derender(
        parser_client,
        output_ids,
        [1] * len(output_ids),
        chat_request,
        len(gen_req["token_ids"]),
        gen_req["token_ids"],
    )
    assert streamed["reasoning"] is None


@pytest.mark.asyncio
async def test_stream_parsed_usage_details(parser_client, parser_tokenizer):
    """The usage only final chunk reports `reasoning_tokens` counted by the
    reasoning parser over the streamed tokens and passes the generate
    usage's `prompt_tokens_details` through, as the coupled chat endpoint
    does."""
    messages = [{"role": "user", "content": "What is 2+3?"}]
    gen_req = await _render_parser_chat(parser_client, messages)
    output_ids = _require_parser_markers(
        parser_tokenizer, "<think>Two plus three.</think>Five.", "<think>", "</think>"
    )
    think_start = parser_tokenizer.convert_tokens_to_ids("<think>")
    think_end = parser_tokenizer.convert_tokens_to_ids("</think>")
    reasoning_tokens = output_ids.index(think_end) - output_ids.index(think_start) - 1
    assert reasoning_tokens > 0
    prompt_tokens = len(gen_req["token_ids"])
    chat_request = {"model": PARSER_MODEL, "messages": messages}

    r1 = await parser_client.post(
        "/v1/chat/completions/derender",
        json={
            "stream": True,
            "model": PARSER_MODEL,
            "generate_chunk": {
                "request_id": "usage-test",
                "choices": [
                    {"index": 0, "token_ids": output_ids, "finish_reason": "stop"}
                ],
            },
            "prompt_tokens": prompt_tokens,
            "prompt_token_ids": gen_req["token_ids"],
            "chat_request": chat_request,
        },
    )
    assert r1.status_code == 200, r1.text

    r2 = await parser_client.post(
        "/v1/chat/completions/derender",
        json={
            "stream": True,
            "model": PARSER_MODEL,
            "generate_chunk": {
                "request_id": "usage-test",
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": len(output_ids),
                    "total_tokens": prompt_tokens + len(output_ids),
                    "prompt_tokens_details": {"cached_tokens": 4},
                },
            },
            "stream_state": r1.json()["stream_state"],
            "prompt_tokens": prompt_tokens,
            "prompt_token_ids": gen_req["token_ids"],
            "chat_request": chat_request,
        },
    )
    assert r2.status_code == 200, r2.text
    usage = r2.json()["chunk"]["usage"]
    assert usage["completion_tokens"] == len(output_ids)
    assert usage["completion_tokens_details"]["reasoning_tokens"] == reasoning_tokens
    assert usage["prompt_tokens_details"]["cached_tokens"] == 4


@pytest.mark.asyncio
async def test_stream_parsed_usage_details_n_gt_1_no_reasoning_tokens(
    parser_client, parser_tokenizer
):
    """With `n > 1` the usage only chunk arrives with one index's
    `stream_state`, so `reasoning_tokens` can't cover every choice the way
    `completion_tokens` does and `completion_tokens_details` stays `null`.
    `prompt_tokens_details` still passes through."""
    messages = [{"role": "user", "content": "What is 2+3?"}]
    gen_req = await _render_parser_chat(parser_client, messages)
    output_ids = _require_parser_markers(
        parser_tokenizer, "<think>Two plus three.</think>Five.", "<think>", "</think>"
    )
    prompt_tokens = len(gen_req["token_ids"])
    chat_request = {"model": PARSER_MODEL, "messages": messages, "n": 2}

    r1 = await parser_client.post(
        "/v1/chat/completions/derender",
        json={
            "stream": True,
            "model": PARSER_MODEL,
            "generate_chunk": {
                "request_id": "usage-n2",
                "choices": [
                    {"index": 0, "token_ids": output_ids, "finish_reason": "stop"}
                ],
            },
            "prompt_tokens": prompt_tokens,
            "prompt_token_ids": gen_req["token_ids"],
            "chat_request": chat_request,
        },
    )
    assert r1.status_code == 200, r1.text

    r2 = await parser_client.post(
        "/v1/chat/completions/derender",
        json={
            "stream": True,
            "model": PARSER_MODEL,
            "generate_chunk": {
                "request_id": "usage-n2",
                "choices": [],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": 2 * len(output_ids),
                    "total_tokens": prompt_tokens + 2 * len(output_ids),
                    "prompt_tokens_details": {"cached_tokens": 4},
                },
            },
            "stream_state": r1.json()["stream_state"],
            "prompt_tokens": prompt_tokens,
            "prompt_token_ids": gen_req["token_ids"],
            "chat_request": chat_request,
        },
    )
    assert r2.status_code == 200, r2.text
    usage = r2.json()["chunk"]["usage"]
    assert usage["completion_tokens"] == 2 * len(output_ids)
    assert usage["completion_tokens_details"] is None
    assert usage["prompt_tokens_details"]["cached_tokens"] == 4


@pytest.mark.asyncio
async def test_stream_parsed_missing_chat_request_rejected(parser_client):
    """Parser configured + no chat_request on the streaming endpoint -> 400
    (the live-server counterpart to the mocked
    `TestServingDerenderStreamValidation` checks above)."""
    resp = await parser_client.post(
        "/v1/chat/completions/derender",
        json={
            "stream": True,
            "model": PARSER_MODEL,
            "generate_chunk": {
                "request_id": "reject-test",
                "choices": [{"index": 0, "token_ids": [1, 2], "finish_reason": None}],
            },
        },
    )
    assert resp.status_code == 400
    assert "chat_request" in resp.json()["error"]["message"]


@pytest.mark.asyncio
async def test_stream_parsed_missing_prompt_token_ids_rejected(parser_client):
    """Parser configured + chat_request given but no prompt_token_ids on the
    streaming endpoint -> 400 (the live-server counterpart to the mocked
    `test_missing_prompt_token_ids_with_parser_rejected` above). Without
    prompt_token_ids, parse_delta cannot tell whether the prompt left
    reasoning open and would silently misclassify reasoning as content."""
    messages = [{"role": "user", "content": "Hello"}]
    resp = await parser_client.post(
        "/v1/chat/completions/derender",
        json={
            "stream": True,
            "model": PARSER_MODEL,
            "generate_chunk": {
                "request_id": "reject-test",
                "choices": [{"index": 0, "token_ids": [1, 2], "finish_reason": None}],
            },
            "chat_request": {
                "model": PARSER_MODEL,
                "messages": messages,
                "include_reasoning": True,
            },
        },
    )
    assert resp.status_code == 400
    assert "prompt_token_ids" in resp.json()["error"]["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "server", "server_flag"),
    [
        (endpoint, args, flag)
        for endpoint in ("chat", "parsed", "completion")
        for flag in (False, True)
        for args in [
            (["--return-tokens-as-token-ids"] if flag else [])
            + (
                ["--tool-call-parser", "hermes", "--enable-auto-tool-choice"]
                if endpoint == "parsed"
                else []
            )
        ]
    ],
    indirect=["server"],
    scope="module",
)
@pytest.mark.parametrize("override", [None, False, True])
async def test_streaming_derender_logprob_override(
    client, tokenizer, server_flag, endpoint, override
):
    """Plain/parsed chat and completion chunks honor the request override."""
    token_id = tokenizer.convert_tokens_to_ids("▁true")
    logprobs = _generate_logprobs([token_id])
    logprobs["content"][0]["top_logprobs"] = [{"token_id": token_id, "logprob": -0.5}]
    chunk = _make_stream_chunk(
        [token_id], finish_reason="length", logprobs=logprobs
    ).model_dump(mode="json")
    chat = endpoint != "completion"
    original = (
        {"messages": [], "logprobs": True, "top_logprobs": 1}
        if chat
        else {"prompt": "Hi", "logprobs": 1}
    )
    if override is not None:
        original["return_tokens_as_token_ids"] = override
    response = await client.post(
        f"/v1/{'chat/completions' if chat else 'completions'}/derender",
        json={
            "stream": True,
            "prompt_token_ids": tokenizer.encode("Hi"),
            "generate_chunk": chunk,
            "chat_request" if chat else "completion_request": original,
        },
    )
    response.raise_for_status()
    placeholders = server_flag if override is None else override
    expected = f"token_id:{token_id}" if placeholders else " true"
    choice = response.json()["chunk"]["choices"][0]
    if chat:
        entry = choice["logprobs"]["content"][0]
        assert (entry["token"], entry["bytes"]) == (
            expected,
            None if placeholders else list(b" true"),
        )
        assert entry["top_logprobs"][0]["token"] == expected
    else:
        assert choice["logprobs"]["tokens"] == [expected]
        assert choice["logprobs"]["top_logprobs"] == [{expected: -0.5}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server",
    [["--max-model-len", "8", "--max-logprobs", "2"]],
    indirect=True,
    scope="module",
)
@pytest.mark.parametrize(
    ("endpoint", "field"),
    [
        ("completions", "token_ids"),
        ("completions", "prompt_token_ids"),
        ("chat/completions", "prompt_token_ids"),
    ],
)
async def test_streaming_derender_token_limits(client, tokenizer, endpoint, field):
    token_id = tokenizer.convert_tokens_to_ids("▁true")
    chunk = _make_stream_chunk([token_id], finish_reason="length").model_dump(
        mode="json"
    )
    payload = {"stream": True, "generate_chunk": chunk}
    target = chunk if field == "prompt_token_ids" else chunk["choices"][0]
    target[field] = [token_id] * 8

    path = f"/v1/{endpoint}/derender"
    response = await client.post(path, json=payload)
    assert response.status_code == 200, response.text

    target[field].append(token_id)
    response = await client.post(path, json=payload)
    assert response.status_code == 400, response.text
    assert field in response.json()["error"]["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["chat/completions", "completions"])
async def test_streaming_derender_logprobs_match_delta(client, tokenizer, endpoint):
    token_id = tokenizer.convert_tokens_to_ids("▁true")
    logprobs = _generate_logprobs([token_id])
    chunk = _make_stream_chunk([token_id], logprobs=logprobs).model_dump(mode="json")
    payload = {"stream": True, "generate_chunk": chunk}
    path = f"/v1/{endpoint}/derender"
    response = await client.post(path, json=payload)
    assert response.status_code == 200, response.text

    records = chunk["choices"][0]["logprobs"]["content"]
    records.append(records[0])
    response = await client.post(path, json=payload)
    assert response.status_code == 400, response.text
    message = response.json()["error"]["message"]
    assert "logprobs.content length" in message
    assert "choice 0" in message


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server",
    [["--max-logprobs", "2", "--return-tokens-as-token-ids"]],
    indirect=True,
    scope="module",
)
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("with_original_request", [True, False])
@pytest.mark.parametrize("endpoint", ["chat/completions", "completions"])
async def test_derender_exact_logprob_token_ids(
    client, tokenizer, endpoint, stream, with_original_request
):
    token_id = tokenizer.convert_tokens_to_ids("▁true")
    requested_ids = [token_id + 1, token_id + 2, token_id + 3]
    candidate_ids = [token_id, *requested_ids]
    logprobs = _generate_logprobs([token_id])
    logprobs["content"][0]["top_logprobs"] = [
        {"token_id": candidate_id, "logprob": -0.5} for candidate_id in candidate_ids
    ]
    generate = _make_stream_chunk([token_id], logprobs=logprobs).model_dump(mode="json")
    is_chat = endpoint == "chat/completions"
    payload = {"model": MODEL_NAME}
    if stream:
        payload.update(stream=True, generate_chunk=generate)
    elif is_chat:
        payload["generate_response"] = generate
    else:
        payload["generate_responses"] = [generate]

    if with_original_request:
        request_data = {"logprob_token_ids": requested_ids}
        if is_chat:
            payload["chat_request"] = {**request_data, "messages": [], "logprobs": True}
        else:
            payload["completion_request"] = {
                **request_data,
                "prompt": "Hi",
                "logprobs": 1,
            }

    response = await client.post(f"/v1/{endpoint}/derender", json=payload)
    assert response.status_code == 200, response.text
    body = response.json()
    output = (body["chunk"] if stream else body)["choices"][0]["logprobs"]
    if is_chat:
        candidates = [entry["token"] for entry in output["content"][0]["top_logprobs"]]
    else:
        candidates = list(output["top_logprobs"][0])
    assert candidates == [f"token_id:{tid}" for tid in candidate_ids]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("server", "max_candidates"),
    [
        pytest.param([], MAX_LOGPROB_TOKEN_IDS + 1, id="exact-ids"),
        pytest.param(["--max-logprobs", "300"], 301, id="top-k"),
        pytest.param(
            ["--max-logprobs", "-1", "--hf-overrides", '{"vocab_size": 512}'],
            512,
            id="full-vocabulary",
        ),
    ],
    indirect=["server"],
    scope="module",
)
async def test_streaming_derender_logprob_candidate_limits(client, max_candidates):
    logprobs = _generate_logprobs([3])
    logprobs["content"][0]["top_logprobs"] = [
        {"token_id": token_id, "logprob": -0.5} for token_id in range(max_candidates)
    ]
    chunk = _make_stream_chunk([3], logprobs=logprobs).model_dump(mode="json")
    payload = {"stream": True, "generate_chunk": chunk}
    path = "/v1/chat/completions/derender"
    response = await client.post(path, json=payload)
    assert response.status_code == 200, response.text
    content = response.json()["chunk"]["choices"][0]["logprobs"]["content"]
    assert len(content[0]["top_logprobs"]) == max_candidates

    candidates = chunk["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    candidates.append(candidates[0])
    response = await client.post(path, json=payload)
    assert response.status_code == 400, response.text
    message = response.json()["error"]["message"]
    assert "top_logprobs" in message
    assert "choice 0" in message
