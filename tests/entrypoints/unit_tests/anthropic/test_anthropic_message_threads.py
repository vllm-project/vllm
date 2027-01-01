# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Requests that use Anthropic message threads must be rejected explicitly.

The SDK Tool Runner sends `thread` and, when the server answers with
`error.details.error_code == "thread_unsupported_request"`, retries with the
full history. Ignoring `thread` makes the second turn lose earlier messages.
"""

import asyncio
import json
from types import SimpleNamespace

from vllm.entrypoints.anthropic.api_router import (
    create_messages,
    thread_unsupported_response,
    translate_error_response,
)
from vllm.entrypoints.anthropic.protocol import (
    AnthropicError,
    AnthropicErrorResponse,
    AnthropicMessagesRequest,
)


def _raw_request() -> SimpleNamespace:
    state = SimpleNamespace(enable_server_load_tracking=False)
    return SimpleNamespace(app=SimpleNamespace(state=state))


def _request(**extra) -> AnthropicMessagesRequest:
    return AnthropicMessagesRequest(
        model="test-model",
        max_tokens=16,
        messages=[{"role": "user", "content": "hi"}],
        **extra,
    )


def test_thread_field_is_kept_on_the_request():
    req = _request(thread={"type": "create"})
    assert req.thread == {"type": "create"}
    assert _request().thread is None


def test_thread_unsupported_response_carries_error_code():
    resp = thread_unsupported_response()
    assert resp.status_code == 400
    body = json.loads(resp.body)
    assert body["type"] == "error"
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["details"] == {"error_code": "thread_unsupported_request"}


def test_create_messages_rejects_thread_before_dispatch():
    for thread in (
        {"type": "create"},
        {"type": "continue", "previous_message_id": "msg_123"},
    ):
        # No serving handler is installed, so reaching dispatch would fail.
        resp = asyncio.run(create_messages(_request(thread=thread), _raw_request()))
        assert resp.status_code == 400
        body = json.loads(resp.body)
        assert body["error"]["details"]["error_code"] == "thread_unsupported_request"


def test_other_errors_do_not_gain_a_details_field():
    resp = translate_error_response(
        type(
            "E",
            (),
            {"error": type("I", (), {"code": 400, "message": "bad"})()},
        )()
    )
    body = json.loads(resp.body)
    assert "details" not in body["error"]
    assert AnthropicErrorResponse(
        error=AnthropicError(type="invalid_request_error", message="bad")
    ).model_dump(exclude_none=True) == {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "bad"},
    }
