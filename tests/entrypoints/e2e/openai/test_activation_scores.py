# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import requests

from tests.utils import RemoteOpenAIServer
from tests.v1.e2e.general.test_activation_monitor import NUM_OUTPUTS, _save_probe
from vllm.platforms import current_platform

pytestmark = pytest.mark.skip_rust_frontend(
    "This suite exercises Python OpenAI activation score delivery."
)

MODEL = "Qwen/Qwen3-0.6B"
MAX_TOKENS = 9
BODIES = {
    "completions": {"model": MODEL, "prompt": "The capital of France is"},
    "chat/completions": {
        "model": MODEL,
        "messages": [{"role": "user", "content": "What is the capital of France?"}],
    },
}
needs_gpu = pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="Activation monitors need a GPU"
)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    probe = tmp_path_factory.mktemp("probe")
    _save_probe(probe, MODEL)
    args = [
        "--max-model-len",
        "512",
        "--enforce-eager",
        "--reasoning-parser",
        "qwen3",
        "--activation-monitor-config",
        json.dumps({"model": str(probe)}),
    ]
    with RemoteOpenAIServer(MODEL, args) as remote_server:
        yield remote_server


def _post(server: RemoteOpenAIServer, endpoint: str, body: dict) -> list[dict]:
    """POST `body` and return the response, or every streamed chunk, as JSON."""
    stream = body.get("stream", False)
    response = requests.post(
        server.url_for("v1", endpoint), json=body, stream=stream, timeout=60
    )
    response.raise_for_status()
    if not stream:
        return [response.json()]
    return [
        json.loads(line.removeprefix(b"data: "))
        for line in response.iter_lines()
        if line and line != b"data: [DONE]"
    ]


@needs_gpu
@pytest.mark.parametrize("endpoint", BODIES)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("return_token_ids", [False, True])
def test_server_returns_one_row_per_token(server, endpoint, stream, return_token_ids):
    """Each choice and each streamed chunk carries one row per token it covers,
    also when `stream_interval` packs several tokens into a chunk. Rows do not
    need `return_token_ids`."""
    body = {
        **BODIES[endpoint],
        "max_tokens": MAX_TOKENS,
        "ignore_eos": True,
        "temperature": 0,
        "return_token_ids": return_token_ids,
        "return_activation_scores": True,
    }
    if stream:
        body |= {
            "stream": True,
            "stream_interval": 4,
            "stream_options": {"include_usage": True},
        }
    responses = _post(server, endpoint, body)
    choices = [choice for response in responses for choice in response["choices"]]
    rows = [choice.get("activation_scores", []) for choice in choices]
    assert sum(map(len, rows)) == responses[-1]["usage"]["completion_tokens"]
    assert all(len(row) == NUM_OUTPUTS for chunk in rows for row in chunk)
    if return_token_ids:
        assert [len(chunk) for chunk in rows] == [
            len(choice.get("token_ids") or []) for choice in choices
        ]
    if stream:
        assert max(map(len, rows)) > 1


@needs_gpu
@pytest.mark.parametrize("endpoint", BODIES)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "flag", [{}, {"return_activation_scores": False}], ids=["omitted", "false"]
)
def test_server_omits_scores_unless_requested(server, endpoint, stream, flag):
    """Clients that do not opt in see the same response shape as before."""
    body = {**BODIES[endpoint], "max_tokens": 4, "stream": stream, **flag}
    responses = _post(server, endpoint, body)
    choices = [choice for response in responses for choice in response["choices"]]
    assert choices
    assert all("activation_scores" not in choice for choice in choices)


@needs_gpu
@pytest.mark.parametrize("stream", [False, True])
def test_server_hides_rows_without_reasoning(server, stream):
    """With a reasoning parser and `include_reasoning=false`, rows are hidden
    with `token_ids`, for answer tokens too."""
    body = {
        **BODIES["chat/completions"],
        "max_tokens": MAX_TOKENS,
        "stream": stream,
        "include_reasoning": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "return_activation_scores": True,
    }
    responses = _post(server, "chat/completions", body)
    choices = [choice for response in responses for choice in response["choices"]]
    assert any(
        (choice.get("message") or choice.get("delta") or {}).get("content")
        for choice in choices
    )
    assert all("activation_scores" not in choice for choice in choices)


@needs_gpu
@pytest.mark.parametrize(
    ("endpoint", "fields"),
    [
        ("completions", {"return_activation_scores": None}),
        ("chat/completions", {"return_activation_scores": None}),
        (
            "completions",
            {"return_activation_scores": True, "echo": True, "max_tokens": "0"},
        ),
    ],
    ids=["completion-null", "chat-null", "prompt-only-echo"],
)
def test_server_rejects_invalid_score_requests(server, endpoint, fields):
    response = requests.post(
        server.url_for("v1", endpoint), json={**BODIES[endpoint], **fields}, timeout=60
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"].endswith("return_activation_scores")
