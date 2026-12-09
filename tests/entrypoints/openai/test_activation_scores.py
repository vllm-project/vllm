# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest
import requests
from pydantic import ValidationError

from tests.utils import RemoteOpenAIServer
from tests.v1.e2e.general.test_activation_monitor import NUM_OUTPUTS, _save_probe
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponseChoice,
    ChatMessage,
)
from vllm.entrypoints.openai.completion.protocol import (
    CompletionRequest,
    CompletionResponseChoice,
)
from vllm.exceptions import VLLMValidationError
from vllm.platforms import current_platform

MAKE_REQUEST = pytest.mark.parametrize(
    "make_request",
    [
        lambda **kwargs: CompletionRequest(model="m", prompt="hi", **kwargs),
        lambda **kwargs: ChatCompletionRequest(
            model="m", messages=[{"role": "user", "content": "hi"}], **kwargs
        ),
    ],
    ids=["completion", "chat"],
)


@pytest.mark.parametrize(
    ("echo", "max_tokens", "rejected"),
    [
        (True, 0, True),
        (True, "0", True),
        ("true", 0, True),
        (True, 1, False),
        (False, 0, False),
        ("false", 0, False),
    ],
    ids=["0", "string-0", "string-echo", "1", "no-echo", "string-no-echo"],
)
def test_activation_scores_rejected_for_prompt_only_echo(echo, max_tokens, rejected):
    """A prompt-only request generates no tokens for the client, so it is
    rejected like `logprob_token_ids`. The rule reads the parsed values, so a
    JSON string such as `"0"` cannot slip past it."""
    request = dict(
        model="m",
        prompt="hi",
        echo=echo,
        max_tokens=max_tokens,
        return_activation_scores=True,
    )
    if rejected:
        with pytest.raises(
            VLLMValidationError,
            match=r"max_tokens=0.*parameter=return_activation_scores",
        ):
            CompletionRequest(**request)
    else:
        CompletionRequest(**request)


@MAKE_REQUEST
@pytest.mark.parametrize(
    ("use_beam_search", "return_activation_scores", "rejected"),
    [
        (True, True, True),
        ("true", True, True),
        ("false", True, False),
        (True, "false", False),
    ],
    ids=["both", "string-beam", "string-no-beam", "string-no-scores"],
)
def test_activation_scores_rejected_with_beam_search(
    make_request, use_beam_search, return_activation_scores, rejected
):
    """Beam search returns no activation scores, so the flag is rejected when
    both are on, judged by the parsed booleans."""
    kwargs = dict(
        use_beam_search=use_beam_search,
        return_activation_scores=return_activation_scores,
    )
    if rejected:
        with pytest.raises(
            VLLMValidationError,
            match=r"beam search.*parameter=return_activation_scores",
        ):
            make_request(**kwargs)
    else:
        make_request(**kwargs)


@MAKE_REQUEST
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, False),
        ({"return_activation_scores": False}, False),
        ({"return_activation_scores": True}, True),
    ],
    ids=["omitted", "false", "true"],
)
def test_activation_scores_flag_reaches_sampling_params(make_request, kwargs, expected):
    params = make_request(**kwargs).to_sampling_params(1, {})
    assert params.return_activation_scores is expected


@MAKE_REQUEST
def test_activation_scores_null_is_rejected(make_request):
    """`null` is not a boolean; the server answers it with a 400."""
    with pytest.raises(ValidationError, match="return_activation_scores"):
        make_request(return_activation_scores=None)


@pytest.mark.parametrize(
    "make_choice",
    [
        lambda: CompletionResponseChoice(index=0, text="x"),
        lambda: ChatCompletionResponseChoice(
            index=0, message=ChatMessage(role="assistant", content="x")
        ),
    ],
    ids=["completion", "chat"],
)
def test_activation_scores_omitted_when_absent(make_choice):
    """Clients that never use activation monitors keep their response shape."""
    choice = make_choice()
    assert "activation_scores" not in json.loads(choice.model_dump_json())
    choice.activation_scores = [[0.5]]
    assert "activation_scores" in json.loads(choice.model_dump_json())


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
