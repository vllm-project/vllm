# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from argparse import Namespace
from typing import Final

import pytest
import requests
import schemathesis
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, settings
from jsonschema import Draft202012Validator
from schemathesis import GenerationMode
from schemathesis.checks import not_a_server_error
from schemathesis.config import (
    ChecksConfig,
    CoveragePhaseConfig,
    GenerationConfig,
    PhasesConfig,
    PositiveDataAcceptanceConfig,
    ProjectConfig,
    ProjectsConfig,
    SchemathesisConfig,
)

from vllm.platforms import current_platform

from ...utils import RemoteOpenAIServer

MODEL_NAME = "HuggingFaceTB/SmolVLM-256M-Instruct"
MAXIMUM_IMAGES = 2
MAX_NUM_SEQS = 5
_ROCM_TIMEOUT_MULTIPLIER = 3 if current_platform.is_rocm() else 1
DEFAULT_TIMEOUT_SECONDS: Final[int] = 10 * _ROCM_TIMEOUT_MULTIPLIER
LONG_TIMEOUT_SECONDS: Final[int] = 60 * _ROCM_TIMEOUT_MULTIPLIER


def test_openapi_exposes_completion_response_schemas() -> None:
    """The published 200 contract of both completion APIs must reference the
    real response models, for the JSON body and for each SSE data chunk.

    Uses the production app: FastAPI renames models used as both input and
    output (-Input/-Output), which a router-only app cannot show.
    """
    from vllm.entrypoints.launchers.app import build_app
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionResponse,
        ChatCompletionStreamResponse,
    )
    from vllm.entrypoints.openai.completion.protocol import (
        CompletionResponse,
        CompletionStreamResponse,
    )

    args = Namespace(
        disable_fastapi_docs=False,
        enable_offline_docs=False,
        root_path="",
        allowed_origins=["*"],
        allow_credentials=False,
        allowed_methods=["*"],
        allowed_headers=["*"],
        api_key=None,
        enable_request_id_headers=False,
        enable_fault_tolerance=False,
        middleware=[],
        log_error_stack=False,
    )
    # No lifespan: schema generation does not need an inference engine.
    client = TestClient(build_app(args, supported_tasks=("generate",)))
    document = client.get("/openapi.json").json()
    message = {"role": "assistant", "content": "hi"}
    for path, unary, unary_choice, chunk, chunk_choice in (
        (
            "/v1/chat/completions",
            ChatCompletionResponse,
            {"index": 0, "message": message},
            ChatCompletionStreamResponse,
            {"index": 0, "delta": {"content": "hi"}},
        ),
        (
            "/v1/completions",
            CompletionResponse,
            {"index": 0, "text": "hi"},
            CompletionStreamResponse,
            {"index": 0, "text": "hi"},
        ),
    ):
        content = document["paths"][path]["post"]["responses"]["200"]["content"]
        data = content["text/event-stream"]["schema"]["properties"]["data"]
        assert data["anyOf"][0] == {"const": "[DONE]"}
        for schema, model, choice in (
            (content["application/json"]["schema"], unary, unary_choice),
            (data["anyOf"][1]["contentSchema"], chunk, chunk_choice),
        ):
            assert schema == {"$ref": f"#/components/schemas/{model.__name__}"}
            validator = Draft202012Validator(
                {**schema, "components": document["components"]}
            )
            payload = model(model="m", choices=[choice], usage={}).model_dump(
                mode="json"
            )
            validator.validate(payload)
            payload["choices"] = "not an array"
            assert not validator.is_valid(payload)


@pytest.fixture(scope="module")
def server():
    args = [
        "--runner",
        "generate",
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        str(MAX_NUM_SEQS),
        "--enforce-eager",
        "--limit-mm-per-prompt",
        json.dumps({"image": MAXIMUM_IMAGES}),
    ]
    # A fuzzed `n` above `--max-num-seqs` waits in the queue for longer than
    # the request timeout, so reject it instead.
    env = {"VLLM_MAX_N_SEQUENCES": str(MAX_NUM_SEQS)}

    with RemoteOpenAIServer(MODEL_NAME, args, env_dict=env) as remote_server:
        yield remote_server


_MESSAGE = {"role": "user", "content": "Hi"}


@pytest.mark.parametrize(
    ("path", "body", "field"),
    [
        ("v1/completions", {"prompt": "Hi", "max_tokens": 1}, "top_k"),
        ("v1/completions", {"prompt": "Hi", "max_tokens": 1}, "stream_interval"),
        ("v1/chat/completions", {"messages": [_MESSAGE], "max_tokens": 1}, "top_k"),
        (
            "v1/chat/completions",
            {"messages": [_MESSAGE], "max_tokens": 1},
            "stream_interval",
        ),
        (
            "v1/chat/completions/batch",
            {"messages": [[_MESSAGE]], "max_tokens": 1},
            "top_k",
        ),
        ("v1/messages", {"messages": [_MESSAGE], "max_tokens": 1}, "top_k"),
        ("v1/responses", {"input": "Hi", "max_output_tokens": 1}, "top_k"),
    ],
)
def test_out_of_range_int_is_a_client_error(server, path, body, field):
    """Ints above the int64 range used to pass validation and then fail to
    serialize for the engine, so the server answered with an empty 500."""
    body = {"model": MODEL_NAME, **body}
    url = server.url_for(path)

    accepted = requests.post(url, json={**body, field: 2**63 - 1}, timeout=60)
    assert accepted.status_code == 200, accepted.text

    rejected = requests.post(url, json={**body, field: 2**64}, timeout=60)
    assert rejected.status_code == 400, rejected.text


@pytest.fixture(scope="module")
def get_schema(server):
    # avoid generating null (\x00) bytes in strings during test case generation
    return schemathesis.openapi.from_url(
        f"{server.url_root}/openapi.json",
        config=SchemathesisConfig(
            projects=ProjectsConfig(
                default=ProjectConfig(
                    generation=GenerationConfig(
                        allow_x00=False,
                        modes=[GenerationMode.POSITIVE],
                    ),
                    checks=ChecksConfig(
                        positive_data_acceptance=PositiveDataAcceptanceConfig(
                            enabled=False,
                        ),
                    ),
                    phases=PhasesConfig(
                        coverage=CoveragePhaseConfig(enabled=False),
                    ),
                ),
            ),
        ),
    )


schema = schemathesis.pytest.from_fixture("get_schema")


def test_streamed_line_separator_stays_in_one_sse_event(get_schema):
    """JSON keeps U+2028 unescaped and SSE only breaks lines on CR and LF, so a
    chunk holding it must still validate as one event."""
    case = get_schema["/v1/chat/completions"]["POST"].Case(
        body={
            "model": MODEL_NAME,
            "messages": [_MESSAGE],
            "stream": True,
            "structured_outputs": {"choice": ["\u2028"]},
        },
        headers={"Content-Type": "application/json"},
    )
    case.call_and_validate(timeout=LONG_TIMEOUT_SECONDS)


@schemathesis.hook
def before_generate_case(context: schemathesis.HookContext, strategy):
    op = context.operation
    assert op is not None

    def no_invalid_types(case: schemathesis.Case):
        """Skips tool_calls with `"type": "custom"` which schemathesis incorrectly
        generates instead of the valid `"type": "function"`.

        Example test case that is skipped:
        curl -X POST -H 'Content-Type: application/json' \
            -d '{"messages": [{"role": "assistant", "tool_calls": [{"custom": {"input": "", "name": ""}, "id": "", "type": "custom"}]}]}' \
            http://localhost:8000/v1/chat/completions
        """  # noqa: E501
        if (
            hasattr(case, "body")
            and isinstance(case.body, dict)
            and "messages" in case.body
            and isinstance(case.body["messages"], list)
            and len(case.body["messages"]) > 0
        ):
            for message in case.body["messages"]:
                if not isinstance(message, dict):
                    continue

                tool_calls = message.get("tool_calls", [])
                if isinstance(tool_calls, list):
                    for tool_call in tool_calls:
                        if isinstance(tool_call, dict):
                            if tool_call.get("type") != "function":
                                return False
                            if "custom" in tool_call:
                                return False

        return True

    return strategy.filter(no_invalid_types)


@schema.parametrize()
@settings(
    deadline=LONG_TIMEOUT_SECONDS * 1000,
    max_examples=50,
    # Under CI's derandomized hypothesis seed, the schemathesis strategy
    # for /v1/chat/completions/batch's nested-message body, combined with
    # the no_invalid_types filter (notably the grammar=="" rule), exceeds
    # the default filtered-vs-good ratio. The filter is intentional, so
    # suppress the health check rather than drop the filter — dropping it
    # exposes pre-existing server bugs out of scope here.
    # The same nested schema can also trip Hypothesis' entropy budget while
    # generating large-but-valid request bodies before vLLM is called.
    suppress_health_check=[HealthCheck.filter_too_much, HealthCheck.data_too_large],
)
def test_openapi_stateless(case: schemathesis.Case):
    key = (
        case.operation.method.upper(),
        case.operation.path,
    )
    if case.operation.path.startswith("/v1/responses"):
        # Skip responses API as it is meant to be stateful.
        return

    # Skip weight transfer endpoints as they require special setup
    # (weight_transfer_config) and are meant to be stateful.
    if case.operation.path in (
        "/init_weight_transfer_engine",
        "/start_weight_update",
        "/start_draft_weight_update",
        "/update_weights",
        "/finish_weight_update",
        "/update_weight_version",
    ):
        return

    timeout = {
        # requires a longer timeout
        ("POST", "/v1/chat/completions"): LONG_TIMEOUT_SECONDS,
        ("POST", "/v1/chat/completions/batch"): LONG_TIMEOUT_SECONDS,
        ("POST", "/v1/completions"): LONG_TIMEOUT_SECONDS,
        ("POST", "/v1/messages"): LONG_TIMEOUT_SECONDS,
        ("POST", "/inference/v1/generate"): LONG_TIMEOUT_SECONDS,
    }.get(key, DEFAULT_TIMEOUT_SECONDS)

    expected_server_error_status = {
        # SmolVLM does not support either decision endpoint.
        "/v1/systemone": 501,
        "/v1/decisions": 501,
        # Tiny fuzzed timeout_s values (e.g. 5e-324) legitimately return
        # 503 probe_timeout.
        "/health_generate": 503,
    }.get(case.operation.path)
    # No need to verify SSL certificate for localhost
    response = case.call_and_validate(
        verify=False,
        timeout=timeout,
        headers={"Content-Type": "application/json"},
        excluded_checks=(
            [not_a_server_error] if expected_server_error_status is not None else None
        ),
    )
    if expected_server_error_status is not None:
        assert (
            response.status_code < 500
            or response.status_code == expected_server_error_status
        )
