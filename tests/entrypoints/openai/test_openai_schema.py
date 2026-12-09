# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from argparse import Namespace

from fastapi.testclient import TestClient
from jsonschema import Draft202012Validator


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
