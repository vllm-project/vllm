# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests that `/invocations` reports why it rejected a request body, the same
way the endpoint of the matching request type does."""

import pytest
import requests
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.utils import RemoteOpenAIServer
from vllm.entrypoints.serve.sagemaker.api_router import (
    attach_router,
    sagemaker_standards_bootstrap,
)

from .conftest import MODEL_NAME_SMOLLM

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L12-v2"

CHAT_BODY = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}
COMPLETION_BODY = {"prompt": "hi", "max_tokens": 1}
RERANK_BODY = {"query": "q", "documents": ["d"]}


@pytest.fixture
def embedding_server():
    args = ["--runner", "pooling", "--max-model-len", "128", "--enforce-eager"]
    with RemoteOpenAIServer(EMBEDDING_MODEL_NAME, args) as remote_server:
        yield remote_server


def _invocation_error(server: RemoteOpenAIServer, body: dict) -> dict:
    response = requests.post(server.url_for("invocations"), json=body)
    assert response.status_code == 400, response.text
    return response.json()["error"]


class TestGenerateInvocationValidation:
    @pytest.fixture(scope="class")
    def generate_server(self):
        args = ["--max-model-len", "2048", "--enforce-eager", "--max-num-seqs", "4"]
        with RemoteOpenAIServer(MODEL_NAME_SMOLLM, args) as remote_server:
            yield remote_server

    @pytest.mark.parametrize(
        ("body", "endpoint"),
        [(CHAT_BODY, "v1/chat/completions"), (COMPLETION_BODY, "v1/completions")],
        ids=["chat", "completion"],
    )
    def test_invalid_field_is_reported_like_the_matching_endpoint(
        self, generate_server, body, endpoint
    ):
        body = {**body, "temperature": "hot"}

        error = _invocation_error(generate_server, body)

        assert error["param"] == "body.temperature"
        expected = requests.post(generate_server.url_for(endpoint), json=body)
        assert error == expected.json()["error"]

    def test_completion_request_rejected_by_chat_validator_is_served(
        self, generate_server
    ):
        """A chat-only validator error does not block a valid completion body."""
        body = {**COMPLETION_BODY, "logprobs": 0, "logprob_token_ids": [1]}

        response = requests.post(generate_server.url_for("invocations"), json=body)

        assert response.status_code == 200, response.text
        assert response.json()["object"] == "text_completion"

    def test_request_type_validator_error_is_reported(self, generate_server):
        body = {**CHAT_BODY, "stream_options": {"include_usage": True}}

        error = _invocation_error(generate_server, body)

        assert error["param"] == "stream_options"


def test_invalid_field_of_lower_priority_type_is_reported(embedding_server):
    """A rerank body is not reported with the errors of the embedding request
    type, which is tried first."""
    error = _invocation_error(embedding_server, {**RERANK_BODY, "top_n": "x"})

    assert error["param"] == "body.top_n"


@pytest.mark.cpu_test
def test_invocations_routes_structured_decisions():
    """A `/invocations` body routes to the structured-decisions (systemone)
    handler.

    SageMaker only calls `/invocations`, so systemone is reachable only if its
    request type is registered in the dispatcher. Driving the real router with a
    `state`/`questions` body (through an in-process `TestClient`, no engine)
    catches a regression if that registration is dropped: the body would then
    match no request type and never reach the handler.
    """
    received: list = []

    class _Decision:
        def model_dump(self):
            return {"object": "structured_decision", "answers": {"q": {}}}

    class _Handler:
        async def create_decision(self, request, raw_request):
            received.append(request.state)
            return _Decision()

    app = FastAPI()
    attach_router(app, ())  # real router, no supported tasks / engine
    app.state.serving_structured_decisions = _Handler()
    client = TestClient(sagemaker_standards_bootstrap(app))

    response = client.post(
        "/invocations",
        json={
            "model": "m",
            "state": "The package arrived broken.",
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": "Classify sentiment.",
                    "criteria": {"positive": None, "negative": None},
                }
            },
        },
    )

    # The decisions handler ran, meaning the body routed there (not to a
    # generate/pooling type). Asserting the handler was reached, rather than the
    # response body, keeps this robust to how the SageMaker wrapper serializes
    # the result.
    assert response.status_code == 200, response.text
    assert received == ["The package arrived broken."]
