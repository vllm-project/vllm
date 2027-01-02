# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end tests for the Generative Scoring API.

Tests verify the full HTTP request/response flow using RemoteOpenAIServer.
"""

import pytest
import requests

from tests.utils import RemoteOpenAIServer

MODEL_NAME = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def server(request):
    args = [
        "--dtype",
        "bfloat16",
        "--max-logprobs",
        "20",
        "--max-model-len",
        "512",
        "--enforce-eager",
        "--max-num-seqs",
        "32",
    ]
    args.extend(getattr(request, "param", []))
    with RemoteOpenAIServer(MODEL_NAME, args) as remote_server:
        yield remote_server


class TestGenerativeScoringAPI:
    """End-to-end tests for the Generative Scoring API."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "label_token_ids",
        [
            pytest.param([9454, 2753], id="yes-no"),
            pytest.param(list(range(32, 53)), id="more-labels-than-max-logprobs"),
        ],
    )
    async def test_basic_score_and_response_structure(
        self, server: RemoteOpenAIServer, label_token_ids: list[int]
    ):
        """Test basic generative scoring request and verify response structure."""
        response = requests.post(
            server.url_for("generative_scoring"),
            json={
                "model": MODEL_NAME,
                "query": "Is Paris the capital of France? Answer Yes or No: ",
                "items": ["Paris is beautiful.", "London is rainy."],
                "label_token_ids": label_token_ids,
            },
        )
        assert response.status_code == 200, f"Response: {response.text}"
        data = response.json()

        # Verify response structure
        assert data["id"].startswith("generative-scoring-")
        assert data["object"] == "list"
        assert "model" in data
        assert "usage" in data
        assert len(data["data"]) == 2

        # Verify each result
        for i, result in enumerate(data["data"]):
            assert result["index"] == i
            assert result["object"] == "score"
            assert 0.0 <= result["score"] <= 1.0

        # Verify usage tracking
        usage = data["usage"]
        assert usage["prompt_tokens"] > 0
        assert usage["completion_tokens"] > 0
        assert (
            usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
        )

    @pytest.mark.asyncio
    async def test_multiple_items(self, server: RemoteOpenAIServer):
        """Test generative scoring request with multiple items."""
        response = requests.post(
            server.url_for("generative_scoring"),
            json={
                "model": MODEL_NAME,
                "query": "Is this city a capital? ",
                "items": ["Paris", "London", "Berlin", "New York", "Tokyo"],
                "label_token_ids": [9454, 2753],
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert len(data["data"]) == 5

    @pytest.mark.asyncio
    async def test_validation_missing_label_token_ids(self, server: RemoteOpenAIServer):
        """Test that missing label_token_ids returns a validation error."""
        response = requests.post(
            server.url_for("generative_scoring"),
            json={
                "model": MODEL_NAME,
                "query": "Test query",
                "items": ["item1", "item2"],
            },
        )
        # Missing required field returns 400 (manual JSON parsing)
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_validation_empty_items(self, server: RemoteOpenAIServer):
        """Test that empty items returns an error."""
        response = requests.post(
            server.url_for("generative_scoring"),
            json={
                "model": MODEL_NAME,
                "query": "Test query",
                "items": [],
                "label_token_ids": [100, 200],
            },
        )
        assert response.status_code == 400

    def test_rejects_out_of_range_data_parallel_rank(self, server: RemoteOpenAIServer):
        response = requests.post(
            server.url_for("generative_scoring"),
            headers={"X-data-parallel-rank": "1"},
            json={
                "model": MODEL_NAME,
                "query": "Is Paris a city?",
                "items": ["Paris"],
                "label_token_ids": [9454, 2753],
            },
        )
        assert response.status_code == 400, response.text
        assert "rank 1" in response.json()["error"]["message"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "label_token_ids,expected_status",
        [
            ([9999999999, 9999999998], 400),  # Out of vocab range
        ],
        ids=["invalid_token_ids"],
    )
    async def test_validation_errors(
        self, server: RemoteOpenAIServer, label_token_ids, expected_status
    ):
        """Test validation errors for various invalid inputs."""
        response = requests.post(
            server.url_for("generative_scoring"),
            json={
                "model": MODEL_NAME,
                "query": "Test query",
                "items": ["item1"],
                "label_token_ids": label_token_ids,
            },
        )
        assert response.status_code == expected_status

    @pytest.mark.skip_rust_frontend("items/label_token_ids caps not yet in Rust frontend")
    def test_oversized_request_rejected_then_valid_succeeds(
        self, server: RemoteOpenAIServer
    ):
        """Oversized items/labels are rejected with 400 before fan-out.

        Regression test: a single request with an unbounded number of
        items fanned out into one engine request per item and stalled
        the server. After rejection, a normal request must still succeed.
        """
        response = requests.post(
            server.url_for("generative_scoring"),
            json={
                "model": MODEL_NAME,
                "query": "q",
                "items": ["a"] * 1025,
                "label_token_ids": [9454, 2753],
            },
        )
        assert response.status_code == 400, response.text
        assert "items" in response.json()["error"]["param"]

        response = requests.post(
            server.url_for("generative_scoring"),
            json={
                "model": MODEL_NAME,
                "query": "q",
                "items": ["Paris"],
                "label_token_ids": list(range(257)),
            },
        )
        assert response.status_code == 400, response.text
        assert "label_token_ids" in response.json()["error"]["param"]

        response = requests.post(
            server.url_for("generative_scoring"),
            json={
                "model": MODEL_NAME,
                "query": "Is Paris a city?",
                "items": ["Paris"],
                "label_token_ids": [9454, 2753],
            },
        )
        assert response.status_code == 200, response.text
        assert len(response.json()["data"]) == 1

    @pytest.mark.asyncio
    async def test_score_consistency(self, server: RemoteOpenAIServer):
        """Test that scores are deterministic across identical requests."""
        request_body = {
            "model": MODEL_NAME,
            "query": "Is this consistent? ",
            "items": ["Yes it is."],
            "label_token_ids": [100, 200],
        }

        r1 = requests.post(server.url_for("generative_scoring"), json=request_body)
        r2 = requests.post(server.url_for("generative_scoring"), json=request_body)

        assert r1.status_code == 200 and r2.status_code == 200
        r1_score = r1.json()["data"][0]["score"]
        r2_score = r2.json()["data"][0]["score"]
        assert abs(r1_score - r2_score) < 1e-6


@pytest.mark.parametrize("server", [["--skip-tokenizer-init"]], indirect=True)
class TestGenerativeScoringWithoutTokenizer:
    def test_token_ids(self, server: RemoteOpenAIServer):
        response = requests.post(
            server.url_for("generative_scoring"),
            json={
                "model": MODEL_NAME,
                "query": [100, 101],
                "items": [[200], [300, 301]],
                "label_token_ids": [13, 27],
            },
            timeout=60,
        )
        assert response.status_code == 200, response.text
        data = response.json()
        assert [item["index"] for item in data["data"]] == [0, 1]
        assert all(0 <= item["score"] <= 1 for item in data["data"])
        assert data["usage"]["prompt_tokens"] == 7

    @pytest.mark.parametrize("query,items", [("query", [[200]]), ([100], ["item"])])
    def test_rejects_text(self, server: RemoteOpenAIServer, query, items):
        response = requests.post(
            server.url_for("generative_scoring"),
            json={"query": query, "items": items, "label_token_ids": [13, 27]},
            timeout=60,
        )
        assert response.status_code == 400, response.text
        message = response.json()["error"]["message"]
        assert "skip_tokenizer_init" in message or "--skip-tokenizer-init" in message


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
