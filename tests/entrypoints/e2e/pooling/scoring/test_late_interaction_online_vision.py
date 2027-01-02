# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio

import pybase64
import pytest
import requests
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from tests.entrypoints.unit_tests.pooling.scoring.util import (
    make_base64_image,
    make_image_mm_param,
)
from tests.utils import RemoteOpenAIServer
from vllm.entrypoints.pooling.scoring.protocol import RerankResponse, ScoreResponse

MODEL_NAME = "vidore/colpali-v1.3-hf"


@pytest.fixture(scope="module")
def server():
    with RemoteOpenAIServer(
        MODEL_NAME,
        [],
        env_dict={"VLLM_MEDIA_LOADING_THREAD_COUNT": "2", "VLLM_MEDIA_CACHE": ""},
    ) as remote_server:
        yield remote_server


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["score", "rerank"])
async def test_health_during_scoring_image_fetch(
    server: RemoteOpenAIServer, route: str
):
    image = pybase64.b64decode(make_base64_image().split(",", 1)[1])
    health_statuses: list[int] = []
    both_fetches = asyncio.Barrier(2)

    async def serve_image(request: web.Request) -> web.Response:
        # Both fetches must start before either can finish.
        await asyncio.wait_for(both_fetches.wait(), timeout=3)
        async with client.get(server.url_for("health")) as health:
            health_statuses.append(health.status)
        return web.Response(body=image, content_type="image/png")

    app = web.Application()
    app.router.add_get("/image.png", serve_image)
    async with ClientSession() as client, TestServer(app) as media:
        first = make_image_mm_param(str(media.make_url("/image.png?id=1")))
        second = make_image_mm_param(str(media.make_url("/image.png?id=2")))
        inputs = (
            {"queries": first, "documents": [second]}
            if route == "score"
            else {"query": "red", "documents": [first, second]}
        )
        async with client.post(
            server.url_for(route), json={"model": MODEL_NAME, **inputs}
        ) as response:
            response.raise_for_status()
            body = await response.json()
    assert health_statuses == [200, 200]
    assert len(body["data" if route == "score" else "results"]) == len(
        inputs["documents"]
    )


@pytest.mark.asyncio
async def test_score_api_query_text_vs_docs_image(server: RemoteOpenAIServer):
    query = "Describe the red object"

    red_image = make_base64_image(64, 64, color=(255, 0, 0))
    blue_image = make_base64_image(64, 64, color=(0, 0, 255))

    documents = [
        make_image_mm_param(red_image),
        make_image_mm_param(blue_image),
    ]

    score_response = requests.post(
        server.url_for("score"),
        json={
            "model": MODEL_NAME,
            "queries": query,
            "documents": documents,
        },
    )
    score_response.raise_for_status()
    scores = ScoreResponse.model_validate(score_response.json())

    assert scores.id is not None
    assert scores.data is not None
    assert len(scores.data) == 2
    assert scores.data[0].score > scores.data[1].score


@pytest.mark.asyncio
async def test_score_api_query_text_vs_docs_mix(server: RemoteOpenAIServer):
    red_image = make_base64_image(64, 64, color=(255, 0, 0))
    query = "What is the capital of France?"
    documents: list = [
        "The capital of France is Paris.",
        make_image_mm_param(red_image),
    ]

    score_response = requests.post(
        server.url_for("score"),
        json={
            "model": MODEL_NAME,
            "queries": query,
            "documents": documents,
        },
    )
    score_response.raise_for_status()
    scores = ScoreResponse.model_validate(score_response.json())

    assert scores.id is not None
    assert scores.data is not None
    assert len(scores.data) == 2
    assert scores.data[0].score > scores.data[1].score


@pytest.mark.asyncio
async def test_score_api_query_image_vs_docs_text(server: RemoteOpenAIServer):
    red_image = make_base64_image(64, 64, color=(255, 0, 0))
    image_query = make_image_mm_param(red_image, text="red color")

    documents = [
        "Describe the red object.",
        "The capital of France is Paris.",
    ]

    score_response = requests.post(
        server.url_for("score"),
        json={
            "model": MODEL_NAME,
            "queries": image_query,
            "documents": documents,
        },
    )
    score_response.raise_for_status()
    scores = ScoreResponse.model_validate(score_response.json())

    assert scores.id is not None
    assert scores.data is not None
    assert len(scores.data) == 2
    assert scores.data[0].score > scores.data[1].score


@pytest.mark.asyncio
async def test_rerank_api_query_text_vs_docs_image(server: RemoteOpenAIServer):
    query = "Describe the red object"

    red_image = make_base64_image(64, 64, color=(255, 0, 0))
    blue_image = make_base64_image(64, 64, color=(0, 0, 255))

    documents = [
        make_image_mm_param(red_image),
        make_image_mm_param(blue_image),
    ]

    rerank_response = requests.post(
        server.url_for("rerank"),
        json={"model": MODEL_NAME, "query": query, "documents": documents},
    )

    rerank_response.raise_for_status()
    rerank = RerankResponse.model_validate(rerank_response.json())

    assert rerank.id is not None
    assert rerank.results is not None
    assert len(rerank.results) == 2

    red_result = next(r for r in rerank.results if r.index == 0)
    blue_result = next(r for r in rerank.results if r.index == 1)

    assert red_result.relevance_score > blue_result.relevance_score


@pytest.mark.asyncio
async def test_rerank_api_query_text_vs_docs_mix(server: RemoteOpenAIServer):
    red_image = make_base64_image(64, 64, color=(255, 0, 0))
    query = "What is the capital of France?"
    documents: list = [
        "The capital of France is Paris.",
        make_image_mm_param(red_image),
    ]

    rerank_response = requests.post(
        server.url_for("rerank"),
        json={
            "model": MODEL_NAME,
            "query": query,
            "documents": documents,
        },
    )
    rerank_response.raise_for_status()
    rerank = RerankResponse.model_validate(rerank_response.json())

    assert rerank.id is not None
    assert rerank.results is not None
    assert len(rerank.results) == 2

    result0 = next(r for r in rerank.results if r.index == 0)
    result1 = next(r for r in rerank.results if r.index == 1)

    assert result0.relevance_score > result1.relevance_score


@pytest.mark.asyncio
async def test_rerank_api_query_image_vs_docs_text(server: RemoteOpenAIServer):
    red_image = make_base64_image(64, 64, color=(255, 0, 0))
    image_query = make_image_mm_param(red_image, text="red color")

    documents = [
        "Describe the red object.",
        "The capital of France is Paris.",
    ]

    rerank_response = requests.post(
        server.url_for("rerank"),
        json={
            "model": MODEL_NAME,
            "query": image_query,
            "documents": documents,
        },
    )
    rerank_response.raise_for_status()
    rerank = RerankResponse.model_validate(rerank_response.json())

    assert rerank.id is not None
    assert rerank.results is not None
    assert len(rerank.results) == 2

    result0 = next(r for r in rerank.results if r.index == 0)
    result1 = next(r for r in rerank.results if r.index == 1)

    assert result0.relevance_score > result1.relevance_score
