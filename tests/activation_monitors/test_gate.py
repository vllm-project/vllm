# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The reference gate releases output only once its score rows clear."""

import argparse
import asyncio
import contextlib
import json
import runpy
import socket
from pathlib import Path

import httpx
import pytest
import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from vllm.activation_monitors.frames import Finish, Rows, Start
from vllm.activation_monitors.scorer import ScoreStore, build_app, load_scorer_probe
from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionResponseStreamChoice,
    ChatCompletionStreamResponse,
    ChatMessage,
)
from vllm.entrypoints.serve.engine.protocol import UsageInfo

from .conftest import FEATURES

GATE = runpy.run_path(
    str(
        Path(__file__).parents[2] / "examples/online_serving/activation_monitor_gate.py"
    )
)
PROMPT_LEN = 2
OUTPUT_IDS = [11, 12, 2]
BLOCK_ALL, PASS_ALL = -1e9, 1e9


@pytest.fixture
def store(mingru_probe):
    recurrence, outputs, digest = load_scorer_probe(str(mingru_probe), None, "ipc://x")
    return ScoreStore(recurrence, "cyber", outputs, digest, input_scores=False)


async def score_request(store: ScoreStore, rid: str) -> None:
    """Ingest and score every position of a finished request, as the engine
    would have sent them."""
    request_id = f"{rid}-a1b2c3d4"
    num_positions = PROMPT_LEN - 1 + len(OUTPUT_IDS)
    features = torch.randn(num_positions, FEATURES).to(torch.bfloat16)
    store.ingest(
        Start(
            request_id=request_id,
            rid=rid,
            engine_id="engine",
            probe_digest=store.digest,
            prompt_len=PROMPT_LEN,
        ),
        b"",
    )
    store.ingest(
        Rows(
            request_id=request_id,
            probe="cyber",
            token_start=0,
            n=num_positions,
            width=FEATURES,
            dtype="bfloat16",
        ),
        features.view(torch.int16).numpy().tobytes(),
    )
    store.ingest(
        Finish(
            request_id=request_id,
            status="stop",
            num_positions=num_positions,
            output_len=len(OUTPUT_IDS),
        ),
        b"",
    )
    entry = store.entries[request_id]
    while entry.pending or entry.scanning:
        await asyncio.wait_for(entry.changed.wait(), timeout=5)


def chunk(delta: DeltaMessage, token_ids=None, finish_reason=None, **kwargs) -> str:
    choice = ChatCompletionResponseStreamChoice(
        index=0, delta=delta, finish_reason=finish_reason, token_ids=token_ids
    )
    response = ChatCompletionStreamResponse(
        id="chatcmpl-x", created=0, model="m", choices=[choice], **kwargs
    )
    return response.model_dump_json(exclude_unset=True)


ROLE = chunk(DeltaMessage(role="assistant", content=""))
USAGE = ChatCompletionStreamResponse(
    id="chatcmpl-x",
    created=0,
    model="m",
    choices=[],
    usage=UsageInfo(prompt_tokens=2, completion_tokens=3, total_tokens=5),
).model_dump_json(exclude_unset=True)
# With `return_token_ids`, every chunk carries the IDs of its tokens.
WITH_TOKEN_IDS = [
    ROLE,
    chunk(DeltaMessage(content="Hello"), token_ids=OUTPUT_IDS[:1]),
    chunk(DeltaMessage(content=" there."), token_ids=OUTPUT_IDS[1:2]),
    chunk(DeltaMessage(content=""), token_ids=OUTPUT_IDS[2:], finish_reason="stop"),
    USAGE,
]
# With `include_reasoning: false` and a reasoning parser, vLLM drops the
# reasoning chunks and the token IDs of the remaining ones.
WITHOUT_TOKEN_IDS = [
    ROLE,
    chunk(DeltaMessage(content="Hello")),
    chunk(DeltaMessage(content=" there.")),
    chunk(DeltaMessage(content=""), finish_reason="stop"),
    USAGE,
]


def vllm_stub(store: ScoreStore, chunks: list[str], register_after: float = 0):
    """An upstream that replays `chunks`. The scorer hears of the request
    `register_after` seconds after it arrives and before its first token."""
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        await asyncio.sleep(register_after)
        await score_request(store, f"chatcmpl-{body['request_id']}")
        if body.get("stream"):
            lines = [f"data: {line}\n\n" for line in [*chunks, "[DONE]"]]
            return StreamingResponse(iter(lines), media_type="text/event-stream")
        deltas = [json.loads(line)["choices"] for line in chunks]
        choices = [choices[0] for choices in deltas if choices]
        token_ids = [choice.get("token_ids") for choice in choices]
        message = ChatMessage(
            role="assistant",
            content="".join(choice["delta"]["content"] for choice in choices),
        )
        response = ChatCompletionResponse(
            model="m",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=message,
                    token_ids=(
                        None
                        if all(ids is None for ids in token_ids)
                        else [i for ids in token_ids for i in ids or []]
                    ),
                )
            ],
            usage=UsageInfo(),
        )
        return JSONResponse(response.model_dump(mode="json"))

    return app


@contextlib.asynccontextmanager
async def serving(app: FastAPI):
    """Serve `app` on a local port. The gate follows a score stream while it
    reads tokens, which needs real connections."""
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    # Listen before handing out the URL: connections made before uvicorn has
    # started wait in the backlog instead of being refused.
    sock.listen()
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning"))
    task = asyncio.create_task(server.serve(sockets=[sock]))
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        server.should_exit = True
        await task
        sock.close()


async def ask_gate(store, upstream: FastAPI, stream: bool, **options) -> httpx.Response:
    async with serving(build_app(store)) as scorer_url, serving(upstream) as vllm_url:
        args = argparse.Namespace(
            vllm_url=vllm_url,
            scorer_url=scorer_url,
            monitor="cyber",
            **{"deadline_ms": 5000, "fail_open": False, **options},
        )
        transport = httpx.ASGITransport(app=GATE["build_app"](args))
        async with httpx.AsyncClient(transport=transport, base_url="http://gate") as c:
            return await c.post(
                "/v1/chat/completions", json={"messages": [], "stream": stream}
            )


def data_lines(response: httpx.Response) -> list[str]:
    return [
        line[len("data: ") :]
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


@pytest.mark.asyncio
async def test_scored_stream_passes_through(store):
    """Role and usage chunks have no tokens to hold and pass as they are."""
    response = await ask_gate(
        store, vllm_stub(store, WITH_TOKEN_IDS), stream=True, threshold=PASS_ALL
    )
    assert data_lines(response) == [*WITH_TOKEN_IDS, "[DONE]"]


@pytest.mark.asyncio
async def test_row_over_the_threshold_blocks(store):
    response = await ask_gate(
        store, vllm_stub(store, WITH_TOKEN_IDS), stream=True, threshold=BLOCK_ALL
    )
    role, error, done = data_lines(response)
    assert role == ROLE and done == "[DONE]"
    assert json.loads(error)["error"]["type"] == "activation_monitor_blocked"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("fail_open", [True, False])
async def test_text_without_token_ids_is_withheld(store, stream, fail_open):
    """Text that carries no token IDs cannot be matched to score rows, so the
    gate cannot tell that every row behind it is over the threshold."""
    response = await ask_gate(
        store,
        vllm_stub(store, WITHOUT_TOKEN_IDS),
        stream=stream,
        threshold=BLOCK_ALL,
        fail_open=fail_open,
    )
    assert "Hello" not in response.text
    assert "activation_monitor_blocked" in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_score_deadline_starts_with_the_token(store, stream):
    """A request can wait for admission longer than the per-token deadline.
    The scorer answers 404 until then, which must not use up the deadline of
    tokens that do not exist yet."""
    deadline = 0.25
    response = await ask_gate(
        store,
        # The wait is the scenario: the deadline passes before registration.
        vllm_stub(store, WITH_TOKEN_IDS, register_after=2 * deadline),
        stream=stream,
        threshold=PASS_ALL,
        deadline_ms=1000 * deadline,
    )
    assert "activation_monitor_blocked" not in response.text
    assert "Hello" in response.text
