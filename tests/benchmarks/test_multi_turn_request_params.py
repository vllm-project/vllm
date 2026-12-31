# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`benchmark_serving_multi_turn.py` asks for greedy answers that are exactly as long
as the dataset's, so runs are comparable and `--verify-output` can match them.

Driven against a stub OpenAI chat server: no GPU or model.
"""

import asyncio
import importlib
from pathlib import Path

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from transformers import AutoTokenizer

pytestmark = pytest.mark.skip_global_cleanup


def test_request_pins_output_length_and_greedy_sampling(monkeypatch):
    monkeypatch.syspath_prepend(
        str(Path(__file__).parents[2] / "benchmarks" / "multi_turn")
    )
    multi_turn = importlib.import_module("benchmark_serving_multi_turn")
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    answer = "The quick brown fox jumps over the lazy dog"
    payloads = []

    async def chat_completions(request: web.Request) -> web.Response:
        payloads.append(await request.json())
        return web.json_response(
            {"choices": [{"message": {"role": "assistant", "content": answer}}]}
        )

    async def send_first_turn() -> None:
        app = web.Application()
        app.router.add_post("/v1/chat/completions", chat_completions)
        async with TestServer(app) as server, aiohttp.ClientSession() as session:
            await multi_turn.send_turn(
                session,
                client_id=0,
                conv_id="conv",
                conversation_messages=[
                    {"role": "user", "content": "Write a pangram"},
                    {"role": "assistant", "content": answer},
                ],
                messages_to_use=1,
                tokenizer=tokenizer,
                req_args=multi_turn.RequestArgs(
                    chat_url=str(server.make_url("/v1/chat/completions")),
                    model="stub",
                    stream=False,
                    limit_min_tokens=multi_turn.NUM_TOKENS_FROM_DATASET,
                    limit_max_tokens=multi_turn.NUM_TOKENS_FROM_DATASET,
                    timeout_sec=30,
                    send_conversation_id=False,
                    headers={},
                ),
                verbose=False,
                verify_output=True,
            )

    asyncio.run(send_first_turn())

    (payload,) = payloads
    answer_len = len(tokenizer(answer, add_special_tokens=False).input_ids)
    assert payload["min_tokens"] == payload["max_tokens"] == answer_len
    assert payload["temperature"] == 0.0
