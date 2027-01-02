# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Serve DeepSeek V4.1 effort aliases with small real model weights."""

import httpx
import pytest

from tests.utils import RemoteOpenAIServer
from vllm.platforms import current_platform

pytestmark = pytest.mark.skip_rust_frontend(
    "The Qwen-tokenizer substitute lacks the DeepSeek added tokens required "
    "by the Rust DeepSeek V4.1 renderer"
)

QWEN3_MODEL_NAME = "Qwen/Qwen3-0.6B"


@pytest.fixture(scope="module")
def deepseek_v41_generation_server():
    args = [
        "--tokenizer-mode",
        "deepseek_v41",
        "--dtype",
        "float32" if current_platform.is_cpu() else "bfloat16",
        "--max-model-len",
        "256",
        "--max-num-batched-tokens",
        "256",
        "--max-num-seqs",
        "1",
        "--kv-cache-memory-bytes",
        "134217728",
        "--enforce-eager",
    ]
    with RemoteOpenAIServer(QWEN3_MODEL_NAME, args) as remote_server:
        yield remote_server


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("alias", "canonical", "budget"),
    [("minimal", "low", 50), ("medium", "high", 75)],
)
async def test_chat_generation_deepseek_v41_reasoning_effort_aliases(
    deepseek_v41_generation_server, alias, canonical, budget
):
    """Qwen supplies real weights; Python's V4.1 encoder handles effort."""
    body = {
        "model": QWEN3_MODEL_NAME,
        "messages": [{"role": "user", "content": "Reply with ok."}],
        "temperature": 0,
        "max_tokens": 1,
        "ignore_eos": True,
        "return_token_ids": True,
    }
    async with httpx.AsyncClient(
        base_url=deepseek_v41_generation_server.url_for(""), timeout=60.0
    ) as client:
        token_ids = []
        for effort in (canonical, alias):
            response = await client.post(
                "/v1/chat/completions", json=body | {"reasoning_effort": effort}
            )
            assert response.status_code == 200, response.text
            data = response.json()
            assert data["usage"]["completion_tokens"] == 1
            assert len(data["choices"][0]["token_ids"]) == 1
            token_ids.append(data["prompt_token_ids"])

        assert token_ids[0]
        assert token_ids[1] == token_ids[0]
        detokenize = await client.post("/detokenize", json={"tokens": token_ids[1]})

    assert detokenize.status_code == 200, detokenize.text
    assert f"Reasoning Effort: {budget} (range 1-100," in detokenize.json()["prompt"]
