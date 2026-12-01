# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tokenized Nemotron video prompts through the /inference/v1/generate endpoint.

A client that applies the chat template and tokenizes it itself sends the
template's rendered `<video>` marker as token IDs. /generate must expand it
exactly as /render expands the same messages.
"""

import json
import shutil
from pathlib import Path

import httpx
import pybase64 as base64
import pytest
import pytest_asyncio
from transformers import AutoTokenizer

from tests.utils import RemoteOpenAIServer
from vllm.transformers_utils.repo_utils import get_non_weight_snapshot_path

MODEL_NAME = "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16"
GEN_ENDPOINT = "/inference/v1/generate"
RENDER_ENDPOINT = "/v1/chat/completions/render"
VIDEO_PATH = (
    Path(__file__).parents[4] / "rust/src/server/src/grpc/testdata/solid-red.mp4"
)


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    """The checkpoint's configs and code, cut to two language layers.

    The server runs with dummy weights, so no weights are downloaded.
    """
    path = tmp_path_factory.mktemp("nemotron-omni") / "model"
    shutil.copytree(get_non_weight_snapshot_path(MODEL_NAME), path)
    config_path = path / "config.json"
    config = json.loads(config_path.read_text())
    config["llm_config"]["num_hidden_layers"] = 2
    config["llm_config"]["hybrid_override_pattern"] = "M*"
    config_path.write_text(json.dumps(config))
    return path


@pytest.fixture(scope="module")
def server(model_dir):
    args = [
        "--served-model-name",
        MODEL_NAME,
        "--trust-remote-code",
        "--load-format",
        "dummy",
        "--max-model-len",
        "4096",
        "--enforce-eager",
        "--no-enable-prefix-caching",
        "--enable-scale-out",
    ]
    with RemoteOpenAIServer(str(model_dir), args) as remote_server:
        yield remote_server


@pytest_asyncio.fixture
async def client(server: RemoteOpenAIServer):
    transport = httpx.AsyncHTTPTransport(uds=server.uds) if server.uds else None
    headers = {"Authorization": f"Bearer {server.DUMMY_API_KEY}"}
    async with httpx.AsyncClient(
        transport=transport,
        base_url=server.url_root,
        timeout=600,
        headers=headers,
    ) as c:
        yield c


@pytest.mark.asyncio
async def test_rendered_video_marker_in_token_ids(client, model_dir):
    video_url = (
        "data:video/mp4;base64," + base64.b64encode(VIDEO_PATH.read_bytes()).decode()
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": video_url}},
                {"type": "text", "text": "What color is this video?"},
            ],
        }
    ]

    render_resp = await client.post(
        RENDER_ENDPOINT, json={"model": MODEL_NAME, "messages": messages}
    )
    render_resp.raise_for_status()
    render_data = render_resp.json()

    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    assert "<video>" in prompt
    token_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]

    gen_resp = await client.post(
        GEN_ENDPOINT,
        json={
            "model": MODEL_NAME,
            "token_ids": token_ids,
            "content_parts": [{"type": "video_url", "url": video_url}],
            "sampling_params": {"max_tokens": 2, "temperature": 0.0},
            "return_token_ids": True,
        },
    )
    assert gen_resp.status_code == 200, gen_resp.text
    gen_data = gen_resp.json()

    assert gen_data["prompt_token_ids"] == render_data["token_ids"]
    assert gen_data["mm_placeholders"] == render_data["features"]["mm_placeholders"]
