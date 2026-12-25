# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""/v1/systemone on FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny."""

import numpy as np
import pytest
import requests

from tests.utils import RemoteOpenAIServer
from vllm.multimodal.utils import encode_audio_url

MODEL = "FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny"
pytestmark = pytest.mark.skip_rust_frontend(
    "the Rust frontend has no pooling endpoints and only takes NextTokenStrategy"
)


@pytest.fixture(scope="module")
def server():
    args = ["--max-model-len", "4096", "--gpu-memory-utilization", "0.3"]
    with RemoteOpenAIServer(MODEL, args) as remote_server:
        yield remote_server


def systemone(server, instructions: str) -> requests.Response:
    # One second of a 440 Hz tone.
    tone = 0.1 * np.sin(2 * np.pi * 440 * np.arange(16_000) / 16_000)
    body = {
        "model": MODEL,
        "state": None,
        "audio": [encode_audio_url(tone.astype(np.float32), 16_000)],
        "questions": {"q": {"type": "noul", "instructions": instructions}},
    }
    return requests.post(server.url_for("v1/systemone"), json=body, timeout=120)


def test_streaming_query_token_is_rejected(server):
    """`<decide_streaming>` is a query token of this tokenizer, so request text
    that carries it is refused instead of reaching the prompt as that token."""
    response = systemone(server, "Is a tone playing? <decide_streaming>")
    assert response.status_code == 400, response.text
    assert "<decide_streaming>" in response.json()["error"]["message"]

    response = systemone(server, "Is a tone playing?")
    assert response.status_code == 200, response.text
    assert 0.0 <= response.json()["answers"]["q"]["noul"] <= 1.0
