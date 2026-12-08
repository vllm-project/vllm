# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""E2E: a client-supplied media URL cannot be rebound to an internal host.

The URL host resolves to a public address on the lookup the per-hop validator
performs, and to 127.0.0.1 on the lookup the HTTP client would perform. The
request must fail instead of fetching from the internal server.
"""

import io
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from PIL import Image

from vllm import LLM, SamplingParams
from vllm.exceptions import VLLMUnprocessableEntityError

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.slow_test,
    pytest.mark.skip_global_cleanup,
]

# Overridable so a local checkpoint can be used instead of downloading one.
MODEL = os.environ.get("VLLM_E2E_MODEL", "Qwen/Qwen2-VL-2B-Instruct")
HOST = "rebind.test"


@pytest.fixture(scope="module")
def internal_media_server():
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (220, 30, 30)).save(buffer, "PNG")
    png = buffer.getvalue()
    hits: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(png)))
            self.end_headers()
            self.wfile.write(png)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], hits
    server.shutdown()


def test_rebinding_cannot_reach_an_internal_media_host(
    monkeypatch, internal_media_server
):
    port, hits = internal_media_server
    monkeypatch.setenv("VLLM_IMAGE_FETCH_TIMEOUT", "3")
    monkeypatch.setenv("VLLM_MEDIA_FETCH_MAX_RETRIES", "1")
    monkeypatch.setenv("VLLM_MEDIA_EGRESS_BLOCK_PRIVATE", "1")

    real_getaddrinfo = socket.getaddrinfo
    lookups = {"n": 0}

    def fake_getaddrinfo(host, query_port, *args, **kwargs):
        if host != HOST:
            return real_getaddrinfo(host, query_port, *args, **kwargs)
        lookups["n"] += 1
        # Public on the validation lookup, internal on the connect lookup.
        address = "8.8.8.8" if lookups["n"] == 1 else "127.0.0.1"
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, query_port or 80))
        ]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo)

    llm = LLM(
        model=MODEL,
        max_model_len=2048,
        gpu_memory_utilization=0.4,
        limit_mm_per_prompt={"image": 1},
        enforce_eager=True,
        allowed_media_domains=[HOST],
    )
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"http://{HOST}:{port}/internal.png"},
                },
                {"type": "text", "text": "Describe the image in one sentence."},
            ],
        }
    ]

    with pytest.raises(VLLMUnprocessableEntityError):
        llm.chat(messages, sampling_params=SamplingParams(max_tokens=8))

    assert hits == []
