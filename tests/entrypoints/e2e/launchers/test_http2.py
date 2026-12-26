# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end check for HTTP/2 cleartext (h2c) and HTTP/1.1 on one port."""

import json
import socket
import time

import h2.config
import h2.connection
import h2.events
import pytest
import requests

from tests.utils import RemoteOpenAIServer
from vllm.utils.network_utils import get_open_port

MODEL_NAME = "vllm/tiny-random-LlamaForCausalLM"


def _server_args(port: int) -> list[str]:
    return [
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "2048",
        "--enforce-eager",
        "--port",
        str(port),
        "--http2",
    ]


def _request_payload(stream: bool) -> bytes:
    return json.dumps(
        {
            "model": MODEL_NAME,
            "prompt": "Hello, my name is",
            "max_tokens": 4,
            "temperature": 0,
            "stream": stream,
        }
    ).encode("utf-8")


def _h2c_streaming_requests(port: int) -> dict[int, tuple[int, bytes]]:
    """Send two multiplexed streaming completions over one h2c connection."""
    sock = socket.create_connection(("127.0.0.1", port), timeout=120)
    conn = h2.connection.H2Connection(h2.config.H2Configuration(client_side=True))
    conn.initiate_connection()
    sock.sendall(conn.data_to_send())
    payload = _request_payload(stream=True)
    for stream_id in (1, 3):
        conn.send_headers(
            stream_id,
            [
                (b":method", b"POST"),
                (b":scheme", b"http"),
                (b":authority", b"127.0.0.1"),
                (b":path", b"/v1/completions"),
                (b"content-type", b"application/json"),
            ],
            end_stream=False,
        )
        conn.send_data(stream_id, payload, end_stream=True)
    sock.sendall(conn.data_to_send())

    statuses: dict[int, int] = {}
    bodies: dict[int, bytearray] = {1: bytearray(), 3: bytearray()}
    ended: set[int] = set()
    deadline = time.monotonic() + 120
    try:
        while ended < {1, 3}:
            if time.monotonic() > deadline:
                raise TimeoutError(f"h2c requests did not finish; ended={ended}")
            raw = sock.recv(65536)
            if not raw:
                break
            for event in conn.receive_data(raw):
                if isinstance(event, h2.events.ResponseReceived):
                    statuses[event.stream_id] = int(dict(event.headers)[b":status"])
                elif isinstance(event, h2.events.DataReceived):
                    bodies[event.stream_id].extend(event.data)
                    conn.acknowledge_received_data(
                        event.flow_controlled_length, event.stream_id
                    )
                elif isinstance(event, h2.events.StreamEnded):
                    ended.add(event.stream_id)
            outgoing = conn.data_to_send()
            if outgoing:
                sock.sendall(outgoing)
    finally:
        sock.close()
    assert ended == {1, 3}
    return {
        stream_id: (statuses[stream_id], bytes(bodies[stream_id]))
        for stream_id in ended
    }


@pytest.mark.skip_rust_frontend("HTTP/2 h2c is implemented in the Python frontend")
def test_http2_h2c_and_http11_same_port():
    port = get_open_port()
    with RemoteOpenAIServer(
        MODEL_NAME,
        _server_args(port),
        server_port=port,
        auto_port=False,
    ) as server:
        responses = _h2c_streaming_requests(port)
        for stream_id, (status, body) in responses.items():
            assert status == 200, f"stream {stream_id}: {body[:200]!r}"
            assert b"data:" in body
            assert b"[DONE]" in body

        response = requests.post(
            server.url_for("v1", "completions"),
            json=json.loads(_request_payload(stream=False)),
            timeout=120,
        )
        assert response.status_code == 200, response.text
        assert response.json()["choices"], response.text
